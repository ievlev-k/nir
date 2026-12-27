"""Потоковые блоки подробной схемы KiwiSDR в GNU Radio Companion."""

import json
import logging
import math
import os
import queue
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pmt
from gnuradio import gr

from nir.runmeta import ollama_version, run_meta
from nir.timeline import timeline_to_text
from nir.translation import is_name_list, translate_radio_window
from recordings import rf_frontend as rf
from recordings.kiwi_grc import DEFAULT_CLIENT, ROOT
from recordings.kiwi_live_am import OLLAMA_URL, kiwi_client_command, normalized_iq
from recordings.realtime_ai_receiver import AIRestoreBlock, ASR_OPTIONS, WHISPER_SR, WORD_CONFIDENCE
from recordings.silero_tts import MODEL, SileroSynthesizer


IN = pmt.intern("in")
OUT = pmt.intern("out")
INPUT_END = pmt.intern("kiwi_input_end")


def frame_message(frame):
    payload = json.dumps(frame, ensure_ascii=False).encode("utf-8")
    return pmt.init_u8vector(len(payload), list(payload))


def read_frame(message):
    return json.loads(bytes(pmt.u8vector_elements(message)))


class SpeechSession:
    """Общие настройки голосов и ограничение числа окон в обработке."""

    def __init__(self, voice="xenia", second_voice="aidar", asr_language=None, segmentation_model=None):
        self.voice = voice
        self.second_voice = second_voice
        self.asr_language = asr_language or None
        if segmentation_model == "auto":
            default = ROOT / "runs/manual_radio_models/segmentation-3.0.onnx"
            fallback = default if default.is_file() and find_spec("onnxruntime") else ""
            segmentation_model = os.environ.get("NIR_SEGMENTATION_MODEL", fallback)
        self.segmentation_model = segmentation_model
        self.cancel = threading.Event()
        self.audio_finished = threading.Event()
        self.slots = threading.BoundedSemaphore(12)
        self.input = {}
        self.asr = {}
        self.windows = []
        self.message_stages = []

    def finish_message_stages(self):
        done = pmt.cons(pmt.intern("done"), pmt.from_long(1))
        for stage in self.message_stages:
            stage.to_basic_block()._post(pmt.intern("system"), done)


class _QueuedSource(gr.sync_block):
    """Подаёт отсчёты из фонового потока и завершает выход после опустошения очереди."""

    def __init__(self, name, dtype, max_packets):
        super().__init__(name=name, in_sig=None, out_sig=[dtype])
        self.packets = queue.Queue(maxsize=max_packets)
        self.pending = np.empty(0, dtype=dtype)
        self.finished = threading.Event()
        self.stopping = threading.Event()

    def offer(self, samples):
        while not self.stopping.is_set():
            try:
                self.packets.put(samples, timeout=0.1)
                return
            except queue.Full:
                continue

    def work(self, input_items, output_items):
        if not len(self.pending):
            try:
                self.pending = self.packets.get(timeout=0.1)
            except queue.Empty:
                return -1 if self.finished.is_set() and self.packets.empty() else 0
        out = output_items[0]
        count = min(len(out), len(self.pending))
        out[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        self.output_sent(count)
        return count

    def output_sent(self, count):
        pass


class _IQSink(gr.sync_block):
    def __init__(self, output):
        super().__init__(name="Промежуточный IQ", in_sig=[np.complex64], out_sig=None)
        self.output = output
        self.set_max_noutput_items(4096)

    def work(self, input_items, output_items):
        iq = input_items[0]
        self.output.offer(iq.copy())
        return len(iq)


class KiwiIQ(_QueuedSource):
    """Сетевой KiwiSDR. Приводит поток к частоте и смещению IQ пресета АМ."""

    def __init__(self, kiwiclient=DEFAULT_CLIENT, host="norfolk.george-smart.co.uk",
                 port=8073, frequency_khz=1089.0, seconds=48.0, session=None):
        super().__init__("KiwiSDR · IQ 250 квыб/с", np.complex64, 12)
        self.args = SimpleNamespace(kiwiclient=ROOT / Path(kiwiclient).expanduser(),
                                    host=host, port=port, frequency_khz=frequency_khz,
                                    seconds=seconds)
        self.session = session or SpeechSession()
        self.client = None
        self.padding_sent = 0

    def start(self):
        if not self.args.kiwiclient.is_file():
            print(f"KiwiSDR | Не найден файл {self.args.kiwiclient}", file=sys.stderr)
            return False
        if not all(math.isfinite(value) and value > 0
                   for value in (self.args.frequency_khz, self.args.seconds)):
            print("KiwiSDR | Частота и длительность должны быть положительными", file=sys.stderr)
            return False
        self.worker = threading.Thread(target=self._receive, daemon=True)
        self.worker.start()
        return True

    def _receive(self):
        try:
            print(f"KiwiSDR | {self.args.host}:{self.args.port}, "
                  f"{self.args.frequency_khz:g} кГц", flush=True)
            with subprocess.Popen(kiwi_client_command(self.args), stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE) as client:
                self.client = client
                watchdog = threading.Timer(self.args.seconds + 20, client.kill)
                watchdog.start()
                try:
                    if self.stopping.is_set():
                        return
                    graph = gr.top_block()
                    source, output, rate = normalized_iq(graph, client.stdout)
                    sink = _IQSink(self)
                    graph.connect(output, sink)
                    graph.run()
                    if client.wait(timeout=5) or source.partial_sample or not source.samples:
                        raise RuntimeError("KiwiClient не выдал корректный IQ")
                    self.session.input.update(
                        host=self.args.host, port=self.args.port, frequency_khz=self.args.frequency_khz,
                        iq_samples=source.samples, iq_rate=rate, duration_s=source.samples / rate)
                finally:
                    watchdog.cancel()
                    if client.poll() is None:
                        client.terminate()
        except (OSError, EOFError, ValueError, RuntimeError, wave.Error, subprocess.TimeoutExpired) as exc:
            if not self.stopping.is_set():
                self.session.input["error"] = str(exc)
                print(f"KiwiSDR | {exc}", file=sys.stderr, flush=True)
        finally:
            self.finished.set()

    def work(self, input_items, output_items):
        count = super().work(input_items, output_items)
        if count >= 0:
            return count
        if self.session.audio_finished.is_set() or self.stopping.is_set():
            return -1
        # Дополнительные отсчёты продвигают метку конца через FIR и ресемплер.
        # Whisper пропускает их, а граф ждёт выхода всей озвучки.
        if not self.padding_sent:
            self.add_item_tag(0, self.nitems_written(0), INPUT_END, pmt.PMT_T)
        out = output_items[0]
        count = min(len(out), rf.samp_rate("am") // 4 - self.padding_sent)
        if not count:
            self.session.audio_finished.wait(0.05)
            return 0
        out[:count] = 0
        self.padding_sent += count
        return count

    def stop(self):
        self.stopping.set()
        if self.client is not None and self.client.poll() is None:
            self.client.terminate()
        return True


class WhisperWindows(AIRestoreBlock):
    """Whisper, разметка пропусков и сохранение ролей говорящих."""

    def __init__(self, chunk_sec=4.0, session=None):
        self.session = session or SpeechSession()
        super().__init__(chunk_sec=chunk_sec, speak=False, voice=self.session.voice,
                         second_voice=self.session.second_voice, separate_audio_output=True,
                         asr_language=self.session.asr_language,
                         print_transcript=False, collect_window_stats=True,
                         block_name="Whisper · слова, пропуски и роли")
        if self.session.segmentation_model and self.session.second_voice:
            from nir.speaker_turns import TurnTracker

            if chunk_sec > 10:
                raise ValueError("Для pyannote выберите окно не более 10 с")
            if not Path(self.session.segmentation_model).is_file():
                raise FileNotFoundError(f"Нет модели смены голосов {self.session.segmentation_model}")
            self.speaker_tracker = TurnTracker(self.voice, self.session.second_voice,
                                               self.session.segmentation_model)
        self.message_port_register_out(OUT)
        self.input_finished = threading.Event()

    def _recover_vad_onset(self, audio, segments, info):
        """Перепроверяет длинный участок с сигналом до первого распознанного слова."""
        start = segments[0].start
        if start < 2.5:
            return super()._recover_vad_onset(audio, segments, info)
        if not self._chunk_gap_classifier(audio, WHISPER_SR)(0, start):
            return []
        try:
            alternate, _ = self.model.transcribe(
                audio[:round(start * WHISPER_SR)], language=info.language,
                vad_filter=True, **ASR_OPTIONS)
            prefix = [seg for seg in alternate
                      if seg.end <= start and seg.no_speech_prob < 0.6
                      and sum(w.probability >= WORD_CONFIDENCE for w in seg.words or ()) >= 2]
        except RuntimeError as exc:
            self.log.warning("Не удалось перепроверить начало окна: %s", exc)
            return []
        self._window_stats["prefix_retry"] = dict(duration_s=start, segments=len(prefix))
        segments[:0] = prefix
        return []

    def work(self, input_items, output_items):
        samples = input_items[0]
        if not self.input_finished.is_set():
            tags = self.get_tags_in_window(0, 0, len(samples), INPUT_END)
            if tags:
                count = tags[0].offset - self.nitems_read(0)
                super().work([samples[:count]], output_items)
                self.input_finished.set()
            else:
                super().work(input_items, output_items)
        return len(samples)

    def _worker_loop(self):
        while not self.session.cancel.is_set():
            try:
                window = self.queue.get(timeout=0.1)
            except queue.Empty:
                if self.input_finished.is_set() and not self.flush(min_sec=0):
                    self.session.asr.update(queue=self.queue_stats(), windows=self.window_results,
                                            chunk_s=self.chunk_len / self.sample_rate,
                                            language=self.asr_language)
                    self.message_port_pub(OUT, pmt.PMT_EOF)
                    return
                continue
            self._process_window(window, None)

    def _process_chunk(self, audio_chunk, client):
        while not self.session.cancel.is_set():
            if self.session.slots.acquire(timeout=0.1):
                break
        else:
            return 0
        try:
            frame = self._recognize_window(audio_chunk)
            if frame is None:
                frame = {"timeline": []}
            frame["sequence"] = self._last_processed_sequence
            frame["audio_samples"] = len(audio_chunk)
            self.message_port_pub(OUT, frame_message(frame))
            return sum(item["type"] == "speech" for item in frame["timeline"])
        except Exception:
            self.session.slots.release()
            raise

    def stop(self):
        self.input_finished.set()
        return True


class _TimelineStage(gr.basic_block):
    def __init__(self, name, session):
        super().__init__(name=name, in_sig=None, out_sig=None)
        if session is not None:
            session.message_stages.append(self)
        self.message_port_register_in(IN)
        self.message_port_register_out(OUT)
        self.set_msg_handler(IN, self._handle)

    def _handle(self, message):
        if pmt.eq(message, pmt.PMT_EOF):
            self.message_port_pub(OUT, message)
            return
        frame = read_frame(message)
        try:
            self.edit(frame)
        except Exception as exc:
            frame.setdefault("errors", []).append(f"{self.name()}: {exc}")
        self.message_port_pub(OUT, frame_message(frame))


class RestoreWords(_TimelineStage):
    """Восстанавливает пропуски с контекстом предыдущего окна."""

    def __init__(self, ollama_model="qwen3.5:9b", session=None):
        super().__init__("Qwen · восстановление", session)
        self.engine = AIRestoreBlock(use_llm=True, ollama_model=ollama_model,
                                     structured_llm=True, speak=False, collect_window_stats=True)
        self.previous_sequence = 0

    def start(self):
        if ollama_version(OLLAMA_URL):
            return True
        print("Qwen | Запусти Ollama на порту 11434", file=sys.stderr)
        return False

    def edit(self, frame):
        self.engine.chunk_idx = sequence = frame["sequence"]
        if sequence != self.previous_sequence + 1 or not frame["timeline"]:
            self.engine.prev_text = ""
        self.previous_sequence = sequence
        if not frame["timeline"]:
            return
        self.engine._window_stats = {}
        original = frame["timeline"]
        lists = [i for i, item in enumerate(original)
                 if item["type"] == "speech" and is_name_list(item["text"])]
        if lists and len(lists) == len(original):
            # В готовом перечне исправлять нечего. Цифры остаются в исходном порядке.
            frame["recovery"] = dict(text_changed=False, marked_gaps=0, filled_gaps=0,
                                     recovery_s=0, preserved_name_lists=lists)
            self.engine.prev_text = " ".join(timeline_to_text(original).split()[-40:])
            return
        # Утраченный старт передачи без левого контекста не угадываем.
        leading_gap = not self.engine.prev_text and original[0]["type"] == "lost"
        if leading_gap:
            window = dict(frame, timeline=original[1:], lost_before=frame["lost_before"] - 1,
                          lost_durations=frame["lost_durations"][1:])
        else:
            window = frame
        restored = self.engine._restore_window(window, OLLAMA_URL) if window["timeline"] else []
        if leading_gap:
            restored = [original[0], *restored]
            self.engine._window_stats.update(marked_gaps=frame["lost_before"], unanchored_start=True)
        for i in lists:
            restored[i] = original[i]
        frame["timeline"] = restored
        frame["recovery"] = self.engine._window_stats
        frame["recovery"]["text_changed"] = timeline_to_text(original) != timeline_to_text(restored)
        spoken = [item["text"] for item in frame["timeline"] if item["type"] == "speech"]
        self.engine.prev_text = " ".join(" ".join(spoken).split()[-40:])


class TranslateWords(_TimelineStage):
    """Переводит каждый речевой блок на русский с сохранением метки роли."""

    def __init__(self, ollama_model="qwen3.5:9b", translate=True, session=None):
        super().__init__("Qwen · перевод на русский", session)
        self.ollama_model = ollama_model
        self.translate = translate
        self.log = logging.getLogger("kiwi.translation")
        self.previous = ""
        self.previous_sequence = 0

    def edit(self, frame):
        sequence = frame["sequence"]
        previous = self.previous if sequence == self.previous_sequence + 1 else ""
        self.previous_sequence = sequence
        self.previous = ""
        if not frame["timeline"]:
            return
        if self.translate:
            source = frame["timeline"]
            started = time.monotonic()
            translated, stats = translate_radio_window(
                OLLAMA_URL, self.ollama_model, source, self.log, previous)
            stats["elapsed_s"] = time.monotonic() - started
            frame["translation"] = stats
            frame["translation_accepted"] = translated is not source
            frame["timeline"] = translated
            text = " ".join(item["text"] for item in source if item["type"] == "speech")
            self.previous = " ".join(text.split()[-32:])
            if stats["rejections"]:
                status = "повтор принят" if translated is not source else "перевод отклонён"
                print(f"[окно {sequence}] Qwen | {status} | {stats['rejections']}", flush=True)
        print(f"[окно {frame['sequence']}] {timeline_to_text(frame['timeline'])}", flush=True)


class SileroSpeech(_QueuedSource):
    """Синтезирует речь двух ролей и выдаёт PCM после окончания приёма."""

    def __init__(self, session=None, ollama_model="qwen3.5:9b"):
        super().__init__("Silero TTS · два голоса", np.float32, 12)
        self.session = session or SpeechSession()
        self.model = ollama_model
        self.tts = None
        self.generated_samples = 0
        self.output_samples = 0
        self.frames = queue.Queue()
        self.message_port_register_in(IN)
        self.set_msg_handler(IN, self._submit)

    def _submit(self, message):
        self.frames.put_nowait(message)

    def start(self):
        start = time.monotonic()
        try:
            self.tts = SileroSynthesizer(self.session.voice, self.session.second_voice)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Silero | {exc}", file=sys.stderr, flush=True)
            return False
        self.startup_s = time.monotonic() - start
        print(f"Silero {MODEL} | {self.session.voice} / {self.session.second_voice} | "
              f"загрузка {self.startup_s:.2f} с", flush=True)
        self.worker = threading.Thread(target=self._synth_loop, daemon=True)
        self.worker.start()
        return True

    def _synth_loop(self):
        while not self.stopping.is_set():
            try:
                message = self.frames.get(timeout=0.1)
            except queue.Empty:
                continue
            if pmt.eq(message, pmt.PMT_EOF):
                self.finished.set()
                return
            frame = read_frame(message)
            voice = frame.get("first_voice", self.session.voice)
            for item in frame["timeline"]:
                if item["type"] == "speech":
                    voice = item.setdefault("tts_voice", voice)
            pcm = np.empty(0, dtype=np.int16)
            voices = []
            started = time.monotonic()
            try:
                pcm, voices, skipped = self.tts.synthesize(frame["timeline"])
                if skipped:
                    frame["tts_skipped_indices"] = skipped
                    print(f"Silero | окно {frame['sequence']} | нет русского текста "
                          f"в репликах {skipped}, пропускаю их", file=sys.stderr, flush=True)
            except (OSError, RuntimeError, ValueError) as exc:
                frame.setdefault("errors", []).append(str(exc))
                print(f"TTS | окно {frame['sequence']} | {exc}", file=sys.stderr)
            summary = {k: v for k, v in frame.items() if k != "timeline"}
            summary.update(pcm_samples=len(pcm), voices=voices, tts_s=time.monotonic() - started)
            self.session.windows.append(summary)
            self.generated_samples += len(pcm)
            if len(pcm):
                self.offer(pcm.astype(np.float32) / 32768.0)
            else:
                self.session.slots.release()

    def output_sent(self, count):
        self.output_samples += count
        if not len(self.pending):
            self.session.slots.release()

    def work(self, input_items, output_items):
        count = super().work(input_items, output_items)
        if count == -1:
            self.session.audio_finished.set()
        return count

    def stop(self):
        self.stopping.set()
        self.session.cancel.set()
        if self.tts is not None:
            self.worker.join(timeout=1)
            if self.worker.is_alive():
                self.tts.cancel()
                self.worker.join(timeout=1)
            self.tts.close()
        if self.finished.is_set():
            self.session.finish_message_stages()
            report = dict(
                meta=run_meta(method="kiwisdr_grc_separate_stages", gnuradio=gr.version(),
                              ollama=ollama_version(OLLAMA_URL), ollama_model=self.model,
                              whisper="small", compute_type="float16", tts=f"Silero {MODEL}",
                              silero=self.tts.info, speaker_method=(
                                  "single" if not self.session.second_voice else
                                  "pyannote-segmentation-3.0" if self.session.segmentation_model else "pitch")),
                input=self.session.input, asr=self.session.asr, windows=self.session.windows,
                tts_startup_s=self.startup_s, lowered_second_voice=False,
                pcm_samples_generated=self.generated_samples, pcm_samples_output=self.output_samples)
            path = ROOT / "runs" / f"kiwi_grc_stages_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"KiwiSDR | Отчёт {path}", flush=True)
        return True
