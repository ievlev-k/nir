r"""Схема GNU Radio с ИИ-блоком: приём и восстановление речи в почти
реальном времени, модуляция АМ или ЧМ.

Тракт целиком внутри одного flowgraph: приёмник (или файл) -> канальный
фильтр, шумоподавитель, детектор, ресемплер -> ИИ-блок (окно chunk_sec:
распознавание, разметка потерь, опционально LLM и перевод, пересинтез) ->
колонки и WAV.

Тракт буферизованный: окно накапливается и обрабатывается целиком, поэтому
задержка равна длительности окна плюс время обработки. `--raw-wav` пишет
принятый звук до обработки, `--out-wav` — после; обработанная дорожка
отстаёт от принятой на задержку метода.

Живой приём АМ на имеющемся приёмнике недоступен (он не берёт СВ/КВ),
поэтому есть ЧМ-режимы: меняется только детектор в `rf_frontend.py`, а
содержательная часть метода работает с демодулированным звуком.

Запуск (из окружения radioconda, где стоит GNU Radio):

  # вся схема на файле, с озвучкой результата в колонки
  python recordings/realtime_ai_receiver.py --input-file data/testdata/atc_ru_am.wav --speak

  # живой приём ЧМ с записью обеих дорожек для сравнения на слух
  python recordings/realtime_ai_receiver.py --mode wbfm --freq 99.0e6 --gain 40 ^
      --raw-wav live_raw.wav --out-wav live_restored.wav

  # тракт целиком без приёмника, на записанном IQ
  python recordings/realtime_ai_receiver.py --mode am --iq-file recordings/rf_test_am.cfile ^
      --raw-wav am_raw.wav --out-wav am_restored.wav

Графические версии схем для gnuradio-companion лежат в этом же каталоге.
"""

import argparse
import asyncio
from dataclasses import replace
import json
import logging
import os
import queue
import sys
import tempfile
import threading
import time

# Корень проекта в sys.path: файл запускается из каталога recordings.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gnuradio import audio, blocks, gr
from scipy.signal import resample_poly

WHISPER_SR = 16_000  # faster-whisper на ndarray-входе ожидает ровно 16кГц,
                     # ресемплинг из файла/ffmpeg тут не подключается

from nir.llm import chat, clean_response, edit_structured_timeline, extract_after_marker
from nir.losses import build_timeline, gap_classifier_from_samples
from nir.prompts import RESTORE_MARKER, RESTORE_PROMPT, TRANSLATE_MARKER, TRANSLATE_PROMPT
from nir.restoration import restore_gaps_with_llm
from nir.synthesis import render_timeline
from nir.timeline import (
    count_blocks,
    count_lost,
    filter_invented_pauses,
    merge_duplicates,
    normalize_for_compare,
    parse_llm_timeline,
    timeline_to_text,
)
from nir.translation import cyrillic_ratio, looks_like_russian

from nir.speaker_pitch import StreamingSpeakerTracker, phrase_pitch
from recordings import rf_frontend

AUDIO_RATE = rf_frontend.AUDIO_RATE
WORD_CONFIDENCE = 0.4
ASR_OPTIONS = dict(condition_on_previous_text=False, temperature=0.0, word_timestamps=True)


class AIRestoreBlock(gr.sync_block):
    """ИИ-блок схемы: вход — демодулированный звук, выход — восстановленная
    речь.

    Внутри: буферизация окнами по chunk_sec -> фоновый поток с
    распознаванием -> разметка утраченного и дедупликация -> опционально
    восстановление и перевод LLM -> пересинтез речи -> очередь готового
    звука.

    Один блок со входом и выходом, а не пара «сток + источник»: так схема
    работает 1:1 по отсчётам и нормально завершается на конечном файле.
    Пока ИИ-часть считает окно, блок выдаёт тишину, иначе он застопорит
    планировщик всего flowgraph."""

    def __init__(self, model=None, chunk_sec=8.0, sample_rate=AUDIO_RATE, use_llm=False,
                 ollama_url="http://localhost:11434", ollama_model="qwen3.5:9b",
                 translate=False, speak=True, voice="ru-RU-DmitryNeural",
                 whisper_size="small", device="cuda", compute_type="float16",
                 max_pending_windows=3, overload_policy="drop_oldest", structured_llm=False,
                 collect_window_stats=False, synthesizer=None, print_transcript=True,
                 separate_audio_output=False, second_voice=None, speaker_embedding=None,
                 block_name="ai_restore", asr_language=None):
        if max_pending_windows < 1:
            raise ValueError("max_pending_windows должен быть положительным")
        if overload_policy not in ("drop_oldest", "drop_newest"):
            raise ValueError("Неизвестная политика перегрузки")
        if sample_rate <= 0 or int(chunk_sec * sample_rate) < 1:
            raise ValueError("Окно и частота должны быть положительными")
        if speaker_embedding is not None and not second_voice:
            raise ValueError("Модели тембра нужны два голоса синтеза")
        gr.sync_block.__init__(self, name=block_name,
                               in_sig=[np.float32],
                               out_sig=None if separate_audio_output else [np.float32])
        self.sample_rate = sample_rate
        self.chunk_len = int(chunk_sec * sample_rate)
        self._window = np.empty(self.chunk_len, dtype=np.float32)
        self._used = 0
        self.queue = queue.Queue(maxsize=max_pending_windows)
        self.overload_policy = overload_policy
        self.structured_llm = structured_llm or bool(second_voice)
        self.speaker_tracker = StreamingSpeakerTracker(voice, second_voice) if second_voice else None
        if speaker_embedding is not None:
            from nir.speaker_timbre import TimbreSpeakerTracker

            self.speaker_tracker = TimbreSpeakerTracker(voice, second_voice, speaker_embedding)
        self.dropped_windows = 0
        self.dropped_output_blocks = 0
        self.max_queue_wait_s = 0.0
        self.window_results = [] if collect_window_stats else None
        self.dropped_window_sequences = []
        self.output_blocks_completed = 0
        self.output_samples = 0
        self._window_stats = {}
        self._window_sequence = 0
        self._last_processed_sequence = 0
        self.use_llm = use_llm
        self.translate = translate
        self.speak = speak
        self.separate_audio_output = separate_audio_output
        self.voice = voice
        self.synthesizer = synthesizer
        self.print_transcript = print_transcript
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        # model=None — загрузить модель при первом окне: gnuradio-companion
        # создаёт блок уже при редактировании схемы, ради этого грузить
        # модель в память нельзя.
        self.model = model
        self.whisper_size = whisper_size
        self.asr_language = asr_language
        self.device = device
        self.compute_type = compute_type
        self.chunk_idx = 0
        self.log = logging.getLogger("realtime")
        # Хвост предыдущего окна: без него пропуск в начале окна
        # восстанавливать не из чего — слева ничего нет.
        self.prev_text = ""

        # Готовая к выдаче восстановленная речь.
        self.out_queue = queue.Queue(maxsize=max_pending_windows)
        self.pending = np.zeros(0, dtype=np.float32)

        # Сколько окон принято в обработку и ещё не доведено до выхода.
        # По пустоте очередей это не определить: между взятием окна из
        # очереди и появлением результата обе очереди пусты.
        self._inflight = 0
        self._inflight_lock = threading.Lock()

        self.worker = None

    def start(self) -> bool:
        """Планировщик GNU Radio вызывает это при запуске flowgraph. Поток
        поднимаем здесь, а не в конструкторе: иначе каждый разбор схемы в
        gnuradio-companion оставлял бы висеть по потоку."""
        if self.worker is None:
            self.worker = threading.Thread(target=self._worker_loop, daemon=True)
            self.worker.start()
        return True

    # --- потоковая часть (планировщик GNU Radio) -----------------------

    @property
    def buffer(self):
        return self._window[:self._used]

    def work(self, input_items, output_items):
        chunk = input_items[0]
        start = 0
        while start < len(chunk):
            count = min(self.chunk_len - self._used, len(chunk) - start)
            self._window[self._used:self._used + count] = chunk[start:start + count]
            start += count
            self._used += count
            if self._used == self.chunk_len:
                self._enqueue(self._window)
                self._window = np.empty(self.chunk_len, dtype=np.float32)
                self._used = 0

        if output_items:
            self.write_audio(output_items[0])
            return len(output_items[0])
        return len(chunk)

    def write_audio(self, out):
        """Выдаёт готовый PCM и дополняет свободные отсчёты тишиной."""
        filled = 0
        while filled < len(out):
            if len(self.pending) == 0:
                try:
                    self.pending = self.out_queue.get_nowait()
                except queue.Empty:
                    break
            take = min(len(out) - filled, len(self.pending))
            out[filled:filled + take] = self.pending[:take]
            self.pending = self.pending[take:]
            filled += take
            if self.window_results is not None:
                self.output_samples += take
                if not len(self.pending):
                    self.output_blocks_completed += 1
        out[filled:] = 0.0
        return filled

    def set_input_rate(self, sample_rate: int) -> None:
        """Подстраивает блок под фактическую частоту дискретизации входа
        (у файлов она своя; у живого тракта всегда AUDIO_RATE). Вызывать
        до запуска flowgraph."""
        chunk_sec = self.chunk_len / self.sample_rate
        if self._used or int(chunk_sec * int(sample_rate)) < 1:
            raise ValueError("Для смены частоты нужны пустой буфер и ненулевое окно")
        self.sample_rate = int(sample_rate)
        self.chunk_len = int(chunk_sec * self.sample_rate)
        self._window = np.empty(self.chunk_len, dtype=np.float32)

    def _enqueue(self, piece: np.ndarray, *, wait_for_slot=False) -> None:
        """Планировщик не ждёт. После EOF можно дождаться места для хвоста."""
        with self._inflight_lock:
            self._window_sequence += 1
            window = (self._window_sequence, time.monotonic(), piece)
            if not wait_for_slot and self.queue.full():
                if self.overload_policy == "drop_newest":
                    self.dropped_windows += 1
                    if self.window_results is not None:
                        self.dropped_window_sequences.append(window[0])
                    return
                try:
                    discarded = self.queue.get_nowait()
                    self.queue.task_done()
                    self._inflight -= 1
                    self.dropped_windows += 1
                    if self.window_results is not None:
                        self.dropped_window_sequences.append(discarded[0])
                except queue.Empty:
                    pass  # обработчик уже забрал самое старое окно
            self._inflight += 1
            if not wait_for_slot:
                self.queue.put_nowait(window)
                return
        self.queue.put(window)

    def queue_stats(self) -> dict:
        with self._inflight_lock:
            with self.queue.mutex:
                oldest = self.queue.queue[0][1] if self.queue.queue else None
            return dict(received_windows=self._window_sequence,
                        max_pending_windows=self.queue.maxsize, overload_policy=self.overload_policy,
                        pending_windows=self.queue.qsize(), inflight_windows=self._inflight,
                        pending_output_blocks=self.out_queue.qsize(),
                        oldest_wait_s=max(0.0, time.monotonic() - oldest) if oldest else 0.0,
                        max_queue_wait_s=self.max_queue_wait_s,
                        dropped_windows=self.dropped_windows,
                        dropped_output_blocks=self.dropped_output_blocks)

    def _publish_audio(self, speech: np.ndarray) -> None:
        if self.separate_audio_output:
            # У отдельного источника есть собственный такт даже после EOF.
            self.out_queue.put(speech)
            return
        with self._inflight_lock:
            if self.out_queue.full():
                if self.overload_policy == "drop_newest":
                    self.dropped_output_blocks += 1
                    return
                try:
                    self.out_queue.get_nowait()
                    self.dropped_output_blocks += 1
                except queue.Empty:
                    pass
            self.out_queue.put_nowait(speech)

    def flush(self, min_sec: float = 1.0, *, wait_for_slot=False) -> int:
        """Отправляет непустой остаток указанной длины и возвращает число отсчётов."""
        count = len(self.buffer)
        if count and count >= int(min_sec * self.sample_rate):
            self._enqueue(self.buffer.copy(), wait_for_slot=wait_for_slot)
        else:
            count = 0
        self._used = 0
        return count

    def idle(self) -> bool:
        """Все принятые окна обработаны и вся готовая речь выдана."""
        with self._inflight_lock:
            inflight = self._inflight
        return (inflight == 0 and self.queue.empty() and self.out_queue.empty()
                and len(self.pending) == 0)

    # --- фоновая ИИ-часть ----------------------------------------------

    def _worker_loop(self):
        while True:
            window = self.queue.get()
            client = self.ollama_url if self.use_llm or self.translate else None
            self._process_window(window, client)

    def _process_window(self, window, client):
        sequence, enqueued_at, piece = window
        self.chunk_idx += 1
        t0 = time.monotonic()
        with self._inflight_lock:
            self.max_queue_wait_s = max(self.max_queue_wait_s, t0 - enqueued_at)
        if sequence != self._last_processed_sequence + 1:
            self.prev_text = ""
            if self.speaker_tracker is not None:
                self.speaker_tracker.reset_boundary()
        self._last_processed_sequence = sequence
        segments, error = None, None
        self._window_stats = {}
        try:
            if self.model is None:
                from faster_whisper import WhisperModel
                self.model = WhisperModel(self.whisper_size, device=self.device,
                                          compute_type=self.compute_type)
            segments = self._process_chunk(piece, client)
        except Exception as e:
            self.prev_text = ""
            if self.speaker_tracker is not None:
                self.speaker_tracker.reset_boundary()
            error = str(e)
            print(f"[окно {self.chunk_idx}] ошибка обработки: {e}")
        finally:
            finished_at = time.monotonic()
            if self.window_results is not None:
                self.window_results.append(dict(sequence=sequence, audio_s=len(piece) / self.sample_rate,
                                                queued_at=enqueued_at, started_at=t0,
                                                finished_at=finished_at, speech_segments=segments,
                                                error=error, **self._window_stats))
            with self._inflight_lock:
                self._inflight -= 1
            self.queue.task_done()
        dt = finished_at - t0
        window_s = len(piece) / self.sample_rate
        stage = "Whisper и разметка" if self.separate_audio_output and not self.speak else "обработано"
        print(f"[окно {self.chunk_idx}] {stage} за {dt:.1f}с "
              f"({dt / window_s:.2f}x реального времени, "
              f"очередь: {self.queue_stats()})")

    def _restore_with_llm(self, client, cleaned, pause_durations, lost_durations=None):
        if self.structured_llm:
            candidate = edit_structured_timeline(
                client, self.ollama_model, cleaned,
                "Исправь ошибки распознавания и заполни [...] по контексту. "
                "Не придумывай новые факты, числа и позывные.", self.log)
            return cleaned if candidate is None else candidate
        block_lines = []
        for n, item in enumerate(cleaned):
            if item["type"] == "pause":
                block_lines.append(f"БЛОК {n}: [[ПАУЗА {item['duration']}с]]")
            elif item["type"] == "lost":
                block_lines.append(f"БЛОК {n}: [[ПРОПУСК {item['duration']}с]]")
            else:
                block_lines.append(f"БЛОК {n}: {item['text']}")
        raw = chat(client, self.ollama_model, system="",
                   user=RESTORE_PROMPT.format(lang_hint="",
                                              timeline_text="\n".join(block_lines)),
                   temperature=0.4, log=self.log)
        restored = merge_duplicates(parse_llm_timeline(
            clean_response(extract_after_marker(raw, RESTORE_MARKER))))
        restored = filter_invented_pauses(restored, pause_durations, self.log,
                                         allowed_lost=lost_durations)
        if not count_blocks(restored)[0] and count_blocks(cleaned)[0]:
            if self.window_results is not None:
                self._window_stats["recovery_fallback"] = "candidate_removed_all_speech"
            return cleaned
        return restored or cleaned

    def _translate_with_llm(self, client, timeline, pause_durations,
                            lost_durations=()):
        """Перевод окна на русский с той же проверкой на транслитерацию, что
        и в офлайн-конвейере. Попытка одна: окна идут потоком, и на ретраи
        времени нет — не прошла, отдаём исходный текст."""
        if self.structured_llm:
            candidate = edit_structured_timeline(
                client, self.ollama_model, timeline,
                "Переведи каждый фрагмент речи на естественный русский язык, кириллицей. "
                "Передай смысл идиом. Сохрани незаконченные фразы, не дополняя их.",
                self.log, temperature=0)
            if candidate is not None and looks_like_russian(timeline_to_text(candidate)) \
                    and cyrillic_ratio(timeline_to_text(candidate)) >= 0.5:
                return candidate
            return timeline
        raw = chat(client, self.ollama_model,
                   system="Ответ должен быть на русском языке, без китайских символов.",
                   user=TRANSLATE_PROMPT.format(blocks_text=timeline_to_text(timeline)),
                   temperature=0.2, log=self.log)
        candidate = parse_llm_timeline(
            clean_response(extract_after_marker(raw, TRANSLATE_MARKER)))
        if not candidate:
            return timeline
        # allowed_lost обязателен: невосстановленный пропуск — законная
        # тишина в результате, без списка фильтр снимет его как выдуманный.
        candidate = filter_invented_pauses(candidate, pause_durations, self.log,
                                           allowed_lost=list(lost_durations))
        text = timeline_to_text(candidate)
        if cyrillic_ratio(text) >= 0.5 and looks_like_russian(text):
            return candidate
        print(f"[окно {self.chunk_idx}] перевод не прошёл проверку на русский — "
              f"озвучиваю исходный текст")
        return timeline

    def _synthesize(self, timeline):
        """Пересинтез восстановленного текста и отправка PCM на выход блока."""
        if not timeline:
            return

        if self.synthesizer is not None:
            pcm = self.synthesizer(timeline, self.voice)
        else:
            async def render():
                with tempfile.TemporaryDirectory(prefix="rt_tts_", ignore_cleanup_errors=True) as tmp:
                    pcm, _, _ = await render_timeline(
                        timeline, self.voice, 0, tmp, self.log)
                    return pcm

            pcm = asyncio.run(render())
        if not len(pcm):
            return
        speech = pcm.astype(np.float32) / 32768.0
        # Блок работает 1:1 по отсчётам: выход должен быть на частоте входа.
        # edge-tts всегда отдаёт 24 кГц, файл может быть другим.
        if self.sample_rate != AUDIO_RATE:
            speech = resample_poly(speech, self.sample_rate, AUDIO_RATE).astype(np.float32)
        if self.window_results is not None:
            self._window_stats.update(pcm_ready_at=time.monotonic(),
                                      pcm_samples=len(speech))
        self._publish_audio(speech)
        print(f"[окно {self.chunk_idx}] озвучено {len(speech) / self.sample_rate:.1f}с речи")

    @staticmethod
    def _chunk_gap_classifier(samples: np.ndarray, sample_rate: int,
                              margin: float = 0.35):
        """Классификатор пропусков по окну в памяти блока — общая
        реализация из `pipeline.py`, чтобы схемы не расходились."""
        return gap_classifier_from_samples(samples, sample_rate, margin=margin)

    def _recover_vad_onset(self, audio, segments, info):
        """Перепроверяет вырезанное VAD начало, если в нём есть голос."""
        first = segments[0]
        words = first.words or []
        if len(words) < 3 or not 0.5 <= first.start <= 1.5:
            return []
        if info.duration - info.duration_after_vad < 0.35:
            return []
        if phrase_pitch(audio[:round(first.start * WHISPER_SR)], WHISPER_SR) is None:
            return []

        try:
            alternate, _ = self.model.transcribe(audio, vad_filter=False, language=info.language,
                                                  **ASR_OPTIONS)
            retried = [word for segment in alternate for word in (segment.words or ())]
        except RuntimeError as exc:
            self.log.warning("Повторное распознавание начала окна не удалось: %s", exc)
            return []
        expected = [normalize_for_compare(word.word) for word in words[:3]]
        observed = [normalize_for_compare(word.word) for word in retried]
        for i in range(1, len(retried) - 2):
            anchor = retried[i]
            if observed[i:i+3] != expected or abs(anchor.start - words[0].start) > 0.25:
                continue
            prefix = retried[:i]
            if (prefix[-1].end > words[0].start + 0.04
                    or any(word.probability < WORD_CONFIDENCE or word.end <= word.start
                           for word in prefix)):
                return []
            combined = prefix + list(words)
            segments[0] = replace(first, start=prefix[0].start, words=combined,
                                  text="".join(word.word for word in combined))
            return prefix
        return []

    def _recognize_window(self, audio_chunk: np.ndarray):
        if self.sample_rate != WHISPER_SR:
            audio_chunk = resample_poly(audio_chunk, WHISPER_SR,
                                        self.sample_rate).astype(np.float32)
        segments, info = self.model.transcribe(audio_chunk, vad_filter=True,
                                               language=self.asr_language, **ASR_OPTIONS)
        segments = list(segments)
        if not segments:
            self.prev_text = ""
            if self.speaker_tracker is not None:
                self.speaker_tracker.reset_boundary()
            print(f"[окно {self.chunk_idx}] (тишина/нет речи)")
            return None
        speaker_split = None
        first_voice = self.voice
        onset_words = []
        if self.speaker_tracker is not None:
            first_voice = getattr(self.speaker_tracker, "timbre_voice", self.speaker_tracker.active)
            vad_start = segments[0].start
            onset_words = self._recover_vad_onset(audio_chunk, segments, info)
            speaker_split = self.speaker_tracker.word_splitter(
                segments, audio_chunk, WHISPER_SR, WORD_CONFIDENCE)
            if self.window_results is not None and hasattr(self.speaker_tracker, "decision"):
                self._window_stats["speaker_timbre"] = self.speaker_tracker.decision
            if onset_words and self.window_results is not None:
                self._window_stats["vad_onset"] = dict(original_start_s=vad_start,
                                                       recovered_start_s=onset_words[0].start,
                                                       recovered_words=len(onset_words))
        timeline = build_timeline(
            segments, pause_gap=2.5, conf_threshold=-0.8, word_conf_threshold=WORD_CONFIDENCE,
            log=self.log,
            gap_classifier=self._chunk_gap_classifier(audio_chunk, WHISPER_SR),
            speaker_split=speaker_split)

        cleaned = merge_duplicates(timeline)
        pause_durations = [t["duration"] for t in timeline if t["type"] == "pause"]
        lost_durations = [t["duration"] for t in timeline if t["type"] == "lost"]
        cleaned = filter_invented_pauses(cleaned, pause_durations, self.log,
                                         allowed_lost=lost_durations)

        return dict(timeline=cleaned, pause_durations=pause_durations, lost_durations=lost_durations,
                    language=info.language, first_voice=first_voice,
                    onset_text="".join(word.word for word in onset_words),
                    onset_end=onset_words[-1].end if onset_words else None,
                    speech_before=count_blocks(timeline)[0],
                    unclear=sum(t.get("unclear_words", 0) for t in timeline if t["type"] == "speech"),
                    lost_before=count_lost(cleaned))

    def _restore_window(self, window, client):
        cleaned = window["timeline"]
        lost_before = window["lost_before"]
        if self.use_llm and client is not None:
            restore_started = time.monotonic()
            before = timeline_to_text(cleaned)
            restored = self._restore_with_llm(client, cleaned, window["pause_durations"],
                                              window["lost_durations"])
            if window["onset_end"] is not None:
                prefix = normalize_for_compare(window["onset_text"]).split()
                if normalize_for_compare(timeline_to_text(restored)).split()[:len(prefix)] != prefix:
                    for i, item in enumerate(cleaned):
                        if item["type"] == "speech" and item["start"] < window["onset_end"]:
                            restored[i]["text"] = item["text"]
            cleaned = restored
            # По одному запросу на каждый пропуск, поэтому только с --use-llm.
            cleaned, filled = restore_gaps_with_llm(
                client, self.ollama_model, cleaned,
                lang_hint=f"Язык оригинала: {window['language']}." if window["language"] else "",
                log=self.log, prev_context=self.prev_text)
            if self.window_results is not None:
                self._window_stats.update(recovery_s=time.monotonic() - restore_started,
                                          marked_gaps=lost_before, filled_gaps=filled,
                                          text_changed=before != timeline_to_text(cleaned))
            if lost_before:
                print(f"[окно {self.chunk_idx}] пропусков восстановлено: "
                      f"{filled} из {lost_before}")
        return cleaned

    def _translate_window(self, timeline, pause_durations, client):
        if self.translate and client is not None:
            translated = self._translate_with_llm(
                client, timeline, pause_durations,
                lost_durations=[t["duration"] for t in timeline if t["type"] == "lost"])
            if self.window_results is not None:
                self._window_stats["translation_accepted"] = translated is not timeline
            return translated
        return timeline

    def _process_chunk(self, audio_chunk: np.ndarray, client):
        window = self._recognize_window(audio_chunk)
        if window is None:
            return 0
        cleaned = self._restore_window(window, client)
        # Контекст следующего окна остаётся на языке источника.
        spoken = " ".join(t["text"] for t in cleaned if t["type"] == "speech").strip()
        cleaned = self._translate_window(cleaned, window["pause_durations"], client)
        if self.speaker_tracker is not None:
            voice = window["first_voice"]
            for item in cleaned:
                if item["type"] == "speech":
                    voice = item.setdefault("tts_voice", voice)
            if self.window_results is not None:
                self._window_stats.update(
                    speaker_profiles_hz=dict(self.speaker_tracker.profiles),
                    synthesis_spans=[dict(start_s=t.get("start"), end_s=t.get("end"),
                                          voice=t["tts_voice"], restored_gap=t.get("restored_gap", False))
                                     for t in cleaned if t["type"] == "speech"])

        s_raw = window["speech_before"]
        s_clean, _ = count_blocks(cleaned)
        if self.window_results is not None:
            self._window_stats["speech_segments_before_recovery"] = s_raw
        print(f"[окно {self.chunk_idx}] сегментов: {s_raw} -> {s_clean} "
              f"(дублей объединено: {max(0, s_raw - s_clean)}, "
              f"неразобранных слов: {window['unclear']}, пропусков: {window['lost_before']})")
        if self.print_transcript:
            print(f"[окно {self.chunk_idx}] текст: {timeline_to_text(cleaned)!r}")

        # Хвост окна пойдёт контекстом для следующего.
        if spoken:
            self.prev_text = " ".join(spoken.split()[-40:])

        if self.speak:
            self._synthesize(cleaned)
        return s_clean


def build_flowgraph(args, model):
    tb = gr.top_block()

    ai_block = AIRestoreBlock(model, args.chunk_sec, use_llm=args.use_llm,
                              ollama_url=args.ollama_url,
                              ollama_model=args.ollama_model,
                              translate=args.translate,
                              speak=bool(args.speak or args.out_wav),
                              voice=args.voice, max_pending_windows=args.max_pending_windows,
                              overload_policy=args.overload_policy, structured_llm=args.structured_llm)

    if args.input_file:
        # Частота берётся из самого файла: при жёстких 24 кГц запись на
        # другой частоте разгоняется и речь в ней не распознаётся.
        file_rate = wav_sample_rate(args.input_file)
        if file_rate != AUDIO_RATE:
            print(f"Входной файл на {file_rate} Гц (тракт рассчитан на {AUDIO_RATE} Гц) — "
                  f"подстраиваю темп и ресемплинг под файл.")
        ai_block.set_input_rate(file_rate)
        src = blocks.wavfile_source(args.input_file, repeat=False)
        throttle = blocks.throttle(gr.sizeof_float, file_rate)
        tb.connect(src, throttle)
        chain_out = throttle
    else:
        if args.iq_file:
            file_source = blocks.file_source(gr.sizeof_gr_complex, args.iq_file, False)
            src = blocks.throttle(gr.sizeof_gr_complex, rf_frontend.samp_rate(args.mode))
            tb.connect(file_source, src)
        else:
            import osmosdr
            src = osmosdr.source(args="numchan=1")
            rf_frontend.tune_source(src, args.mode, args.freq, args.gain)
        chain_out = rf_frontend.build_chain(tb, src, args.mode,
                                            squelch_db=args.squelch_db, am_sideband=args.am_sideband)
    tb.connect(chain_out, ai_block)

    # Запись «до обработки»: тот же звук, что уходит в ИИ-блок. Нужна для
    # сравнения на слух — эфир не повторяется.
    if args.raw_wav:
        raw_rate = ai_block.sample_rate
        tb.connect(chain_out, blocks.wavfile_sink(
            args.raw_wav, 1, raw_rate,
            blocks.wavfile_format_t.FORMAT_WAV,
            blocks.wavfile_subformat_t.FORMAT_PCM_16))

    # Выходная ветка: слушать и/или записывать восстановленную речь.
    out_rate = ai_block.sample_rate
    if args.speak:
        tb.connect(ai_block, audio.sink(out_rate, "", True))
    if args.out_wav:
        tb.connect(ai_block, blocks.wavfile_sink(
            args.out_wav, 1, out_rate,
            blocks.wavfile_format_t.FORMAT_WAV,
            blocks.wavfile_subformat_t.FORMAT_PCM_16))
    if not args.speak and not args.out_wav:
        # Выход блока обязан быть подключён и в режиме «только текст».
        tb.connect(ai_block, blocks.null_sink(gr.sizeof_float))

    return tb, ai_block


def iq_duration_seconds(path: str, mode: str) -> float:
    """Длительность записи IQ: complex64 — это 8 байт на отсчёт."""
    return os.path.getsize(path) / 8.0 / rf_frontend.samp_rate(mode)


def wav_duration_seconds(path: str) -> float:
    import wave
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def wav_sample_rate(path: str) -> int:
    import wave
    with wave.open(path, "rb") as w:
        return w.getframerate()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-file", help="WAV-файл вместо живого приёма (офлайн-тест схемы)")
    ap.add_argument("--freq", type=float, help="частота приёма в Гц (живой RTL-SDR)")
    ap.add_argument("--mode", default="am", choices=sorted(rf_frontend.MODES),
                    help="вид модуляции при живом приёме: am — авиационная/КВ "
                    "радиосвязь (исходная тема НИР); nbfm — узкополосная ЧМ "
                    "голосовой связи; wbfm — вещательный диапазон 88–108 МГц. "
                    "Параметры ЧМ-режимов — в rf_frontend.py")
    ap.add_argument("--iq-file", help="файл IQ (complex64) вместо приёмника: "
                    "проверка приёмного тракта без физического приёмника")
    ap.add_argument("--am-sideband", choices=rf_frontend.AM_SIDEBANDS, default="am",
                    help="am — огибающая, usb/lsb — ручной выбор, auto — сравнение узких пиков")
    ap.add_argument("--squelch-db", type=float, default=None,
                    help="порог шумоподавителя ЧМ-тракта, дБ (по умолчанию — из "
                    "пресета режима). Выше порога — сигнал, ниже — цифровая "
                    "тишина вместо шипения, на котором Whisper выдумывает текст")
    ap.add_argument("--gain", type=float, default=20.0)
    ap.add_argument("--chunk-sec", type=float, default=8.0,
                    help="длительность окна обработки, с")
    ap.add_argument("--max-pending-windows", type=int, default=3,
                    help="предел числа ожидающих окон и готовых блоков озвучки")
    ap.add_argument("--overload-policy", choices=["drop_oldest", "drop_newest"],
                    default="drop_oldest", help="какие окна отбрасывать при переполнении")
    ap.add_argument("--structured-llm", action="store_true",
                    help="контроль ID и структуры блоков в JSON-ответах LLM")
    ap.add_argument("--stats-json", help="сохранить счётчики перегрузки и ожидания в JSON")
    ap.add_argument("--use-llm", action="store_true",
                    help="восстановление текста локальной языковой моделью")
    ap.add_argument("--translate", action="store_true",
                    help="переводить каждое окно на русский перед озвучкой (требует Ollama)")
    ap.add_argument("--speak", action="store_true",
                    help="выводить восстановленную речь на звуковую карту в реальном времени")
    ap.add_argument("--out-wav", help="записать восстановленную речь в WAV-файл")
    ap.add_argument("--raw-wav", help="записать ПРИНЯТЫЙ звук (до обработки, со "
                    "всеми помехами) — для прямого сравнения на слух с тем, "
                    "что выдал метод. Эфир не повторяется, поэтому без такой "
                    "записи сравнивать не с чем")
    ap.add_argument("--voice", default="ru-RU-DmitryNeural",
                    help="голос edge-tts для пересинтеза")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b",
                    help="модель для потокового режима. gemma3:4b быстрее и втрое "
                    "меньше и на стенде набирает те же 5/5, но в реальной схеме она "
                    "дописывает выдуманные реплики (один сегмент превратился в "
                    "четыре) — см. reports/model_benchmarks.json")
    ap.add_argument("--whisper-size", default="small",
                    help="для near-real-time лучше small/base, не large-v3")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--duration", type=float, default=60.0,
                    help="для живого приёма: сколько секунд слушать (офлайн-файл идёт до конца сам)")
    ap.add_argument("--drain-sec", type=float, default=30.0,
                    help="сколько секунд после конца входа ждать, пока доиграет "
                    "восстановленная речь (обработка отстаёт от входа на время инференса)")
    args = ap.parse_args()
    if args.am_sideband != "am" and (args.mode != "am" or args.input_file):
        ap.error("--am-sideband usb/lsb/auto требует АМ-режим и вход IQ")

    if args.max_pending_windows < 1 or args.chunk_sec <= 0:
        ap.error("--max-pending-windows и --chunk-sec должны быть положительными")

    if not args.input_file and not args.iq_file and args.freq is None:
        sys.exit("Укажите --input-file (звук), --iq-file (записанный эфир) "
                 "или --freq (живой приём).")

    logging.basicConfig(level=logging.ERROR)

    from faster_whisper import WhisperModel
    print("Загрузка Whisper...")
    model = WhisperModel(args.whisper_size, device=args.device, compute_type=args.compute_type)

    tb, ai_block = build_flowgraph(args, model)
    print("Схема запущена. Ctrl+C для остановки.")
    tb.start()
    try:
        if args.input_file:
            # Ждём длительность файла: throttle проигрывает его в реальном
            # времени, а tb.wait() с включённой звуковой картой не вернётся.
            time.sleep(wav_duration_seconds(args.input_file) + 1.0)
        elif args.iq_file:
            time.sleep(iq_duration_seconds(args.iq_file, args.mode) + 1.0)
        else:
            time.sleep(args.duration)
    except KeyboardInterrupt:
        pass

    # Без этого теряется хвост короче окна и последние окна не успевают
    # доработать: речь не попадает ни в колонки, ни в файл.
    ai_block.flush()
    deadline = time.time() + args.drain_sec
    while time.time() < deadline and not ai_block.idle():
        time.sleep(0.3)

    tb.stop()
    tb.wait()
    if args.stats_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats_json)), exist_ok=True)
        with open(args.stats_json, "w", encoding="utf-8") as stream:
            json.dump(ai_block.queue_stats(), stream, ensure_ascii=False, indent=2)
    if args.out_wav:
        print(f"Восстановленная речь записана: {args.out_wav}")


if __name__ == "__main__":
    main()
