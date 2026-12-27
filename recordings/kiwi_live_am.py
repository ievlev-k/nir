"""Подать сетевой IQ KiwiSDR в АМ-тракт GNU Radio через канал stdout."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import threading
import time
import wave
from statistics import median
from pathlib import Path
from importlib.metadata import version

import numpy as np
from gnuradio import analog, blocks, gr
from gnuradio.filter import pfb

from nir.runmeta import ollama_version, run_meta
from recordings import rf_frontend as rf


WAV_HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")
AUDIO_OUTPUT_GAIN = 0.5
OLLAMA_URL = "http://127.0.0.1:11434"


def read_iq_rate(stream):
    """Читает только заголовок KiwiClient. Длина его data условна."""
    header = stream.read(WAV_HEADER.size)
    if len(header) != WAV_HEADER.size:
        raise ValueError("KiwiClient не передал заголовок IQ")
    riff, _, wave_id, fmt, size, encoding, channels, rate, _, align, bits, data, _ = (
        WAV_HEADER.unpack(header))
    if (riff, wave_id, fmt, size, encoding, channels, align, bits, data) != (
            b"RIFF", b"WAVE", b"fmt ", 16, 1, 2, 4, 16, b"data"):
        raise ValueError("KiwiClient должен выдавать PCM16 с каналами I и Q")
    return rate


class IQPipeSource(gr.sync_block):
    def __init__(self, stream):
        super().__init__(name="KiwiSDR IQ pipe", in_sig=None, out_sig=[np.complex64])
        self.stream = stream
        self.samples = 0
        self.first_iq_at = None
        self.eof_at = None
        self.partial_sample = False

    def work(self, input_items, output_items):
        out = output_items[0]
        data = self.stream.read(min(len(out), 512) * 4)
        if len(data) % 4:
            self.partial_sample = True
            return -1
        if not data:
            self.eof_at = time.monotonic()
            return -1
        if self.first_iq_at is None:
            self.first_iq_at = time.monotonic()
        iq = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
        out[:len(iq)].real = iq[:, 0] / np.float32(32768)
        out[:len(iq)].imag = iq[:, 1] / np.float32(32768)
        self.samples += len(iq)
        return len(iq)


class AudioProbe(gr.sync_block):
    def __init__(self, name="AM audio probe", *, inspect=None):
        super().__init__(name=name, in_sig=[np.float32], out_sig=None)
        self.samples = 0
        self.peak = 0.0
        self.first_audio_at = None
        self.inspect = inspect

    def work(self, input_items, output_items):
        audio = input_items[0]
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-4 and self.first_audio_at is None:
            self.first_audio_at = time.monotonic()
        self.peak = max(self.peak, peak)
        self.samples += len(audio)
        if self.inspect is not None:
            self.inspect(audio)
        return len(audio)


class SpeechOutput(gr.sync_block):
    """Источник PCM с собственным тактом, продолжающий работу после EOF."""

    def __init__(self, ai_block, input_source, stop_requested=None):
        super().__init__(name="AI speech output", in_sig=None, out_sig=[np.float32])
        self.ai_block = ai_block
        self.input_source = input_source
        self.stop_requested = stop_requested
        self._input_finished = threading.Event()
        self.samples = 0
        self.pcm_after_eof = 0
        self.final_input_samples = 0
        self.started_at = None
        self.set_max_noutput_items(480)

    def finish_input(self):
        """Вызывать после завершения входного графа, пока выход ещё работает."""
        if self._input_finished.is_set():
            return
        self.final_input_samples = self.ai_block.flush(min_sec=0, wait_for_slot=True)
        self._input_finished.set()

    def work(self, input_items, output_items):
        if (self._input_finished.is_set() and self.stop_requested is not None
                and self.stop_requested.is_set()):
            return -1
        if self.started_at is None:
            self.started_at = time.monotonic()
        scheduled_at = self.started_at + self.samples / self.ai_block.sample_rate
        delay = scheduled_at - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if self._input_finished.is_set() and self.ai_block.idle():
            return -1

        after_eof = self.input_source.eof_at is not None
        out = output_items[0]
        pcm_count = self.ai_block.write_audio(out)
        if after_eof:
            self.pcm_after_eof += pcm_count
        self.samples += len(out)
        return len(out)


def kiwi_client_command(args):
    return [sys.executable, "-u", str(args.kiwiclient), "-s", args.host, "-p", str(args.port),
            "-f", str(args.frequency_khz), "-m", "iq", "-L", "-5000", "-H", "5000",
            "--nc", "--nc-wav", "--quiet", "--user", "NIR AM receive test",
            "--time-limit", str(args.seconds), "--socket-timeout", "5",
            "--connect-retries", "1", "--busy-retries", "1"]


def normalized_iq(graph, stream):
    fs = read_iq_rate(stream)
    am = rf.preset("am")
    if fs < 2 * am["chan_cutoff"]:
        raise ValueError(f"Недостаточная частота дискретизации IQ: {fs} Гц")
    source = IQPipeSource(stream)
    resampler = pfb.arb_resampler_ccf(am["samp_rate"] / fs)
    rotator = blocks.rotator_cc(-2 * math.pi * am["freq_offset"] / am["samp_rate"])
    graph.connect(source, resampler, rotator)
    return source, rotator, fs


def receive(args, *, inspect_demodulated=None, inspect_synthesized=None,
            synthesizer=None, stop_requested=None):
    translate = getattr(args, "translate", False)
    sideband = getattr(args, "am_sideband", "am")
    selector = (rf.SidebandSelector(rf.quad_rate("am"), rf.preset("am")["audio_pass"])
                if sideband == "auto" else None)
    ai_block = None
    model = None
    ollama = "unused"
    output_probe = None
    speaker_embedding = None
    speaker_model = getattr(args, "speaker_embedding_model", None)
    if speaker_model is not None:
        from nir.speaker_timbre import load_speaker_embedding

        speaker_embedding = load_speaker_embedding(speaker_model)
    if args.restore_tts:
        from nir.llm import ollama_chat
        from recordings.windows_tts import synthesize

        ollama = ollama_version(OLLAMA_URL)
        if not ollama:
            raise RuntimeError("Для восстановления запустите локальную Ollama на порту 11434")
        # Прогрев модели до открытия слота на общественном приёмнике.
        if not ollama_chat(OLLAMA_URL, args.ollama_model, "", "Reply only with OK.",
                           temperature=0, timeout=90):
            raise RuntimeError("Локальная Ollama не ответила во время прогрева")
        if synthesizer is None:
            synthesizer = synthesize
        if args.second_voice:
            synthesizer([dict(type="speech", text="Voice check.", tts_voice=voice)
                         for voice in (args.tts_voice, args.second_voice)], args.tts_voice)

    if args.asr or args.restore_tts:
        from faster_whisper import WhisperModel
        from recordings.realtime_ai_receiver import AIRestoreBlock

        model = WhisperModel(args.whisper_size, device="cuda", compute_type=args.compute_type)
        ai_block = AIRestoreBlock(model=model, chunk_sec=args.chunk_sec, sample_rate=rf.AUDIO_RATE,
                                  use_llm=args.restore_tts, ollama_url=OLLAMA_URL,
                                  ollama_model=args.ollama_model, speak=args.restore_tts,
                                  voice=args.tts_voice, synthesizer=synthesizer,
                                  second_voice=args.second_voice,
                                  speaker_embedding=speaker_embedding,
                                  collect_window_stats=True,
                                  translate=translate, structured_llm=translate,
                                  print_transcript=translate or not args.restore_tts,
                                  separate_audio_output=args.restore_tts)
    if stop_requested is not None and stop_requested.is_set():
        return None

    started = time.monotonic()
    with subprocess.Popen(kiwi_client_command(args), stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE) as client:
        # Ограничивает ожидание заголовка и освобождает чтение при зависании клиента.
        watchdog = threading.Timer(args.seconds + 20, client.kill)
        watchdog.start()
        if stop_requested is not None:
            def cancel_on_stop():
                while client.poll() is None:
                    if stop_requested.wait(0.1):
                        client.terminate()
                        return

            threading.Thread(target=cancel_on_stop, daemon=True).start()
        try:
            with client.stdout as stream:
                graph = gr.top_block()
                source, rotator, fs = normalized_iq(graph, stream)
                audio = rf.build_chain(graph, rotator, "am", squelch_db=-100, log=lambda _: None,
                                       am_sideband=sideband, selector=selector)
                level = blocks.multiply_const_ff(AUDIO_OUTPUT_GAIN)
                limit = analog.rail_ff(-1.0, 32767 / 32768)
                probe = AudioProbe(inspect=inspect_demodulated)
                speech_graph = None
                # Ограничиваем пики после детектора перед WAV или распознаванием.
                graph.connect(audio, level, limit, probe)
                if ai_block is not None:
                    if args.restore_tts:
                        output_probe = AudioProbe("Synthesized audio probe", inspect=inspect_synthesized)
                        speech_output = SpeechOutput(ai_block, source, stop_requested)
                        speech_graph = gr.top_block()
                        speech_graph.connect(speech_output, output_probe)
                        if args.play:
                            from gnuradio import audio as audio_io

                            playback = audio_io.sink(rf.AUDIO_RATE)
                            speech_graph.connect(speech_output, playback)
                        graph.connect(limit, ai_block)
                    else:
                        sink = blocks.null_sink(gr.sizeof_float)
                        graph.connect(limit, ai_block, sink)
                else:
                    sink = blocks.wavfile_sink(
                        str(args.out_wav), 1, rf.AUDIO_RATE, blocks.wavfile_format_t.FORMAT_WAV,
                        blocks.wavfile_subformat_t.FORMAT_PCM_16)
                    graph.connect(limit, sink)
                try:
                    if speech_graph is not None:
                        speech_graph.start()
                    graph.start()
                    graph.wait()
                    if stop_requested is not None and stop_requested.is_set():
                        return None
                    if speech_graph is not None:
                        speech_output.finish_input()
                        speech_graph.wait()
                        speech_ended_at = time.monotonic()
                    elif ai_block is not None:
                        ai_block.flush(min_sec=0, wait_for_slot=True)
                except KeyboardInterrupt:
                    client.terminate()
                    raise
                finally:
                    graph.stop()
                    graph.wait()
                    if speech_graph is not None:
                        speech_graph.stop()
                        speech_graph.wait()
                    if ai_block is None:
                        sink.close()
            exit_code = client.wait(timeout=5)
            if stop_requested is not None and stop_requested.is_set():
                return None
            if exit_code != 0:
                raise RuntimeError("KiwiClient завершился с ошибкой")
        finally:
            watchdog.cancel()
            if client.poll() is None:
                client.terminate()

    if source.partial_sample or source.samples < fs * args.seconds / 2 or not probe.first_audio_at:
        raise RuntimeError("Не получен достаточно длинный корректный IQ-поток с выходом звука")
    audio_before_eof = source.eof_at is not None and probe.first_audio_at < source.eof_at
    if not audio_before_eof:
        raise RuntimeError("Демодулированный звук не появился до окончания IQ-потока")
    if ai_block is None:
        with wave.open(str(args.out_wav), "rb") as stream:
            if stream.getnframes() != probe.samples:
                raise RuntimeError("Выходной WAV не содержит все обработанные отсчёты")

    method = ("kiwisdr_live_am_restore_tts" if args.restore_tts else
              "kiwisdr_live_am_asr" if args.asr else "kiwisdr_live_am_stdout")
    report = dict(meta=run_meta(method=method, gnuradio=gr.version(), ollama=ollama),
                receiver=args.host, port=args.port, frequency_khz=args.frequency_khz,
                mode="AM envelope" if sideband == "am" else f"AM {sideband.upper()}",
                source="KiwiClient stdout / PCM16 IQ", requested_s=args.seconds,
                input_sample_rate_hz=fs, iq_samples=source.samples, iq_seconds=source.samples / fs,
                output_wav=args.out_wav.as_posix() if args.out_wav else None,
                audio_sample_rate_hz=rf.AUDIO_RATE,
                audio_samples=probe.samples, audio_seconds=probe.samples / rf.AUDIO_RATE,
                audio_output_gain=AUDIO_OUTPUT_GAIN, audio_peak=probe.peak,
                first_iq_after_start_s=source.first_iq_at - started,
                first_audio_after_start_s=probe.first_audio_at - started,
                iq_eof_after_start_s=source.eof_at - started, audio_before_iq_end=audio_before_eof)
    if selector is not None:
        report["sideband_selection"] = selector.stats()
    if ai_block is not None:
        timings = finish_ai(ai_block, model, args, started, source.eof_at)
        report["asr"] = timings
        report["meta"].update(whisper=args.whisper_size, faster_whisper=version("faster-whisper"),
                              ctranslate2=version("ctranslate2"))
        if args.restore_tts:
            report["meta"].update(ollama_model=args.ollama_model, tts="Windows System.Speech",
                                  translate_to_ru=translate)
            if speaker_model is not None:
                report["meta"].update(sherpa_onnx=version("sherpa-onnx"),
                                      speaker_embedding=speaker_model.name,
                                      speaker_embedding_sha256=hashlib.sha256(
                                          speaker_model.read_bytes()).hexdigest())
            timings.update(synthesized_audio_stats(ai_block, output_probe, probe, source,
                                                  timings["windows"], started, args))
            if output_probe.samples != speech_output.samples:
                raise RuntimeError("Выход GNU Radio не получил все отсчёты потока озвучки")
            timings.update(final_partial_input_samples=speech_output.final_input_samples,
                           pcm_samples_after_iq_eof=speech_output.pcm_after_eof,
                           drain_after_iq_eof_s=speech_ended_at - source.eof_at)
    return report


def finish_ai(block, model, args, started, iq_eof):
    tail_s = len(block.buffer) / block.sample_rate
    # Учитываем все окна, переданные в обработку к завершению входа.
    deadline = time.monotonic() + 15
    stats = block.queue_stats()
    while stats["inflight_windows"] and time.monotonic() < deadline:
        time.sleep(0.05)
        stats = block.queue_stats()
    if stats["inflight_windows"]:
        raise RuntimeError("ИИ-блок не завершил обработку очереди")
    results = list(block.window_results)
    windows = [
        dict(sequence=row["sequence"], audio_s=row["audio_s"],
             queue_s=row["started_at"] - row["queued_at"],
             processing_s=row["finished_at"] - row["started_at"],
             finished_after_start_s=row["finished_at"] - started,
             before_iq_eof=row["finished_at"] < iq_eof,
             partial=row["audio_s"] < block.chunk_len / block.sample_rate,
             speech_segments=row["speech_segments"], error=row["error"])
        for row in results
    ]
    if args.restore_tts:
        for result, row in zip(windows, results):
            ready = row.get("pcm_ready_at")
            result.update(
                queued_after_start_s=row["queued_at"] - started,
                recovery_s=row.get("recovery_s"), marked_gaps=row.get("marked_gaps"),
                filled_gaps=row.get("filled_gaps"), text_changed=row.get("text_changed"),
                speech_segments_before_recovery=row.get("speech_segments_before_recovery"),
                recovery_fallback=row.get("recovery_fallback"),
                pcm_samples=row.get("pcm_samples", 0),
                pcm_ready_after_start_s=None if ready is None else ready - started,
                pcm_ready_after_enqueue_s=None if ready is None else ready - row["queued_at"])
            if getattr(args, "translate", False):
                result["translation_accepted"] = row.get("translation_accepted")
            if getattr(args, "second_voice", None):
                result.update(speech_voice_spans=row.get("synthesis_spans", []),
                              speaker_profiles_hz=row.get("speaker_profiles_hz"),
                              vad_onset=row.get("vad_onset"))
                if "speaker_timbre" in row:
                    result["speaker_timbre"] = row["speaker_timbre"]
    return dict(window_s=args.chunk_sec, requested_compute_type=args.compute_type,
                device=model.model.device, effective_compute_type=model.model.compute_type,
                language_detection="per window", tail_s=tail_s,
                windows=windows, queue=stats)


def synthesized_audio_stats(block, output, demod, source, windows, started, args):
    ready = [row for row in windows if row["pcm_samples"]]
    ready_first = ready[0]["pcm_ready_after_start_s"] if ready else None
    waits = [row["pcm_ready_after_enqueue_s"] for row in ready]
    unfinished = set(range(1, block.queue_stats()["received_windows"] + 1))
    unfinished.difference_update(block.dropped_window_sequences)
    unfinished.difference_update(row["sequence"] for row in windows)
    return dict(
        restoration=True, tts_voice=args.tts_voice, second_voice=args.second_voice,
        playback_enabled=args.play,
        dropped_window_sequences=block.dropped_window_sequences,
        unfinished_window_sequences=sorted(unfinished),
        pcm_blocks_ready=len(ready),
        pcm_blocks_ready_before_iq_end=sum(
            row["pcm_ready_after_start_s"] < source.eof_at - started for row in ready),
        pcm_blocks_fully_output=block.output_blocks_completed,
        pcm_block_partially_output_at_end=bool(len(block.pending)),
        pcm_samples_generated=sum(row["pcm_samples"] for row in ready),
        pcm_samples_on_output=block.output_samples,
        pcm_seconds_generated=sum(row["pcm_samples"] for row in ready) / rf.AUDIO_RATE,
        pcm_seconds_on_output=block.output_samples / rf.AUDIO_RATE,
        synthesized_output_peak=output.peak,
        first_pcm_ready_after_start_s=ready_first,
        first_pcm_ready_after_demod_audio_s=(
            None if ready_first is None else ready_first - (demod.first_audio_at - started)),
        first_sound_after_demod_audio_s=(
            None if output.first_audio_at is None else output.first_audio_at - demod.first_audio_at),
        first_sound_before_iq_end=(
            output.first_audio_at is not None and output.first_audio_at < source.eof_at),
        pcm_ready_after_enqueue_s=dict(min=min(waits), median=median(waits), max=max(waits))
        if waits else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kiwiclient", required=True, type=Path, help="путь к kiwirecorder.py")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8073)
    parser.add_argument("--frequency-khz", required=True, type=float)
    parser.add_argument("--am-sideband", choices=rf.AM_SIDEBANDS, default="am")
    parser.add_argument("--seconds", type=float, default=15)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out-wav", type=Path)
    output.add_argument("--asr", action="store_true", help="потоковое распознавание в консоль без WAV")
    output.add_argument("--restore-tts", action="store_true",
                        help="восстановить и озвучить речь локально в памяти (Windows)")
    parser.add_argument("--play", action="store_true", help="подать озвучку на звуковую карту")
    parser.add_argument("--translate", action="store_true", help="перевести восстановленную речь на русский")
    parser.add_argument("--tts-voice")
    parser.add_argument("--second-voice", help="второй локальный голос для разделения говорящих")
    parser.add_argument("--speaker-embedding-model", type=Path,
                        help="локальная модель CAM++ ONNX для сверки тембра")
    parser.add_argument("--ollama-model", default="qwen2.5:7b")
    parser.add_argument("--chunk-sec", type=float, default=4.0)
    parser.add_argument("--whisper-size", default="small")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds должно быть положительным числом")
    if not math.isfinite(args.chunk_sec) or args.chunk_sec < 1 / rf.AUDIO_RATE:
        parser.error("--chunk-sec должно вмещать хотя бы один аудиоотсчёт")
    if not args.kiwiclient.is_file():
        parser.error("Укажите существующий файл kiwirecorder.py")
    if args.play and not args.restore_tts:
        parser.error("--play требует --restore-tts")
    if args.translate and not args.restore_tts:
        parser.error("--translate требует --restore-tts")
    if not args.tts_voice:
        args.tts_voice = "Microsoft Irina Desktop" if args.translate else "Microsoft Zira Desktop"
    if args.second_voice and (not args.restore_tts or
                              args.second_voice.casefold() == args.tts_voice.casefold()):
        parser.error("--second-voice требует --restore-tts и два разных голоса")
    if args.speaker_embedding_model and (not args.second_voice or not args.speaker_embedding_model.is_file()):
        parser.error("--speaker-embedding-model требует --second-voice и существующий файл ONNX")
    try:
        report = receive(args)
    except (OSError, EOFError, ValueError, RuntimeError, wave.Error, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"Ошибка подключения KiwiSDR: {str(exc) or type(exc).__name__}\n")
    result = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
