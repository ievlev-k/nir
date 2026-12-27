"""Сравнить окна 4 и 8 с в GNU Radio на одном AM WAV в реальном темпе."""

import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from types import SimpleNamespace
import wave

import numpy as np
from gnuradio import gr
from scipy.signal import resample_poly

from nir.llm import ollama_chat
from nir.runmeta import ollama_version, run_meta
from recordings.kiwi_live_am import AudioProbe, OLLAMA_URL, SpeechOutput, finish_ai
from recordings.realtime_ai_receiver import AIRestoreBlock, AUDIO_RATE, WHISPER_SR
from recordings.windows_tts import synthesize


WINDOWS = (4, 8)
OLLAMA_MODEL = "qwen2.5:7b"
VOICE = "Microsoft Zira Desktop"


class PacedAudioSource(gr.sync_block):
    def __init__(self, samples):
        super().__init__(name="Paced AM audio", in_sig=None, out_sig=[np.float32])
        self.samples = samples
        self.cursor = 0
        self.started_at = None
        self.eof_at = None
        self.set_max_noutput_items(480)

    def work(self, input_items, output_items):
        if self.started_at is None:
            self.started_at = time.monotonic()
        delay = self.started_at + self.cursor / AUDIO_RATE - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if self.cursor == len(self.samples):
            self.eof_at = time.monotonic()
            return -1
        out = output_items[0]
        batch = self.samples[self.cursor:self.cursor + len(out)]
        out[:len(batch)] = batch
        self.cursor += len(batch)
        return len(batch)


def replay(samples, model, window_s, second_voice=None, *, speaker_embedding=None,
           synthesizer=synthesize):
    source = PacedAudioSource(samples)
    engine = AIRestoreBlock(
        model=model, chunk_sec=window_s, sample_rate=AUDIO_RATE, use_llm=True,
        ollama_url=OLLAMA_URL, ollama_model=OLLAMA_MODEL, speak=True, voice=VOICE,
        synthesizer=synthesizer, collect_window_stats=True, print_transcript=False,
        separate_audio_output=True, second_voice=second_voice,
        speaker_embedding=speaker_embedding)
    output = SpeechOutput(engine, source)
    probe = AudioProbe("Synthesized PCM probe")
    input_graph = gr.top_block()
    speech_graph = gr.top_block()
    input_graph.connect(source, engine)
    speech_graph.connect(output, probe)
    try:
        speech_graph.start()
        input_graph.start()
        input_graph.wait()
        output.finish_input()
        speech_graph.wait()
        ended_at = time.monotonic()
    finally:
        input_graph.stop()
        input_graph.wait()
        speech_graph.stop()
        speech_graph.wait()

    args = SimpleNamespace(restore_tts=True, chunk_sec=window_s, compute_type="float16",
                           second_voice=second_voice)
    timings = finish_ai(engine, model, args, source.started_at, source.eof_at)
    windows = timings["windows"]
    for window in windows:
        window["before_input_eof"] = window.pop("before_iq_eof")
    ready = [w for w in windows if w["pcm_samples"]]
    generated_samples = sum(w["pcm_samples"] for w in ready)
    full_windows, tail_samples = divmod(len(samples), engine.chunk_len)
    if (source.cursor != len(samples) or output.final_input_samples != tail_samples
            or timings["queue"]["received_windows"] != full_windows + bool(tail_samples)
            or len(engine.buffer) or probe.samples != output.samples):
        raise RuntimeError("GNU Radio пропустил часть входного или выходного потока")
    return dict(
        windows=windows, queue=timings["queue"], first_pcm_ready_s=(
            ready[0]["pcm_ready_after_start_s"] if ready else None),
        first_sound_s=(
            probe.first_audio_at - source.started_at if probe.first_audio_at is not None else None),
        input_frames=source.cursor, input_playback_s=source.eof_at - source.started_at,
        full_windows=full_windows, input_tail_samples=tail_samples,
        input_tail_s=tail_samples / AUDIO_RATE,
        dropped_window_sequences=engine.dropped_window_sequences,
        pcm_blocks_ready=len(ready), pcm_blocks_fully_output=engine.output_blocks_completed,
        pcm_samples_generated=generated_samples, pcm_samples_output=engine.output_samples,
        pcm_samples_output_after_eof=output.pcm_after_eof,
        drain_s=ended_at - source.eof_at)


def summarize(trials):
    windows = [window for trial in trials for window in trial["windows"]]
    tails = [window for window in windows if window["partial"]]
    summary = dict(
        full_windows=sum(trial["full_windows"] for trial in trials),
        submitted_partial_windows=sum(bool(trial["input_tail_samples"]) for trial in trials),
        processed_partial_windows=len(tails),
        partial_windows_with_pcm=sum(bool(w["pcm_samples"]) for w in tails),
        processed_windows=len(windows),
        dropped_windows=sum(trial["queue"]["dropped_windows"] for trial in trials),
        processing_errors=sum(w["error"] is not None for w in windows),
        windows_without_pcm=sum(not w["pcm_samples"] for w in windows),
        pcm_blocks_ready=sum(trial["pcm_blocks_ready"] for trial in trials),
        pcm_blocks_fully_output=sum(trial["pcm_blocks_fully_output"] for trial in trials),
        dropped_output_blocks=sum(trial["queue"]["dropped_output_blocks"] for trial in trials),
        pcm_samples_generated=sum(trial["pcm_samples_generated"] for trial in trials),
        pcm_samples_output=sum(trial["pcm_samples_output"] for trial in trials),
        max_queue_s=max(trial["queue"]["max_queue_wait_s"] for trial in trials))
    for key in ("first_sound_s", "first_pcm_ready_s", "drain_s"):
        values = [trial[key] for trial in trials if trial[key] is not None]
        summary[key] = dict(min=min(values), median=median(values), max=max(values)) if values else None
    ready = [w["pcm_ready_after_enqueue_s"] for w in windows if w["pcm_samples"]]
    summary["pcm_ready_after_enqueue_median_s"] = median(ready) if ready else None
    return summary


def evaluate(path, repeats, second_voice=None):
    from faster_whisper import WhisperModel

    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (AUDIO_RATE, 1, 2):
            raise ValueError(f"Ожидается моно WAV PCM16, {AUDIO_RATE} Гц")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
    if len(samples) < max(WINDOWS) * AUDIO_RATE:
        raise ValueError("Нужно хотя бы одно полное 8-секундное окно")
    samples /= 32768

    ollama = ollama_version(OLLAMA_URL)
    if not ollama or not ollama_chat(OLLAMA_URL, OLLAMA_MODEL, "", "Reply only with OK.",
                                    temperature=0, timeout=90):
        raise RuntimeError("Локальная Ollama не ответила во время прогрева")
    model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    if model.model.compute_type != "float16":
        raise RuntimeError("Whisper не запущен с фактическим float16")
    # Прогрев инференса Whisper вне измеряемого интервала.
    warmup = resample_poly(samples[:min(WINDOWS) * AUDIO_RATE], WHISPER_SR, AUDIO_RATE)
    list(model.transcribe(warmup, vad_filter=True, word_timestamps=True)[0])

    trials = {window: [] for window in WINDOWS}
    schedule = [WINDOWS if i % 2 == 0 else WINDOWS[::-1] for i in range(repeats)]
    for pair, order in enumerate(schedule, 1):
        for window in order:
            print(f"[повтор {pair}/{repeats}] окно {window} с", flush=True)
            trials[window].append(dict(pair=pair, **replay(samples, model, window, second_voice)))

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.strip()
    return dict(
        meta=run_meta(method="gnuradio_paced_am_wav_restore_tts_windows", gnuradio=gr.version(),
                      whisper="small", device=model.model.device, compute_type=model.model.compute_type,
                      faster_whisper=version("faster-whisper"), ctranslate2=version("ctranslate2"),
                      ollama=ollama, ollama_model=OLLAMA_MODEL, tts="Windows System.Speech",
                      voice=VOICE, second_voice=second_voice, gpu=gpu),
        input=dict(path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   sample_rate_hz=AUDIO_RATE, frames=len(samples), duration_s=len(samples) / AUDIO_RATE),
        settings=dict(windows_s=WINDOWS, pairs=repeats, schedule_s=schedule,
                      input="demodulated AM PCM replayed at 1x",
                      incomplete_window="submitted at EOF with its original length",
                      first_sound="from first input frame to output PCM above 1e-4 at GNU Radio probe",
                      audio_recorded=False, sound_card=False),
        results={window: dict(trials=rows, summary=summarize(rows)) for window, rows in trials.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--second-voice", help="второй локальный голос для разделения говорящих")
    parser.add_argument("--out", type=Path, default=Path("reports/stream_restore_tts_tail_eval.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должен быть положительным")
    with redirect_stdout(sys.stderr):
        report = evaluate(args.input, args.repeats, args.second_voice)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
