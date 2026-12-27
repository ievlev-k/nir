"""Сравнение окон и типа вычислений ASR без SDR, LLM и озвучивания."""
import argparse
import hashlib
import json
import random
import subprocess
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

from nir.metrics import _align_counts
from nir.audio_io import decode_audio_to_pcm
from nir.runmeta import run_meta
from recordings.rf_frontend import AUDIO_RATE

WHISPER_RATE = 16_000
WINDOWS = (4, 8, 12)
COMPUTE_TYPES = ("float16", "int8_float16")
MIN_TAIL_S = 1
ASR_OPTIONS = dict(condition_on_previous_text=False, temperature=0.0,
                   vad_filter=True, word_timestamps=True)
AIR_FILES = ("Универ на англе.wav", "08_09_23_52.wav")


def input_cases():
    root = Path("data/testdata")
    tracks = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["tracks"]
    for channel in ("clean", "am"):
        for track in tracks:
            yield channel, root / track[f"{channel}_wav"], track["reference_text"]
    for name in AIR_FILES:
        yield "air", Path("data/new_records") / name, None


def transcribe_chunk(model, samples):
    ratio = Fraction(WHISPER_RATE, AUDIO_RATE)
    if ratio != 1:
        samples = resample_poly(samples, ratio.numerator, ratio.denominator)
    segments, _ = model.transcribe(samples, **ASR_OPTIONS)
    return "".join(segment.text for segment in segments).strip()


def replay_track(model, samples, window_s):
    """Замер ASR с расчётом задержки одного работника при потоке в темпе записи."""
    windows = []
    texts = []
    worker_free_s = 0.0
    step = window_s * AUDIO_RATE
    for start in range(0, len(samples), step):
        chunk = samples[start:start + step]
        if len(chunk) < MIN_TAIL_S * AUDIO_RATE:
            break
        begin_s = start / AUDIO_RATE
        duration_s = len(chunk) / AUDIO_RATE
        ready_s = begin_s + duration_s
        queue_s = max(0.0, worker_free_s - ready_s)
        t0 = perf_counter()
        text = transcribe_chunk(model, chunk)
        asr_s = perf_counter() - t0
        worker_free_s = max(worker_free_s, ready_s) + asr_s
        windows.append(dict(start_s=begin_s, audio_s=duration_s, asr_s=asr_s,
                            queue_s=queue_s, start_to_text_s=worker_free_s - begin_s,
                            has_text=bool(text)))
        texts.append(text)
    return windows, " ".join(text for text in texts if text)


def accuracy(reference, hypothesis):
    subs, dels, ins, count = _align_counts(reference, hypothesis)
    return dict(substitutions=subs, deletions=dels, insertions=ins, reference_words=count,
                wer=(subs + dels + ins) / count)


def summarize(trials, window_s):
    result = {}
    for channel in ("clean", "am", "air", "all"):
        cases = [case for run in trials for case in run
                 if channel == "all" or case["channel"] == channel]
        full = [w for case in cases for w in case["windows"] if w["audio_s"] == window_s]
        words = sum(case.get("accuracy", {}).get("reference_words", 0) for case in cases)
        errors = sum(sum(metrics[k] for k in ("substitutions", "deletions", "insertions"))
                     for case in cases if (metrics := case.get("accuracy")) is not None)
        row = dict(full_windows=len(full), scored_words_all_repeats=words or None,
                   word_errors_all_repeats=errors if words else None, wer=errors / words if words else None,
                   rtf=sum(w["asr_s"] for c in cases for w in c["windows"]) /
                       sum(w["audio_s"] for c in cases for w in c["windows"]),
                   max_modeled_queue_s=max(w["queue_s"] for c in cases for w in c["windows"]),
                   skipped_tail_audio_s=sum(c["skipped_tail_audio_s"] for c in cases))
        for metric in ("asr_s", "start_to_text_s"):
            row.update({f"{metric}_p{q}": float(np.percentile([w[metric] for w in full], q))
                        for q in (50, 95)})
        result[channel] = row
    return result


def evaluate(repeats):
    import ctranslate2
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model

    snapshot = Path(download_model("small", local_files_only=True))
    available = ctranslate2.get_supported_compute_types("cuda")
    if not set(COMPUTE_TYPES) <= available:
        raise RuntimeError(f"Доступные типы вычислений CUDA: {sorted(available)}")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.strip()
    inputs = []
    for channel, path, reference in input_cases():
        pcm, _ = decode_audio_to_pcm(str(path), AUDIO_RATE)
        inputs.append((dict(channel=channel, path=path.as_posix(), audio_s=len(pcm) / AUDIO_RATE,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                       pcm.astype(np.float32) / 32768, reference))

    profiles = {}
    models = {}
    for compute in COMPUTE_TYPES:
        t0 = perf_counter()
        model = WhisperModel(str(snapshot), device="cuda", compute_type=compute)
        profiles[compute] = dict(load_s=perf_counter() - t0, window_results={})
        models[compute] = model
    rng = random.Random(42)
    schedule = [(compute, window) for compute in COMPUTE_TYPES for window in WINDOWS]
    for _ in range(repeats):
        rng.shuffle(schedule)
        for compute, window in schedule:
            model = models[compute]
            # Прогрев совпадает по длительности с текущей конфигурацией.
            transcribe_chunk(model, inputs[0][1][:window * AUDIO_RATE])
            cases = []
            for entry, audio, reference in inputs:
                windows, text = replay_track(model, audio, window)
                skipped = entry["audio_s"] - sum(w["audio_s"] for w in windows)
                case = dict(**entry, skipped_tail_audio_s=max(0., skipped), windows=windows)
                if reference is not None:
                    case.update(accuracy=accuracy(reference, text), hypothesis=text)
                cases.append(case)
            profiles[compute]["window_results"].setdefault(window, dict(trials=[]))["trials"].append(cases)

    for profile in profiles.values():
        for window, data in profile["window_results"].items():
            data["summary"] = summarize(data["trials"], window)

    return dict(meta=run_meta(method="whisper_stream_window_asr", ollama="unused",
                              model="Whisper small", model_snapshot=snapshot.name, gpu=gpu,
                              faster_whisper=version("faster-whisper"),
                              ctranslate2=version("ctranslate2")),
                settings=dict(repeats=repeats, seed=42, input_rate=AUDIO_RATE, whisper_rate=WHISPER_RATE,
                              compute_types=COMPUTE_TYPES, window_sizes_s=WINDOWS, min_tail_s=MIN_TAIL_S,
                              asr=ASR_OPTIONS, language="auto", warmup_windows_per_trial=1,
                              latency_scope="window start to ASR text, paced arrival with FIFO modeled",
                              timing_percentiles="full windows, all repetitions",
                              quality="whole-track concatenated ASR, pooled edit counts, synthetic only"),
                profiles=profiles)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("reports/stream_asr_eval.json"))
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("--repeats должен быть положительным")
    args.out.write_text(json.dumps(evaluate(args.repeats), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
