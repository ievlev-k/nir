"""Контролируемый тон: исходный звук и notch_tones, с контролем без помехи.

python bench/notch_tone_eval.py --asr --asr-model small --device cuda
ASR использует только локальный кэш. Без --asr считаются акустические метрики.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.compare_analogues import notch_tones
from nir.metrics import evaluate
from nir.runmeta import run_meta

SAMPLE_RATE = 16000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_mono_wav(path, target_sr=SAMPLE_RATE):
    sr, samples = wavfile.read(path)
    if np.issubdtype(samples.dtype, np.signedinteger):
        samples = samples.astype(np.float64) / (-np.iinfo(samples.dtype).min)
    elif samples.dtype == np.uint8:
        samples = (samples.astype(np.float64) - 128.) / 128.
    elif np.issubdtype(samples.dtype, np.floating):
        samples = samples.astype(np.float64)
    else:
        raise ValueError(f"Unsupported WAV dtype: {samples.dtype}")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("WAV must contain finite samples")
    divisor = math.gcd(int(sr), target_sr)
    if sr != target_sr:
        samples = resample_poly(samples, target_sr // divisor, int(sr) // divisor)
    return samples.astype(np.float32)


def mix_tone(clean, sr, frequency_hz=None, sir_db=None, seed=1):
    """SIR — мощность всей записи к мощности тона; общий gain исключает клиппинг."""
    clean = np.asarray(clean, dtype=np.float64)
    if clean.ndim != 1 or not clean.size or not np.isfinite(clean).all():
        raise ValueError("Expected nonempty finite mono audio")
    interference = np.zeros_like(clean)
    if frequency_hz is not None:
        if not 0 < frequency_hz < sr / 2 or sir_db is None or not np.isfinite(sir_db):
            raise ValueError("Invalid tone frequency or SIR")
        phase = np.random.default_rng(seed).uniform(0., 2 * np.pi)
        interference = np.sin(2 * np.pi * frequency_hz * np.arange(clean.size) / sr + phase)
        power = float(np.mean(clean ** 2))
        if power <= 0:
            raise ValueError("Cannot define SIR for silent audio")
        interference *= np.sqrt(power / (10 ** (sir_db / 10.) * np.mean(interference ** 2)))
    mixture = clean + interference
    peak = max(float(np.max(np.abs(mixture))), float(np.max(np.abs(clean))), 1e-12)
    gain = min(1., .8 / peak)
    return (clean * gain).astype(np.float32), (mixture * gain).astype(np.float32), gain


def acoustic_metrics(reference, signal, sr, frequency_hz=None):
    """Ошибка относительно известной чистой речи, включая удалённую речь в режекторе."""
    reference = np.asarray(reference, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)
    if reference.shape != signal.shape or not np.isfinite(signal).all():
        raise ValueError("Invalid output audio")
    power = float(np.mean(reference ** 2))
    error = signal - reference
    error_power = float(np.mean(error ** 2))
    relative_rmse = np.sqrt(error_power / max(power, 1e-30))
    snr = 10 * np.log10(power / error_power) if error_power > 0 and power > 0 else None
    projection = None
    if frequency_hz is not None:
        basis = np.exp(-2j * np.pi * frequency_hz * np.arange(len(error)) / sr)
        projection = float(2 * abs(np.mean(error * basis)))
    return dict(relative_rmse=round(float(relative_rmse), 8),
                reconstruction_snr_db=round(float(snr), 4) if snr is not None else None,
                residual_tone_amplitude=projection)


def _mean(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return round(float(np.mean(values)), 6) if values else None


def summarize(points):
    groups = sorted({(p["frequency_hz"] or 0., p["sir_db"] or 0.) for p in points})
    summary = []
    for frequency, sir in groups:
        selected = [p for p in points if (p["frequency_hz"] or 0., p["sir_db"] or 0.) == (frequency, sir)]
        paired = [p for p in selected if p["raw"].get("asr") and p["notch"].get("asr")]
        raw_asr = [p["raw"]["asr"] for p in paired]
        filtered_asr = [p["notch"]["asr"] for p in paired]
        summary.append(dict(
            condition="control" if frequency == 0 else "tone",
            frequency_hz=frequency or None, sir_db=sir if frequency else None,
            cases=len(selected),
            raw_relative_rmse_mean=_mean([p["raw"]["acoustics"] for p in selected], "relative_rmse"),
            notch_relative_rmse_mean=_mean([p["notch"]["acoustics"] for p in selected], "relative_rmse"),
            reconstruction_snr_gain_db_mean=_mean(selected, "reconstruction_snr_gain_db"),
            residual_tone_suppression_db_mean=_mean(selected, "residual_tone_suppression_db"),
            asr_pairs=len(paired), raw_wer_mean=_mean(raw_asr, "wer"),
            notch_wer_mean=_mean(filtered_asr, "wer"),
            paired_wer_delta_mean=round(float(np.mean([
                p["notch"]["asr"]["wer"] - p["raw"]["asr"]["wer"] for p in paired])), 6) if paired else None,
            asr_improved=sum(p["notch"]["asr"]["wer"] < p["raw"]["asr"]["wer"] for p in paired),
            asr_worsened=sum(p["notch"]["asr"]["wer"] > p["raw"]["asr"]["wer"] for p in paired)))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/testdata/manifest.json")
    ap.add_argument("--tracks", nargs="+", default=["atc_ru", "marine_ru"])
    ap.add_argument("--frequencies", nargs="+", type=float, default=[750., 1500.])
    ap.add_argument("--sir-db", nargs="+", type=float, default=[0., -10.])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--asr", action="store_true")
    ap.add_argument("--asr-model", default="small")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--out", default="reports/notch_tone_eval.json")
    args = ap.parse_args()
    if any(not 0 < f < SAMPLE_RATE / 2 for f in args.frequencies):
        ap.error("Tone frequencies must be between 0 and Nyquist")
    if any(not np.isfinite(sir) for sir in args.sir_db):
        ap.error("SIR must be finite")
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    available = {track["name"]: track for track in manifest["tracks"]}
    if set(args.tracks) - set(available):
        ap.error("Unknown track")
    versions = {}
    for package in ("numpy", "scipy", "faster-whisper", "ctranslate2"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    report = dict(
        meta=run_meta(dependencies=versions, asr_requested=args.asr,
                      asr_model=args.asr_model if args.asr else None,
                      device=args.device if args.asr else None,
                      compute_type=args.compute_type if args.asr else None,
                      source_sha256={name: sha256(ROOT / name) for name in
                                     ["bench/notch_tone_eval.py", "bench/compare_analogues.py", "nir/metrics.py"]}),
        experiment="stationary_tone_after_demodulation_with_clean_control",
        settings=dict(sample_rate=SAMPLE_RATE, frequencies_hz=args.frequencies,
                      sir_db=args.sir_db, seed=args.seed, peak_ceiling=.8,
                      sir_definition="whole_recording_power_over_tone_power",
                      notch_parameters="existing notch_tones defaults, unchanged",
                      asr_options=dict(beam_size=5, temperature=0., vad_filter=True,
                                       condition_on_previous_text=False, local_files_only=True)),
        limitations=["Synthetic clean TTS recordings; no real RF/IQ channel in this experiment.",
                     "Stationary single tone only; frequencies and SIR do not represent all interference.",
                     "Cases from the same track are dependent; no population significance claim.",
                     "ASR WER is machine recognition, not human listening intelligibility.",
                     "Existing word normalization does not equate digit strings and written number words."],
        asr_status="not_requested", tracks=[], points=[])
    model = None
    if args.asr:
        try:
            from faster_whisper import WhisperModel
            model = WhisperModel(args.asr_model, device=args.device,
                                 compute_type=args.compute_type, local_files_only=True)
            report["asr_status"] = "loaded_local_model"
        except Exception as exc:
            report["asr_status"] = "unavailable"
            report["asr_error"] = f"{type(exc).__name__}: {exc}"
    for name in args.tracks:
        track = available[name]
        wav = manifest_path.parent / track["clean_wav"]
        clean = read_mono_wav(wav)
        report["tracks"].append(dict(name=name, wav=track["clean_wav"], sha256=sha256(wav),
                                     reference=track["reference_text"], language=track["language"],
                                     duration_s=round(len(clean) / SAMPLE_RATE, 3)))
        conditions = [(None, None)] + [(f, sir) for f in args.frequencies for sir in args.sir_db]
        for frequency, sir in conditions:
            reference, raw, gain = mix_tone(clean, SAMPLE_RATE, frequency, sir, args.seed)
            started = time.perf_counter()
            filtered = notch_tones(raw, SAMPLE_RATE)
            elapsed = time.perf_counter() - started
            row = dict(track=name, frequency_hz=frequency, sir_db=sir, gain=gain,
                       filter_seconds=round(elapsed, 6), raw={}, notch={})
            for label, samples in [("raw", raw), ("notch", filtered)]:
                row[label]["acoustics"] = acoustic_metrics(reference, samples, SAMPLE_RATE, frequency)
                if model is not None:
                    try:
                        started = time.perf_counter()
                        segments, _ = model.transcribe(samples, language=track["language"],
                                                       beam_size=5, temperature=0., vad_filter=True,
                                                       condition_on_previous_text=False)
                        transcript = " ".join(segment.text.strip() for segment in segments)
                        row[label]["asr"] = evaluate(track["reference_text"], transcript)
                        row[label].update(transcript=transcript,
                                          asr_seconds=round(time.perf_counter() - started, 3))
                    except Exception as exc:
                        row[label]["asr_error"] = f"{type(exc).__name__}: {exc}"
            a, b = row["raw"]["acoustics"], row["notch"]["acoustics"]
            row["reconstruction_snr_gain_db"] = (round(b["reconstruction_snr_db"] - a["reconstruction_snr_db"], 4)
                if a["reconstruction_snr_db"] is not None and b["reconstruction_snr_db"] is not None else None)
            row["residual_tone_suppression_db"] = (round(float(20 * np.log10(
                max(a["residual_tone_amplitude"], 1e-15) / max(b["residual_tone_amplitude"], 1e-15))), 4)
                if frequency is not None else None)
            report["points"].append(row)
    report["summary"] = summarize(report["points"])
    if model is not None:
        report["asr_status"] = "complete" if all(
            p[label].get("asr") for p in report["points"] for label in ("raw", "notch")) else "partial_failure"
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"report": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
                      "asr_status": report["asr_status"], "summary": report["summary"]}, ensure_ascii=True))
    return 1 if args.asr and report["asr_status"] != "complete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
