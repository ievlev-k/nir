"""Сравнение pyannote с сохранёнными решениями по высоте при одинаковых словах."""

import argparse
import json
import sys
import wave
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from bench.radio_speaker_manual import LABELS, TOLERANCE, compare, read, replay, sha, totals
from nir.runmeta import run_meta


BASELINE = Path("reports/radio_speaker_manual.json")


def university_control(model, path):
    source = "data/new_records/Универ на англе.wav"
    with wave.open(source, "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    track = dict(file=source, duration_s=duration, intervals=[dict(start_s=0, kind="start")])
    ref, new = (replay(track, model, 4, segmentation) for segmentation in ("", path))
    same = all(a["words"] == b["words"] for a, b in zip(ref["windows"], new["windows"], strict=True))
    return dict(file=source, sha256=sha(source), same_words=same, window_s=4,
                pitch=ref["events"], turns=new["events"], scored=False)


def evaluate(path):
    import onnxruntime
    import faster_whisper
    from gnuradio import gr

    baseline = read(BASELINE)
    if baseline["tolerance_s"] != TOLERANCE or baseline["meta"]["sha256"][str(LABELS)] != sha(LABELS):
        raise ValueError("Разметка или допуск изменились. Обновите базовый прогон.")
    model = faster_whisper.WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    meta = run_meta(method="radio_speaker_turns", whisper="small", device=model.model.device,
                    compute_type=model.model.compute_type, language="en", gnuradio=gr.version(),
                    faster_whisper=faster_whisper.__version__, onnxruntime=onnxruntime.__version__,
                    segmentation="pyannote-segmentation-3.0", model_sha256=sha(path), ollama="unused",
                    hashes={str(p): sha(p) for p in (LABELS, BASELINE, "nir/speaker_turns.py",
                            "bench/radio_speaker_manual.py", "bench/radio_speaker_turns.py",
                            "recordings/kiwi_grc_stages.py", "recordings/realtime_ai_receiver.py")})
    tracks = {}
    for name, track in read(LABELS)["tracks"].items():
        old = baseline["tracks"][name]
        if sha(track["file"]) != old["sha256"]:
            raise ValueError("Изменился исходный WAV")
        results = {}
        for seconds in (4, 8):
            ref = old["replay"][f"pitch_{seconds}s"]
            out = replay(track, model, seconds, path)
            for a, b in zip(ref["windows"], out["windows"], strict=True):
                if a["samples"] != b["samples"] or a["words"] != b["words"]:
                    raise ValueError(f"{name}, {seconds} с, {a['start_s']}: входы трекера различаются")
                del b["words"]
            results[f"pitch_{seconds}s"] = compare(track, ref["events"])
            results[f"turns_{seconds}s"] = out
        tracks[name] = dict(file=track["file"], sha256=track["sha256"], same_words=True, replay=results)
    cost = {}
    for seconds in (4, 8):
        times = [w["segmentation"]["inference_ms"] for t in tracks.values()
                 for w in t["replay"][f"turns_{seconds}s"]["windows"] if "segmentation" in w]
        cost[str(seconds)] = dict(calls=len(times), median_ms=float(np.median(times)),
                                  max_ms=max(times), includes_model_load=True)
    return dict(meta=meta, tolerance_s=TOLERANCE, policy=baseline["policy"], tracks=tracks,
                totals=totals(tracks, "replay"), segmentation_cost=cost,
                university_control=university_control(model, path),
                scope="WAV replay before translation and TTS. Speaker change timing only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    with redirect_stdout(sys.stderr):
        result = evaluate(parser.parse_args().model)
    Path("reports/radio_speaker_turns.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
