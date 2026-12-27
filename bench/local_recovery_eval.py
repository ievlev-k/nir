"""Сравнение детекторов по времени и заполнений по отдельным пропускам.

На одном результате ASR запускаются оба детектора. Границы порчи известны
из симуляции. Для слов используются таймкоды ASR на чистой записи и отдельно
публикуется его WER к тексту из manifest. Заполнение проверяется только в
отдельном режиме, без общего редактирования текста, перевода и синтеза.
"""

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.restore_recall import cut_fragment
from nir.am_channel_sim import read_audio, write_wav
from nir.local_recovery import fragment_text, score_gap_fills, score_localization
from nir.metrics import evaluate, word_error_rate
from nir.losses import build_timeline, gap_classifier_from_samples
from nir.restoration import restore_gaps_with_llm
from nir.runmeta import ollama_version, run_meta
from nir.timeline_protocol import identify_blocks


def transcribe(model, path, language, initial_prompt=None):
    segments, _ = model.transcribe(
        str(path), language=language, condition_on_previous_text=False,
        temperature=0.0, vad_filter=True, word_timestamps=True,
        initial_prompt=initial_prompt)
    return list(segments)


def timed_words(segments):
    return [(w.start, w.end, w.word.strip()) for s in segments for w in s.words or []
            if w.start is not None and w.end is not None and w.word.strip()]


def evaluate_detectors(segments, classifier, target, inner_loss, pause_gap,
                       match_iou, clean_words, language, args, phrases, log):
    result = {}
    for label, minimum in (("between_segments", 0.0), ("with_inner_loss", inner_loss)):
        timeline = identify_blocks(build_timeline(
            segments, pause_gap, -0.8, 0.4, log, gap_classifier=classifier,
            inner_loss_min=minimum))
        gaps = [block for block in timeline if block["type"] == "lost"]
        stats = score_localization(target, gaps, match_iou)
        stats["gaps"] = [{**g, "start": float(g["start"]), "end": float(g["end"]),
                          "duration": float(g["duration"])} for g in gaps]
        if args.fill_gaps:
            filled, count = restore_gaps_with_llm(
                args.ollama_url, args.ollama_model, timeline,
                lang_hint=f"Язык оригинала: {language}.", log=log, phrasebook=phrases,
                strict=True)
            stats["accepted_fills"] = count
            stats["fills"] = score_gap_fills(filled, clean_words, target)
        result[label] = stats
    return result


def _mean(values):
    values = [x for x in values if x is not None]
    return round(sum(values) / len(values), 6) if values else None


def summarize(points):
    groups = {}
    for p in points:
        groups.setdefault(p["asr_mode"], []).append(p)
    output = {}
    for mode, group in groups.items():
        damaged = [p for p in group if p["damage"] is not None]
        clean = [p for p in group if p["damage"] is None]
        summary = dict(damaged_cases=len(damaged), clean_controls=len(clean),
                       unique_intervals=len({(p["track"], tuple(p["damage"])) for p in damaged}),
                       mean_track_wer=_mean(p["track_wer"] for p in damaged),
                       mean_local_asr_wer=_mean(p["local_asr"]["wer"] for p in damaged))
        for label in ("between_segments", "with_inner_loss"):
            d = [p["detectors"][label] for p in damaged]
            c = [p["detectors"][label] for p in clean]
            stats = dict(event_hits=sum(not row["missed_event"] for row in d),
                         predicted_events=sum(len(row["gaps"]) for row in d),
                         false_events=sum(row["false_events"] for row in d),
                         clean_false_events=sum(row["false_events"] for row in c),
                         clean_false_alarm_s=round(sum(row["false_alarm_s"] for row in c), 6),
                         mean_temporal_iou=_mean(row["temporal_iou"] for row in d),
                         mean_temporal_recall=_mean(row["temporal_recall"] for row in d))
            if d and "fills" in d[0]:
                fills = [f for row in d for f in row["fills"]]
                scored = [f["metrics"] for f in fills if f["metrics"] is not None]
                stats.update(accepted_fills=len(fills), scored_fills=len(scored),
                             accepted_on_clean=sum(row["accepted_fills"] for row in c),
                             mean_scored_fill_wer=_mean(f["wer"] for f in scored),
                             mean_scored_fill_recall=_mean(f["word_recall"] for f in scored))
            summary[label] = stats
        output[mode] = summary
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "testdata")
    ap.add_argument("--tracks", nargs="+", default=["atc_ru", "marine_ru", "long_ru"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--mask", choices=["garble", "noise", "silence"], default="garble")
    ap.add_argument("--fragment-s", type=float, default=4.0)
    ap.add_argument("--inner-loss", type=float, default=1.0)
    ap.add_argument("--pause-gap", type=float, default=2.5)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--whisper-size", default="small")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--phrasebook", type=Path,
                    help="Дополнительный парный прогон с подсказкой из словаря")
    ap.add_argument("--fill-gaps", action="store_true", help="Проверить отдельное заполнение LLM")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "local_recovery_eval.json")
    args = ap.parse_args()
    if not (0 < args.match_iou <= 1 and all(math.isfinite(s) and s > 0
            for s in (args.fragment_s, args.inner_loss, args.pause_gap))):
        ap.error("Нужны положительные длительности и порог IoU в (0, 1]")
    if len(set(args.tracks)) != len(args.tracks) or len(set(args.seeds)) != len(args.seeds):
        ap.error("Названия записей и seeds должны быть уникальными")

    configs = [("plain", (), None)]
    phrasebook_digest = None
    if args.phrasebook:
        from nir.phrasebook import load_phrasebook, phrasebook_initial_prompt

        try:
            phrases = load_phrasebook(args.phrasebook)
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
        if not phrases:
            ap.error("Для парного сравнения нужен непустой словарь")
        configs.append(("phrasebook", phrases, phrasebook_initial_prompt(phrases)))
        phrasebook_digest = hashlib.sha256("\n".join(phrases).encode("utf-8")).hexdigest()
    version = ollama_version(args.ollama_url) if args.fill_gaps else None
    if args.fill_gaps and version is None:
        ap.error("Ollama недоступна. Для оценки детектора уберите --fill-gaps")

    from faster_whisper import WhisperModel

    entries = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))["tracks"]
    tracks = {t["name"]: t for t in entries}
    if unknown := set(args.tracks) - tracks.keys():
        ap.error(f"Неизвестные записи: {', '.join(sorted(unknown))}")
    for name in args.tracks:
        path = args.data_dir / tracks[name]["clean_wav"]
        if not path.is_file():
            ap.error(f"Нет чистой записи: {path}")
    logging.basicConfig(level=logging.ERROR)
    log = logging.getLogger("local-recovery-eval")
    model = WhisperModel(args.whisper_size, device=args.device,
                         compute_type=args.compute_type, local_files_only=True)
    points, reference_checks = [], []
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="local_recovery_") as tmp:
        for name in args.tracks:
            track = tracks[name]
            language = track["language"]
            clean_path = args.data_dir / track["clean_wav"]
            reference = track["reference_text"]
            clean, sr = read_audio(str(clean_path))
            clean_asr = transcribe(model, clean_path, language)
            clean_words = timed_words(clean_asr)
            clean_wer = word_error_rate(reference, " ".join(w[2] for w in clean_words))
            reference_checks.append(dict(track=name, clean_asr_wer=round(clean_wer, 6)))
            for seed in (None, *args.seeds):
                if seed is None:
                    audio, path, target = clean, clean_path, None
                else:
                    audio, _, start, end = cut_fragment(clean, sr, clean_words, seed,
                                                         fragment_s=args.fragment_s, mask=args.mask)
                    target = (start, end)
                    path = Path(tmp) / "degraded.wav"
                    write_wav(str(path), audio, sr)
                classifier = gap_classifier_from_samples(audio, sr, log=log)
                for mode, phrases, prompt in configs:
                    print(f"{name} seed={seed} mode={mode}", flush=True)
                    asr = clean_asr if seed is None and mode == "plain" else transcribe(
                        model, path, language, initial_prompt=prompt)
                    words = timed_words(asr)
                    local_asr = None
                    if target is not None:
                        ref = fragment_text(clean_words, *target)
                        hyp = fragment_text(words, *target)
                        local_asr = {**evaluate(ref, hyp), "reference": ref, "hypothesis": hyp}
                        if not local_asr["reference_words"]:
                            local_asr["wer"] = None
                            local_asr["word_recall"] = None
                    detectors = evaluate_detectors(
                        asr, classifier, target, args.inner_loss, args.pause_gap,
                        args.match_iou, clean_words, language, args, phrases, log)
                    points.append(dict(track=name, seed=seed, damage=target, asr_mode=mode,
                                       track_wer=round(word_error_rate(reference, " ".join(w[2] for w in words)), 6),
                                       local_asr=local_asr, detectors=detectors))
    report = dict(meta=run_meta(whisper=args.whisper_size, device=args.device,
                                compute_type=args.compute_type, ollama=version,
                                ollama_model=args.ollama_model if args.fill_gaps else None,
                                phrasebook_sha256=phrasebook_digest),
                  schema_version=1, settings=dict(tracks=args.tracks, seeds=args.seeds,
                  mask=args.mask, fragment_s=args.fragment_s, inner_loss=args.inner_loss,
                  pause_gap=args.pause_gap, match_iou=args.match_iou, fill_gaps=args.fill_gaps),
                  reference_checks=reference_checks, summary=summarize(points), points=points,
                  elapsed_s=round(time.monotonic() - started, 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
