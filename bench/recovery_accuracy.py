"""Парная оценка заполнения пропусков на русских эталонных записях."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from math import gcd, isfinite
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly

from nir.am_channel_sim import read_audio
from nir.losses import build_timeline, gap_classifier_from_samples
from nir.restoration import restore_gaps_with_llm
from nir.timeline import normalize_for_compare
from nir.runmeta import ollama_version, run_meta
from nir.timeline_protocol import identify_blocks


TARGETS = {
    "atc_ru": ("диспетчер круга на связи", "нижняя граница облачности",
               "посадку разрешаю доложите проход дальнего привода"),
    "marine_ru": ("в северном районе передает береговая радиостанция",
                  "штормовое предупреждение остается в силе", "следующая передача через один час"),
    "long_ru": ("сохраняется сложная метеорологическая обстановка",
                "рекомендовано держаться прибрежных маршрутов и поддерживать",
                "продолжать наблюдение и докладывать об изменении обстановки немедленно"),
}
WHISPER_RATE = 16_000
PARTIAL_SNR_DB = -3.0
MODES = ("partial", "masked")


def tokens(text):
    return normalize_for_compare(text).replace("ё", "е").split()


def alignment(reference, hypothesis):
    """Пословный Левенштейн с привязкой к позициям эталона и гипотезы."""
    n, m = len(reference), len(hypothesis)
    grid = [[None] * (m + 1) for _ in range(n + 1)]
    grid[0][0] = (0, 0, "start")
    for i in range(1, n + 1):
        grid[i][0] = (i, 0, "delete")
    for j in range(1, m + 1):
        grid[0][j] = (j, 0, "insert")
    for i, expected in enumerate(reference, 1):
        for j, (word, generated) in enumerate(hypothesis, 1):
            a, b, _ = grid[i - 1][j - 1]
            c, d, _ = grid[i - 1][j]
            e, f, _ = grid[i][j - 1]
            # При равной стоимости предпочитаем подтверждённые слова исходного ASR.
            equal = expected == word
            grid[i][j] = min((a + int(not equal), b - int(equal and not generated),
                               "match" if equal else "replace"),
                              (c + 1, d, "delete"), (e + 1, f, "insert"))
    steps = []
    i, j = n, m
    while i or j:
        op = grid[i][j][2]
        if op == "delete":
            i -= 1
            steps.append((op, i, None))
        elif op == "insert":
            j -= 1
            steps.append((op, i, j))
        else:
            i -= 1
            j -= 1
            steps.append((op, i, j))
    return steps[::-1]


def target_interval(reference, phrase, timed):
    wanted = tokens(phrase)
    matches = [i for i in range(len(reference)) if reference[i:i + len(wanted)] == wanted]
    if len(matches) != 1:
        raise ValueError(f"Эталон должен содержать один фрагмент {phrase!r}")
    start = matches[0]
    end = start + len(wanted)
    clean = [(word, False) for _, _, word in timed]
    positions = {i: j for op, i, j in alignment(reference, clean) if op == "match"}
    if not all(i in positions for i in range(start, end)):
        raise ValueError(f"Чистый ASR не подтвердил таймкоды фразы {phrase!r}")
    aligned = [positions[i] for i in range(start, end)]
    if aligned != list(range(aligned[0], aligned[0] + len(wanted))):
        raise ValueError(f"Чистый ASR разорвал целевой фрагмент {phrase!r}")
    first, last = aligned[0], aligned[-1]
    left = (timed[first - 1][1] + timed[first][0]) / 2 if first else timed[first][0]
    right = (timed[last][1] + timed[last + 1][0]) / 2 if last + 1 < len(timed) else timed[last][1]
    return (start, end), (float(left), float(right))


def mask_audio(clean, rate, interval, mode, seed, partial_snr_db=PARTIAL_SNR_DB):
    left, right = (round(t * rate) for t in interval)
    speech = clean[left:right]
    rng = np.random.default_rng(seed)
    noise = np.fft.rfft(rng.standard_normal(len(speech)))
    freq = np.fft.rfftfreq(len(speech), d=1 / rate)
    noise[(freq < 300) | (freq > 3400)] = 0
    noise = np.fft.irfft(noise, n=len(speech))
    level = np.linalg.norm(speech)
    noise *= level / np.linalg.norm(noise)
    replacement = noise
    if mode == "partial":
        replacement = speech * 10 ** (partial_snr_db / 20) + noise
        replacement *= level / np.linalg.norm(replacement)
    elif mode != "masked":
        raise ValueError(f"Неизвестный тип повреждения {mode!r}")
    result = clean.copy()
    result[left:right] = replacement
    return result


def transcribe(model, audio, rate):
    common = gcd(rate, WHISPER_RATE)
    signal = resample_poly(audio, WHISPER_RATE // common, rate // common)
    segments, _ = model.transcribe(signal, language="ru", word_timestamps=True,
                                   condition_on_previous_text=False, temperature=0.0, vad_filter=True)
    return list(segments)


def timed_words(segments):
    return [(w.start, w.end, word) for s in segments for w in s.words or ()
            for word in tokens(w.word)]


def scored_text(reference, hypothesis, span):
    first, past = span
    correct, generated_correct, extra = set(), set(), []
    phrase = []
    generated_extra, all_generated_extra = [], []
    for op, i, j in alignment(reference, hypothesis):
        if j is None:
            continue
        word, generated = hypothesis[j]
        inside = first <= i < past or (op == "insert" and i == past)
        if generated and op != "match":
            all_generated_extra.append(word)
        if not inside:
            continue
        phrase.append(word)
        if op == "match":
            correct.add(i)
            if generated:
                generated_correct.add(i)
        else:
            extra.append(word)
            if generated:
                generated_extra.append(word)
    return dict(correct=sorted(correct), generated_correct=sorted(generated_correct),
                extra=extra, generated_extra=generated_extra, all_generated_extra=all_generated_extra,
                missing=[i for i in range(first, past) if i not in correct], phrase=" ".join(phrase))


def timeline_tokens(timeline):
    return [(w, bool(block.get("restored_gap"))) for block in timeline if block["type"] == "speech"
            for w in tokens(block["text"])]


def evaluate_case(model, args, clean, rate, reference, span, interval, mode, seed, log):
    damaged = mask_audio(clean, rate, interval, mode, seed, args.partial_snr_db)
    segments = transcribe(model, damaged, rate)
    classifier = gap_classifier_from_samples(damaged, rate, log=log)
    timeline = identify_blocks(build_timeline(segments, 2.5, -0.8, 0.4, log,
                                              gap_classifier=classifier, inner_loss_min=1.0))
    restored, _ = restore_gaps_with_llm(args.ollama_url, args.ollama_model, timeline,
                                        lang_hint="Язык оригинала: ru.", log=log, strict=True)
    raw = scored_text(reference, [(word, False) for _, _, word in timed_words(segments)], span)
    before = scored_text(reference, timeline_tokens(timeline), span)
    after = scored_text(reference, timeline_tokens(restored), span)
    gained = (set(after["correct"]) - set(before["correct"])) & set(after["generated_correct"])
    lost = set(before["correct"]) - set(after["correct"])
    def overlaps(block):
        return bool(block["start"] < interval[1] and block["end"] > interval[0])

    return dict(mode=mode, seed=seed, interval_s=interval, reference_indices=span,
                reference_phrase=" ".join(reference[span[0]:span[1]]), raw_asr=raw, before=before, after=after,
                returned_words=[reference[i] for i in sorted(gained)], lost_correct_words=len(lost),
                target_markers_before=sum(b["type"] == "lost" and overlaps(b) for b in timeline),
                target_markers_after=sum(b["type"] == "lost" and overlaps(b) for b in restored),
                fills=[dict(start=float(b["start"]), end=float(b["end"]), text=b["text"],
                            overlaps_target=overlaps(b))
                       for b in restored if b.get("restored_gap")])


def summarize(rows):
    return dict(cases=len(rows), reference_words=sum(r["reference_indices"][1] - r["reference_indices"][0] for r in rows),
                whisper_correct=sum(len(r["raw_asr"]["correct"]) for r in rows),
                before_correct=sum(len(r["before"]["correct"]) for r in rows),
                after_correct=sum(len(r["after"]["correct"]) for r in rows),
                returned_words=sum(len(r["returned_words"]) for r in rows),
                lost_correct_words=sum(r["lost_correct_words"] for r in rows),
                added_wrong_words_in_target=sum(len(r["after"]["generated_extra"]) for r in rows),
                added_wrong_words=sum(len(r["after"]["all_generated_extra"]) for r in rows),
                target_extra_before=sum(len(r["before"]["extra"]) for r in rows),
                target_extra_after=sum(len(r["after"]["extra"]) for r in rows),
                unrecovered_words=sum(len(r["after"]["missing"]) for r in rows),
                detected_intervals=sum(r["target_markers_before"] > 0 for r in rows),
                remaining_markers=sum(r["target_markers_after"] for r in rows),
                accepted_target_fills=sum(f["overlaps_target"] for r in rows for f in r["fills"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/testdata"))
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default="qwen2.5:7b")
    parser.add_argument("--partial-snr-db", type=float, default=PARTIAL_SNR_DB)
    parser.add_argument("--partial-only", action="store_true", help="повторить только частичное заглушение")
    parser.add_argument("--out", type=Path, default=Path("reports/recovery_accuracy_ru.json"))
    args = parser.parse_args()
    if not isfinite(args.partial_snr_db) or not -40 <= args.partial_snr_db <= 40:
        parser.error("Отношение речи к шуму должно быть в диапазоне от −40 до 40 дБ")
    modes = ("partial",) if args.partial_only else MODES
    ollama = ollama_version(args.ollama_url)
    if ollama is None:
        parser.error("Ollama недоступна")
    from faster_whisper import WhisperModel

    model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    log = logging.getLogger("recovery-accuracy")
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))["tracks"]
    tracks = {item["name"]: item for item in manifest}
    rows, sources = [], {}
    seed = 0
    for name, phrases in TARGETS.items():
        track = tracks[name]
        path = args.data_dir / track["clean_wav"]
        clean, rate = read_audio(str(path))
        reference = tokens(track["reference_text"])
        verified = timed_words(transcribe(model, clean, rate))
        sources[name] = dict(path=path.as_posix(), sha256=sha256(path.read_bytes()).hexdigest(),
                             reference=track["reference_text"], sample_rate=rate)
        for phrase in phrases:
            span, interval = target_interval(reference, phrase, verified)
            seed += 1
            for mode in modes:
                print(f"{name} / {seed} / {mode}", file=sys.stderr, flush=True)
                row = evaluate_case(model, args, clean, rate, reference, span, interval, mode, seed, log)
                json.dumps(row, allow_nan=False)
                rows.append(dict(track=name, **row))
    report = dict(meta=run_meta(method="paired_reference_gap_accuracy", whisper="small",
                               faster_whisper=version("faster-whisper"), compute_type=model.model.compute_type,
                               device=model.model.device, ollama=ollama, ollama_model=args.ollama_model),
                  settings=dict(partial_snr_db=args.partial_snr_db, noise_band_hz=[300, 3400],
                                masked_speech_present=False, gap_fill_only=True, dictionary=False,
                                reference="manifest text, interval attached using verified clean ASR words"),
                  sources=sources, summary={mode: summarize([r for r in rows if r["mode"] == mode]) for mode in modes},
                  cases=rows)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
