r"""Исторический стенд восстановления с поиском слов во всей расшифровке.

Из чистой записи заглушается фрагмент с пословной разметкой ASR. Метрика
`fragment_recall` ищет его слова во всей расшифровке. Для измерения
локализации и оценки вставок в пределах пропуска есть local_recovery_eval.py.
Итог старого стенда — reports/restore_recall.json.

Запуск (из корня проекта):
  python bench/restore_recall.py
"""

import argparse
import json
import os
import sys
import tempfile

# Корень проекта в sys.path: стенд лежит в bench/, а пакет nir/ — рядом.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nir.am_channel_sim import garble, read_audio, write_wav
from nir.metrics import (bootstrap_ci, fragment_recall, insertion_rate,
                        paired_delta_ci, word_recall)
from nir.runmeta import ollama_version, run_meta
from nir.pipeline import (
    build_timeline,
    gap_classifier_from_samples,
    restore_gaps_with_llm,
    timeline_to_text,
)

# Пути по умолчанию считаются от корня проекта, а не от текущего каталога.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 4 секунды — это 6-8 слов радиообмена: восстановление ещё содержательная
# задача, но соседние блоки дают контекст.
FRAGMENT_S = 4.0
# Порог разрыва между сегментами — как у конвейера. Раньше здесь стояло
# 0.6 с: при 2.5 маркер [[ПРОПУСК]] не ставился ни разу, потому что Whisper
# с VAD растягивает границы сегмента через мёртвый интервал. С детектором
# внутри блока (--inner-loss) подпорка больше не нужна, и замер идёт на тех
# же настройках, что и сам конвейер.
PAUSE_GAP = 2.5
SEEDS = [1, 2, 3, 4, 5]


def clean_word_times(model, path):
    """Слова чистой записи с таймкодами — эталон для вырезаемого фрагмента."""
    segments, _info = model.transcribe(
        path, condition_on_previous_text=False, temperature=0.0,
        vad_filter=True, word_timestamps=True)
    words = []
    for seg in segments:
        for w in seg.words or []:
            if w.word.strip():
                words.append((w.start, w.end, w.word.strip()))
    return words


def cut_fragment(audio, sr, words, seed, fragment_s=FRAGMENT_S, mask="noise"):
    """Заглушает интервал длиной fragment_s и возвращает (испорченную
    запись, текст заглушённого, начало, конец).

    Режимы: `noise` — шум на уровне речи (конвейер считает цифровую тишину
    паузой диктора, а метод целится в случай «передача шла, а разобрать не
    удалось»); `garble` — та же речь, но неразборчивая: полоса обрезана,
    амплитуда ограничена, уровень сохранён. Именно `garble` отвечает
    замыслу работы, потому что в шуме речи нет вовсе и восстанавливать
    нечего. `silence` оставлен для контраста. Интервал берётся внутри речи,
    не задевая первые и последние 5 секунд."""
    rng = np.random.default_rng(seed)
    if len(words) < 8:
        raise SystemExit("В записи слишком мало слов для замера.")
    limit = len(audio) / sr - 5.0
    starts = [w[0] for w in words
              if w[0] > 5.0 and w[0] + fragment_s < limit]
    if not starts:
        raise SystemExit("Не нашлось места для заглушения фрагмента.")
    start = float(starts[rng.integers(0, len(starts))])
    end = start + fragment_s
    lost = " ".join(w[2] for w in words if w[0] >= start and w[1] <= end)

    out = audio.copy()
    a, b = int(start * sr), int(end * sr)
    if mask == "silence":
        out[a:b] = 0.0
    elif mask == "garble":
        out[a:b] = garble(audio[a:b], sr, seed=seed)
    else:
        speech = audio[np.abs(audio) > 1e-3]
        level = float(np.sqrt(np.mean(speech ** 2))) if speech.size else 0.1
        out[a:b] = rng.normal(0, level, b - a).astype(np.float32)
    return np.clip(out, -1.0, 1.0).astype(np.float32), lost, round(start, 2), round(end, 2)


def one_point(model, client, ollama_model, clean, sr, words, seed, log,
              fragment_s=FRAGMENT_S, mask="noise", pause_gap=PAUSE_GAP,
              inner_loss=1.0):
    """Один замер: заглушили фрагмент — восстановили — сравнили по нему."""
    from bench.evaluate_metrics import restore_text

    degraded, lost_text, start, end = cut_fragment(clean, sr, words, seed,
                                                   fragment_s=fragment_s, mask=mask)
    with tempfile.TemporaryDirectory(prefix="restore_recall_") as tmp:
        path = os.path.join(tmp, f"cut_{seed}.wav")
        write_wav(path, degraded, sr)
        segments, info = model.transcribe(
            path, condition_on_previous_text=False, temperature=0.0,
            vad_filter=True, word_timestamps=True)
        classifier = gap_classifier_from_samples(degraded, sr, log=log)
        timeline = build_timeline(list(segments), pause_gap=pause_gap,
                                  conf_threshold=-0.8, word_conf_threshold=0.4,
                                  log=log, gap_classifier=classifier,
                                  inner_loss_min=inner_loss)

    raw_text = timeline_to_text(timeline)
    gaps = sum(1 for t in timeline if t["type"] == "lost")
    gaps_inside = sum(1 for t in timeline if t["type"] == "lost" and t.get("origin"))

    restored = restore_text(client, ollama_model, timeline, log)
    restored, filled = restore_gaps_with_llm(
        client, ollama_model, restored,
        lang_hint=f"Язык оригинала: {info.language}." if info.language else "",
        log=log)
    llm_text = timeline_to_text(restored)

    return dict(
        seed=seed, fragment_start_s=start, fragment_end_s=end,
        lost_words=len(lost_text.split()), lost_text=lost_text,
        gaps_detected=gaps, gaps_inside_speech=gaps_inside, gaps_filled=filled,
        fragment_recall_raw=fragment_recall(lost_text, raw_text),
        fragment_recall_llm=fragment_recall(lost_text, llm_text),
        raw_text=raw_text, llm_text=llm_text)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-wav",
                    default=os.path.join(ROOT, "data", "testdata", "long_ru_clean.wav"))
    ap.add_argument("--track", default="long_ru")
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--fragment-s", type=float, default=FRAGMENT_S,
                    help="длительность заглушаемого фрагмента, с")
    ap.add_argument("--mask", default="garble",
                    choices=["garble", "noise", "silence"],
                    help="чем портить фрагмент: garble — та же речь, но "
                         "неразборчивая (полоса обрезана, амплитуда "
                         "ограничена, уровень сохранён); noise — шум на "
                         "уровне речи; silence — цифровая тишина")
    ap.add_argument("--inner-loss", type=float, default=1.0,
                    help="порог поиска утраченного ВНУТРИ распознанного "
                         "блока; 0 — искать только между сегментами, как "
                         "было до 04.11.2026")
    ap.add_argument("--pause-gap", type=float, default=PAUSE_GAP,
                    help="минимальный разрыв между сегментами, который вообще рассматривается как пауза или пропуск (как одноимённый флаг конвейера)")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("-o", "--out",
                    default=os.path.join(ROOT, "reports", "restore_recall.json"))
    args = ap.parse_args()

    import logging
    from faster_whisper import WhisperModel
    from openai import OpenAI
    logging.basicConfig(level=logging.ERROR)
    log = logging.getLogger("restore-recall")

    manifest = json.load(open(os.path.join(ROOT, "data", "testdata", "manifest.json"),
                              encoding="utf-8"))
    track = next(t for t in manifest["tracks"] if t["name"] == args.track)
    reference = track["reference_text"]
    clean, sr = read_audio(args.clean_wav)
    print(f"Эталон «{args.track}»: {len(reference.split())} слов, {len(clean) / sr:.1f} с")
    print(f"Заглушается {args.fragment_s} с, чем: {args.mask}, порог разрыва {args.pause_gap} с")

    model = WhisperModel(args.whisper_size, device=args.device,
                         compute_type=args.compute_type)
    client = OpenAI(base_url=args.ollama_url + "/v1", api_key="ollama")

    with tempfile.TemporaryDirectory(prefix="restore_recall_clean_") as tmp:
        clean_path = os.path.join(tmp, "clean.wav")
        write_wav(clean_path, clean, sr)
        words = clean_word_times(model, clean_path)
    print(f"Пословная разметка чистой записи: {len(words)} слов\n")

    points = []
    for seed in args.seeds:
        p = one_point(model, client, args.ollama_model, clean, sr, words, seed, log,
                      fragment_s=args.fragment_s, mask=args.mask,
                      pause_gap=args.pause_gap, inner_loss=args.inner_loss)
        points.append(p)
        print(f"  сид {seed}: вырезано {p['fragment_start_s']}-{p['fragment_end_s']}с "
              f"({p['lost_words']} слов), пропусков найдено {p['gaps_detected']} "
              f"(восстановлено {p['gaps_filled']}), "
              f"recall фрагмента {p['fragment_recall_raw']:.3f} -> "
              f"{p['fragment_recall_llm']:.3f}", flush=True)
        print(f"          вырезано: «{p['lost_text']}»", flush=True)

    mean = lambda k: round(float(np.mean([p[k] for p in points])), 3)
    raw_words = [word_recall(reference, p["raw_text"]) for p in points]
    llm_words = [word_recall(reference, p["llm_text"]) for p in points]
    raw_ins = [insertion_rate(reference, p["raw_text"]) for p in points]
    llm_ins = [insertion_rate(reference, p["llm_text"]) for p in points]
    summary = dict(
        n=len(points),
        fragment_s=args.fragment_s,
        mask=args.mask,
        pause_gap=args.pause_gap,
        inner_loss=args.inner_loss,
        lost_words_mean=mean("lost_words"),
        gaps_detected_mean=mean("gaps_detected"),
        gaps_inside_speech_mean=mean("gaps_inside_speech"),
        gaps_filled_mean=mean("gaps_filled"),
        fragment_recall_raw=mean("fragment_recall_raw"),
        fragment_recall_llm=mean("fragment_recall_llm"),
        # Интервалы: средняя разница важнее средних по отдельности. Ноль
        # внутри интервала означает, что прибавки не видно.
        fragment_recall_raw_ci=bootstrap_ci([p["fragment_recall_raw"] for p in points]),
        fragment_recall_llm_ci=bootstrap_ci([p["fragment_recall_llm"] for p in points]),
        fragment_recall_delta_ci=paired_delta_ci(
            [p["fragment_recall_raw"] for p in points],
            [p["fragment_recall_llm"] for p in points]),
        # Общий recall по всей записи — та величина, которой мерили раньше.
        word_recall_raw=round(float(np.mean(raw_words)), 3),
        word_recall_llm=round(float(np.mean(llm_words)), 3),
        word_recall_delta_ci=paired_delta_ci(raw_words, llm_words),
        insertion_rate_raw=round(float(np.mean(raw_ins)), 3),
        insertion_rate_llm=round(float(np.mean(llm_ins)), 3),
        insertion_rate_delta_ci=paired_delta_ci(raw_ins, llm_ins),
    )

    report = dict(meta=run_meta(whisper=args.whisper_size,
                                ollama_model=args.ollama_model,
                                ollama=ollama_version(args.ollama_url),
                                mask=args.mask, inner_loss=args.inner_loss,
                                points=len(points)),
                  track=args.track, whisper=args.whisper_size,
                  ollama_model=args.ollama_model, fragment_s=args.fragment_s,
                  mask=args.mask, pause_gap=args.pause_gap,
                  reference=reference, summary=summary, points=points)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nОтчёт: {args.out}")
    print(f"Пропусков найдено в среднем {summary['gaps_detected_mean']}, "
          f"восстановлено {summary['gaps_filled_mean']}; "
          f"в вырезанном фрагменте {summary['lost_words_mean']} слов.")


if __name__ == "__main__":
    main()
