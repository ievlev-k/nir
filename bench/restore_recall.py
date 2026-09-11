r"""Возвращает ли модель УТРАЧЕННОЕ содержание — замер по самому фрагменту.

Вопрос, ради которого написан стенд. Заявленная суть метода — вернуть
слова, пропавшие из-за провала сигнала. Все прежние замеры отвечали на это
«recall не растёт нигде», но ответ был получен метрикой, которая по
построению не могла показать эффект: `word_recall` считается по ВСЕМУ
эталону, а восстановление возвращает единицы слов. На дорожке в 109 слов
вернувшийся фрагмент из пяти меняет общий recall на 0.05 — меньше разброса
между прогонами. То есть до сих пор мерили не то.

Здесь замер устроен иначе. Из чистой записи вырезается фрагмент с ТОЧНО
ИЗВЕСТНЫМ текстом, и качество восстановления считается ТОЛЬКО по нему
(`fragment_recall`): знаменатель — сам фрагмент, а не вся запись. Если
модель вернула содержание, это видно сразу; если сочинила правдоподобное —
recall останется низким, а доля вставок вырастет.

Как узнаётся текст вырезанного фрагмента. Whisper прогоняется по ЧИСТОЙ
записи с пословными таймкодами — на чистой речи он почти безошибочен
(WER около 0.11 на этой дорожке). Слова, попавшие в вырезаемый интервал,
и есть эталон фрагмента. Так замер не зависит от того, где именно проходят
границы фраз.

Что сравнивается:

  сырой ASR   — что осталось после вырезания фрагмента (нижняя граница:
                содержания в записи физически нет);
  + LLM       — после общего восстановления и отдельного запроса на каждый
                [[ПРОПУСК]] (`restore_gaps_with_llm`) — то, ради чего
                метод и создан.

Запуск:
  python bench/restore_recall.py            # -> reports/restore_recall.json
"""

import argparse
import json
import os
import sys
import tempfile

# Стенд лежит в bench/, а пакет nir/ — рядом с ним, поэтому корень проекта
# добавляется в sys.path: так скрипт запускается и как `python bench/имя.py`,
# и как `python -m bench.имя`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nir import env_setup  # noqa: E402

env_setup.prepare(utf8=True)

import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from openai import OpenAI  # noqa: E402

from nir.am_channel_sim import read_audio, write_wav  # noqa: E402
from nir.metrics import fragment_recall, insertion_rate, word_recall  # noqa: E402
from nir.pipeline import (  # noqa: E402
    build_timeline,
    gap_classifier_from_samples,
    restore_gaps_with_llm,
    timeline_to_text,
)
from bench.evaluate_metrics import restore_text  # noqa: E402

# Пути по умолчанию считаются от КОРНЯ проекта, а не от текущего каталога:
# стенд лежит в bench/, а данные и отчёты — в data/ и reports/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Длительность заглушаемого фрагмента. 4 секунды — это 6-8 слов радиообмена:
# достаточно, чтобы восстановление было содержательной задачей, и достаточно
# мало, чтобы соседние блоки давали контекст.
FRAGMENT_S = 4.0
# Порог разрыва между сегментами, ниже которого промежуток не рассматривается
# вовсе. У конвейера по умолчанию 2.5 с — и с ним маркер [[ПРОПУСК]] на этой
# дорожке не ставится НИ РАЗУ даже при шестисекундном провале: Whisper с
# включённым VAD не оставляет таких разрывов, он растягивает границы сегмента
# через мёртвый интервал. Развёртка по SNR не наткнулась на это только потому,
# что зовёт build_timeline с порогом 0.6. Здесь берётся то же значение, иначе
# замерять было бы нечего.
PAUSE_GAP = 0.6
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
    """Заглушает в записи интервал длиной fragment_s и возвращает
    (испорченную запись, текст заглушённого, начало, конец).

    Как именно заглушать — принципиально, и первая версия стенда ошиблась.
    Ставить цифровую тишину нельзя: конвейер по построению считает тишину
    ПАУЗОЙ ДИКТОРА, а не утраченным фрагментом, и восстанавливать там
    нечего — это его правильное поведение, а не дефект. Метод целится в
    другой случай: «передача ШЛА, а разобрать её не удалось». Поэтому по
    умолчанию интервал заполняется шумом на УРОВНЕ РЕЧИ (`mask="noise"`):
    энергия есть, содержания нет — ровно то, что классификатор обязан
    пометить как `[[ПРОПУСК]]`.

    Режим `mask="silence"` оставлен для контраста: он показывает, что на
    цифровой тишине маркер не ставится, и это ожидаемо.

    Интервал выбирается внутри речи, не задевая первые и последние
    5 секунд: пропуск в самом начале восстанавливать не из чего — слева
    нет контекста, и это была бы проверка не метода, а везения."""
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
    else:
        speech = audio[np.abs(audio) > 1e-3]
        level = float(np.sqrt(np.mean(speech ** 2))) if speech.size else 0.1
        out[a:b] = rng.normal(0, level, b - a).astype(np.float32)
    return np.clip(out, -1.0, 1.0).astype(np.float32), lost, round(start, 2), round(end, 2)


def one_point(model, client, ollama_model, clean, sr, words, seed, log,
              fragment_s=FRAGMENT_S, mask="noise", pause_gap=PAUSE_GAP):
    """Один замер: заглушили фрагмент — восстановили — сравнили по нему."""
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
                                  log=log, gap_classifier=classifier)

    raw_text = timeline_to_text(timeline)
    gaps = sum(1 for t in timeline if t["type"] == "lost")

    restored = restore_text(client, ollama_model, timeline, log)
    restored, filled = restore_gaps_with_llm(
        client, ollama_model, restored,
        lang_hint=f"Язык оригинала: {info.language}." if info.language else "",
        log=log)
    llm_text = timeline_to_text(restored)

    return dict(
        seed=seed, fragment_start_s=start, fragment_end_s=end,
        lost_words=len(lost_text.split()), lost_text=lost_text,
        gaps_detected=gaps, gaps_filled=filled,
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
    ap.add_argument("--mask", default="noise", choices=["noise", "silence"],
                    help="чем заглушать: шумом на уровне речи (передача шла, но неразборчива) или цифровой тишиной (сигнал пропал)")
    ap.add_argument("--pause-gap", type=float, default=PAUSE_GAP,
                    help="минимальный разрыв между сегментами, который вообще рассматривается как пауза или пропуск (как одноимённый флаг конвейера)")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("-o", "--out",
                    default=os.path.join(ROOT, "reports", "restore_recall.json"))
    args = ap.parse_args()

    import logging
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
                      pause_gap=args.pause_gap)
        points.append(p)
        print(f"  сид {seed}: вырезано {p['fragment_start_s']}-{p['fragment_end_s']}с "
              f"({p['lost_words']} слов), пропусков найдено {p['gaps_detected']} "
              f"(восстановлено {p['gaps_filled']}), "
              f"recall фрагмента {p['fragment_recall_raw']:.3f} -> "
              f"{p['fragment_recall_llm']:.3f}", flush=True)
        print(f"          вырезано: «{p['lost_text']}»", flush=True)

    mean = lambda k: round(float(np.mean([p[k] for p in points])), 3)  # noqa: E731
    summary = dict(
        n=len(points),
        fragment_s=args.fragment_s,
        mask=args.mask,
        pause_gap=args.pause_gap,
        lost_words_mean=mean("lost_words"),
        gaps_detected_mean=mean("gaps_detected"),
        gaps_filled_mean=mean("gaps_filled"),
        fragment_recall_raw=mean("fragment_recall_raw"),
        fragment_recall_llm=mean("fragment_recall_llm"),
        # Общий recall по всей записи — ровно та величина, которой мерили
        # раньше. Приводится рядом, чтобы было видно, насколько она слепа
        # к тому же самому событию.
        word_recall_raw=round(float(np.mean(
            [word_recall(reference, p["raw_text"]) for p in points])), 3),
        word_recall_llm=round(float(np.mean(
            [word_recall(reference, p["llm_text"]) for p in points])), 3),
        insertion_rate_raw=round(float(np.mean(
            [insertion_rate(reference, p["raw_text"]) for p in points])), 3),
        insertion_rate_llm=round(float(np.mean(
            [insertion_rate(reference, p["llm_text"]) for p in points])), 3),
    )

    report = dict(track=args.track, whisper=args.whisper_size,
                  ollama_model=args.ollama_model, fragment_s=args.fragment_s,
                  mask=args.mask,
        pause_gap=args.pause_gap,
                  reference=reference, summary=summary, points=points)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nОтчёт: {args.out}")

    print(f"\n{'показатель':38} {'сырой ASR':>10} {'+ LLM':>10}")
    print(f"{'recall ПО ФРАГМЕНТУ (главное)':38} "
          f"{summary['fragment_recall_raw']:10.3f} {summary['fragment_recall_llm']:10.3f}")
    print(f"{'общий word_recall (мерили раньше)':38} "
          f"{summary['word_recall_raw']:10.3f} {summary['word_recall_llm']:10.3f}")
    print(f"{'доля вставок':38} "
          f"{summary['insertion_rate_raw']:10.3f} {summary['insertion_rate_llm']:10.3f}")
    print(f"\nПропусков найдено в среднем {summary['gaps_detected_mean']}, "
          f"восстановлено {summary['gaps_filled_mean']}; "
          f"в вырезанном фрагменте {summary['lost_words_mean']} слов.")


if __name__ == "__main__":
    main()
