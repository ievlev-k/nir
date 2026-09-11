r"""Откуда берутся повторы: АМ-тракт или сам распознаватель?

Вопрос, ради которого написан этот стенд. Работа с самого начала
приписывала повторяющиеся фразы АМ-каналу («автоподстройка, замирание,
фразу передали дважды»), но в литературе документировано, что
[Whisper сам зацикливается на тишине и шуме](https://arxiv.org/pdf/2501.11378).
Оба объяснения дают один и тот же симптом, и до сих пор в работе не было
ни одного замера, который бы их РАЗДЕЛЯЛ. Более того, замер
`evaluate_metrics.py` косвенно указывал на второе объяснение: повторов
оказалось больше в сценарии, где канал повторов не создавал вовсе.

Как разделяются причины. План скрещённый: СТРУКТУРА записи отдельно,
СОСТОЯНИЕ КАНАЛА отдельно. Из одной и той же чистой записи собираются
четыре структуры —

  чисто           — контроль без искажений: сколько повторов даёт
                    распознаватель сам по себе, то есть уровень фона;
  провалы         — вставлены провалы сигнала, НИ ОДНОГО повтора в звуке
                    нет. Любой найденный повтор здесь — целиком заслуга
                    распознавателя;
  повтор          — фраза продублирована в самом звуке, провалов нет:
                    верхняя оценка того, что даёт «настоящая» причина;
  провалы+повтор  — полный АМ-артефакт, как его моделирует `am_channel_sim`.

— и каждая прогоняется через несколько состояний канала: без шума, при
двух уровнях аддитивного шума и отдельно при замираниях. Последний уровень
обязателен: без замираний распознавание на этой дорожке остаётся слишком
хорошим (WER около 0.2), а прежний замер `evaluate_metrics.py`, где
повторов было много, работал при WER около 0.55 — сравнивать причины надо
на сопоставимом качестве распознавания.

Читается результат так: если «провалы» дают повторов столько же или больше,
чем «повтор», источник — распознаватель, и причинное утверждение работы
надо переформулировать. Если повторы появляются только там, где дубль есть
в звуке, — подтверждается исходное объяснение через радиотракт.

Второй вопрос того же стенда: **не решается ли задача штатными средствами
Whisper?** Конвейер зовёт распознаватель с `temperature=0.0`, что отключает
откат по температуре, и без порогов `compression_ratio_threshold` /
`logprob_threshold` — то есть все встроенные защиты от зацикливания
выключены. Любой рецензент спросит, не хватит ли их вместо LLM-этапа.
Поэтому каждое условие распознаётся ДВАЖДЫ: с текущими настройками
конвейера и со штатными защитами Whisper. Это первый базовый уровень в
работе — до сих пор метод сравнивался только сам с собой.

Запуск:
  python bench/repeat_origin.py          # -> reports/repeat_origin_report.json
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


# Пути по умолчанию считаются от КОРНЯ проекта, а не от текущего каталога:
# стенд лежит в bench/, а данные и отчёты — в data/ и reports/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from nir.am_channel_sim import read_audio, write_wav  # noqa: E402
from nir.metrics import evaluate as evaluate_all  # noqa: E402
from nir.pipeline import build_timeline, merge_duplicates  # noqa: E402

# Длительность вставляемого провала. Порог VAD faster-whisper закрывает
# сегмент примерно после 2 с тишины: более короткий провал сегмент не
# разбивает, и ни зацикливание, ни дедупликация на нём не наблюдаются.
GAP_S = 2.2
# Длительность дублируемого куска речи. Три секунды — это одна-две фразы
# радиообмена, ровно тот масштаб, на котором работает межблочная
# дедупликация (`merge_duplicates` сравнивает блоки Whisper целиком).
PHRASE_S = 3.0
SEEDS = [1, 2, 3]


def _silence(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.float32)


def _positions(total: int, count: int, margin: int, rng) -> list:
    """Точки вставки, разнесённые так, чтобы события не наезжали друг на
    друга и не попадали в самое начало и конец записи."""
    lo, hi = margin, total - margin
    step = (hi - lo) // max(1, count)
    return sorted(int(lo + step * i + rng.integers(0, max(1, step // 2)))
                  for i in range(count))


def _fading_envelope(n: int, sr: int, rng, fade_rate_hz: float = 0.25) -> np.ndarray:
    """Огибающая медленных замираний — та же модель, что в `am_channel_sim`.

    Вынесена сюда, потому что замирания оказались отдельным фактором: без
    них распознаватель на этой дорожке не зацикливается ни при каком
    уровне шума, а с ними — начинает. Держать модель одинаковой с
    симулятором канала важно, чтобы результаты двух стендов были
    сопоставимы."""
    t = np.arange(n) / sr
    fade = np.ones(n)
    for _ in range(4):
        f = fade_rate_hz * rng.uniform(0.3, 2.0)
        fade *= (1.0 + 0.9 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)))
    fade = fade / np.percentile(fade, 75)
    return np.clip(fade, 0.03, 1.0)


def make_condition(clean: np.ndarray, sr: int, structure: str, seed: int,
                   snr_db=None, fade: bool = False, n_events: int = 2) -> np.ndarray:
    """Собирает запись с заданной СТРУКТУРОЙ (провалы и/или повтор) и
    заданным уровнем шума.

    Структура и шум разнесены намеренно: только скрестив их, можно
    отличить «повтор пришёл из звука» от «распознаватель зациклился на
    тишине». При одном лишь высоком качестве сигнала зацикливание не
    наступает и разделить причины нельзя."""
    rng = np.random.default_rng(seed)
    gap_n = int(GAP_S * sr)
    phrase_n = int(PHRASE_S * sr)
    margin = int(5.0 * sr)

    if structure == "чисто":
        out = clean.copy()
    elif structure in ("провалы", "повтор", "провалы+повтор"):
        pos = _positions(len(clean), n_events, margin + phrase_n, rng)
        pieces = []
        prev = 0
        for p in pos:
            pieces.append(clean[prev:p])
            if structure in ("провалы", "провалы+повтор"):
                # Провал сигнала: передача прервалась, содержание утрачено.
                pieces.append(_silence(gap_n))
            if structure in ("повтор", "провалы+повтор"):
                # Повтор: фраза, которая прозвучит следом, звучит ещё раз
                # ДО неё. Копия берётся из будущего куска, поэтому эталонный
                # текст не меняется, а в звуке появляется настоящий дубль.
                phrase = clean[p:p + phrase_n]
                pieces.append(phrase.copy())
                if structure == "провалы+повтор":
                    pieces.append(_silence(gap_n))
            prev = p
        pieces.append(clean[prev:])
        out = np.concatenate(pieces)
    else:
        raise ValueError(structure)

    if fade:
        # Замирания применяются ДО шума: в реальном канале шум добавляется
        # приёмником уже к ослабленному сигналу, поэтому в провале
        # замирания отношение сигнал/шум падает, а не сохраняется.
        out = out * _fading_envelope(len(out), sr, rng)

    if snr_db is not None:
        # Шум считается от мощности РЕЧИ, а не всей дорожки: иначе
        # вставленная тишина занижала бы оценку мощности сигнала, и записи
        # с провалами получали бы систематически больше шума, чем без них.
        speech = clean[np.abs(clean) > 1e-3]
        power = float(np.mean(speech ** 2)) if speech.size else 1e-9
        noise_power = power / (10 ** (snr_db / 10.0))
        out = out + rng.normal(0, np.sqrt(noise_power), len(out)).astype(np.float32)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


DECODE_MODES = {
    # Как зовёт распознаватель конвейер сегодня: откат по температуре
    # отключён (`temperature=0.0`), пороги зацикливания не заданы.
    "конвейер": dict(temperature=0.0),
    # Штатные средства Whisper против зацикливания: откат по температуре
    # плюс пороги коэффициента сжатия и правдоподобия. Значения — из
    # рекомендаций самого Whisper, не подобранные.
    "защиты Whisper": dict(
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
    ),
}


def transcribe_text(model, path, mode: str):
    """Распознаёт запись и возвращает (текст, число блоков, текст после
    код-уровневой дедупликации, число блоков после неё)."""
    import logging
    quiet = logging.getLogger("repeat-origin-quiet")
    quiet.addHandler(logging.NullHandler())
    quiet.propagate = False

    segments, _info = model.transcribe(
        path, condition_on_previous_text=False, vad_filter=True,
        word_timestamps=True, **DECODE_MODES[mode])
    timeline = build_timeline(list(segments), pause_gap=2.5, conf_threshold=-0.8,
                              word_conf_threshold=0.4, log=quiet)
    raw = " ".join(t["text"] for t in timeline if t["type"] == "speech")
    deduped = merge_duplicates(timeline)
    ded = " ".join(t["text"] for t in deduped if t["type"] == "speech")
    speech = sum(1 for t in timeline if t["type"] == "speech")
    speech_ded = sum(1 for t in deduped if t["type"] == "speech")
    return raw, speech, ded, speech_ded


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-wav",
                    default=os.path.join(ROOT, "data", "testdata", "long_ru_clean.wav"))
    ap.add_argument("--track", default="long_ru")
    ap.add_argument("--snr", type=float, nargs="*", default=[6.0, 0.0],
                    help="уровни шума в дБ; к ним всегда добавляется прогон "
                         "без шума")
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--fade-snr", type=float, default=5.0,
                    help="уровень шума для прогона С ЗАМИРАНИЯМИ; пустое "
                         "значение отключает этот уровень")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("-o", "--out",
                    default=os.path.join(ROOT, "reports", "repeat_origin_report.json"))
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(ROOT, "data", "testdata", "manifest.json"),
                              encoding="utf-8"))
    track = next(t for t in manifest["tracks"] if t["name"] == args.track)
    reference = track["reference_text"]
    clean, sr = read_audio(args.clean_wav)
    print(f"Эталон «{args.track}»: {len(reference.split())} слов, {len(clean) / sr:.1f} с")

    model = WhisperModel(args.whisper_size, device=args.device,
                         compute_type=args.compute_type)

    structures = ["чисто", "провалы", "повтор", "провалы+повтор"]
    # Уровни деградации канала. Последний — с замираниями: без них на этой
    # дорожке распознавание остаётся слишком хорошим (WER около 0.2), а
    # прежний замер `evaluate_metrics.py`, где повторы и появлялись,
    # работал при WER около 0.55. Сравнивать надо на сопоставимом качестве.
    levels = [dict(snr=None, fade=False, label="без шума")]
    levels += [dict(snr=s, fade=False, label=f"{s:+.0f} дБ") for s in args.snr]
    if args.fade_snr is not None:
        levels.append(dict(snr=args.fade_snr, fade=True,
                           label=f"замирания {args.fade_snr:+.0f} дБ"))
    points = []
    with tempfile.TemporaryDirectory(prefix="repeat_origin_") as tmp:
        for level in levels:
            snr, fade, snr_label = level["snr"], level["fade"], level["label"]
            print(f"\n--- канал: {snr_label} ---", flush=True)
            for structure in structures:
                for seed in args.seeds:
                    audio = make_condition(clean, sr, structure, seed, snr, fade=fade)
                    tag = structure.replace("+", "_")
                    path = os.path.join(tmp, f"{tag}_{snr_label}_{seed}.wav".replace(" ", ""))
                    write_wav(path, audio, sr)
                    for mode in DECODE_MODES:
                        raw, n_raw, ded, n_ded = transcribe_text(model, path, mode)
                        m_raw = evaluate_all(reference, raw)
                        m_ded = evaluate_all(reference, ded)
                        points.append(dict(
                            structure=structure, snr_db=snr, fade=fade,
                            channel=snr_label, seed=seed, decode=mode,
                            duration_s=round(len(audio) / sr, 1),
                            segments=n_raw, segments_after_dedup=n_ded,
                            merged=max(0, n_raw - n_ded),
                            raw=m_raw, after_dedup=m_ded, text=raw))
                        print(f"  {structure:15} сид {seed} [{mode:14}] "
                              f"сегм. {n_raw:2}->{n_ded:2}, "
                              f"ложн.повторы {m_raw['false_repeats']:3} -> "
                              f"{m_ded['false_repeats']:3}, "
                              f"WER {m_raw['wer']:.3f}, recall {m_raw['word_recall']:.3f}",
                              flush=True)

    def sel_of(structure, channel, mode):
        return [p for p in points if p["structure"] == structure
                and p["channel"] == channel and p["decode"] == mode]

    summary = []
    for level in levels:
        for structure in structures:
            for mode in DECODE_MODES:
                sel = sel_of(structure, level["label"], mode)
                if not sel:
                    continue
                mean = lambda stage, key: round(float(np.mean(  # noqa: E731
                    [p[stage][key] for p in sel])), 3)
                summary.append(dict(
                    structure=structure, channel=level["label"],
                    snr_db=level["snr"], fade=level["fade"], decode=mode,
                    false_repeats_raw=mean("raw", "false_repeats"),
                    false_repeats_after_dedup=mean("after_dedup", "false_repeats"),
                    wer_raw=mean("raw", "wer"),
                    recall_raw=mean("raw", "word_recall"),
                    insertions_raw=mean("raw", "insertion_rate"),
                    merged_blocks=round(float(np.mean([p["merged"] for p in sel])), 2)))

    report = dict(track=args.track, whisper=args.whisper_size,
                  channel_levels=levels, gap_s=GAP_S, phrase_s=PHRASE_S,
                  seeds=args.seeds, reference=reference,
                  decode_modes=list(DECODE_MODES),
                  summary=summary, points=points)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nОтчёт: {args.out}")

    print(f"\n{'канал':>16} {'структура':16} {'декодирование':15} {'повторы':>8} "
          f"{'+дедуп':>7} {'WER':>6} {'recall':>7} {'вставки':>8} {'объед.':>7}")
    for row in summary:
        print(f"{row['channel']:>16} {row['structure']:16} {row['decode']:15} "
              f"{row['false_repeats_raw']:8.1f} {row['false_repeats_after_dedup']:7.1f} "
              f"{row['wer_raw']:6.3f} {row['recall_raw']:7.3f} "
              f"{row['insertions_raw']:8.3f} {row['merged_blocks']:7.2f}")


if __name__ == "__main__":
    main()
