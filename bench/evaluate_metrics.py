"""
Контролируемая количественная оценка метода: чистая речь (известный текст)
-> симулированный AM-канал (am_channel_sim.py) -> faster-whisper -> сравнение
WER (Word Error Rate) ДО и ПОСЛЕ этапа восстановления (LLM-дедупликация +
код-уровневые проверки из pipeline.py) относительно исходного текста.

Запуск:
  python bench/evaluate_metrics.py            # -> reports/eval_report.json
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile

# Стенд лежит в bench/, а пакет nir/ — рядом с ним, поэтому корень проекта
# добавляется в sys.path: так скрипт запускается и как `python bench/имя.py`,
# и как `python -m bench.имя`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nir import env_setup  # noqa: E402

env_setup.prepare()

import edge_tts  # noqa: E402

# Пути по умолчанию считаются от КОРНЯ проекта, а не от текущего каталога:
# стенд лежит в bench/, а данные и отчёты — в data/ и reports/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from openai import OpenAI  # noqa: E402

from nir.am_channel_sim import read_audio, simulate_am_channel, write_wav  # noqa: E402
from nir.metrics import evaluate as evaluate_all  # noqa: E402
from nir.metrics import word_error_rate  # noqa: E402
from nir.pipeline import (  # noqa: E402
    RESTORE_MARKER,
    RESTORE_PROMPT,
    build_timeline,
    chat,
    clean_response,
    count_blocks,
    extract_after_marker,
    filter_invented_pauses,
    merge_duplicates,
    normalize_for_compare,
    parse_llm_timeline,
    timeline_to_text,
)

# Эталон намеренно длинный (около 45 с). Событие замирания вместе с
# разделяющими паузами занимает порядка 15 с, и на прежней 22-секундной
# записи оно съедало почти весь текст: WER упирался в 0.6-0.7 просто
# потому, что распознавать было уже нечего, а не из-за свойств метода.
REFERENCE_SENTENCES = [
    "Экономика региона продолжает расти несмотря на трудности.",
    "Сегодня утром был зафиксирован сильный порыв ветра над побережьем.",
    "Судно вышло из порта в направлении северного маршрута.",
    "Метеослужба предупреждает о возможных грозах во второй половине дня.",
    "Диспетчер подтвердил получение сигнала и продолжил наблюдение.",
    "Всем судам рекомендовано держаться прибрежных маршрутов.",
    "Аварийная частота прослушивается круглосуточно без перерывов.",
    "Высота волны в открытом море достигает трёх с половиной метров.",
    "Береговые посты продолжают наблюдение и докладывают об изменениях.",
    "Плановая передача сводки состоится ровно через три часа.",
]
REFERENCE_TEXT = " ".join(REFERENCE_SENTENCES)

SNR_LEVELS_DB = [10.0, 5.0, 0.0]
SEEDS = [1, 2, 3]
VOICE = "ru-RU-DmitryNeural"

# Два сценария деградации канала вместо одного смешанного. Раньше замер шёл
# с параметрами по умолчанию (одно замирание, с вероятностью 0.5 дающее
# повтор), поэтому в половине записей ПРОСТО НЕ БЫЛО того артефакта, ради
# устранения которого метод и создан, — и усреднённый результат ничего не
# говорил ни про дубли, ни про их отсутствие. Разделение сценариев
# показывает, где метод работает, а где нет, вместо одного смазанного числа.
SCENARIOS = {
    "duplicates": {
        "label": "замирания с ПОВТОРОМ фразы (целевой артефакт метода)",
        "params": {"repeat_prob": 1.0, "n_events": 1},
    },
    "dropouts": {
        "label": "замирания с ПРОВАЛОМ сигнала (повторов нет)",
        "params": {"repeat_prob": 0.0, "n_events": 1},
    },
}


async def synth_clean(text: str, path: str) -> None:
    comm = edge_tts.Communicate(text, VOICE)
    await comm.save(path)


def transcribe(model: WhisperModel, path: str):
    segments, info = model.transcribe(
        path, condition_on_previous_text=False, temperature=0.0,
        vad_filter=True, word_timestamps=True)
    return list(segments), info


def restore_text(client, ollama_model, timeline, log, allowed_lost=None):
    blocks = []
    for n, item in enumerate(timeline):
        if item["type"] == "pause":
            blocks.append(f"БЛОК {n}: [[ПАУЗА {item['duration']}с]]")
        elif item["type"] == "lost":
            # Блоки-пропуски появляются только когда таймлайн строится с
            # классификатором «сигнал был или была тишина». Этот стенд его
            # не использовал, поэтому ветки не было вовсе и на первом же
            # пропуске helper падал с KeyError('text') — см. snr_sweep.py,
            # который строит таймлайн именно так.
            blocks.append(f"БЛОК {n}: [[ПРОПУСК {item['duration']}с]]")
        else:
            filled = "(уверенно)" if item.get("filled") else "(нужно восстановить)"
            blocks.append(f"БЛОК {n}: [{item['start']}с-{item['end']}с] {item['text']} {filled}")
    raw = chat(client, ollama_model, system="",
              user=RESTORE_PROMPT.format(lang_hint="Язык оригинала: ru.",
                                          timeline_text="\n".join(blocks)),
              temperature=0.4, log=log)
    # extract_after_marker обязателен: без него служебная строка
    # ###РЕЗУЛЬТАТ###, которой модель обязана начинать ответ, попадала в
    # «восстановленный» текст отдельным блоком и добавляла лишнее слово в
    # КАЖДЫЙ замер — WER после восстановления получался систематически
    # завышенным, а вывод «восстановление ухудшает результат» — частично
    # артефактом этой ошибки, а не свойством метода.
    restored = merge_duplicates(parse_llm_timeline(
        clean_response(extract_after_marker(raw, RESTORE_MARKER))))
    if not restored:
        restored = [dict(t) for t in timeline]
    original_pauses = [t["duration"] for t in timeline if t["type"] == "pause"]
    # allowed_lost обязателен, если таймлайн строился с классификатором
    # пропусков: без него фильтр считает выдуманным КАЖДЫЙ [[ПРОПУСК]],
    # снимает его — и до восстановления содержания дело не доходит вовсе.
    # Именно так на развёртке по SNR получалось «восстановлено 0» во всех
    # точках: маркеры снимались за шаг до восстановителя.
    if allowed_lost is None:
        allowed_lost = [t["duration"] for t in timeline if t["type"] == "lost"]
    restored = filter_invented_pauses(restored, original_pauses, log,
                                      allowed_lost=allowed_lost)
    return restored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output",
                    default=os.path.join(ROOT, "reports", "eval_report.json"))
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    log = logging.getLogger("eval")

    client = OpenAI(base_url=args.ollama_url + "/v1", api_key="ollama")
    model = WhisperModel(args.whisper_size, device=args.device, compute_type=args.compute_type)

    results = []
    with tempfile.TemporaryDirectory(prefix="eval_") as tmp:
        clean_audio_path = os.path.join(tmp, "clean.mp3")
        asyncio.run(synth_clean(REFERENCE_TEXT, clean_audio_path))
        clean_audio, sr = read_audio(clean_audio_path)
        print(f"Эталонная запись: {len(clean_audio)/sr:.1f}с, текст: {REFERENCE_TEXT!r}")

        for scenario, spec in SCENARIOS.items():
            print(f"\n--- Сценарий: {spec['label']} ---")
            for snr in SNR_LEVELS_DB:
                for seed in SEEDS:
                    noisy = simulate_am_channel(clean_audio, sr, snr_db=snr, seed=seed,
                                                **spec["params"])
                    noisy_path = os.path.join(tmp, f"noisy_{scenario}_{snr}_{seed}.wav")
                    write_wav(noisy_path, noisy, sr)

                    segments, info = transcribe(model, noisy_path)
                    timeline = build_timeline(segments, pause_gap=2.5, conf_threshold=-0.8,
                                              word_conf_threshold=0.4, log=log)
                    raw_text = " ".join(t["text"] for t in timeline if t["type"] == "speech")
                    wer_before = word_error_rate(REFERENCE_TEXT, raw_text)

                    # Ключевой замер метода в чистом виде: ТОЛЬКО код-уровневая
                    # дедупликация AM-дублей, без LLM. Раньше «объединено
                    # дублей» считалось как разница числа блоков до и после
                    # LLM-этапа — эта величина смешивала дедупликацию с тем,
                    # что LLM просто потеряла или склеила блоки, и ничего не
                    # говорила о механизме, ради которого метод создан.
                    deduped = merge_duplicates(timeline)
                    dedup_text = " ".join(t["text"] for t in deduped if t["type"] == "speech")
                    wer_dedup = word_error_rate(REFERENCE_TEXT, dedup_text)

                    restored = restore_text(client, args.ollama_model, timeline, log)
                    restored_text = " ".join(t["text"] for t in restored if t["type"] == "speech")
                    wer_after = word_error_rate(REFERENCE_TEXT, restored_text)

                    s, p = count_blocks(timeline)
                    ds, dp = count_blocks(deduped)
                    rs, rp = count_blocks(restored)
                    # Полный набор метрик на каждой стадии: WER для
                    # сопоставимости с прежними замерами, recall и вставки —
                    # чтобы отличить восстановление от сочинения, ложные
                    # повторы — чтобы увидеть AM-артефакт, который WER не
                    # показывает вовсе.
                    stages = {
                        "raw": evaluate_all(REFERENCE_TEXT, raw_text),
                        "after_dedup": evaluate_all(REFERENCE_TEXT, dedup_text),
                        "after_llm": evaluate_all(REFERENCE_TEXT, restored_text),
                    }
                    row = {
                        "scenario": scenario,
                        "metrics_by_stage": stages,
                        "snr_db": snr,
                        "seed": seed,
                        "raw_segments": s,
                        "deduped_segments": ds,
                        "restored_segments": rs,
                        "code_dedup_merged": max(0, s - ds),
                        "raw_transcript": raw_text,
                        "deduped_transcript": dedup_text,
                        "restored_transcript": restored_text,
                        "wer_before_restoration": round(wer_before, 3),
                        "wer_after_code_dedup": round(wer_dedup, 3),
                        "wer_after_restoration": round(wer_after, 3),
                        "wer_relative_improvement_pct": (
                            round((wer_before - wer_after) / wer_before * 100, 1)
                            if wer_before > 0 else 0.0),
                    }
                    results.append(row)
                    print(f"SNR={snr:+.0f}dB seed={seed}  сегм. {s}->{ds}(код)->{rs}(LLM)  "
                          f"WER {wer_before:.2f} -> {wer_dedup:.2f}(код) -> {wer_after:.2f}(LLM)")

    def summarize(rows):
        def stage_mean(stage, key):
            return round(float(np.mean([r["metrics_by_stage"][stage][key] for r in rows])), 3)

        out = {"n": len(rows),
               "total_code_dedup_merged": sum(r["code_dedup_merged"] for r in rows)}
        # По каждой стадии — полный набор: WER для сопоставимости с прежними
        # замерами, recall/вставки для разделения восстановления и сочинения,
        # ложные повторы как прямая мера AM-артефакта.
        for stage in ("raw", "after_dedup", "after_llm"):
            for key in ("wer", "word_recall", "insertion_rate", "false_repeats"):
                out[f"{stage}_{key}"] = stage_mean(stage, key)
        return out

    grouped = {}
    for r in results:
        grouped.setdefault((r["scenario"], r["snr_db"]), []).append(r)
    summary = {f"{scenario}@{snr:+.0f}dB": summarize(rows)
               for (scenario, snr), rows in grouped.items()}

    by_scenario = {}
    for r in results:
        by_scenario.setdefault(r["scenario"], []).append(r)
    summary_by_scenario = {s: summarize(rows) for s, rows in by_scenario.items()}

    report = {
        "scenarios": {k: v["label"] for k, v in SCENARIOS.items()},
        "per_sample": results,
        "summary_by_scenario_and_snr": summary,
        "summary_by_scenario": summary_by_scenario,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== Итог ===")
    for scenario, spec in SCENARIOS.items():
        st = summary_by_scenario[scenario]
        print(f"\n{spec['label']}:")
        print(f"  дублей объединено кодом: {st['total_code_dedup_merged']}")
        print(f"  {'стадия':<12} {'WER':>6} {'recall':>7} {'вставки':>8} {'ложн.повт':>10}")
        for stage, label in (("raw", "сырой ASR"), ("after_dedup", "+дедуп"),
                             ("after_llm", "+LLM")):
            print(f"  {label:<12} {st[stage + '_wer']:>6.3f} {st[stage + '_word_recall']:>7.3f} "
                  f"{st[stage + '_insertion_rate']:>8.3f} {st[stage + '_false_repeats']:>10.2f}")
    print(f"\nПолный отчёт: {args.output}")


if __name__ == "__main__":
    main()
