"""Оценка метода по стадиям на контролируемых данных.

Чистая речь с известным текстом проходит через симулятор AM-канала и
распознаётся, затем считаются метрики на трёх стадиях: сырой ASR, после
код-уровневой дедупликации и после восстановления моделью. Два сценария
канала: замирание с повтором фразы и замирание с провалом сигнала.
Итог — reports/eval_report.json.

Запуск (из корня проекта):
  python bench/evaluate_metrics.py
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile

# Корень проекта в sys.path: стенд лежит в bench/, а пакет nir/ — рядом.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import edge_tts

# Пути по умолчанию считаются от корня проекта, а не от текущего каталога.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from faster_whisper import WhisperModel
from openai import OpenAI

from nir.am_channel_sim import read_audio, simulate_am_channel, write_wav
from nir.metrics import evaluate as evaluate_all
from nir.runmeta import ollama_version, run_meta
from nir.metrics import word_error_rate
from nir.pipeline import (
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

# Эталон длинный (около 45 с) намеренно: событие замирания с паузами
# занимает порядка 15 с и на короткой записи съедало почти весь текст.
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

# Два сценария вместо одного смешанного: иначе в части записей целевого
# артефакта просто нет, и усреднённый результат ничего о нём не говорит.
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
            # Блоки-пропуски появляются, только если таймлайн строился с
            # классификатором «сигнал был или была тишина» (см. snr_sweep.py).
            blocks.append(f"БЛОК {n}: [[ПРОПУСК {item['duration']}с]]")
        else:
            filled = "(уверенно)" if item.get("filled") else "(нужно восстановить)"
            blocks.append(f"БЛОК {n}: [{item['start']}с-{item['end']}с] {item['text']} {filled}")
    raw = chat(client, ollama_model, system="",
              user=RESTORE_PROMPT.format(lang_hint="Язык оригинала: ru.",
                                          timeline_text="\n".join(blocks)),
              temperature=0.4, log=log)
    # Без extract_after_marker служебная строка ###РЕЗУЛЬТАТ### попадает в
    # восстановленный текст отдельным блоком и завышает WER.
    restored = merge_duplicates(parse_llm_timeline(
        clean_response(extract_after_marker(raw, RESTORE_MARKER))))
    if not restored:
        restored = [dict(t) for t in timeline]
    original_pauses = [t["duration"] for t in timeline if t["type"] == "pause"]
    # allowed_lost обязателен, если таймлайн строился с классификатором
    # пропусков: иначе фильтр снимает каждый [[ПРОПУСК]] как выдуманный, и
    # до восстановления содержания дело не доходит.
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

                    # Метод в чистом виде: только код-уровневая дедупликация
                    # AM-дублей, без LLM.
                    deduped = merge_duplicates(timeline)
                    dedup_text = " ".join(t["text"] for t in deduped if t["type"] == "speech")
                    wer_dedup = word_error_rate(REFERENCE_TEXT, dedup_text)

                    restored = restore_text(client, args.ollama_model, timeline, log)
                    restored_text = " ".join(t["text"] for t in restored if t["type"] == "speech")
                    wer_after = word_error_rate(REFERENCE_TEXT, restored_text)

                    s, p = count_blocks(timeline)
                    ds, dp = count_blocks(deduped)
                    rs, rp = count_blocks(restored)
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
        "meta": run_meta(whisper=args.whisper_size,
                         ollama_model=args.ollama_model,
                         ollama=ollama_version(args.ollama_url),
                         points=len(results)),
        "scenarios": {k: v["label"] for k, v in SCENARIOS.items()},
        "per_sample": results,
        "summary_by_scenario_and_snr": summary,
        "summary_by_scenario": summary_by_scenario,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nОтчёт: {args.output}")


if __name__ == "__main__":
    main()
