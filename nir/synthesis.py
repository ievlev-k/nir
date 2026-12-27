"""Озвучивание блоков, сборка PCM и подгонка длительности."""


import asyncio
import json
import logging
import os
import random
import tempfile

import numpy as np

from .audio_io import TTS_SAMPLE_RATE, decode_mp3_to_pcm, encode_pcm_to_mp3, make_silence
from .timeline import timeline_to_text
from .timing import block_rates, block_targets, block_timing_error, clamp_rate, rate_for_duration
from .translation import shorten_translation


# Повторы синтеза: сервис edge-tts отказывает случайно.
TTS_ATTEMPTS = 6


async def synth_block_to_file(text: str, voice: str, rate_percent: int, out_path: str,
                              log: logging.Logger = None) -> None:
    """Сервис Microsoft отказывает случайно: замер 04.11.2026 на одной записи
    дал пустой ответ примерно в каждом шестом запросе, причём на тех же
    текстах, что до и после отдавались нормально. Поэтому повторов много, а
    пауза растёт — ровная пауза в полторы секунды не спасала."""
    import edge_tts

    rate = f"{rate_percent:+d}%"
    for attempt in range(TTS_ATTEMPTS):
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate)
            await comm.save(out_path)
            return
        except Exception as e:
            if log:
                log.warning("edge-tts не вернул аудио (попытка %d/%d): %s",
                            attempt + 1, TTS_ATTEMPTS, e)
            if attempt + 1 == TTS_ATTEMPTS:
                raise
            # Нарастающая пауза со случайной добавкой: параллельные задания
            # иначе повторяют запрос одновременно.
            await asyncio.sleep(min(1.0 * 2 ** attempt, 8.0) + random.random())


async def render_timeline(timeline: list, voice: str, rate_percent,
                          tmp_dir: str, log: logging.Logger, jobs: int = 6):
    """Синтезирует каждый блок речи по отдельности, без SSML: edge-tts
    озвучивает теги буквально, поэтому паузы вставляются настоящей тишиной
    между PCM-кусками. Блоки синтезируются параллельно (до `jobs` запросов),
    а склейка идёт по заранее построенному плану, поэтому порядок сохраняется.

    `rate_percent` — одно число на всю дорожку либо список поправок по одной
    на блок (поблочная подгонка ритма). Возвращает (PCM, длительность речи,
    длительности блоков)."""
    # 1. План: что и в каком порядке склеивать. Синтез ещё не начат.
    plan = []           # ("silence", секунды) | ("speech", номер_блока)
    speech_jobs = []    # (номер_блока, текст, голос)
    prev_was_speech = False
    for item in timeline:
        if item["type"] in ("pause", "lost"):
            # Невосстановленный пропуск озвучивается тишиной той же длины:
            # содержание утрачено, но структура передачи сохраняется.
            plan.append(("silence", item["duration"]))
            prev_was_speech = False
            continue
        text = item["text"].strip()
        if not text:
            continue
        if prev_was_speech:
            # короткая техническая пауза между соседними речевыми блоками без
            # явной паузы в оригинале — иначе слова из разных вызовов TTS
            # склеиваются встык.
            plan.append(("silence", 0.12))
        block_no = len(speech_jobs)
        speech_jobs.append((block_no, text, item.get("tts_voice", voice)))
        plan.append(("speech", block_no))
        prev_was_speech = True

    # 2. Параллельный синтез: без ограничения числа запросов edge-tts на
    # десятках блоков начинает отвечать ошибками.
    semaphore = asyncio.Semaphore(max(1, jobs))

    def rate_for(block_no: int) -> int:
        if isinstance(rate_percent, (list, tuple)):
            return int(rate_percent[block_no]) if block_no < len(rate_percent) else 0
        return int(rate_percent)

    async def synth(block_no: int, text: str, block_voice: str) -> np.ndarray:
        async with semaphore:
            rate = rate_for(block_no)
            tmp_path = os.path.join(tmp_dir, f"block_{rate:+d}_{block_no:03d}.mp3")
            await synth_block_to_file(text, block_voice, rate, tmp_path, log=log)
            return decode_mp3_to_pcm(tmp_path)

    rendered = await asyncio.gather(*(synth(*job) for job in speech_jobs))

    # 3. Сборка строго по плану.
    pieces = []
    speech_duration = 0.0
    for kind, value in plan:
        if kind == "silence":
            pieces.append(make_silence(value))
        else:
            pcm = rendered[value]
            pieces.append(pcm)
            speech_duration += len(pcm) / TTS_SAMPLE_RATE
    combined = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int16)
    block_durations = [len(p) / TTS_SAMPLE_RATE for p in rendered]
    return combined, speech_duration, block_durations


def synthesize_speech(args, client, translated, pre_deduped, target_speech_duration,
                      restored_pause_durations, restored_lost_durations,
                      output, stem, work_dir, log) -> dict:
    """Этап 5: пересинтез речи с настоящими паузами и подгонка тайминга.

    Первый проход измеряет естественную длительность синтеза, второй
    применяет поправку скорости — общую или поблочную. Если поправки не
    хватает, перевод сокращается. Результат кодируется в mp3 здесь же.
    Возвращает показатели тайминга и уточнённую целевую длительность
    (из неё вычитаются невосстановленные пропуски)."""
    # Невосстановленные пропуски озвучиваются тишиной, поэтому речью их
    # заполнять не надо — иначе файл выйдет длиннее оригинала. Точная
    # целевая длительность известна только здесь.
    unrestored_lost_duration = sum(t["duration"] for t in translated
                                   if t["type"] == "lost")
    if unrestored_lost_duration:
        target_speech_duration = max(0.0, target_speech_duration - unrestored_lost_duration)
        log.info("Невосстановленных пропусков на %.1fс — они озвучиваются тишиной, "
                 "целевая длительность речи уменьшена до %.1fс",
                 unrestored_lost_duration, target_speech_duration)

    # Считаем цели и при выключенной подгонке, чтобы измерить ошибку ритма.
    per_block_targets, original_count, translated_count = block_targets(
        pre_deduped, translated, target_speech_duration, args.structured_llm)
    if per_block_targets is not None:
        log.info("Поблочные цели: блоков %d, соответствие 1:1%s",
                 len(per_block_targets),
                 "" if args.per_block_timing else " (подгонка выключена, только замер)")
    else:
        log.info("Поблочное соответствие не установлено: блоков в оригинале %d, "
                 "после LLM %d — применяется общая поправка",
                 original_count, translated_count)

    # --- Шаг 5: TTS с настоящими паузами (без SSML — edge-tts озвучивает
    # <break> буквально как текст, поэтому паузы вставляются как тишина
    # между декодированными PCM-кусками) ---
    log.info("[5/5] Озвучка (%s)...", args.voice)
    with tempfile.TemporaryDirectory(prefix="pipeline_tts_", ignore_cleanup_errors=True) as tmp_dir:
        pcm, speech_duration, block_durations = asyncio.run(
            render_timeline(translated, args.voice, 0, tmp_dir, log, jobs=args.tts_jobs))
        log.info("Проход 1: длительность речи %.1fс (цель %.1fс)", speech_duration, target_speech_duration)

        rate_percent = 0
        rate_clamped = False
        translation_shortened = False
        per_block_rates = None
        per_block_error_pct = None
        if not args.no_timing_align and speech_duration > 0 and target_speech_duration > 0:
            wanted_rate = rate_for_duration(speech_duration, target_speech_duration)
            rate_percent = clamp_rate(wanted_rate, int(args.rate_clamp))
            rate_clamped = wanted_rate != rate_percent
            if rate_clamped:
                log.warning("Подгонка тайминга упёрлась в предел ±%d%% (требовалось %+d%%): "
                            "перевод слишком отличается по длине от оригинала.",
                            int(args.rate_clamp), wanted_rate)

            # Перевод длиннее, чем можно ускорить речью — сокращаем САМ
            # ТЕКСТ, как это делается в автодубляже, вместо того чтобы
            # тянуть скорость за предел разборчивости.
            if rate_clamped and wanted_rate > 0 and not args.no_shorten:
                candidate = shorten_translation(
                    args, client, translated, target_speech_duration / max(speech_duration, 0.1),
                    restored_pause_durations, restored_lost_durations, log)
                if candidate is not None:
                    translated = candidate
                    pcm, speech_duration, block_durations = asyncio.run(
                        render_timeline(translated, args.voice, 0, tmp_dir,
                                        log, jobs=args.tts_jobs))
                    rate_percent = clamp_rate(rate_for_duration(speech_duration, target_speech_duration),
                                              int(args.rate_clamp))
                    translation_shortened = True
            if (args.per_block_timing and per_block_targets
                    and len(block_durations) == len(per_block_targets)):
                per_block_rates = block_rates(block_durations, per_block_targets, int(args.rate_clamp))
                log.info("Подгонка тайминга поблочно: поправки %s", per_block_rates)
                pcm, speech_duration, block_durations = asyncio.run(
                    render_timeline(translated, args.voice, per_block_rates,
                                    tmp_dir, log, jobs=args.tts_jobs))
                # Средняя ошибка по блокам: суммарная длительность может
                # сойтись и при полностью разъехавшемся ритме.
                per_block_error_pct = block_timing_error(block_durations, per_block_targets)
                rate_percent = int(round(sum(per_block_rates) / len(per_block_rates))) \
                    if per_block_rates else 0
                log.info("Проход 2 (поблочно): длительность речи %.1fс (цель %.1fс), "
                         "средняя ошибка по блокам %.1f%%",
                         speech_duration, target_speech_duration,
                         per_block_error_pct if per_block_error_pct is not None else -1)
            elif abs(rate_percent) >= 3:
                log.info("Подгонка тайминга: перерендер речи со скоростью %+d%%", rate_percent)
                pcm, speech_duration, block_durations = asyncio.run(
                    render_timeline(translated, args.voice, rate_percent, tmp_dir, log, jobs=args.tts_jobs))
                log.info("Проход 2: длительность речи %.1fс (цель %.1fс)", speech_duration, target_speech_duration)
            else:
                log.info("Подгонка тайминга: расхождение <3%%, второй проход не требуется")
                rate_percent = 0

        # Ошибка по блокам считается и без поблочной подгонки — иначе
        # сравнить два режима нечем.
        if per_block_error_pct is None and per_block_targets \
                and len(block_durations) == len(per_block_targets):
            per_block_error_pct = block_timing_error(block_durations, per_block_targets)

    encode_pcm_to_mp3(pcm, TTS_SAMPLE_RATE, output)

    if args.keep_intermediate:
        if args.structured_llm:
            with open(os.path.join(work_dir, f"{stem}_spoken_timeline.json"), "w", encoding="utf-8") as f:
                json.dump(translated, f, ensure_ascii=False, indent=2)
        with open(os.path.join(work_dir, f"{stem}_timing_plan.txt"), "w", encoding="utf-8") as f:
            f.write(f"# применённая скорость речи: {rate_percent:+d}%\n")
            f.write(f"# целевая длительность речи: {target_speech_duration:.1f}с, "
                    f"фактическая: {speech_duration:.1f}с\n\n")
            f.write(timeline_to_text(translated))
    return dict(
        speech_duration=speech_duration,
        target_speech_duration=target_speech_duration,
        rate_percent=rate_percent, rate_clamped=rate_clamped,
        translation_shortened=translation_shortened,
        per_block_rates=per_block_rates,
        per_block_error_pct=per_block_error_pct,
    )
