"""Логирование прогона и итоговый отчёт."""


import json
import logging
import os
import sys
import time


def setup_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    if hasattr(sh.stream, "reconfigure"):
        try:
            sh.stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def finish_run(args, output, stem, work_dir, t0, info, segments_list,
               run: dict, log) -> dict:
    """Итоговый отчёт о прогоне, его запись на диск и предупреждения.
    `run` — объединённые результаты этапов; более поздний этап перекрывает
    значения раннего."""
    total_audio_duration = run["total_audio_duration"]
    original_speech_count = run["original_speech_count"]
    low_confidence_count = run["low_confidence_count"]
    internal_repeats_collapsed = run["internal_repeats_collapsed"]
    nbest_variants = run["nbest_variants"]
    unclear_words_detected = run["unclear_words_detected"]
    unclear_filled = run["unclear_filled"]
    lost_fragments_detected = run["lost_fragments_detected"]
    lost_inside_speech = run["lost_inside_speech"]
    lost_filled = run["lost_filled"]
    lost_remaining = run["lost_remaining"]
    s_pre = run["s_pre"]
    restored_speech_count = run["restored_speech_count"]
    invented_pauses_removed = run["invented_pauses_removed"]
    translation_attempts_used = run["translation_attempts_used"]
    translation_passed_check = run["translation_passed_check"]
    translation_model_used = run["translation_model_used"]
    target_speech_duration = run["target_speech_duration"]
    speech_duration = run["speech_duration"]
    rate_percent = run["rate_percent"]
    per_block_rates = run["per_block_rates"]
    per_block_error_pct = run["per_block_error_pct"]
    rate_clamped = run["rate_clamped"]
    translation_shortened = run["translation_shortened"]

    elapsed = time.time() - t0
    timing_error_pct = (abs(speech_duration - target_speech_duration) / target_speech_duration * 100
                        if speech_duration is not None and target_speech_duration > 0
                        else None)
    report = {
        "input_audio": args.audio,
        "output_audio": None if args.no_tts else output,
        "tts_skipped": bool(args.no_tts),
        "detected_language": info.language,
        "language_probability": round(info.language_probability, 3),
        "language_confident": bool(info.language_probability >= args.min_language_prob),
        "audio_duration_s": round(total_audio_duration, 1),
        "whisper_raw_segments": len(segments_list),
        "timeline_speech_blocks": original_speech_count,
        "low_confidence_segments": low_confidence_count,
        "internal_repeats_collapsed": internal_repeats_collapsed,
        "nbest_hypotheses": args.nbest,
        "nbest_variants_collected": sum(len(v) for v in nbest_variants.values()),
        "unclear_words_detected": unclear_words_detected,
        "unclear_words_filled_by_llm": unclear_filled,
        "lost_fragments_detected": lost_fragments_detected,
        "lost_fragments_inside_speech": lost_inside_speech,
        "lost_fragments_restored_by_llm": lost_filled,
        "lost_fragments_unrecoverable": lost_remaining,
        "speech_blocks_after_code_dedup": s_pre,
        "duplicate_blocks_merged_pre_llm": original_speech_count - s_pre,
        "restored_speech_blocks": restored_speech_count,
        "duplicate_blocks_merged_total": max(
            0, original_speech_count - restored_speech_count),
        "llm_split_speech_blocks": max(
            0, restored_speech_count - original_speech_count),
        "invented_pauses_removed": invented_pauses_removed,
        "translation_attempts_used": translation_attempts_used,
        "translation_passed_language_check": translation_passed_check,
        "translation_model_used": translation_model_used,
        "structured_llm": args.structured_llm,
        "split_speakers": getattr(args, "split_speakers", False),
        "target_speech_duration_s": round(target_speech_duration, 1),
        "final_speech_duration_s": (round(speech_duration, 1)
                                    if speech_duration is not None else None),
        "timing_error_percent": round(timing_error_pct, 1) if timing_error_pct is not None else None,
        "applied_rate_percent": rate_percent,
        "per_block_timing_used": bool(per_block_rates),
        "per_block_rates": per_block_rates,
        "per_block_timing_error_percent": per_block_error_pct,
        "rate_clamp_saturated": bool(rate_clamped),
        "translation_shortened_for_timing": bool(translation_shortened),
        "elapsed_seconds": round(elapsed, 1),
    }
    if args.keep_intermediate:
        with open(os.path.join(work_dir, f"{stem}_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    log.info("=== Итоговый отчёт ===\n%s", json.dumps(report, ensure_ascii=False, indent=2))

    # Низкая уверенность определения языка — признак того, что распознан
    # шум, а не речь. Молча удалять такой блок нельзя, но предупредить надо.
    if info.language_probability < args.min_language_prob:
        log.warning("ВНИМАНИЕ: язык определён с низкой уверенностью "
                    "(%s, %.2f при пороге %.2f). Обычно это значит, что в записи "
                    "нет разборчивой речи, а расшифровка — галлюцинация "
                    "распознавателя. Результат стоит проверить вручную.",
                    info.language, info.language_probability, args.min_language_prob)

    log.info("Готово! Аудио сохранено: %s", output)
    log.info("Всего заняло %.1f сек", elapsed)

    # Предупреждение в самом конце вывода: провалившая контроль озвучка
    # внешне неотличима от нормальной.
    if not translation_passed_check:
        log.warning("ВНИМАНИЕ: перевод НЕ прошёл автоматический контроль качества "
                    "(транслитерация вместо перевода или не русский язык). "
                    "Озвучка сделана по тексту, который стоит проверить вручную: %s",
                    os.path.join(work_dir, f"{stem}_translated.txt"))
    return report
