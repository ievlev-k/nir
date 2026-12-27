"""Файловый конвейер. Запуск: python -m nir.pipeline <аудио>."""

import os
import sys
import threading
import time

from .asr import transcribe_audio
from .cli import parse_args
from .llm import warm_up_ollama
from .losses import mark_losses
from .restoration import restore_content
from .run_output import finish_run, setup_logging
from .synthesis import synthesize_speech
from .translation import translate_to_russian


def main():
    """Конвейер целиком: пять этапов по порядку, каждый — отдельная функция."""
    args = parse_args()

    if not os.path.isfile(args.audio):
        sys.exit(f"Файл не найден: {args.audio}")

    stem = os.path.splitext(os.path.basename(args.audio))[0]
    output = args.output or os.path.join(os.path.dirname(os.path.abspath(args.audio)), f"{stem}_ru.mp3")
    log_file = args.log_file or os.path.join(os.path.dirname(output) or ".", f"{stem}_pipeline.log")
    work_dir = os.path.dirname(output)

    log = setup_logging(log_file)
    log.info("=== Конвейер запущен ===")
    log.info("Вход: %s", args.audio)
    log.info("Выход: %s", output)
    log.info("Лог: %s", log_file)

    t0 = time.time()

    if not args.no_warmup:
        warmup_thread = threading.Thread(
            target=warm_up_ollama,
            args=(args.ollama_url, args.ollama_model, log),
            daemon=True)
        warmup_thread.start()

    if args.second_voice:
        args.structured_llm = True
    model, segments_list, info = transcribe_audio(args, log)
    marks = mark_losses(args, segments_list, info, stem, work_dir, log)
    restoration = restore_content(args, model, info, marks, stem, work_dir, log)
    translation = translate_to_russian(
        args, restoration["client"], restoration["restored"],
        restoration["invented_pauses_removed"], stem, work_dir, log)
    if args.no_tts:
        log.info("[5/5] Синтез пропущен (--no-tts)")
        synthesis = dict(speech_duration=None,
                         target_speech_duration=marks["target_speech_duration"],
                         rate_percent=0, rate_clamped=False,
                         translation_shortened=False, per_block_rates=None,
                         per_block_error_pct=None)
    else:
        synthesis = synthesize_speech(
            args, restoration["client"], translation["translated"],
            marks["pre_deduped"], marks["target_speech_duration"],
            translation["restored_pause_durations"], translation["restored_lost_durations"],
            output, stem, work_dir, log)

    run = {**marks, **restoration, **translation, **synthesis}
    finish_run(args, output, stem, work_dir, t0, info, segments_list, run, log)


# Прежние импорты для скриптов, использующих nir.pipeline.
from .asr import collect_nbest
from .audio_io import (
    TTS_SAMPLE_RATE,
    decode_audio_to_pcm,
    decode_mp3_to_pcm,
    encode_pcm_to_mp3,
    make_silence,
)
from .cli import build_arg_parser
from .llm import (
    chat,
    clean_response,
    edit_structured_timeline,
    extract_after_marker,
    ollama_chat,
    strip_label_preamble,
    verify_with_llm,
)
from .losses import (
    build_timeline,
    find_inner_losses,
    gap_classifier_from_samples,
    make_gap_classifier,
)
from .phrasebook import load_phrasebook, phrasebook_context, phrasebook_initial_prompt
from .prompts import (
    GAP_FILL_MARKER,
    GAP_FILL_PROMPT,
    RESTORE_MARKER,
    RESTORE_PROMPT,
    SHORTEN_MARKER,
    SHORTEN_PROMPT,
    TRANSLATE_MARKER,
    TRANSLATE_PROMPT,
    VERIFY_MARKER,
    VERIFY_RESTORE_PROMPT,
    VERIFY_TRANSLATE_PROMPT,
)
from .restoration import restore_gaps_with_llm
from .synthesis import TTS_ATTEMPTS, render_timeline, synth_block_to_file
from .timeline import (
    LOST_RE,
    PAUSE_RE,
    apply_pause_filter,
    collapse_internal_repeats,
    collapse_repeats_in_timeline,
    count_blocks,
    count_lost,
    filter_invented_pauses,
    item_to_text,
    merge_duplicates,
    normalize_for_compare,
    numeric_tokens,
    parse_llm_timeline,
    strip_pause_markers,
    timeline_to_text,
)
from .timeline_protocol import (
    identify_blocks,
    parse_structured_timeline,
    structured_prompt,
    timing_targets_by_id,
)
from .translation import (
    cyrillic_ratio,
    foreign_cyrillic_stats,
    looks_like_russian,
    translation_quality_ok,
)


if __name__ == "__main__":
    main()
