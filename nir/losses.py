"""Разметка пауз, неуверенных слов и пропусков в распознанной речи."""


import json
import logging
import os

import numpy as np

from .audio_io import decode_audio_to_pcm
from .timeline import _SPACE_RE, collapse_repeats_in_timeline, count_blocks, count_lost, merge_duplicates
from .timeline_protocol import identify_blocks


def _words_to_text(words, word_conf_threshold: float):
    """Текст блока из слов: неразобранное слово заменяется на [...].

    Токен берётся как есть, вместе с собственным пробелом: иначе рушится
    текст языков без словоразделителя."""
    parts, dropped = [], 0
    for word in words:
        if not word.word.strip():
            continue
        # word.probability — вероятность в [0, 1], а не логарифм.
        wp = getattr(word, "probability", None)
        if wp is not None and wp < word_conf_threshold:
            dropped += 1
            parts.append(" [...] ")
        else:
            parts.append(word.word)
    return _SPACE_RE.sub(" ", "".join(parts)).strip(), dropped


def find_inner_losses(words, word_conf_threshold: float, min_duration: float,
                      signal_present=None) -> list:
    """Утраченные участки ВНУТРИ распознанного блока.

    Классификатор промежутков видит только то, что лежит МЕЖДУ сегментами, а
    распознаватель сшивает речь через неразобранное место: заглушенный
    фрагмент оказывается внутри сегмента и пропуском не считается. Здесь
    ищутся два признака:

    - дырка в пословных таймкодах длиной от `min_duration`: слова по краям
      распознаны, а между ними времени больше, чем нужно на их произнесение;
    - подряд идущие слова ниже порога уверенности той же длительности.

    Дырка считается потерей только при подтверждении `signal_present(a, b)`;
    без классификатора она не выделяется. Там, где слова
    всё-таки распознаны, передача шла заведомо. Участок из неуверенных слов
    не выделяется, если покрывает блок целиком: выбросить всё распознанное
    хуже, чем отдать его с пометками.

    Возвращает список (начало, конец, признак); признак — hole или unclear."""
    if min_duration <= 0:
        return []
    timed = [w for w in words if w.word.strip()
             and getattr(w, "start", None) is not None
             and getattr(w, "end", None) is not None]
    if len(timed) < 2:
        return []

    spans = []
    for prev, nxt in zip(timed, timed[1:]):
        hole = nxt.start - prev.end
        if (hole >= min_duration and signal_present is not None
                and signal_present(prev.end, nxt.start)):
            spans.append((prev.end, nxt.start, "hole"))

    runs, run = [], []
    for w in timed:
        wp = getattr(w, "probability", None)
        if wp is not None and wp < word_conf_threshold:
            run.append(w)
            continue
        if run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    for r in runs:
        if r[-1].end - r[0].start >= min_duration and len(r) < len(timed):
            spans.append((r[0].start, r[-1].end, "unclear"))

    spans.sort()
    merged = []
    for start, end, kind in spans:
        if merged and start <= merged[-1][1]:
            prev_start, prev_end, prev_kind = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end), prev_kind)
        else:
            merged.append((start, end, kind))
    return merged


def build_timeline(segments, pause_gap: float, conf_threshold: float,
                   word_conf_threshold: float, log: logging.Logger,
                   gap_classifier=None, inner_loss_min: float = 0.0,
                   speaker_split=None) -> list:
    """Строит таймлайн: блоки речи, паузы и пропуски (утраченные фрагменты).

    Здесь конвейер решает, что считать недораспознанным и сообщить LLM.
    `gap_classifier(start, end) -> bool` (необязателен) отвечает, был ли в
    промежутке сигнал: если был, а речи нет — это пропуск, а не пауза.
    `inner_loss_min` > 0 включает поиск утраченного ВНУТРИ блока
    (`find_inner_losses`): блок тогда разбивается, а между частями встаёт
    пропуск. `speaker_split` может дополнительно разделить речевые части
    по границам слов."""
    split_words = speaker_split if speaker_split is not None else lambda words: [(words, None)]
    timeline = []
    prev_end = 0.0
    for idx, seg in enumerate(segments):
        gap = seg.start - prev_end
        if gap >= pause_gap:
            # Промежуток без речи — либо пауза, либо провал сигнала.
            lost = bool(gap_classifier and gap_classifier(prev_end, seg.start))
            if lost:
                timeline.append({"type": "lost", "duration": round(gap, 1),
                                 "start": round(prev_end, 1), "end": round(seg.start, 1)})
                log.info("  ПРОПУСК %.1fс (сигнал есть, речь не распознана; "
                         "между сегм. %d и %d)", gap, idx - 1, idx)
            else:
                timeline.append({"type": "pause", "duration": round(gap, 1),
                                 "between": idx - 1})
                log.info("  ПАУЗА %.1fс (между сегм. %d и %d)", gap, idx - 1, idx)

        # Поле называется avg_logprob (не avg_log_prob): при опечатке
        # порог уверенности сегмента не срабатывает никогда.
        seg_logprob = getattr(seg, "avg_logprob", None)

        words = [w for w in (seg.words or []) if w.word.strip()]
        low_conf_segment = seg_logprob is not None and seg_logprob < conf_threshold

        # Блок разбивается по найденным внутри участкам: слова внутри
        # участка неразборчивы, и вместо них встаёт пропуск.
        parts, rest = [], list(words)
        for start, end, origin in find_inner_losses(
                words, word_conf_threshold, inner_loss_min, gap_classifier):
            before = [w for w in rest
                      if getattr(w, "end", None) is not None and w.end <= start]
            rest = [w for w in rest
                    if getattr(w, "start", None) is None or w.start >= end]
            parts.extend(("speech", group, None, voice) for group, voice in split_words(before))
            parts.append(("lost", None, (start, end, origin), None))
        parts.extend(("speech", group, None, voice) for group, voice in split_words(rest))

        for kind, part_words, span, voice in parts:
            if kind == "lost":
                start, end, origin = span
                timeline.append({"type": "lost", "duration": round(end - start, 1),
                                 "start": round(start, 1), "end": round(end, 1),
                                 "origin": origin})
                log.info("  ПРОПУСК %.1fс ВНУТРИ сегм. %d (%s)",
                         end - start, idx, origin)
                continue
            if not part_words:
                continue
            part_text, dropped = _words_to_text(part_words, word_conf_threshold)
            if not part_text:
                continue
            # Неуверенный блок не выбрасывается, а помечается: у LLM должно
            # остаться, на что опереться.
            needs_fill = dropped > 0 or low_conf_segment
            part_start = getattr(part_words[0], "start", None)
            part_end = getattr(part_words[-1], "end", None)
            timeline.append({
                "type": "speech", "index": idx, "text": part_text,
                "confidence": round(seg_logprob, 3) if seg_logprob is not None else None,
                "start": round(seg.start if part_start is None else part_start, 1),
                "end": round(seg.end if part_end is None else part_end, 1),
                "filled": not needs_fill,
                "unclear_words": dropped,
                "low_confidence": low_conf_segment,
            })
            if voice is not None:
                timeline[-1]["tts_voice"] = voice
            marker = "OK" if not needs_fill else "FIX"
            preview = part_text[:60] + "..." if len(part_text) > 60 else part_text
            log.info("  [%s] Сегмент #%d: [%.1f-%.1f] \"%s\" (logprob=%s, "
                     "неуверенных слов: %d)",
                     marker, idx, seg.start, seg.end, preview,
                     f"{seg_logprob:.2f}" if seg_logprob is not None else "н/д", dropped)
        prev_end = seg.end
    return timeline


def _frame_rms(samples: np.ndarray, sample_rate: int,
               frame_ms: int = 50) -> np.ndarray:

    n = max(1, int(sample_rate * frame_ms / 1000))
    usable = len(samples) // n * n
    if usable < n:
        return np.array([float(np.sqrt(np.mean(samples ** 2)))], dtype=np.float32)
    frames = samples[:usable].reshape(-1, n)
    return np.sqrt((frames ** 2).mean(axis=1))


def gap_classifier_from_samples(samples: np.ndarray, sample_rate: int,
                                margin: float = 0.35, log=None):
    """Возвращает функцию «в промежутке [a, b) шла передача?».

    Если энергия в промежутке близка к энергии речи, передача шла, а
    разобрать её не удалось. Порог считается от уровня шума (10-й
    процентиль покадровых уровней) к уровню речи (90-й), долей `margin`
    пути между ними, поэтому подстраивается под каждую запись. Порог от
    средней энергии записи в шумной записи объявлял пропуском почти любую
    межфразовую паузу."""
    if not len(samples):
        return None
    frames = _frame_rms(samples, sample_rate)
    noise = float(np.percentile(frames, 10))
    speech = float(np.percentile(frames, 90))
    span = speech - noise
    if span <= 1e-6:
        # Уровень ровный: речь от шума неотличима, считаем всё паузами.
        if log is not None:
            log.warning("Уровень записи ровный (шум %.4f, речь %.4f) — "
                        "пропуски не выделяются.", noise, speech)
        return lambda start_s, end_s: False
    threshold = noise + margin * span
    if log is not None:
        log.info("Пропуски: шум %.4f, речь %.4f, порог %.4f (доля %.2f)",
                 noise, speech, threshold, margin)

    def has_signal(start_s: float, end_s: float) -> bool:
        a = max(0, int(start_s * sample_rate))
        b = min(len(samples), int(end_s * sample_rate))
        if b - a < sample_rate // 10:
            return False
        return float(np.sqrt(np.mean(samples[a:b] ** 2))) >= threshold

    return has_signal


def make_gap_classifier(audio_path: str, log: logging.Logger,
                        margin: float = 0.35, *, decoded=None):
    """Строит детектор по готовой паре (PCM int16, частота) или читает файл."""
    try:
        pcm, sample_rate = decoded if decoded is not None else decode_audio_to_pcm(audio_path)
    except Exception as e:
        log.warning("Не удалось прочитать аудио для анализа пропусков: %s", e)
        return None
    return gap_classifier_from_samples(pcm.astype(np.float32) / 32768.0,
                                       sample_rate, margin=margin, log=log)


def mark_losses(args, segments_list, info, stem, work_dir, log) -> dict:
    """Этап 2: разметка утраченного и код-уровневая дедупликация — что
    именно сообщить языковой модели как потерянное. Дедупликация работает
    до LLM и от неё не зависит."""
    log.info("[2/5] Построение таймлайна (паузы >= %.1fс)...", args.pause_gap)
    # Классификатор смотрит в звук и отличает паузу диктора от провала
    # разборчивости: если сигнал был, там потерян фрагмент передачи.
    decoded = decode_audio_to_pcm(args.audio) if getattr(args, "second_voice", None) else None
    gap_classifier = None if args.no_gap_detect else make_gap_classifier(
        args.audio, log, margin=args.gap_margin, decoded=decoded)
    speaker_split = None
    if getattr(args, "split_speakers", False):
        from .speaker_pitch import make_word_splitter
        speaker_split = make_word_splitter(segments_list, *decoded, args.voice, args.second_voice)
    timeline = build_timeline(segments_list, args.pause_gap,
                              conf_threshold=args.segment_conf,
                              word_conf_threshold=args.word_conf, log=log,
                              gap_classifier=gap_classifier,
                              inner_loss_min=args.inner_loss, speaker_split=speaker_split)
    s, p = count_blocks(timeline)
    original_speech_count = s
    lost_fragments_detected = count_lost(timeline)
    # Отдельно: сколько пропусков найдено ВНУТРИ распознанной речи. Между
    # сегментами их находил и прежний классификатор, внутри — только этот.
    lost_inside_speech = sum(1 for t in timeline if t["type"] == "lost"
                             and t.get("origin"))
    unclear_words_detected = sum(t.get("unclear_words", 0) for t in timeline
                                 if t["type"] == "speech")
    low_confidence_count = sum(1 for t in timeline if t["type"] == "speech" and not t.get("filled", True))
    log.info("Таймлайн: %d элементов (речь: %d, пауз: %d, ПРОПУСКОВ: %d)",
             len(timeline), s, p, lost_fragments_detected)
    log.info("К восстановлению: неразобранных слов %d, неуверенных блоков %d, "
             "утраченных фрагментов %d (%.1fс), из них внутри речи %d",
             unclear_words_detected, low_confidence_count, lost_fragments_detected,
             sum(t["duration"] for t in timeline if t["type"] == "lost"),
             lost_inside_speech)

    total_pause_duration = sum(t["duration"] for t in timeline if t["type"] == "pause")
    total_audio_duration = getattr(info, "duration", None) or (
        segments_list[-1].end if segments_list else 0.0)
    target_speech_duration = max(0.0, total_audio_duration - total_pause_duration)
    log.info("Длительность аудио: %.1fс, пауз: %.1fс, целевая длительность речи: %.1fс",
             total_audio_duration, total_pause_duration, target_speech_duration)

    if args.keep_intermediate:
        with open(os.path.join(work_dir, f"{stem}_timeline.json"), "w", encoding="utf-8") as f:
            json.dump(timeline, f, ensure_ascii=False, indent=1)

    # Дедупликация на сыром таймлайне, до LLM, — основной механизм
    # устранения АМ-дублей. Схлопывание повторов внутри блоков идёт первым:
    # зацикливание в пределах одного сегмента межблочная дедупликация не видит.
    timeline, internal_repeats_collapsed = collapse_repeats_in_timeline(timeline, log)
    if internal_repeats_collapsed:
        log.info("Схлопнуто повторов внутри блоков: %d", internal_repeats_collapsed)

    if decoded is not None and speaker_split is None:
        from .speaker_pitch import assign_voices
        assign_voices(timeline, *decoded, args.voice, args.second_voice)
    pre_deduped = merge_duplicates(timeline)
    if args.structured_llm:
        pre_deduped = identify_blocks(pre_deduped)
        if args.keep_intermediate:
            with open(os.path.join(work_dir, f"{stem}_source_timeline.json"), "w", encoding="utf-8") as f:
                json.dump(pre_deduped, f, ensure_ascii=False, indent=2)
    s_pre, p_pre = count_blocks(pre_deduped)
    log.info("Код-уровневая дедупликация ДО LLM: речь %d -> %d, пауз %d -> %d",
             s, s_pre, p, p_pre)
    return dict(
        pre_deduped=pre_deduped, s_pre=s_pre,
        original_speech_count=original_speech_count,
        lost_fragments_detected=lost_fragments_detected,
        lost_inside_speech=lost_inside_speech,
        unclear_words_detected=unclear_words_detected,
        low_confidence_count=low_confidence_count,
        internal_repeats_collapsed=internal_repeats_collapsed,
        total_audio_duration=total_audio_duration,
        target_speech_duration=target_speech_duration,
    )
