"""Восстановление неуверенных блоков и утраченных фрагментов."""


import difflib
import json
import logging
import os
import re

from . import llm
from .asr import collect_nbest
from .llm import _marker_pattern, clean_response, edit_structured_timeline, extract_after_marker, verify_with_llm
from .phrasebook import phrasebook_context
from .prompts import GAP_FILL_MARKER, GAP_FILL_PROMPT, RESTORE_MARKER, RESTORE_PROMPT, VERIFY_RESTORE_PROMPT
from .timeline import (
    _MARKER_RE, apply_pause_filter, count_blocks, count_lost, item_to_text,
    merge_duplicates, normalize_for_compare, numeric_tokens, parse_llm_timeline, timeline_to_text,
)


# Основные формы русских количественных числительных для консервативной
# проверки вставок. Совпадение слова не подтверждает всё число или факт.
_RU_NUMBER_WORDS = frozenset("""
    ноль нуль один одна одно два две три четыре пять шесть семь восемь девять
    десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать
    семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят
    шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста
    пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячи тысяч миллион
    миллиона миллионов миллиард миллиарда миллиардов
""".split())


def restore_gaps_with_llm(client, model: str, timeline: list,
                          lang_hint: str, log: logging.Logger,
                          context_blocks: int = 2, prev_context: str = "",
                          phrasebook: tuple[str, ...] = (), strict: bool = False):
    """Восстанавливает содержимое утраченных фрагментов ([[ПРОПУСК X.Xс]])
    по соседним блокам — заявленная суть метода. Каждый пропуск идёт
    отдельным запросом с узким промптом.

    Возвращает (новый таймлайн, сколько пропусков восстановлено)."""
    if not any(item["type"] == "lost" for item in timeline):
        return timeline, 0

    lang_hint += phrasebook_context(phrasebook)

    def context_text(items, fallback_prev=""):
        parts = [item_to_text(i) for i in items if i["type"] == "speech"]
        if parts:
            return "\n".join(parts)
        # Пропуск в начале окна: слева ничего нет, и единственный контекст —
        # текст предыдущего окна.
        return fallback_prev or "(ничего не распознано)"

    result = []
    filled = 0
    chat_options = {"strict": True} if strict else {}
    normalized_phrases = {normalize_for_compare(phrase) for phrase in phrasebook}
    for idx, item in enumerate(timeline):
        if item["type"] != "lost":
            result.append(item)
            continue
        before = context_text(timeline[max(0, idx - context_blocks):idx], prev_context)
        after = context_text(timeline[idx + 1: idx + 1 + context_blocks])
        duration = item["duration"]
        # ~2.5 слова в секунду — обычный темп радиообмена.
        low, high = max(1, int(duration * 2)), max(2, int(duration * 3))
        raw = llm.chat(client, model, system="",
                   user=GAP_FILL_PROMPT.format(
                       duration=f"{duration:.1f}", lang_hint=lang_hint,
                       before=before, after=after, words_hint=f"{low}-{high}"),
                   temperature=0.4, log=log, **chat_options)
        if not _marker_pattern(GAP_FILL_MARKER).search(raw):
            log.warning("  ПРОПУСК %.1fс: ответ без маркера результата — оставляю пропуск",
                        duration)
            result.append(item)
            continue
        text = " ".join(extract_after_marker(raw, GAP_FILL_MARKER).split())
        text = _MARKER_RE.sub("", text).strip().strip('"«»')

        refusal = (not text or text.upper().rstrip(".!") in ("НЕТ", "NO", "NONE")
                   or len(text.split()) < 2
                   or re.match(r"^(?:невозможно восстановить|не могу восстановить|"
                               r"не удалось восстановить|недостаточно (?:данных|контекста)|"
                               r"cannot (?:restore|recover)|unable to (?:restore|recover))\b",
                               text, re.IGNORECASE))
        if refusal:
            log.info("  ПРОПУСК %.1fс: восстановить не удалось, оставляю маркер", duration)
            result.append(item)
            continue
        known_numbers = set(numeric_tokens(before + " " + after))
        if any(token not in known_numbers for token in numeric_tokens(text)):
            log.warning("  ПРОПУСК %.1fс: ответ добавляет числа или позывные — оставляю пропуск",
                        duration)
            result.append(item)
            continue
        norm_text = normalize_for_compare(text)
        known_words = set(normalize_for_compare(before + " " + after).split())
        new_number_words = (_RU_NUMBER_WORDS & set(norm_text.split())) - known_words
        if new_number_words:
            log.warning("  ПРОПУСК %.1fс: новое числительное прописью — оставляю пропуск",
                        duration)
            result.append(item)
            continue
        if norm_text in normalized_phrases:
            log.warning("  ПРОПУСК %.1fс: ответ дословно повторяет подсказку — оставляю пропуск",
                        duration)
            result.append(item)
            continue
        # Слишком длинный ответ — признак того, что модель ушла в сочинение
        # вместо восстановления связки; такой результат не берём.
        if len(text.split()) > high * 3:
            log.warning("  ПРОПУСК %.1fс: ответ слишком длинный (%d слов при лимите ~%d) — "
                        "похоже на сочинение, оставляю маркер",
                        duration, len(text.split()), high)
            result.append(item)
            continue
        # Модель часто «восстанавливает» пропуск, переписав соседний блок:
        # это не восстановление, а такой же дубль.
        neighbours = [i["text"] for i in
                      timeline[max(0, idx - context_blocks): idx + 1 + context_blocks]
                      if i["type"] == "speech"]
        if any(difflib.SequenceMatcher(None, norm_text,
                                       normalize_for_compare(n)).ratio() >= 0.8
               for n in neighbours):
            log.warning("  ПРОПУСК %.1fс: ответ почти дословно повторяет соседний блок — "
                        "это не восстановление, оставляю маркер", duration)
            result.append(item)
            continue
        log.info("  ПРОПУСК %.1fс ВОССТАНОВЛЕН: %r", duration, text[:90])
        result.append({**item, "type": "speech", "text": text, "restored_gap": True,
                       "duration_hint": duration})
        filled += 1
    return result, filled


def restore_content(args, model, info, marks: dict, stem, work_dir, log) -> dict:
    """Этап 3: восстановление содержания языковой моделью — общий проход,
    отдельный запрос на каждый пропуск и само-проверка на выдумки.
    Счётчики считаются в конце, после всех проходов."""
    pre_deduped = marks["pre_deduped"]
    lost_fragments_detected = marks["lost_fragments_detected"]
    unclear_words_detected = marks["unclear_words_detected"]

    client = args.ollama_url

    log.info("[3/5] Восстановление текста через %s...", args.ollama_model)
    phrasebook = getattr(args, "phrasebook", ())
    nbest_variants = {}
    if args.nbest > 1:
        log.info("[2b/5] Сбор альтернативных гипотез распознавания (N=%d)...", args.nbest)
        nbest_variants = collect_nbest(
            model, args.audio, pre_deduped, args.nbest, args.pause_gap,
            args.segment_conf, args.word_conf, log, phrasebook=phrasebook)

    blocks = []
    speech_no = 0
    for n, item in enumerate(pre_deduped):
        if item["type"] == "pause":
            blocks.append(f"БЛОК {n}: [[ПАУЗА {item['duration']}с]]")
        elif item["type"] == "lost":
            blocks.append(f"БЛОК {n}: [[ПРОПУСК {item['duration']}с]]")
        else:
            filled = "(уверенно)" if item.get("filled") else "(нужно восстановить)"
            blocks.append(f"БЛОК {n}: [{item['start']}с-{item['end']}с] {item['text']} {filled}")
            for k, alt in enumerate(nbest_variants.get(speech_no, []), start=2):
                blocks.append(f"  вариант {k}: {alt}")
            speech_no += 1
    lang_hint = f"Язык оригинала: {info.language}." if info.language else ""
    restore_hint = lang_hint + phrasebook_context(phrasebook)
    if args.structured_llm:
        restored = edit_structured_timeline(
            client, args.ollama_model, pre_deduped,
            "Восстанови неразборчивые слова [...] и исправь ошибки распознавания "
            "по контексту. Не придумывай новые факты, числа и позывные. " + restore_hint +
            "\nДополнительные гипотезы распознавания:\n" +
            json.dumps(nbest_variants, ensure_ascii=False), log, temperature=0.6)
        if restored is None:
            restored = [dict(t) for t in pre_deduped]
    else:
        restored = None
    restore_raw = "" if args.structured_llm else llm.chat(
        client, args.ollama_model, system="",
        user=RESTORE_PROMPT.format(lang_hint=restore_hint, timeline_text="\n".join(blocks)),
        temperature=0.6, log=log)
    log.info("Сырой ответ восстановления:\n%s", restore_raw)
    if not args.structured_llm:
        restored = merge_duplicates(parse_llm_timeline(clean_response(extract_after_marker(restore_raw, RESTORE_MARKER))))
    if not restored:
        log.warning("Восстановление вернуло пусто — использую таймлайн как есть.")
        restored = [dict(t) for t in pre_deduped]
    original_pause_durations = [t["duration"] for t in pre_deduped if t["type"] == "pause"]
    original_lost_durations = [t["duration"] for t in pre_deduped if t["type"] == "lost"]
    restored, removed1 = apply_pause_filter(restored, original_pause_durations, log,
                                            allowed_lost=original_lost_durations)
    invented_pauses_removed = removed1
    s, p = count_blocks(restored)
    restored_speech_count = s
    # Главный показатель метода: сколько пропусков восстановлено по
    # контексту, а сколько осталось помечено невосстановимыми.
    lost_remaining = count_lost(restored)
    lost_filled = max(0, lost_fragments_detected - lost_remaining)
    unclear_remaining = timeline_to_text(restored).count("[...]")
    unclear_filled = max(0, unclear_words_detected - unclear_remaining)
    log.info("После восстановления: речь %d, пауз %d", s, p)

    # Шаг 3a: отдельный запрос на каждый пропуск — узкую задачу локальная
    # модель решает заметно лучше, чем ту же задачу внутри общего промпта.
    if not args.no_gap_fill and lost_remaining:
        log.info("[3a/5] Восстановление содержимого пропусков (%d шт., %.1fс)...",
                 lost_remaining, sum(t["duration"] for t in restored if t["type"] == "lost"))
        restored, lost_filled = restore_gaps_with_llm(
            client, args.ollama_model, restored, lang_hint, log, phrasebook=phrasebook)
        lost_remaining = count_lost(restored)
        restored_speech_count = count_blocks(restored)[0]

    if not args.no_verify:
        log.info("[3b/5] Само-проверка восстановления на выдумки...")
        restored = verify_with_llm(
            client, args.ollama_model, VERIFY_RESTORE_PROMPT,
            {"original_text": timeline_to_text(pre_deduped), "restored_text": timeline_to_text(restored)},
            restored, "restore", log, structured=args.structured_llm)
        restored, removed2 = apply_pause_filter(restored, original_pause_durations, log,
                                                allowed_lost=original_lost_durations)
        invented_pauses_removed += removed2
        restored_speech_count = count_blocks(restored)[0]

    # Пересчёт после всех этапов, включая само-проверку: она может вернуть
    # [...] на место уже подставленного слова.
    lost_remaining = count_lost(restored)
    lost_filled = max(0, lost_fragments_detected - lost_remaining)
    unclear_remaining = timeline_to_text(restored).count("[...]")
    unclear_filled = max(0, unclear_words_detected - unclear_remaining)
    log.info("ВОССТАНОВЛЕНО: слов %d из %d, утраченных фрагментов %d из %d "
             "(осталось невосстановимыми: %d)",
             unclear_filled, unclear_words_detected,
             lost_filled, lost_fragments_detected, lost_remaining)

    if args.keep_intermediate:
        if args.structured_llm:
            with open(os.path.join(work_dir, f"{stem}_restored_timeline.json"), "w", encoding="utf-8") as f:
                json.dump(restored, f, ensure_ascii=False, indent=2)
        with open(os.path.join(work_dir, f"{stem}_restored.txt"), "w", encoding="utf-8") as f:
            for item in restored:
                f.write(item_to_text(item) + "\n")
    return dict(
        client=client, restored=restored,
        invented_pauses_removed=invented_pauses_removed,
        lost_filled=lost_filled, lost_remaining=lost_remaining,
        nbest_variants=nbest_variants,
        restored_speech_count=restored_speech_count,
        unclear_filled=unclear_filled,
    )
