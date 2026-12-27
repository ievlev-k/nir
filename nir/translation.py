"""Перевод на русский и проверка качества текста."""


import json
import os
import re
import threading

from . import llm
from .llm import clean_response, edit_structured_timeline, extract_after_marker, strip_label_preamble, verify_with_llm, warm_up_ollama
from .prompts import SHORTEN_MARKER, SHORTEN_PROMPT, TRANSLATE_MARKER, TRANSLATE_PROMPT, VERIFY_TRANSLATE_PROMPT
from .timeline import apply_pause_filter, count_blocks, item_to_text, parse_llm_timeline, strip_pause_markers, timeline_to_text


_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")


def cyrillic_ratio(text: str) -> float:
    """Доля кириллических букв среди буквенных символов: локальные модели
    иногда вместо перевода выдают транслитерацию, и это ловится дёшево."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        # Пустой ответ — не «стопроцентная кириллица», а отсутствие перевода.
        return 0.0
    cyr = sum(1 for c in letters if _CYRILLIC_RE.match(c))
    return cyr / len(letters)


_COMMON_RU_WORDS = {
    "и", "а", "но", "или", "что", "это", "как", "кто", "где", "когда",
    "почему", "потому", "если", "чтобы", "не", "ни", "на", "в", "во", "с",
    "со", "у", "к", "ко", "от", "до", "по", "за", "при", "из", "о", "об",
    "же", "ли", "бы", "только", "уже", "ещё", "очень", "все", "всё", "весь",
    "свой", "наш", "ваш", "его", "её", "их", "он", "она", "они", "мы", "вы",
    "я", "ты", "есть", "был", "была", "было", "были", "будет", "будут",
    "может", "должен", "нужно", "нет", "да", "так", "это", "который",
    "которая", "которые", "для", "то",
}


_FOREIGN_CYRILLIC = set("іїєґўјљњџѓќѐѕґәғқңөұүһҳҷӣӯёқ".replace("ё", ""))


def foreign_cyrillic_stats(text: str):
    """(количество, доля) кириллических букв, отсутствующих в русском алфавите."""
    letters = [c for c in text.lower()
               if _CYRILLIC_RE.match(c) or c in _FOREIGN_CYRILLIC]
    if not letters:
        return 0, 0.0
    foreign = sum(1 for c in letters if c in _FOREIGN_CYRILLIC)
    return foreign, foreign / len(letters)


# Ниже этой длины текст считается коротким: двух разных служебных слов в
# одной реплике радиообмена может и не быть.
_DISTINCT_FULL_WORDS = 15


def looks_like_russian(text: str, min_words: int = 4, min_ratio: float = 0.08,
                       min_distinct: int = 2) -> bool:
    """Дополняет cyrillic_ratio: транслитерация даёт 100 % кириллицы, но не
    производит русских служебных слов. Требуем несколько разных совпадений,
    а не повторов одного союза; короткие фрагменты не блокируем. Отдельно
    отбраковывает сползание в соседний славянский язык по буквам, которых в
    русском алфавите нет. Это дешёвая эвристика на явный брак, а не оценка
    качества перевода."""
    foreign_count, foreign_ratio = foreign_cyrillic_stats(text)
    if foreign_count >= 3 or foreign_ratio > 0.02:
        return False
    words = re.findall(r"[a-zа-яё]+", text.lower())
    words = [w for w in words if _CYRILLIC_RE.search(w)]
    if len(words) < min_words:
        return True
    matched = {w for w in words if w in _COMMON_RU_WORDS}
    hits = sum(1 for w in words if w in _COMMON_RU_WORDS)
    # Два разных служебных слова — требование для длинного текста. В окне
    # на 8 секунд одно служебное слово нормально, поэтому на коротком
    # тексте достаточно одного совпадения: транслитерация не даёт и его.
    need_distinct = min_distinct if len(words) >= _DISTINCT_FULL_WORDS else 1
    return len(matched) >= need_distinct and (hits / len(words)) >= min_ratio


def translation_quality_ok(text: str) -> bool:
    """Единый критерий «это русский перевод, а не транслитерация»:
    применяется и при отборе попыток, и при приёмке правок само-проверки."""
    return cyrillic_ratio(text) >= 0.5 and looks_like_russian(text)


def is_name_list(text: str) -> bool:
    """Перечисление английских названий, в том числе со счётом после команды."""
    entries = text.strip().rstrip(".,;").split(",")
    if len(entries) < 3:
        return False
    for entry in entries:
        words = re.sub(r"\s+\d{1,2}$", "", entry.strip()).split()
        if not 1 <= len(words) <= 6 or not words[0][0].isupper():
            return False
        if any(w not in {"vs", "vs.", "v", "of", "the", "and", "nil"} and
               not re.fullmatch(r"[A-Z][a-zA-Z.'’-]*", w) for w in words):
            return False
    return True


def _strip_scores(timeline, lists):
    """Модель получает только названия. Счёт закреплён за позицией в перечне."""
    request, scores = list(timeline), {}
    for i in lists:
        entries = timeline[i]["text"].strip().rstrip(".,;").split(",")
        labels, scores[i] = [], []
        for entry in entries:
            parts = entry.strip().rsplit(maxsplit=1)
            numbered = len(parts) == 2 and parts[-1].isdigit()
            labels.append(parts[0] if numbered else entry.strip())
            scores[i].append(parts[-1] if numbered else "")
        request[i] = dict(timeline[i], text=", ".join(labels))
    return request, scores


_LATIN_END = str.maketrans(dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "а", "б", "к", "д", "е", "ф", "г", "х", "и", "дж", "к", "л", "м",
    "н", "о", "п", "к", "р", "с", "т", "у", "в", "в", "кс", "и", "з"))))


def _name_suffixes(text):
    """Исправляет короткое латинское окончание внутри кириллического названия."""
    return re.sub(r"(?<=[а-яёА-ЯЁ]{2})[a-z]{1,4}\b",
                  lambda m: m[0].translate(_LATIN_END), text)


def _stream_rejection(source, candidate, scores):
    if candidate is None:
        return "invalid_structure"
    ordinary = []
    for i, (src, dst) in enumerate(zip(source, candidate)):
        if src["type"] != "speech":
            continue
        text = dst["text"]
        if i in scores:
            # У списка может не быть служебных слов. Проверяем каждый элемент.
            names = text.strip().rstrip(".,;").split(",")
            if len(names) != len(scores[i]) or any(
                    cyrillic_ratio(name) != 1 or re.search(r"\d", name) for name in names):
                return "invalid_name_list"
        elif any(c.isalpha() for c in src["text"]):
            if not _CYRILLIC_RE.search(text):
                return "untranslated_speech"
            ordinary.append(text)
    if ordinary and not translation_quality_ok(" ".join(ordinary)):
        return "language_check"
    return None


def translate_radio_window(client, model, timeline, log, previous=""):
    """Перевод для русской Silero. Контекст не входит в озвучиваемый таймлайн."""
    lists = [i for i, item in enumerate(timeline)
             if item["type"] == "speech" and is_name_list(item["text"])]
    request, scores = _strip_scores(timeline, lists)
    instruction = (
        "Переведи на естественный русский язык кириллицей. Это последовательные "
        "фрагменты одной радиопередачи. Согласуй части фраз между блоками. "
        "Сохрани незаконченные мысли, не додумывай факты. Имена передай кириллицей."
    )
    if lists:
        instruction += (
            " В перечнях названий передавай имена собственные по звучанию, "
            "сохраняй запятые и порядок. Не добавляй счёт или числа."
        )
    if previous:
        instruction += (" Предыдущее окно только для понимания темы. Не повторяй его "
                        "в ответе. Контекст " + json.dumps(previous, ensure_ascii=False))
    stats = dict(name_lists=lists, with_context=bool(previous), rejections=[])
    for attempt in range(2):
        if attempt:
            instruction = (
                "Переведи только переданные блоки на русский. Не оставляй пустых строк. "
                "Даже обрывок фразы переведи в его собственном блоке. "
                "Напиши названия только кириллицей, цифры сохрани цифрами, "
                "не объединяй элементы перечней через запятую."
            )
        candidate = edit_structured_timeline(
            client, model, request, instruction, log, temperature=0)
        if candidate is not None:
            for i in lists:
                candidate[i]["text"] = _name_suffixes(candidate[i]["text"])
        reason = _stream_rejection(timeline, candidate, scores)
        if not reason:
            for i, values in scores.items():
                names = candidate[i]["text"].strip().rstrip(".,;").split(",")
                candidate[i]["text"] = ", ".join(
                    (name.strip() + " " + value).strip() for name, value in zip(names, values))
            return candidate, stats
        stats["rejections"].append(reason)
    return timeline, stats


def translate_to_russian(args, client, restored, invented_pauses_removed,
                         stem, work_dir, log) -> dict:
    """Этап 4: перевод на русский под детерминированным контролем — до трёх
    попыток основной моделью, затем резервная; каждая попытка проверяется на
    транслитерацию. `invented_pauses_removed` продолжает счёт предыдущего
    этапа."""
    # --- Шаг 4: Перевод ---
    blocks_text = timeline_to_text(restored)
    restored_pause_durations = [t["duration"] for t in restored if t["type"] == "pause"]
    restored_lost_durations = [t["duration"] for t in restored if t["type"] == "lost"]

    fallback_warmed = []

    def start_fallback_warmup():
        """Однократно запускает фоновый прогрев резервной модели."""
        if fallback_warmed or args.no_warmup or not args.fallback_model:
            return
        if args.fallback_model == args.ollama_model:
            return
        fallback_warmed.append(True)
        threading.Thread(
            target=warm_up_ollama,
            args=(args.ollama_url, args.fallback_model, log),
            daemon=True).start()

    def try_translate(model: str, max_attempts: int):
        """Пробует перевести до max_attempts раз одной моделью, отбрасывая
        попытки, не прошедшие детерминированную проверку на транслитерацию.
        Возвращает (результат_или_None, сколько_попыток_потрачено, прошла_ли_проверка)."""
        nonlocal invented_pauses_removed
        best_candidate = None
        for attempt in range(max_attempts):
            if args.structured_llm:
                candidate = edit_structured_timeline(
                    client, model, restored,
                    "Переведи текст каждого речевого блока на русский язык по смыслу, "
                    "кириллицей, без фонетической транслитерации.", log)
            else:
                candidate = None
            translate_raw = "" if args.structured_llm else llm.chat(
                client, model,
                system="Ответ должен быть на русском языке, без китайских символов.",
                user=TRANSLATE_PROMPT.format(blocks_text=blocks_text),
                temperature=0.2, log=log)
            log.info("Сырой ответ перевода (%s, попытка %d/%d):\n%s",
                     model, attempt + 1, max_attempts, translate_raw)
            translate_raw = extract_after_marker(translate_raw, TRANSLATE_MARKER)
            if not args.structured_llm:
                candidate = strip_pause_markers(parse_llm_timeline(clean_response(translate_raw)), log)
                candidate, removed = apply_pause_filter(candidate, restored_pause_durations, log,
                                                        allowed_lost=restored_lost_durations)
                invented_pauses_removed += removed
            if not candidate:
                log.warning("Перевод (%s) вернул пусто (попытка %d/%d).", model, attempt + 1, max_attempts)
                continue
            candidate_text = timeline_to_text(candidate)
            ratio = cyrillic_ratio(candidate_text)
            best_candidate = candidate
            if translation_quality_ok(candidate_text):
                return candidate, attempt + 1, True
            foreign_count, _ = foreign_cyrillic_stats(candidate_text)
            if ratio < 0.5:
                reason = "доля кириллицы %.0f%%" % (ratio * 100)
            elif foreign_count:
                reason = ("%d нерусских кириллических букв (сползание в украинский/белорусский)"
                          % foreign_count)
            else:
                reason = "похоже на фонетическую транслитерацию, а не перевод"
            log.warning("Перевод (%s) не похож на настоящий русский (%s, попытка %d/%d) — пробую снова.",
                        model, reason, attempt + 1, max_attempts)
            # Первая неудача — признак, что дело кончится резервной моделью:
            # грузим её в фоне, пока идут оставшиеся попытки.
            start_fallback_warmup()
        return best_candidate, max_attempts, False

    log.info("[4/5] Перевод на русский через %s...", args.ollama_model)
    translated, translation_attempts_used, translation_passed_check = try_translate(args.ollama_model, 3)
    translation_model_used = args.ollama_model

    if not translation_passed_check and args.fallback_model and args.fallback_model != args.ollama_model:
        log.warning("[4/5] %s не смогла перевести адекватно за %d попыток — пробую резервную модель %s...",
                    args.ollama_model, translation_attempts_used, args.fallback_model)
        fallback_candidate, fallback_attempts, fallback_passed = try_translate(args.fallback_model, 3)
        translation_attempts_used += fallback_attempts
        if fallback_passed or (fallback_candidate and not translated):
            translated = fallback_candidate
            translation_passed_check = fallback_passed
            translation_model_used = args.fallback_model

    if not translated:
        log.warning("Перевод вернул пусто во всех попытках — использую восстановленный текст.")
        translated = [dict(t) for t in restored]
        translation_model_used = None
    s, p = count_blocks(translated)
    log.info("После перевода (модель: %s): речь %d, пауз %d", translation_model_used, s, p)

    if not args.no_verify:
        log.info("[4b/5] Само-проверка перевода на искажения смысла...")
        translated = verify_with_llm(
            client, args.ollama_model, VERIFY_TRANSLATE_PROMPT,
            {"original_text": timeline_to_text(restored), "translated_text": timeline_to_text(translated)},
            translated, "translate", log,
            validator=translation_quality_ok if translation_passed_check else None,
            structured=args.structured_llm)
        translated, removed = apply_pause_filter(translated, restored_pause_durations, log,
                                                 allowed_lost=restored_lost_durations)
        invented_pauses_removed += removed

    if args.keep_intermediate:
        if args.structured_llm:
            with open(os.path.join(work_dir, f"{stem}_translated_timeline.json"), "w", encoding="utf-8") as f:
                json.dump(translated, f, ensure_ascii=False, indent=2)
        with open(os.path.join(work_dir, f"{stem}_translated.txt"), "w", encoding="utf-8") as f:
            for item in translated:
                f.write(item_to_text(item) + "\n")
    return dict(
        translated=translated,
        translation_attempts_used=translation_attempts_used,
        translation_model_used=translation_model_used,
        translation_passed_check=translation_passed_check,
        invented_pauses_removed=invented_pauses_removed,
        restored_pause_durations=restored_pause_durations,
        restored_lost_durations=restored_lost_durations,
    )


def shorten_translation(args, client, translated, ratio,
                        restored_pause_durations, restored_lost_durations, log):
    """Запрашивает сокращение и возвращает принятый таймлайн."""
    current_words = len(timeline_to_text(translated).split())
    target_words = max(1, int(current_words * ratio))
    # Поблочный бюджет вместо общего: «сократи 59 слов до 33»
    # локальная модель не выполняет, а построчный — выполняет.
    numbered = []
    for item in translated:
        if item["type"] != "speech":
            numbered.append(item_to_text(item))
            continue
        have = len(item["text"].split())
        need = max(2, int(have * ratio))
        numbered.append(f"{item['text']} (сейчас {have} слов, нужно {need})")
    log.info("[5/5] Сокращаю перевод: %d слов -> ~%d, чтобы уложиться "
             "в длительность оригинала", current_words, target_words)
    raw_short = ""
    if args.structured_llm:
        candidate = edit_structured_timeline(
            client, args.ollama_model, translated,
            "Сократи русский текст до указанного бюджета слов, сохрани факты, "
            "числа и позывные. Бюджеты по блокам:\n" + "\n".join(numbered), log)
        candidate = candidate or []
    else:
        raw_short = llm.chat(client, args.ollama_model, system="",
                             user=SHORTEN_PROMPT.format(lines=chr(10).join(numbered)),
                             temperature=0.2, log=log)
        candidate = strip_pause_markers(parse_llm_timeline(clean_response(
            strip_label_preamble(extract_after_marker(raw_short, SHORTEN_MARKER)))), log)
        candidate, _ = apply_pause_filter(candidate, restored_pause_durations, log,
                                          allowed_lost=restored_lost_durations)
    log.info("Сырой ответ сокращения:\n%s", raw_short)
    cand_text = timeline_to_text(candidate)
    # Ограничиваем число потерянных блоков и проверяем, что слов стало меньше.
    blocks_before = count_blocks(translated)[0]
    blocks_after = count_blocks(candidate)[0]
    shortened_words = len(cand_text.split())
    if (candidate and translation_quality_ok(cand_text)
            and blocks_after >= blocks_before - 1
            and shortened_words < current_words):
        log.info("Перевод сокращён до %d слов, пересинтез.", shortened_words)
        return candidate
    log.warning("Сокращение перевода отклонено: блоков было %d, стало %d; "
                "слов было %d, стало %d.", blocks_before, blocks_after,
                current_words, shortened_words)
    return None
