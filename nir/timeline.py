"""Представление блоков, разбор маркеров и очистка таймлайна."""


import difflib
import logging
import re
import unicodedata


# Маркеры принимаются и с одинарными скобками: модель иногда отвечает
# «[ПРОПУСК 5.5с]». Строгий разбор такой маркер не узнавал, и он уходил
# в озвучку, а счётчик восстановленного его засчитывал.
PAUSE_RE = re.compile(
    r"\[\[?\s*ПАУЗА\s*([0-9]+(?:[.,][0-9]+)?)\s*[сs]\s*\]\]?",
    re.IGNORECASE,
)


# Утраченный фрагмент: передача шла, но разобрать её не удалось. Именно
# эти места и восстанавливает LLM, в отличие от паузы.
LOST_RE = re.compile(
    r"\[\[?\s*ПРОПУСК\s*([0-9]+(?:[.,][0-9]+)?)\s*[сs]\s*\]\]?",
    re.IGNORECASE,
)


# Персидские/арабские варианты букв, которые Whisper может распознавать
# то в одной, то в другой форме одного и того же слова.
_ARABIC_LETTER_VARIANTS = str.maketrans({
    "ي": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "إ": "ا", "أ": "ا", "آ": "ا",
})


# Арабские диакритики (ташкиль) и tatweel, не влияющие на смысл слова.
_ARABIC_DIACRITICS_RE = re.compile(r"[ً-ٰٟـ]")


_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


_SPACE_RE = re.compile(r"\s+")


def normalize_for_compare(text: str) -> str:
    """Нормализует текст для сравнения дубликатов: снимает разницу в
    unicode-форме, вариантах арабских/персидских букв, диакритике,
    пунктуации, регистре и пробелах, которая не относится к смыслу."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ARABIC_LETTER_VARIANTS)
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text.casefold()


# Три вида служебного мусора, который модель переносит из промпта в ответ:
# префикс «БЛОК 3:», таймкод «[0.0с-5.0с]» и пометка «(нужно восстановить)».
# Без снятия всё это уходит в перевод и в озвучку.
_BLOCK_PREFIX_RE = re.compile(r"^\s*(?:БЛОК|BLOCK)\s*\d+\s*[:.)-]\s*", re.IGNORECASE)
_CONFIDENCE_SUFFIX_RE = re.compile(
    r"\s*\(\s*(?:нужно\s+восстановить|уверенно)\s*\)\s*$", re.IGNORECASE)
_TIMECODE_PREFIX_RE = re.compile(
    r"^\s*\[\s*\d+(?:[.,]\d+)?\s*[сs]?\s*[-–—]\s*\d+(?:[.,]\d+)?\s*[сs]?\s*\]\s*",
    re.IGNORECASE)


def _emit_speech_lines(chunk: str, timeline: list) -> None:

    for line in chunk.splitlines():
        line = _BLOCK_PREFIX_RE.sub("", line)
        line = _TIMECODE_PREFIX_RE.sub("", line)
        line = " ".join(_CONFIDENCE_SUFFIX_RE.sub("", line).split())
        if line:
            timeline.append({"type": "speech", "text": line})


_MARKER_RE = re.compile(
    r"\[\[?\s*(ПАУЗА|ПРОПУСК)\s*([0-9]+(?:[.,][0-9]+)?)\s*[сs]\s*\]\]?",
    re.IGNORECASE,
)


def parse_llm_timeline(raw: str) -> list:
    """Разбирает ответ LLM: блоки речи и маркеры [[ПАУЗА X.Xс]] /
    [[ПРОПУСК X.Xс]], независимо от того, вернула ли LLM всё в одну строку
    или построчно."""
    timeline = []
    pos = 0
    for m in _MARKER_RE.finditer(raw):
        _emit_speech_lines(raw[pos:m.start()], timeline)
        kind = "pause" if m.group(1).upper().startswith("ПАУЗ") else "lost"
        timeline.append({"type": kind, "duration": float(m.group(2).replace(",", "."))})
        pos = m.end()
    _emit_speech_lines(raw[pos:], timeline)
    return timeline


def numeric_tokens(text: str) -> list:
    """Числа и буквенно-цифровые позывные, которые нельзя терять при сравнении."""
    tokens = re.findall(r"[+-]?\w+(?:[-/.,]\w+)*",
                        unicodedata.normalize("NFKC", text).casefold().replace("−", "-"))
    return [token for token in tokens if any(c.isdigit() for c in token)]


def merge_duplicates(timeline: list, threshold: float = 0.8, min_len: int = 10) -> list:
    """Дедупликация: объединяет соседние похожие блоки речи, удаляя паузы
    между дубликатами. Работает и на сыром таймлайне (основной механизм
    устранения АМ-дублей, до LLM), и на ответе LLM (страховка после).
    Интервал выбранного блока расширяется на весь диапазон дублей — по нему
    считается целевая длительность речи при синтезе."""
    result = []
    i, n = 0, len(timeline)
    while i < n:
        item = timeline[i]
        if item["type"] != "speech":
            result.append(item)
            i += 1
            continue
        best = dict(item)
        pending_pauses = []
        j = i + 1
        while j < n:
            nxt = timeline[j]
            if nxt["type"] == "pause":
                pending_pauses.append(nxt)
                j += 1
                continue
            if (nxt["type"] == "speech" and len(nxt["text"]) >= min_len
                    and best.get("tts_voice") == nxt.get("tts_voice")
                    and len(best["text"]) >= min_len
                    and numeric_tokens(best["text"]) == numeric_tokens(nxt["text"])):
                ratio = difflib.SequenceMatcher(
                    None, normalize_for_compare(best["text"]), normalize_for_compare(nxt["text"])).ratio()
                if ratio >= threshold:
                    if len(nxt["text"]) > len(best["text"]):
                        merged_start = best.get("start", nxt.get("start"))
                        best = dict(nxt)
                        best["start"] = merged_start
                    elif "end" in nxt:
                        best["end"] = nxt["end"]
                    pending_pauses = []  # паузы между дубликатами удаляем
                    j += 1
                    continue
            break
        # Сначала блок речи, потом накопленные за ним паузы: иначе тишина
        # при синтезе встаёт на блок раньше и ритм оригинала ломается.
        result.append(best)
        result.extend(pending_pauses)
        i = j
    return result


def collapse_internal_repeats(text: str, min_repeat_words: int = 3,
                              max_filler: int = 2, threshold: float = 0.9) -> str:
    """Схлопывает повтор фразы внутри одного блока текста: merge_duplicates
    сравнивает блоки между собой и зацикливание внутри одного сегмента не
    видит. Ищем хвост из k слов, повторяющий предыдущие k слов (допуская до
    `max_filler` связок между ними), и отрезаем его вместе со связкой."""
    words = text.split()
    changed = True
    while changed and len(words) >= 2 * min_repeat_words:
        changed = False
        # От длинных повторов к коротким: длинный повтор надёжнее и его
        # следует отрезать целиком, а не по частям.
        for k in range(len(words) // 2, min_repeat_words - 1, -1):
            for filler in range(max_filler + 1):
                start = len(words) - 2 * k - filler
                if start < 0:
                    continue
                tail = " ".join(words[len(words) - k:])
                head = " ".join(words[start:start + k])
                bridge = " ".join(words[start + k:len(words) - k])
                if numeric_tokens(bridge) or numeric_tokens(head) != numeric_tokens(tail):
                    continue
                ratio = difflib.SequenceMatcher(
                    None, normalize_for_compare(head),
                    normalize_for_compare(tail)).ratio()
                if ratio >= threshold:
                    del words[len(words) - k - filler:]
                    changed = True
                    break
            if changed:
                break
    return " ".join(words)


def collapse_repeats_in_timeline(timeline: list, log: logging.Logger) -> tuple:
    """Применяет `collapse_internal_repeats` ко всем речевым блокам."""
    result = []
    collapsed = 0
    for item in timeline:
        if item["type"] != "speech":
            result.append(item)
            continue
        new_text = collapse_internal_repeats(item["text"])
        if new_text != item["text"]:
            collapsed += 1
            log.info("  Схлопнут повтор внутри блока: %r -> %r",
                     item["text"][:70], new_text[:70])
            item = dict(item, text=new_text)
        result.append(item)
    return result, collapsed


def filter_invented_pauses(timeline: list, allowed_durations, log: logging.Logger,
                           tol: float = 0.15, allowed_lost=None) -> list:
    """Убирает паузы, которых не было во входном таймлайне (LLM иногда
    выдумывает [[ПАУЗА X.Xс]] между блоками, хотя в исходном аудио там не
    было тишины >= --pause-gap). Пропускает только паузы, значение которых
    совпадает (с допуском) с одной из реально распознанных."""
    # Каждую разрешённую паузу расходуем не более одного раза: размноженная
    # копия — такая же выдумка, как пауза с новой длительностью.
    allowed = list(allowed_durations)
    # Пропуски проверяются так же: выдуманный «пропуск» вставит секунды
    # тишины там, где передача шла непрерывно.
    allowed_lost_left = list(allowed_lost or [])
    result = []
    for item in timeline:
        if item["type"] not in ("pause", "lost"):
            result.append(item)
            continue
        pool = allowed if item["type"] == "pause" else allowed_lost_left
        label = "паузу" if item["type"] == "pause" else "пропуск"
        match = next((i for i, d in enumerate(pool)
                      if abs(item["duration"] - d) <= tol), None)
        if match is not None:
            pool.pop(match)
            result.append(item)
        else:
            log.warning("Убираю выдуманный LLM %s %.1fс — такого не было в распознанном "
                        "таймлайне (или он уже использован).", label, item["duration"])
    return result


def apply_pause_filter(timeline: list, allowed_durations, log: logging.Logger,
                       allowed_lost=None):
    """Обёртка над filter_invented_pauses, которая также возвращает, сколько
    выдуманных маркеров было убрано — для итогового отчёта о прогоне."""
    def marks(tl):
        return sum(1 for t in tl if t["type"] in ("pause", "lost"))

    before = marks(timeline)
    filtered = filter_invented_pauses(timeline, allowed_durations, log,
                                      allowed_lost=allowed_lost)
    return filtered, before - marks(filtered)


def strip_pause_markers(timeline: list, log: logging.Logger) -> list:
    """Убирает случайно оставшиеся в тексте пауз-маркеры (LLM нарушила формат)."""
    cleaned = []
    for item in timeline:
        if item["type"] != "speech":
            cleaned.append(item)
            continue
        text = item["text"]
        matches = list(PAUSE_RE.finditer(text))
        if matches:
            log.warning("Убираю пауз-маркеры из текста блока: %r", text[:80])
        pos = 0
        parts = []
        for m in matches:
            parts.append(" ".join(text[pos:m.start()].split()))
            ms = float(m.group(1).replace(",", "."))
            if parts:
                cleaned.append({"type": "speech", "text": parts.pop()})
            cleaned.append({"type": "pause", "duration": ms})
            pos = m.end()
        tail = " ".join(text[pos:].split())
        if tail:
            cleaned.append({"type": "speech", "text": tail})
        if not parts:
            continue
    return cleaned


def item_to_text(item: dict) -> str:
    """Одна строка таймлайна в текстовом виде (маркер или сам текст)."""
    if item["type"] == "pause":
        return f"[[ПАУЗА {item['duration']}с]]"
    if item["type"] == "lost":
        return f"[[ПРОПУСК {item['duration']}с]]"
    return item["text"]


def timeline_to_text(timeline: list) -> str:
    """Текстовое представление таймлайна для промптов и debug-файлов."""
    return "\n".join(item_to_text(item) for item in timeline)


def count_blocks(timeline: list):
    s = sum(1 for t in timeline if t["type"] == "speech")
    p = sum(1 for t in timeline if t["type"] == "pause")
    return s, p


def count_lost(timeline: list) -> int:
    """Сколько утраченных фрагментов осталось невосстановленными."""
    return sum(1 for t in timeline if t["type"] == "lost")
