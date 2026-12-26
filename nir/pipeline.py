"""Конвейер: шумное аудио (АМ-радио) -> распознавание -> восстановление
и перевод локальной LLM -> пересинтез речи.

Пять этапов:
  1. Распознавание речи (faster-whisper) с таймкодами и уверенностью.
  2. Таймлайн: разметка утраченного — неразобранные слова [...], блоки с
     низкой уверенностью, [[ПРОПУСК X.Xс]] (сигнал был, речь не разобрана)
     и [[ПАУЗА X.Xс]] (диктор молчал), плюс дедупликация повторов.
  3. Восстановление содержания языковой моделью.
  4. Перевод на русский с сохранением маркеров.
  5. Пересинтез речи с паузами оригинала и подгонкой тайминга.

Запуск (из корня проекта, как модуль пакета):
  python -m nir.pipeline path/to/audio.wav [-o out.mp3] [--device cuda] ...
"""

import argparse
import asyncio
import difflib
import json
import logging
import os
import random
import re
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request

import numpy as np

from .phrasebook import load_phrasebook, phrasebook_context, phrasebook_initial_prompt
from .timeline_protocol import (identify_blocks, parse_structured_timeline,
                                structured_prompt, timing_targets_by_id)

# av, edge_tts и faster_whisper импортируются внутри функций: иначе
# офлайн-тестам чистых функций нужно всё тяжёлое окружение целиком.

# Повторы синтеза: сервис edge-tts отказывает случайно.
TTS_ATTEMPTS = 6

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

TTS_SAMPLE_RATE = 24000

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

RESTORE_MARKER = "###РЕЗУЛЬТАТ###"
TRANSLATE_MARKER = "###ПЕРЕВОД###"
VERIFY_MARKER = "###ИТОГ###"


def _marker_pattern(marker: str) -> re.Pattern:
    """Регулярка, узнающая маркер даже если модель переставила пробелы или
    решётки: «### ПЕРЕВОД ###», «**###ПЕРЕВОД###**», «# ПЕРЕВОД #»."""
    word = marker.strip("#").strip()
    return re.compile(r"[*#\s]*#+\s*" + re.escape(word) + r"\s*#+[*#\s]*",
                      re.IGNORECASE)


_MARKER_PATTERNS: dict = {}


def extract_after_marker(raw: str, marker: str) -> str:
    """Берёт текст после последнего вхождения маркера: модели склонны
    сначала повторить условие задачи, и маркер отсекает эту преамбулу.
    Поиск нестрогий — модель может написать «### ПЕРЕВОД ###»."""
    pattern = _MARKER_PATTERNS.setdefault(marker, _marker_pattern(marker))
    matches = list(pattern.finditer(raw))
    if not matches:
        return raw
    return raw[matches[-1].end():]


RESTORE_PROMPT = """Тебе дан результат распознавания речи из аудиозаписи AM-радио. Сигнал был плохой: часть слов не разобрана, часть фрагментов передачи потеряна целиком.

ТВОЯ ГЛАВНАЯ ЗАДАЧА — ВОССТАНОВИТЬ УТРАЧЕННОЕ СОДЕРЖАНИЕ: понять по контексту, что было сказано в местах, где сигнал пропал, и дописать это.
{{lang_hint}}
Формат входных данных:
- Блоки речи: БЛОК N: [start-endс] текст (уверенно / нужно восстановить)
- Маркер [...] внутри текста = ОТДЕЛЬНОЕ СЛОВО не разобрано из-за помех
- Строка «вариант N: ...» под блоком = ДРУГАЯ ГИПОТЕЗА распознавания того же куска записи. Распознаватель прогнан несколько раз, и варианты расходятся именно там, где сигнал был плох. Выбери из вариантов наиболее осмысленный или собери правильный текст из совпадающих частей; в ответе оставь ОДНУ строку на блок, без пометок «вариант»
- БЛОК N: [[ПРОПУСК X.Xс]] = передача В ЭТОМ МЕСТЕ ШЛА, но разобрать её не удалось: здесь ПОТЕРЯН фрагмент речи длительностью X.X секунд
- БЛОК N: [[ПАУЗА X.Xс]] = диктор действительно молчал, здесь ничего не было

ЗАДАЧИ по убыванию важности:
1. Замени каждый [...] подходящим по смыслу словом. Восстанавливай активно: если из фразы понятно, какое слово там стояло, — впиши его. Оставляй [...] только если контекста нет совсем.
2. Исправь явные ошибки распознавания (искажённые помехами слова), опираясь на смысл фразы и на то, что это радиообмен.
3. Если остались два блока с одной и той же мыслью — это артефакт зацикливания при замирании, объедини их в один, взяв более полную версию; паузу между такими дубликатами удали.

ГРАНИЦА ДОПУСТИМОГО. Восстановление — это достраивание по контексту, а не сочинение:
- Связки, служебные обороты, продолжения начатой фразы — восстанавливать НУЖНО.
- Новые факты, имена, позывные, координаты и числа, которых нет ни в одном блоке, — придумывать НЕЛЬЗЯ.
- Маркеры [[ПАУЗА X.Xс]] и [[ПРОПУСК X.Xс]] переноси в ответ БЕЗ ИЗМЕНЕНИЙ, на тех же местах. Содержимым пропусков займётся отдельный шаг, здесь их трогать не нужно. Никогда не добавляй паузу или пропуск, которых не было во входных данных.

ФОРМАТ ОТВЕТА — СТРОГО:
Твой ответ должен НАЧИНАТЬСЯ со строки {marker} — и сразу после неё, с
новой строки, только итоговый текст: каждый блок с новой строки, паузы —
строкой [[ПАУЗА X.Xс]], невосстановимые пропуски — строкой
[[ПРОПУСК X.Xс]]. Никаких шагов, правил, заголовков и комментариев в
ответе быть не должно вообще, даже до маркера.

Входные данные:
{{timeline_text}}""".format(marker=RESTORE_MARKER)

GAP_FILL_MARKER = "###ВОССТАНОВЛЕНО###"

# Отдельный узкий промпт на каждый пропуск: в общем промпте эта задача
# проигрывала требованию «переноси маркеры без изменений».
GAP_FILL_PROMPT = """В записи радиообмена пропал сигнал, и фрагмент речи длительностью {duration} секунд не был расшифрован. Твоя задача — восстановить, что было сказано в этом месте.

Что известно:
{lang_hint}
ТЕКСТ ДО ПРОПУСКА:
{before}

ТЕКСТ ПОСЛЕ ПРОПУСКА:
{after}

За {duration} секунд произносят примерно {words_hint} слов — уложись в этот объём.

Правила:
- Восстанавливай СВЯЗКУ между тем, что до, и тем, что после: продолжение начатой фразы, служебные обороты радиообмена, переход к следующей теме.
- НЕ придумывай новых фактов, имён, позывных, координат и чисел, которых нет в приведённом тексте.
- Пиши на том же языке, что и текст вокруг.
- Если контекста не хватает вообще ни на что — ответь одним словом: НЕТ

ФОРМАТ ОТВЕТА — СТРОГО: первая строка ответа — {marker}, сразу за ней с новой строки только восстановленный текст одной строкой (или слово НЕТ). Ничего больше.""".format(
    marker=GAP_FILL_MARKER, duration="{duration}", lang_hint="{lang_hint}",
    before="{before}", after="{after}", words_hint="{words_hint}")

TRANSLATE_PROMPT = """Переведи следующий текст на русский язык.
Текст содержит маркеры пауз вида [[ПАУЗА X.Xс]] — они обозначают молчание длительностью X.X секунд.

ПРАВИЛА:
1. Пиши СТРОГО НА РУССКОМ ЯЗЫКЕ, КИРИЛЛИЦЕЙ. Это ПЕРЕВОД ПО СМЫСЛУ, а не запись звучания.
   ПРАВИЛЬНО: «اقتصاد و انرژی» -> «экономика и энергия» (это перевод слов).
   НЕПРАВИЛЬНО, ТАК ДЕЛАТЬ НЕЛЬЗЯ: «اقتصاد و انرژی» -> «экономад ва энержи»
   (это фонетическая ЗАПИСЬ звучания кириллицей — не перевод, читателю
   бессмысленна, для оценки будет считаться ПРОВАЛОМ задачи).
2. Переводи блоки текста, сохраняя стиль и смысл оригинала.
3. ВСЕ маркеры [[ПАУЗА X.Xс]] и [[ПРОПУСК X.Xс]] должны остаться БЕЗ ИЗМЕНЕНИЙ на своих местах.
4. Маркеры [...] означают неразборчивые фрагменты — переведи как «[неразборчиво]».

ФОРМАТ ОТВЕТА — СТРОГО:
Твой ответ должен НАЧИНАТЬСЯ со строки {marker} — и сразу после неё, с
новой строки, только перевод: каждый блок текста с новой строки, каждая
пауза — отдельной строкой. Никаких правил, заголовков и комментариев в
ответе быть не должно вообще, даже до маркера.

Текст для перевода:
{{blocks_text}}""".format(marker=TRANSLATE_MARKER, blocks_text="{blocks_text}")

SHORTEN_MARKER = "###КОРОЧЕ###"

# Когда перевод сильно длиннее оригинала, скорости речи не хватает, и
# длину задают в самом переводе — как в автодубляже.
SHORTEN_PROMPT = """Сократи каждую строку текста до указанного числа слов, сохранив смысл.

Это дубляж радиопередачи: озвучка должна уложиться в длительность оригинала,
а текущий перевод для этого слишком длинный. Сокращать нужно СИЛЬНО.

ПРАВИЛА:
1. Строк в ответе должно быть РОВНО столько же, сколько во входных данных, и в том же порядке.
2. Для каждой строки указано «(сейчас N слов, нужно M)» — уложись в M слов.
3. Убирай вводные обороты, повторы, избыточные уточнения, длинные описательные конструкции. Заменяй длинные обороты короткими синонимами.
4. НЕ выбрасывай факты, числа, имена и позывные.
5. Маркеры [[ПАУЗА X.Xс]] и [[ПРОПУСК X.Xс]] переноси как есть, они не считаются.
6. Пиши на русском языке.

Пример нужной степени сжатия:
  было (12 слов): «Согласно сообщению Тайваньской газеты, были обнародованы фотографии строящегося корабля японских ВМС»
  стало (7 слов): «Тайваньская газета обнародовала фото строящегося японского корабля»

ФОРМАТ ОТВЕТА — СТРОГО: первая строка ответа — {marker}, сразу за ней с новой
строки только сокращённый текст, по одной строке на строку входа. Ничего больше.

Текст:
{lines}""".format(marker=SHORTEN_MARKER, lines="{lines}")

VERIFY_RESTORE_PROMPT = """Ты проверяешь результат восстановления шумной расшифровки речи.

ИСХОДНЫЕ данные (сырое распознавание, с дублями от AM-шума):
{original_text}

ВОССТАНОВЛЕННЫЙ вариант (дубли объединены, ошибки исправлены):
{restored_text}

ВАЖНО — что НЕ является ошибкой и что трогать НЕЛЬЗЯ:
- Слова, подставленные ВМЕСТО маркера [...]. Это и есть работа по
  восстановлению: маркер означает, что слово было заглушено помехой, и
  подобрать его по контексту фразы — правильно. Возвращать [...] на место
  подставленного слова ЗАПРЕЩЕНО.
- Текст, восстановленный на месте [[ПРОПУСК X.Xс]], по той же причине.
- Расхождения в порядке слов, падежах, синонимах, пунктуации.

Ошибкой (галлюцинацией) считается только ДОБАВЛЕНИЕ нового содержания там,
где в исходных данных ничего не было заглушено: новые утверждения, имена,
позывные, числа, даты и события, не следующие из соседних блоков; целые
дописанные предложения или реплики.

Если восстановленный вариант корректен — ответь ровно одним словом: OK
Если есть выдуманные детали — первой строкой ответа напиши ###ИТОГ###, а
сразу за ней, с новой строки, исправленный полный текст в ТОМ ЖЕ формате
(каждый блок текста с новой строки, маркеры [[ПАУЗА X.Xс]] без изменений),
убрав только выдумки. Никаких заголовков, пояснений и вводных фраз ни до
маркера, ни после него быть не должно."""

VERIFY_TRANSLATE_PROMPT = """Ты проверяешь перевод на русский язык.

ОРИГИНАЛ (до перевода):
{original_text}

ПЕРЕВОД:
{translated_text}

Проверь: соответствует ли перевод смыслу оригинала, не добавлены ли
факты/детали, которых не было в оригинале, не потерян ли смысл. Разница в
стиле и формулировках — это НЕ ошибка.

Если перевод корректен — ответь ровно одним словом: OK
Если есть искажения смысла или выдуманные добавления — первой строкой
ответа напиши ###ИТОГ###, а сразу за ней, с новой строки, исправленный
полный перевод в ТОМ ЖЕ формате (каждый блок текста с новой строки,
маркеры [[ПАУЗА X.Xс]] без изменений). Никаких заголовков, пояснений и
вводных фраз ни до маркера, ни после него быть не должно."""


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


# Три вида служебного мусора, который модель переносит из промпта в ответ:
# префикс «БЛОК 3:», таймкод «[0.0с-5.0с]» и пометка «(нужно восстановить)».
# Без снятия всё это уходит в перевод и в озвучку.
_BLOCK_PREFIX_RE = re.compile(r"^\s*(?:БЛОК|BLOCK)\s*\d+\s*[:.)-]\s*", re.IGNORECASE)
_CONFIDENCE_SUFFIX_RE = re.compile(
    r"\s*\(\s*(?:нужно\s+восстановить|уверенно)\s*\)\s*$", re.IGNORECASE)
_TIMECODE_PREFIX_RE = re.compile(
    r"^\s*\[\s*\d+(?:[.,]\d+)?\s*[сs]?\s*[-–—]\s*\d+(?:[.,]\d+)?\s*[сs]?\s*\]\s*",
    re.IGNORECASE)


def collect_nbest(model, audio_path: str, primary: list, attempts: int,
                  pause_gap: float, conf_threshold: float,
                  word_conf_threshold: float, log: logging.Logger,
                  phrasebook: tuple[str, ...] = ()) -> dict:

    temperatures = [0.2, 0.4, 0.6, 0.8, 1.0][: max(0, attempts - 1)]
    primary_speech = [t for t in primary if t["type"] == "speech"]
    variants = {i: [] for i in range(len(primary_speech))}
    decode_opts = {"initial_prompt": phrasebook_initial_prompt(phrasebook)} if phrasebook else {}
    for temp in temperatures:
        segments, _info = model.transcribe(
            audio_path, condition_on_previous_text=False, temperature=temp,
            vad_filter=True, word_timestamps=True, **decode_opts)
        alt = build_timeline(list(segments), pause_gap, conf_threshold,
                             word_conf_threshold, log)
        alt_speech = [t for t in alt if t["type"] == "speech"]
        for i, block in enumerate(primary_speech):
            b0, b1 = block.get("start"), block.get("end")
            if b0 is None or b1 is None:
                continue
            overlapping = []
            for a in alt_speech:
                a0, a1 = a.get("start"), a.get("end")
                if a0 is None or a1 is None:
                    continue
                if min(b1, a1) - max(b0, a0) > 0.3:   # пересечение больше 0.3 с
                    overlapping.append(a["text"])
            text = " ".join(overlapping).strip()
            if not text:
                continue
            known = [block["text"]] + variants[i]
            if all(normalize_for_compare(text) != normalize_for_compare(k) for k in known):
                variants[i].append(text)
    total = sum(len(v) for v in variants.values())
    log.info("N-best: %d дополнительных прогонов, собрано %d альтернативных гипотез "
             "для %d блоков", len(temperatures), total,
             sum(1 for v in variants.values() if v))
    return variants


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


def clean_response(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or set(line) <= set("-=_* "):
            continue
        lines.append(line)
    return "\n".join(lines)


def numeric_tokens(text: str) -> list:
    """Числа и буквенно-цифровые позывные, которые нельзя терять при сравнении."""
    tokens = re.findall(r"[+-]?\w+(?:[-/.,]\w+)*",
                        unicodedata.normalize("NFKC", text).casefold().replace("−", "-"))
    return [token for token in tokens if any(c.isdigit() for c in token)]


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


def warm_up_ollama(base_url: str, model: str, log: logging.Logger,
                   keep_alive: str = "15m") -> None:
    """Просит Ollama заранее загрузить модель в память. Вызывается в фоновом
    потоке, пока считает Whisper: иначе холодный старт модели ложится на
    первый запрос восстановления. Ошибка здесь некритична."""
    payload = json.dumps({"model": model, "prompt": "", "keep_alive": keep_alive}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/api/generate", data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            resp.read()
        log.info("Ollama: модель %s прогрета за %.1fс (фоном, параллельно с Whisper)",
                 model, time.time() - t0)
    except Exception as e:
        log.warning("Прогрев Ollama (%s) не удался: %s — не критично.", model, e)


def ollama_chat(base_url: str, model: str, system: str, user: str,
                temperature: float, timeout: float = 600.0, json_mode: bool = False) -> str:
    """Запрос к родному API Ollama (/api/chat) с отключением «размышления».

    Не OpenAI-совместимый /v1: через него thinking-модели возвращают пустой
    ответ, потому что отключить размышление там нечем."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    request_data = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature},
    }
    if json_mode:
        request_data["format"] = "json"
    payload = json.dumps(request_data).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/api/chat", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message", {}).get("content") or "").strip()


def chat(client, model: str, system: str, user: str,
         temperature: float, log: logging.Logger, json_mode: bool = False,
         strict: bool = False) -> str:
    """Обращение к LLM с ретраями. `client` — либо OpenAI-клиент (тогда
    берётся его base_url), либо строка с адресом Ollama."""
    base_url = client if isinstance(client, str) else str(
        getattr(client, "base_url", "http://localhost:11434/v1"))
    # /v1 в конце — это OpenAI-совместимый путь; родной API живёт в корне.
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    last_error = None
    for attempt in range(3):
        try:
            options = {"json_mode": True} if json_mode else {}
            content = ollama_chat(base_url, model, system, user, temperature, **options)
            if content:
                return content
            last_error = ValueError("Пустой ответ")
            log.warning("Пустой ответ от LLM (попытка %d/3)", attempt + 1)
        except Exception as e:
            last_error = e
            log.error("Ошибка обращения к Ollama (попытка %d/3): %s", attempt + 1, e)
        if attempt < 2:
            time.sleep(2)
    if strict:
        raise RuntimeError(f"Не получен ответ Ollama от модели {model}") from last_error
    return ""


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


_LABEL_LINE_RE = re.compile(r"^[^.!?]{0,80}:\s*$")


def strip_label_preamble(text: str) -> str:
    """Отбрасывает ведущие строки-заголовки вида «ИСПРАВЛЕННЫЙ полный
    перевод:»: без этого такая строка попадает в озвучку. Запасной вариант
    к маркер-протоколу, если модель маркер проигнорировала."""
    lines = text.splitlines()
    idx = 0
    while idx < len(lines) and (not lines[idx].strip() or _LABEL_LINE_RE.match(lines[idx].strip())):
        idx += 1
    # Если после отбрасывания ничего не осталось, значит это был не
    # заголовок, а весь ответ — возвращаем исходный текст.
    return "\n".join(lines[idx:]) if idx < len(lines) else text


def edit_structured_timeline(client, model: str, timeline: list, instruction: str,
                             log: logging.Logger, temperature: float = 0.2):
    """Возвращает проверенный таймлайн либо None при нарушении протокола."""
    raw = chat(client, model, system="", user=structured_prompt(timeline, instruction),
               temperature=temperature, log=log, json_mode=True)
    try:
        return parse_structured_timeline(raw, timeline)
    except (ValueError, TypeError) as exc:
        log.warning("Структурированный ответ отклонён: %s", exc)
        return None


def verify_with_llm(client, model: str, prompt_template: str,
                     format_kwargs: dict, current: list, label: str,
                     log: logging.Logger, validator=None, structured: bool = False) -> list:
    """Само-проверка: просит LLM подтвердить (OK) или вернуть исправленный
    текст без выдумок. При OK, пустом ответе или ошибке разбора возвращает
    текущий вариант.

    `validator` решает, годится ли исправление: проверяет та же модель, что
    делала ошибки, и её правка может быть хуже исходного варианта."""
    if structured:
        fixed = edit_structured_timeline(
            client, model, current,
            "Проверь результат обработки речи: исправь только выдуманные факты и ошибки "
            "смысла. Сохраняй уже заполненные неразборчивые слова. "
            "При проверке перевода пиши по-русски. Контекст проверки:\n" +
            json.dumps(format_kwargs, ensure_ascii=False), log, temperature=0.0)
        if fixed is None or (validator is not None and not validator(timeline_to_text(fixed))):
            return current
        return fixed
    raw = chat(client, model, system="", user=prompt_template.format(**format_kwargs),
               temperature=0.0, log=log)
    if not raw:
        log.warning("Проверка (%s) не ответила — оставляю как есть.", label)
        return current
    if raw.strip().strip(".").upper() == "OK":
        log.info("Проверка (%s): OK, изменений нет.", label)
        return current
    log.warning("Проверка (%s) внесла исправления:\n%s", label, raw)
    body = strip_label_preamble(extract_after_marker(raw, VERIFY_MARKER))
    fixed = merge_duplicates(parse_llm_timeline(clean_response(body)))
    if not fixed:
        log.warning("Проверка (%s) вернула пусто после парсинга — оставляю исходный вариант.", label)
        return current
    if validator is not None and not validator(timeline_to_text(fixed)):
        log.warning("Проверка (%s) вернула вариант, не прошедший контроль качества — "
                    "оставляю исходный.", label)
        return current
    return fixed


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
        raw = chat(client, model, system="",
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


def count_blocks(timeline: list):
    s = sum(1 for t in timeline if t["type"] == "speech")
    p = sum(1 for t in timeline if t["type"] == "pause")
    return s, p


def count_lost(timeline: list) -> int:
    """Сколько утраченных фрагментов осталось невосстановленными."""
    return sum(1 for t in timeline if t["type"] == "lost")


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


def decode_mp3_to_pcm(path: str, target_sr: int = TTS_SAMPLE_RATE) -> np.ndarray:
    """Декодирует mp3 в моно PCM int16 на фиксированной частоте дискретизации."""
    pcm, _ = decode_audio_to_pcm(path, target_sr)
    return pcm


def decode_audio_to_pcm(path: str, target_sr: int = None):
    """Возвращает моно PCM int16 и его частоту. По умолчанию сохраняет исходную."""
    import av

    chunks = []
    with av.open(path) as container:
        stream = container.streams.audio[0]
        sample_rate = stream.rate if target_sr is None else target_sr
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono",
                                                      rate=sample_rate)
        for frame in container.decode(stream):
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray().reshape(-1))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.int16), sample_rate
    return np.concatenate(chunks), sample_rate


def make_silence(duration_s: float, target_sr: int = TTS_SAMPLE_RATE) -> np.ndarray:
    return np.zeros(max(0, int(round(duration_s * target_sr))), dtype=np.int16)


def encode_pcm_to_mp3(pcm: np.ndarray, sample_rate: int, out_path: str) -> None:
    import av

    container = av.open(out_path, mode="w")
    stream = container.add_stream("libmp3lame", rate=sample_rate)
    stream.layout = "mono"
    chunk = 4096
    idx = 0
    n = len(pcm)
    pts = 0
    while idx < n:
        block = pcm[idx: idx + chunk]
        frame = av.AudioFrame.from_ndarray(block.reshape(1, -1), format="s16", layout="mono")
        frame.rate = sample_rate
        frame.pts = pts
        for packet in stream.encode(frame):
            container.mux(packet)
        pts += block.shape[0]
        idx += chunk
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()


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


def translation_quality_ok(text: str) -> bool:
    """Единый критерий «это русский перевод, а не транслитерация»:
    применяется и при отборе попыток, и при приёмке правок само-проверки."""
    return cyrillic_ratio(text) >= 0.5 and looks_like_russian(text)


def build_arg_parser() -> argparse.ArgumentParser:
    """Параметры командной строки конвейера."""
    def phrasebook_arg(path: str) -> tuple[str, ...]:
        try:
            return load_phrasebook(path)
        except (OSError, ValueError) as exc:
            raise argparse.ArgumentTypeError(f"Не удалось прочитать словарь {path}: {exc}") from exc

    ap = argparse.ArgumentParser(
        description="AM-радио аудио -> Whisper -> Qwen (восстановление+перевод) -> Russian TTS")
    ap.add_argument("audio", help="путь к исходному аудиофайлу (wav/mp3/...)")
    ap.add_argument("-o", "--output", help="путь к выходному mp3 (по умолчанию <имя>_ru.mp3 рядом с входом)")
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--phrasebook", metavar="PATH", type=phrasebook_arg, default=(),
                    help="лексическая подсказка для Whisper и восстановления: UTF-8, один оборот на строку")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--fallback-model", default="qwen2.5:7b",
                    help="резервная модель для перевода, если основная не проходит проверку "
                    "на транслитерацию за 3 попытки (пустая строка отключает резерв)")
    ap.add_argument("--second-voice", help="Экспериментальное разделение реплик по высоте голоса")
    ap.add_argument("--split-speakers", action="store_true",
                    help="искать смену говорящего на границах слов (требуется --second-voice)")
    ap.add_argument("--voice", default="ru-RU-DmitryNeural")
    ap.add_argument("--pause-gap", type=float, default=2.5,
                    help="минимальная пауза, считающаяся паузой (сек)")
    ap.add_argument("--log-file", help="путь к логу (по умолчанию <имя>_pipeline.log рядом с выходом)")
    ap.add_argument("--keep-intermediate", action="store_true", default=True,
                    help="сохранять промежуточные файлы (включено по умолчанию)")
    ap.add_argument("--no-verify", action="store_true",
                    help="отключить само-проверку восстановления/перевода LLM на выдумки (2 доп. запроса к Ollama)")
    ap.add_argument("--structured-llm", action="store_true",
                    help="JSON-протокол LLM: сохранять ID, порядок, типы блоков и таймкоды; "
                         "при нарушении структуры оставлять исходный таймлайн")
    ap.add_argument("--no-shorten", action="store_true",
                    help="не сокращать перевод, когда поправка скорости речи "
                    "упёрлась в предел (тогда останется ошибка тайминга)")
    ap.add_argument("--no-timing-align", action="store_true",
                    help="отключить подгонку скорости речи под длительность оригинала (2-й проход синтеза)")
    ap.add_argument("--rate-clamp", type=float, default=40.0,
                    help="макс. |изменение скорости речи| в процентах при подгонке тайминга (по умолчанию 40)")
    ap.add_argument("--tts-jobs", type=int, default=6,
                    help="сколько блоков озвучивать параллельно (edge-tts — сетевой сервис, "
                    "время уходит на ожидание ответа; по умолчанию 6)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="не прогревать модель Ollama в фоне во время работы Whisper")
    ap.add_argument("--word-conf", type=float, default=0.4,
                    help="порог УВЕРЕННОСТИ слова (вероятность 0..1): ниже — слово "
                    "считается неразобранным и помечается [...] для восстановления "
                    "(по умолчанию 0.4)")
    ap.add_argument("--segment-conf", type=float, default=-0.8,
                    help="порог средней логарифмической вероятности сегмента: ниже — "
                    "весь блок помечается как требующий восстановления (по умолчанию -0.8)")
    ap.add_argument("--no-gap-fill", action="store_true",
                    help="не восстанавливать содержимое утраченных фрагментов "
                    "отдельным запросом к LLM (по одному на каждый пропуск)")
    ap.add_argument("--min-language-prob", type=float, default=0.5,
                    help="ниже этой уверенности определения языка выдаётся "
                    "предупреждение: скорее всего распознана не речь, а шум")
    ap.add_argument("--nbest", type=int, default=1,
                    help="сколько гипотез распознавания подавать языковой модели. "
                    "1 (по умолчанию) — одна, как раньше. Больше 1 — распознаватель "
                    "прогоняется несколько раз с растущей температурой, и расходящиеся "
                    "варианты добавляются в промпт восстановления, как принято в GenSEC. "
                    "Каждая гипотеза стоит ещё одного прохода распознавания")
    ap.add_argument("--per-block-timing", action="store_true",
                    help="подгонять скорость речи ОТДЕЛЬНО для каждого блока по его "
                    "длительности в оригинале, а не одной общей поправкой на весь "
                    "ролик. Требует, чтобы число блоков после LLM совпало с исходным; "
                    "иначе автоматически откатывается на общую поправку")
    ap.add_argument("--whisper-guards", action="store_true",
                    help="включить штатные защиты Whisper от зацикливания "
                    "(откат по температуре, пороги сжатия и правдоподобия). "
                    "Выключены по умолчанию: порог сжатия принимает АМ-дубли "
                    "за сбой и способен выбросить всю речь")
    ap.add_argument("--no-tts", action="store_true",
                    help="остановиться после перевода. Нужно, когда "
                         "замеряется только текст, и когда edge-tts "
                         "недоступен: синтез идёт через сервис Microsoft")
    ap.add_argument("--no-gap-detect", action="store_true",
                    help="не отличать провалы сигнала от пауз диктора (тогда все "
                    "промежутки считаются паузами, как раньше)")
    ap.add_argument("--inner-loss", type=float, default=1.0,
                    help="минимальная длительность утраченного участка ВНУТРИ "
                         "распознанного блока (дырка в пословных таймкодах "
                         "или серия неуверенных слов); 0 — не искать")
    ap.add_argument("--gap-margin", type=float, default=0.35,
                    help="доля пути от уровня шума к уровню речи, выше которой "
                    "промежуток без распознанной речи считается провалом "
                    "разборчивости, а не паузой")
    return ap


def transcribe_audio(args, log):
    """Этап 1: распознавание с пословными таймкодами и уверенностью.
    Возвращает (модель, сегменты, сведения о записи); модель нужна дальше
    для сбора N-best гипотез."""
    from faster_whisper import WhisperModel

    log.info("[1/5] Загрузка Whisper %s (%s/%s)...", args.whisper_size, args.device, args.compute_type)
    model = WhisperModel(args.whisper_size, device=args.device, compute_type=args.compute_type)
    log.info("[1/5] Транскрибация...")
    # Штатные защиты Whisper от зацикливания выключены по умолчанию: при
    # сильных замираниях они помогают, но порог сжатия принимает АМ-дубли за
    # сбой и способен выбросить всю речь (замер bench/repeat_origin.py).
    decode_opts = dict(temperature=0.0)
    if args.whisper_guards:
        decode_opts = dict(
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        log.info("Включены штатные защиты Whisper от зацикливания "
                 "(откат по температуре, пороги сжатия и правдоподобия)")
    phrasebook = getattr(args, "phrasebook", ())
    if phrasebook:
        decode_opts["initial_prompt"] = phrasebook_initial_prompt(phrasebook)
    segments, info = model.transcribe(
        args.audio,
        condition_on_previous_text=False,
        vad_filter=True,
        word_timestamps=True,
        **decode_opts,
    )
    segments_list = list(segments)
    log.info("Язык: %s (%.2f), сегментов: %d", info.language, info.language_probability, len(segments_list))
    return model, segments_list, info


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
    restore_raw = "" if args.structured_llm else chat(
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
            translate_raw = "" if args.structured_llm else chat(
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

    # Поблочные цели — длительность каждого речевого блока в оригинале.
    # Общая поправка выравнивает суммарную длительность, но внутри ролика
    # ритм плывёт. Соответствие блоков принимается, только если их число
    # совпало; иначе откатываемся на общую поправку.
    original_block_targets = [round(t["end"] - t["start"], 2)
                              for t in pre_deduped
                              if t["type"] == "speech" and "start" in t and "end" in t]
    if args.structured_llm:
        original_block_targets = timing_targets_by_id(pre_deduped, translated) or []
    translated_speech = [t for t in translated if t["type"] == "speech" and t["text"].strip()]
    # Соответствие считается всегда, даже когда поблочная подгонка выключена:
    # иначе ошибку ритма двух режимов не с чем сравнивать.
    per_block_targets = None
    if original_block_targets and len(original_block_targets) == len(translated_speech):
        # Все режимы оцениваются относительно одной и той же цели.
        targets_sum = sum(original_block_targets)
        scale = target_speech_duration / targets_sum if targets_sum > 0 else 1.0
        per_block_targets = [round(t * scale, 3) for t in original_block_targets]
        log.info("Поблочные цели: блоков %d, соответствие 1:1%s",
                 len(per_block_targets),
                 "" if args.per_block_timing else " (подгонка выключена, только замер)")
    else:
        log.info("Поблочное соответствие не установлено: блоков в оригинале %d, "
                 "после LLM %d — применяется общая поправка",
                 len(original_block_targets), len(translated_speech))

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
            # edge-tts "rate": положительный % = говорить быстрее => короче.
            # Если синтез длиннее цели (speech_duration > target), нужна
            # положительная поправка, чтобы ускорить речь и сократить длительность.
            rate_percent = int(round(((speech_duration / target_speech_duration) - 1) * 100))
            wanted_rate = rate_percent
            rate_percent = max(-int(args.rate_clamp), min(int(args.rate_clamp), rate_percent))
            # Поправка упёрлась в потолок: уложиться в длительность
            # оригинала уже невозможно, и об этом надо сказать вслух.
            rate_clamped = wanted_rate != rate_percent
            if rate_clamped:
                log.warning("Подгонка тайминга упёрлась в предел ±%d%% (требовалось %+d%%): "
                            "перевод слишком отличается по длине от оригинала.",
                            int(args.rate_clamp), wanted_rate)

            # Перевод длиннее, чем можно ускорить речью — сокращаем САМ
            # ТЕКСТ, как это делается в автодубляже, вместо того чтобы
            # тянуть скорость за предел разборчивости.
            if rate_clamped and wanted_rate > 0 and not args.no_shorten:
                current_words = len(timeline_to_text(translated).split())
                ratio = target_speech_duration / max(speech_duration, 0.1)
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
                if args.structured_llm:
                    candidate = edit_structured_timeline(
                        client, args.ollama_model, translated,
                        "Сократи русский текст до указанного бюджета слов, сохрани факты, "
                        "числа и позывные. Бюджеты по блокам:\n" + "\n".join(numbered), log)
                    if candidate is None:
                        candidate = []
                else:
                    candidate = None
                raw_short = "" if args.structured_llm else chat(client, args.ollama_model, system="",
                                 user=SHORTEN_PROMPT.format(lines=chr(10).join(numbered)),
                                 temperature=0.2, log=log)
                if not args.structured_llm:
                    candidate = strip_pause_markers(parse_llm_timeline(clean_response(
                        strip_label_preamble(extract_after_marker(raw_short, SHORTEN_MARKER)))), log)
                    candidate, _ = apply_pause_filter(candidate, restored_pause_durations, log,
                                                      allowed_lost=restored_lost_durations)
                log.info("Сырой ответ сокращения:\n%s", raw_short)
                cand_text = timeline_to_text(candidate)
                # Приёмка по блокам, а не по словам: терять слова — цель
                # сокращения, а потеря блока означает выброшенное содержание.
                blocks_before = count_blocks(translated)[0]
                blocks_after = count_blocks(candidate)[0]
                if (candidate and translation_quality_ok(cand_text)
                        and blocks_after >= blocks_before - 1
                        and len(cand_text.split()) < current_words):
                    translated = candidate
                    shortened_words = len(cand_text.split())
                    log.info("Перевод сокращён до %d слов, пересинтез.", shortened_words)
                    pcm, speech_duration, block_durations = asyncio.run(
                        render_timeline(translated, args.voice, 0, tmp_dir,
                                        log, jobs=args.tts_jobs))
                    rate_percent = int(round(((speech_duration / target_speech_duration) - 1) * 100))
                    rate_percent = max(-int(args.rate_clamp),
                                       min(int(args.rate_clamp), rate_percent))
                    translation_shortened = True
                else:
                    log.warning("Сокращение перевода отклонено: блоков было %d, стало %d; "
                                "слов было %d, стало %d.",
                                count_blocks(translated)[0], count_blocks(candidate)[0],
                                current_words, len(cand_text.split()))
            if (args.per_block_timing and per_block_targets
                    and len(block_durations) == len(per_block_targets)):
                # Поправка считается для каждого блока по его собственной
                # цели, а не по суммарной длительности ролика.
                clamp = int(args.rate_clamp)
                per_block_rates = []
                for natural, target in zip(block_durations, per_block_targets):
                    if natural <= 0 or target <= 0:
                        per_block_rates.append(0)
                        continue
                    r = int(round(((natural / target) - 1) * 100))
                    per_block_rates.append(max(-clamp, min(clamp, r)))
                log.info("Подгонка тайминга поблочно: поправки %s", per_block_rates)
                pcm, speech_duration, block_durations = asyncio.run(
                    render_timeline(translated, args.voice, per_block_rates,
                                    tmp_dir, log, jobs=args.tts_jobs))
                # Средняя ошибка по блокам: суммарная длительность может
                # сойтись и при полностью разъехавшемся ритме.
                errors = [abs(d - t) / t * 100
                          for d, t in zip(block_durations, per_block_targets) if t > 0]
                per_block_error_pct = round(sum(errors) / len(errors), 1) if errors else None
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
            errors = [abs(d - t) / t * 100
                      for d, t in zip(block_durations, per_block_targets) if t > 0]
            per_block_error_pct = round(sum(errors) / len(errors), 1) if errors else None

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


def main():
    """Конвейер целиком: пять этапов по порядку, каждый — отдельная функция."""
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.split_speakers and not args.second_voice:
        parser.error("--split-speakers требует --second-voice")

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

    warmup_thread = None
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


if __name__ == "__main__":
    main()
