"""
Конвейер: шумное аудио (AM-радио) -> Whisper -> Qwen/Ollama -> Russian TTS.

Замысел: сигнал (или запись) -> слова -> LLM восстанавливает утраченное
содержание -> перевод на русский -> озвучка.

Шаги:
  1. Распознавание речи (faster-whisper) с таймингами и пословной уверенностью
  2. Построение таймлайна. Здесь помечается всё, что предстоит восстановить:
     - слова с низкой уверенностью распознавания -> маркер [...]
     - блоки с низкой средней уверенностью -> помечаются "нужно восстановить"
     - промежутки, где сигнал БЫЛ, а речь не распознана -> [[ПРОПУСК X.Xс]]
       (в отличие от [[ПАУЗА X.Xс]], где диктор действительно молчал)
  3. Восстановление текста через LLM (Qwen через Ollama) — ЯДРО МЕТОДА:
     - заполнение [...] по контексту фразы
     - восстановление содержимого [[ПРОПУСК]] по соседним блокам
     - исправление искажённых помехами слов
     - объединение дубликатов (артефакт зацикливания при замирании)
  4. Перевод на русский с сохранением маркеров пауз и пропусков
  5. Озвучка через edge-tts: каждый блок синтезируется отдельно (обычный
     текст — edge-tts озвучивает SSML-теги буквально, а не как разметку),
     паузы вставляются как настоящая тишина между PCM-кусками (PyAV),
     итог кодируется в mp3 одним проходом. Скорость речи подгоняется под
     длительность оригинала.

Запуск (из корня проекта, как модуль пакета):
  python -m nir.pipeline path/to/audio.wav [-o out.mp3] [--device cuda] ...
"""

import argparse
import asyncio
import difflib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request

# В окружении radioconda (D:\radio, где стоит GNU Radio) в один процесс
# попадают две копии рантайма OpenMP — из сборки GNU Radio/MKL и из
# ctranslate2 — и Whisper падает с "OMP: Error #15" ещё на транскрибации.
# recordings/realtime_ai_receiver.py снимал это у себя, а pipeline.py — нет,
# хотя README обещает запуск из обоих окружений. Ставим до тяжёлых импортов.
from . import env_setup

env_setup.allow_duplicate_openmp()

# ctranslate2 (faster-whisper, --device cuda) ищет cublas64_12.dll и т.п. в
# PATH. Раньше это требовало вручную добавлять bin conda-окружения в PATH
# перед запуском (см. res.md); теперь каталоги регистрируются сами —
# работает что из ml-gpu, что из radioconda (D:\radio). Где именно искать,
# задаёт переменная окружения NIR_CUDA_DLL_DIRS (см. env_setup.py).
env_setup.register_cuda_dll_dirs()

import av
import edge_tts
import numpy as np
from faster_whisper import WhisperModel
from openai import OpenAI

# Маркеры принимаются и с ОДИНАРНЫМИ квадратными скобками: модель
# иногда отвечает «[ПРОПУСК 5.5с]» вместо «[[ПРОПУСК 5.5с]]». Строгий
# разбор такой маркер не узнавал, он уходил в текст и озвучивался
# («пропуск пять пять»), а счётчик восстановленного засчитывал этот
# пропуск как восстановленный — главный показатель метода завышался.
# Замечено сравнением с аналогами: слушатель разобрал в выходе метода
# «Пропуск 5-5». Маркер неразобранного слова «[...]» под шаблон не
# попадает — в нём нет ключевого слова.
PAUSE_RE = re.compile(
    r"\[\[?\s*ПАУЗА\s*([0-9]+(?:[.,][0-9]+)?)\s*[сs]\s*\]\]?",
    re.IGNORECASE,
)
# Утраченный из-за плохого сигнала фрагмент: передача шла, но разобрать её
# не удалось. Именно эти места LLM и должна восстанавливать по контексту —
# в отличие от паузы, где восстанавливать нечего.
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
    """Берёт текст ПОСЛЕ последнего вхождения маркера. Модели (особенно
    более слабые, например llama3.2:3b) склонны сначала повторить в ответе
    условие задачи/правила, прежде чем дать сам результат — маркер и
    инструкция "начни ответ с него" отсекают эту "эхо-преамбулу" надёжнее,
    чем просьба "не повторяй правила", на которую модели не всегда
    реагируют.

    Поиск нестрогий: точное сравнение подстроки не находило маркер, если
    модель писала «### ПЕРЕВОД ###» с пробелами (так делает aya-expanse:8b),
    и тогда служебная строка целиком уходила в перевод и в озвучку."""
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

# Отдельный, узкий промпт на КАЖДЫЙ пропуск. В общем промпте восстановления
# эта задача проигрывала конкуренцию требованию «переноси маркеры без
# изменений»: qwen2.5:7b не заполнял пропуски даже при заведомо хорошем
# контексте (проверено на чистом тексте — 0 из 2). Когда задача поставлена
# одна и явно, модель справляется.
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

# Подгонка скорости речи упирается в потолок, когда перевод сильно длиннее
# оригинала: китайский оригинал против русского перевода даже при +40%
# скорости давал 12-13% ошибки тайминга. Правильное решение известно из
# работ по автодубляжу (VideoDubber): управлять длиной В САМОМ ПЕРЕВОДЕ, а
# не растягивать речь после. Здесь это делается вторым, дешёвым проходом —
# только когда поправка действительно упёрлась в предел.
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


def build_timeline(segments, pause_gap: float, conf_threshold: float,
                   word_conf_threshold: float, log: logging.Logger,
                   gap_classifier=None) -> list:
    """Строит таймлайн: блоки речи, паузы и ПРОПУСКИ (утраченные фрагменты).

    Это единственное место, где конвейер решает, что именно считать
    «недораспознанным» и сообщить LLM для восстановления — то есть ядро
    заявленной функции метода. Здесь были две ошибки, из-за которых оба
    механизма пометки не срабатывали НИКОГДА (см. комментарии ниже), и
    LLM всегда получала таймлайн, где всё выглядит уверенно распознанным.

    `gap_classifier(start, end) -> bool` (необязателен) отвечает на вопрос
    «был ли в этом промежутке сигнал?». Если был, а речи не распознано —
    это провал разборчивости, а не пауза диктора."""
    timeline = []
    prev_end = 0.0
    for idx, seg in enumerate(segments):
        gap = seg.start - prev_end
        if gap >= pause_gap:
            # Промежуток без распознанной речи — это либо настоящая пауза,
            # либо провал сигнала, съевший слова. Раньше всё безусловно
            # считалось паузой, и утраченный фрагмент выдавался LLM как
            # законное молчание — восстанавливать там было нечего по
            # определению.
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

        # faster-whisper называет поле avg_logprob. Код читал avg_log_prob,
        # то есть getattr всегда возвращал None и порог уверенности сегмента
        # не срабатывал ни разу — отсюда low_confidence_segments: 0 во всех
        # прошлых отчётах.
        seg_logprob = getattr(seg, "avg_logprob", None)

        confident_words = []
        dropped = 0
        for word in seg.words or []:
            if not word.word.strip():
                continue
            # word.probability — ВЕРОЯТНОСТЬ в диапазоне [0, 1], а не
            # логарифм. Порог сравнивался с -1.0, то есть условие не
            # выполнялось никогда, и ни одно сомнительное слово не
            # помечалось. На test.wav таких слов реально 3 из 60.
            wp = getattr(word, "probability", None)
            if wp is not None and wp < word_conf_threshold:
                dropped += 1
                confident_words.append(" [...] ")
            else:
                # Токен берётся КАК ЕСТЬ, вместе с собственным пробелом.
                # Раньше он обрезался и склеивался через пробел
                # принудительно — для языков без словоразделителя это
                # разрушало текст: китайская фраза превращалась в
                # «上 海 上 海 对 外», по пробелу между каждым иероглифом.
                confident_words.append(word.word)
        seg_text = _SPACE_RE.sub(" ", "".join(confident_words)).strip()

        # Сегмент целиком неуверенный: раньше его текст ЗАМЕНЯЛСЯ на [...],
        # то есть выбрасывался. Теперь текст сохраняется и лишь помечается
        # как требующий проверки — у LLM должно остаться, на что опереться.
        low_conf_segment = seg_logprob is not None and seg_logprob < conf_threshold
        needs_fill = dropped > 0 or low_conf_segment
        timeline.append({
            "type": "speech", "index": idx, "text": seg_text,
            "confidence": round(seg_logprob, 3) if seg_logprob is not None else None,
            "start": round(seg.start, 1), "end": round(seg.end, 1),
            "filled": not needs_fill,
            "unclear_words": dropped,
            "low_confidence": low_conf_segment,
        })
        marker = "OK" if not needs_fill else "FIX"
        preview = seg_text[:60] + "..." if len(seg_text) > 60 else seg_text
        log.info("  [%s] Сегмент #%d: [%.1f-%.1f] \"%s\" (logprob=%s, "
                 "неуверенных слов: %d)",
                 marker, idx, seg.start, seg.end, preview,
                 f"{seg_logprob:.2f}" if seg_logprob is not None else "н/д", dropped)
        prev_end = seg.end
    return timeline


def _frame_rms(samples: np.ndarray, sample_rate: int,
               frame_ms: int = 50) -> np.ndarray:
    """Среднеквадратичный уровень по коротким кадрам — основа для оценки
    уровня шума и уровня речи в записи."""
    n = max(1, int(sample_rate * frame_ms / 1000))
    usable = len(samples) // n * n
    if usable < n:
        return np.array([float(np.sqrt(np.mean(samples ** 2)))], dtype=np.float32)
    frames = samples[:usable].reshape(-1, n)
    return np.sqrt((frames ** 2).mean(axis=1))


def gap_classifier_from_samples(samples: np.ndarray, sample_rate: int,
                                margin: float = 0.35, log=None):
    """Возвращает функцию «в промежутке [a, b) шла передача?».

    Смысл: если в промежутке, где Whisper не нашёл речи, энергия близка к
    энергии РЕЧИ, значит передача шла, а разобрать её не удалось — это
    утраченное содержание, которое и должна восстанавливать LLM. Если
    энергия там на уровне фонового шума, диктор молчал (или передача
    пропала совсем), и восстанавливать нечего.

    Порог считается ОТ УРОВНЯ ШУМА, а не от средней энергии записи. Прежняя
    версия сравнивала промежуток со средним по всей записи и требовала лишь
    12 % от него. В шумной записи под это подходит почти любая межфразовая
    пауза: при 9 дБ отношения сигнал/шум из десяти промежутков паузой
    признавался ОДИН, а девять объявлялись утраченными фрагментами — и LLM
    отправляли восстанавливать содержание там, где диктор просто молчал.
    Отсюда бралась основная часть выдуманного текста (замерено развёрткой
    по SNR, см. `snr_sweep.py`).

    Уровень шума берётся как 10-й процентиль покадровых уровней, уровень
    речи — как 90-й. Порог ставится долей `margin` пути от шума к речи,
    поэтому он подстраивается под каждую запись: в чистой записи шум близок
    к нулю, в шумной — высок, и в обоих случаях обычная пауза остаётся
    ниже порога.
    """
    if not len(samples):
        return None
    frames = _frame_rms(samples, sample_rate)
    noise = float(np.percentile(frames, 10))
    speech = float(np.percentile(frames, 90))
    span = speech - noise
    if span <= 1e-6:
        # Уровень ровный по всей записи: речь от шума неотличима, и любой
        # ответ был бы выдумкой. Честнее считать все промежутки паузами.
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
                        margin: float = 0.35):
    """То же самое, но для файла на диске.

    При любой ошибке чтения возвращает None — конвейер тогда работает как
    раньше, считая все промежутки паузами."""
    try:
        pcm, sample_rate = decode_audio_to_pcm(audio_path)
    except Exception as e:
        log.warning("Не удалось прочитать аудио для анализа пропусков: %s", e)
        return None
    if not len(pcm):
        return None
    return gap_classifier_from_samples(pcm.astype(np.float32) / 32768.0,
                                       sample_rate, margin=margin, log=log)


# Во входных данных промпта блоки нумеруются («БЛОК 3: текст»), и модель
# нередко переносит этот служебный префикс в ответ. Без снятия он уходит в
# перевод и дальше в озвучку — диктор произносит «блок ноль».
_BLOCK_PREFIX_RE = re.compile(r"^\s*(?:БЛОК|BLOCK)\s*\d+\s*[:.)-]\s*", re.IGNORECASE)
# Второй вид служебного мусора: таймкод блока «[0.0с-5.0с]». Модель
# нередко отбрасывает «БЛОК N:», но переносит в ответ таймкод, и он
# уходит в перевод и в озвучку — диктор читает «ноль целых ноль секунд
# минус пять целых ноль секунд». Наблюдалось на реальной записи.
# Третий вид служебного мусора: пометка уверенности блока, которую промпт
# ставит в конце строки. Модель переносит её в ответ, и «нужно
# восстановить» уходит в перевод и в озвучку. Наблюдалось на реальной
# записи радиоэфира.
_CONFIDENCE_SUFFIX_RE = re.compile(
    r"\s*\(\s*(?:нужно\s+восстановить|уверенно)\s*\)\s*$", re.IGNORECASE)
_TIMECODE_PREFIX_RE = re.compile(
    r"^\s*\[\s*\d+(?:[.,]\d+)?\s*[сs]?\s*[-–—]\s*\d+(?:[.,]\d+)?\s*[сs]?\s*\]\s*",
    re.IGNORECASE)


def collect_nbest(model, audio_path: str, primary: list, attempts: int,
                  pause_gap: float, conf_threshold: float,
                  word_conf_threshold: float, log: logging.Logger) -> dict:
    """Собирает альтернативные гипотезы распознавания для блоков таймлайна.

    Зачем. В GenSEC и родственных работах языковой модели подают не одну
    расшифровку, а список N лучших: там, где сигнал плох, гипотезы
    расходятся, и по расхождению видно, какие места ненадёжны, — а по
    совпадению частей можно собрать верный текст. Конвейер до сих пор
    работал с одной гипотезой, и это записано в его недостатках как
    известный разрыв с уровнем техники.

    faster-whisper не отдаёт n-best напрямую, поэтому гипотезы получаются
    повторными прогонами с растущей температурой: при temperature=0
    декодирование детерминировано, а выше — расходится ровно на плохих
    участках. Это законный способ получить список гипотез, хотя и дороже:
    каждая гипотеза — ещё один проход распознавания.

    Возвращает {индекс блока: [альтернативные тексты]}, где индекс — номер
    speech-блока в основном таймлайне, а тексты не совпадают с основным.
    Сопоставление — по ПЕРЕСЕЧЕНИЮ ВО ВРЕМЕНИ: границы блоков в разных
    прогонах не совпадают, зато интервалы перекрываются."""
    temperatures = [0.2, 0.4, 0.6, 0.8, 1.0][: max(0, attempts - 1)]
    primary_speech = [t for t in primary if t["type"] == "speech"]
    variants = {i: [] for i in range(len(primary_speech))}
    for temp in temperatures:
        segments, _info = model.transcribe(
            audio_path, condition_on_previous_text=False, temperature=temp,
            vad_filter=True, word_timestamps=True)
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
    """Каждая непустая строка куска текста — отдельный speech-элемент.
    Если строк несколько (LLM ответила построчно), это сохраняет
    гранулярность, необходимую merge_duplicates для дедупликации; если
    LLM вернула всё одной строкой, splitlines() даст один элемент, как раньше."""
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


def merge_duplicates(timeline: list, threshold: float = 0.8, min_len: int = 10) -> list:
    """Дедупликация: объединяет соседние похожие блоки речи (возможно,
    разделённые паузами), удаляя паузы между дубликатами. Работает как на
    "сыром" таймлайне Whisper (с start/end/confidence/filled — вызывается
    ДО обращения к LLM, это основной механизм устранения AM-дублей), так и
    на разобранном ответе LLM (только type/text/duration — вызывается
    ПОСЛЕ, как страховка). Сохраняет служебные поля выбранного блока и
    расширяет его временной интервал (start/end) на весь охваченный
    дублями диапазон — это нужно для корректного расчёта целевой
    длительности речи на шаге синтеза."""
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
                    and len(best["text"]) >= min_len):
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
        # Сначала блок речи, и только потом накопленные за ним паузы.
        # Раньше паузы выводились внутри цикла, ДО `result.append(best)`,
        # и пауза оказывалась перед тем блоком, за которым она шла: вход
        # «речь A | пауза | речь B» давал «пауза | речь A | речь B». При
        # синтезе тишина вставлялась на блок раньше, то есть страдало
        # ровно то сохранение ритма оригинала, ради которого паузы и
        # переносятся. Вдобавок выход из цикла по j == n эту ветку
        # миновал, и завершающая пауза пропадала совсем.
        result.append(best)
        result.extend(pending_pauses)
        i = j
    return result


def collapse_internal_repeats(text: str, min_repeat_words: int = 3,
                              max_filler: int = 2, threshold: float = 0.9) -> str:
    """Схлопывает повтор фразы ВНУТРИ одного блока текста.

    `merge_duplicates` сравнивает блоки между собой и бессилен, когда
    зацикливание уместилось в один сегмент Whisper. Этот пробел был записан
    в `index.md` как известное ограничение, и на реальной записи радиоэфира
    он и выстрелил: 17.8 секунды шума распознались как «Köszönöm, hogy
    megnéztétek, és köszönöm, hogy megnéztétek» — одна и та же фраза дважды,
    внутри одного блока, через связку «és».

    Ищем такой хвост из k слов, который повторяет предшествующие k слов
    (допуская до `max_filler` слов-связок между повторами), и отрезаем его
    вместе со связкой. Сравнение — по нормализованному тексту, поэтому
    разница в пунктуации и регистре повтору не мешает."""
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
    # Каждую разрешённую паузу «расходуем» не более одного раза: если LLM
    # размножила существующую паузу (продублировала её между другими
    # блоками), лишние копии — такая же выдумка, как и пауза с новой
    # длительностью, и раньше они проходили фильтр беспрепятственно.
    allowed = list(allowed_durations)
    # Маркеры пропусков проверяются так же: LLM способна выдумать и их,
    # а выдуманный «пропуск» вставляет в результат секунды тишины там,
    # где передача на самом деле шла непрерывно.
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
    """Просит Ollama заранее загрузить модель в память (пустой prompt в
    /api/generate = только загрузка, без генерации). Вызывается в фоновом
    потоке, пока считает Whisper: иначе холодный старт 7B-модели целиком
    ложится на время первого запроса восстановления. Любая ошибка здесь
    некритична — обычный путь через chat() всё равно сработает."""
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
                temperature: float, timeout: float = 600.0) -> str:
    """Запрос к РОДНОМУ API Ollama (/api/chat) с отключением «размышления».

    Почему не OpenAI-совместимый /v1, как было раньше: через него
    thinking-модели (qwen3.5:9b) возвращают ПУСТОЙ ответ примерно за минуту,
    в каком бы виде ни передавать отключение размышления — ни
    `options.think`, ни `think`, ни `chat_template_kwargs.enable_thinking`
    не действуют (проверено все три). Именно из-за этого qwen3.5:9b была
    отвергнута как «неработающая», хотя на родном эндпоинте с параметром
    верхнего уровня `think: false` она отвечает за 12 секунд и переводит
    заметно лучше qwen2.5:7b."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature},
    }).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/api/chat", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message", {}).get("content") or "").strip()


def chat(client, model: str, system: str, user: str,
         temperature: float, log: logging.Logger) -> str:
    """Обращение к LLM с ретраями. `client` — либо OpenAI-клиент (тогда
    берётся его base_url), либо строка с адресом Ollama."""
    base_url = client if isinstance(client, str) else str(
        getattr(client, "base_url", "http://localhost:11434/v1"))
    # /v1 в конце — это OpenAI-совместимый путь; родной API живёт в корне.
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    for attempt in range(3):
        try:
            content = ollama_chat(base_url, model, system, user, temperature)
            if content:
                return content
            log.warning("Пустой ответ от LLM (попытка %d/3)", attempt + 1)
            time.sleep(2)
        except Exception as e:
            log.error("Ошибка обращения к Ollama (попытка %d/3): %s", attempt + 1, e)
            time.sleep(2)
    return ""


_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")


def cyrillic_ratio(text: str) -> float:
    """Доля кириллических букв среди всех буквенных символов. Локальные LLM
    (qwen2.5:7b) иногда вместо перевода выдают транслитерацию латиницей или
    смесь языков — в отличие от смысловых искажений, это надёжно и дёшево
    ловится без обращения к LLM."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        # Пустой ответ — не «стопроцентная кириллица», а отсутствие перевода.
        # Раньше здесь возвращалась 1.0, и пустая строка проходила контроль
        # качества как безупречный русский текст.
        return 0.0
    cyr = sum(1 for c in letters if _CYRILLIC_RE.match(c))
    return cyr / len(letters)


# Частые русские служебные слова/местоимения. Фонетическая транслитерация
# персидского в кириллицу ("ке миген эзен артык энрижишон") использует
# кириллические буквы, но не производит НИ ОДНОГО такого слова — в отличие
# от настоящего перевода, где они появляются с высокой частотой.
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


# Кириллические буквы, которых НЕТ в русском алфавите: украинские
# і/ї/є/ґ, белорусская ў, сербские/македонские ј/љ/њ/џ/ѓ/ќ, казахские
# ә/ғ/қ/ң/ө/ұ/ү/һ и т.п. Локальные модели при провале на перевод сползают
# не только в транслитерацию, но и в соседний славянский язык — в реальном
# прогоне qwen2.5:7b/llama3.2:3b выдали украиноподобный текст («трисяють з
# економікою та енергією»), который прошёл проверку на «долю кириллицы» и
# на частотные русские слова, потому что формально это кириллица и часть
# служебных слов совпадает. Отдельная буква — самый дешёвый и надёжный
# признак: в русском тексте её быть не может вовсе.
_FOREIGN_CYRILLIC = set("іїєґўјљњџѓќѐѕґәғқңөұүһҳҷӣӯёқ".replace("ё", ""))


def foreign_cyrillic_stats(text: str):
    """(количество, доля) кириллических букв, отсутствующих в русском алфавите."""
    letters = [c for c in text.lower()
               if _CYRILLIC_RE.match(c) or c in _FOREIGN_CYRILLIC]
    if not letters:
        return 0, 0.0
    foreign = sum(1 for c in letters if c in _FOREIGN_CYRILLIC)
    return foreign, foreign / len(letters)


# Ниже этой длины текст считается коротким, и от него не требуется двух
# разных служебных слов: столько их набирается только в связном тексте,
# а не в одной реплике радиообмена.
_DISTINCT_FULL_WORDS = 15


def looks_like_russian(text: str, min_words: int = 4, min_ratio: float = 0.08,
                       min_distinct: int = 2) -> bool:
    """Дополняет cyrillic_ratio: транслитерация персидского в кириллицу даёт
    100% кириллических букв, но НЕ производит обычных русских служебных
    слов. Требуем несколько РАЗНЫХ совпадений, а не повторов одного и того
    же союза "и" — иначе транслитерация со случайным "и" между фразами
    проходит проверку. Слишком короткие фрагменты не блокируем — не на чем
    судить. Дополнительно отбраковывает сползание в соседний славянский
    язык (украинский/белорусский) по буквам, которых в русском алфавите
    нет — этот случай встречался на реальном прогоне и обе предыдущие
    проверки его пропускали. Это дешёвая эвристика на явный брак, а не
    полноценная оценка качества перевода — она не ловит смешанный «перевод
    отдельных слов + транслитерация остального»."""
    foreign_count, foreign_ratio = foreign_cyrillic_stats(text)
    if foreign_count >= 3 or foreign_ratio > 0.02:
        return False
    words = re.findall(r"[a-zа-яё]+", text.lower())
    words = [w for w in words if _CYRILLIC_RE.search(w)]
    if len(words) < min_words:
        return True
    matched = {w for w in words if w in _COMMON_RU_WORDS}
    hits = sum(1 for w in words if w in _COMMON_RU_WORDS)
    # Требование ДВУХ разных служебных слов рассчитано на длинный текст:
    # офлайн-конвейер переводит всю запись целиком, там их набирается
    # много. В потоковом режиме переводится одно окно на 8 секунд — восемь
    # слов радиофразеологии, — и одно служебное слово в нём совершенно
    # нормально. Проверено на живом прогоне: безупречный перевод «прошу
    # приоритета для 7-9, просто жду вашего разрешения» (100% кириллицы)
    # браковался из-за единственного «для», и в эфир вместо русского уходил
    # английский оригинал. На коротком тексте требуем одно совпадение:
    # транслитерация не даёт и его.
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
    перевод:» — модель на шаге само-проверки регулярно предваряет ими
    результат, и без этого такая строка попадала прямо в озвучку (реально
    наблюдалось: диктор произносил «ИСПРАВЛЕННЫЙ полный перевод»).
    Работает как запасной вариант к маркер-протоколу ###ИТОГ###, если
    модель маркер проигнорировала."""
    lines = text.splitlines()
    idx = 0
    while idx < len(lines) and (not lines[idx].strip() or _LABEL_LINE_RE.match(lines[idx].strip())):
        idx += 1
    # Если после отбрасывания ничего не осталось, значит это был не
    # заголовок, а весь ответ — возвращаем исходный текст.
    return "\n".join(lines[idx:]) if idx < len(lines) else text


def verify_with_llm(client: OpenAI, model: str, prompt_template: str,
                     format_kwargs: dict, current: list, label: str,
                     log: logging.Logger, validator=None) -> list:
    """Общая логика само-проверки: просит LLM подтвердить (OK) или вернуть
    исправленный текст без выдуманных деталей. При OK/пустом ответе/ошибке
    парсинга возвращает текущий вариант без изменений.

    `validator` (если задан) — функция, решающая, годится ли исправленный
    вариант. Проверка выполняется той же локальной моделью, что делала
    ошибки, поэтому её «исправление» может быть хуже исходного варианта;
    без валидатора хуже становится молча."""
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


def restore_gaps_with_llm(client: OpenAI, model: str, timeline: list,
                          lang_hint: str, log: logging.Logger,
                          context_blocks: int = 2, prev_context: str = ""):
    """Восстанавливает содержимое утраченных фрагментов ([[ПРОПУСК X.Xс]]).

    Это и есть заявленная суть метода: понять по соседним блокам, что было
    сказано там, где пропал сигнал, и вернуть содержание в расшифровку.
    Каждый пропуск обрабатывается ОТДЕЛЬНЫМ запросом с узким промптом —
    в общем промпте восстановления эта задача конкурировала с требованием
    сохранять маркеры и не выполнялась вовсе.

    Возвращает (новый таймлайн, сколько пропусков восстановлено)."""
    if not any(item["type"] == "lost" for item in timeline):
        return timeline, 0

    def context_text(items, fallback_prev=""):
        parts = [item_to_text(i) for i in items if i["type"] == "speech"]
        if parts:
            return "\n".join(parts)
        # Пропуск в самом начале окна: соседнего блока слева нет вовсе.
        # В потоковом режиме окна идут подряд, и текст ПРЕДЫДУЩЕГО окна —
        # единственный доступный контекст. Без него начальный пропуск
        # восстанавливать не из чего, и модель честно отказывается.
        return fallback_prev or "(ничего не распознано)"

    result = []
    filled = 0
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
                   temperature=0.4, log=log)
        text = " ".join(extract_after_marker(raw, GAP_FILL_MARKER).split())
        text = _MARKER_RE.sub("", text).strip().strip('"«»')

        refusal = (not text or text.upper().rstrip(".!") in ("НЕТ", "NO", "NONE")
                   or len(text.split()) < 2)
        if refusal:
            log.info("  ПРОПУСК %.1fс: восстановить не удалось, оставляю маркер", duration)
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
        # Модель часто «восстанавливает» пропуск, просто переписав соседний
        # блок. Это не восстановление содержания, а ровно тот же дубль, с
        # которым борется дедупликация, — только созданный нами самими.
        neighbours = [i["text"] for i in
                      timeline[max(0, idx - context_blocks): idx + 1 + context_blocks]
                      if i["type"] == "speech"]
        norm_text = normalize_for_compare(text)
        if any(difflib.SequenceMatcher(None, norm_text,
                                       normalize_for_compare(n)).ratio() >= 0.8
               for n in neighbours):
            log.warning("  ПРОПУСК %.1fс: ответ почти дословно повторяет соседний блок — "
                        "это не восстановление, оставляю маркер", duration)
            result.append(item)
            continue
        log.info("  ПРОПУСК %.1fс ВОССТАНОВЛЕН: %r", duration, text[:90])
        result.append({"type": "speech", "text": text, "restored_gap": True,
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
    """edge-tts иногда падает с NoAudioReceived на ровном месте (сервис
    Microsoft), поэтому пробуем несколько раз перед тем, как сдаться."""
    rate = f"{rate_percent:+d}%"
    last_exc = None
    for attempt in range(3):
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate)
            await comm.save(out_path)
            return
        except Exception as e:
            last_exc = e
            if log:
                log.warning("edge-tts не вернул аудио (попытка %d/3): %s", attempt + 1, e)
            await asyncio.sleep(1.5)
    raise last_exc


def decode_mp3_to_pcm(path: str, target_sr: int = TTS_SAMPLE_RATE) -> np.ndarray:
    """Декодирует mp3 в моно PCM int16 на фиксированной частоте дискретизации."""
    container = av.open(path)
    stream = container.streams.audio[0]
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=target_sr)
    chunks = []
    for frame in container.decode(stream):
        for rframe in resampler.resample(frame):
            chunks.append(rframe.to_ndarray().reshape(-1))
    for rframe in resampler.resample(None):
        chunks.append(rframe.to_ndarray().reshape(-1))
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks).astype(np.int16)


def decode_audio_to_pcm(path: str):
    """Декодирует ЛЮБОЙ аудиофайл в моно PCM int16 в ЕГО СОБСТВЕННОЙ частоте
    дискретизации. Возвращает (pcm, sample_rate). Нужно для анализа энергии
    в промежутках без распознанной речи (см. make_gap_classifier), где важны
    исходные тайминги, а не частота TTS."""
    container = av.open(path)
    stream = container.streams.audio[0]
    sample_rate = stream.rate
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono",
                                                  rate=sample_rate)
    chunks = []
    for frame in container.decode(stream):
        for rframe in resampler.resample(frame):
            chunks.append(rframe.to_ndarray().reshape(-1))
    for rframe in resampler.resample(None):
        chunks.append(rframe.to_ndarray().reshape(-1))
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.int16), sample_rate
    return np.concatenate(chunks).astype(np.int16), sample_rate


def make_silence(duration_s: float, target_sr: int = TTS_SAMPLE_RATE) -> np.ndarray:
    return np.zeros(max(0, int(round(duration_s * target_sr))), dtype=np.int16)


def encode_pcm_to_mp3(pcm: np.ndarray, sample_rate: int, out_path: str) -> None:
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
    """Синтезирует каждый блок речи по отдельности (обычный текст, без SSML —
    edge-tts экранирует и озвучивает SSML-теги буквально, поэтому реальные
    паузы вставляются как настоящая тишина между PCM-кусками, а не через
    <break>). Возвращает (итоговый PCM, суммарная длительность речи в сек).

    Блоки синтезируются ПАРАЛЛЕЛЬНО (до `jobs` одновременных запросов):
    edge-tts — сетевой сервис, время на блок почти целиком уходит на
    ожидание ответа, а не на счёт. Порядок сборки при этом строго
    сохраняется, потому что склейка идёт по заранее построенному плану, а
    не по порядку завершения задач. Это основной резерв скорости всего
    конвейера: при подгонке тайминга синтез выполняется дважды.

    `rate_percent` — либо одно число на всю дорожку, либо СПИСОК поправок
    по одной на речевой блок. Поблочный список нужен для точной подгонки
    ритма: одна общая поправка растягивает и без того длинные блоки и
    сжимает короткие, поэтому внутри ролика расхождение с оригиналом
    остаётся даже при нулевой суммарной ошибке. Возвращается ещё и
    длительность каждого блока — по ней считается поправка второго прохода."""
    # 1. План: что и в каком порядке склеивать. Синтез ещё не начат.
    plan = []           # ("silence", секунды) | ("speech", номер_блока)
    speech_jobs = []    # (номер_блока, текст)
    prev_was_speech = False
    for item in timeline:
        if item["type"] in ("pause", "lost"):
            # Невосстановленный пропуск озвучивается тишиной той же
            # длительности: содержание утрачено безвозвратно, но временнáя
            # структура передачи сохраняется.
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
        speech_jobs.append((block_no, text))
        plan.append(("speech", block_no))
        prev_was_speech = True

    # 2. Параллельный синтез с ограничением одновременных запросов —
    # без ограничения edge-tts на десятках блоков начинает отвечать
    # ошибками, и ретраи съедают весь выигрыш.
    semaphore = asyncio.Semaphore(max(1, jobs))

    def rate_for(block_no: int) -> int:
        if isinstance(rate_percent, (list, tuple)):
            return int(rate_percent[block_no]) if block_no < len(rate_percent) else 0
        return int(rate_percent)

    async def synth(block_no: int, text: str) -> np.ndarray:
        async with semaphore:
            rate = rate_for(block_no)
            tmp_path = os.path.join(tmp_dir, f"block_{rate:+d}_{block_no:03d}.mp3")
            await synth_block_to_file(text, voice, rate, tmp_path, log=log)
            return decode_mp3_to_pcm(tmp_path)

    rendered = await asyncio.gather(*(synth(n, t) for n, t in speech_jobs))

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
    """Единый детерминированный критерий «это действительно русский
    перевод, а не транслитерация/соседний славянский язык». Используется
    и при отборе попыток перевода, и при приёмке правок само-проверки —
    иначе проверка той же моделью могла молча заменить прошедший
    контроль перевод на не прошедший."""
    return cyrillic_ratio(text) >= 0.5 and looks_like_russian(text)


def build_arg_parser() -> argparse.ArgumentParser:
    """Параметры командной строки конвейера."""
    ap = argparse.ArgumentParser(
        description="AM-радио аудио -> Whisper -> Qwen (восстановление+перевод) -> Russian TTS")
    ap.add_argument("audio", help="путь к исходному аудиофайлу (wav/mp3/...)")
    ap.add_argument("-o", "--output", help="путь к выходному mp3 (по умолчанию <имя>_ru.mp3 рядом с входом)")
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b",
                    help="основная модель Ollama. qwen3.5:9b переводит заметно "
                    "точнее qwen2.5:7b (см. res.md, сравнительный замер)")
    ap.add_argument("--fallback-model", default="qwen2.5:7b",
                    help="резервная модель для перевода, если основная не проходит проверку "
                    "на транслитерацию за 3 попытки (пустая строка отключает резерв)")
    ap.add_argument("--voice", default="ru-RU-DmitryNeural")
    ap.add_argument("--pause-gap", type=float, default=2.5,
                    help="минимальная пауза, считающаяся паузой (сек)")
    ap.add_argument("--log-file", help="путь к логу (по умолчанию <имя>_pipeline.log рядом с выходом)")
    ap.add_argument("--keep-intermediate", action="store_true", default=True,
                    help="сохранять промежуточные файлы (включено по умолчанию)")
    ap.add_argument("--no-verify", action="store_true",
                    help="отключить само-проверку восстановления/перевода LLM на выдумки (2 доп. запроса к Ollama)")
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
                    help="включить штатные защиты Whisper от зацикливания: откат "
                    "по температуре, compression_ratio_threshold=2.4, "
                    "log_prob_threshold=-1.0. Замер repeat_origin.py: при сильных "
                    "замираниях убирают катастрофическое зацикливание (16 ложных "
                    "повторов -> 0) и улучшают WER; при умеренной деградации не "
                    "меняют ничего. Выключены по умолчанию — порог сжатия однажды "
                    "выбросил всю речь на ключевой записи")
    ap.add_argument("--no-gap-detect", action="store_true",
                    help="не отличать провалы сигнала от пауз диктора (тогда все "
                    "промежутки считаются паузами, как раньше)")
    ap.add_argument("--gap-margin", type=float, default=0.35,
                    help="доля пути от уровня ШУМА к уровню РЕЧИ, выше которой "
                    "промежуток без распознанной речи считается провалом "
                    "разборчивости, а не паузой. Прежний флаг --gap-energy-ratio "
                    "считал долю от СРЕДНЕЙ энергии записи и в шумной записи "
                    "объявлял пропуском почти каждую паузу")
    return ap


def transcribe_audio(args, log):
    """Этап 1: распознавание с пословными таймкодами и уверенностью.

    Возвращает (модель, сегменты, сведения о записи). Модель отдаётся
    наружу, потому что сбор N-best гипотез на этапе восстановления
    прогоняет её повторно."""
    log.info("[1/5] Загрузка Whisper %s (%s/%s)...", args.whisper_size, args.device, args.compute_type)
    model = WhisperModel(args.whisper_size, device=args.device, compute_type=args.compute_type)
    log.info("[1/5] Транскрибация...")
    # Штатные средства Whisper против зацикливания. Замер `repeat_origin.py`
    # показал, когда они нужны: при сильных замираниях (WER около 0.7) на
    # записи с провалами и повтором распознаватель выдал 16 ложных повторов
    # в среднем (до 48 на отдельном прогоне), а с включёнными защитами — ни
    # одного, и при этом WER оказался лучше (0.648 против 0.718), и recall
    # тоже (0.364 против 0.349). При умеренной деградации разницы нет
    # вообще: во всех прогонах без замираний числа совпали до третьего
    # знака. По умолчанию защиты ВЫКЛЮЧЕНЫ, потому что на ключевой записи
    # порог коэффициента сжатия однажды выбросил всю речь (см. index.md), и
    # включать их молча — значит менять все опубликованные числа разом.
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
    """Этап 2: разметка утраченного и код-уровневая дедупликация.

    Здесь решается, что именно сообщить языковой модели как потерянное:
    неразобранные слова, неуверенные блоки и утраченные фрагменты. Сюда же
    отнесена дедупликация — она работает до LLM и не зависит от неё."""
    log.info("[2/5] Построение таймлайна (паузы >= %.1fс)...", args.pause_gap)
    # Классификатор промежутков смотрит в сам звук и отличает настоящую
    # паузу диктора от провала разборчивости: если сигнал в промежутке был,
    # значит там потерян фрагмент передачи, и его должна восстанавливать LLM.
    gap_classifier = None if args.no_gap_detect else make_gap_classifier(
        args.audio, log, margin=args.gap_margin)
    timeline = build_timeline(segments_list, args.pause_gap,
                              conf_threshold=args.segment_conf,
                              word_conf_threshold=args.word_conf, log=log,
                              gap_classifier=gap_classifier)
    s, p = count_blocks(timeline)
    original_speech_count = s
    lost_fragments_detected = count_lost(timeline)
    unclear_words_detected = sum(t.get("unclear_words", 0) for t in timeline
                                 if t["type"] == "speech")
    low_confidence_count = sum(1 for t in timeline if t["type"] == "speech" and not t.get("filled", True))
    log.info("Таймлайн: %d элементов (речь: %d, пауз: %d, ПРОПУСКОВ: %d)",
             len(timeline), s, p, lost_fragments_detected)
    log.info("К восстановлению: неразобранных слов %d, неуверенных блоков %d, "
             "утраченных фрагментов %d (%.1fс)",
             unclear_words_detected, low_confidence_count, lost_fragments_detected,
             sum(t["duration"] for t in timeline if t["type"] == "lost"))

    total_pause_duration = sum(t["duration"] for t in timeline if t["type"] == "pause")
    total_audio_duration = getattr(info, "duration", None) or (
        segments_list[-1].end if segments_list else 0.0)
    target_speech_duration = max(0.0, total_audio_duration - total_pause_duration)
    log.info("Длительность аудио: %.1fс, пауз: %.1fс, целевая длительность речи: %.1fс",
             total_audio_duration, total_pause_duration, target_speech_duration)

    if args.keep_intermediate:
        with open(os.path.join(work_dir, f"{stem}_timeline.json"), "w", encoding="utf-8") as f:
            json.dump(timeline, f, ensure_ascii=False, indent=1)

    # Код-уровневая дедупликация СРАЗУ на сыром таймлайне, до LLM — это
    # основной механизм устранения AM-дублей (надёжное формальное сходство
    # текста), а не только страховка после LLM, как раньше. Уменьшает
    # объём и когнитивную нагрузку промпта восстановления: LLM больше не
    # обязана сама находить дубликаты с нуля, только досматривать то, что
    # код мог пропустить (например, из-за сильно разного написания).
    # Схлопывание повторов ВНУТРИ блоков — до межблочной дедупликации:
    # зацикливание, уместившееся в один сегмент Whisper, иначе не видит
    # никто. На реальном эфире это единственная защита от 17-секундного
    # блока, целиком состоящего из дважды повторённой фразы.
    timeline, internal_repeats_collapsed = collapse_repeats_in_timeline(timeline, log)
    if internal_repeats_collapsed:
        log.info("Схлопнуто повторов внутри блоков: %d", internal_repeats_collapsed)

    pre_deduped = merge_duplicates(timeline)
    s_pre, p_pre = count_blocks(pre_deduped)
    log.info("Код-уровневая дедупликация ДО LLM: речь %d -> %d, пауз %d -> %d",
             s, s_pre, p, p_pre)
    return dict(
        pre_deduped=pre_deduped, s_pre=s_pre,
        original_speech_count=original_speech_count,
        lost_fragments_detected=lost_fragments_detected,
        unclear_words_detected=unclear_words_detected,
        low_confidence_count=low_confidence_count,
        internal_repeats_collapsed=internal_repeats_collapsed,
        total_audio_duration=total_audio_duration,
        target_speech_duration=target_speech_duration,
    )


def restore_content(args, model, info, marks: dict, stem, work_dir, log) -> dict:
    """Этап 3: восстановление содержания языковой моделью.

    Общий проход (заполнение [...], исправление искажений), отдельный
    запрос на каждый [[ПРОПУСК]] и само-проверка на выдумки. Счётчики
    восстановленного пересчитываются в самом конце, после всех проходов."""
    pre_deduped = marks["pre_deduped"]
    lost_fragments_detected = marks["lost_fragments_detected"]
    unclear_words_detected = marks["unclear_words_detected"]

    client = OpenAI(base_url=args.ollama_url + "/v1", api_key="ollama")

    log.info("[3/5] Восстановление текста через %s...", args.ollama_model)
    nbest_variants = {}
    if args.nbest > 1:
        log.info("[2b/5] Сбор альтернативных гипотез распознавания (N=%d)...", args.nbest)
        nbest_variants = collect_nbest(
            model, args.audio, pre_deduped, args.nbest, args.pause_gap,
            args.segment_conf, args.word_conf, log)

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
    restore_raw = chat(
        client, args.ollama_model, system="",
        user=RESTORE_PROMPT.format(lang_hint=lang_hint, timeline_text="\n".join(blocks)),
        temperature=0.6, log=log)
    log.info("Сырой ответ восстановления:\n%s", restore_raw)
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
    # Главный показатель заявленной функции метода: сколько утраченных
    # фрагментов LLM смогла восстановить по контексту, а сколько осталось
    # честно помеченными как невосстановимые.
    lost_remaining = count_lost(restored)
    lost_filled = max(0, lost_fragments_detected - lost_remaining)
    unclear_remaining = timeline_to_text(restored).count("[...]")
    unclear_filled = max(0, unclear_words_detected - unclear_remaining)
    log.info("После восстановления: речь %d, пауз %d", s, p)

    # --- Шаг 3a: восстановление содержимого утраченных фрагментов ---
    # Отдельный проход по каждому [[ПРОПУСК]]: узкая задача решается
    # локальной моделью заметно лучше, чем та же задача внутри общего
    # промпта восстановления.
    if not args.no_gap_fill and lost_remaining:
        log.info("[3a/5] Восстановление содержимого пропусков (%d шт., %.1fс)...",
                 lost_remaining, sum(t["duration"] for t in restored if t["type"] == "lost"))
        restored, lost_filled = restore_gaps_with_llm(
            client, args.ollama_model, restored, lang_hint, log)
        lost_remaining = count_lost(restored)
        restored_speech_count = count_blocks(restored)[0]

    if not args.no_verify:
        log.info("[3b/5] Само-проверка восстановления на выдумки...")
        restored = verify_with_llm(
            client, args.ollama_model, VERIFY_RESTORE_PROMPT,
            {"original_text": timeline_to_text(pre_deduped), "restored_text": timeline_to_text(restored)},
            restored, "restore", log)
        restored, removed2 = apply_pause_filter(restored, original_pause_durations, log,
                                                allowed_lost=original_lost_durations)
        invented_pauses_removed += removed2
        restored_speech_count = count_blocks(restored)[0]

    # Пересчёт ПОСЛЕ всех этапов восстановления, включая само-проверку.
    # Раньше счётчики фиксировались сразу после общего прохода, и отчёт
    # завышал результат: на реальной записи проверка вернула [...] на место
    # уже подставленного слова, а в отчёте по-прежнему стояло «восстановлено
    # 3 из 3».
    lost_remaining = count_lost(restored)
    lost_filled = max(0, lost_fragments_detected - lost_remaining)
    unclear_remaining = timeline_to_text(restored).count("[...]")
    unclear_filled = max(0, unclear_words_detected - unclear_remaining)
    log.info("ВОССТАНОВЛЕНО: слов %d из %d, утраченных фрагментов %d из %d "
             "(осталось невосстановимыми: %d)",
             unclear_filled, unclear_words_detected,
             lost_filled, lost_fragments_detected, lost_remaining)

    if args.keep_intermediate:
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
    """Этап 4: перевод на русский под детерминированным контролем.

    До трёх попыток основной моделью, затем резервная; каждая попытка
    проверяется на транслитерацию и сползание в соседний славянский язык.
    `invented_pauses_removed` — счётчик выдуманных пауз, накопленный на
    предыдущем этапе; здесь он продолжается."""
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
            translate_raw = chat(
                client, model,
                system="Ответ должен быть на русском языке, без китайских символов.",
                user=TRANSLATE_PROMPT.format(blocks_text=blocks_text),
                temperature=0.2, log=log)
            log.info("Сырой ответ перевода (%s, попытка %d/%d):\n%s",
                     model, attempt + 1, max_attempts, translate_raw)
            translate_raw = extract_after_marker(translate_raw, TRANSLATE_MARKER)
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
            # Первая же неудача — верный признак, что дело кончится резервной
            # моделью. Начинаем грузить её в фоне прямо сейчас: холодный
            # старт llama3.2:3b занимал 42с и целиком ложился на первый
            # запрос к ней, хотя мог совместиться с оставшимися попытками.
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
            validator=translation_quality_ok if translation_passed_check else None)
        translated, removed = apply_pause_filter(translated, restored_pause_durations, log,
                                                 allowed_lost=restored_lost_durations)
        invented_pauses_removed += removed

    if args.keep_intermediate:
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
    # Невосстановленные пропуски дойдут до синтеза как цифровая тишина той
    # же длительности (см. render_timeline), поэтому речью их заполнять не
    # надо — иначе речь растягивается на интервал, который она занимать не
    # должна, а итоговый файл выходит длиннее оригинала ровно на сумму
    # этих пропусков. Целевая длительность речи известна точно только
    # здесь: какие пропуски LLM восстановила, а какие остались, до этого
    # места ещё не решено.
    unrestored_lost_duration = sum(t["duration"] for t in translated
                                   if t["type"] == "lost")
    if unrestored_lost_duration:
        target_speech_duration = max(0.0, target_speech_duration - unrestored_lost_duration)
        log.info("Невосстановленных пропусков на %.1fс — они озвучиваются тишиной, "
                 "целевая длительность речи уменьшена до %.1fс",
                 unrestored_lost_duration, target_speech_duration)

    # Поблочные цели: длительность каждого речевого блока в ОРИГИНАЛЕ.
    # Одна общая поправка скорости выравнивает суммарную длительность, но
    # внутри ролика ритм плывёт — длинные блоки растягиваются, короткие
    # сжимаются. Поблочная подгонка это чинит, но требует знать, какому
    # исходному блоку соответствует какой переведённый, а LLM блоки
    # произвольно объединяет и разбивает. Отображение принимается только
    # тогда, когда их число СОВПАЛО: тогда соответствие по порядку
    # однозначно. Иначе честно откатываемся на общую поправку.
    original_block_targets = [round(t["end"] - t["start"], 2)
                              for t in pre_deduped
                              if t["type"] == "speech" and "start" in t and "end" in t]
    translated_speech = [t for t in translated if t["type"] == "speech" and t["text"].strip()]
    # Отображение считается ВСЕГДА, даже когда поблочная подгонка выключена:
    # иначе не с чем сравнивать — поблочная ошибка ритма нужна и для режима
    # с одной общей поправкой, иначе выигрыш нечем измерить.
    per_block_targets = None
    if original_block_targets and len(original_block_targets) == len(translated_speech):
        per_block_targets = original_block_targets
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
            # Поправка упёрлась в потолок: уложиться в длительность оригинала
            # уже невозможно. Молча оставлять заметную ошибку тайминга нельзя,
            # иначе она выглядит как дефект подгонки, а не как предел метода.
            # Типичный случай — китайский оригинал: русский перевод длиннее
            # настолько, что даже +40% скорости не хватает.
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
                # модель девяти миллиардов не выполняет — возвращает текст
                # без изменений. Та же задача, разложенная по строкам с
                # конкретным числом слов на каждую, выполнима.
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
                raw_short = chat(client, args.ollama_model, system="",
                                 user=SHORTEN_PROMPT.format(lines=chr(10).join(numbered)),
                                 temperature=0.2, log=log)
                candidate = strip_pause_markers(parse_llm_timeline(clean_response(
                    strip_label_preamble(extract_after_marker(raw_short, SHORTEN_MARKER)))), log)
                candidate, _ = apply_pause_filter(candidate, restored_pause_durations, log,
                                                  allowed_lost=restored_lost_durations)
                log.info("Сырой ответ сокращения:\n%s", raw_short)
                cand_text = timeline_to_text(candidate)
                # Приёмка по БЛОКАМ, а не по словам: терять слова — это и
                # есть цель сокращения, а вот потеря целых блоков означает
                # выброшенное содержание. Прежняя проверка по доле слов
                # браковала вполне годные сокращения.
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
                # Цели блоков нормируются на общую целевую длительность.
                # Без этого поблочная подгонка чинила ритм, но ломала
                # суммарную длительность: сумма исходных интервалов блоков
                # не равна целевой длительности речи (из неё вычтены паузы и
                # невосстановленные пропуски), и ошибка ролика вырастала с
                # 0.5 до 12 %. После нормировки относительный рисунок ритма
                # сохраняется, а сумма сходится по построению.
                targets_sum = sum(per_block_targets)
                scale = (target_speech_duration / targets_sum) if targets_sum > 0 else 1.0
                per_block_targets = [round(t * scale, 3) for t in per_block_targets]
                log.info("Поблочные цели нормированы на общую длительность "
                         "(коэффициент %.3f)", scale)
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
                # Средняя по блокам ошибка — та величина, ради которой
                # поблочная подгонка и делается: суммарная длительность
                # может сойтись и при полностью разъехавшемся ритме.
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

    `run` — объединённые результаты всех этапов; более поздний этап
    перекрывает значения более раннего (так уточнённая на этапе синтеза
    целевая длительность заменяет исходную)."""
    total_audio_duration = run["total_audio_duration"]
    original_speech_count = run["original_speech_count"]
    low_confidence_count = run["low_confidence_count"]
    internal_repeats_collapsed = run["internal_repeats_collapsed"]
    nbest_variants = run["nbest_variants"]
    unclear_words_detected = run["unclear_words_detected"]
    unclear_filled = run["unclear_filled"]
    lost_fragments_detected = run["lost_fragments_detected"]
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
                        if target_speech_duration > 0 else None)
    report = {
        "input_audio": args.audio,
        "output_audio": output,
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
        "lost_fragments_restored_by_llm": lost_filled,
        "lost_fragments_unrecoverable": lost_remaining,
        # Имя поля раньше было "pre_dedup_speech_blocks", хотя s_pre
        # считается ПОСЛЕ код-уровневой дедупликации: при чтении отчётов
        # это стабильно понималось наоборот.
        "speech_blocks_after_code_dedup": s_pre,
        "duplicate_blocks_merged_pre_llm": original_speech_count - s_pre,
        "restored_speech_blocks": restored_speech_count,
        # Разность числа блоков может уйти в МИНУС: LLM иногда разбивает
        # один блок на несколько, и тогда «объединено дублей: -1» — это не
        # отрицательное число дублей, а обратное событие. В таблице
        # результатов такая клетка выглядит ошибкой отчёта, поэтому оба
        # события считаются по отдельности и каждое неотрицательно.
        "duplicate_blocks_merged_total": max(
            0, original_speech_count - restored_speech_count),
        "llm_split_speech_blocks": max(
            0, restored_speech_count - original_speech_count),
        "invented_pauses_removed": invented_pauses_removed,
        "translation_attempts_used": translation_attempts_used,
        "translation_passed_language_check": translation_passed_check,
        "translation_model_used": translation_model_used,
        "target_speech_duration_s": round(target_speech_duration, 1),
        "final_speech_duration_s": round(speech_duration, 1),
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

    # Низкая уверенность определения языка — верный признак того, что
    # Whisper распознавал не речь, а шум, и выдал галлюцинацию. Молча
    # удалять такой блок нельзя (можно потерять настоящую речь), но
    # пользователь обязан об этом знать.
    if info.language_probability < args.min_language_prob:
        log.warning("ВНИМАНИЕ: язык определён с низкой уверенностью "
                    "(%s, %.2f при пороге %.2f). Обычно это значит, что в записи "
                    "нет разборчивой речи, а расшифровка — галлюцинация "
                    "распознавателя. Результат стоит проверить вручную.",
                    info.language, info.language_probability, args.min_language_prob)

    log.info("Готово! Аудио сохранено: %s", output)
    log.info("Всего заняло %.1f сек", elapsed)

    # Явное предупреждение в самом конце вывода, а не только строкой
    # WARNING где-то в середине лога: провалившая контроль качества
    # озвучка внешне неотличима от нормальной, и без этого пользователь
    # узнавал о браке, только прослушав результат.
    if not translation_passed_check:
        log.warning("ВНИМАНИЕ: перевод НЕ прошёл автоматический контроль качества "
                    "(транслитерация вместо перевода или не русский язык). "
                    "Озвучка сделана по тексту, который стоит проверить вручную: %s",
                    os.path.join(work_dir, f"{stem}_translated.txt"))
    return report


def main():
    """Конвейер целиком: пять этапов по порядку, каждый — отдельная функция."""
    args = build_arg_parser().parse_args()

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

    # Прогрев Ollama в фоне: первый запрос к модели включает её загрузку в
    # память (для 7B — единицы-десятки секунд). Whisper в это время всё
    # равно грузится и считает на GPU, так что ожидание совмещается и
    # холодный старт LLM перестаёт добавляться к общему времени прогона.
    warmup_thread = None
    if not args.no_warmup:
        warmup_thread = threading.Thread(
            target=warm_up_ollama,
            args=(args.ollama_url, args.ollama_model, log),
            daemon=True)
        warmup_thread.start()

    model, segments_list, info = transcribe_audio(args, log)
    marks = mark_losses(args, segments_list, info, stem, work_dir, log)
    restoration = restore_content(args, model, info, marks, stem, work_dir, log)
    translation = translate_to_russian(
        args, restoration["client"], restoration["restored"],
        restoration["invented_pauses_removed"], stem, work_dir, log)
    synthesis = synthesize_speech(
        args, restoration["client"], translation["translated"],
        marks["pre_deduped"], marks["target_speech_duration"],
        translation["restored_pause_durations"], translation["restored_lost_durations"],
        output, stem, work_dir, log)

    run = {**marks, **restoration, **translation, **synthesis}
    finish_run(args, output, stem, work_dir, t0, info, segments_list, run, log)


if __name__ == "__main__":
    main()