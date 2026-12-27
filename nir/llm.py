"""Запросы к Ollama и проверка ответов языковой модели."""


import json
import logging
import re
import time
import urllib.error
import urllib.request

from .prompts import VERIFY_MARKER
from .timeline import merge_duplicates, parse_llm_timeline, timeline_to_text
from .timeline_protocol import parse_structured_timeline, structured_prompt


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
