"""
Конвейер: шумное аудио (AM-радио) -> Whisper -> Qwen/Ollama -> Russian TTS.

Шаги:
  1. Распознавание речи (faster-whisper) с таймингами и word-level уверенностью
  2. Построение таймлайна: блоки речи + паузы между ними
  3. Восстановление текста через LLM (Qwen через Ollama):
     - исправление ошибок распознавания
     - объединение дубликатов (артефакт AM-шума)
     - заполнение [...] по контексту
     - попытка восстановить содержимое длинных пауз
  4. Перевод на русский с сохранением маркеров пауз
  5. Озвучка через edge-tts (SSML <break>) с сохранением ритма оригинала

Запуск:
  python pipeline.py path/to/audio.wav [-o out.mp3] [--device cuda] ...
"""

import argparse
import asyncio
import difflib
import json
import logging
import os
import re
import sys
import time

import edge_tts
from faster_whisper import WhisperModel
from openai import OpenAI

PAUSE_RE = re.compile(
    r"\[\[\s*ПАУЗА\s*([0-9]+(?:[.,][0-9]+)?)\s*[сs]\s*\]\]",
    re.IGNORECASE,
)

RESTORE_PROMPT = """Тебе дан результат распознавания речи из аудиозаписи (AM-радио, очень шумная, сигнал часто пропадает и зацикливается).
{lang_hint}
Результат разбит на блоки с таймкодами. Между блоками речи могут быть паузы.

Формат входных данных:
- Блоки речи: БЛОК N: [start-endс] текст (уверенно / нужно восстановить)
- Паузы: БЛОК N: [[ПАУЗА X.Xс]]
- Маркер [...] внутри текста = слово не распознано с уверенностью

КРИТИЧЕСКАЯ ПРОБЛЕМА: при плохом AM-сигнале одно и то же предложение может быть распознано несколько раз подряд (артефакт шума, а НЕ повтор спикера). Например, 4 блока с почти идентичным текстом — это один реальный блок.

РЕАЛЬНОСТЬ СИТУАЦИИ и ПОШАГОВЫЙ АЛГОРИТМ:
ШАГ 1 — Найди группы дубликатов: сравни каждый блок со ВСЕМИ последующими (включая разделённые паузами). Если два блока содержат одну и ту же мысль (одинаковые ключевые слова, похожая структура, возможны мелкие вариации) — это дубликат шума, а не повтор спикера.
  Пример: "hello world today" + "hello world to-day" + "hallo world today" = ОДНА фраза, не три.
ШАГ 2 — Объедини каждую группу в один блок: возьми лучшую версию (самую полную и осмысленную). Паузы МЕЖДУ дубликатами УДАЛИ.
ШАГ 3 — Исправь ошибки распознавания и заполни [...] по контексту (если контекста мало — оставь [...]).
ШАГ 4 — Паузы МЕЖДУ РАЗНЫХ по смыслу блоков: если пауза >2с — подумай, что мог сказать спикер. Если контекст позволяет — вставь восстановленный текст ДО паузы. Если нет — оставь паузу как есть.
ШАГ 5 — НЕ выдумывай содержание, которого нет в тексте или которое не следует из контекста.

ФОРМАТ ОТВЕТА — СТРОГО:
- Каждый блок текста с НОВОЙ СТРОКИ.
- Каждая пауза — отдельной строкой вида [[ПАУЗА X.Xс]].
- Только строки с текстом или маркерами пауз. БЕЗ шагов, заголовков, комментариев, ---, нумерации.
- Маркеры [[ПАУЗА X.Xс]] между разных блоков — без изменений.

Входные данные:
{timeline_text}"""

TRANSLATE_PROMPT = """Переведи следующий текст на русский язык.
Текст содержит маркеры пауз вида [[ПАУЗА X.Xс]] — они обозначают молчание длительностью X.X секунд.

ПРАВИЛА:
1. Пиши СТРОГО НА РУССКОМ ЯЗЫКЕ, КИРИЛЛИЦЕЙ. Это перевод, НЕ транслитерация.
   Пример: «اقتصاد و انرژی» (персидский) -> «экономика и энергия» (русский).
2. Переводи блоки текста, сохраняя стиль и смысл оригинала.
3. ВСЕ маркеры [[ПАУЗА X.Xс]] должны остаться БЕЗ ИЗМЕНЕНИЙ на своих местах.
4. Маркеры [...] означают неразборчивые фрагменты — переведи как «[неразборчиво]».
5. Возвращай ТОЛЬКО перевод: каждый блок текста с новой строки, каждая пауза — отдельной строкой. Никаких заголовков, комментариев и разделителей.

Текст для перевода:
{blocks_text}"""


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
                   word_conf_threshold: float, log: logging.Logger) -> list:
    timeline = []
    prev_end = 0.0
    for idx, seg in enumerate(segments):
        gap = seg.start - prev_end
        if gap >= pause_gap:
            timeline.append({"type": "pause", "duration": round(gap, 1), "between": idx - 1})
            log.info("  ПАУЗА %.1fс (между сегм. %d и %d)", gap, idx - 1, idx)

        seg_avg_log_prob = getattr(seg, "avg_log_prob", None)
        if seg_avg_log_prob is not None and seg_avg_log_prob < conf_threshold:
            timeline.append({
                "type": "speech", "index": idx, "text": "[...]",
                "confidence": round(seg_avg_log_prob, 3),
                "start": round(seg.start, 1), "end": round(seg.end, 1),
                "filled": True,
            })
            log.info("  Сегмент #%d: [%.1f-%.1f] <неуверенный блок> (logprob=%.3f)",
                     idx, seg.start, seg.end, seg_avg_log_prob)
        else:
            confident_words = []
            dropped = 0
            for word in seg.words or []:
                clean = word.word.strip()
                if not clean:
                    continue
                wp = getattr(word, "probability", None)
                if wp is None:
                    wp = getattr(word, "average_logprob", -10)
                if wp is not None and wp < word_conf_threshold:
                    dropped += 1
                    confident_words.append("[...] ")
                else:
                    confident_words.append(clean + " ")
            seg_text = "".join(confident_words).strip()
            needs_fill = dropped > 0 or "[...]" in seg_text
            timeline.append({
                "type": "speech", "index": idx, "text": seg_text,
                "confidence": round(seg_avg_log_prob, 3) if seg_avg_log_prob else None,
                "start": round(seg.start, 1), "end": round(seg.end, 1),
                "filled": not needs_fill,
            })
            marker = "OK" if not needs_fill else "FIX"
            preview = seg_text[:60] + "..." if len(seg_text) > 60 else seg_text
            log.info("  [%s] Сегмент #%d: [%.1f-%.1f] \"%s\" (conf=%s)",
                     marker, idx, seg.start, seg.end, preview, seg_avg_log_prob)
        prev_end = seg.end
    return timeline


def parse_llm_timeline(raw: str) -> list:
    """Разбирает ответ LLM: блоки речи и маркеры [[ПАУЗА X.Xс]],
    независимо от того, что LLM вернула всё в одну строку или построчно."""
    timeline = []
    pos = 0
    for m in PAUSE_RE.finditer(raw):
        before = " ".join(raw[pos:m.start()].split())
        if before:
            timeline.append({"type": "speech", "text": before})
        timeline.append({"type": "pause", "duration": float(m.group(1).replace(",", "."))})
        pos = m.end()
    tail = " ".join(raw[pos:].split())
    if tail:
        timeline.append({"type": "speech", "text": tail})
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
    """Защитная дедепликация: объединяет соседние похожие блоки речи
    (возможно, разделённые паузами), удаляя паузы между дубликатами."""
    result = []
    i, n = 0, len(timeline)
    while i < n:
        item = timeline[i]
        if item["type"] != "speech":
            result.append(item)
            i += 1
            continue
        best = item["text"]
        pending_pauses = []
        j = i + 1
        while j < n:
            nxt = timeline[j]
            if nxt["type"] == "pause":
                pending_pauses.append(nxt)
                j += 1
                continue
            if (nxt["type"] == "speech" and len(nxt["text"]) >= min_len
                    and len(best) >= min_len):
                ratio = difflib.SequenceMatcher(
                    None, best.lower(), nxt["text"].lower()).ratio()
                if ratio >= threshold:
                    if len(nxt["text"]) > len(best):
                        best = nxt["text"]
                    pending_pauses = []  # паузы между дубликатами удаляем
                    j += 1
                    continue
            for p in pending_pauses:
                result.append(p)
            break
        result.append({"type": "speech", "text": best})
        i = j
    return result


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


def chat(client: OpenAI, model: str, system: str, user: str,
         temperature: float, log: logging.Logger) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                extra_body={"options": {"think": False}},
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return content
            log.warning("Пустой ответ от LLM (попытка %d/3)", attempt + 1)
            time.sleep(2)
        except Exception as e:
            log.error("Ошибка обращения к Ollama (попытка %d/3): %s", attempt + 1, e)
            time.sleep(2)
    return ""


def build_ssml(timeline: list) -> str:
    parts = []
    for item in timeline:
        if item["type"] == "pause":
            ms = max(250, int(item["duration"] * 1000))
            parts.append(f'<break time="{ms}ms"/>')
        else:
            t = (item["text"].replace("&", "&amp;")
                            .replace("<", "&lt;")
                            .replace(">", "&gt;"))
            parts.append(t)
    return "<speak>" + " ".join(parts) + "</speak>"


def count_blocks(timeline: list):
    s = sum(1 for t in timeline if t["type"] == "speech")
    p = sum(1 for t in timeline if t["type"] == "pause")
    return s, p


async def synthesize(ssml: str, voice: str, out_path: str) -> None:
    comm = edge_tts.Communicate(ssml, voice)
    await comm.save(out_path)


def main():
    ap = argparse.ArgumentParser(
        description="AM-радио аудио -> Whisper -> Qwen (восстановление+перевод) -> Russian TTS")
    ap.add_argument("audio", help="путь к исходному аудиофайлу (wav/mp3/...)")
    ap.add_argument("-o", "--output", help="путь к выходному mp3 (по умолчанию <имя>_ru.mp3 рядом с входом)")
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen2.5:7b")
    ap.add_argument("--voice", default="ru-RU-DmitryNeural")
    ap.add_argument("--pause-gap", type=float, default=2.5,
                    help="минимальная пауза, считающаяся паузой (сек)")
    ap.add_argument("--log-file", help="путь к логу (по умолчанию <имя>_pipeline.log рядом с выходом)")
    ap.add_argument("--keep-intermediate", action="store_true", default=True,
                    help="сохранять промежуточные файлы (включено по умолчанию)")
    args = ap.parse_args()

    if not os.path.isfile(args.audio):
        sys.exit(f"Файл не найден: {args.audio}")

    stem = os.path.splitext(os.path.basename(args.audio))[0]
    out_dir = os.path.dirname(os.path.abspath(args.output or "")) or os.path.dirname(os.path.abspath(args.audio))
    output = args.output or os.path.join(os.path.dirname(os.path.abspath(args.audio)), f"{stem}_ru.mp3")
    log_file = args.log_file or os.path.join(os.path.dirname(output) or ".", f"{stem}_pipeline.log")
    work_dir = os.path.dirname(output)

    log = setup_logging(log_file)
    log.info("=== Конвейер запущен ===")
    log.info("Вход: %s", args.audio)
    log.info("Выход: %s", output)
    log.info("Лог: %s", log_file)

    t0 = time.time()

    # --- Шаг 1: Whisper ---
    log.info("[1/5] Загрузка Whisper %s (%s/%s)...", args.whisper_size, args.device, args.compute_type)
    model = WhisperModel(args.whisper_size, device=args.device, compute_type=args.compute_type)
    log.info("[1/5] Транскрибация...")
    segments, info = model.transcribe(
        args.audio,
        condition_on_previous_text=False,
        temperature=0.0,
        vad_filter=True,
        word_timestamps=True,
    )
    segments_list = list(segments)
    log.info("Язык: %s (%.2f), сегментов: %d", info.language, info.language_probability, len(segments_list))

    # --- Шаг 2: Таймлайн ---
    log.info("[2/5] Построение таймлайна (паузы >= %.1fс)...", args.pause_gap)
    timeline = build_timeline(segments_list, args.pause_gap,
                              conf_threshold=-1.2, word_conf_threshold=-1.0, log=log)
    s, p = count_blocks(timeline)
    log.info("Таймлайн: %d элементов (речь: %d, пауз: %d)", len(timeline), s, p)

    if args.keep_intermediate:
        with open(os.path.join(work_dir, f"{stem}_timeline.json"), "w", encoding="utf-8") as f:
            json.dump(timeline, f, ensure_ascii=False, indent=1)

    client = OpenAI(base_url=args.ollama_url + "/v1", api_key="ollama")

    # --- Шаг 3: Восстановление через LLM ---
    log.info("[3/5] Восстановление текста через %s...", args.ollama_model)
    blocks = []
    for n, item in enumerate(timeline):
        if item["type"] == "pause":
            blocks.append(f"БЛОК {n}: [[ПАУЗА {item['duration']}с]]")
        else:
            filled = "(уверенно)" if item.get("filled") else "(нужно восстановить)"
            blocks.append(f"БЛОК {n}: [{item['start']}с-{item['end']}с] {item['text']} {filled}")
    lang_hint = f"Язык оригинала: {info.language}." if info.language else ""
    restore_raw = chat(
        client, args.ollama_model, system="",
        user=RESTORE_PROMPT.format(lang_hint=lang_hint, timeline_text="\n".join(blocks)),
        temperature=0.6, log=log)
    log.info("Сырой ответ восстановления:\n%s", restore_raw)
    restored = merge_duplicates(parse_llm_timeline(clean_response(restore_raw)))
    if not restored:
        log.warning("Восстановление вернуло пусто — использую таймлайн как есть.")
        restored = [dict(t) for t in timeline]
    s, p = count_blocks(restored)
    log.info("После восстановления: речь %d, пауз %d", s, p)

    if args.keep_intermediate:
        with open(os.path.join(work_dir, f"{stem}_restored.txt"), "w", encoding="utf-8") as f:
            for item in restored:
                f.write(f"[[ПАУЗА {item['duration']}с]]\n" if item["type"] == "pause"
                        else f"{item['text']}\n")

    # --- Шаг 4: Перевод ---
    log.info("[4/5] Перевод на русский через %s...", args.ollama_model)
    blocks_text = "\n".join(
        f"[[ПАУЗА {item['duration']}с]]" if item["type"] == "pause" else item["text"]
        for item in restored)
    translate_raw = chat(
        client, args.ollama_model,
        system="Ответ должен быть на русском языке, без китайских символов.",
        user=TRANSLATE_PROMPT.format(blocks_text=blocks_text),
        temperature=0.2, log=log)
    log.info("Сырой ответ перевода:\n%s", translate_raw)
    translated = strip_pause_markers(parse_llm_timeline(clean_response(translate_raw)), log)
    if not translated:
        log.warning("Перевод вернул пусто — использую восстановленный текст.")
        translated = [dict(t) for t in restored]
    s, p = count_blocks(translated)
    log.info("После перевода: речь %d, пауз %d", s, p)

    if args.keep_intermediate:
        with open(os.path.join(work_dir, f"{stem}_translated.txt"), "w", encoding="utf-8") as f:
            for item in translated:
                f.write(f"[[ПАУЗА {item['duration']}с]]\n" if item["type"] == "pause"
                        else f"{item['text']}\n")

    # --- Шаг 5: SSML + TTS ---
    log.info("[5/5] Сборка SSML и озвучка (%s)...", args.voice)
    ssml = build_ssml(translated)
    log.info("SSML:\n%s", ssml)
    if args.keep_intermediate:
        with open(os.path.join(work_dir, f"{stem}_ssml.xml"), "w", encoding="utf-8") as f:
            f.write(ssml)

    asyncio.run(synthesize(ssml, args.voice, output))
    log.info("Готово! Аудио сохранено: %s", output)
    log.info("Всего заняло %.1f сек", time.time() - t0)


if __name__ == "__main__":
    main()