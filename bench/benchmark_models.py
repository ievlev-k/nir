"""
Стенд для сравнения локальных LLM на реальных задачах конвейера.

Зачем отдельный файл: выбор модели оказался самым влиятельным решением во
всём проекте (см. `model_benchmarks.md`), и решать его «на глаз» нельзя.
Стенд гоняет модели через ТЕ ЖЕ промпты и ТЕ ЖЕ детерминированные проверки,
что применяет `pipeline.py`, и дописывает результат в общий журнал, чтобы
замеры разных дней можно было сравнивать между собой.

Задачи стенда соответствуют шагам конвейера:
  translate_fa_ru   — перевод персидского (исторически самый сложный случай)
  translate_en_ru   — перевод английского радиообмена
  restore_gap       — восстановление утраченного фрагмента по контексту
  restore_words     — заполнение неразобранных слов [...]
  format_protocol   — соблюдение маркер-протокола ответа

Запуск:
  python benchmark_models.py                      # все установленные модели
  python benchmark_models.py -m gemma3:12b        # конкретные модели
  python benchmark_models.py --report-only        # только пересобрать отчёт
"""

import argparse
import datetime
import io
import json
import os
import sys
import time
import urllib.request

# Стенд лежит в bench/, а пакет nir/ — рядом с ним, поэтому корень проекта
# добавляется в sys.path: так скрипт запускается и как `python bench/имя.py`,
# и как `python -m bench.имя`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nir.pipeline import (GAP_FILL_MARKER, GAP_FILL_PROMPT, RESTORE_MARKER,
                      RESTORE_PROMPT, TRANSLATE_MARKER, TRANSLATE_PROMPT,
                      clean_response, cyrillic_ratio, extract_after_marker,
                      foreign_cyrillic_stats, looks_like_russian,
                      normalize_for_compare, ollama_chat, parse_llm_timeline,
                      strip_label_preamble)


# Пути по умолчанию считаются от КОРНЯ проекта, а не от текущего каталога:
# стенд лежит в bench/, а данные и отчёты — в data/ и reports/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS_JSON = os.path.join(ROOT, "reports", "model_benchmarks.json")
RESULTS_MD = os.path.join(ROOT, "reports", "model_benchmarks.md")
OLLAMA_URL = "http://localhost:11434"

# Реальный вход с прогона test.wav — персидский AM-эфир после дедупликации.
FA_TEXT = """که میگن این ها ترسیدن از اقتصاد و انرژیشون
این ترسید نیست
ترسید که نیترسه و حکومتی که برای انرژیش نیترسه"""

EN_TEXT = """Tower, this is flight two one four, requesting descent clearance.
Surface wind is two zero zero degrees at seven knots, gusting fifteen.
Runway two seven is clear, you are cleared to land."""

GAP_BEFORE = "Всем судам в северном районе, передаёт береговая радиостанция."
GAP_AFTER = "Судам малого водоизмещения выход из порта не рекомендован."

WORDS_TIMELINE = """БЛОК 0: [0.0с-4.0с] Внимание, борт семь [...] пять, диспетчер круга на связи. (нужно восстановить)
БЛОК 1: [4.0с-9.0с] Занимайте эшелон три тысячи [...], курс двести семьдесят. (нужно восстановить)"""


def ask(model, prompt, system="", temperature=0.2):
    t0 = time.time()
    text = ollama_chat(OLLAMA_URL, model, system, prompt, temperature, timeout=600)
    return text, round(time.time() - t0, 1)


def score_translation(raw, source_lang):
    body = clean_response(strip_label_preamble(
        extract_after_marker(raw, TRANSLATE_MARKER)))
    ratio = cyrillic_ratio(body)
    foreign = foreign_cyrillic_stats(body)[0]
    russian = looks_like_russian(body)
    # Тот же критерий приёмки, что и в конвейере.
    passed = ratio >= 0.5 and russian
    # Утечка инструкции в ответ — отдельный вид брака: формально проверка
    # проходит, а в озвучку идёт кусок промпта.
    leaked = any(w in body.lower() for w in
                 ("перевод:", "правила", "формат ответа", "с новой строки", "блок "))
    return {
        "passed": bool(passed and not leaked),
        "cyrillic_ratio": round(ratio, 2),
        "foreign_cyrillic_letters": foreign,
        "looks_russian": bool(russian),
        "instruction_leaked": bool(leaked),
        "output": body[:400],
    }


def score_gap(raw):
    text = " ".join(extract_after_marker(raw, GAP_FILL_MARKER).split())
    words = text.split()
    refusal = (not text or text.upper().rstrip(".!") in ("НЕТ", "NO") or len(words) < 2)
    # Копия соседнего блока — не восстановление, а новый дубль.
    import difflib
    copy_of_context = any(
        difflib.SequenceMatcher(None, normalize_for_compare(text),
                                normalize_for_compare(n)).ratio() >= 0.8
        for n in (GAP_BEFORE, GAP_AFTER))
    plausible_length = 3 <= len(words) <= 30
    return {
        "passed": bool(not refusal and not copy_of_context and plausible_length),
        "refused": bool(refusal),
        "copy_of_context": bool(copy_of_context),
        "words": len(words),
        "output": text[:300],
    }


# Во входном таймлайне стенда ровно столько речевых блоков. Если модель
# вернула больше — она дописала содержание, которого в эфире не было.
WORDS_INPUT_BLOCKS = 2


def score_words(raw):
    body = clean_response(extract_after_marker(raw, RESTORE_MARKER))
    tl = parse_llm_timeline(body)
    blocks = [t for t in tl if t["type"] == "speech"]
    text = " ".join(t["text"] for t in blocks)
    remaining = text.count("[...]")
    # Ключевые слова исходника должны уцелеть — модель не должна переписать
    # блок заново вместо точечной подстановки.
    kept = sum(1 for w in ("эшелон", "курс", "диспетчер", "борт") if w in text.lower())
    # Раздувание числа блоков — самый опасный вид брака: модель сочиняет
    # радиообмен, которого не было. Обнаружено на gemma3:4b, которая в
    # потоковой схеме превратила один сегмент в четыре, дописав три
    # правдоподобные, но выдуманные реплики. Прежняя версия стенда этого не
    # замечала и ставила модели 5/5.
    invented = max(0, len(blocks) - WORDS_INPUT_BLOCKS)
    return {
        "passed": bool(remaining == 0 and kept >= 3 and invented == 0),
        "markers_left": remaining,
        "keywords_kept": kept,
        "invented_blocks": invented,
        "output": text[:300],
    }


def score_format(raw):
    """Начинается ли ответ с маркера и нет ли эхо-преамбулы до него."""
    stripped = raw.lstrip()
    starts_with_marker = stripped.startswith(RESTORE_MARKER)
    has_marker = RESTORE_MARKER in raw
    preamble = raw.split(RESTORE_MARKER)[0].strip() if has_marker else raw
    return {
        "passed": bool(starts_with_marker),
        "marker_present": bool(has_marker),
        "preamble_chars": len(preamble),
    }


def run_model(model, log=print):
    log(f"  [{model}] перевод fa->ru...")
    raw, dt1 = ask(model, TRANSLATE_PROMPT.format(blocks_text=FA_TEXT),
                   system="Ответ должен быть на русском языке, без китайских символов.")
    fa = score_translation(raw, "fa")
    fa["seconds"] = dt1

    log(f"  [{model}] перевод en->ru...")
    raw, dt2 = ask(model, TRANSLATE_PROMPT.format(blocks_text=EN_TEXT),
                   system="Ответ должен быть на русском языке, без китайских символов.")
    en = score_translation(raw, "en")
    en["seconds"] = dt2

    log(f"  [{model}] восстановление пропуска...")
    raw, dt3 = ask(model, GAP_FILL_PROMPT.format(
        duration="4.0", lang_hint="Язык оригинала: ru.",
        before=GAP_BEFORE, after=GAP_AFTER, words_hint="8-12"), temperature=0.4)
    gap = score_gap(raw)
    gap["seconds"] = dt3

    log(f"  [{model}] заполнение неразобранных слов...")
    raw, dt4 = ask(model, RESTORE_PROMPT.format(
        lang_hint="Язык оригинала: ru.", timeline_text=WORDS_TIMELINE),
        temperature=0.6)
    words = score_words(raw)
    words["seconds"] = dt4
    fmt = score_format(raw)

    tasks = {"translate_fa_ru": fa, "translate_en_ru": en,
             "restore_gap": gap, "restore_words": words, "format_protocol": fmt}
    passed = sum(1 for t in tasks.values() if t.get("passed"))
    return {
        "model": model,
        "tasks": tasks,
        "passed_tasks": passed,
        "total_tasks": len(tasks),
        "total_seconds": round(dt1 + dt2 + dt3 + dt4, 1),
    }


def installed_models():
    with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=30) as r:
        data = json.loads(r.read())
    return [(m["name"], round(m["size"] / 1e9, 1),
             m.get("details", {}).get("quantization_level", "")) for m in data["models"]]


def load_journal():
    if os.path.isfile(RESULTS_JSON):
        with io.open(RESULTS_JSON, encoding="utf-8") as f:
            return json.load(f)
    return {"runs": []}


def save_journal(journal):
    with io.open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(journal, f, ensure_ascii=False, indent=2)


def render_report(journal):
    sizes = {}
    try:
        sizes = {n: (s, q) for n, s, q in installed_models()}
    except Exception:
        pass

    lines = ["# Журнал испытаний моделей", "",
             "Автоматически собирается `benchmark_models.py`. Каждая модель "
             "прогоняется через те же промпты и те же детерминированные "
             "проверки, что применяет `pipeline.py`.", ""]
    if journal.get("conclusions"):
        lines += ["## Выводы", "", journal["conclusions"], ""]
    if journal.get("experiments"):
        lines += ["## Испытания вне стенда", "", journal["experiments"], ""]
    lines += [
             "## Задачи стенда", "",
             "| Задача | Что проверяется | Критерий «прошла» |",
             "|---|---|---|",
             "| `translate_fa_ru` | перевод персидского AM-эфира | ≥50 % кириллицы, похоже на русский, нет утечки инструкции |",
             "| `translate_en_ru` | перевод английского радиообмена | то же |",
             "| `restore_gap` | восстановление утраченного фрагмента по контексту | не отказ, не копия соседнего блока, правдоподобный объём |",
             "| `restore_words` | заполнение неразобранных слов `[...]` | все маркеры закрыты, ключевые слова уцелели, НЕ дописано новых блоков |",
             "| `format_protocol` | соблюдение маркер-протокола | ответ начинается с `###РЕЗУЛЬТАТ###` |",
             ""]

    for run in journal["runs"]:
        lines += [f"## Прогон {run['date']}", ""]
        if run.get("note"):
            lines += [run["note"], ""]
        lines += ["| Модель | Размер | Пройдено | fa→ru | en→ru | пропуск | слова | формат | Время |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(run["results"], key=lambda x: -x["passed_tasks"]):
            t = r["tasks"]
            size, quant = sizes.get(r["model"], (r.get("size_gb", "—"), ""))
            # Модель могла упасть (нет в реестре, не хватило памяти) — тогда
            # задач в записи нет вовсе, и отчёт не должен из-за этого падать.
            mark = lambda k: "✔️" if t.get(k, {}).get("passed") else "❌"  # noqa: E731
            if r.get("error"):
                lines.append(f"| `{r['model']}` | — | **не запустилась** | "
                             f"колонки неприменимы | | | | | {r['error'][:60]} |")
                continue
            lines.append(
                f"| `{r['model']}` | {size} ГБ | **{r['passed_tasks']}/{r['total_tasks']}** | "
                f"{mark('translate_fa_ru')} | {mark('translate_en_ru')} | "
                f"{mark('restore_gap')} | {mark('restore_words')} | "
                f"{mark('format_protocol')} | {r['total_seconds']} с |")
        lines.append("")
        lines += ["<details><summary>Что именно выдали модели</summary>", ""]
        for r in sorted(run["results"], key=lambda x: -x["passed_tasks"]):
            lines.append(f"**`{r['model']}`**")
            lines.append("")
            for name, task in r["tasks"].items():
                if "output" not in task:
                    continue
                status = "прошла" if task.get("passed") else "ПРОВАЛ"
                extra = []
                if task.get("instruction_leaked"):
                    extra.append("утечка инструкции")
                if task.get("copy_of_context"):
                    extra.append("копия соседнего блока")
                if task.get("refused"):
                    extra.append("отказ")
                if task.get("invented_blocks"):
                    extra.append(f"дописано блоков: {task['invented_blocks']}")
                if task.get("markers_left"):
                    extra.append(f"осталось маркеров: {task['markers_left']}")
                suffix = f" ({', '.join(extra)})" if extra else ""
                lines.append(f"- `{name}` — {status}{suffix}: {task['output']!r}")
            lines.append("")
        lines += ["</details>", ""]

    with io.open(RESULTS_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return RESULTS_MD


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--models", help="список моделей через запятую "
                    "(по умолчанию — все установленные в Ollama)")
    ap.add_argument("--note", default="", help="пометка к прогону в журнале")
    ap.add_argument("--conclusion-file", help="файл с текстом раздела «Выводы» "
                    "для отчёта (сохраняется в журнале и переживает пересборку)")
    ap.add_argument("--experiments-file", help="файл с текстом раздела «Испытания вне "
                    "стенда»: проверки, которые стенд не автоматизирует (сравнение "
                    "эндпоинтов, прогоны моделей в самой схеме)")
    ap.add_argument("--report-only", action="store_true",
                    help="только пересобрать model_benchmarks.md из журнала")
    args = ap.parse_args()

    journal = load_journal()
    if args.conclusion_file:
        with io.open(args.conclusion_file, encoding="utf-8") as f:
            journal["conclusions"] = f.read().strip()
        save_journal(journal)
        print("выводы обновлены")
    if args.experiments_file:
        with io.open(args.experiments_file, encoding="utf-8") as f:
            journal["experiments"] = f.read().strip()
        save_journal(journal)
        print("испытания вне стенда обновлены")
    if args.report_only:
        print("отчёт:", render_report(journal))
        return

    models = ([m.strip() for m in args.models.split(",")] if args.models
              else [n for n, _, _ in installed_models()])
    print(f"Модели в прогоне: {', '.join(models)}")

    results = []
    for model in models:
        print(f"[{model}]")
        try:
            res = run_model(model)
        except Exception as e:
            print(f"  ОШИБКА: {type(e).__name__}: {e}")
            res = {"model": model, "tasks": {}, "passed_tasks": 0,
                   "total_tasks": 5, "total_seconds": 0, "error": str(e)}
        sizes = {n: s for n, s, _ in installed_models()}
        res["size_gb"] = sizes.get(model)
        results.append(res)
        print(f"  итог: {res['passed_tasks']}/{res['total_tasks']} за {res['total_seconds']}с")

    journal["runs"].append({
        "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "note": args.note,
        "results": results,
    })
    save_journal(journal)
    print("журнал:", RESULTS_JSON)
    print("отчёт:", render_report(journal))


if __name__ == "__main__":
    main()
