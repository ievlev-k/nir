r"""Прогон всех записей радиоэфира через конвейер и сводная таблица.

Раньше записи прогонялись по одной руками, и сводка собиралась глазами по
отдельным `*_report.json`. Здесь это делается одной командой, а результат
ложится в файл — чтобы таблицу в отчёте НИР можно было пересобрать, а не
переписывать.

Каждая запись обрабатывается ЗАПУСКОМ конвейера (`python -m nir.pipeline`)
как отдельного процесса, а не импортом его функций. Так замеряется ровно тот путь, который
описан в работе и которым пользуется человек, вместе с загрузкой моделей и
всеми значениями по умолчанию.

Запуск:
  D:\radio\python.exe run_records.py
  D:\radio\python.exe bench\run_records.py --only "Универ*"
"""

import argparse
import fnmatch
import glob
import json
import os
import subprocess
import sys
import time

# Пути по умолчанию считаются от КОРНЯ проекта, а не от текущего каталога:
# стенд лежит в bench/, а данные и отчёты — в data/ и reports/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Поля отчёта, которые идут в сводку. Порядок — как в таблице.
COLUMNS = [
    ("detected_language", "язык"),
    ("language_probability", "увер."),
    ("audio_duration_s", "длит., с"),
    ("timeline_speech_blocks", "блоков"),
    ("unclear_words_detected", "неразобр."),
    ("unclear_words_filled_by_llm", "заполнено"),
    ("lost_fragments_detected", "пропусков"),
    ("lost_fragments_restored_by_llm", "восст."),
    ("duplicate_blocks_merged_total", "дублей"),
    ("llm_split_speech_blocks", "разбито LLM"),
    ("translation_attempts_used", "попыток пер."),
    ("timing_error_percent", "ошибка тайминга, %"),
    ("elapsed_seconds", "время, с"),
]


def run_one(python_exe: str, wav: str, out_dir: str, extra_args) -> dict:
    """Прогоняет одну запись и возвращает её отчёт (или сведения об ошибке).

    Конвейер запускается как модуль пакета (`-m nir.pipeline`) из корня
    проекта: после перестройки дерева он лежит в `nir/` и импортирует
    соседние модули относительно пакета, поэтому запуск файлом по пути не
    работает."""
    stem = os.path.splitext(os.path.basename(wav))[0]
    out_mp3 = os.path.join(out_dir, f"{stem}_ru.mp3")
    cmd = [python_exe, "-m", "nir.pipeline", wav, "-o", out_mp3] + list(extra_args)
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", cwd=ROOT)
    report_path = os.path.join(out_dir, f"{stem}_report.json")
    if proc.returncode != 0 or not os.path.exists(report_path):
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {"file": os.path.basename(wav), "ok": False,
                "error": tail[-1] if tail else f"код возврата {proc.returncode}",
                "elapsed_seconds": round(time.time() - started, 1)}
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    report["file"] = os.path.basename(wav)
    report["ok"] = True
    return report


def markdown_table(rows) -> str:
    head = "| запись | " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "|---" * (len(COLUMNS) + 1) + "|"
    lines = [head, sep]
    for r in rows:
        if not r.get("ok"):
            lines.append(f"| `{r['file']}` | " +
                         " | ".join(["—"] * (len(COLUMNS) - 1)) +
                         f" | **ошибка: {r.get('error', '')}** |")
            continue
        cells = []
        for key, _ in COLUMNS:
            value = r.get(key, "—")
            if isinstance(value, float):
                value = f"{value:.2f}".rstrip("0").rstrip(".")
            cells.append(str(value))
        lines.append(f"| `{r['file']}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=os.path.join(ROOT, "data", "new_records"),
                    help="каталог с записями")
    ap.add_argument("--out", default=None,
                    help="куда складывать артефакты (по умолчанию <dir>/out)")
    ap.add_argument("--only", default=None,
                    help="обработать только записи по маске, например \"Кит*\"")
    ap.add_argument("--summary", default=None,
                    help="файл сводки (по умолчанию <dir>/summary.md, "
                         "рядом кладётся и .json)")
    ap.add_argument("--python", default=sys.executable,
                    help="каким интерпретатором запускать конвейер")
    ap.add_argument("pipeline_args", nargs="*",
                    help="остальные аргументы передаются в конвейер как есть")
    args = ap.parse_args()

    out_dir = args.out or os.path.join(args.dir, "out")
    os.makedirs(out_dir, exist_ok=True)

    wavs = sorted(glob.glob(os.path.join(args.dir, "*.wav")))
    if args.only:
        wavs = [w for w in wavs
                if fnmatch.fnmatch(os.path.basename(w), args.only)]
    if not wavs:
        sys.exit(f"В {args.dir} нет записей (или ни одна не подошла под маску).")

    print(f"Записей к обработке: {len(wavs)}\n")
    rows = []
    for n, wav in enumerate(wavs, 1):
        print(f"[{n}/{len(wavs)}] {os.path.basename(wav)} ...", flush=True)
        row = run_one(args.python, wav, out_dir, args.pipeline_args)
        rows.append(row)
        if row.get("ok"):
            print(f"    {row.get('detected_language')} "
                  f"({row.get('language_probability')}), "
                  f"неразобранных {row.get('unclear_words_detected')}"
                  f"/заполнено {row.get('unclear_words_filled_by_llm')}, "
                  f"пропусков {row.get('lost_fragments_detected')}"
                  f"/восстановлено {row.get('lost_fragments_restored_by_llm')}, "
                  f"{row.get('elapsed_seconds')} с", flush=True)
        else:
            print(f"    ОШИБКА: {row.get('error')}", flush=True)

    summary_md = args.summary or os.path.join(args.dir, "summary.md")
    summary_json = os.path.splitext(summary_md)[0] + ".json"
    table = markdown_table(rows)
    with open(summary_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Прогон записей радиоэфира\n\n")
        f.write(f"Каталог: `{args.dir}`, записей: {len(rows)}, "
                f"успешно: {sum(1 for r in rows if r.get('ok'))}.\n\n")
        f.write(table + "\n")
    with open(summary_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\n" + table)
    print(f"\nСводка: {summary_md} и {summary_json}")


if __name__ == "__main__":
    main()
