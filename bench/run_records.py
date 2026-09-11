r"""Прогон всех записей радиоэфира через конвейер одной командой.


Запуск (из корня проекта):
  python bench/run_records.py
  python bench/run_records.py --only "Универ*"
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
                    help="файл сводки (по умолчанию <dir>/summary.json)")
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

    summary_json = args.summary or os.path.join(args.dir, "summary.json")
    with open(summary_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    ok = sum(1 for r in rows if r.get("ok"))
    print(f"\nУспешно: {ok} из {len(rows)}. Сводка: {summary_json}")


if __name__ == "__main__":
    main()
