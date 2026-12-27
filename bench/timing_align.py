r"""Подгонка ритма: что даёт общая подгонка и что — поблочная.

Один и тот же файл проходит конвейер в трёх режимах: без подгонки
(`--no-timing-align`), с общей подгонкой скорости речи и с поблочной
(`--per-block-timing`). Из отчёта конвейера берутся ошибка суммарной
длительности и ошибка ритма по фразам. Итог — reports/timing_align.json.

Запуск (из корня проекта):
  python bench/timing_align.py
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nir.runmeta import ollama_version, run_meta

MODES = {
    "none": ["--no-timing-align"],
    "global": [],
    "per_block": ["--per-block-timing"],
}

FIELDS = ("timing_error_percent", "per_block_timing_error_percent",
          "per_block_timing_used", "applied_rate_percent",
          "rate_clamp_saturated", "translation_shortened_for_timing",
          "target_speech_duration_s", "final_speech_duration_s",
          "restored_speech_blocks", "llm_split_speech_blocks",
          "duplicate_blocks_merged_total", "elapsed_seconds")


def run_pipeline(audio, out_dir, extra, ollama_model, log_tail=12):
    """Прогоняет конвейер отдельным процессом — тем же путём, что описан в
    работе, — и возвращает его отчёт."""
    stem = os.path.splitext(os.path.basename(audio))[0]
    out_mp3 = os.path.join(out_dir, f"{stem}_ru.mp3")
    cmd = [sys.executable, "-m", "nir.pipeline", audio, "-o", out_mp3,
           "--ollama-model", ollama_model, *extra]
    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    report_path = os.path.join(out_dir, f"{stem}_report.json")
    if proc.returncode != 0 or not os.path.isfile(report_path):
        tail = [ln for ln in (proc.stderr or "").splitlines() if ln.strip()]
        return {"ok": False, "error": " | ".join(tail[-log_tail:]),
                "elapsed_seconds": round(time.time() - started, 1)}
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    report["ok"] = True
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=os.path.join("data", "testdata", "long_ru_am.wav"))
    ap.add_argument("--repeats", type=int, default=1,
                    help="прогонов на режим: модель работает с ненулевой "
                         "температурой, числа плавают")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--out", default=os.path.join("reports", "timing_align.json"))
    ap.add_argument("--keep-dir", help="куда положить артефакты прогонов")
    args = ap.parse_args()

    audio = args.audio if os.path.isabs(args.audio) else os.path.join(ROOT, args.audio)
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        work_root = args.keep_dir or tmp
        for mode, extra in MODES.items():
            for i in range(args.repeats):
                out_dir = os.path.join(work_root, f"{mode}_{i}")
                os.makedirs(out_dir, exist_ok=True)
                print(f"--- режим {mode}, прогон {i + 1} из {args.repeats}")
                rep = run_pipeline(audio, out_dir, extra, args.ollama_model)
                row = {"mode": mode, "run": i, "ok": rep.get("ok", False)}
                if rep.get("ok"):
                    row.update({k: rep.get(k) for k in FIELDS})
                else:
                    row["error"] = rep.get("error")
                    row["elapsed_seconds"] = rep.get("elapsed_seconds")
                points.append(row)
                print(f"    ошибка длительности {row.get('timing_error_percent')} %, "
                      f"ошибка ритма {row.get('per_block_timing_error_percent')} %")

    def vals_of(mode, field):
        return [p[field] for p in points
                if p["mode"] == mode and p.get("ok") and p.get(field) is not None]

    def mean(mode, field):
        vals = vals_of(mode, field)
        return round(sum(vals) / len(vals), 2) if vals else None

    def spread(mode, field):
        """Разброс по прогонам: без него среднее сравнивать не с чем."""
        vals = vals_of(mode, field)
        return [round(min(vals), 2), round(max(vals), 2)] if vals else None

    summary = [dict(mode=mode,
                    runs_ok=sum(1 for p in points if p["mode"] == mode and p["ok"]),
                    timing_error_percent=mean(mode, "timing_error_percent"),
                    per_block_timing_error_percent=mean(mode, "per_block_timing_error_percent"),
                    per_block_timing_error_min_max=spread(mode, "per_block_timing_error_percent"),
                    speech_blocks=mean(mode, "restored_speech_blocks"),
                    blocks_split_by_llm=mean(mode, "llm_split_speech_blocks"),
                    seconds=mean(mode, "elapsed_seconds"))
               for mode in MODES]

    report = dict(meta=run_meta(audio=os.path.relpath(audio, ROOT).replace("\\", "/"),
                                ollama_model=args.ollama_model,
                                ollama=ollama_version(args.ollama_url),
                                repeats=args.repeats),
                  modes={m: " ".join(a) or "по умолчанию" for m, a in MODES.items()},
                  summary=summary, points=points)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nОтчёт: {out}")


if __name__ == "__main__":
    main()
