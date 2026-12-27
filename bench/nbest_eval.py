r"""Несколько вариантов распознавания против одного.

Стандарт GenSEC — отдавать модели список N лучших гипотез, а не одну. Флаг
`--nbest` в конвейере это умеет; стенд прогоняет один и тот же файл при
разных N и считает качество восстановленного текста по эталону из
`data/testdata/manifest.json`. Итог — reports/nbest_eval.json.

Запуск (из корня проекта):
  python bench/nbest_eval.py
"""

import argparse
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bench.timing_align import run_pipeline
from nir.metrics import evaluate as evaluate_all
from nir.runmeta import ollama_version, run_meta

MANIFEST = os.path.join("data", "testdata", "manifest.json")


def reference_for(audio: str) -> str:
    """Эталонный текст дорожки по имени её шумного файла."""
    with open(os.path.join(ROOT, MANIFEST), encoding="utf-8") as f:
        tracks = json.load(f)["tracks"]
    name = os.path.basename(audio)
    for t in tracks:
        if t.get("am_wav") == name or t.get("clean_wav") == name:
            return t["reference_text"]
    raise SystemExit(f"в {MANIFEST} нет дорожки для {name}: эталона нет, "
                     f"считать WER не по чему")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=os.path.join("data", "testdata", "long_ru_am.wav"))
    ap.add_argument("--nbest", type=int, nargs="+", default=[1, 3],
                    help="значения --nbest конвейера")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--out", default=os.path.join("reports", "nbest_eval.json"))
    ap.add_argument("--keep-dir", help="куда положить артефакты прогонов")
    args = ap.parse_args()

    audio = args.audio if os.path.isabs(args.audio) else os.path.join(ROOT, args.audio)
    reference = reference_for(audio)
    stem = os.path.splitext(os.path.basename(audio))[0]

    points = []
    with tempfile.TemporaryDirectory() as tmp:
        work_root = args.keep_dir or tmp
        for n in args.nbest:
            for i in range(args.repeats):
                out_dir = os.path.join(work_root, f"nbest{n}_{i}")
                os.makedirs(out_dir, exist_ok=True)
                print(f"--- nbest {n}, прогон {i + 1} из {args.repeats}")
                # Без синтеза: замер текстовый, а озвучка ходит в сервис
                # Microsoft и падает независимо от конвейера.
                rep = run_pipeline(audio, out_dir,
                                   ["--nbest", str(n), "--no-tts"],
                                   args.ollama_model)
                row = {"nbest": n, "run": i, "ok": rep.get("ok", False)}
                restored_path = os.path.join(out_dir, f"{stem}_restored.txt")
                if rep.get("ok") and os.path.isfile(restored_path):
                    with open(restored_path, encoding="utf-8") as f:
                        text = f.read()
                    row.update(evaluate_all(reference, text))
                    row.update(variants_collected=rep.get("nbest_variants_collected"),
                               speech_blocks=rep.get("restored_speech_blocks"),
                               unclear_filled=rep.get("unclear_words_filled_by_llm"),
                               elapsed_seconds=rep.get("elapsed_seconds"),
                               restored_text=text)
                else:
                    row["error"] = rep.get("error")
                    row["elapsed_seconds"] = rep.get("elapsed_seconds")
                points.append(row)
                print(f"    WER {row.get('wer')}, время {row.get('elapsed_seconds')}с")

    def vals_of(n, field):
        return [p[field] for p in points
                if p["nbest"] == n and p.get("ok") and p.get(field) is not None]

    def mean(n, field):
        vals = vals_of(n, field)
        return round(sum(vals) / len(vals), 3) if vals else None

    def spread(n, field):
        """Разброс по прогонам: модель работает с ненулевой температурой,
        и без него среднее нельзя сравнивать с другим средним."""
        vals = vals_of(n, field)
        return [round(min(vals), 3), round(max(vals), 3)] if vals else None

    summary = [dict(nbest=n,
                    runs_ok=sum(1 for p in points if p["nbest"] == n and p["ok"]),
                    wer=mean(n, "wer"), wer_min_max=spread(n, "wer"),
                    word_recall=mean(n, "word_recall"),
                    insertion_rate=mean(n, "insertion_rate"),
                    false_repeats=mean(n, "false_repeats"),
                    variants_collected=mean(n, "variants_collected"),
                    seconds=mean(n, "elapsed_seconds"))
               for n in args.nbest]

    report = dict(meta=run_meta(audio=os.path.relpath(audio, ROOT).replace("\\", "/"),
                                ollama_model=args.ollama_model,
                                ollama=ollama_version(args.ollama_url),
                                repeats=args.repeats),
                  reference=reference, summary=summary, points=points)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nОтчёт: {out}")


if __name__ == "__main__":
    main()
