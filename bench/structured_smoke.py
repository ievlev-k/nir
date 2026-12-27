"""Проверка JSON-протокола на установленной Ollama, без ASR и TTS.

Это проверка совместимости, а не замер точности восстановления.
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nir.llm import ollama_chat
from nir.runmeta import ollama_version, run_meta
from nir.timeline_protocol import identify_blocks, parse_structured_timeline, structured_prompt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--timeout", type=float, default=60.)
    ap.add_argument("--out", default="reports/structured_smoke.json")
    args = ap.parse_args()
    timeline = identify_blocks([
        dict(type="speech", text="Tower, aircraft AB123, request permission to descend.", start=0., end=3.),
        dict(type="pause", duration=2.),
        dict(type="lost", duration=1.5, start=5., end=6.5),
        dict(type="speech", text="Maintain altitude 2500 metres and wait for instructions.", start=6.5, end=10.)])
    cases = [
        ("restore", "Исправь ошибки распознавания, сохрани язык и известные факты."),
        ("translate", "Переведи текст речевых блоков на русский язык по смыслу."),
        ("shorten", "Сократи русский текст речевых блоков до 5 слов каждый, сохрани числа и позывные.")]
    points = []
    for stage, instruction in cases:
        started = time.monotonic()
        row = {"stage": stage}
        try:
            raw = ollama_chat(args.ollama_url, args.ollama_model, "",
                              structured_prompt(timeline, instruction), 0.0,
                              timeout=args.timeout, json_mode=True)
            row["raw"] = raw
            timeline = parse_structured_timeline(raw, timeline)
            row.update(ok=True, timeline=timeline)
        except Exception as exc:
            row.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        row["seconds"] = round(time.monotonic() - started, 2)
        points.append(row)
    report = dict(meta=run_meta(ollama=ollama_version(args.ollama_url),
                                ollama_model=args.ollama_model),
                  purpose="protocol_compatibility_only", points=points)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))
    return 0 if all(point["ok"] for point in points) else 1


if __name__ == "__main__":
    raise SystemExit(main())
