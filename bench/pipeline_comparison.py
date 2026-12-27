"""Сравнение двух версий файлового конвейера на одной АМ-записи."""

import argparse
import asyncio
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import wave
from urllib.request import urlopen

from nir.audio_io import TTS_SAMPLE_RATE, decode_mp3_to_pcm, encode_pcm_to_mp3
from nir.runmeta import ollama_version, run_meta


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "4b4821e943a0cc4715d831a9706965d58e93d9f9"
AUDIO = "data/new_records/kiwi_20261224_693_moon.wav"
ARTIFACTS = (
    "timeline.json", "source_timeline.json", "restored.txt", "restored_timeline.json",
    "translated.txt", "translated_timeline.json", "spoken_timeline.json", "report.json",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def make_clip(source, output, seconds):
    with wave.open(str(source), "rb") as reader:
        params = reader.getparams()
        frames = reader.readframes(round(seconds * params.framerate))
    with wave.open(str(output), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(frames)


async def synthesize_windows_block(text, voice, rate_percent, out_path, log=None):
    from recordings.windows_tts import synthesize

    pcm = await asyncio.to_thread(
        synthesize, [{"type": "speech", "text": text}], voice, rate_percent=rate_percent,
    )
    if not pcm.size:
        raise ValueError("Локальный синтезатор вернул пустой звук")
    encode_pcm_to_mp3(pcm, TTS_SAMPLE_RATE, out_path)


def run_with_windows_voice(old_path):
    if old_path:
        import runpy

        old_main = runpy.run_path(old_path, run_name="nir._pipeline_baseline")["main"]
        old_main.__globals__["synth_block_to_file"] = synthesize_windows_block
        old_main()
    else:
        from nir import pipeline, synthesis

        synthesis.synth_block_to_file = synthesize_windows_block
        pipeline.main()


def read_artifacts(directory, stem, with_tts):
    result = {}
    for suffix in ARTIFACTS:
        if not with_tts and suffix == "spoken_timeline.json":
            continue
        contents = (directory / f"{stem}_{suffix}").read_text(encoding="utf-8")
        result[suffix] = json.loads(contents) if suffix.endswith(".json") else contents
    if with_tts:
        pcm = decode_mp3_to_pcm(str(directory / f"{stem}_ru.mp3"))
        if not pcm.size:
            raise ValueError(f"В MP3 нет звука: {directory}")
        result["audio"] = dict(duration_s=len(pcm) / TTS_SAMPLE_RATE,
                               pcm_sha256=sha256(pcm.tobytes()).hexdigest())
    return result


def run_pipeline(entry_point, audio, directory, options):
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "console.log").open("wb") as log:
        subprocess.run(
            [sys.executable, *entry_point, str(audio),
             "-o", str(directory / f"{audio.stem}_ru.mp3"), *options],
            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=True,
        )
    return read_artifacts(directory, audio.stem, with_tts="--no-tts" not in options)


def compare(before, after):
    def fields(left, right):
        return {key: {"before": left.get(key), "after": right.get(key)}
                for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)}

    report_diff = fields(before["report.json"], after["report.json"])
    return {
        "artifact_equal": {key: before[key] == after[key] for key in ARTIFACTS if key in before},
        "report_field_differences": report_diff,
        "report_content_equal": set(report_diff) <= {"output_audio", "elapsed_seconds"},
        "audio_differences": fields(before["audio"], after["audio"]) if "audio" in before else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--audio", type=Path, default=Path(AUDIO))
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default="qwen3.5:9b")
    parser.add_argument("--fallback-model", default="qwen2.5:7b")
    parser.add_argument("--voice", default="ru-RU-DmitryNeural")
    parser.add_argument("--windows-voice", help="использовать указанный локальный голос System.Speech")
    parser.add_argument("--tts-jobs", type=int, default=2)
    parser.add_argument("--clip-seconds", type=float, help="использовать первые N секунд WAV")
    parser.add_argument("--no-tts", action="store_true", help="сравнить текст без обращения к Edge TTS")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/pipeline_comparison"))
    parser.add_argument("--out", type=Path, default=Path("reports/pipeline_comparison.json"))
    args = parser.parse_args()
    if args.clip_seconds is not None and args.clip_seconds <= 0:
        parser.error("--clip-seconds должно быть положительным")
    options = [
        "--whisper-size", "small", "--device", "cpu", "--compute-type", "int8",
        "--ollama-url", args.ollama_url, "--ollama-model", args.ollama_model,
        "--fallback-model", args.fallback_model, "--structured-llm", "--per-block-timing",
        "--voice", args.windows_voice or args.voice, "--tts-jobs", str(args.tts_jobs), "--no-warmup",
    ]
    if args.no_tts:
        options.append("--no-tts")
    baseline_commit = git("rev-parse", args.baseline + "^{commit}").decode().strip()
    baseline_code = git("show", f"{baseline_commit}:nir/pipeline.py")
    with urlopen(args.ollama_url.rstrip("/") + "/api/tags", timeout=10) as response:
        digests = {m["name"]: m["digest"] for m in json.load(response)["models"]
                   if m["name"] in {args.ollama_model, args.fallback_model}}
    if args.ollama_model not in digests or (args.fallback_model and args.fallback_model not in digests):
        parser.error("В Ollama должны быть установлены обе указанные модели")

    meta = run_meta(
        baseline_commit=baseline_commit,
        baseline_pipeline_sha256=sha256(baseline_code).hexdigest(),
        source_sha256={p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       for p in sorted((ROOT / "nir").glob("*.py"))},
        audio=args.audio.as_posix(),
        audio_sha256=sha256(args.audio.read_bytes()).hexdigest(),
        clip_seconds=args.clip_seconds,
        ollama=ollama_version(args.ollama_url),
        ollama_model_digests=digests,
        faster_whisper=version("faster-whisper"),
        edge_tts=version("edge-tts"),
        tts_backend=("disabled" if args.no_tts else "windows" if args.windows_voice else "edge"),
        av=version("av"),
        options=options,
    )
    args.run_dir.mkdir(parents=True, exist_ok=False)
    audio = args.audio
    if args.clip_seconds is not None:
        audio = args.run_dir / "excerpt.wav"
        make_clip(args.audio, audio, args.clip_seconds)
        meta["clip_sha256"] = sha256(audio.read_bytes()).hexdigest()
    old_module = args.run_dir / "baseline_pipeline.py"
    old_module.write_bytes(baseline_code)
    loader = ("import runpy,sys; p=sys.argv.pop(1); "
              "runpy.run_path(p, run_name='nir._pipeline_baseline')['main']()")
    if args.windows_voice:
        loader = ("import sys; from bench.pipeline_comparison import run_with_windows_voice; "
                  "run_with_windows_voice(sys.argv.pop(1))")
        before_entry = ["-c", loader, str(old_module.resolve())]
        after_entry = ["-c", loader, ""]
    else:
        before_entry = ["-c", loader, str(old_module.resolve())]
        after_entry = ["-m", "nir.pipeline"]
    before = run_pipeline(before_entry, audio, args.run_dir / "before", options)
    after = run_pipeline(after_entry, audio, args.run_dir / "after", options)
    report = dict(meta=meta, before=before, after=after, comparison=compare(before, after))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["comparison"], ensure_ascii=False))


if __name__ == "__main__":
    main()
