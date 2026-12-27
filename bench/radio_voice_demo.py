"""Оригинал и две роли Silero на одном фрагменте эфира. Запуск в radioconda."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from bench.radio_speaker_manual import LABELS, read, sha
from nir.runmeta import ollama_version, run_meta


def build(model_path, name, start, end, folder, seconds):
    from faster_whisper import WhisperModel
    from recordings.kiwi_grc_stages import OLLAMA_URL, RestoreWords, SpeechSession, TranslateWords, WhisperWindows
    from recordings.silero_tts import RATE, SileroSynthesizer

    ref = read(LABELS)["tracks"][name]
    source = ref["file"]
    sr, samples = wavfile.read(source)
    if sr != RATE or samples.dtype != np.int16 or samples.ndim != 1 or sha(source) != ref["sha256"]:
        raise ValueError("Ожидался исходный WAV из разметки")
    if start % seconds or end % seconds or not 0 <= start < end <= len(samples)/sr:
        raise ValueError("Границы фрагмента должны совпадать с границами полных окон")
    session = SpeechSession(asr_language="en", segmentation_model=model_path)
    asr = WhisperWindows(chunk_sec=seconds, session=session)
    asr.model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    restore, translate = RestoreWords(), TranslateWords()
    version = ollama_version(OLLAMA_URL)
    if not version:
        raise RuntimeError("Запустите локальную Ollama")
    speaker = SileroSynthesizer(session.voice, session.second_voice)
    frames, audio = [], []
    try:
        # История ролей идёт с начала записи. Языковая модель получает одно окно контекста.
        for offset in range(0, end, seconds):
            asr.chunk_idx += 1
            asr._window_stats = {}
            window = samples[offset*sr:(offset+seconds)*sr].astype(np.float32)/32768
            frame = asr._recognize_window(window)
            if offset < start-seconds:
                continue
            if not frame:
                raise ValueError(f"Нет текста в окне {offset}")
            frame["sequence"] = asr.chunk_idx
            before = [dict(item) for item in frame["timeline"]]
            restore.edit(frame)
            restored = [dict(item) for item in frame["timeline"]]
            translate.edit(frame)
            if offset < start:
                continue
            voice = frame["first_voice"]
            for item in frame["timeline"]:
                if item["type"] == "speech":
                    voice = item.setdefault("tts_voice", voice)
            pcm, voices, skipped = speaker.synthesize(frame["timeline"])
            frames.append(dict(start_s=offset, recognized=before, restored=restored,
                               translated=frame["timeline"], voices=voices, skipped=skipped,
                               pcm_samples=len(pcm), accepted=frame.get("translation_accepted")))
            audio.append(pcm)
    finally:
        speaker.close()
    original, spoken = samples[sr*start:sr*end], np.concatenate(audio)
    if not len(spoken):
        raise RuntimeError("Озвучки нет")
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, data in [("raw", original), ("tts", spoken),
                      ("pair", np.concatenate([original, np.zeros(sr, dtype=np.int16), spoken]))]:
        path = folder / f"{name}_{key}.wav"
        wavfile.write(path, sr, data)
        files[key] = dict(file=path.name, samples=len(data), sha256=sha(path))
    return dict(meta=run_meta(method="radio_voice_demo", whisper="small", compute_type="float16",
                              language="en", ollama=version, ollama_model=translate.ollama_model,
                              segmentation="pyannote-segmentation-3.0", model_sha256=sha(model_path),
                              silero=speaker.info, script_sha256=sha(__file__)),
                source=source, source_sha256=ref["sha256"], sample_rate=sr,
                interval_s=[start, end], window_s=seconds, files=files, windows=frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--track", choices=["sports", "moon", "jokes"], required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--seconds", type=int, choices=[4, 8], default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = build(args.model, args.track, args.start, args.end, args.out, args.seconds)
    (args.out / f"{args.track}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
