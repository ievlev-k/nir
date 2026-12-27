"""Проверка группировки на блоках с известными границами."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.io.wavfile import read

from nir.runmeta import run_meta
from nir.speaker_pitch import assign_voices, make_word_splitter

CLIP_SECONDS = 4
SWITCH_TOLERANCE = 0.75


def score_word_voices(reference, groups):
    """Сравнивает голоса на одних и тех же таймкодах слов Whisper."""
    words = []
    for group, voice in groups:
        for word in group:
            if not word.word.strip() or word.start is None or word.end is None:
                continue
            midpoint = (word.start + word.end) / 2
            if 0 <= midpoint < reference[-1]["end"]:
                block = reference[int(midpoint // CLIP_SECONDS)]
                words.append(dict(text=word.word, start=word.start, end=word.end,
                                  voice=voice or "A", fallback=voice is None,
                                  reference=block["reference"]))
    correct = sum((word["reference"] == reference[0]["reference"]) == (word["voice"] == "A")
                  for word in words)
    switches = [nxt["start"] for prev, nxt in zip(words, words[1:])
                if prev["voice"] != nxt["voice"]]
    reference_switches = [nxt["start"] for prev, nxt in zip(reference, reference[1:])
                          if prev["reference"] != nxt["reference"]]
    # Хронологическое взаимно однозначное сопоставление в допуске.
    remaining = list(reference_switches)
    hits = 0
    for time in switches:
        while remaining and remaining[0] < time - SWITCH_TOLERANCE:
            remaining.pop(0)
        if remaining and remaining[0] <= time + SWITCH_TOLERANCE:
            hits += 1
            remaining.pop(0)
    return dict(words=words, errors=min(correct, len(words) - correct),
                fallback_words=sum(word["fallback"] for word in words),
                switches_s=switches, reference_switches_s=reference_switches,
                matched_switches=hits)


def evaluate(whisper=False, word_split=False):
    if whisper:
        from faster_whisper import WhisperModel
        from scipy.signal import resample_poly
        model = WhisperModel("small", device="cuda", compute_type="float16",
                             local_files_only=True)
    root = Path("data/testdata")
    tracks = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["tracks"]
    sources = {t["name"]: t for t in tracks if t["language"] == "ru"}
    hashes = {}
    cases = []
    for channel in ("clean", "am"):
        clips = {}
        for name, track in sources.items():
            path = root / track[channel + "_wav"]
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            rate, pcm = read(path)
            if rate != 24000 or len(pcm) < 6 * CLIP_SECONDS * rate:
                raise ValueError(path)
            clips[name] = pcm[:6 * CLIP_SECONDS * rate].reshape(6, -1)
        for names in ([["atc_ru", "marine_ru"], ["long_ru", "marine_ru"]]
                      + [[name] for name in clips]):
            blocks = []
            chunks = []
            for i in range(6):
                for name in names:
                    start = CLIP_SECONDS * len(blocks)
                    blocks.append(dict(type="speech", start=start, end=start + CLIP_SECONDS,
                                       reference=sources[name]["voice"]))
                    chunks.append(clips[name][i])
            audio = np.concatenate(chunks)
            if whisper:
                waveform = resample_poly(audio.astype(np.float32) / 32768, 2, 3)
                options = {"temperature": 0.0} if word_split else {}
                segments, _ = model.transcribe(
                    waveform, language="ru", word_timestamps=True, **options)
                segments = list(segments)
                detected = [dict(type="speech", start=s.start, end=s.end, text=s.text)
                            for s in segments]
                assign_voices(detected, audio, rate, "A", "B")
                if word_split:
                    case = dict(channel=channel, tracks=names, segment=score_word_voices(
                        blocks, ((s.words or [], b.get("tts_voice"))
                                 for s, b in zip(segments, detected))))
                    for method, min_run, fallback, link in (
                            ("two_words", 2, False, False), ("guarded", 3, True, False),
                            ("continuation", 3, True, True)):
                        splitter = make_word_splitter(
                            segments, audio, rate, "A", "B",
                            min_run=min_run, fallback_to_segment=fallback, link_continuations=link)
                        parts = [splitter(s.words or []) for s in segments]
                        case[method] = score_word_voices(
                            blocks, (group for part in parts for group in part))
                        case[method]["split_segments"] = sum(len(part) > 1 for part in parts)
                    cases.append(case)
                    continue
                mixed = 0
                for segment in detected:
                    refs = {b["reference"] for b in blocks
                            if min(b["end"], segment["end"]) -
                            max(b["start"], segment["start"]) >= 0.25}
                    mixed += len(refs) > 1
                cases.append(dict(channel=channel, tracks=names, blocks=detected,
                                  mixed_segments=mixed, min_overlap_s=0.25))
                continue
            assign_voices(blocks, audio, rate, "A", "B")
            labels = [b.get("tts_voice", "A") for b in blocks]
            matches = sum((label == "A") == (b["reference"] == blocks[0]["reference"])
                          for label, b in zip(labels, blocks))
            cases.append(dict(channel=channel, tracks=names, blocks=blocks,
                              errors=min(matches, len(labels) - matches),
                              fallback=sum("tts_voice" not in b for b in blocks),
                              switches=sum(a != b for a, b in zip(labels, labels[1:]))))
    return dict(meta=run_meta(method="segment_vs_word_pitch" if word_split else "pitch_medians",
                              ollama="unused",
                              models="Whisper small cuda float16" if whisper else "none",
                              faster_whisper=version("faster-whisper") if whisper else None,
                              ctranslate2=version("ctranslate2") if whisper else None),
                settings=dict(clip_s=CLIP_SECONDS, switch_tolerance_s=SWITCH_TOLERANCE,
                              asr_temperature=0.0) if word_split else None,
                sha256=hashes, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--whisper", action="store_true")
    mode.add_argument("--word-split", action="store_true")
    args = parser.parse_args()
    output = "speaker_word_split" if args.word_split else (
        "speaker_segments" if args.whisper else "speaker_eval")
    Path(f"reports/{output}.json").write_text(
        json.dumps(evaluate(args.whisper or args.word_split, args.word_split),
                   indent=2, ensure_ascii=False), encoding="utf-8")
