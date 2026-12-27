"""Контроль смены и сохранения голосов в последовательных окнах GNU Radio."""

import argparse
from contextlib import redirect_stdout
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
from gnuradio import gr
from scipy.signal import resample_poly

from bench.stream_restore_tts_eval import AUDIO_RATE, OLLAMA_MODEL, OLLAMA_URL, VOICE, replay
from nir.llm import ollama_chat
from nir.runmeta import ollama_version, run_meta
from nir.speaker_pitch import phrase_pitch
from recordings.windows_tts import synthesize


def control_input():
    # Исходные роли известны до распознавания. Разница высоты задаётся
    # ресемплированием одной локальной озвучки.
    turns = (
        ("A", .20, "First speaker checking the radio channel.", 5, 4),
        ("B", 4.20, "This is the second speaker continuing the radio test across the "
         "window boundary and keeping the same voice until the end of the sentence.", 4, 5),
        ("A", 12.20, "First speaker speaking again to finish the radio check.", 5, 4),
    )
    samples = np.empty(0, dtype=np.float32)
    reference = []
    for role, onset, text, up, down in turns:
        pcm = synthesize([dict(type="speech", text=text)], VOICE).astype(np.float32) / 32768
        pcm = resample_poly(pcm, up, down)
        first = max(len(samples), round(onset * AUDIO_RATE))
        samples = np.pad(samples, (0, first - len(samples)))
        samples = np.concatenate((samples, pcm))
        reference.append(dict(role=role, start_s=first / AUDIO_RATE,
                              end_s=len(samples) / AUDIO_RATE, source_pitch_hz=phrase_pitch(pcm, AUDIO_RATE)))
    return samples, reference


def evaluate(second_voice):
    from faster_whisper import WhisperModel

    samples, reference = control_input()
    ollama_chat(OLLAMA_URL, OLLAMA_MODEL, "", "Reply only with OK.", temperature=0, timeout=90)
    model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    trial = replay(samples, model, 4, second_voice)
    matches = []
    for window in trial["windows"]:
        elapsed = (window["sequence"] - 1) * 4
        for span in window["speech_voice_spans"]:
            if span["restored_gap"]:
                continue
            start = elapsed + span["start_s"]
            end = elapsed + span["end_s"]
            overlaps = [max(0, min(end, turn["end_s"]) - max(start, turn["start_s"]))
                        for turn in reference]
            i = int(np.argmax(overlaps))
            if overlaps[i] >= .15:
                role = reference[i]["role"]
                matches.append(dict(window=window["sequence"], start_s=start, end_s=end,
                                    reference=role, voice=span["voice"],
                                    correct=span["voice"] == (VOICE if role == "A" else second_voice)))
    return dict(meta=run_meta(method="gnuradio_streaming_speaker_control", gnuradio=gr.version(),
                              ollama=ollama_version(OLLAMA_URL), ollama_model=OLLAMA_MODEL,
                              whisper="small", faster_whisper=version("faster-whisper"),
                              ctranslate2=version("ctranslate2"), compute_type=model.model.compute_type,
                              source="synthetic English speech, two pitch ranges",
                              voice_a=VOICE, voice_b=second_voice),
                window_s=4, reference=reference, aligned_spans=matches, trial=trial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--second-voice", default="Microsoft Irina Desktop")
    parser.add_argument("--out", type=Path, default=Path("reports/kiwi_live_speakers_control.json"))
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = evaluate(args.second_voice)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
