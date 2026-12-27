"""Проверить защиту стыка при подставленной смене высоты голоса."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nir.audio_io import decode_audio_to_pcm
from nir.runmeta import run_meta
from nir.speaker_pitch import StreamingSpeakerTracker
from nir.speaker_timbre import TimbreSpeakerTracker, load_speaker_embedding


def evaluate(source, model):
    rate = 16000
    pcm, _ = decode_audio_to_pcm(str(source), target_sr=rate)
    audio = pcm.astype(np.float32) / 32768
    if len(audio) < 44 * rate:
        raise ValueError("Нужна полная запись «Универ на англе»")
    embedding = load_speaker_embedding(model)
    words = [SimpleNamespace(word=" word", start=i / 4, end=(i+1) / 4, probability=1.)
             for i in range(16)]
    segments = [SimpleNamespace(words=words, start=0., end=4.)]
    pitch_a, pitch_b = 285.7143, 103.2301

    def assign(tracker, samples, pitch):
        with patch("nir.speaker_pitch._word_pitches", return_value=dict.fromkeys(map(id, words), pitch)), \
                patch("nir.speaker_pitch._interval_pitch", return_value=pitch):
            split = tracker.word_splitter(segments, samples, rate)
        return [voice for _, voice in split(words)]

    trials = []
    for boundary, known, expected in ((16, False, "A"), (36, True, "A"), (40, True, "B")):
        baseline = StreamingSpeakerTracker("A", "B")
        guarded = TimbreSpeakerTracker("A", "B", embedding)
        for tracker in (baseline, guarded):
            tracker.profiles = {"A": pitch_a}
            if known:
                tracker.profiles["B"] = pitch_b
        left = audio[(boundary - 4) * rate:boundary * rate]
        right = audio[boundary * rate:(boundary + 4) * rate]
        trials.append(dict(boundary_s=boundary, second_pitch_profile_already_known=known,
                           expected_role_after=expected,
                           pitch_assignments=[assign(baseline, left, pitch_a), assign(baseline, right, pitch_b)],
                           guarded_assignments=[assign(guarded, left, pitch_a), assign(guarded, right, pitch_b)],
                           decision=guarded.decision))
    return dict(meta=run_meta(method="speaker_boundary_pitch_estimate_injection",
                              sherpa_onnx=version("sherpa-onnx"), speaker_embedding=model.name,
                              speaker_embedding_sha256=sha256(model.read_bytes()).hexdigest()),
                source=dict(path=source.as_posix(), sha256=sha256(source.read_bytes()).hexdigest()),
                window_s=4,
                settings=dict(input="unmodified waveform, fixed word intervals, no ASR or TTS",
                              injected_pitch_hz=[pitch_a, pitch_b],
                              continuation_score=TimbreSpeakerTracker.boundary_same, audio_recorded=False),
                trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="полная запись «Универ на англе»")
    parser.add_argument("--speaker-embedding-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.input, args.speaker_embedding_model)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
