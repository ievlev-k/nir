"""Сравнить назначения голосов на одном эфирном входе KiwiSDR."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly

from recordings.kiwi_live_am import receive


def reference_spans(samples, segmentation, embedding):
    import sherpa_onnx

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation)),
            num_threads=1),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(embedding), num_threads=1),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=0.5),
        min_duration_on=0.3, min_duration_off=0.5)
    diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
    result = diarizer.process(resample_poly(samples, 2, 3))
    return [dict(start_s=s.start, end_s=s.end, speaker=s.speaker)
            for s in result.sort_by_start_time()]


def side_speaker(spans, start, end):
    durations = {}
    for span in spans:
        overlap = max(0, min(span["end_s"], end) - max(span["start_s"], start))
        role = span["speaker"]
        durations[role] = durations.get(role, 0) + overlap
    support = sorted(durations.items(), key=lambda item: item[1], reverse=True)
    if support and support[0][1] >= 0.40 and (len(support) == 1 or support[1][1] <= 0.08):
        return support[0][0]
    return None


def check_edges(windows, reference, window_s):
    edges = []
    for left, right in zip(windows, windows[1:]):
        if right["sequence"] != left["sequence"] + 1:
            continue
        end = [s for s in left["speech_voice_spans"]
               if not s["restored_gap"] and s["end_s"] is not None and s["end_s"] >= window_s - .5]
        start = [s for s in right["speech_voice_spans"]
                 if not s["restored_gap"] and s["start_s"] is not None and s["start_s"] <= .5]
        pitch_left = left.get("speaker_timbre", {}).get("pitch_roles", [])
        pitch_right = right.get("speaker_timbre", {}).get("pitch_roles", [])
        if not (end and start and pitch_left and pitch_right):
            continue
        t = left["sequence"] * window_s
        before = side_speaker(reference, t - .95, t - .30)
        after = side_speaker(reference, t + .30, t + .95)
        same = before == after if before is not None and after is not None else None
        edges.append(dict(time_s=t, reference_before=before, reference_after=after,
                          reference_same=same, pitch_same=pitch_left[-1] == pitch_right[0],
                          timbre_same=end[-1]["voice"] == start[0]["voice"]))
    return dict(edges=edges, checked_edges=len(edges),
                scored_edges=sum(e["reference_same"] is not None for e in edges),
                pitch_agreement=sum(e["reference_same"] == e["pitch_same"] for e in edges),
                timbre_agreement=sum(e["reference_same"] == e["timbre_same"] for e in edges))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kiwiclient", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--seconds", type=float, default=48)
    parser.add_argument("--speaker-embedding-model", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--reference-embedding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.kiwiclient, args.speaker_embedding_model, args.segmentation, args.reference_embedding):
        if not path.is_file():
            parser.error(f"Не найден файл {path}")
    if not 0 < args.seconds <= 120:
        parser.error("Для акустической проверки в памяти укажите от 0 до 120 с")
    vars(args).update(port=8073, frequency_khz=1089, out_wav=None, asr=False,
                      restore_tts=True, play=False, tts_voice="Microsoft Zira Desktop",
                      second_voice="Microsoft Irina Desktop", ollama_model="qwen2.5:7b",
                      chunk_sec=4., whisper_size="small", compute_type="float16")
    parts = []
    with redirect_stdout(sys.stderr):
        report = receive(args, inspect_demodulated=lambda audio: parts.append(audio.copy()))
        samples = np.concatenate(parts)
        parts.clear()
        assert report["audio_sample_rate_hz"] == 24000
        spans = reference_spans(samples, args.segmentation, args.reference_embedding)
    report["acoustic_review"] = dict(audio_recorded=False, model=args.reference_embedding.name,
                                     model_sha256=sha256(args.reference_embedding.read_bytes()).hexdigest(),
                                     segmentation_sha256=sha256(args.segmentation.read_bytes()).hexdigest(),
                                     reference_spans=spans, sample_count=len(samples))
    report["boundary_review"] = check_edges(report["asr"]["windows"], spans, args.chunk_sec)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
