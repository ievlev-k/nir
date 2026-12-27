"""Парная проверка голосов на эфирной беседе и коротком диалоге А–Б–А."""
import hashlib
import json
import logging
from importlib.metadata import version
from pathlib import Path

from nir.asr import transcribe_audio
from nir.audio_io import decode_audio_to_pcm
from nir.cli import build_arg_parser
from nir.losses import build_timeline, make_gap_classifier
from nir.timeline import collapse_repeats_in_timeline, merge_duplicates
from nir.runmeta import run_meta
from nir.speaker_pitch import make_word_splitter


def compare(path, size, offset=0.0):
    log = logging.getLogger(__name__)
    args = build_arg_parser().parse_args([path, "--whisper-size", size])
    _, segments, _ = transcribe_audio(args, log)
    pcm, rate = decode_audio_to_pcm(path)
    detector = make_gap_classifier(path, log, margin=args.gap_margin, decoded=(pcm, rate))
    result = dict(path=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                  whisper=size, timestamp_offset_s=offset)
    for mode, link in (("before", False), ("after", True)):
        split = make_word_splitter(segments, pcm, rate, "A", "B", link_continuations=link)
        timeline = build_timeline(segments, args.pause_gap, args.segment_conf, args.word_conf,
                                    log, gap_classifier=detector, inner_loss_min=args.inner_loss,
                                    speaker_split=split)
        timeline, _ = collapse_repeats_in_timeline(timeline, log)
        result[mode] = [dict(start=round(b["start"] + offset, 2), end=round(b["end"] + offset, 2),
                             text=b["text"], voice=b.get("tts_voice", "A"))
                        for b in merge_duplicates(timeline) if b["type"] == "speech"]
    return result


if __name__ == "__main__":
    root = Path("reports")
    air = json.loads((root / "air_dialogue_voices.json").read_text(encoding="utf-8"))
    demo = json.loads((root / "speaker_tts_smoke.json").read_text(encoding="utf-8"))
    report = dict(meta=run_meta(method="word_pitch_continuation", faster_whisper=version("faster-whisper"),
                                models="large-v3 and small, cuda float16", ollama="unused"),
                  reference_air=air["reference"],
                  air_excerpt=compare(air["excerpt"]["path"], "large-v3", air["excerpt"]["start_s"]),
                  air_full=compare(air["source"], "large-v3"),
                  synthetic=compare(demo["input"]["path"], "small"))
    (root / "speaker_continuity.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)
                                                  + "\n", encoding="utf-8")
