"""Сверка ручных смен с архивом 24 декабря и входом трекера WhisperWindows."""

import json
import sys
import wave
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nir.runmeta import run_meta
from runs.speaker_study_20261224.bench.score import changes, match, read, sha


LABELS = Path("data/annotations/kiwi_20261224_speakers.json")
ARCHIVE = Path("runs/speaker_study_20261224/reports/runs.json")
TOLERANCE = 0.5
GROUPS = {"main": {"main"}, "brief": {"brief", "return"},
          "resumption": {"resumption"}, "intro_end": {"intro_end"}}
SKIP = {"start", "laughter", "unclear"}


def compare(track, predictions):
    intervals = track["intervals"]
    starts = [row["start_s"] for row in intervals]
    if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= track["duration_s"]:
        raise ValueError("Нарушена последовательность интервалов")
    times = [event["t"] for event in predictions]
    if times != sorted(times):
        raise ValueError("Нарушен порядок переключений")
    kinds = set().union(*GROUPS.values())
    if intervals[0]["kind"] != "start" or any(row["kind"] not in kinds | SKIP for row in intervals):
        raise ValueError("Неизвестный тип границы")
    marked = [row for row in intervals if row["kind"] in kinds]
    refs = [row["start_s"] for row in marked]
    pairs = dict(match(refs, times, TOLERANCE))
    result = dict(events=predictions)
    for group, members in GROUPS.items():
        ids = [i for i, row in enumerate(marked) if row["kind"] in members]
        result[group] = dict(
            hits=sum(i in pairs for i in ids), references=len(ids),
            matched=[dict(ref_s=refs[i], prediction_s=times[pairs[i]], delta_s=round(times[pairs[i]]-refs[i], 4))
                     for i in ids if i in pairs],
            missed_s=[refs[i] for i in ids if i not in pairs])
    uncertain = [(row["start_s"], end) for row, end in zip(intervals, starts[1:] + [track["duration_s"]])
                 if row.get("untimed_replies") or row["kind"] in {"laughter", "unclear"}]
    extra = [t for j, t in enumerate(times) if j not in pairs.values()]
    result["unscored_s"] = [t for t in extra if any(a <= t < b for a, b in uncertain)]
    result["other_unpaired_s"] = [t for t in extra if t not in result["unscored_s"]]
    return result


def totals(tracks, source):
    """Суммируем совпадения после раздельного сопоставления по каждому WAV."""
    rows = [track[source] for track in tracks.values()]
    summary = {}
    for method in rows[0]:
        scores = [row[method] for row in rows]
        counts = summary[method] = {}
        for group in GROUPS:
            hits = sum(s[group]["hits"] for s in scores)
            refs = sum(s[group]["references"] for s in scores)
            counts[group] = dict(hits=hits, references=refs, missed=refs-hits)
        counts["unscored"] = sum(len(s["unscored_s"]) for s in scores)
        counts["other_unpaired"] = sum(len(s["other_unpaired_s"]) for s in scores)
    return summary


def archived(track, raw):
    if raw["sha256"] != track["sha256"]:
        raise ValueError("В архиве другой WAV")
    results = {}
    for run in raw["runs"]:
        if run["queue"]["dropped_windows"]:
            raise ValueError("В архиве потеряны окна")
        for first in (False, True) if run["method"] == "pitch" else (False,):
            name = run["method"] + ("_first_only" if first else "")
            events = changes(run["windows"], first_only=first)
            if name in results and results[name]["events"] != events:
                raise ValueError("Разные переключения в повторах")
            results[name] = compare(track, events)
    return results


def replay(track, model, seconds, segmentation_model=""):
    from recordings.kiwi_grc_stages import SpeechSession, WhisperWindows

    session = SpeechSession(asr_language="en", segmentation_model=segmentation_model)
    block = WhisperWindows(chunk_sec=seconds, session=session)
    block.model = model
    windows, events = [], []
    previous = None
    tracker = block.speaker_tracker
    with wave.open(track["file"], "rb") as wav:
        rate = wav.getframerate()
        block.set_input_rate(rate)
        if wav.getnchannels() not in (1, 2) or wav.getsampwidth() != 2:
            raise ValueError("Нужен WAV PCM16 с одним или двумя каналами")
        if abs(wav.getnframes() / rate - track["duration_s"]) > 0.5 / rate:
            raise ValueError("Длина разметки не совпадает с WAV")
        while wav.tell() < wav.getnframes():
            offset = wav.tell() / rate
            samples = np.frombuffer(wav.readframes(block.chunk_len), dtype="<i2").astype(np.float32) / 32768
            if wav.getnchannels() == 2:
                samples = samples.reshape(-1, 2).mean(axis=1)
            block.chunk_idx += 1
            block._window_stats = {}
            # Запоминаем слова после проверки начала окна, до назначения голосов.
            with patch.object(tracker, "word_splitter", wraps=tracker.word_splitter) as split:
                frame = block._recognize_window(samples)
            segments = split.call_args.args[0] if split.called else []
            words = [[round(offset+w.start, 3), round(offset+w.end, 3), w.word.strip(), round(w.probability, 3)]
                     for seg in segments for w in seg.words or ()]
            spans = []
            if frame:
                voice = frame["first_voice"]
                for item in frame["timeline"]:
                    if item["type"] != "speech":
                        continue
                    voice = item.get("tts_voice", voice)
                    start = round(offset+item["start"], 3)
                    if previous is not None and previous != voice:
                        events.append(dict(t=start, seq=block.chunk_idx, within=bool(spans), voice=voice))
                    previous = voice
                    spans.append(dict(start_s=start, end_s=round(offset+item["end"], 3),
                                      voice=voice, text=item["text"]))
            windows.append(dict(start_s=offset, samples=len(samples), words=words, spans=spans))
            if frame and segmentation_model:
                windows[-1]["segmentation"] = tracker.decision
    return dict(**compare(track, events), windows=windows, sample_rate_hz=rate, window_s=seconds)


def main():
    from faster_whisper import WhisperModel
    from gnuradio import gr

    archive = read(ARCHIVE)
    if archive["window_s"] != 4:
        raise ValueError("Нужен архив четырёхсекундных окон")
    model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    meta = run_meta(method="manual_speaker_boundaries", whisper="small", device=model.model.device,
                    compute_type=model.model.compute_type, gnuradio=gr.version(), language="en",
                    faster_whisper=version("faster-whisper"), ctranslate2=version("ctranslate2"),
                    ollama="unused", archive=archive["meta"],
                    sha256={str(p): sha(p) for p in (LABELS, ARCHIVE, "bench/radio_speaker_manual.py",
                            "runs/speaker_study_20261224/bench/score.py", "recordings/kiwi_grc_stages.py",
                            "recordings/realtime_ai_receiver.py", "nir/speaker_pitch.py")})
    tracks = {}
    for name, track in read(LABELS)["tracks"].items():
        if sha(track["file"]) != track["sha256"]:
            raise ValueError("Изменился исходный WAV")
        tracks[name] = dict(file=track["file"], sha256=track["sha256"],
                            archive_4s=archived(track, archive["tracks"][name]),
                            replay={f"pitch_{s}s": replay(track, model, s) for s in (4, 8)})
    return dict(meta=meta, tolerance_s=TOLERANCE, tracks=tracks,
                totals={source: totals(tracks, source) for source in ("archive_4s", "replay")},
                policy="One-to-one per file, maximize hits then minimize absolute time error. Main transitions, brief entry/return, resumption after laughter and end of intro scored separately. Unpaired events during laughter, unclear audio or untimed replies are unscored. No speaker identity or overlap scoring.",
                replay="Sequential WAV chunks through WhisperWindows._recognize_window only, including final partial window. No pacing, restoration, translation or TTS.",
                word_columns=["start_s", "end_s", "text", "probability"])


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = main()
    Path("reports/radio_speaker_manual.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
