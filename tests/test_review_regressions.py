"""Регрессии ревью: без GPU, сети и установленного GNU Radio."""

from dataclasses import dataclass
import importlib.util
import logging
from pathlib import Path
import queue
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nir import llm, pipeline as p, synthesis

LOG = logging.getLogger("review-tests")
LOG.addHandler(logging.NullHandler())


def load_receiver():
    # Подменяется только оболочка GNU Radio; методы ИИ-блока — настоящие.
    class SyncBlock:
        def __init__(self, **kwargs):
            pass

    gnuradio = SimpleNamespace(gr=SimpleNamespace(sync_block=SyncBlock),
                               analog=None, audio=None, blocks=None, filter=None)
    spec = importlib.util.spec_from_file_location(
        "review_receiver", ROOT / "recordings" / "realtime_ai_receiver.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"gnuradio": gnuradio}):
        spec.loader.exec_module(module)
    return module


class ReviewRegressions(unittest.TestCase):
    def test_streaming_windows_own_their_samples_after_rate_change(self):
        block = load_receiver().AIRestoreBlock(model=object(), sample_rate=10, chunk_sec=.5)
        block.set_input_rate(8)
        source = np.arange(11, dtype=np.float32)
        for chunk in (source[:1], source[1:3], source[3:]):
            block.work([chunk], [])
        source.fill(-1)
        self.assertEqual(block.flush(min_sec=0), 3)
        pieces = [block.queue.get_nowait()[2] for _ in range(3)]
        self.assertEqual([len(x) for x in pieces], [4, 4, 3])
        np.testing.assert_array_equal(np.concatenate(pieces), np.arange(11))

    def test_numeric_commands_are_not_merged(self):
        for first, second in [("1500", "2500"), ("123.45", "123.55"),
                              ("AB123", "AB124"), ("AB-123", "CD-123"),
                              ("AB/123", "CD/123"), ("-15", "+15"), ("1500", "")]:
            with self.subTest(first=first, second=second):
                a = f"Descend to altitude {first} metres"
                b = " ".join(f"Descend to altitude {second} metres".split())
                timeline = [{"type": "speech", "text": a},
                            {"type": "pause", "duration": 3.0},
                            {"type": "speech", "text": b}]
                self.assertEqual(p.merge_duplicates(timeline), timeline)
                self.assertEqual(p.collapse_internal_repeats(a + " " + b), a + " " + b)

    def test_true_numeric_repeats_still_collapse(self):
        text = "Descend to altitude 1500 metres"
        self.assertEqual(p.collapse_internal_repeats(text + " " + text), text)
        self.assertEqual(len(p.merge_duplicates([
            {"type": "speech", "text": text},
            {"type": "speech", "text": text + "."}])), 1)

    def test_repeat_filler_cannot_erase_a_number(self):
        text = "Climb and maintain 1500 Climb and maintain"
        self.assertEqual(p.collapse_internal_repeats(text), text)

    def test_inner_hole_requires_signal_evidence(self):
        words = [SimpleNamespace(word=" one", probability=.95, start=0., end=1.),
                 SimpleNamespace(word=" two", probability=.95, start=5., end=6.)]
        self.assertEqual(p.find_inner_losses(words, .4, 1.), [])
        self.assertEqual(p.find_inner_losses(words, .4, 1., lambda a, b: True),
                         [(1., 5., "hole")])

    def fill(self, response):
        timeline = [{"type": "speech", "text": "Борт AB123, продолжайте снижение."},
                    {"type": "lost", "duration": 3., "start": 1., "end": 4.},
                    {"type": "speech", "text": "Ожидайте дальнейших указаний."}]
        with patch.object(llm, "chat", return_value=response):
            result, filled = p.restore_gaps_with_llm("local", "model", timeline, "", LOG)
        return timeline, result, filled

    def test_gap_explanation_without_marker_is_rejected(self):
        original, result, filled = self.fill("Недостаточно данных для восстановления текста.")
        self.assertEqual((result, filled), (original, 0))

    def test_gap_cannot_invent_numeric_command(self):
        for response in ["Снижайтесь до 2500 метров.", "Борт AB124, продолжайте полёт."]:
            original, result, filled = self.fill(p.GAP_FILL_MARKER + "\n" + response)
            self.assertEqual((result, filled), (original, 0))

    def test_gap_accepts_marked_text_and_known_callsign(self):
        for text in ["Далее следуйте по установленному маршруту.",
                     "Борт AB123, сохраняйте текущий курс."]:
            _, result, filled = self.fill("### ВОССТАНОВЛЕНО ###\n" + text)
            self.assertEqual(filled, 1)
            self.assertTrue(result[1]["restored_gap"])
            self.assertEqual(result[1]["text"], text)

    def test_gap_refusal_preserves_original_interval(self):
        for refusal in ["НЕТ", "Невозможно восстановить содержание без контекста.",
                        "Cannot recover missing speech from this context."]:
            original, result, filled = self.fill(p.GAP_FILL_MARKER + "\n" + refusal)
            self.assertEqual((result, filled), (original, 0))

    def test_timing_modes_use_identical_targets(self):
        translated = [{"type": "speech", "text": "Первая фраза."},
                      {"type": "speech", "text": "Вторая фраза."}]
        source = [dict(translated[0], start=0., end=2.),
                  dict(translated[1], start=4., end=6.)]
        errors = []
        for mode in ("none", "global", "per_block"):
            args = p.build_arg_parser().parse_args(["unused.wav"])
            args.no_timing_align = mode == "none"
            args.per_block_timing = mode == "per_block"
            args.no_shorten = True
            args.keep_intermediate = False
            renderer = AsyncMock(return_value=(np.ones(10, dtype=np.int16), 8., [4., 4.]))
            with patch.object(synthesis, "render_timeline", renderer), \
                    patch.object(synthesis, "encode_pcm_to_mp3"):
                run = p.synthesize_speech(args, None, translated, source, 10., [], [],
                                          "unused.mp3", "unused", "", LOG)
            errors.append(run["per_block_error_pct"])
        self.assertEqual(errors, [20., 20., 20.])

    def test_realtime_synthesis_preserves_explicit_silence(self):
        receiver = load_receiver()
        block = receiver.AIRestoreBlock(model=object())
        block.voice, block.log = "voice", LOG
        block.sample_rate, block.chunk_idx = p.TTS_SAMPLE_RATE, 1
        block.out_queue = queue.Queue()
        timeline = [{"type": "speech", "text": "Раз"},
                    {"type": "pause", "duration": .5},
                    {"type": "speech", "text": "Два"},
                    {"type": "lost", "duration": 1.}]
        pcm = np.full(p.TTS_SAMPLE_RATE, 1000, dtype=np.int16)
        with patch.object(synthesis, "synth_block_to_file", new=AsyncMock()) as synth, \
                patch.object(synthesis, "decode_mp3_to_pcm", return_value=pcm):
            block._synthesize(timeline)
        out = block.out_queue.get_nowait()
        self.assertEqual(synth.await_count, 2)
        self.assertEqual(len(out), int(3.5 * p.TTS_SAMPLE_RATE))
        self.assertTrue(np.all(out[p.TTS_SAMPLE_RATE:int(1.5 * p.TTS_SAMPLE_RATE)] == 0))
        self.assertTrue(np.all(out[-p.TTS_SAMPLE_RATE:] == 0))

    def test_realtime_preserves_silence_only_timeline(self):
        receiver = load_receiver()
        block = receiver.AIRestoreBlock(model=object())
        block.voice, block.log = "voice", LOG
        block.sample_rate, block.chunk_idx = 16000, 1
        block.out_queue = queue.Queue()
        block._synthesize([{"type": "lost", "duration": .5}])
        out = block.out_queue.get_nowait()
        self.assertEqual(len(out), 8000)
        self.assertTrue(np.all(out == 0))

    def test_realtime_recovery_preserves_speech_when_llm_returns_only_gaps(self):
        receiver = load_receiver()
        block = receiver.AIRestoreBlock(model=object(), collect_window_stats=True)
        timeline = [{"type": "speech", "text": "Good evening."}]
        response = p.RESTORE_MARKER + "\nБЛОК 0: [[ПРОПУСК 2.3с]]"
        with patch.object(receiver, "chat", return_value=response):
            self.assertEqual(block._restore_with_llm("local", timeline, [], []), timeline)
        self.assertEqual(block._window_stats["recovery_fallback"], "candidate_removed_all_speech")

    def test_realtime_separate_output_finishes_pcm_after_last_input(self):
        receiver = load_receiver()
        block = receiver.AIRestoreBlock(model=object(), sample_rate=10, chunk_sec=.4,
                                         separate_audio_output=True, collect_window_stats=True)
        block._publish_audio(np.arange(1, 6, dtype=np.float32))
        block.work([np.zeros(6, dtype=np.float32)], [])
        self.assertEqual(block.queue_stats()["received_windows"], 1)
        self.assertEqual(len(block.buffer), 2)
        self.assertEqual(block.output_samples, 0)

        first = np.empty(3, dtype=np.float32)
        last = np.empty(3, dtype=np.float32)
        self.assertEqual(block.write_audio(first), 3)
        self.assertEqual(block.output_blocks_completed, 0)
        self.assertEqual(block.write_audio(last), 2)
        self.assertEqual(block.output_blocks_completed, 1)
        self.assertEqual(block.output_samples, 5)
        np.testing.assert_array_equal(np.concatenate([first, last]), [1, 2, 3, 4, 5, 0])

    def test_realtime_eof_tail_waits_for_a_full_queue_and_flushes_once(self):
        receiver = load_receiver()
        block = receiver.AIRestoreBlock(model=object(), sample_rate=10, chunk_sec=.4,
                                         max_pending_windows=1, collect_window_stats=True)
        block.work([np.arange(5, dtype=np.float32)], [])
        put = block.queue.put
        waiting = threading.Event()
        flushed = []

        def wait_for_queue_slot(window):
            waiting.set()
            put(window)

        with patch.object(block.queue, "put", side_effect=wait_for_queue_slot):
            thread = threading.Thread(target=lambda: flushed.append(
                block.flush(min_sec=0, wait_for_slot=True)), daemon=True)
            thread.start()
            self.assertTrue(waiting.wait(timeout=2))
            first = block.queue.get_nowait()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())

        last = block.queue.get_nowait()
        self.assertEqual((first[0], last[0]), (1, 2))
        np.testing.assert_array_equal(first[2], [0, 1, 2, 3])
        np.testing.assert_array_equal(last[2], [4])
        self.assertEqual(flushed, [1])
        self.assertEqual(block.flush(min_sec=0, wait_for_slot=True), 0)
        self.assertEqual(block.queue_stats()["dropped_windows"], 0)

    def test_realtime_vad_onset_requires_voice_and_an_aligned_word_anchor(self):
        receiver = load_receiver()

        @dataclass
        class Segment:
            start: float
            text: str
            words: list

        def word(text, start, end):
            return SimpleNamespace(word=" " + text, start=start, end=end, probability=.95)

        prefix = [word("Yes,", .05, .45), word("but", .57, .81)]
        anchor = [word("I", .93, 1.0), word("can", 1.0, 1.2), word("hear", 1.2, 1.4)]
        original = Segment(.98, " I can hear", anchor)
        info = SimpleNamespace(duration=4.0, duration_after_vad=3.0, language="en")
        for pitch, replay, accepted in [
                (None, prefix + anchor, []),
                (210., prefix + [word("we", .93, 1.0), *anchor[1:]], []),
                (210., prefix + anchor, prefix)]:
            with self.subTest(pitch=pitch, accepted=bool(accepted)):
                retry = Mock(return_value=([Segment(0., "", replay)], None))
                block = receiver.AIRestoreBlock(model=SimpleNamespace(transcribe=retry))
                segments = [original]
                with patch.object(receiver, "phrase_pitch", return_value=pitch):
                    restored = block._recover_vad_onset(np.zeros(64000), segments, info)
                self.assertEqual(restored, accepted)
                self.assertEqual(retry.call_count, int(pitch is not None))
                self.assertEqual(segments[0].words, accepted + anchor)
                self.assertEqual(segments[0].start, .05 if accepted else .98)


if __name__ == "__main__":
    unittest.main()
