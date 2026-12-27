"""Проверки идей 7.2 и 7.3 без сети, GPU и GNU Radio."""

import copy
import io
import json
from pathlib import Path
import sys
import threading
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nir import llm, pipeline as p, translation, synthesis
from nir.timeline_protocol import (identify_blocks, parse_structured_timeline,
                                   protocol_blocks, timing_targets_by_id)
from test_review_regressions import load_receiver, LOG


class StructuredTimelineTests(unittest.TestCase):
    def setUp(self):
        self.timeline = identify_blocks([
            dict(type="speech", text="Первая фраза", start=0., end=2., filled=True),
            dict(type="pause", duration=3.),
            dict(type="lost", duration=2., start=5., end=7.),
            dict(type="speech", text="Последняя фраза", start=7., end=9.)])
        self.blocks = protocol_blocks(self.timeline)

    def reply(self, blocks=None):
        return json.dumps({"blocks": self.blocks if blocks is None else blocks})

    def test_ids_remain_stable_and_source_is_not_mutated(self):
        original = [dict(type="speech", text="test"),
                    dict(type="speech", text="test", block_id="b0000")]
        identified = identify_blocks(original)
        self.assertNotIn("block_id", original[0])
        self.assertEqual(identify_blocks(identified), identified)
        self.assertNotEqual(identified[0]["block_id"], identified[1]["block_id"])

    def test_preserves_original_metadata(self):
        self.blocks[0]["text"] = "Исправленная фраза"
        result = parse_structured_timeline(self.reply(), self.timeline)
        self.assertEqual(result[0]["start"], 0.)
        self.assertEqual(result[0]["end"], 2.)
        self.assertTrue(result[0]["filled"])
        self.assertEqual(self.timeline[0]["text"], "Первая фраза")

    def test_rejects_loss_reordering_and_duplicate_ids(self):
        variants = [self.blocks[:-1], list(reversed(self.blocks)),
                    [self.blocks[0], self.blocks[0], *self.blocks[2:]]]
        for blocks in variants:
            with self.subTest(blocks=blocks), self.assertRaises(ValueError):
                parse_structured_timeline(self.reply(blocks), self.timeline)

    def test_rejects_changed_silence_and_forged_metadata(self):
        for index, key, value in [(1, "duration", 4.), (2, "type", "speech"),
                                  (0, "start", 99.), (1, "duration", True),
                                  (0, "text", "[[ПРОПУСК 3с]]"), (0, "text", " ")]:
            blocks = copy.deepcopy(self.blocks)
            blocks[index][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                parse_structured_timeline(self.reply(blocks), self.timeline)

    def test_invalid_model_reply_is_rejected(self):
        for raw in ["", "OK", "```json\n" + self.reply() + "\n```", "[]",
                    '{"blocks":[],"blocks":[]}']:
            with patch.object(llm, "chat", return_value=raw):
                self.assertIsNone(p.edit_structured_timeline(
                    "local", "model", self.timeline, "instruction", LOG))

    def test_native_ollama_request_enables_json_mode(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"message":{"content":"{}"}}'
        with patch.object(llm.urllib.request, "urlopen", return_value=response) as request:
            p.ollama_chat("http://local", "model", "", "prompt", 0., json_mode=True)
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["format"], "json")
        self.assertFalse(payload["think"])

    def test_gap_fill_preserves_id_and_interval(self):
        with patch.object(llm, "chat", return_value=p.GAP_FILL_MARKER + "\nСледуйте далее по маршруту"):
            result, filled = p.restore_gaps_with_llm("local", "model", self.timeline, "", LOG)
        self.assertEqual(filled, 1)
        self.assertEqual(result[2]["block_id"], self.timeline[2]["block_id"])
        self.assertEqual((result[2]["start"], result[2]["end"]), (5., 7.))
        self.assertEqual(timing_targets_by_id(self.timeline, result), [2., 2., 2.])

    def test_id_timing_does_not_use_block_position(self):
        source = [dict(self.timeline[0], end=1.), self.timeline[-1]]
        changed = [source[-1], source[0]]
        self.assertEqual(timing_targets_by_id(source, changed), [2., 1.])
        changed[0] = dict(changed[0], block_id="invented")
        self.assertIsNone(timing_targets_by_id(self.timeline, changed))

    def test_restore_and_verification_fall_back_without_losing_markers(self):
        args = p.build_arg_parser().parse_args(["unused.wav", "--structured-llm",
                                               "--no-gap-fill"])
        args.keep_intermediate = False
        marks = dict(pre_deduped=self.timeline, lost_fragments_detected=1,
                     unclear_words_detected=0)
        info = SimpleNamespace(language="ru")
        with patch.object(llm, "chat", return_value=self.reply(self.blocks[:-1])):
            result = p.restore_content(args, None, info, marks, "test", "", LOG)
        self.assertEqual(result["restored"], self.timeline)
        self.assertEqual(result["lost_filled"], 0)
        self.assertEqual(result["lost_remaining"], 1)

    def test_translation_and_verification_preserve_ids(self):
        args = p.build_arg_parser().parse_args(["unused.wav", "--structured-llm", "--no-warmup"])
        args.keep_intermediate = False
        with patch.object(llm, "chat", return_value=self.reply()), \
                patch.object(translation, "translation_quality_ok", return_value=True):
            result = p.translate_to_russian(args, "local", self.timeline, 0, "test", "", LOG)
        self.assertEqual(result["translated"], self.timeline)
        self.assertTrue(result["translation_passed_check"])

    def test_translation_retries_invalid_structure_then_keeps_source(self):
        args = p.build_arg_parser().parse_args(["unused.wav", "--structured-llm", "--no-warmup"])
        args.keep_intermediate = False
        with patch.object(llm, "chat", return_value=self.reply([])):
            result = p.translate_to_russian(args, "local", self.timeline, 0, "test", "", LOG)
        self.assertEqual(result["translated"], self.timeline)
        self.assertFalse(result["translation_passed_check"])

    def test_shortening_and_spoken_artifact_keep_ids(self):
        timeline = identify_blocks([
            dict(type="speech", text="Это первая очень длинная фраза", start=0., end=1.),
            dict(type="pause", duration=3.),
            dict(type="speech", text="Это вторая очень длинная фраза", start=4., end=5.)])
        blocks = protocol_blocks(timeline)
        blocks[0]["text"], blocks[2]["text"] = "Первая фраза", "Вторая фраза"
        args = p.build_arg_parser().parse_args(["unused.wav", "--structured-llm",
                                               "--per-block-timing"])
        renderer = AsyncMock(side_effect=[(np.zeros(10), 8., [4., 4.]),
                                          (np.zeros(10), 3., [1.5, 1.5]),
                                          (np.zeros(10), 2., [1., 1.])])
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(llm, "chat", return_value=json.dumps({"blocks": blocks})), \
                patch.object(synthesis, "render_timeline", renderer), \
                patch.object(synthesis, "encode_pcm_to_mp3"), \
                patch.object(translation, "translation_quality_ok", return_value=True):
            result = p.synthesize_speech(args, "local", timeline, timeline, 2., [3.], [],
                                        "unused.mp3", "test", tmp, LOG)
            spoken = json.loads(Path(tmp, "test_spoken_timeline.json").read_text(encoding="utf-8"))
        self.assertTrue(result["translation_shortened"])
        self.assertEqual([t["block_id"] for t in spoken], [t["block_id"] for t in timeline])
        self.assertEqual(spoken[1], timeline[1])
        self.assertEqual(result["per_block_error_pct"], 0.)

    def test_translation_keeps_source_language_context(self):
        receiver = load_receiver()
        model = Mock()
        model.transcribe.return_value = ([object()], SimpleNamespace(language="en"))
        block = receiver.AIRestoreBlock(model=model, translate=True, speak=False,
                                        use_llm=False, collect_window_stats=True)
        block._window_stats = {}
        source = [dict(type="speech", text="Radio check", start=0., end=1.)]
        translated = [dict(source[0], text="Проверка связи")]
        with patch.object(receiver, "build_timeline", return_value=source), \
                patch.object(block, "_translate_with_llm", return_value=translated):
            block._process_chunk(np.zeros(24000, dtype=np.float32), "local")
        self.assertEqual(block.prev_text, "Radio check")
        self.assertTrue(block._window_stats["translation_accepted"])

    def test_streaming_structured_reply_keeps_silence(self):
        receiver = load_receiver()
        block = receiver.AIRestoreBlock(model=object(), structured_llm=True)
        with patch.object(llm, "chat", return_value=self.reply()):
            restored = block._restore_with_llm("local", self.timeline, [3.], [2.])
            translated = block._translate_with_llm("local", restored, [3.], [2.])
        self.assertEqual(translated, self.timeline)
        with patch.object(llm, "chat", return_value=self.reply(self.blocks[:-1])):
            self.assertEqual(block._restore_with_llm("local", self.timeline, [3.], [2.]), self.timeline)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.receiver = load_receiver()

    def block(self, policy="drop_oldest", capacity=2):
        return self.receiver.AIRestoreBlock(model=object(), sample_rate=10,
                                            max_pending_windows=capacity, overload_policy=policy)

    def enqueue(self, block, count):
        for number in range(count):
            block._enqueue(np.full(10, number, dtype=np.float32))

    def test_drop_oldest_keeps_latest_windows_and_counts(self):
        block = self.block()
        self.enqueue(block, 5)
        self.assertEqual(block.queue.qsize(), 2)
        self.assertEqual(block.dropped_windows, 3)
        self.assertEqual(block._inflight, 2)
        self.assertEqual([block.queue.get_nowait()[0] for _ in range(2)], [4, 5])

    def test_drop_newest_keeps_first_windows(self):
        block = self.block("drop_newest")
        self.enqueue(block, 5)
        self.assertEqual(block.dropped_windows, 3)
        self.assertEqual(block._inflight, 2)
        self.assertEqual([block.queue.get_nowait()[0] for _ in range(2)], [1, 2])

    def test_inflight_includes_active_window_under_overload(self):
        block = self.block(capacity=1)
        self.enqueue(block, 1)
        active = block.queue.get_nowait()
        self.enqueue(block, 3)
        self.assertEqual(block._inflight, 2)
        block._process_chunk = Mock()
        with patch("sys.stdout", new=io.StringIO()):
            block._process_window(active, None)
            block._process_window(block.queue.get_nowait(), None)
        self.assertEqual(block._inflight, 0)
        self.assertEqual(block.queue.unfinished_tasks, 0)
        self.assertTrue(block.idle())

    def test_skipped_windows_reset_context(self):
        block = self.block(capacity=1)
        block.prev_text = "stale context"
        self.enqueue(block, 3)
        contexts = []
        block._process_chunk = lambda piece, client: contexts.append(block.prev_text)
        with patch("sys.stdout", new=io.StringIO()):
            block._process_window(block.queue.get_nowait(), None)
        self.assertEqual(contexts, [""])

    def test_failed_processing_does_not_leave_inflight_stuck(self):
        block = self.block()
        self.enqueue(block, 1)
        block.prev_text = "old context"
        block._process_chunk = Mock(side_effect=RuntimeError("test failure"))
        with patch("sys.stdout", new=io.StringIO()):
            block._process_window(block.queue.get_nowait(), None)
        self.assertTrue(block.idle())
        self.assertEqual(block.prev_text, "")

    def test_window_stats_report_result_and_failure_before_idle(self):
        block = self.receiver.AIRestoreBlock(model=object(), sample_rate=10,
                                            collect_window_stats=True)
        self.enqueue(block, 2)
        block._process_chunk = Mock(side_effect=[2, RuntimeError("test failure")])
        with patch("sys.stdout", new=io.StringIO()):
            block._process_window(block.queue.get_nowait(), None)
            block._process_window(block.queue.get_nowait(), None)
        self.assertTrue(block.idle())
        first, second = block.window_results
        self.assertEqual((first["sequence"], first["audio_s"], first["speech_segments"]), (1, 1, 2))
        self.assertIsNone(first["error"])
        self.assertIsNone(second["speech_segments"])
        self.assertEqual(second["error"], "test failure")
        for row in block.window_results:
            self.assertLessEqual(row["queued_at"], row["started_at"])
            self.assertLessEqual(row["started_at"], row["finished_at"])

    def test_wait_age_uses_monotonic_clock(self):
        block = self.block()
        with patch.object(self.receiver.time, "monotonic", return_value=10.):
            self.enqueue(block, 1)
        with patch.object(self.receiver.time, "monotonic", return_value=15.):
            self.assertEqual(block.queue_stats()["oldest_wait_s"], 5.)
            block._process_chunk = Mock()
            with patch("sys.stdout", new=io.StringIO()):
                block._process_window(block.queue.get_nowait(), None)
        self.assertEqual(block.queue_stats()["max_queue_wait_s"], 5.)

    def test_output_queue_is_also_bounded(self):
        for policy, expected in [("drop_oldest", [3, 4]), ("drop_newest", [0, 1])]:
            block = self.block(policy)
            for index in range(5):
                block._publish_audio(np.array([index]))
            self.assertEqual(block.dropped_output_blocks, 3)
            self.assertEqual([int(block.out_queue.get_nowait()[0]) for _ in range(2)], expected)

    def test_slow_handler_does_not_block_producer(self):
        block = self.block(capacity=2)
        self.enqueue(block, 1)
        started, finish = threading.Event(), threading.Event()

        def slow(piece, client):
            started.set()
            self.assertTrue(finish.wait(3))

        block._process_chunk = slow
        worker = threading.Thread(target=block._process_window,
                                  args=(block.queue.get_nowait(), None))
        with patch("sys.stdout", new=io.StringIO()):
            worker.start()
            try:
                self.assertTrue(started.wait(3))
                self.enqueue(block, 20)
                self.assertEqual(block.queue.qsize(), 2)
                self.assertEqual(block._inflight, 3)
                self.assertEqual(block.dropped_windows, 18)
            finally:
                finish.set()
                worker.join(3)
        self.assertFalse(worker.is_alive())

    def test_invalid_queue_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.block(capacity=0)
        with self.assertRaises(ValueError):
            self.block(policy="block_forever")


if __name__ == "__main__":
    unittest.main()
