"""Регрессии оценки потерь и восстановления на одном интервале."""

import json
import logging
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nir.local_recovery import fragment_text, score_gap_fills, score_localization
from nir import llm, pipeline


class LocalRecoveryTests(unittest.TestCase):
    def test_marker_outside_damage_is_a_false_alarm(self):
        score = score_localization((10, 14), [dict(start=15, end=19)])
        self.assertEqual(score["temporal_recall"], 0)
        self.assertTrue(score["missed_event"])
        self.assertEqual(score["false_events"], 1)

    def test_overlapping_markers_do_not_double_count_time(self):
        score = score_localization((10, 14), [dict(start=9, end=13), dict(start=11, end=15)])
        self.assertEqual(score["overlap_s"], 4)
        self.assertEqual(score["predicted_s"], 6)
        self.assertEqual(score["temporal_recall"], 1)
        self.assertAlmostEqual(score["temporal_iou"], 4 / 6, places=5)
        self.assertEqual(score["false_events"], 1)
        self.assertFalse(score["missed_event"])

    def test_controls_have_only_false_alarms(self):
        score = score_localization(None, [dict(start=1, end=2)])
        self.assertEqual(score["false_alarm_s"], 1)
        self.assertEqual(score["false_events"], 1)
        self.assertIsNone(score["temporal_recall"])
        self.assertFalse(score["missed_event"])
        self.assertTrue(score_localization((1, 2), [])["missed_event"])

    def test_iou_at_threshold_matches_despite_float_rounding(self):
        score = score_localization((12.6, 16.6), [dict(start=12.6, end=14.6)])
        self.assertEqual(score["best_gap_iou"], 0.5)
        self.assertFalse(score["missed_event"])

    def test_only_the_reference_for_the_filled_gap_is_scored(self):
        clean = [(0, 1, "эфир"), (10, 11, "приём"), (11, 12, "ответ"), (12, 13, "конец")]
        gap = dict(block_id="g1", start=10, end=12, text="эфир ответ", restored_gap=True)
        crossing = dict(block_id="g2", start=11, end=14, text="конец", restored_gap=True)
        a, b = score_gap_fills([gap, crossing], clean, (10, 13))
        self.assertEqual(a["reference"], "приём ответ")
        self.assertEqual(a["metrics"]["word_recall"], 0.5)
        self.assertIsNone(b["metrics"])
        self.assertEqual(fragment_text(clean, 10.5, 11.5), "приём")

    def test_gap_with_numpy_timings_is_json_serializable(self):
        gap = dict(block_id="g1", start=np.float32(10), end=np.float32(12),
                   text="приём", restored_gap=True)
        rows = score_gap_fills([gap], [(10, 11, "приём")], (10, 13))
        self.assertTrue(json.loads(json.dumps(rows))[0]["inside_damage"])

    def test_unavailable_model_fails_benchmark_instead_of_counting_refusal(self):
        timeline = [dict(type="lost", duration=2.)]
        log = logging.Logger("test-strict-ollama")
        log.addHandler(logging.NullHandler())
        with patch.object(llm, "ollama_chat", side_effect=OSError("unavailable")), \
                patch.object(llm.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "Не получен ответ Ollama"):
                pipeline.restore_gaps_with_llm("http://localhost", "model", timeline,
                                              "", log, strict=True)

    def test_gap_rejects_new_written_number_and_standalone_phrasebook_echo(self):
        source = [dict(type="speech", text="Температура воздуха."),
                  dict(type="lost", duration=2.),
                  dict(type="speech", text="Передача продолжается.")]
        log = logging.Logger("test-gap-controls")
        log.addHandler(logging.NullHandler())
        phrases = ("Ожидайте ответа.",)
        for text in ("Температура воздуха плюс двадцать градусов.", "Ожидайте ответа!"):
            with self.subTest(text=text), patch.object(
                    llm, "chat", return_value=f"{pipeline.GAP_FILL_MARKER}\n{text}"):
                self.assertEqual(pipeline.restore_gaps_with_llm(
                    "http://localhost", "model", source, "", log, phrasebook=phrases),
                    (source, 0))


if __name__ == "__main__":
    unittest.main()
