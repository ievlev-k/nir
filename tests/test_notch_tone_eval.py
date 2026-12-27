"""Проверка контролируемой помехи и формул измерения без ASR."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.notch_tone_eval import acoustic_metrics, mix_tone, summarize


class NotchToneEvaluationTests(unittest.TestCase):
    def test_requested_sir_survives_common_gain_without_clipping(self):
        sr = 16000
        clean = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32)
        reference, mixture, gain = mix_tone(clean, sr, 1500., -10., seed=3)
        actual = 10 * np.log10(np.mean(reference ** 2) / np.mean((mixture - reference) ** 2))
        self.assertAlmostEqual(actual, -10., places=5)
        self.assertLessEqual(np.max(np.abs(mixture)), .800001)
        self.assertTrue(np.allclose(reference, clean * gain))

    def test_control_has_no_injected_error(self):
        clean = np.array([0., .3, -.2], dtype=np.float32)
        reference, mixture, _ = mix_tone(clean, 16000)
        self.assertTrue(np.array_equal(reference, mixture))
        metrics = acoustic_metrics(reference, mixture, 16000)
        self.assertEqual(metrics["relative_rmse"], 0.)
        self.assertIsNone(metrics["reconstruction_snr_db"])

    def test_known_tone_error_matches_analytic_metrics(self):
        sr = 16000
        t = np.arange(sr) / sr
        clean = np.sin(2 * np.pi * 220 * t)
        noise = .5 * np.sin(2 * np.pi * 1500 * t)
        metrics = acoustic_metrics(clean, clean + noise, sr, 1500.)
        self.assertAlmostEqual(metrics["relative_rmse"], .5)
        self.assertAlmostEqual(metrics["reconstruction_snr_db"], 6.0206, places=4)
        self.assertAlmostEqual(metrics["residual_tone_amplitude"], .5)

    def test_tone_is_reproducible_and_frequency_is_validated(self):
        clean = np.linspace(-.2, .2, 16000, dtype=np.float32)
        first = mix_tone(clean, 16000, 1500., 0., 7)[1]
        self.assertTrue(np.array_equal(first, mix_tone(clean, 16000, 1500., 0., 7)[1]))
        self.assertFalse(np.array_equal(first, mix_tone(clean, 16000, 1500., 0., 8)[1]))
        with self.assertRaises(ValueError):
            mix_tone(clean, 16000, 9000., 0.)

    def test_summary_wer_delta_uses_only_complete_pairs(self):
        def point(raw, filtered):
            return dict(frequency_hz=1500., sir_db=0.,
                        raw=dict(acoustics={"relative_rmse": 1.}, asr=raw),
                        notch=dict(acoustics={"relative_rmse": .1}, asr=filtered))
        summary = summarize([point({"wer": .7}, {"wer": .2}),
                             point({"wer": .1}, None)])[0]
        self.assertEqual(summary["asr_pairs"], 1)
        self.assertEqual(summary["raw_wer_mean"], .7)
        self.assertEqual(summary["notch_wer_mean"], .2)
        self.assertEqual(summary["paired_wer_delta_mean"], -.5)


if __name__ == "__main__":
    unittest.main()
