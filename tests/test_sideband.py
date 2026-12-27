"""Офлайн-контроль выбора боковой полосы и калибровки помехи."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from bench.am_sideband_eval import carrier_level
from nir.sideband_confidence import choose_candidate, decode_candidate
from recordings.rf_frontend import SidebandSelector


class ConfidenceTests(unittest.TestCase):
    def test_decision_is_per_recording_and_weighted_by_tokens(self):
        model = Mock()
        model.transcribe.return_value = (iter([
            SimpleNamespace(text=" один", tokens=[1], avg_logprob=-0.8),
            SimpleNamespace(text=" два", tokens=[2, 3, 4], avg_logprob=-0.2),
        ]), None)
        candidate = decode_candidate(model, np.zeros(16), "ru")
        self.assertAlmostEqual(candidate["confidence"], -0.35)
        self.assertEqual(candidate["hypothesis"], "один два")
        options = dict(am=dict(hypothesis="a", confidence=-0.1),
                       usb=dict(hypothesis="б", confidence=-0.4), lsb=candidate)
        self.assertEqual(choose_candidate(options), "lsb")
        self.assertEqual(choose_candidate(options, ("am", "usb", "lsb")), "am")

    def test_empty_invalid_and_equal_scores(self):
        options = dict(usb=dict(hypothesis=" ", confidence=0),
                       lsb=dict(hypothesis="текст", confidence=-0.6))
        self.assertEqual(choose_candidate(options), "lsb")
        options["usb"] = dict(hypothesis="текст", confidence=float("nan"))
        self.assertEqual(choose_candidate(options), "lsb")
        options["usb"]["confidence"] = -0.6
        self.assertEqual(choose_candidate(options), "usb")
        model = Mock()
        model.transcribe.return_value = (iter(()), None)
        self.assertIsNone(decode_candidate(model, np.zeros(16), "ru")["confidence"])


class SidebandTests(unittest.TestCase):
    def setUp(self):
        self.rate = 50_000
        self.selector = SidebandSelector(self.rate, 3000)
        t = np.arange(5 * self.selector.size) / self.rate
        self.tone = np.sin(2 * np.pi * 1803 * t).astype(np.float32)
        self.silence = np.zeros_like(self.tone)

    def feed(self, usb, lsb):
        out = np.empty_like(usb)
        for start in range(0, len(out), 321):
            part = slice(start, start + 321)
            self.selector.process(usb[part], lsb[part], out[part])
        return out

    def test_tone_changes_side_midstream(self):
        first = self.feed(self.tone, self.silence)
        self.assertEqual(self.selector.stats()["selected"], "lsb")
        second = self.feed(self.silence, self.tone)
        self.assertEqual(self.selector.stats()["selected"], "usb")
        self.assertEqual(self.selector.switches, 2)
        for out in (first, second):
            np.testing.assert_array_equal(out[:10000], self.tone[:10000])
            self.assertTrue(np.all(out[10250:] == 0))

    def test_symmetric_modulation_silence_and_short_burst(self):
        np.testing.assert_array_equal(self.feed(self.tone, -self.tone), self.tone)
        burst = self.tone.copy()
        burst[self.selector.size:] = 0
        np.testing.assert_array_equal(self.feed(burst, self.silence), burst)
        self.assertEqual(self.selector.switches, 0)
        self.assertEqual(sum(self.selector.samples), len(self.tone) * 2)

    def test_comparable_tones_at_different_frequencies_do_not_oscillate(self):
        t = np.arange(len(self.tone)) / self.rate
        other = np.sin(2 * np.pi * 703 * t).astype(np.float32)
        self.feed(self.tone, other)
        self.assertEqual(self.selector.switches, 0)

    def test_slow_phase_drift_does_not_cancel_carrier(self):
        t = np.arange(self.rate * 2) / self.rate
        signal = 0.3 * np.exp(2j * np.pi * (-10000 + 0.5) * t)
        self.assertAlmostEqual(carrier_level(signal, self.rate, -10000), 0.3, places=2)
