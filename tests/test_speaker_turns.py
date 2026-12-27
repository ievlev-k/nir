import unittest
from types import SimpleNamespace

import numpy as np

from nir.speaker_turns import TurnTracker


class TurnTrackerTest(unittest.TestCase):
    def setUp(self):
        self.tracker = TurnTracker("A", "B", "unused")
        self.tracker.step = 1600

    def split(self, states, midpoints, seconds=2):
        times = np.arange(len(states)) / 10 + .05
        self.tracker._infer = lambda *_: (times, np.array(states))
        words = [SimpleNamespace(start=t-.05, end=t+.05) for t in midpoints]
        split = self.tracker.word_splitter(
            [SimpleNamespace(words=words)], np.zeros(seconds * 16000, np.float32), 16000)
        parts = split(words)
        self.assertEqual([w for group, _ in parts for w in group], words)
        return [v for group, v in parts for _ in group]

    def test_return_and_overlap(self):
        self.assertEqual(self.split([1]*5+[4]*2+[2]*6+[1]*7, [.3, .6, .9, 1.6]), ["A", "A", "B", "A"])

    def test_local_speaker_numbers_can_change(self):
        self.assertEqual(self.split([1]*10+[2]*10, [.1, 1.8]), ["A", "B"])
        self.assertEqual(self.split([2]*10+[3]*20+[1]*10, [.5, 1.5]), ["B", "A"])

    def test_boundary_and_reset(self):
        self.split([1]*20, [.5])
        self.assertEqual(self.split([3]*20+[1]*20, [.2, 1.7]), ["B", "B"])
        self.tracker.reset_boundary()
        self.assertEqual(self.split([2]*20, [.2]), ["B"])
        self.assertEqual(self.tracker.decision["context_s"], 0)

    def test_ignore_short_excursion_and_padding(self):
        self.assertEqual(self.split([1]*8+[2]*2+[1]*10+[3]*10, [.3, .9, 1.9]), ["A"]*3)
        self.assertFalse(self.tracker.decision["changes_s"])

    def test_reject_long_window(self):
        with self.assertRaises(ValueError):
            self.tracker.word_splitter([], np.zeros(160001), 16000)
