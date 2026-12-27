import unittest

from bench.radio_speaker_manual import compare, totals


def score(intervals, times):
    rows = [dict(start_s=t, kind=k) for t, k in intervals]
    return compare(dict(intervals=rows, duration_s=10), [dict(t=t) for t in times])


class ManualBoundariesTest(unittest.TestCase):
    def test_intro_is_separate_and_events_cannot_move_between_files(self):
        first = score([(0, "start"), (4, "intro_end"), (7, "main")], [4])
        second = score([(0, "start"), (2, "main")], [7])
        tracks = {name: {"replay": {"pitch": row}} for name, row in (("x", first), ("y", second))}
        result = totals(tracks, "replay")["pitch"]
        self.assertEqual(result["intro_end"], dict(hits=1, references=1, missed=0))
        self.assertEqual(result["main"], dict(hits=0, references=2, missed=2))
        self.assertEqual(result["other_unpaired"], 1)

    def test_one_event_cannot_cover_both_sides_of_interjection(self):
        result = score([(0, "start"), (2, "brief"), (3, "return")], [2.5])
        self.assertEqual(len(result["brief"]["matched"]), 1)
        self.assertEqual(len(result["brief"]["missed_s"]), 1)
        self.assertFalse(result["main"]["matched"])

    def test_laughter_and_unknown_tail(self):
        rows = [(0, "start"), (2, "laughter"), (5, "resumption"), (7, "main"), (9, "unclear")]
        result = score(rows, [1, 2, 4.5, 7.5, 9.1])
        self.assertEqual(result["resumption"]["matched"][0]["ref_s"], 5)
        self.assertEqual(result["main"]["matched"][0]["ref_s"], 7)
        self.assertEqual(result["unscored_s"], [2, 9.1])
        self.assertEqual(result["other_unpaired_s"], [1])

    def test_untimed_reaction_does_not_erase_main_turn(self):
        rows = [dict(start_s=0, kind="start"), dict(start_s=5, kind="main", untimed_replies=True)]
        result = compare(dict(intervals=rows, duration_s=10), [dict(t=5.6)])
        self.assertEqual(result["main"]["missed_s"], [5])
        self.assertEqual(result["unscored_s"], [5.6])
        self.assertFalse(result["other_unpaired_s"])

    def test_reject_duplicate_boundaries(self):
        with self.assertRaises(ValueError):
            score([(0, "start"), (3, "brief"), (3, "return")], [])
