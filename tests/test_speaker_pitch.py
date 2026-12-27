import asyncio
import json
import logging
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from nir import losses, pipeline as p, synthesis
from nir.speaker_pitch import StreamingSpeakerTracker, assign_voices, make_word_splitter
from nir.speaker_timbre import TimbreSpeakerTracker
from nir.timeline_protocol import protocol_blocks


class SpeakerTest(unittest.TestCase):
    def test_timbre_changes_roles_with_equal_pitch_and_ignores_a_single_different_clip(self):
        a = np.array([1., 0.])
        b = np.array([0., 1.])
        embeddings = iter([a, a, a, b, b, b, b, a, a, a])
        tracker = TimbreSpeakerTracker("A", "B", lambda *_: next(embeddings))
        words = [SimpleNamespace(word=" word", start=i / 4, end=(i+1) / 4)
                 for i in range(16)]
        segment = SimpleNamespace(words=words, start=0, end=4)
        samples = np.zeros(32000)
        with patch("nir.speaker_pitch._word_pitches", return_value=dict.fromkeys(map(id, words), 120.)), \
                patch("nir.speaker_pitch._interval_pitch", return_value=120.):
            for expected, evidence in [("A", "initial_profile"), ("A", "pitch"),
                                       ("B", "new_profile"), ("B", "held_profile"),
                                       ("A", "known_profile")]:
                split = tracker.word_splitter([segment], samples, 8000)
                self.assertEqual(split(words), [(words, expected)])
                self.assertEqual(tracker.decision["evidence"], evidence)
                self.assertEqual(tracker.decision["pitch_roles"], ["A"])

    def test_timbre_does_not_override_a_pitch_change_at_the_window_boundary(self):
        tracker = TimbreSpeakerTracker("A", "B", lambda *_: self.fail("unexpected timbre check"))
        tracker.profiles = {"A": 120., "B": 210.}
        words = [SimpleNamespace(word=" word", start=i / 4, end=(i+1) / 4)
                 for i in range(16)]
        segment = SimpleNamespace(words=words, start=0, end=4)
        with patch("nir.speaker_pitch._word_pitches", return_value=dict.fromkeys(map(id, words), 210.)), \
                patch("nir.speaker_pitch._interval_pitch", return_value=210.):
            split = tracker.word_splitter([segment], np.zeros(32000), 8000)
            self.assertEqual(tracker.decision["evidence"], "pitch_change")
            continued = tracker.word_splitter([segment], np.zeros(32000), 8000)
        self.assertEqual(split(words), [(words, "B")])
        self.assertEqual(continued(words), [(words, "B")])
        self.assertEqual(tracker.decision["evidence"], "pitch_profiles")

    def test_timbre_keeps_a_continuous_voice_across_a_pitch_flip_and_its_following_window(self):
        a = np.array([1., 0.])
        b = np.array([0., 1.])
        words = [SimpleNamespace(word=" word", start=i / 4, end=(i+1) / 4)
                 for i in range(16)]
        segment = SimpleNamespace(words=words, start=0, end=4)
        for last_embedding, expected, evidence in [
                (a, "A", "boundary_continuity"), (b, "B", "pitch_change")]:
            with self.subTest(evidence=evidence):
                tracker = TimbreSpeakerTracker("A", "B", lambda pcm, _: a if pcm[0] == 0 else b)
                tracker.profiles = {"A": 120., "B": 210.}
                for hz, embedding, voice in [(120., a, "A"), (210., last_embedding, expected)]:
                    with patch("nir.speaker_pitch._word_pitches", return_value=dict.fromkeys(map(id, words), hz)), \
                            patch("nir.speaker_pitch._interval_pitch", return_value=hz):
                        split = tracker.word_splitter([segment], np.full(32000, embedding[1]), 8000)
                    self.assertEqual(split(words), [(words, voice)])
                self.assertEqual(tracker.decision["evidence"], evidence)
                with patch("nir.speaker_pitch._word_pitches", return_value=dict.fromkeys(map(id, words), 210.)), \
                        patch("nir.speaker_pitch._interval_pitch", return_value=210.):
                    split = tracker.word_splitter([segment], np.full(32000, last_embedding[1]), 8000)
                    self.assertEqual(split(words), [(words, expected)])
                    tracker.reset_boundary()
                    split = tracker.word_splitter([segment], np.full(32000, last_embedding[1]), 8000)
                    self.assertEqual(split(words), [(words, "B")])

    def test_stream_enrolls_a_new_voice_only_after_a_pitch_excursion_is_resolved(self):
        for gap, expected in [(0.0, ["A"]), (0.5, ["A", "B", "A"])]:
            with self.subTest(gap=gap):
                tracker = StreamingSpeakerTracker("A", "B")
                tracker.profiles = {"A": 120.0}
                pitches = [120., 120., 120., 210., 220., 205., 0., 215., 210., 209., 120., 120., 120.]
                words = [SimpleNamespace(word=" слово", probability=.95,
                                         start=i*.2 + (gap if i>=10 else 0),
                                         end=(i+1)*.2 + (gap if i>=10 else 0))
                         for i in range(len(pitches))]
                segment = SimpleNamespace(words=words, start=0, end=words[-1].end)
                estimates = {id(w): value for w, value in zip(words, pitches) if value}
                with patch("nir.speaker_pitch._word_pitches", return_value=estimates), \
                        patch("nir.speaker_pitch._interval_pitch", return_value=185.):
                    split = tracker.word_splitter([segment], np.zeros(32000), 8000)
                self.assertEqual([voice for _, voice in split(words)], expected)
                self.assertEqual("B" in tracker.profiles, bool(gap))

    def test_stream_does_not_enroll_from_whole_pitch_after_rejecting_excursion(self):
        tracker = StreamingSpeakerTracker("A", "B")
        tracker.profiles = {"A": 120.0}
        pitches = [205., 251., 291., 286., 0., 216., 219., 229., 121., 163., 163., 0.]
        words = [SimpleNamespace(word=" слово", probability=.95, start=i*.2, end=(i+1)*.2)
                 for i in range(len(pitches))]
        segment = SimpleNamespace(words=words, start=0, end=2.4)
        estimates = {id(w): value for w, value in zip(words, pitches) if value}
        with patch("nir.speaker_pitch._word_pitches", return_value=estimates), \
                patch("nir.speaker_pitch._interval_pitch", return_value=186.):
            split = tracker.word_splitter([segment], np.zeros(19200), 8000)
        self.assertEqual([voice for _, voice in split(words)], ["A"])
        self.assertEqual(tracker.profiles, {"A": 120.0})

    def test_stream_keeps_a_previous_voice_only_when_the_onset_supports_it(self):
        for confidence, expected in [(0.18, ["A"]), (0.95, ["B", "A"])]:
            with self.subTest(confidence=confidence):
                tracker = StreamingSpeakerTracker("A", "B")
                tracker.active = "B"
                tracker.profiles = {"A": 119.4, "B": 177.8}
                words = [SimpleNamespace(word=" слово", start=i/4, end=(i+1)/4,
                                         probability=confidence if i==0 else .95)
                         for i in range(6)]
                segment = SimpleNamespace(words=words, start=0, end=1.5)
                pitches = dict(zip(map(id, words), [160., 145., 145., 131., 127., 123.]))
                with patch("nir.speaker_pitch._word_pitches", return_value=pitches), \
                        patch("nir.speaker_pitch._interval_pitch", return_value=140.):
                    split = tracker.word_splitter([segment], np.zeros(12000), 8000)
                self.assertEqual([voice for _, voice in split(words)], expected)

    def test_stream_keeps_first_voice_and_recovers_it_after_other_speaker(self):
        tracker = StreamingSpeakerTracker("A", "B")
        t = np.arange(4000) / 8000
        for contour, expected in [
                ((218, 222, 220, 220), ["A"]),
                ((220, 120, 122, 121), ["A", "B"]),
                ((0, 121, 119, 122), ["B"]),
                ((121, 222, 220, 218), ["B", "A"])]:
            words = [SimpleNamespace(word=" слово", start=i/2, end=(i+1)/2)
                     for i in range(len(contour))]
            segment = SimpleNamespace(words=words, start=0, end=len(contour)/2)
            samples = np.concatenate([np.sin(2 * np.pi * f * t) for f in contour])
            split = tracker.word_splitter([segment], samples, 8000)
            self.assertEqual([voice for _, voice in split(words)], expected)
        self.assertGreater(tracker.profiles["A"], tracker.profiles["B"])

    def test_stream_ignores_pitch_peaks_at_start_of_a_reply(self):
        tracker = StreamingSpeakerTracker("A", "B")
        t = np.arange(4000) / 8000
        for contour, expected in [
                ((186, 190, 170, 143, 145, 145, 145, 145), "A"),
                ((0, 286, 258, 235, 216, 205, 222, 220), "B"),
                ((229, 229, 222, 200, 200, 203, 200, 200), "B"),
                ((186, 186, 170, 133, 128, 163, 127, 145), "A")]:
            words = [SimpleNamespace(word=" слово", start=i/2, end=(i+1)/2)
                     for i in range(len(contour))]
            segment = SimpleNamespace(words=words, start=0, end=4)
            samples = np.concatenate([np.sin(2 * np.pi * f * t) for f in contour])
            split = tracker.word_splitter([segment], samples, 8000)
            self.assertEqual([voice for _, voice in split(words)], [expected])

    def test_continuation_keeps_voice_only_at_a_close_matching_boundary(self):
        # У второго участника высокая начальная реплика и более низкое продолжение.
        contours = [(138,) * 6, (250, 250, 250, 250, 220, 190),
                    (186,) * 6, (182,) * 6]
        t = np.arange(4000) / 8000
        for punctuation, gap, onset, expected in [
                (",", 0.1, 186, ["A", "B", "B", "B"]),
                (".", 0.1, 186, ["A", "B", "A", "A"]),
                (",", 0.8, 186, ["A", "B", "A", "A"]),
                (",", 0.1, 130, ["A", "B", "A", "A"])]:
            with self.subTest(punctuation=punctuation, gap=gap, onset=onset):
                samples, segments = [], []
                pos = 0
                for i, pitches in enumerate(contours):
                    if i == 2:
                        pos += round(gap * 8000)
                        samples.append(np.zeros(round(gap * 8000)))
                        pitches = (onset, *pitches[1:])
                    words = []
                    for pitch in pitches:
                        words.append(SimpleNamespace(word=" слово", start=pos/8000, end=(pos+4000)/8000))
                        samples.append(np.sin(2*np.pi*pitch*t))
                        pos += 4000
                    words[-1].word += punctuation if i == 1 else ","
                    segments.append(SimpleNamespace(words=words, start=words[0].start, end=words[-1].end))
                split = make_word_splitter(segments, np.concatenate(samples), 8000, "A", "B")
                self.assertEqual([[v for _, v in split(s.words)] for s in segments],
                                 [[v] for v in expected])

    def test_loss_marking_decodes_once_for_both_speaker_modes(self):
        words = [SimpleNamespace(word=f" {i}", start=i / 2, end=(i+1) / 2,
                                 probability=1.0) for i in range(6)]
        segments = [SimpleNamespace(words=words, start=0, end=3, avg_logprob=-0.1)]
        t = np.arange(24000) / 8000
        pcm = (16000 * np.sin(2 * np.pi * t * np.where(t < 1.5, 120, 220))).astype(np.int16)
        for split in (False, True):
            args = p.build_arg_parser().parse_args(["unused.wav", "--voice", "A", "--second-voice", "B"])
            args.split_speakers = split
            args.keep_intermediate = False
            with self.subTest(split=split), patch.object(losses, "decode_audio_to_pcm",
                                                         return_value=(pcm, 8000)) as read:
                marks = p.mark_losses(args, segments, SimpleNamespace(duration=3), "", "", logging.getLogger())
                read.assert_called_once_with("unused.wav")
                voices = [b.get("tts_voice", "A") for b in marks["pre_deduped"]]
                self.assertEqual(voices, ["A", "B"] if split else ["A"])

    def test_synthesis_waits_only_between_attempts(self):
        save = AsyncMock(side_effect=RuntimeError("test failure"))
        backend = SimpleNamespace(Communicate=lambda *a, **kw: SimpleNamespace(save=save))
        with patch.dict(sys.modules, {"edge_tts": backend}), \
                patch.object(synthesis.asyncio, "sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                asyncio.run(p.synth_block_to_file("тест", "A", 0, "unused.mp3"))
        self.assertEqual(save.await_count, p.TTS_ATTEMPTS)
        self.assertEqual(sleep.await_count, p.TTS_ATTEMPTS - 1)

    def test_timeline_splits_at_words_after_marking_inner_loss(self):
        words = [
            SimpleNamespace(word=" " + text, start=start, end=start + 0.6,
                            probability=1.0)
            for text, start in [("Один", 0), ("два", 0.6), ("три", 1.2),
                                ("Четыре", 1.8), ("пять", 2.4), ("шесть", 3),
                                ("Семь", 5)]
        ]
        segments = [SimpleNamespace(words=words, start=0, end=5.6, avg_logprob=-0.1)]
        t = np.arange(44800) / 8000
        pcm = np.sin(2 * np.pi * t * np.where(t < 1.8, 120, 220))
        splitter = make_word_splitter(segments, pcm, 8000, "A", "B")
        timeline = p.build_timeline(
            segments, 2.5, -0.8, 0.4, logging.getLogger(),
            gap_classifier=lambda _a, _b: True, inner_loss_min=1.0,
            speaker_split=splitter)
        speech = [block for block in timeline if block["type"] == "speech"]
        self.assertEqual([block["text"] for block in speech],
                         ["Один два три", "Четыре пять шесть", "Семь"])
        self.assertEqual([block.get("tts_voice") for block in speech], ["A", "B", None])
        self.assertEqual((timeline[2]["type"], timeline[2]["start"], timeline[2]["end"]),
                         ("lost", 3.6, 5))

    def test_single_segment_can_contain_two_speakers(self):
        words = [SimpleNamespace(word=f" {i}", start=i / 2, end=(i+1) / 2)
                 for i in range(6)]
        segments = [SimpleNamespace(words=words, start=0, end=3)]
        t = np.arange(24000) / 8000
        pcm = np.sin(2 * np.pi * t * np.where(t < 1.5, 120, 220))
        splitter = make_word_splitter(segments, pcm, 8000, "A", "B")
        self.assertEqual(splitter(words), [(words[:3], "A"), (words[3:], "B")])
        one_speaker = np.sin(2 * np.pi * t * 120)
        splitter = make_word_splitter(segments, one_speaker, 8000, "A", "B")
        self.assertEqual(splitter(words), [(words, None)])

    def test_isolated_pitch_change_does_not_split_a_reply(self):
        words = [SimpleNamespace(word=f" {i}", start=i / 2, end=(i+1) / 2)
                 for i in range(10)]
        segments = [SimpleNamespace(words=words[:7], start=0, end=3.5),
                    SimpleNamespace(words=words[7:], start=3.5, end=5)]
        t = np.arange(4000) / 8000
        pcm = np.concatenate([np.sin(2 * np.pi * f * t)
                              for f in (120, 120, 120, 220, 120, 120, 120, 220, 220, 220)])
        splitter = make_word_splitter(segments, pcm, 8000, "A", "B")
        self.assertEqual(splitter(words[:7]), [(words[:7], "A")])
        self.assertEqual(splitter(words[7:]), [(words[7:], "B")])

    def test_repeated_reply_keeps_voice_through_edit_and_synthesis(self):
        t = np.arange(8000) / 8000
        pcm = np.concatenate([np.sin(2 * np.pi * f * t) for f in (120, 220, 120)])
        blocks = [dict(type="speech", start=i, end=i+1, text="Проверка связи")
                  for i in range(3)]
        assign_voices(blocks, pcm, 8000, "A", "B")
        source = p.identify_blocks(p.merge_duplicates(blocks))
        reply = json.dumps({"blocks": protocol_blocks(source)})
        edited = p.parse_structured_timeline(reply, source)
        with patch.object(synthesis, "synth_block_to_file", new_callable=AsyncMock) as synth, \
                patch.object(synthesis, "decode_mp3_to_pcm", return_value=np.zeros(100)):
            asyncio.run(p.render_timeline(edited, "A", 0, ".", None))
        self.assertEqual([c.args[1] for c in synth.await_args_list], ["A", "B", "A"])
