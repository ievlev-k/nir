import base64
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from recordings import silero_tts as tts


class SileroTest(unittest.TestCase):
    def test_join_only_continuous_fragments_of_one_voice(self):
        timeline = [dict(type="speech", text=t, tts_voice=v, start=s, end=e) for t, v, s, e in (
            ("Мы", "а", 0, .4), ("в эфире.", "а", .4, 1), ("Начинаем", "а", 1, 2),
            ("выпуск.", "а", 2.6, 3), ("Хорошо.", "б", 3, 4))]
        parts, skipped = tts._prepare(timeline)
        self.assertEqual([p.get("text") for p in parts],
                         ["Мы в эфире.", "Начинаем", "выпуск.", None, "Хорошо."])
        self.assertEqual(parts[3], {"silence": round(.12 * tts.RATE)})
        self.assertEqual(timeline[0]["text"], "Мы")
        self.assertFalse(skipped)

    def test_role_change_and_gaps(self):
        parts, skipped = tts._prepare([
            dict(type="speech", text="Проверка.", tts_voice="xenia"),
            dict(type="lost", duration=0.25),
            dict(type="pause", duration=0.375),
            dict(type="speech", text="Принимаю.", tts_voice="aidar"),
        ])
        self.assertEqual(parts, [dict(speaker="xenia", text="Проверка."),
                                 dict(silence=6000), dict(silence=9000),
                                 dict(speaker="aidar", text="Принимаю.")])
        self.assertEqual(skipped, [])

    def test_digits_are_spoken_without_changing_original_text(self):
        item = dict(type="speech", text="Канал 1089", tts_voice="aidar")
        parts, _ = tts._prepare([item])
        self.assertEqual(parts[0]["text"], "Канал один ноль восемь девять")
        self.assertEqual(item["text"], "Канал 1089")

    def test_empty_window_and_rejected_translation_do_not_trigger_tts(self):
        synth = tts.SileroSynthesizer.__new__(tts.SileroSynthesizer)
        pcm, voices, skipped = synth.synthesize([
            dict(type="pause", duration=1),
            dict(type="speech", text="No translation 123", tts_voice="aidar")])
        self.assertEqual((len(pcm), voices, skipped), (0, [], [1]))
        self.assertEqual(synth.synthesize([])[0].size, 0)

    def test_marker_with_timestamps_becomes_silence_between_phrases(self):
        parts, skipped = tts._prepare([
            dict(type="speech", text="Да.", tts_voice="xenia"),
            dict(type="speech", text="[...]", start=1.5, end=2, tts_voice="xenia"),
            dict(type="speech", text="7", tts_voice="aidar")])
        self.assertEqual(parts[1], dict(silence=12000))
        self.assertEqual(parts[2], dict(text="семь", speaker="aidar"))
        self.assertEqual(skipped, [1])

    def test_reuses_worker_and_reports_only_spoken_voices(self):
        raw = np.array([0, -1234, 32767], dtype="<i2")
        response = dict(pcm=base64.b64encode(raw.tobytes()).decode("ascii"))
        lines = [dict(speakers=["xenia", "aidar"]), response, response]
        child = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(
            b"".join(json.dumps(line).encode() + b"\n" for line in lines)))
        child.poll.return_value = None
        with patch.object(tts, "_python", return_value=Path(__file__)), \
                patch.dict(tts.os.environ, {"NIR_SILERO_MODEL": __file__}), \
                patch.object(tts.subprocess, "Popen", return_value=child) as popen:
            synth = tts.SileroSynthesizer("xenia", "aidar")
            try:
                for _ in range(2):
                    pcm, voices, skipped = synth.synthesize([
                        dict(type="speech", text="Да.", tts_voice="aidar"),
                        dict(type="speech", text="Hello", tts_voice="xenia")])
                    self.assertEqual((voices, skipped), (["aidar"], [1]))
                    np.testing.assert_array_equal(pcm, raw)
                popen.assert_called_once()
            finally:
                synth.close()
        self.assertTrue(child.stdin.closed)
        child.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
