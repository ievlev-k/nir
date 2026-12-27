import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np


class WavCaptureTest(unittest.TestCase):
    def setUp(self):
        class SyncBlock:
            def __init__(self, **kwargs):
                pass

        fake = SimpleNamespace(gr=SimpleNamespace(sync_block=SyncBlock))
        with patch.dict(sys.modules, {"gnuradio": fake}):
            from recordings.wav_capture import LiveWavSink

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "звук.wav"
        self.sink = LiveWavSink(str(self.path))
        self.addCleanup(self.sink.stop)

    def read_pcm(self):
        with wave.open(str(self.path), "rb") as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()),
                             (24000, 1, 2))
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            self.assertEqual(len(samples), wav.getnframes())
            return samples

    def test_header_tracks_every_write_before_stop(self):
        self.assertFalse(self.path.exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.sink.start())
        self.assertEqual(self.read_pcm().size, 0)
        first = np.array([-1, -0.5, 0, 0.5, 1], dtype=np.float32)
        self.assertEqual(self.sink.work([first], []), len(first))
        expected = [-32768, -16384, 0, 16384, 32767]
        np.testing.assert_array_equal(self.read_pcm(), expected)
        self.sink.work([np.array([1 / 32768], dtype=np.float32)], [])
        np.testing.assert_array_equal(self.read_pcm(), expected + [1])
        self.sink.stop()
        np.testing.assert_array_equal(self.read_pcm(), expected + [1])

    def test_existing_recording_is_not_overwritten(self):
        self.path.write_bytes(b"existing")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(self.sink.start())
        self.assertEqual(self.path.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
