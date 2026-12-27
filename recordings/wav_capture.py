"""Запись звука из потока GNU Radio с обновлением длины WAV при каждом вызове."""

import sys
import wave
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from gnuradio import gr


class LiveWavSink(gr.sync_block):
    """Моно PCM16. Завершённые порции доступны до остановки схемы."""

    def __init__(self, filename="", sample_rate=24000):
        super().__init__(name="Wav File Sink · PCM16", in_sig=[np.float32], out_sig=None)
        self.filename = filename
        self.sample_rate = sample_rate
        self._files = ExitStack()

    def start(self):
        try:
            path = Path(self.filename)
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = self._files.enter_context(path.open("xb", buffering=0))
            self.wav = self._files.enter_context(wave.open(stream, "wb"))
            self.wav.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            self.wav.writeframes(b"")
        except (OSError, wave.Error) as exc:
            self._files.close()
            print(f"WAV | {exc}", file=sys.stderr, flush=True)
            return False
        print(f"WAV | {path}", flush=True)
        return True

    def work(self, input_items, output_items):
        samples = input_items[0]
        pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype(np.int16)
        # writeframes обновляет RIFF и data сразу после записи порции PCM.
        self.wav.writeframes(pcm.tobytes())
        return len(samples)

    def stop(self):
        self._files.close()
        return True
