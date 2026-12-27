"""Назначение двух голосов по сменам речи внутри окна и на его границе."""

from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np


class TurnTracker:
    """Метки модели локальны. Привязываем их к последнему голосу на общем звуке."""

    def __init__(self, primary, secondary, model):
        self.active = primary
        self.voices = (primary, secondary)
        self.model = Path(model)
        self.session = None
        self.profiles = {}
        self.decision = None
        self.reset_boundary()

    def reset_boundary(self):
        self.history = np.empty(0, np.float32)

    def _infer(self, waveform, rate):
        if self.session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(self.model), options, providers=["CPUExecutionProvider"])
            meta = session.get_modelmeta().custom_metadata_map
            if meta.get("model_type") != "pyannote-segmentation-3.0" or int(meta["sample_rate"]) != rate:
                raise ValueError("Нужна pyannote-segmentation-3.0 ONNX для 16 кГц")
            self.size = int(meta["receptive_field_size"])
            self.step = int(meta["receptive_field_shift"])
            self.session = session
        name = self.session.get_inputs()[0].name
        scores = self.session.run(None, {name: waveform[None, None, :]})[0][0]
        centers = (np.arange(len(scores)) * self.step + self.size / 2) / rate
        return centers, scores.argmax(axis=1)

    @staticmethod
    def _turns(times, states, step_s):
        # 0 — тишина, 1..3 — одиночный голос, 4..6 — наложения.
        single = (states >= 1) & (states <= 3)
        runs = []
        for speaker, indices in groupby(np.flatnonzero(single), key=states.__getitem__):
            ids = list(indices)
            if len(ids) * step_s < .30:
                continue
            if not runs or runs[-1][1] != speaker:
                runs.append((float(times[ids[0]]), int(speaker)))
        return runs

    def word_splitter(self, segments, pcm, rate, word_conf_threshold=0.4):
        if rate != 16000 or len(pcm) > 10 * rate:
            raise ValueError("Для разметки по сменам нужны окна до 10 с при 16 кГц")
        started = perf_counter()
        joined = np.concatenate((self.history, pcm))
        joined = joined[-10 * rate:]
        offset = (len(joined) - len(pcm)) / rate
        waveform = np.pad(joined, (0, 10 * rate - len(joined)))
        times, states = self._infer(waveform, rate)
        valid = times < len(joined) / rate
        turns = self._turns(times[valid] - offset, states[valid], self.step / rate)
        self.history = joined.copy()
        prior = [speaker for t, speaker in turns if t < 0]
        slot = prior[-1] if prior else None
        changes = []
        for t, speaker in turns:
            if t < 0:
                continue
            if slot is not None and speaker != slot:
                changes.append(t)
            slot = speaker
        labels = {}
        start_voice = self.active
        for segment in segments:
            for word in segment.words or ():
                if word.start is not None and word.end is not None:
                    mid = (word.start + word.end) / 2
                    parity = sum(t <= mid for t in changes) % 2
                    self.active = self.voices[self.voices.index(start_voice) ^ parity]
                labels[id(word)] = self.active
        self.decision = dict(method="pyannote-segmentation-3.0", context_s=offset,
                             changes_s=changes, inference_ms=(perf_counter()-started)*1000)

        def split(words):
            return [(list(group), voice) for voice, group in
                    groupby(words, key=lambda word: labels[id(word)])]

        return split
