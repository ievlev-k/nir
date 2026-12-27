"""Проверка смены голоса на стыке окон по двум фрагментам речи."""

import sys
from itertools import groupby
from importlib.util import find_spec
from pathlib import Path
from sysconfig import get_path

import numpy as np

from nir.speaker_pitch import StreamingSpeakerTracker


def load_speaker_embedding(model):
    package = find_spec("sherpa_onnx")
    if package is None:
        raise RuntimeError("Для модели тембра установите sherpa-onnx в radioconda")
    if sys.platform == "win32":
        # radioconda also ships an older ONNX Runtime under the same DLL name.
        from ctypes import WinDLL

        root = Path(package.origin).parent
        for directory in (root / "lib", root.parent / "Scripts", Path(get_path("scripts"))):
            runtime = directory / "onnxruntime.dll"
            if runtime.is_file():
                WinDLL(str(runtime))
                break
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError("Для модели тембра установите sherpa-onnx в radioconda") from exc

    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model), num_threads=1, provider="cpu")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def embedding(samples, rate):
        stream = extractor.create_stream()
        stream.accept_waveform(rate, samples)
        stream.input_finished()
        vector = np.asarray(extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if np.isfinite(norm) and norm > 0 else None

    return embedding


class TimbreSpeakerTracker(StreamingSpeakerTracker):
    """Use timbre for a coherent window, retaining word-level pitch splits."""

    clip_s = 1.25
    same_score = 0.30
    new_score = 0.24
    pair_score = 0.35
    margin = 0.10
    boundary_same = 0.50
    boundary_different = 0.18

    def __init__(self, primary, secondary, embedding):
        super().__init__(primary, secondary)
        self.primary = primary
        self.embedding = embedding
        self.anchors = {}
        self.timbre_voice = primary
        self.decision = None
        self.previous_tail = None
        self.held_pitch = None

    def reset_boundary(self):
        """Сбрасывает проверку стыка после пропуска входа или тишины."""
        self.previous_tail = None
        if self.held_pitch is not None:
            self.timbre_voice = self.active
        self.held_pitch = None

    def _edge_audio(self, words, pcm, rate, confidence, *, tail):
        timed = [w for w in words if w.start is not None and w.end is not None
                 and getattr(w, "probability", 1.0) >= confidence]
        if not timed:
            return None
        start = max(0., timed[0].start)
        duration = len(pcm) / rate
        end = min(duration, timed[-1].end)
        if (duration - end if tail else start) > .45 or end - start < self.clip_s:
            return None
        left, right = (end - self.clip_s, end) if tail else (start, start + self.clip_s)
        if sum(max(0., min(w.end, right) - max(w.start, left)) for w in timed) < .75:
            return None
        return pcm[round(left * rate):round(right * rate)]

    def _check_boundary(self, parts, previous_pitch, tail, pcm, rate, confidence, split):
        head_words, pitch = parts[0]
        carrying = self.held_pitch == pitch == previous_pitch
        self.held_pitch = None
        self.timbre_voice, previous_voice = parts[-1][1], self.timbre_voice
        if tail is None or pitch == previous_voice or (pitch == previous_pitch and not carrying):
            return split
        head = self._edge_audio(head_words, pcm, rate, confidence, tail=False)
        if head is None:
            return split
        left, right = self.embedding(tail, rate), self.embedding(head, rate)
        if left is None or right is None:
            return split
        score = float(left @ right)
        self.decision["boundary_similarity"] = score
        threshold = self.boundary_different if carrying else self.boundary_same
        if score < threshold:
            return split

        self.decision.update(evidence="boundary_carry" if carrying else "boundary_continuity",
                             assigned_voice=previous_voice)
        if len(parts) == 1:
            self.held_pitch = pitch
            self.timbre_voice = previous_voice
        labels = {id(w): voice for group, voice in parts for w in group}
        labels.update(dict.fromkeys(map(id, head_words), previous_voice))

        def guarded(words):
            return [(list(group), voice) for voice, group in groupby(words, key=lambda w: labels[id(w)])]

        return guarded

    def _clips(self, words, pcm, rate, confidence):
        timed = [w for w in words if w.start is not None and w.end is not None
                 and getattr(w, "probability", 1.0) >= confidence]
        if not timed:
            return []
        start = max(0, timed[0].start + 0.20)
        end = min(len(pcm) / rate, timed[-1].end - 0.10)
        if end - start < 2 * self.clip_s:
            return []
        clips = [(start, start + self.clip_s), (end - self.clip_s, end)]
        if any(sum(max(0, min(w.end, b) - max(w.start, a)) for w in timed) < .60
               for a, b in clips):
            return []
        return [self.embedding(pcm[round(a * rate):round(b * rate)], rate) for a, b in clips]

    def _match(self, vectors, voice):
        if len(vectors) != 2 or any(v is None for v in vectors):
            return None
        left, right = vectors
        pair = float(left @ right)
        scores = {key: [float(left @ ref), float(right @ ref)]
                  for key, ref in self.anchors.items()}
        self.decision.update(pair_similarity=pair, similarities=scores)
        if pair < self.pair_score:
            return None
        center = left + right
        center /= np.linalg.norm(center)
        if not self.anchors:
            self.anchors[voice] = center
            self.decision["evidence"] = "initial_profile"
            return voice
        for key, pair_scores in scores.items():
            other = next((values for v, values in scores.items() if v != key), None)
            if min(pair_scores) >= self.same_score and (
                    other is None or min(a - b for a, b in zip(pair_scores, other)) >= self.margin):
                if min(pair_scores) >= self.same_score + self.margin:
                    anchor = 3 * self.anchors[key] + center
                    self.anchors[key] = anchor / np.linalg.norm(anchor)
                self.decision["evidence"] = "known_profile"
                return key
        if len(scores) == 1 and max(next(iter(scores.values()))) <= self.new_score:
            key = self.secondary if self.primary in scores else self.primary
            self.anchors[key] = center
            self.decision["evidence"] = "new_profile"
            return key
        return None

    def word_splitter(self, segments, pcm, rate, word_conf_threshold=0.4):
        pitch_before = self.active
        split = super().word_splitter(segments, pcm, rate, word_conf_threshold)
        words = [w for s in segments for w in (s.words or ()) if w.word.strip()]
        parts = split(words)
        self.decision = dict(pitch_roles=[voice for _, voice in parts],
                             evidence="pitch", assigned_voice=None)
        if not parts:
            self.reset_boundary()
            return split
        tail = self.previous_tail
        self.previous_tail = self._edge_audio(parts[-1][0], pcm, rate, word_conf_threshold, tail=True)
        if self.previous_tail is not None:
            self.previous_tail = self.previous_tail.copy()
        if len(self.profiles) == 2:
            evidence = "pitch_change" if self.active != pitch_before else "pitch_profiles"
            if len(parts) == 1:
                self.decision.update(evidence=evidence, assigned_voice=self.active)
            return self._check_boundary(parts, pitch_before, tail, pcm, rate, word_conf_threshold, split)
        voice = self._match(self._clips(words, pcm, rate, word_conf_threshold), self.active)
        if voice is None:
            voice = self.timbre_voice
            if voice != self.active:
                self.decision["evidence"] = "held_profile"
        self.timbre_voice = voice
        self.decision["assigned_voice"] = voice
        return split if voice == self.active else lambda words: [(words, voice)]
