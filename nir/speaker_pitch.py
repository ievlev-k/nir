"""Экспериментальная группировка реплик по высоте голоса."""
from itertools import groupby
from math import gcd

import numpy as np
from scipy.signal import correlate, resample_poly

PITCH_RATE = 8000
MIN_PITCH_RATIO = 1.30


def phrase_pitch(samples, rate):
    """Медиана частоты периодических кадров речи, Гц."""
    size = int(rate * 0.05)
    pitches = []
    for pos in range(0, len(samples) - size + 1, size // 2):
        frame = samples[pos:pos + size]
        frame = frame - frame.mean()
        energy = np.dot(frame, frame)
        if energy <= 0:
            continue
        corr = correlate(frame, frame, method="fft")[size - 1:] / energy
        lo, hi = rate // 350, rate // 70
        lag = lo + int(np.argmax(corr[lo:hi + 1]))
        if lo < lag < hi and corr[lag] >= 0.55:
            pitches.append(rate / lag)
    return float(np.median(pitches)) if len(pitches) >= 5 else None


def _pitch_boundary(pitches, min_group=1):
    if len(pitches) < 2 * min_group:
        return None
    # Граница равноудалена от медиан групп в логарифмической шкале.
    pitches = np.array(pitches)
    low, high = pitches.min(), pitches.max()
    if low == high:
        return None
    while True:
        boundary = np.sqrt(low * high)
        lower = pitches <= boundary
        centers = np.median(pitches[lower]), np.median(pitches[~lower])
        if centers == (low, high):
            break
        low, high = centers
    if high / low >= MIN_PITCH_RATIO and min(lower.sum(), (~lower).sum()) >= min_group:
        return boundary
    return None


def _pitch_audio(pcm, rate):
    factor = gcd(rate, PITCH_RATE)
    return resample_poly(np.asarray(pcm, dtype=float), PITCH_RATE // factor, rate // factor)


def _interval_pitch(audio, start, end):
    first = max(0, round(start * PITCH_RATE))
    last = max(first, round(end * PITCH_RATE))
    return phrase_pitch(audio[first:last], PITCH_RATE)


def assign_voices(timeline, pcm, rate, primary, secondary):
    audio = _pitch_audio(pcm, rate)
    measured = []
    for block in timeline:
        if block["type"] != "speech" or "start" not in block or "end" not in block:
            continue
        pitch = _interval_pitch(audio, block["start"], block["end"])
        block.pop("tts_voice", None)
        block["pitch_hz"] = pitch
        if pitch:
            measured.append((pitch, block))
    boundary = _pitch_boundary([pitch for pitch, _ in measured])
    if boundary is None:
        return
    for pitch, block in measured:
        block["tts_voice"] = primary if pitch <= boundary else secondary


def _word_pitches(segments, audio):
    pitches = {}
    for segment in segments:
        for word in segment.words or ():
            if not word.word.strip() or word.start is None or word.end is None:
                continue
            midpoint = (word.start + word.end) / 2
            pitch = _interval_pitch(audio, midpoint - 0.225, midpoint + 0.225)
            if pitch is not None:
                pitches[id(word)] = pitch
    return pitches


class StreamingSpeakerTracker:
    """Два профиля высоты, привязанные к голосам на весь поток."""

    def __init__(self, primary, secondary):
        self.active = primary
        self.secondary = secondary
        self.profiles = {}

    def reset_boundary(self):
        """Обычная оценка высоты хранит только профили и активный голос."""

    def _candidate(self, pitch):
        if pitch is None:
            return None
        matches = sorted((max(pitch, anchor) / min(pitch, anchor), voice)
                         for voice, anchor in self.profiles.items())
        ratio, nearest = matches[0]
        if ratio <= 1.20:
            if len(matches) == 2 and matches[1][0] / ratio < 1.10:
                return None
            return nearest
        if len(self.profiles) == 1 and ratio >= MIN_PITCH_RATIO:
            return self.secondary
        return None

    def _ignore_new_voice_excursions(self, words, votes):
        """Перед регистрацией нового голоса ищет быстрый возврат в той же фразе."""
        begin = None
        previous_end = None
        for i, (word, vote) in enumerate(zip(words, votes)):
            if (previous_end is not None and word.start is not None
                    and word.start - previous_end > 0.35):
                begin = None
            previous_end = word.end
            if vote == self.secondary and begin is None:
                begin = i
            elif vote == self.active and begin is not None:
                if word.start - words[begin].start <= 2.0:
                    votes[begin:i] = [None] * (i - begin)
                begin = None

    def word_splitter(self, segments, pcm, rate, word_conf_threshold=0.4):
        audio = _pitch_audio(pcm, rate)
        pitches = _word_pitches(segments, audio)
        labels = {}
        for segment in segments:
            words = [w for w in segment.words or () if w.word.strip()]
            if not words:
                continue
            voiced = [pitches[id(w)] for w in words if id(w) in pitches]
            whole_pitch = _interval_pitch(audio, segment.start, segment.end)
            if not self.profiles and (whole_pitch or voiced):
                self.profiles[self.active] = whole_pitch or float(np.median(voiced))
            if not self.profiles:
                labels.update((id(w), self.active) for w in words)
                continue

            onset = self.active
            votes = [self._candidate(pitches.get(id(w)))
                     if getattr(w, "probability", 1.0) >= word_conf_threshold else None
                     for w in words]
            if len(self.profiles) == 1:
                self._ignore_new_voice_excursions(words, votes)
            start = 0
            for candidate, group in groupby(votes):
                length = len(list(group))
                end = start + length
                if candidate is not None and candidate != self.active and length >= 3:
                    evidence = [pitches[id(w)] for w in words[start:end]]
                    low, high = np.percentile(evidence, [25, 75])
                    if high / low < MIN_PITCH_RATIO:
                        self.profiles.setdefault(candidate, float(np.median(evidence)))
                        self.active = candidate
                        if all(vote in (None, candidate) for vote in votes[:start]):
                            labels.update((id(w), candidate) for w in words[:start])
                labels.update((id(w), self.active) for w in words[start:end])
                start = end

            # Если внутри реплики не найдено смены, её общий профиль может
            # подтвердить уже знакомый голос даже на коротком стыке окон.
            if all(labels[id(w)] == onset for w in words):
                candidate = self._candidate(whole_pitch)
                agrees = candidate is not None and votes.count(candidate) > votes.count(onset)
                known = candidate in self.profiles
                new_supported = votes.count(onset) == 0 and votes.count(candidate) >= 2
                if agrees and (known or new_supported):
                    self.profiles.setdefault(candidate, whole_pitch)
                    self.active = candidate
                    labels.update((id(w), candidate) for w in words)

        def split(words):
            return [(list(group), voice) for voice, group in
                    groupby(words, key=lambda word: labels[id(word)])]

        return split


def make_word_splitter(segments, pcm, rate, primary, secondary, *,
                       min_run=3, fallback_to_segment=True, link_continuations=True):
    """Возвращает разбиение списка слов на части с голосами синтезатора."""
    audio = _pitch_audio(pcm, rate)
    segments = list(segments)
    pitches = _word_pitches(segments, audio)
    boundary = _pitch_boundary(list(pitches.values()), min_group=3)
    votes = {}
    if boundary is not None:
        votes = {key: primary if pitch < boundary / 1.05 else secondary
                 for key, pitch in pitches.items()
                 if pitch < boundary / 1.05 or pitch > boundary * 1.05}
    segment_boundary = None
    if fallback_to_segment:
        segment_pitches = [_interval_pitch(audio, seg.start, seg.end) for seg in segments]
        segment_boundary = _pitch_boundary([p for p in segment_pitches if p is not None])

    def whole_voice(words):
        if segment_boundary is None:
            return None
        timed = [w for w in words if w.start is not None and w.end is not None]
        if not timed:
            return None
        pitch = _interval_pitch(audio, timed[0].start, timed[-1].end)
        if pitch is None:
            return None
        return primary if pitch <= segment_boundary else secondary

    def split(words):
        begin, active = 0, None
        parts = []
        groups = groupby(enumerate(words), key=lambda pair: votes.get(id(pair[1])))
        for voice, group in groups:
            indices = [index for index, _ in group]
            if voice is None or len(indices) < min_run or active == voice:
                continue
            if active is not None:
                parts.append((words[begin:indices[0]], active))
                begin = indices[0]
            active = voice
        if not parts and fallback_to_segment:
            return [(words, whole_voice(words))]
        return parts + [(words[begin:], active)]

    if not link_continuations or not fallback_to_segment:
        return split

    # Whisper может разрезать одну фразу на несколько сегментов.
    # Продлеваем голос только через запятую при близкой высоте крайних слов.
    continuations = {}
    for prev, nxt in zip(segments, segments[1:]):
        if not prev.words or not nxt.words:
            continue
        last, first = prev.words[-1], nxt.words[0]
        left, right = pitches.get(id(last)), pitches.get(id(first))
        if not last.word.rstrip().endswith((",", "，", "،")) or not left:
            continue
        if first.start is None or last.end is None or not 0 <= first.start - last.end <= 0.35:
            continue
        # У первого слова иногда нет периодического участка. Используем
        # ближайшее измеренное слово в начале той же реплики.
        if right is None:
            right = next((pitches[id(w)] for w in nxt.words if w.start is not None
                          and w.start - first.start <= 0.5 and id(w) in pitches), None)
        if right is None or max(left, right) / min(left, right) >= MIN_PITCH_RATIO:
            continue
        parts = split(prev.words)
        voice = parts[-1][1]
        if len(parts) == 1:
            voice = continuations.get(id(prev.words[0]), voice)
        if voice is not None:
            continuations[id(first)] = voice

    def split_with_continuation(words):
        parts = split(words)
        if words and len(parts) == 1 and id(words[0]) in continuations:
            return [(words, continuations[id(words[0])])]
        return parts

    return split_with_continuation
