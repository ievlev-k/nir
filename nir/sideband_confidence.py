"""Выбор одной расшифровки для синхронных вариантов приёма одного фрагмента."""

import math


def decode_candidate(model, audio, language):
    """Средняя логарифмическая вероятность с весом по длине сегмента в токенах."""
    segments, _ = model.transcribe(audio, language=language, beam_size=5,
                                   temperature=0, vad_filter=False)
    parts = []
    total = tokens = 0
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        parts.append(text)
        weight = len(segment.tokens)
        total += weight * segment.avg_logprob
        tokens += weight
    score = total / tokens if tokens and math.isfinite(total) else None
    return dict(hypothesis=" ".join(parts), confidence=score, tokens=tokens)


def choose_candidate(candidates, modes=("usb", "lsb")):
    """При равенстве оценок остаётся первый режим. Пустая гипотеза проигрывает."""
    def rank(mode):
        candidate = candidates[mode]
        score = candidate["confidence"]
        return (bool(candidate["hypothesis"].strip()),
                score if score is not None and math.isfinite(score) else -math.inf)

    return max(modes, key=rank)
