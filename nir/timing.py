"""Целевые длительности и поправки темпа речи."""

from .timeline_protocol import timing_targets_by_id


def block_targets(source, translated, speech_target, structured):
    """Возвращает длительности блоков и число блоков с каждой стороны."""
    if structured:
        original = timing_targets_by_id(source, translated) or []
    else:
        original = [round(t["end"] - t["start"], 2) for t in source
                    if t["type"] == "speech" and "start" in t and "end" in t]
    translated_count = sum(t["type"] == "speech" and bool(t["text"].strip())
                           for t in translated)
    if not original or len(original) != translated_count:
        return None, len(original), translated_count
    total = sum(original)
    scale = speech_target / total if total > 0 else 1.0
    return [round(t * scale, 3) for t in original], len(original), translated_count


def rate_for_duration(natural, target):
    """Положительная поправка Edge TTS ускоряет речь."""
    return int(round(((natural / target) - 1) * 100))


def clamp_rate(rate, clamp):
    return max(-clamp, min(clamp, rate))


def block_rates(durations, targets, clamp):
    rates = []
    for natural, target in zip(durations, targets):
        if natural <= 0 or target <= 0:
            rates.append(0)
        else:
            rates.append(clamp_rate(rate_for_duration(natural, target), clamp))
    return rates


def block_timing_error(durations, targets):
    errors = [abs(d - t) / t * 100 for d, t in zip(durations, targets) if t > 0]
    return round(sum(errors) / len(errors), 1) if errors else None
