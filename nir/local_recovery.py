"""Временная оценка детектора и заполнения отдельных пропусков."""

import math

from .metrics import evaluate


def fragment_text(words, start: float, end: float) -> str:
    """Слова относятся к интервалу по середине пословного таймкода."""
    return " ".join(text for left, right, text in words
                    if start <= (left + right) / 2 < end)


def _union_length(spans) -> float:
    total = 0.0
    right = 0.0
    for start, end in sorted(spans):
        total += max(0.0, end - max(right, start))
        right = max(right, end)
    return total


def score_localization(target, gaps: list, match_iou: float = 0.5) -> dict:
    """Оценивает один эталонный интервал или контрольную запись без порчи.

    Временные метрики считают объединение маркеров. Для событийной оценки
    одному эталону соответствует максимум один маркер с IoU выше порога.
    """
    if not 0 < match_iou <= 1:
        raise ValueError("Порог IoU должен быть в (0, 1]")
    spans = [(float(g["start"]), float(g["end"])) for g in gaps]
    if target is not None:
        target = tuple(map(float, target))
    checked = spans + ([target] if target is not None else [])
    if any(not math.isfinite(a) or not math.isfinite(b) or not 0 <= a < b
           for a, b in checked):
        raise ValueError("Требуются конечные интервалы с 0 <= start < end")
    duration = _union_length(spans)
    hits = []
    overlap = 0.0
    target_s = 0.0
    if target is not None:
        start, end = target
        target_s = end - start
        clips = [(max(a, start), min(b, end)) for a, b in spans]
        overlap = _union_length([(a, b) for a, b in clips if b > a])
        for i, ((a, b), (left, right)) in enumerate(zip(spans, clips)):
            shared = max(0.0, right - left)
            hits.append((shared / (b - a + target_s - shared), i))
    best_iou, best = max(hits, default=(0.0, None))
    matched = best is not None and (best_iou >= match_iou or
                                    math.isclose(best_iou, match_iou, rel_tol=0, abs_tol=1e-12))
    union = duration + target_s - overlap
    return dict(overlap_s=round(overlap, 6), predicted_s=round(duration, 6),
                false_alarm_s=round(max(0.0, duration - overlap), 6),
                temporal_precision=round(overlap / duration, 6) if duration else None,
                temporal_recall=round(overlap / target_s, 6) if target_s else None,
                temporal_iou=round(overlap / union, 6) if target is not None else None,
                best_gap_iou=round(best_iou, 6) if target is not None else None,
                matched_gap_index=best if matched else None,
                false_events=len(spans) - int(matched),
                missed_event=target is not None and not matched)


def score_gap_fills(timeline: list, clean_words, target) -> list:
    """Оценивает текст заполненного блока по его ID и исходному интервалу.

    Для оценки повреждённой речи берутся только пропуски, целиком лежащие
    внутри области порчи. Частично пересекающиеся блоки остаются в отчёте
    без оценки, поскольку у вставленного текста нет пословных таймкодов.
    """
    results = []
    for item in timeline:
        if not item.get("restored_gap"):
            continue
        start, end = float(item["start"]), float(item["end"])
        inside = bool(target is not None and target[0] <= start < end <= target[1])
        ref = fragment_text(clean_words, start, end) if inside else ""
        metrics = evaluate(ref, item["text"]) if ref else None
        if metrics is not None and not metrics["reference_words"]:
            metrics = None
        results.append(dict(block_id=item["block_id"], start=start, end=end,
                            inside_damage=inside, text=item["text"],
                            reference=ref, metrics=metrics))
    return results
