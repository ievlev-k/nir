"""
Метрики качества восстановления речи.

Зачем отдельный модуль: WER, которым проект мерился до сих пор,
принципиально не показывает того, ради чего метод создан. Проверено
численно: удаление дублированной фразы из зашумлённого транскрипта не
меняет расстояние Левенштейна вовсе — 46 правок до и 46 после, — потому что
лишние слова уже выравнивались как ЗАМЕНЫ эталонных, и их удаление
превращает замены в удаления с той же стоимостью.

Поэтому здесь три метрики, которые разделяют то, что WER смешивает:

  word_recall      — доля эталонных слов, дошедших до результата.
                     Растёт, когда восстановление реально возвращает
                     утраченное содержание.
  insertion_rate   — доля лишних слов относительно длины эталона.
                     Растёт, когда модель сочиняет.
  false_repeats    — число повторов, которых в эталоне не было.
                     Прямо измеряет AM-артефакт зацикливания.

Ключ в том, что recall и insertion_rate РАЗДЕЛЯЮТ восстановление и
галлюцинацию: правильное восстановление поднимает recall, не трогая
insertion_rate; правдоподобное сочинение поднимает insertion_rate, не
трогая recall. По одному WER эти два случая неразличимы.
"""

from collections import Counter

from pipeline import normalize_for_compare


def _words(text: str) -> list:
    return normalize_for_compare(text).split()


def _align_counts(reference: str, hypothesis: str):
    """Выравнивание по Левенштейну на словах.

    Возвращает (замен, удалений, вставок, длина_эталона)."""
    ref, hyp = _words(reference), _words(hypothesis)
    n, m = len(ref), len(hyp)
    # dp[i][j] = (стоимость, замен, удалений, вставок)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost, s, d, ins = prev[j - 1]
                cur[j] = (cost, s, d, ins)
                continue
            sub = prev[j - 1]
            dele = prev[j]
            insert = cur[j - 1]
            best = min((sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                       (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                       (insert[0] + 1, insert[1], insert[2], insert[3] + 1))
            cur[j] = best
        prev = cur
    _, subs, dels, ins = prev[m]
    return subs, dels, ins, n


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Классический WER. Оставлен для сопоставимости с прежними замерами."""
    subs, dels, ins, n = _align_counts(reference, hypothesis)
    if n == 0:
        return 0.0 if not _words(hypothesis) else 1.0
    return (subs + dels + ins) / n


def word_recall(reference: str, hypothesis: str) -> float:
    """Доля эталонных слов, дошедших до результата (1 − доля потерянных).

    Именно эта величина должна расти от восстановления: если LLM вернула
    утраченный фрагмент, эталонные слова снова появляются в гипотезе."""
    subs, dels, ins, n = _align_counts(reference, hypothesis)
    if n == 0:
        return 1.0
    return max(0.0, 1.0 - (subs + dels) / n)


def insertion_rate(reference: str, hypothesis: str) -> float:
    """Доля лишних слов относительно длины эталона.

    Растёт от сочинительства. Смотреть ОБЯЗАТЕЛЬНО вместе с word_recall:
    рост recall при неизменном insertion_rate — восстановление, рост
    insertion_rate при неизменном recall — галлюцинация."""
    subs, dels, ins, n = _align_counts(reference, hypothesis)
    if n == 0:
        return 0.0
    return ins / n


def false_repeats(reference: str, hypothesis: str, n: int = 3) -> int:
    """Сколько n-грамм повторяется в гипотезе чаще, чем в эталоне.

    Прямая мера AM-артефакта зацикливания — того самого, который WER не
    видит. Считаем именно ИЗБЫТОК повторов: если фраза законно звучала в
    эфире дважды, эталон это учтёт и метрика её не оштрафует."""
    ref, hyp = _words(reference), _words(hypothesis)
    if len(hyp) < n:
        return 0

    def ngrams(words):
        return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

    ref_ng, hyp_ng = ngrams(ref), ngrams(hyp)
    return sum(max(0, count - ref_ng.get(gram, 0))
               for gram, count in hyp_ng.items() if count > ref_ng.get(gram, 0))


def evaluate(reference: str, hypothesis: str) -> dict:
    """Все метрики разом — для отчётов."""
    subs, dels, ins, n = _align_counts(reference, hypothesis)
    return {
        "wer": round(word_error_rate(reference, hypothesis), 3),
        "word_recall": round(word_recall(reference, hypothesis), 3),
        "insertion_rate": round(insertion_rate(reference, hypothesis), 3),
        "false_repeats": false_repeats(reference, hypothesis),
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "reference_words": n,
    }
