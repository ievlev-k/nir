
import difflib
import random
from collections import Counter

from .pipeline import LOST_RE, PAUSE_RE, normalize_for_compare


def bootstrap_ci(values, confidence: float = 0.95, resamples: int = 2000,
                 seed: int = 0):
    """Доверительный интервал среднего по бутстрэпу.

    Нужен там, где выводы звучат как «прибавка меньше разброса между
    прогонами»: без интервала это не доказательство, а отсутствие
    доказательства. Если в интервале разницы лежит ноль, прибавки не
    видно, и так и надо писать.

    Возвращает (низ, верх) или None, если точек меньше двух."""
    data = [float(v) for v in values if v is not None]
    if len(data) < 2:
        return None
    rng = random.Random(seed)
    n = len(data)
    means = []
    for _ in range(resamples):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    low = means[int(tail * (resamples - 1))]
    high = means[int((1.0 - tail) * (resamples - 1))]
    return round(low, 3), round(high, 3)


def paired_delta_ci(before, after, confidence: float = 0.95,
                    resamples: int = 2000, seed: int = 0):
    """Интервал средней разницы «после минус до» по тем же прогонам.

    Парный интервал, а не два отдельных: прогоны одни и те же, и разброс
    между записями из разницы уходит."""
    pairs = [(b, a) for b, a in zip(before, after)
             if b is not None and a is not None]
    if len(pairs) < 2:
        return None
    return bootstrap_ci([a - b for b, a in pairs], confidence, resamples, seed)


def _words(text: str) -> list:
    """Слова текста для сравнения с эталоном. Служебные маркеры вырезаются
    до нормализации, иначе `[[ПРОПУСК 16.2с]]` идёт в метрики как речь."""
    text = PAUSE_RE.sub(" ", LOST_RE.sub(" ", text))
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
    """Доля эталонных слов, дошедших до результата. Растёт, если
    восстановление вернуло сказанное."""
    subs, dels, ins, n = _align_counts(reference, hypothesis)
    if n == 0:
        return 1.0
    return max(0.0, 1.0 - (subs + dels) / n)


def insertion_rate(reference: str, hypothesis: str) -> float:
    """Доля лишних слов относительно длины эталона. Смотреть вместе с
    word_recall: рост вставок при неизменном recall — сочинительство."""
    subs, dels, ins, n = _align_counts(reference, hypothesis)
    if n == 0:
        return 0.0
    return ins / n


def false_repeats(reference: str, hypothesis: str, n: int = 3) -> int:
    """Сколько лишних повторных вхождений n-грамм есть в гипотезе.

    Прямая мера артефакта зацикливания. Считается именно избыток повторов:
    первое вхождение бесплатно всегда, а законно прозвучавший дважды
    фрагмент учитывается по эталону."""
    ref, hyp = _words(reference), _words(hypothesis)
    if len(hyp) < n:
        return 0

    def ngrams(words):
        return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

    ref_ng, hyp_ng = ngrams(ref), ngrams(hyp)
    return sum(max(0, count - max(1, ref_ng.get(gram, 0)))
               for gram, count in hyp_ng.items())


def fragment_recall(fragment: str, hypothesis: str) -> float:
    """Доля слов отдельного фрагмента эталона, дошедших до результата."""
    frag, hyp = _words(fragment), _words(hypothesis)
    if not frag:
        return 1.0
    matcher = difflib.SequenceMatcher(None, frag, hyp, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return round(min(1.0, matched / len(frag)), 3)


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
