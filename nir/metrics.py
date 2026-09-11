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
  fragment_recall  — доля слов ОТДЕЛЬНОГО фрагмента, дошедших до
                     результата. Нужна там, где общий recall слеп:
                     восстановление возвращает единицы слов, и на фоне
                     всего эталона это тонет в разбросе между прогонами.

Ключ в том, что recall и insertion_rate РАЗДЕЛЯЮТ восстановление и
галлюцинацию: правильное восстановление поднимает recall, не трогая
insertion_rate; правдоподобное сочинение поднимает insertion_rate, не
трогая recall. По одному WER эти два случая неразличимы.
"""

import difflib
from collections import Counter

from .pipeline import LOST_RE, PAUSE_RE, normalize_for_compare


def _words(text: str) -> list:
    """Слова текста для сравнения с эталоном.

    Служебные маркеры таймлайна вырезаются ДО нормализации. Иначе
    `[[ПРОПУСК 16.2с]]` превращается в три слова («пропуск», «16», «2с»),
    которых в эталоне нет, и они идут в WER, во вставки и в ложные
    повторы как настоящая речь. На записях, где пропусков много, из этого
    складывалась основная часть замера: точки при 0 дБ в развёртке по SNR
    состояли из маркеров почти целиком. Тот же дефект уже находили для
    маркера `###РЕЗУЛЬТАТ###`; здесь он оставался для `[[ПРОПУСК]]` и
    `[[ПАУЗА]]`."""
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
    """Сколько ЛИШНИХ ПОВТОРНЫХ вхождений n-грамм есть в гипотезе.

    Прямая мера AM-артефакта зацикливания — того самого, который WER не
    видит. Считается избыток именно повторов: первое вхождение n-граммы
    бесплатно всегда, а если фраза законно звучала в эфире дважды, эталон
    это учтёт и метрика её не оштрафует.

    Раньше здесь стояло `count - ref_ng.get(gram, 0)`, то есть штраф
    получала и n-грамма, встретившаяся ОДИН раз и просто отсутствующая в
    эталоне. В результате метрика считала не повторы, а любые новые
    n-граммы, то есть шум подстановок распознавателя: гипотеза без единого
    повтора получала оценку ХУЖЕ, чем гипотеза с настоящим дублем, а
    дедупликация «улучшала» метрику просто потому, что укорачивала текст.
    Оба количественных раздела работы опирались на эту величину."""
    ref, hyp = _words(reference), _words(hypothesis)
    if len(hyp) < n:
        return 0

    def ngrams(words):
        return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

    ref_ng, hyp_ng = ngrams(ref), ngrams(hyp)
    # Разрешено столько вхождений, сколько их в эталоне, но не меньше
    # одного: одиночное вхождение — это не повтор, чем бы оно ни было.
    return sum(max(0, count - max(1, ref_ng.get(gram, 0)))
               for gram, count in hyp_ng.items())


def fragment_recall(fragment: str, hypothesis: str) -> float:
    """Доля слов ОТДЕЛЬНОГО фрагмента эталона, дошедших до результата.

    Зачем отдельно от `word_recall`. Общий recall считается по всему
    эталону, а восстановление возвращает единицы слов: на дорожке в 109
    слов вернувшийся фрагмент из пяти слов меняет recall на 0.05 — меньше
    разброса между прогонами. Метрика по построению не могла показать
    эффект, даже если он есть, и все замеры честно сообщали «recall не
    растёт нигде». Здесь знаменатель — только сам замаскированный
    фрагмент, поэтому возврат виден.

    Считается по лучшему локальному совпадению: ищем, сколько слов
    фрагмента находится в гипотезе В ТОМ ЖЕ ПОРЯДКЕ (общие подпоследователь-
    ности), не требуя ни точной позиции, ни соседства. Позиция не важна —
    восстановленный фрагмент может встать чуть раньше или позже, важно,
    вернулось ли содержание.

    У метрики есть ненулевой фон: короткие служебные слова фрагмента
    («в», «до», «на») встречаются в записи и в других местах и совпадают
    случайно. Поэтому смотреть надо на РАЗМАХ между «фрагмента нет» и
    «фрагмент вернулся», а не на абсолютное значение."""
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
