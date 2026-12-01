"""Автономные юнит-тесты чистых функций pipeline.py (без GPU/Ollama/сети).

Запуск: python test_pipeline_units.py
"""

import logging
import os
import sys

import numpy as _np

# Тест лежит в tests/, а пакет nir/ — в корне проекта рядом с ним.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nir.pipeline import (
    build_timeline,
    find_inner_losses,
    clean_response,
    collapse_internal_repeats,
    cyrillic_ratio,
    extract_after_marker,
    filter_invented_pauses,
    gap_classifier_from_samples,
    foreign_cyrillic_stats,
    looks_like_russian,
    restore_gaps_with_llm,
    merge_duplicates,
    normalize_for_compare,
    parse_llm_timeline,
    strip_label_preamble,
    timeline_to_text,
)

from nir.metrics import evaluate as evaluate_metrics_all
from nir.metrics import bootstrap_ci, false_repeats, fragment_recall
from nir.metrics import paired_delta_ci

_QUIET_LOG = logging.getLogger("test-quiet")
_QUIET_LOG.addHandler(logging.NullHandler())
_QUIET_LOG.propagate = False


def check(name, condition):
    status = "OK  " if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def test_parse_llm_timeline_single_line():
    raw = "Привет мир [[ПАУЗА 2.5с]] Как дела"
    tl = parse_llm_timeline(raw)
    assert len(tl) == 3
    assert tl[0] == {"type": "speech", "text": "Привет мир"}
    assert tl[1] == {"type": "pause", "duration": 2.5}
    assert tl[2] == {"type": "speech", "text": "Как дела"}


def test_parse_llm_timeline_multiline_and_comma_decimal():
    raw = "Первый блок\n[[ПАУЗА 3,2с]]\nВторой блок"
    tl = parse_llm_timeline(raw)
    assert [t["type"] for t in tl] == ["speech", "pause", "speech"]
    assert tl[1]["duration"] == 3.2


def test_clean_response_strips_markdown_and_separators():
    raw = "```\nтекст 1\n---\nтекст 2\n\n```"
    cleaned = clean_response(raw)
    assert cleaned == "текст 1\nтекст 2"


def test_normalize_for_compare_handles_arabic_letter_variants():
    a = normalize_for_compare("اين حكومت ايه ها")
    b = normalize_for_compare("این حکومت ایه ها.")
    assert a == b


def test_merge_duplicates_merges_similar_neighbors():
    timeline = [
        {"type": "speech", "text": "این حکومت ایه ها است"},
        {"type": "pause", "duration": 1.0},
        {"type": "speech", "text": "این حکومت ایه ها است"},
        {"type": "speech", "text": "این حکومت ایه ها است، دقیقا"},
        {"type": "speech", "text": "یک جمله کاملا متفاوت و بدون شباهت"},
    ]
    merged = merge_duplicates(timeline)
    speech = [t for t in merged if t["type"] == "speech"]
    assert len(speech) == 2
    assert speech[0]["text"] == "این حکومت ایه ها است، دقیقا"
    assert not any(t["type"] == "pause" for t in merged)


def test_merge_duplicates_preserves_and_spans_raw_fields():
    """На сыром таймлайне служебные поля блока сохраняются, а интервал
    start/end расширяется на весь диапазон дублей."""
    timeline = [
        {"type": "speech", "text": "این حکومت ایه ها است", "start": 0.0, "end": 2.0,
         "confidence": -0.3, "filled": True},
        {"type": "pause", "duration": 1.0},
        {"type": "speech", "text": "این حکومت ایه ها است، دقیقا", "start": 3.0, "end": 5.5,
         "confidence": -0.5, "filled": True},
    ]
    merged = merge_duplicates(timeline)
    speech = [t for t in merged if t["type"] == "speech"]
    assert len(speech) == 1
    assert speech[0]["text"] == "این حکومت ایه ها است، دقیقا"
    assert speech[0]["start"] == 0.0
    assert speech[0]["end"] == 5.5


def test_extract_after_marker_strips_echoed_preamble():
    """Маркер отсекает повторённое моделью условие задачи: остаётся только
    текст после последнего вхождения маркера."""
    raw = "ПРАВИЛА:\n1. Пиши по-русски.\n###ПЕРЕВОД###\nЭкономика и энергия."
    assert extract_after_marker(raw, "###ПЕРЕВОД###") == "Экономика и энергия."
    # если маркера нет — текст возвращается как есть, не теряется
    assert extract_after_marker("просто текст", "###ПЕРЕВОД###") == "просто текст"
    # Модели переставляют пробелы и добавляют разметку вокруг маркера.
    for variant in ("### ПЕРЕВОД ###", "**###ПЕРЕВОД###**", "#ПЕРЕВОД#"):
        assert extract_after_marker(f"преамбула\n{variant}\nЭкономика.",
                                    "###ПЕРЕВОД###") == "Экономика."


def test_timeline_to_text_roundtrip_with_parse():
    timeline = [
        {"type": "speech", "text": "блок один"},
        {"type": "pause", "duration": 1.5},
        {"type": "speech", "text": "блок два"},
    ]
    text = timeline_to_text(timeline)
    assert parse_llm_timeline(text) == timeline


def test_looks_like_russian_rejects_transliteration_and_neighbour_language():
    """Два вида брака перевода: фонетическая транслитерация кириллицей и
    сползание в соседний славянский язык."""
    good = "Говорят, что они боятся за свою экономику и энергетику. Это не так."
    translit = "ке миген эн хо тарситен эр бай эктесад ва энержишон"
    ukrainian_like = "кто мігн айн ті трисяють з економікою та енергією і це не так"

    assert looks_like_russian(good)
    assert cyrillic_ratio(good) >= 0.5
    assert not looks_like_russian(translit)
    assert not looks_like_russian(ukrainian_like)
    assert foreign_cyrillic_stats(ukrainian_like)[0] >= 3
    assert foreign_cyrillic_stats(good) == (0, 0.0)


def test_strip_label_preamble_removes_answer_header():
    """Строка-заголовок перед правкой не должна попадать в озвучку."""
    raw = "ИСПРАВЛЕННЫЙ полный перевод:\nблок один\nблок два"
    assert strip_label_preamble(raw) == "блок один\nблок два"
    # обычный текст без заголовка не трогаем
    assert strip_label_preamble("блок один\nблок два") == "блок один\nблок два"
    # ответ, целиком состоящий из «заголовка», не должен схлопнуться в пустоту
    assert strip_label_preamble("Итог:") == "Итог:"


def test_filter_invented_pauses_consumes_each_allowed_pause_once():
    """Размноженная копия существующей паузы — такая же выдумка, как новая."""
    timeline = [
        {"type": "speech", "text": "блок один"},
        {"type": "pause", "duration": 3.0},
        {"type": "speech", "text": "блок два"},
        {"type": "pause", "duration": 3.0},
        {"type": "speech", "text": "блок три"},
    ]
    filtered = filter_invented_pauses(timeline, [3.0], _QUIET_LOG)
    assert [t["type"] for t in filtered] == ["speech", "pause", "speech", "speech"]


class _FakeWord:
    def __init__(self, word, probability, start=None, end=None):
        self.word = word
        self.probability = probability
        self.start = start
        self.end = end


class _FakeSegment:
    def __init__(self, start, end, words, avg_logprob):
        self.start = start
        self.end = end
        self.words = words
        self.avg_logprob = avg_logprob


def test_build_timeline_marks_unclear_words():
    """Слово с низкой вероятностью помечается [...], а блок с ним — как
    требующий восстановления."""
    seg = _FakeSegment(0.0, 3.0, [
        _FakeWord(" Внимание", 0.99),
        _FakeWord(" борт", 0.12),
        _FakeWord(" на", 0.98),
        _FakeWord(" связи", 0.95),
    ], avg_logprob=-0.3)
    tl = build_timeline([seg], pause_gap=2.5, conf_threshold=-0.8,
                        word_conf_threshold=0.4, log=_QUIET_LOG)
    speech = [t for t in tl if t["type"] == "speech"]
    assert len(speech) == 1
    assert speech[0]["unclear_words"] == 1
    assert "[...]" in speech[0]["text"]
    assert speech[0]["filled"] is False
    # Уверенный сегмент не помечается
    ok_seg = _FakeSegment(0.0, 2.0, [_FakeWord(" всё", 0.97)], avg_logprob=-0.2)
    ok_tl = build_timeline([ok_seg], 2.5, -0.8, 0.4, _QUIET_LOG)
    assert ok_tl[0]["unclear_words"] == 0 and ok_tl[0]["filled"] is True


def test_build_timeline_low_confidence_segment_keeps_text():
    """Текст неуверенного сегмента сохраняется и лишь помечается: по пустому
    месту восстанавливать нечего."""
    seg = _FakeSegment(0.0, 3.0, [_FakeWord(" неразборчивая", 0.9),
                                  _FakeWord(" фраза", 0.9)], avg_logprob=-1.5)
    tl = build_timeline([seg], 2.5, -0.8, 0.4, _QUIET_LOG)
    assert tl[0]["text"] == "неразборчивая фраза"
    assert tl[0]["low_confidence"] is True
    assert tl[0]["filled"] is False


def test_build_timeline_keeps_languages_without_word_separator():
    """Токены несут свой пробел: у языков без словоразделителя его нет, и
    принудительная склейка через пробел разрушила бы текст."""
    zh = _FakeSegment(0.0, 3.2, [_FakeWord(c, 0.95) for c in "上海对外经贸"], -0.09)
    assert build_timeline([zh], 2.5, -0.8, 0.4, _QUIET_LOG)[0]["text"] == "上海对外经贸"
    en = _FakeSegment(0.0, 2.0, [_FakeWord(" With", 0.95), _FakeWord(" wit,", 0.95)], -0.2)
    assert build_timeline([en], 2.5, -0.8, 0.4, _QUIET_LOG)[0]["text"] == "With wit,"


def test_build_timeline_distinguishes_lost_fragment_from_pause():
    """Промежуток, где сигнал был, а речь не распознана, — утраченный
    фрагмент; где сигнала не было — пауза диктора."""
    segs = [_FakeSegment(0.0, 2.0, [_FakeWord(" раз", 0.95)], -0.2),
            _FakeSegment(6.0, 8.0, [_FakeWord(" два", 0.95)], -0.2)]

    quiet = build_timeline(segs, 2.5, -0.8, 0.4, _QUIET_LOG,
                           gap_classifier=lambda a, b: False)
    assert [t["type"] for t in quiet] == ["speech", "pause", "speech"]

    noisy = build_timeline(segs, 2.5, -0.8, 0.4, _QUIET_LOG,
                           gap_classifier=lambda a, b: True)
    assert [t["type"] for t in noisy] == ["speech", "lost", "speech"]
    assert noisy[1]["duration"] == 4.0


def test_lost_marker_survives_serialisation_roundtrip():
    timeline = [
        {"type": "speech", "text": "блок один"},
        {"type": "lost", "duration": 3.5},
        {"type": "pause", "duration": 2.5},
        {"type": "speech", "text": "блок два"},
    ]
    assert parse_llm_timeline(timeline_to_text(timeline)) == timeline


def test_filter_invented_pauses_checks_lost_markers_too():
    """Выдуманный пропуск вставляет тишину туда, где передача шла
    непрерывно, поэтому проверяется как и пауза."""
    timeline = [
        {"type": "speech", "text": "блок один"},
        {"type": "lost", "duration": 3.0},
        {"type": "speech", "text": "блок два"},
        {"type": "lost", "duration": 9.9},
        {"type": "speech", "text": "блок три"},
    ]
    filtered = filter_invented_pauses(timeline, [], _QUIET_LOG, allowed_lost=[3.0])
    assert [t["type"] for t in filtered] == ["speech", "lost", "speech", "speech"]


def test_parse_llm_timeline_strips_block_prefix():
    """Служебный префикс «БЛОК 3:» из промпта не должен доходить до
    синтеза."""
    tl = parse_llm_timeline("БЛОК 0: Ветер у поверхности\n"
                            "БЛОК 12. Полоса свободна\n"
                            "обычная строка без префикса")
    assert [t["text"] for t in tl] == ["Ветер у поверхности",
                                       "Полоса свободна",
                                       "обычная строка без префикса"]


def test_parse_llm_timeline_strips_leaked_timecode():
    """Таймкод блока «[12.7с-15.7с]» из промпта не должен доходить до
    синтеза."""
    tl = parse_llm_timeline("[0.0с-5.0с] I thought her words were powerful\n"
                            "БЛОК 3: [12.7с-15.7с] второй блок\n"
                            "[3,2с-8,9с] запятая как разделитель дробной части")
    assert [t["text"] for t in tl] == ["I thought her words were powerful",
                                       "второй блок",
                                       "запятая как разделитель дробной части"]
    # Таймкод ВНУТРИ фразы — это уже часть текста, его трогать нельзя.
    inside = parse_llm_timeline("обычный текст [1.0с-2.0с] внутри")
    assert inside[0]["text"] == "обычный текст [1.0с-2.0с] внутри"


def test_collapse_internal_repeats():
    """Зацикливание внутри одного сегмента межблочная дедупликация не видит,
    его схлопывает отдельная функция."""
    assert collapse_internal_repeats(
        "Köszönöm, hogy megnéztétek, és köszönöm, hogy megnéztétek."
    ) == "Köszönöm, hogy megnéztétek,"
    assert collapse_internal_repeats(
        "это правительство наше это правительство наше") == "это правительство наше"
    # Обычная фраза без повторов не должна страдать.
    fine = "Внимание борт семь четыре пять диспетчер круга на связи"
    assert collapse_internal_repeats(fine) == fine
    # Слишком короткий повтор (меньше min_repeat_words) не трогаем.
    assert collapse_internal_repeats("да да") == "да да"


def test_parse_llm_timeline_strips_leaked_confidence_note():
    """Пометка уверенности блока «(нужно восстановить)» не должна доходить
    до синтеза."""
    tl = parse_llm_timeline("Köszönöm, hogy megnéztétek. (нужно восстановить)\n"
                            "второй блок (уверенно)")
    assert [t["text"] for t in tl] == ["Köszönöm, hogy megnéztétek.", "второй блок"]
    # Обычные скобки в середине фразы — часть текста.
    keep = parse_llm_timeline("текст (в скобках) продолжается")
    assert keep[0]["text"] == "текст (в скобках) продолжается"


def test_cyrillic_ratio_rejects_empty_text():
    """Пустой ответ — это отсутствие перевода, а не безупречная кириллица."""
    assert cyrillic_ratio("") == 0.0
    assert cyrillic_ratio("   ") == 0.0


_REF = ("всем судам в северном районе передаёт береговая радиостанция "
        "штормовое предупреждение остаётся в силе")


def test_metrics_separate_restoration_from_hallucination():
    """Пара (recall, доля вставок) отличает восстановление от сочинения:
    восстановление поднимает recall, сочинение — вставки."""
    lost = "всем судам в северном районе передаёт береговая радиостанция"
    invented = lost + " всем судам соблюдать осторожность при движении"

    m_lost = evaluate_metrics_all(_REF, lost)
    m_ok = evaluate_metrics_all(_REF, _REF)
    m_inv = evaluate_metrics_all(_REF, invented)

    # Потеря содержания видна по recall, вставок нет.
    assert m_lost["word_recall"] < 1.0 and m_lost["insertion_rate"] == 0.0
    # Верное восстановление возвращает recall к единице.
    assert m_ok["word_recall"] == 1.0
    # Сочинение НЕ повышает recall, но повышает вставки.
    assert m_inv["word_recall"] == m_lost["word_recall"]
    assert m_inv["insertion_rate"] > 0


def test_false_repeats_detects_am_duplication():
    """Штрафуется только избыточный повтор: тот, что есть в эталоне, —
    законный."""
    duplicated = ("всем судам в северном районе передаёт береговая радиостанция "
                  "передаёт береговая радиостанция "
                  "штормовое предупреждение остаётся в силе")
    assert evaluate_metrics_all(_REF, duplicated)["false_repeats"] > 0
    assert evaluate_metrics_all(_REF, _REF)["false_repeats"] == 0
    # Повтор, который ЕСТЬ в эталоне, ложным не считается.
    ref_rep = "приём приём как слышно приём приём как слышно"
    assert evaluate_metrics_all(ref_rep, ref_rep)["false_repeats"] == 0


def test_looks_like_russian_accepts_short_radio_phrase():
    """В короткой реплике радиообмена служебное слово законно одно, и
    требование двух разных на неё не распространяется."""
    assert looks_like_russian("прошу приоритета для 7-9, просто жду вашего разрешения")
    assert looks_like_russian("[неразборчиво] внешний маркер и [неразборчиво] внутренний маркер")


def test_looks_like_russian_still_rejects_short_gibberish():
    """Послабление для коротких фраз не пропускает транслитерацию: в ней нет
    ни одного русского служебного слова."""
    assert not looks_like_russian("аста кеде мардом шахр зендеги миконанд хамише донбале")
    assert not looks_like_russian(
        "ин аст ке мардом дар ин шахр зендеги миконанд ва хамишэ бэ донбале кар хастанд")


def test_restore_gaps_accepts_prev_context():
    """Потоковая схема передаёт хвост предыдущего окна: имя, которым
    пользуется тело функции, должно быть в её сигнатуре."""
    import inspect
    params = inspect.signature(restore_gaps_with_llm).parameters
    assert "prev_context" in params
    body = inspect.getsource(restore_gaps_with_llm)
    used = {n for n in ("prev_context",) if n in body}
    assert used <= set(params), "тело использует имя, которого нет в сигнатуре"


def _speech_like(sample_rate=16000, seconds=2.0, level=0.3, seed=0):
    """Отрезок, похожий на речь по уровню: шумовая заливка нужной громкости."""
    rng = _np.random.default_rng(seed)
    return (rng.normal(0, level, int(sample_rate * seconds))).astype(_np.float32)


def test_gap_classifier_does_not_call_noisy_pause_a_lost_fragment():
    """Запись из речи (уровень 0.3) и пауз с заметным шумом (0.03): пауза
    обязана остаться паузой, иначе LLM восстанавливает молчание."""
    sr = 16000
    speech = _speech_like(sr, 2.0, level=0.3, seed=1)
    pause = _speech_like(sr, 1.0, level=0.03, seed=2)   # шум в паузе, не тишина
    samples = _np.concatenate([speech, pause, speech, pause, speech])
    cls = gap_classifier_from_samples(samples, sr)
    assert cls(2.0, 3.0) is False, "пауза с шумом принята за утраченный фрагмент"
    assert cls(5.0, 6.0) is False


def test_gap_classifier_still_detects_unintelligible_transmission():
    """Промежуток, где передача шла на уровне речи, но разобрать её не
    удалось, обязан быть отмечен как утраченный фрагмент."""
    sr = 16000
    speech = _speech_like(sr, 2.0, level=0.3, seed=3)
    garbled = _speech_like(sr, 1.0, level=0.28, seed=4)  # громко, но не речь
    pause = _speech_like(sr, 1.0, level=0.02, seed=5)
    samples = _np.concatenate([speech, garbled, pause, speech])
    cls = gap_classifier_from_samples(samples, sr)
    assert cls(2.0, 3.0) is True, "громкий неразборчивый участок не отмечен"
    assert cls(3.0, 4.0) is False


def test_merge_duplicates_keeps_pause_after_its_speech_block():
    """Пауза обязана остаться после того блока, за которым она шла: иначе
    при синтезе тишина встаёт на блок раньше и ритм ломается."""
    timeline = [
        {"type": "speech", "text": "Первый совершенно уникальный блок текста"},
        {"type": "pause", "duration": 3.0},
        {"type": "speech", "text": "Второй абсолютно другой блок про погоду"},
    ]
    merged = merge_duplicates(timeline)
    assert [t["type"] for t in merged] == ["speech", "pause", "speech"]
    assert merged[0]["text"].startswith("Первый")
    assert merged[1]["duration"] == 3.0


def test_merge_duplicates_keeps_trailing_pause():
    """Завершающая пауза не должна пропадать."""
    timeline = [
        {"type": "speech", "text": "Единственный блок речи в этом таймлайне"},
        {"type": "pause", "duration": 2.0},
    ]
    merged = merge_duplicates(timeline)
    assert [t["type"] for t in merged] == ["speech", "pause"]
    assert merged[1]["duration"] == 2.0


def test_false_repeats_ignores_novel_ngrams():
    """Метрика считает повторы, а не любые новые n-граммы: гипотеза без
    повторов не должна штрафоваться."""
    reference = "один два три четыре пять шесть семь восемь"
    no_repeats = "альфа браво чарли дельта эхо фокстрот гольф хотел"
    with_duplicate = "один два три один два три четыре пять шесть семь восемь"
    assert false_repeats(reference, no_repeats) == 0
    assert false_repeats(reference, with_duplicate) > 0
    assert false_repeats(reference, reference) == 0


def test_metrics_ignore_timeline_markers():
    """Служебные маркеры таймлайна не должны попадать в метрики как речь."""
    reference = "передаём сводку обстановки за истекшие сутки"
    with_markers = "[[ПРОПУСК 16.2с]] передаём сводку обстановки [[ПАУЗА 3.0с]] за истекшие сутки"
    stats = evaluate_metrics_all(reference, with_markers)
    assert stats["insertion_rate"] == 0.0
    assert stats["word_recall"] == 1.0
    assert stats["wer"] == 0.0


def test_marker_with_single_brackets_is_not_spoken():
    """Маркер с одинарными скобками «[ПРОПУСК 5.5с]» должен разбираться как
    маркер, а не уходить в текст и в озвучку."""
    raw = ("Ветер северо-западный, порывы до 18 метров,\n[ПРОПУСК 5.5с]\n"
           "маршрутов и поддерживает связь.\n[ПАУЗА 2.0с]\nКонец передачи.")
    tl = parse_llm_timeline(raw)
    assert [t["type"] for t in tl] == ["speech", "lost", "speech", "pause", "speech"]
    assert tl[1]["duration"] == 5.5 and tl[3]["duration"] == 2.0
    assert all("ПРОПУСК" not in t.get("text", "") for t in tl)
    # Маркер неразобранного слова при этом остаётся словом, а не маркером.
    assert parse_llm_timeline("Ветер [...] метров")[0]["text"] == "Ветер [...] метров"
    # И в метрики одинарный маркер тоже не попадает как слова.
    stats = evaluate_metrics_all("ветер северо западный", "ветер [ПРОПУСК 5.5с] северо западный")
    assert stats["insertion_rate"] == 0.0


def test_fragment_recall_sees_what_word_recall_misses():
    """У `fragment_recall` знаменатель — сам утраченный фрагмент: общий
    recall на длинной записи от возврата нескольких слов почти не двигается."""
    reference = ("передаём сводку обстановки за истекшие сутки в районе северного "
                 "побережья сохраняется сложная метеорологическая обстановка ветер "
                 "северо западный от семи до двенадцати метров в секунду")
    fragment = "в районе северного побережья"
    lost = reference.replace(fragment + " ", "")
    restored = reference

    # Нижняя граница не равна нулю: короткие служебные слова совпадают
    # случайно. Важен размах между «фрагмента нет» и «фрагмент вернулся».
    assert fragment_recall(fragment, lost) <= 0.3
    assert fragment_recall(fragment, restored) == 1.0

    # Общий recall на том же событии меняется меньше чем на 0.2.
    from nir.metrics import word_recall
    assert word_recall(reference, restored) - word_recall(reference, lost) < 0.2


def test_fragment_recall_ignores_position():
    """Важно, вернулось ли содержание, а не в той же ли оно позиции."""
    fragment = "аварийная частота прослушивается круглосуточно"
    assert fragment_recall(fragment, "в начале " + fragment) == 1.0
    assert fragment_recall(fragment, fragment + " в конце") == 1.0
    assert fragment_recall(fragment, "совершенно другой текст без совпадений") == 0.0


def test_gap_classifier_survives_flat_recording():
    """Запись без перепада уровня: различать нечем, все промежутки —
    паузы."""
    sr = 16000
    cls = gap_classifier_from_samples(_np.full(sr * 3, 0.1, dtype=_np.float32), sr)
    assert cls(1.0, 2.0) is False


def test_inner_loss_found_in_word_time_hole():
    """Распознаватель сшил речь через заглушенный фрагмент: слова по краям
    есть, между ними дырка в таймкодах. Это пропуск внутри блока, и прежний
    классификатор промежутков его не видел."""
    seg = _FakeSegment(0.0, 9.0, [
        _FakeWord(" вышка", 0.95, 0.0, 1.0),
        _FakeWord(" борт", 0.93, 1.0, 2.0),
        _FakeWord(" снижение", 0.9, 6.0, 7.0),
        _FakeWord(" разрешаю", 0.92, 7.0, 8.0),
    ], avg_logprob=-0.3)
    tl = build_timeline([seg], 2.5, -0.8, 0.4, _QUIET_LOG,
                        gap_classifier=lambda a, b: True, inner_loss_min=1.0)
    assert [t["type"] for t in tl] == ["speech", "lost", "speech"]
    assert tl[1]["duration"] == 4.0
    assert tl[1]["origin"] == "hole"
    assert tl[0]["text"] == "вышка борт"
    assert tl[2]["text"] == "снижение разрешаю"


def test_inner_loss_ignores_hole_without_signal():
    """В дырке тихо — диктор молчал внутри фразы. Восстанавливать нечего, и
    выдавать это за утраченное содержание нельзя."""
    seg = _FakeSegment(0.0, 9.0, [
        _FakeWord(" раз", 0.95, 0.0, 1.0),
        _FakeWord(" два", 0.95, 6.0, 7.0),
    ], avg_logprob=-0.3)
    tl = build_timeline([seg], 2.5, -0.8, 0.4, _QUIET_LOG,
                        gap_classifier=lambda a, b: False, inner_loss_min=1.0)
    assert [t["type"] for t in tl] == ["speech"]
    assert tl[0]["text"] == "раз два"


def test_inner_loss_found_in_run_of_unclear_words():
    """Подряд идущие неуверенные слова — это неразборчивый участок, а не
    отдельные пропущенные слова: классификатор промежутков здесь не нужен,
    слова распознаны, значит передача шла."""
    seg = _FakeSegment(0.0, 5.0, [
        _FakeWord(" вышка", 0.95, 0.0, 1.0),
        _FakeWord(" бубу", 0.1, 1.0, 2.0),
        _FakeWord(" бабa", 0.1, 2.0, 3.0),
        _FakeWord(" связи", 0.9, 3.0, 4.0),
    ], avg_logprob=-0.3)
    tl = build_timeline([seg], 2.5, -0.8, 0.4, _QUIET_LOG, inner_loss_min=1.0)
    assert [t["type"] for t in tl] == ["speech", "lost", "speech"]
    assert tl[1]["origin"] == "unclear"
    assert tl[1]["duration"] == 2.0
    assert "[...]" not in tl[0]["text"] and "[...]" not in tl[2]["text"]


def test_inner_loss_does_not_swallow_the_whole_block():
    """Если неуверенны ВСЕ слова блока, участок не выделяется: иначе от
    блока не осталось бы текста, а распознанное с пометками полезнее
    пустого места."""
    seg = _FakeSegment(0.0, 3.0, [
        _FakeWord(" бубу", 0.1, 0.0, 1.0),
        _FakeWord(" бабa", 0.1, 1.0, 2.0),
    ], avg_logprob=-1.2)
    tl = build_timeline([seg], 2.5, -0.8, 0.4, _QUIET_LOG, inner_loss_min=1.0)
    assert [t["type"] for t in tl] == ["speech"]
    assert tl[0]["unclear_words"] == 2
    assert "[...]" in tl[0]["text"]


def test_inner_loss_is_off_when_threshold_is_zero():
    """Нулевой порог выключает поиск: прежнее поведение сохраняется."""
    seg = _FakeSegment(0.0, 9.0, [
        _FakeWord(" раз", 0.95, 0.0, 1.0),
        _FakeWord(" два", 0.95, 6.0, 7.0),
    ], avg_logprob=-0.3)
    tl = build_timeline([seg], 2.5, -0.8, 0.4, _QUIET_LOG,
                        gap_classifier=lambda a, b: True, inner_loss_min=0.0)
    assert [t["type"] for t in tl] == ["speech"]


def test_find_inner_losses_needs_timecodes():
    """Без пословных таймкодов искать нечем — пустой список, а не падение."""
    words = [_FakeWord(" раз", 0.95), _FakeWord(" два", 0.1)]
    assert find_inner_losses(words, 0.4, 1.0) == []


def test_bootstrap_ci_brackets_the_mean():
    """Интервал должен накрывать среднее и быть уже разброса самих точек."""
    values = [0.19, 0.21, 0.20, 0.22, 0.18]
    low, high = bootstrap_ci(values, seed=1)
    mean = sum(values) / len(values)
    assert low <= mean <= high
    assert low >= min(values) and high <= max(values)


def test_bootstrap_ci_needs_at_least_two_points():
    """По одной точке интервала нет — и выдумывать его нельзя."""
    assert bootstrap_ci([0.2]) is None
    assert bootstrap_ci([]) is None


def test_paired_delta_ci_keeps_zero_when_there_is_no_gain():
    """Главный случай замеров: прибавка в пределах разброса. Ноль обязан
    остаться внутри интервала, иначе выводы будут смелее данных."""
    before = [0.20, 0.20, 0.20, 0.20, 0.20]
    after = [0.21, 0.19, 0.22, 0.18, 0.20]
    low, high = paired_delta_ci(before, after, seed=1)
    assert low < 0 < high


def test_paired_delta_ci_shows_a_real_gain():
    """Настоящая прибавка интервалом подтверждается: ноль вне него."""
    before = [0.20, 0.20, 0.20, 0.20]
    after = [0.40, 0.42, 0.39, 0.41]
    low, high = paired_delta_ci(before, after, seed=1)
    assert low > 0


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    results = []
    for t in tests:
        try:
            t()
            results.append(check(t.__name__, True))
        except AssertionError:
            results.append(check(t.__name__, False))
    if all(results):
        print(f"\n{len(results)} тестов пройдено.")
    else:
        raise SystemExit(f"\n{results.count(False)} из {len(results)} тестов упали.")


if __name__ == "__main__":
    main()
