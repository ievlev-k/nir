r"""Сверка чисел в README.md с машинными отчётами.

Зачем. Именно отсутствие такой проверки позволило дожить до сдачи двум
дефектам сразу: в таблице метрик строки двух сценариев замера оказались
переставлены местами (и озвучиваемый вывод получился обратным данным), а
таблица WER и показатели эталонного прогона остались от более старых
прогонов, чем лежащие рядом отчёты. Глазами такое не ловится: чисел
несколько десятков, и меняются они при каждом перезамере.

Проверяется ровно одно: каждое число, напечатанное в README, совпадает с
тем, что лежит в соответствующем `*_report.json`. Скрипт НЕ судит, хорош
результат или плох, — он судит, честно ли он переписан.

Запуск (после любого перезамера):
  python check_reports.py

Код возврата 1, если хоть одно расхождение — так его видно в CI и в
цепочке команд.
"""

import json
import os
import sys

# Стенд лежит в bench/, а пакет nir/ — рядом с ним, поэтому корень проекта
# добавляется в sys.path: так скрипт запускается и как `python bench/имя.py`,
# и как `python -m bench.имя`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nir import env_setup  # noqa: E402

env_setup.force_utf8_output()

# Скрипт сверяет README в КОРНЕ проекта, а сам лежит в bench/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

README = "README.md"


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_reference_run(readme, checks):
    """Таблица «Результаты (эталонный прогон)» против test_report.json."""
    r = load(os.path.join("runs", "test_report.json"))
    if r is None:
        checks.append(("runs/test_report.json отсутствует", False,
                       "прогоните python -m nir.pipeline data/test.wav -o runs/test_ru.mp3"))
        return
    expected = [
        (f"| Фактическая длительность после подгонки | {r['final_speech_duration_s']} с |",
         "длительность после подгонки"),
        (f"| Ошибка тайминга | {r['timing_error_percent']} % |", "ошибка тайминга"),
        (f"| Сырых сегментов Whisper | {r['whisper_raw_segments']} |", "сырых сегментов"),
        (f"| Речевых блоков после дедупликации | {r['speech_blocks_after_code_dedup']} |",
         "блоков после дедупликации"),
    ]
    for line, label in expected:
        checks.append((f"эталонный прогон: {label}", line in readme, line))


def check_eval_tables(readme, checks):
    """Обе таблицы раздела «Количественная оценка» против eval_report.json.

    Здесь же ловится перестановка сценариев местами: строка ищется вместе
    с названием сценария, поэтому поменять их местами незаметно нельзя."""
    rep = load(os.path.join("reports", "eval_report.json"))
    if rep is None:
        checks.append(("reports/eval_report.json отсутствует", False,
                       "прогоните python bench/evaluate_metrics.py"))
        return
    names = {"duplicates": "Повтор фразы", "dropouts": "Провал сигнала"}
    labels = {"+10dB": "+10 дБ", "+5dB": "+5 дБ", "+0dB": "0 дБ"}

    for key, v in rep["summary_by_scenario_and_snr"].items():
        scenario, snr = key.split("@")
        line = ("| %s | %s | %.3f | %.3f | %.3f |"
                % (names[scenario], labels[snr], v["raw_wer"],
                   v["after_dedup_wer"], v["after_llm_wer"]))
        checks.append((f"таблица WER: {names[scenario]} {labels[snr]}", line in readme, line))

    titles = {"duplicates": "| **Повтор фразы** (целевой артефакт) | сырой ASR",
              "dropouts": "| **Провал сигнала** (повторов нет) | сырой ASR"}
    for scenario, v in rep["summary_by_scenario"].items():
        rows = [
            (titles[scenario], "raw"),
            ("| | + дедупликация", "after_dedup"),
            ("| | + LLM", "after_llm"),
        ]
        for prefix, stage in rows:
            line = ("%s | %.3f | %.3f | %.3f | **%.1f** |"
                    % (prefix, v[f"{stage}_wer"], v[f"{stage}_word_recall"],
                       v[f"{stage}_insertion_rate"], v[f"{stage}_false_repeats"]))
            checks.append((f"таблица метрик: {scenario}/{stage}", line in readme, line))


def check_sweep_table(readme, checks):
    """Таблица развёртки по SNR против snr_sweep_report.json."""
    rep = load(os.path.join("reports", "snr_sweep_report.json"))
    if rep is None:
        checks.append(("reports/snr_sweep_report.json отсутствует", False,
                       "прогоните python bench/snr_sweep.py"))
        return
    for row in rep["summary"]:
        snr = row["snr_db"]
        label = "0 дБ" if snr == 0 else "+%d дБ" % int(snr)
        line = "| %.3f | %.3f |" % (row["recall_raw"], row["recall_llm"])
        checks.append((f"развёртка по SNR: recall при {label}", line in readme, line))


def check_restore_recall(readme, checks):
    """Таблица замера восстановления по фрагменту."""
    rep = load(os.path.join("reports", "restore_recall.json"))
    if rep is None:
        checks.append(("reports/restore_recall.json отсутствует", False,
                       "прогоните python bench/restore_recall.py"))
        return
    v = rep["summary"]
    rows = [
        ("| **recall по фрагменту** | **%.3f** | **%.3f** |"
         % (v["fragment_recall_raw"], v["fragment_recall_llm"]), "recall по фрагменту"),
        ("| общий `word_recall` (мерили раньше) | %.3f | %.3f |"
         % (v["word_recall_raw"], v["word_recall_llm"]), "общий word_recall"),
        ("| доля вставок | %.3f | **%.3f** |"
         % (v["insertion_rate_raw"], v["insertion_rate_llm"]), "доля вставок"),
    ]
    for line, label in rows:
        checks.append((f"восстановление по фрагменту: {label}", line in readme, line))


def check_compare_analogues(readme, checks):
    """Таблица сравнения с аналогами против reports/compare_analogues.json.

    Название системы входит в искомую строку — как и у сценариев замера,
    перестановку строк местами так не пропустить."""
    rep = load(os.path.join("reports", "compare_analogues.json"))
    if rep is None:
        checks.append(("reports/compare_analogues.json отсутствует", False,
                       "прогоните python bench/compare_analogues.py"))
        return
    for row in rep["summary"]:
        line = ("| %s | %.3f | %.3f | %.3f | %.2f |"
                % (row["label"], row["wer"], row["word_recall"],
                   row["insertion_rate"], row["false_repeats"]))
        checks.append((f"сравнение с аналогами: {row['label']}", line in readme, line))


def check_records_summary(readme, checks):
    """Сводка по каталогу записей эфира против new_records/summary.json."""
    path = os.path.join("data", "new_records", "summary.json")
    data = load(path)
    if data is None:
        checks.append((f"{path} отсутствует", False, "прогоните run_records.py"))
        return
    rows = data["records"] if isinstance(data, dict) and "records" in data else data
    if isinstance(rows, dict):
        rows = list(rows.values())
    ok_rows = [r for r in rows if r.get("ok")]
    total = lambda k: sum(r.get(k, 0) or 0 for r in ok_rows)  # noqa: E731

    pairs = [
        (f"| Записей обработано | {len(ok_rows)} из {len(rows)} |", "записей обработано"),
        (f"| Утраченных фрагментов найдено | {total('lost_fragments_detected')} |",
         "пропусков найдено"),
        (f"| Из них восстановлено LLM | **{total('lost_fragments_restored_by_llm')}** |",
         "пропусков восстановлено"),
        (f"| Неразобранных слов найдено / заполнено | {total('unclear_words_detected')} / "
         f"{total('unclear_words_filled_by_llm')} |", "неразобранных слов"),
    ]
    for line, label in pairs:
        checks.append((f"сводка по записям: {label}", line in readme, line))


def main():
    if not os.path.exists(README):
        sys.exit(f"Не найден {README} — запускать из корня проекта.")
    readme = open(README, encoding="utf-8").read()

    checks = []
    check_reference_run(readme, checks)
    check_eval_tables(readme, checks)
    check_sweep_table(readme, checks)
    check_restore_recall(readme, checks)
    check_compare_analogues(readme, checks)
    check_records_summary(readme, checks)

    bad = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        if not ok:
            print(f"[РАСХОЖДЕНИЕ] {name}")
            print(f"              в отчёте: {detail}")
    print(f"\nПроверено утверждений: {len(checks)}, расхождений: {len(bad)}")
    if bad:
        print("README расходится с отчётами — перепишите числа по свежим прогонам.")
        sys.exit(1)
    print("README соответствует отчётам.")


if __name__ == "__main__":
    main()
