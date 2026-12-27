"""Аргументы командной строки файлового конвейера."""


import argparse

from .phrasebook import load_phrasebook


def build_arg_parser() -> argparse.ArgumentParser:
    """Параметры командной строки конвейера."""
    def phrasebook_arg(path: str) -> tuple[str, ...]:
        try:
            return load_phrasebook(path)
        except (OSError, ValueError) as exc:
            raise argparse.ArgumentTypeError(f"Не удалось прочитать словарь {path}: {exc}") from exc

    ap = argparse.ArgumentParser(
        description="AM-радио аудио -> Whisper -> Qwen (восстановление+перевод) -> Russian TTS")
    ap.add_argument("audio", help="путь к исходному аудиофайлу (wav/mp3/...)")
    ap.add_argument("-o", "--output", help="путь к выходному mp3 (по умолчанию <имя>_ru.mp3 рядом с входом)")
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--phrasebook", metavar="PATH", type=phrasebook_arg, default=(),
                    help="лексическая подсказка для Whisper и восстановления: UTF-8, один оборот на строку")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--fallback-model", default="qwen2.5:7b",
                    help="резервная модель для перевода, если основная не проходит проверку "
                    "на транслитерацию за 3 попытки (пустая строка отключает резерв)")
    ap.add_argument("--second-voice", help="Экспериментальное разделение реплик по высоте голоса")
    ap.add_argument("--split-speakers", action="store_true",
                    help="искать смену говорящего на границах слов (требуется --second-voice)")
    ap.add_argument("--voice", default="ru-RU-DmitryNeural")
    ap.add_argument("--pause-gap", type=float, default=2.5,
                    help="минимальная пауза, считающаяся паузой (сек)")
    ap.add_argument("--log-file", help="путь к логу (по умолчанию <имя>_pipeline.log рядом с выходом)")
    ap.add_argument("--keep-intermediate", action="store_true", default=True,
                    help="сохранять промежуточные файлы (включено по умолчанию)")
    ap.add_argument("--no-verify", action="store_true",
                    help="отключить само-проверку восстановления/перевода LLM на выдумки (2 доп. запроса к Ollama)")
    ap.add_argument("--structured-llm", action="store_true",
                    help="JSON-протокол LLM: сохранять ID, порядок, типы блоков и таймкоды; "
                         "при нарушении структуры оставлять исходный таймлайн")
    ap.add_argument("--no-shorten", action="store_true",
                    help="не сокращать перевод, когда поправка скорости речи "
                    "упёрлась в предел (тогда останется ошибка тайминга)")
    ap.add_argument("--no-timing-align", action="store_true",
                    help="отключить подгонку скорости речи под длительность оригинала (2-й проход синтеза)")
    ap.add_argument("--rate-clamp", type=float, default=40.0,
                    help="макс. |изменение скорости речи| в процентах при подгонке тайминга (по умолчанию 40)")
    ap.add_argument("--tts-jobs", type=int, default=6,
                    help="сколько блоков озвучивать параллельно (edge-tts — сетевой сервис, "
                    "время уходит на ожидание ответа; по умолчанию 6)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="не прогревать модель Ollama в фоне во время работы Whisper")
    ap.add_argument("--word-conf", type=float, default=0.4,
                    help="порог УВЕРЕННОСТИ слова (вероятность 0..1): ниже — слово "
                    "считается неразобранным и помечается [...] для восстановления "
                    "(по умолчанию 0.4)")
    ap.add_argument("--segment-conf", type=float, default=-0.8,
                    help="порог средней логарифмической вероятности сегмента: ниже — "
                    "весь блок помечается как требующий восстановления (по умолчанию -0.8)")
    ap.add_argument("--no-gap-fill", action="store_true",
                    help="не восстанавливать содержимое утраченных фрагментов "
                    "отдельным запросом к LLM (по одному на каждый пропуск)")
    ap.add_argument("--min-language-prob", type=float, default=0.5,
                    help="ниже этой уверенности определения языка выдаётся "
                    "предупреждение: скорее всего распознана не речь, а шум")
    ap.add_argument("--nbest", type=int, default=1,
                    help="сколько гипотез распознавания подавать языковой модели. "
                    "1 (по умолчанию) — одна, как раньше. Больше 1 — распознаватель "
                    "прогоняется несколько раз с растущей температурой, и расходящиеся "
                    "варианты добавляются в промпт восстановления, как принято в GenSEC. "
                    "Каждая гипотеза стоит ещё одного прохода распознавания")
    ap.add_argument("--per-block-timing", action="store_true",
                    help="подгонять скорость речи ОТДЕЛЬНО для каждого блока по его "
                    "длительности в оригинале, а не одной общей поправкой на весь "
                    "ролик. Требует, чтобы число блоков после LLM совпало с исходным; "
                    "иначе автоматически откатывается на общую поправку")
    ap.add_argument("--whisper-guards", action="store_true",
                    help="включить штатные защиты Whisper от зацикливания "
                    "(откат по температуре, пороги сжатия и правдоподобия). "
                    "Выключены по умолчанию: порог сжатия принимает АМ-дубли "
                    "за сбой и способен выбросить всю речь")
    ap.add_argument("--no-tts", action="store_true",
                    help="остановиться после перевода. Нужно, когда "
                         "замеряется только текст, и когда edge-tts "
                         "недоступен: синтез идёт через сервис Microsoft")
    ap.add_argument("--no-gap-detect", action="store_true",
                    help="не отличать провалы сигнала от пауз диктора (тогда все "
                    "промежутки считаются паузами, как раньше)")
    ap.add_argument("--inner-loss", type=float, default=1.0,
                    help="минимальная длительность утраченного участка ВНУТРИ "
                         "распознанного блока (дырка в пословных таймкодах "
                         "или серия неуверенных слов); 0 — не искать")
    ap.add_argument("--gap-margin", type=float, default=0.35,
                    help="доля пути от уровня шума к уровню речи, выше которой "
                    "промежуток без распознанной речи считается провалом "
                    "разборчивости, а не паузой")
    return ap


def parse_args():
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.split_speakers and not args.second_voice:
        parser.error("--split-speakers требует --second-voice")
    return args
