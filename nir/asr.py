"""Распознавание Whisper и сбор альтернативных гипотез."""


import logging

from .losses import build_timeline
from .phrasebook import phrasebook_initial_prompt
from .timeline import normalize_for_compare


def collect_nbest(model, audio_path: str, primary: list, attempts: int,
                  pause_gap: float, conf_threshold: float,
                  word_conf_threshold: float, log: logging.Logger,
                  phrasebook: tuple[str, ...] = ()) -> dict:

    temperatures = [0.2, 0.4, 0.6, 0.8, 1.0][: max(0, attempts - 1)]
    primary_speech = [t for t in primary if t["type"] == "speech"]
    variants = {i: [] for i in range(len(primary_speech))}
    decode_opts = {"initial_prompt": phrasebook_initial_prompt(phrasebook)} if phrasebook else {}
    for temp in temperatures:
        segments, _info = model.transcribe(
            audio_path, condition_on_previous_text=False, temperature=temp,
            vad_filter=True, word_timestamps=True, **decode_opts)
        alt = build_timeline(list(segments), pause_gap, conf_threshold,
                             word_conf_threshold, log)
        alt_speech = [t for t in alt if t["type"] == "speech"]
        for i, block in enumerate(primary_speech):
            b0, b1 = block.get("start"), block.get("end")
            if b0 is None or b1 is None:
                continue
            overlapping = []
            for a in alt_speech:
                a0, a1 = a.get("start"), a.get("end")
                if a0 is None or a1 is None:
                    continue
                if min(b1, a1) - max(b0, a0) > 0.3:   # пересечение больше 0.3 с
                    overlapping.append(a["text"])
            text = " ".join(overlapping).strip()
            if not text:
                continue
            known = [block["text"]] + variants[i]
            if all(normalize_for_compare(text) != normalize_for_compare(k) for k in known):
                variants[i].append(text)
    total = sum(len(v) for v in variants.values())
    log.info("N-best: %d дополнительных прогонов, собрано %d альтернативных гипотез "
             "для %d блоков", len(temperatures), total,
             sum(1 for v in variants.values() if v))
    return variants


def transcribe_audio(args, log):
    """Этап 1: распознавание с пословными таймкодами и уверенностью.
    Возвращает (модель, сегменты, сведения о записи); модель нужна дальше
    для сбора N-best гипотез."""
    from faster_whisper import WhisperModel

    log.info("[1/5] Загрузка Whisper %s (%s/%s)...", args.whisper_size, args.device, args.compute_type)
    model = WhisperModel(args.whisper_size, device=args.device, compute_type=args.compute_type)
    log.info("[1/5] Транскрибация...")
    # Штатные защиты Whisper от зацикливания выключены по умолчанию: при
    # сильных замираниях они помогают, но порог сжатия принимает АМ-дубли за
    # сбой и способен выбросить всю речь (замер bench/repeat_origin.py).
    decode_opts = dict(temperature=0.0)
    if args.whisper_guards:
        decode_opts = dict(
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        log.info("Включены штатные защиты Whisper от зацикливания "
                 "(откат по температуре, пороги сжатия и правдоподобия)")
    phrasebook = getattr(args, "phrasebook", ())
    if phrasebook:
        decode_opts["initial_prompt"] = phrasebook_initial_prompt(phrasebook)
    segments, info = model.transcribe(
        args.audio,
        condition_on_previous_text=False,
        vad_filter=True,
        word_timestamps=True,
        **decode_opts,
    )
    segments_list = list(segments)
    log.info("Язык: %s (%.2f), сегментов: %d", info.language, info.language_probability, len(segments_list))
    return model, segments_list, info
