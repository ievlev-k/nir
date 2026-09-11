r"""Где восстановление содержания работает, а где начинает сочинять.

Вопрос, на который отвечает этот стенд: **при каком отношении сигнал/шум
LLM-восстановление возвращает утраченное содержание, а при каком просто
дописывает правдоподобный текст.** Граница между этими режимами до сих пор
не была измерена, хотя риск сочинения записан в ограничениях метода с
самого начала.

Почему нужен именно радиочастотный тракт. `evaluate_metrics.py` портит уже
демодулированный звук — этого достаточно для метрик, но не для вопроса о
пороге: при разных SNR по-разному ведут себя детектор и шумоподавитель, и
именно они определяют, что вообще дойдёт до распознавателя. Здесь сигнал
модулируется, портится и демодулируется настоящим трактом из
`rf_frontend.py` — тем же, что стоит в схемах GNU Radio.

Как читать результат. Сравниваются две стадии относительно эталонного
текста: сырой ASR и он же после LLM-восстановления.

  * **recall** — доля эталонных слов, дошедших до результата. Растёт, если
    восстановление вернуло то, что было сказано на самом деле.
  * **ложные повторы** — n-граммы, повторённые чаще, чем в эталоне. Растут,
    когда модель дописывает правдоподобное вместо утраченного.

Эти две метрики разделяют восстановление и сочинение: настоящее
восстановление поднимает recall, не трогая повторы; сочинение поднимает
повторы, не трогая recall. По одному WER эти случаи неразличимы (проверено
в прошлых замерах: удаление дубля не меняет расстояние Левенштейна вовсе).

Запуск (окружение radioconda — нужен GNU Radio):
  D:\radio\python.exe bench\snr_sweep.py   # -> reports\snr_sweep_report.json
Нужна поднятая Ollama с моделью восстановления.
"""

import argparse
import json
import logging
import os
import sys
import tempfile

# OpenMP, каталоги CUDA и UTF-8-вывод — всё до тяжёлых импортов,
# подробности в env_setup.py. Прогон длинный, вывод обычно
# перенаправляют в файл, поэтому UTF-8 здесь обязателен.
# Стенд лежит в bench/, а пакет nir/ — рядом с ним, поэтому корень проекта
# добавляется в sys.path: так скрипт запускается и как `python bench/имя.py`,
# и как `python -m bench.имя`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nir import env_setup  # noqa: E402

env_setup.prepare(utf8=True)


# Пути по умолчанию считаются от КОРНЯ проекта, а не от текущего каталога:
# стенд лежит в bench/, а данные и отчёты — в data/ и reports/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from gnuradio import blocks, gr
from openai import OpenAI

# Приёмный тракт и генератор тестового IQ живут рядом со схемами GNU Radio.
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "recordings"))
import make_rf_iq  # noqa: E402
import rf_frontend  # noqa: E402
from bench.evaluate_metrics import restore_text, transcribe  # noqa: E402
from nir.am_channel_sim import read_audio, write_wav  # noqa: E402
from nir.metrics import false_repeats, insertion_rate, word_error_rate, word_recall  # noqa: E402
from nir.pipeline import (  # noqa: E402
    build_timeline,
    count_lost,
    make_gap_classifier,
    restore_gaps_with_llm,
    timeline_to_text,
)

# Шаг 3 дБ: мельче не имеет смысла, разброс между сидами того же порядка.
SNR_LEVELS_DB = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 20.0]
SEEDS = [1, 2]

# Провалы передачи фиксированы во всех точках: меняться должен ТОЛЬКО шум,
# иначе непонятно, чем вызвана разница — уровнем шума или тем, что в одной
# записи пропусков было больше.
CHANNEL = dict(fade_rate_hz=0.2, fade_depth=0.7, n_dropouts=2,
               dropout_len_s=1.5)


import atexit
import shutil

# Один каталог на весь прогон под перезаписываемый IQ-файл.
_IQ_DIR = tempfile.mkdtemp(prefix="snr_sweep_")
atexit.register(shutil.rmtree, _IQ_DIR, True)


def demodulate(iq: np.ndarray, mode: str) -> np.ndarray:
    """Пропускает IQ через настоящий приёмный тракт, без ограничения темпа.

    throttle здесь не нужен и вреден: он растянул бы каждую точку замера на
    длительность записи. Ограничение темпа нужно ИИ-блоку, который считает
    окна по времени, а тракт от него не зависит.
    """
    # Через файл, а не vector_source_c: минута записи — это пятнадцать
    # миллионов отсчётов, и tolist() на них уходит дольше, чем весь
    # остальной замер. Файл ОДИН на весь прогон и перезаписывается:
    # file_source держит дескриптор открытым и после tb.run(), поэтому
    # временный каталог на каждую точку Windows удалить не даёт.
    path = os.path.join(_IQ_DIR, "iq.cfile")
    iq.tofile(path)
    tb = gr.top_block()
    src = blocks.file_source(gr.sizeof_gr_complex, path, False)
    tail = rf_frontend.build_chain(tb, src, mode, log=lambda *a: None)
    snk = blocks.vector_sink_f()
    tb.connect(tail, snk)
    tb.run()
    audio = np.array(snk.data(), dtype=np.float32)
    src.close()
    return audio


def one_point(model, client, ollama_model, clean_audio, sr, reference,
              mode, snr_db, seed, log):
    """Одна точка замера: модуляция -> канал -> тракт -> ASR -> LLM."""
    rng = np.random.default_rng(seed)
    iq = make_rf_iq.modulate(clean_audio, sr, mode, freq_error_hz=300.0)
    iq, _ = make_rf_iq.apply_channel(iq, rf_frontend.samp_rate(mode), snr_db,
                                     rng=rng, **CHANNEL)
    iq = (iq * 0.05).astype(np.complex64)     # реалистичный уровень отсчётов
    audio = demodulate(iq, mode)

    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "demod.wav")
        write_wav(wav, np.clip(audio, -1.0, 1.0), rf_frontend.AUDIO_RATE)
        segments, info = transcribe(model, wav)
        classifier = make_gap_classifier(wav, log)
        timeline = build_timeline(segments, pause_gap=0.6, conf_threshold=-0.8,
                                  word_conf_threshold=0.4, log=log,
                                  gap_classifier=classifier)

    raw_text = timeline_to_text(timeline)
    gaps = count_lost(timeline)

    restored = restore_text(client, ollama_model, timeline, log)
    restored, filled = restore_gaps_with_llm(
        client, ollama_model, restored,
        lang_hint=f"Язык оригинала: {info.language}." if info.language else "",
        log=log)
    llm_text = timeline_to_text(restored)

    def stats(text):
        return dict(wer=round(word_error_rate(reference, text), 3),
                    recall=round(word_recall(reference, text), 3),
                    insertions=round(insertion_rate(reference, text), 3),
                    false_repeats=false_repeats(reference, text))

    return dict(snr_db=snr_db, seed=seed, gaps_detected=gaps,
                gaps_filled=filled, raw=stats(raw_text), llm=stats(llm_text),
                raw_text=raw_text, llm_text=llm_text)


def verdict(d_recall: float, d_repeats: float) -> str:
    """Словесный итог по паре «прирост recall / прирост ложных повторов».

    Пороги грубые намеренно: разброс между сидами того же порядка, и
    притворяться, будто граница известна с точностью до сотых, нечестно.
    """
    if d_recall >= 0.03 and d_repeats <= 5:
        return "восстанавливает"
    if d_recall >= 0.03:
        return "восстанавливает, но и сочиняет"
    if d_repeats > 5:
        return "СОЧИНЯЕТ"
    return "ничего не меняет"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-wav",
                    default=os.path.join(ROOT, "data", "testdata", "long_ru_clean.wav"),
                    help="чистая речь с известным текстом")
    ap.add_argument("--track", default="long_ru",
                    help="имя дорожки в data/testdata/manifest.json — из него берётся эталон")
    ap.add_argument("--mode", default="am", choices=sorted(rf_frontend.MODES))
    ap.add_argument("--whisper-size", default="large-v3",
                    help="как в офлайн-конвейере; small быстрее, но и слабее")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b")
    ap.add_argument("--snr", type=float, nargs="*", default=SNR_LEVELS_DB)
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("-o", "--out",
                    default=os.path.join(ROOT, "reports", "snr_sweep_report.json"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.ERROR)
    log = logging.getLogger("snr_sweep")

    manifest = json.load(open(os.path.join(ROOT, "data", "testdata", "manifest.json"),
                              encoding="utf-8"))
    track = next(t for t in manifest["tracks"] if t["name"] == args.track)
    reference = track["reference_text"]
    clean, sr = read_audio(args.clean_wav)
    print(f"Эталон «{args.track}»: {len(reference.split())} слов, "
          f"{clean.size / sr:.1f} с звука")
    print(f"Тракт: {rf_frontend.describe(args.mode)}\n")

    from faster_whisper import WhisperModel
    model = WhisperModel(args.whisper_size, device=args.device,
                         compute_type=args.compute_type)
    client = OpenAI(base_url=args.ollama_url + "/v1", api_key="ollama")

    points = []
    for snr_db in args.snr:
        for seed in args.seeds:
            p = one_point(model, client, args.ollama_model, clean, sr,
                          reference, args.mode, snr_db, seed, log)
            points.append(p)
            print(f"  SNR {snr_db:5.1f} дБ сид {seed}: "
                  f"пропусков {p['gaps_detected']} (восстановлено {p['gaps_filled']}), "
                  f"recall {p['raw']['recall']:.3f} -> {p['llm']['recall']:.3f}, "
                  f"ложн.повторы {p['raw']['false_repeats']} -> "
                  f"{p['llm']['false_repeats']}", flush=True)

    summary = []
    for snr_db in args.snr:
        sel = [p for p in points if p["snr_db"] == snr_db]
        if not sel:
            continue
        avg = lambda f: sum(f(p) for p in sel) / len(sel)  # noqa: E731
        r_raw, r_llm = avg(lambda p: p["raw"]["recall"]), avg(lambda p: p["llm"]["recall"])
        fr_raw = avg(lambda p: p["raw"]["false_repeats"])
        fr_llm = avg(lambda p: p["llm"]["false_repeats"])
        d_recall, d_repeats = r_llm - r_raw, fr_llm - fr_raw
        v = verdict(d_recall, d_repeats)
        summary.append(dict(snr_db=snr_db, gaps=avg(lambda p: p["gaps_detected"]),
                            filled=avg(lambda p: p["gaps_filled"]),
                            recall_raw=round(r_raw, 3), recall_llm=round(r_llm, 3),
                            d_recall=round(d_recall, 3),
                            d_false_repeats=round(d_repeats, 1), verdict=v))

    # Отчёт пишется ДО печати сводки. Раньше печать шла первой, и на
    # Windows при перенаправлении вывода в файл (кодовая страница cp1251)
    # первая же строка с «Δ» валила прогон с UnicodeEncodeError — весь
    # замер терялся уже посчитанным, но не сохранённым.
    report = dict(track=args.track, mode=args.mode,
                  whisper=args.whisper_size, ollama_model=args.ollama_model,
                  channel=CHANNEL, reference=reference,
                  summary=summary, points=points)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nОтчёт: {args.out}")

    print(f"\n{'SNR':>6} {'пропуски':>9} {'recall ASR':>11} {'recall LLM':>11} "
          f"{'d recall':>9} {'d повторы':>10}  вердикт")
    for row in summary:
        print(f"{row['snr_db']:5.1f}  {row['gaps']:8.1f} "
              f"{row['recall_raw']:11.3f} {row['recall_llm']:11.3f} "
              f"{row['d_recall']:+9.3f} {row['d_false_repeats']:+10.1f}  "
              f"{row['verdict']}")


if __name__ == "__main__":
    main()
