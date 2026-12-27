r"""Сравнение метода с аналогами на одних и тех же данных.

Одни и те же деградированные записи проходят через пять систем: без
обработки, спектральное вычитание, винеровский фильтр, метод без LLM и
метод полностью. Выход каждой распознаёт один «слушатель», расшифровка
сравнивается с эталоном. Итог — reports/compare_analogues.json.

Запуск (из корня проекта):
  python bench/compare_analogues.py
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import time


# Корень проекта в sys.path: стенд лежит в bench/, а пакет nir/ — рядом.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.signal import istft, stft

from nir.am_channel_sim import read_audio, simulate_am_channel, write_wav
from nir.metrics import evaluate as evaluate_all
from nir.runmeta import run_meta

# Пути по умолчанию считаются от корня проекта, а не от текущего каталога.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Только русскоязычные дорожки: конвейер переводит на русский, и выход
# метода для английской дорожки не сравнить с английским эталоном.
TRACKS = ["atc_ru", "marine_ru", "long_ru"]
SNR_LEVELS_DB = [10.0, 5.0]
SEEDS = [1, 2]

SYSTEMS = [
    ("raw", "без обработки"),
    ("specsub", "спектральное вычитание"),
    ("wiener", "винеровский фильтр"),
    ("notch", "режекция узкополосных помех"),
    ("dedup_tts", "метод без LLM"),
    ("method", "метод полностью"),
]


# ---------------------------------------------------------------------------
# Классические шумоочистители — аналоги из первой строки обзора.
# ---------------------------------------------------------------------------

_NPERSEG = 512
_NOVERLAP = 384


# Квантиль 10 % экспоненциального распределения: −ln(0.9).
_Q10_EXP = 0.10536


def _noise_power(power: np.ndarray) -> np.ndarray:
    """Оценка спектра шума по каждой частоте: 10-й процентиль по кадрам,
    приведённый к среднему.

    Участка «только шум» в записи нет, поэтому берётся нижний процентиль.
    У стационарного шума мощность в ячейке спектра распределена
    экспоненциально, и её 10-й процентиль примерно в 9.5 раза меньше
    среднего — без этой поправки фильтр шум почти не подавляет."""
    return np.percentile(power, 10, axis=1, keepdims=True) / _Q10_EXP + 1e-12


def _restore_length(y: np.ndarray, n: int) -> np.ndarray:
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y.astype(np.float32)


def spectral_subtraction(x: np.ndarray, sr: int, alpha: float = 2.0,
                         floor: float = 0.05) -> np.ndarray:
    """Спектральное вычитание по амплитуде с переоценкой (alpha) и порогом
    снизу (floor) против «музыкального шума» — классический вариант Boll."""
    _, _, spec = stft(x, fs=sr, nperseg=_NPERSEG, noverlap=_NOVERLAP)
    mag = np.abs(spec)
    noise = np.sqrt(_noise_power(mag ** 2))
    gain = np.maximum(1.0 - alpha * noise / np.maximum(mag, 1e-10), floor)
    _, y = istft(spec * gain, fs=sr, nperseg=_NPERSEG, noverlap=_NOVERLAP)
    return _restore_length(y, len(x))


def notch_tones(x: np.ndarray, sr: int, max_tones: int = 3,
                min_steadiness: float = 0.8, min_excess: float = 10.0,
                half_width: int = 3) -> np.ndarray:
    """Вырезает узкополосные помехи: гетеродинные свисты и несущие соседних
    станций.

    Ищет не шум, а ТОН — полосу, которая звучит ровно всю запись. Главный
    признак — постоянство во времени: у тона медиана по кадрам равна
    максимуму, у речи много меньше (замер на речеподобном сигнале: 1.0
    против 0.54). Превышения над местным фоном по частоте для различения не
    хватает: у речевых гармоник оно доходит до 200, потому что энергия речи
    и так собрана в низких полосах. Поэтому берутся оба условия, и не более
    `max_tones` полос. Вырезается полоса шириной `half_width` корзин в
    каждую сторону (около 94 Гц): из-за растекания оконного преобразования
    при одной корзине от тона остаётся четверть энергии, при трёх — десятая
    часть, а речь при этом не задевается."""
    _, _, spec = stft(x, fs=sr, nperseg=_NPERSEG, noverlap=_NOVERLAP)
    mag = np.abs(spec)
    median_t = np.median(mag, axis=1)
    steadiness = median_t / np.maximum(mag.max(axis=1), 1e-12)
    window = max(3, len(median_t) // 8)
    background = np.array([
        np.median(median_t[max(0, i - window):i + window + 1])
        for i in range(len(median_t))])
    excess = median_t / np.maximum(background, 1e-10)
    score = np.where((steadiness >= min_steadiness) & (excess >= min_excess),
                     excess, 0.0)

    spec = spec.copy()
    for _ in range(max_tones):
        peak = int(np.argmax(score))
        if score[peak] <= 0.0:
            break
        lo, hi = max(0, peak - half_width), min(len(score) - 1, peak + half_width)
        spec[lo:hi + 1, :] = 0.0
        score[lo:hi + 1] = 0.0
    _, y = istft(spec, fs=sr, nperseg=_NPERSEG, noverlap=_NOVERLAP)
    return _restore_length(y, len(x))


def wiener_filter(x: np.ndarray, sr: int, floor: float = 0.05) -> np.ndarray:
    """Винеровский фильтр в частотной области: G = ξ / (1 + ξ), где ξ —
    оценка априорного отношения сигнал/шум по апостериорному."""
    _, _, spec = stft(x, fs=sr, nperseg=_NPERSEG, noverlap=_NOVERLAP)
    power = np.abs(spec) ** 2
    xi = np.maximum(power / _noise_power(power) - 1.0, 0.0)
    gain = np.maximum(xi / (1.0 + xi), floor)
    _, y = istft(spec * gain, fs=sr, nperseg=_NPERSEG, noverlap=_NOVERLAP)
    return _restore_length(y, len(x))


# ---------------------------------------------------------------------------
# Метод
# ---------------------------------------------------------------------------

def run_full_method(wav: str, out_dir: str, python_exe: str) -> tuple:
    """Полный конвейер отдельным процессом, с настройками по умолчанию."""
    os.makedirs(out_dir, exist_ok=True)
    out_mp3 = os.path.join(out_dir, "method_ru.mp3")
    started = time.time()
    proc = subprocess.run([python_exe, "-m", "nir.pipeline", wav, "-o", out_mp3],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=ROOT)
    elapsed = round(time.time() - started, 1)
    if proc.returncode != 0 or not os.path.exists(out_mp3):
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        raise RuntimeError(f"конвейер упал на {wav}: {tail[-1] if tail else proc.returncode}")
    return out_mp3, elapsed


def run_dedup_tts(asr_model, wav: str, out_wav: str, log) -> str:
    """Метод без языковой модели: те же распознавание, разметка и
    дедупликация, что в конвейере, и сразу пересинтез речи. Нужен, чтобы
    отделить вклад детерминированной части метода от вклада LLM."""
    from nir.audio_io import TTS_SAMPLE_RATE
    from nir.losses import build_timeline, make_gap_classifier
    from nir.synthesis import render_timeline
    from nir.timeline import collapse_repeats_in_timeline, merge_duplicates
    segments, _info = asr_model.transcribe(
        wav, condition_on_previous_text=False, temperature=0.0,
        vad_filter=True, word_timestamps=True)
    classifier = make_gap_classifier(wav, log)
    timeline = build_timeline(list(segments), 2.5, conf_threshold=-0.8,
                              word_conf_threshold=0.4, log=log,
                              gap_classifier=classifier)
    timeline, _ = collapse_repeats_in_timeline(timeline, log)
    timeline = merge_duplicates(timeline)
    # Без LLM заполнить неразобранные слова нечем: маркер [...] убирается,
    # иначе синтезатор его озвучит.
    for item in timeline:
        if item["type"] == "speech":
            item["text"] = " ".join(item["text"].replace("[...]", " ").split())
    with tempfile.TemporaryDirectory(prefix="dedup_tts_") as tmp:
        pcm, _dur, _blocks = asyncio.run(
            render_timeline(timeline, "ru-RU-DmitryNeural", 0, tmp, log, jobs=6))
    write_wav(out_wav, pcm.astype(np.float32) / 32768.0, TTS_SAMPLE_RATE)
    return out_wav


# ---------------------------------------------------------------------------

def listen(listener, path: str) -> str:
    """Что разобрал «слушатель» в выходе системы. Язык задан явно: на
    зашумлённом входе автоопределение ошибается и наказывало бы
    необработанный звук сверх его реальной неразборчивости."""
    segments, _info = listener.transcribe(
        path, language="ru", condition_on_previous_text=False,
        temperature=0.0, vad_filter=True)
    return " ".join(s.text.strip() for s in segments)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="*", default=TRACKS)
    ap.add_argument("--snr", type=float, nargs="*", default=SNR_LEVELS_DB)
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--asr", default="large-v3",
                    help="распознаватель внутри метода (как в конвейере)")
    ap.add_argument("--listener", default="small",
                    help="модель-«слушатель», которой оценивается выход КАЖДОЙ "
                         "системы; меньше распознавателя метода, чтобы не "
                         "оценивать выход той же моделью, что его породила")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--python", default=sys.executable,
                    help="интерпретатор для запуска конвейера")
    ap.add_argument("--keep-dir", default=None,
                    help="сохранить все промежуточные записи в этот каталог")
    ap.add_argument("-o", "--out",
                    default=os.path.join(ROOT, "reports", "compare_analogues.json"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.ERROR)
    log = logging.getLogger("compare")

    manifest = json.load(open(os.path.join(ROOT, "data", "testdata", "manifest.json"),
                              encoding="utf-8"))
    tracks = {t["name"]: t for t in manifest["tracks"]}
    # Без --keep-dir промежуточные записи удаляются в конце прогона.
    tmp_holder = None
    if args.keep_dir:
        work = args.keep_dir
        os.makedirs(work, exist_ok=True)
    else:
        tmp_holder = tempfile.TemporaryDirectory(prefix="compare_analogues_",
                                                 ignore_cleanup_errors=True)
        work = tmp_holder.name

    # 1. Деградированные записи. Сценарий — замирание с повтором фразы:
    #    целевой артефакт метода, которого классические фильтры не видят.
    samples = []
    for name in args.tracks:
        track = tracks[name]
        clean, sr = read_audio(os.path.join(ROOT, "data", "testdata", track["clean_wav"]))
        for snr in args.snr:
            for seed in args.seeds:
                noisy = simulate_am_channel(clean, sr, snr_db=snr, seed=seed,
                                            repeat_prob=1.0, n_events=1)
                noisy = np.clip(noisy, -1.0, 1.0).astype(np.float32)
                tag = f"{name}_snr{int(snr)}_s{seed}"
                path = os.path.join(work, f"{tag}_in.wav")
                write_wav(path, noisy, sr)
                samples.append(dict(tag=tag, track=name, snr_db=snr, seed=seed,
                                    reference=track["reference_text"],
                                    input_wav=path, audio=noisy, sr=sr))
    print(f"Записей к сравнению: {len(samples)} ({len(args.tracks)} дорожки × "
          f"{len(args.snr)} SNR × {len(args.seeds)} сида)\n", flush=True)

    # 2. Полный метод — отдельными процессами и до загрузки моделей в этот
    #    процесс: иначе всё не помещается в память видеокарты одновременно.
    for s in samples:
        s["method_out"], s["method_seconds"] = run_full_method(
            s["input_wav"], os.path.join(work, s["tag"]), args.python)
        print(f"  конвейер: {s['tag']} — {s['method_seconds']} с", flush=True)

    from faster_whisper import WhisperModel
    asr = WhisperModel(args.asr, device=args.device, compute_type=args.compute_type)
    listener = WhisperModel(args.listener, device=args.device,
                            compute_type=args.compute_type)

    rows = []
    for s in samples:
        outputs = {"raw": s["input_wav"], "method": s["method_out"]}
        for key, fn in (("specsub", spectral_subtraction),
                        ("wiener", wiener_filter), ("notch", notch_tones)):
            path = os.path.join(work, f"{s['tag']}_{key}.wav")
            write_wav(path, fn(s["audio"], s["sr"]), s["sr"])
            outputs[key] = path
        outputs["dedup_tts"] = run_dedup_tts(
            asr, s["input_wav"], os.path.join(work, f"{s['tag']}_dedup_tts.wav"), log)

        row = dict(tag=s["tag"], track=s["track"], snr_db=s["snr_db"], seed=s["seed"],
                   method_seconds=s["method_seconds"], systems={})
        for key, _label in SYSTEMS:
            heard = listen(listener, outputs[key])
            row["systems"][key] = dict(metrics=evaluate_all(s["reference"], heard),
                                       heard=heard)
        rows.append(row)
        print(f"  {s['tag']:24} " + "  ".join(
            f"{key}: WER {row['systems'][key]['metrics']['wer']:.2f}"
            for key, _ in SYSTEMS), flush=True)

    def mean(sel, key, metric):
        return round(float(np.mean([r["systems"][key]["metrics"][metric] for r in sel])), 3)

    summary = []
    for key, label in SYSTEMS:
        summary.append(dict(system=key, label=label,
                            wer=mean(rows, key, "wer"),
                            word_recall=mean(rows, key, "word_recall"),
                            insertion_rate=mean(rows, key, "insertion_rate"),
                            false_repeats=mean(rows, key, "false_repeats")))
    by_snr = {}
    for snr in args.snr:
        sel = [r for r in rows if r["snr_db"] == snr]
        by_snr[f"{snr:+.0f}dB"] = [dict(system=key, label=label,
                                        wer=mean(sel, key, "wer"),
                                        word_recall=mean(sel, key, "word_recall"),
                                        insertion_rate=mean(sel, key, "insertion_rate"),
                                        false_repeats=mean(sel, key, "false_repeats"))
                                   for key, label in SYSTEMS]

    report = dict(meta=run_meta(asr=args.asr, listener=args.listener,
                                points=len(rows)),
                  scenario="замирание с повтором фразы (repeat_prob=1.0)",
                  tracks=args.tracks, snr_levels=args.snr, seeds=args.seeds,
                  asr=args.asr, listener=args.listener,
                  systems=[dict(key=k, label=l) for k, l in SYSTEMS],
                  summary=summary, summary_by_snr=by_snr,
                  method_seconds_mean=round(float(np.mean(
                      [r["method_seconds"] for r in rows])), 1),
                  per_sample=rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nОтчёт: {args.out}")
    if args.keep_dir:
        print(f"Промежуточные записи: {work}")


if __name__ == "__main__":
    main()
