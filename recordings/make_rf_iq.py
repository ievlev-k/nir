r"""Генератор тестового радиосигнала (АМ или ЧМ) в виде IQ-файла.

Зачем. Проверить приёмный тракт целиком без приёмника и без зависимости от
того, ведёт ли кто-нибудь передачу в эфире прямо сейчас. На выходе — файл
комплексных отсчётов (`complex64`, формат GNU Radio), который подставляется
на место `osmosdr.source` в схемах `*_file.grc` и в
`realtime_ai_receiver.py --iq-file`. Дальше тракт работает точно тот же:
канальный фильтр, шумоподавитель, детектор, приведение к 24 кГц.

Для АМ это особенно важно: тюнер имеющегося приёмника не достаёт ни до СВ,
ни до КВ, поэтому живьём АМ-тракт проверить почти не на чем — а здесь он
проверяется полностью, вместе с детектором.

Отличие от `am_channel_sim.py`. Тот накладывает искажения на УЖЕ
демодулированный звук — для оценки метрик этого достаточно и это удобно.
Здесь искажения вносятся на радиочастотном уровне, до модуляции, поэтому
проверяется в том числе сам детектор: неверный коэффициент, перепутанный
знак сдвига частоты или слишком узкий канальный фильтр в звуковой модели не
проявились бы вовсе.

Модель канала:
  - медленные замирания амплитуды несущей;
  - провалы сигнала (передатчик пропал). В АМ это тишина, в ЧМ — шум полной
    амплитуды: разница принципиальная, и обе схемы её отрабатывают;
  - аддитивный белый шум с заданным отношением сигнал/шум;
  - расстройка частоты передатчика относительно номинала.

Запуск:
  D:\radio\python.exe recordings\make_rf_iq.py data\testdata\atc_ru_clean.wav ^
      recordings\rf_test_am.cfile --mode am --snr-db 6
"""

import argparse
import os
import sys
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rf_frontend  # noqa: E402
from nir.am_channel_sim import read_audio  # noqa: E402


def _to_receiver_rate(audio: np.ndarray, sr: int, fs: int) -> np.ndarray:
    """Приводит звук к частоте дискретизации приёмника сокращённой дробью."""
    ratio = Fraction(fs, sr)
    return resample_poly(audio, ratio.numerator, ratio.denominator)


def modulate(audio: np.ndarray, sr: int, mode: str, freq_error_hz: float,
             am_index: float = 0.7, preemph: bool = True) -> np.ndarray:
    """Звук -> комплексная огибающая сигнала на частоте дискретизации приёма.

    Станция ставится на -freq_offset, а не на нуль: так же, как её видит
    настоящий приёмник, настроенный на freq+freq_offset (уход от паразитного
    пика в центре полосы). Знак обязан совпасть со знаком в канальном
    фильтре тракта — иначе фильтр вырежет пустое место, и это ровно та
    ошибка, которую звуковая модель канала поймать не может.
    """
    p = rf_frontend.preset(mode)
    fs = p["samp_rate"]
    audio = _to_receiver_rate(audio, sr, fs)

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    t = np.arange(audio.size, dtype=np.float64) / fs
    carrier = np.exp(1j * 2 * np.pi * (freq_error_hz - p["freq_offset"]) * t)

    if rf_frontend.is_fm(mode):
        if preemph:
            # Предыскажение, обратное деэмфазису приёмника: однополюсный ФВЧ
            # с той же постоянной времени. Без него приёмный деэмфазис
            # завалит верхние частоты речи, которых в исходнике не приглушали.
            alpha = np.exp(-1.0 / (fs * p["deemph_tau"]))
            audio = np.append(audio[0], audio[1:] - alpha * audio[:-1])
            audio = audio / max(np.max(np.abs(audio)), 1e-9)
        # Мгновенная фаза — интеграл девиации.
        phase = 2 * np.pi * p["fm_dev"] * np.cumsum(audio) / fs
        return (np.exp(1j * phase) * carrier).astype(np.complex64)

    # АМ с несущей: огибающая (1 + m*s(t)). Индекс меньше единицы, иначе
    # огибающая уходит в минус и детектор даёт перемодуляцию.
    envelope = 1.0 + am_index * audio
    return (envelope * carrier).astype(np.complex64)


def apply_channel(iq: np.ndarray, fs: int, snr_db: float, fade_rate_hz: float,
                  fade_depth: float, n_dropouts: int, dropout_len_s: float,
                  rng: np.random.Generator):
    """Замирания, провалы передачи и аддитивный шум."""
    n = iq.size
    t = np.arange(n) / fs
    fade = 1.0 - fade_depth * 0.5 * (
        1 + np.sin(2 * np.pi * fade_rate_hz * t + rng.uniform(0, 2 * np.pi)))
    envelope = fade.astype(np.float32)

    dropouts = []
    if n_dropouts > 0:
        seg = int(dropout_len_s * fs)
        for _ in range(n_dropouts):
            if n <= seg:
                break
            start = int(rng.integers(0, n - seg))
            envelope[start:start + seg] = 0.0
            dropouts.append((start / fs, (start + seg) / fs))

    iq = iq * envelope

    # Шум задаётся относительно НЕЗАМИРАЮЩЕЙ несущей (её мощность около 1),
    # поэтому во время замираний реальное отношение сигнал/шум само
    # проседает ниже номинала — как в эфире.
    noise_power = 10 ** (-snr_db / 10.0)
    noise = (rng.normal(0, np.sqrt(noise_power / 2), n)
             + 1j * rng.normal(0, np.sqrt(noise_power / 2), n))
    return (iq + noise).astype(np.complex64), sorted(dropouts)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_wav", help="чистая речь (WAV/MP3)")
    ap.add_argument("output_iq", help="выходной файл complex64 (.cfile)")
    ap.add_argument("--mode", default="nbfm", choices=sorted(rf_frontend.MODES),
                    help="режим: параметры берутся из rf_frontend.py")
    ap.add_argument("--snr-db", type=float, default=8.0,
                    help="отношение сигнал/шум по несущей, дБ")
    ap.add_argument("--fade-rate-hz", type=float, default=0.2,
                    help="частота замираний, Гц")
    ap.add_argument("--fade-depth", type=float, default=0.7,
                    help="глубина замираний, 0..1")
    ap.add_argument("--dropouts", type=int, default=2,
                    help="сколько раз передатчик пропадает совсем")
    ap.add_argument("--dropout-len-s", type=float, default=1.5)
    ap.add_argument("--freq-error-hz", type=float, default=300.0,
                    help="расстройка передатчика относительно номинала")
    ap.add_argument("--am-index", type=float, default=0.7,
                    help="глубина амплитудной модуляции, 0..1 (только АМ)")
    ap.add_argument("--carrier-amp", type=float, default=0.05,
                    help="амплитуда несущей на выходе. По умолчанию 0.05 — "
                    "порядок величины реальных отсчётов RTL-SDR. Единичная "
                    "амплитуда сделала бы сигнал нереалистично сильным, и "
                    "статическое усиление АМ-тракта загнало бы его в "
                    "клиппинг, чего на настоящем приёмнике не происходит")
    ap.add_argument("--no-preemph", action="store_true",
                    help="не делать предыскажение (проверка деэмфазиса, ЧМ)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    audio, sr = read_audio(args.input_wav)
    fs = rf_frontend.samp_rate(args.mode)

    iq = modulate(audio, sr, args.mode, args.freq_error_hz,
                  am_index=args.am_index, preemph=not args.no_preemph)
    iq, dropouts = apply_channel(iq, fs, args.snr_db, args.fade_rate_hz,
                                 args.fade_depth, args.dropouts,
                                 args.dropout_len_s, rng)

    # Масштабирование в конце, ПОСЛЕ шума: отношение сигнал/шум от него не
    # меняется, меняется только абсолютный уровень — до реалистичного.
    iq = (iq * args.carrier_amp).astype(np.complex64)

    iq.tofile(args.output_iq)
    print(f"Записано: {args.output_iq}")
    print(f"  режим:      {rf_frontend.describe(args.mode)}")
    print(f"  длительность {iq.size / fs:.1f} с, {iq.size} отсчётов complex64 "
          f"({iq.nbytes / 1e6:.1f} МБ)")
    print(f"  SNR {args.snr_db} дБ, замирания {args.fade_rate_hz} Гц "
          f"глубиной {args.fade_depth}, расстройка {args.freq_error_hz} Гц")
    if not rf_frontend.is_fm(args.mode):
        print(f"  глубина амплитудной модуляции {args.am_index}")
    if dropouts:
        spans = ", ".join(f"{a:.1f}-{b:.1f}с" for a, b in dropouts)
        print(f"  провалы передачи: {spans}")


if __name__ == "__main__":
    main()
