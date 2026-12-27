"""Преобразование стандартного PCM16 IQ WAV KiwiSDR для входа АМ-тракта."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io.wavfile import read
from scipy.signal import resample_poly

from recordings.rf_frontend import preset


def convert(input_path: Path, output_path: Path) -> None:
    sample_rate, pcm = read(input_path)
    if pcm.ndim != 2 or pcm.shape[1] != 2 or pcm.dtype.kind != "i" or pcm.dtype.itemsize != 2:
        raise ValueError("Ожидается стандартный WAV PCM16 с каналами I и Q")
    if not len(pcm):
        raise ValueError("Файл IQ пуст")

    am = preset("am")
    if sample_rate < 2 * am["chan_cutoff"]:
        raise ValueError("Частота дискретизации исходного IQ слишком мала для полосы АМ-тракта")
    target_rate = am["samp_rate"]
    ratio = Fraction(target_rate, sample_rate)
    i, q = pcm.astype(np.float32).T / 32768
    iq = resample_poly(i + 1j * q, ratio.numerator, ratio.denominator)
    # В WAV станция находится у нуля. Штатный вход ожидает её на −freq_offset.
    phase = -2j * np.pi * am["freq_offset"] / target_rate
    iq *= np.exp(phase * np.arange(len(iq))).astype(np.complex64)
    iq.astype("<c8", copy=False).tofile(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="IQ WAV, записанный на частоте станции")
    parser.add_argument("output", type=Path, help="выходной файл complex64 для --iq-file")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Входной и выходной файлы должны различаться")
    try:
        convert(args.input, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
