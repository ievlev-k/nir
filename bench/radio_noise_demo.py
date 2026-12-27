"""Спектральное вычитание на исходной записи. Сравнение при равном RMS."""

import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.io import wavfile

from bench.compare_analogues import spectral_subtraction
from nir.runmeta import run_meta


def main():
    source = Path("data/new_records/kiwi_20261224_1089_sports.wav")
    rate, pcm = wavfile.read(source)
    if rate != 24000 or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError("Нужен исходный WAV PCM16, моно 24 кГц")
    start, end = 13.33, 22.17
    bounds = slice(round(start*rate), round(end*rate))
    raw = pcm[bounds]
    original = raw.astype(np.float64)/32768
    cleaned = spectral_subtraction(pcm.astype(np.float64)/32768, rate)[bounds]
    gain = np.linalg.norm(original) / np.linalg.norm(cleaned)
    scaled = np.rint(cleaned * gain * 32768)
    if np.max(np.abs(scaled)) > 32767:
        raise ValueError("Перегрузка выхода")
    processed = scaled.astype(np.int16)
    pair = np.concatenate((raw, np.zeros(rate, np.int16), processed))
    output = Path("examples/02_noise_1089.wav")
    wavfile.write(output, rate, pair)
    quiet = slice(round((19.25-start)*rate), round((19.50-start)*rate))

    def dbfs(x):
        return float(10*np.log10(np.mean((x.astype(np.float64)/32768)**2)))

    stats = dict(meta=run_meta(method="spectral_subtraction", ollama="unused",
                               scipy=scipy.__version__, numpy=np.__version__),
                 source=source.as_posix(), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 output=output.as_posix(), output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                 sample_rate=rate, interval_s=[start, end], gap_s=1, gain_after_filter=gain,
                 rms_dbfs=[dbfs(raw), dbfs(processed)], quiet_interval_s=[19.25, 19.50],
                 quiet_rms_dbfs=[dbfs(raw[quiet]), dbfs(processed[quiet])],
                 quiet_drop_db=dbfs(raw[quiet])-dbfs(processed[quiet]),
                 scope="Selected quiet interval, possibly breath and speech. Not SNR or intelligibility.")
    Path("reports/radio_noise_demo.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
