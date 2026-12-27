"""Сравнить АМ, USB, LSB и автоматический выбор на одном и том же IQ."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import correlate, correlation_lags

from nir.runmeta import run_meta
from recordings import rf_frontend as rf


def demodulate(iq, sideband, selector=None):
    from gnuradio import blocks, gr

    graph = gr.top_block()
    rate = rf.samp_rate("am")
    # Дополняем EOF, чтобы размер последнего буфера не обрезал сравниваемый интервал.
    source = blocks.vector_source_c(np.pad(iq, (0, rate // 4)), False)
    audio = rf.build_chain(graph, source, "am", squelch_db=-100,
                           log=lambda _: None, am_sideband=sideband, selector=selector)
    sink = blocks.vector_sink_f()
    graph.connect(audio, sink)
    graph.run()
    nominal_length = len(iq) * rf.AUDIO_RATE // rate
    samples = np.asarray(sink.data(), dtype=np.float64)
    if len(samples) < nominal_length:
        raise RuntimeError(f"GNU Radio не выдал ожидаемое число отсчётов в режиме {sideband}")
    return samples[:nominal_length]


def clean_correlation(reference, candidate):
    """Сопоставить чистые дорожки после компенсации задержки фильтра."""
    lags = correlation_lags(len(candidate), len(reference), mode="full")
    nearby = np.abs(lags) <= rf.AUDIO_RATE // 10
    similarity = correlate(candidate, reference, mode="full", method="fft")[nearby]
    delay = int(lags[nearby][np.argmax(similarity)])
    if delay < 0:
        reference = reference[-delay:]
    else:
        candidate = candidate[delay:]
    length = min(len(reference), len(candidate))
    return float(np.corrcoef(reference[:length], candidate[:length])[0, 1]), delay


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio))))


def carrier_level(iq, rate, carrier_hz):
    """Медиана амплитуд за 100 мс, чтобы дрейф фазы не занизил уровень."""
    size = rate // 10
    frames = iq[:len(iq) // size * size].reshape(-1, size)
    phasor = np.exp(-2j * np.pi * carrier_hz * np.arange(size) / rate)
    return float(np.median(np.abs(frames @ phasor)) / size)


def automatic(iq):
    selector = rf.SidebandSelector(rf.quad_rate("am"), rf.preset("am")["audio_pass"])
    audio = demodulate(iq, "auto", selector)
    stats = selector.stats()
    # Счётчики каналов включают технический хвост источника GNU Radio.
    stats["padding_samples"] = (sum(selector.samples)
                                - len(iq) // rf.preset("am")["chan_decim"])
    return audio, stats


def evaluate(path, *, tone_hz=1800, tone_to_carrier_db=-6.0, tuned_khz=1089.0):
    from gnuradio import gr

    am = rf.preset("am")
    if (not np.isfinite(tone_hz) or not np.isfinite(tone_to_carrier_db)
            or not rf.SIDEBAND_LOW_HZ + rf.SIDEBAND_TRANSITION_HZ < tone_hz
            < am["audio_pass"] - rf.SIDEBAND_TRANSITION_HZ):
        raise ValueError("Тон должен находиться внутри полосы пропускания USB/LSB")
    raw = path.read_bytes()
    iq = np.frombuffer(raw, dtype="<c8")
    if len(iq) < 2 * am["samp_rate"] or not np.isfinite(iq).all():
        raise ValueError("Нужно хотя бы две секунды конечных отсчётов complex64")
    seconds = np.arange(len(iq)) / am["samp_rate"]
    carrier_hz = -am["freq_offset"]
    carrier = carrier_level(iq, am["samp_rate"], carrier_hz)
    if carrier < 1e-8:
        raise ValueError("В ожидаемой позиции не найдена несущая")
    amplitude = float(carrier * 10 ** (tone_to_carrier_db / 20))

    clean = {mode: demodulate(iq, mode) for mode in ("am", "usb", "lsb")}
    # Исключаем краевые переходные процессы, включая задержки FIR.
    margin = rf.AUDIO_RATE // 2
    steady = slice(margin, -margin)
    reference = clean["am"][steady]
    clean_results = {}
    for mode, samples in clean.items():
        score, delay = clean_correlation(reference, samples[steady])
        clean_results[mode] = dict(samples=len(samples), rms=rms(samples[steady]),
                                   correlation_to_am=score, delay_to_am_samples=delay)

    _, clean_selection = automatic(iq)
    cases = {}
    selection = {"original": clean_selection}
    window = np.hanning(len(reference))
    phase = np.exp(-2j * np.pi * tone_hz * np.arange(len(reference)) / rf.AUDIO_RATE)
    projection = 2 * window * phase / np.sum(window)
    for affected, sign in (("usb", 1), ("lsb", -1)):
        tone = amplitude * np.exp(2j * np.pi * (carrier_hz + sign * tone_hz) * seconds)
        noisy = (iq + tone).astype(np.complex64)
        cases[affected] = {}
        for mode, reference in clean.items():
            samples = demodulate(noisy, mode)
            if len(samples) != len(reference):
                raise RuntimeError(f"Изменилась длина аудиопотока в режиме {mode}")
            residual = (samples - reference)[steady]
            residual_tone = float(abs(residual @ projection))
            residual_rms = rms(residual)
            residual_ratio = residual_rms / clean_results[mode]["rms"]
            cases[affected][mode] = dict(tone_amplitude=residual_tone,
                                         residual_rms=residual_rms, residual_to_clean_rms=residual_ratio)
        am_tone = cases[affected]["am"]["tone_amplitude"]
        for metrics in cases[affected].values():
            metrics["tone_rejection_vs_am_db"] = float(20 * np.log10(
                am_tone / max(metrics["tone_amplitude"], np.finfo(float).tiny)))

        auto, stats = automatic(noisy)
        expected = "lsb" if affected == "usb" else "usb"
        stats["expected"] = expected
        stats["matches_expected"] = stats["selected"] == expected
        stats["rms_error_vs_clean_expected"] = rms((auto - clean[expected])[steady])
        stats["rms_error_vs_clean_expected_full"] = rms(auto - clean[expected])
        selection[affected] = stats

    return dict(meta=run_meta(method="gnuradio_am_sideband", gnuradio=gr.version(),
                              numpy=np.__version__, scipy=scipy.__version__),
                input=dict(path=path.as_posix(), sha256=sha256(raw).hexdigest(),
                           tuned_frequency_khz=tuned_khz, carrier_offset_hz=carrier_hz,
                           sample_rate_hz=am["samp_rate"], samples=len(iq), seconds=len(iq)/am["samp_rate"]),
                settings=dict(tone_offset_hz=tone_hz, tone_to_carrier_db=tone_to_carrier_db,
                              carrier_median_100ms=carrier, added_tone_amplitude=amplitude, squelch_db=-100,
                              excluded_edge_seconds=0.5, audio_rate_hz=rf.AUDIO_RATE,
                              sideband_pass_hz=[rf.SIDEBAND_LOW_HZ, am["audio_pass"]],
                              sideband_transition_hz=rf.SIDEBAND_TRANSITION_HZ,
                              metric="paired noisy minus clean output of the same receiver mode"),
                clean=clean_results, interference=cases, automatic=selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/online_am/kiwi_1089khz.cfile"))
    parser.add_argument("--tuned-khz", type=float, default=1089.0)
    parser.add_argument("--tone-hz", type=float, default=1800)
    parser.add_argument("--tone-to-carrier-db", type=float, default=-6.0)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.input, tone_hz=args.tone_hz,
                              tone_to_carrier_db=args.tone_to_carrier_db,
                              tuned_khz=args.tuned_khz), ensure_ascii=False, indent=2, allow_nan=False))
