"""Проверка влияния выбора полосы на WER Whisper после АМ-детектора."""

import argparse
from hashlib import sha256
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from nir.am_channel_sim import read_audio
from nir.metrics import evaluate
from nir.runmeta import run_meta
from nir.sideband_confidence import choose_candidate, decode_candidate
from recordings import rf_frontend as rf


RATE = rf.quad_rate("am")
TONES_HZ = (700, 1800, 2600)
TONE_DB = -6
MODULATION = 0.7
POLICIES = {"whisper": ("usb", "lsb"), "whisper_am": ("am", "usb", "lsb")}


def detect(iq, mode):
    from gnuradio import blocks, gr

    graph = gr.top_block()
    am = rf.preset("am")
    selector = rf.SidebandSelector(RATE, am["audio_pass"]) if mode == "auto" else None
    detector = rf.am_detector(RATE, am["audio_pass"], am["audio_stop"], mode,
                              selector=selector)
    source = blocks.vector_source_c(iq, False)
    sink = blocks.vector_sink_f()
    graph.connect(source, detector, sink)
    graph.run()
    audio = np.asarray(sink.data(), dtype=np.float32)
    if len(audio) != len(iq):
        raise RuntimeError(f"Неполный выход детектора {mode}")
    audio -= audio.mean()
    return resample_poly(audio, 16000, RATE), selector.stats() if selector else None


def test_inputs(clean):
    yield "none", None, clean
    seconds = np.arange(len(clean)) / RATE
    for hz in TONES_HZ:
        tone = (10 ** (TONE_DB / 20) * np.exp(2j * np.pi * hz * seconds)).astype(np.complex64)
        yield "usb", hz, clean + tone
        yield "lsb", hz, clean + tone.conj()


def controls(clean):
    """Без помехи и при нулевой фазе огибающая равна действительной части IQ."""
    from gnuradio.filter import firdes
    from scipy.signal import lfilter

    high = rf.preset("am")["audio_pass"]
    taps = rf.am_sideband_taps(RATE, high, "usb")
    # Убираем скачок несущей в начале, не меняя фильтр и задержку USB.
    yield "usb_without_carrier", detect(clean - 1, "usb")[0]
    # Сохраняем верхнюю границу, возвращаем частоты ниже 180 Гц.
    lowpass = firdes.low_pass(0.5, RATE, high, rf.SIDEBAND_TRANSITION_HZ)
    if len(lowpass) != len(taps):
        raise RuntimeError("Разная задержка контрольного фильтра и USB")
    signal = lfilter(np.asarray(lowpass, np.float32), [np.float32(1)], clean.real - 1)
    yield "lowpass_3000", resample_poly(signal - signal.mean(), 16000, RATE)


def errors(metrics):
    return sum(metrics[key] for key in ("substitutions", "deletions", "insertions"))


def aggregate(rows):
    words = sum(row["metrics"]["reference_words"] for row in rows)
    count = sum(errors(row["metrics"]) for row in rows)
    totals = {key: sum(row["metrics"][key] for row in rows)
              for key in ("substitutions", "deletions", "insertions")}
    return dict(trials=len(rows), errors=count, reference_words=words, wer=count / words, **totals)


def run_iq(path, language):
    """Сравнить расшифровки одного IQ-фрагмента без эталона."""
    from bench.am_sideband_eval import demodulate
    from gnuradio import gr
    from faster_whisper import WhisperModel

    raw = path.read_bytes()
    iq = np.frombuffer(raw, dtype="<c8")
    if not len(iq) or not np.isfinite(iq).all():
        raise ValueError("Нужны конечные комплексные отсчёты IQ")
    model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    candidates = {}
    for mode in rf.AM_SIDEBANDS:
        audio = demodulate(iq, mode).astype(np.float32)
        samples = resample_poly(audio - audio.mean(), 16000, rf.AUDIO_RATE)
        candidates[mode] = decode_candidate(model, samples, language)
    return dict(meta=run_meta(method="iq_sideband_confidence", gnuradio=gr.version(),
                              faster_whisper=version("faster-whisper"), whisper="small",
                              compute_type=model.model.compute_type, device=model.model.device),
                input=dict(path=path.as_posix(), sha256=sha256(raw).hexdigest(),
                           rate_hz=rf.samp_rate("am"), seconds=len(iq) / rf.samp_rate("am")),
                language=language, candidates=candidates,
                selected={p: choose_candidate(candidates, modes) for p, modes in POLICIES.items()})


def run(folder):
    from faster_whisper import WhisperModel
    from gnuradio import gr

    model = WhisperModel("small", device="cuda", compute_type="float16", local_files_only=True)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    control_rows = []
    decisions = []
    for track in manifest["tracks"]:
        if track["language"] != "ru":
            continue
        samples, rate = read_audio(str(folder / track["clean_wav"]))
        speech = resample_poly(samples, RATE, rate)
        clean = (1 + MODULATION * speech / np.max(np.abs(speech))).astype(np.complex64)
        for mode, audio in controls(clean):
            candidate = decode_candidate(model, audio, "ru")
            control_rows.append(dict(track=track["name"], mode=mode, **candidate,
                                     metrics=evaluate(track["reference_text"], candidate["hypothesis"])))
        for affected, hz, iq in test_inputs(clean):
            candidates = {}
            selections = {}
            for mode in rf.AM_SIDEBANDS:
                audio, selections[mode] = detect(iq, mode)
                candidates[mode] = decode_candidate(model, audio, "ru")
            # Контроль запуска фильтра при точной настройке на несущую.
            centered = iq - iq[:RATE // 10].mean()
            audio, selections["auto_centered"] = detect(centered, "auto")
            candidates["auto_centered"] = decode_candidate(model, audio, "ru")
            chosen = {name: choose_candidate(candidates, modes) for name, modes in POLICIES.items()}
            # Эталоны и положение помехи нужны только для оценки готового решения.
            trial = dict(track=track["name"], affected=affected, tone_hz=hz)
            metrics = {m: evaluate(track["reference_text"], c["hypothesis"])
                       for m, c in candidates.items()}
            for mode in (*candidates, *POLICIES):
                source = chosen.get(mode, mode)
                selection = dict(selected=source) if mode in chosen else selections[mode]
                rows.append(dict(**trial, mode=mode, selection=selection,
                                 **candidates[source], metrics=metrics[source]))
            decisions.append(dict(**trial, **chosen,
                                  best_possible_errors_usb_lsb=min(errors(metrics[m]) for m in POLICIES["whisper"])))
    summary = {}
    for condition in ("none", "usb", "lsb", "all_tones"):
        summary[condition] = {}
        for mode in (*rf.AM_SIDEBANDS, "auto_centered", *POLICIES):
            subset = [row for row in rows if row["mode"] == mode and
                      (row["affected"] == condition or
                       (condition == "all_tones" and row["affected"] != "none"))]
            stats = summary[condition][mode] = aggregate(subset)
            if mode in (*POLICIES, "auto", "auto_centered"):
                selected = [r["selection"]["selected"] for r in subset]
                stats["selected"] = {m: selected.count(m) for m in ("am", "usb", "lsb")}
                if condition != "none":
                    stats["opposite_band"] = sum(s in ("usb", "lsb") and s != r["affected"]
                                                 for s, r in zip(selected, subset))
    control_summary = {m: aggregate([r for r in control_rows if r["mode"] == m])
                       for m in sorted({r["mode"] for r in control_rows})}
    return dict(meta=run_meta(method="synthetic_dsb_sidebands_asr", gnuradio=gr.version(),
                              faster_whisper=version("faster-whisper"), whisper="small",
                              compute_type=model.model.compute_type, device=model.model.device),
                settings=dict(manifest=(folder / "manifest.json").as_posix(), language="ru",
                              detector_input_hz=RATE, carrier_hz=0, modulation_index=MODULATION,
                              tones_hz=TONES_HZ, tone_to_carrier_db=TONE_DB,
                              beam_size=5, temperature=0, vad_filter=False,
                              confidence="segment avg_logprob weighted by token count, one decision per track",
                              policies=POLICIES, tie_break="first listed candidate",
                              auto_centered="same AUTO after subtracting the first 100 ms complex mean from IQ",
                              audio="detector output, mean removed, resampled to 16 kHz"),
                summary=summary, decisions=decisions, controls=dict(summary=control_summary,
                    conditions="no tone, carrier removed before FIR, same delay as USB", rows=control_rows),
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iq-file", type=Path, help="Один фрагмент complex64 250 кГц, несущая −50 кГц")
    parser.add_argument("--language", help="Язык IQ-записи, например en или ru")
    args = parser.parse_args()
    if bool(args.iq_file) != bool(args.language):
        parser.error("--iq-file и --language указываются вместе")
    report = run_iq(args.iq_file, args.language) if args.iq_file else run(Path("data/testdata"))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
