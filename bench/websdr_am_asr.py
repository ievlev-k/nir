"""Приём демодулированного AM-аудио WebSDR и проверка его входа в Whisper."""

import argparse
import hashlib
import io
import json
import logging
import math
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from scipy.io.wavfile import write

from nir.asr import transcribe_audio
from nir.audio_io import decode_audio_to_pcm
from nir.cli import build_arg_parser
from nir.losses import mark_losses
from nir.runmeta import run_meta


def receive_audio(url, frequency, half_width, duration):
    import cbor2
    from websockets.sync.client import connect

    address = urlsplit(url)
    origin = f"{'https' if address.scheme == 'wss' else 'http'}://{address.netloc}"
    frames, powers = [], []
    with connect(url, origin=origin, open_timeout=8, close_timeout=2) as ws:
        settings = json.loads(ws.recv(timeout=8))
        if settings["audio_compression"] != "flac":
            raise ValueError(f"Ожидается FLAC, получен {settings['audio_compression']}")
        base = settings["basefreq"]
        span = settings["total_bandwidth"]
        low, high = frequency - half_width, frequency + half_width
        if low < base or high > base + span:
            raise ValueError("Полоса запроса выходит за пределы приёмника")
        bins_per_hz = settings["fft_result_size"] / span
        ws.send(json.dumps(dict(cmd="window", l=math.floor((low - base) * bins_per_hz),
                                m=(frequency - base) * bins_per_hz,
                                r=math.ceil((high - base) * bins_per_hz))))
        ws.send(json.dumps(dict(cmd="demodulation", demodulation="AM")))
        ws.send(json.dumps(dict(cmd="mute", mute=False)))
        captured_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        deadline = time.monotonic() + duration
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                packet = ws.recv(timeout=min(remaining, 5))
            except TimeoutError:
                if time.monotonic() >= deadline:
                    break
                raise
            if isinstance(packet, bytes):
                message = cbor2.loads(packet)
                if message.get("data"):
                    frames.append(bytes(message["data"]))
                if isinstance(message.get("pwr"), (float, int)):
                    powers.append(message["pwr"])

    payload = b"".join(frames)
    if not payload.startswith(b"fLaC"):
        raise ValueError("В аудиопотоке не найден начальный заголовок FLAC")
    pcm, rate = decode_audio_to_pcm(io.BytesIO(payload))
    # Начальный сетевой буфер может содержать звук до переключения режима.
    skip = round(1.5 * rate)
    audio = pcm[skip:]
    if len(audio) < rate * 5 or not np.any(audio):
        raise ValueError("Получено слишком мало отсчётов или весь звук равен нулю")
    samples = audio.astype(np.float32) / 32768
    return audio, rate, dict(url=url, frequency_hz=frequency, demodulation="AM",
                             band_edges_hz=[low, high], captured_utc=captured_utc,
                             requested_s=duration, binary_packet_codec="CBOR", audio_codec="FLAC",
                             packets=len(frames), flac_bytes=len(payload), decoded_samples=len(pcm),
                             discarded_start_samples=skip, sample_rate_hz=rate, samples=len(audio),
                             duration_s=len(audio) / rate, channels=1,
                             rms=float(np.sqrt(np.mean(samples**2))),
                             peak=float(np.max(np.abs(samples))),
                             median_server_power=float(np.median(powers)) if powers else None)


def recognize(path, model):
    args = build_arg_parser().parse_args([str(path), "--whisper-size", model])
    args.keep_intermediate = False
    log = logging.getLogger(__name__)
    _, segments, info = transcribe_audio(args, log)
    marks = mark_losses(args, segments, info, path.stem, str(path.parent), log)
    return dict(language=info.language, language_probability=info.language_probability,
                speech_after_vad_s=info.duration_after_vad,
                segments=[dict(start_s=s.start, end_s=s.end, text=s.text.strip(),
                               avg_logprob=s.avg_logprob) for s in segments],
                recognized_words=sum(len(s.text.split()) for s in segments),
                marked_losses=marks["lost_fragments_detected"],
                unclear_words=marks["unclear_words_detected"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="ws://websdr.ru/audio")
    ap.add_argument("--frequency-khz", type=float, required=True)
    ap.add_argument("--half-width-hz", type=int, default=3500)
    ap.add_argument("--seconds", type=float, default=18)
    ap.add_argument("--whisper-size", default="large-v3")
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    if not math.isfinite(args.seconds) or not 8 <= args.seconds <= 60:
        ap.error("--seconds должно быть в диапазоне от 8 до 60")
    if not math.isfinite(args.frequency_khz) or args.frequency_khz <= 0 or args.half_width_hz <= 0:
        ap.error("Частота и полуширина полосы должны быть положительными")

    audio, rate, capture = receive_audio(args.url, args.frequency_khz * 1000,
                                         args.half_width_hz, args.seconds)
    args.wav.parent.mkdir(parents=True, exist_ok=True)
    write(args.wav, rate, audio)
    capture.update(asr_input=args.wav.as_posix(), wav_sha256=hashlib.sha256(args.wav.read_bytes()).hexdigest())
    report = dict(meta=run_meta(method="websdr_demodulated_am_asr", ollama="unused",
                                model=f"Whisper {args.whisper_size}", device="cuda", compute_type="float16",
                                faster_whisper=version("faster-whisper"),
                                websockets=version("websockets"), cbor2=version("cbor2")),
                  capture=capture, asr=recognize(args.wav, args.whisper_size))
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
