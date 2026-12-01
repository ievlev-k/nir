"""Симулятор шумного AM-канала для контролируемой оценки метода.

Берёт чистую речь и накладывает искажения АМ-тракта: медленные замирания,
в глубоких замираниях — повтор предыдущей фразы или полный провал сигнала,
и аддитивный шум, тем сильнее, чем слабее сигнал. Искажения моделируются на
уровне демодулированного звука, поэтому результат сразу годится на вход
конвейера.

Запуск:
  python -m nir.am_channel_sim clean.wav noisy.wav --snr-db 5 --seed 1
"""

import argparse
import wave

import numpy as np


def read_audio(path: str):
    """Читает аудиофайл (wav/mp3/...) в моно float32.

    Через PyAV, а не soundfile: PyAV стоит в обоих рабочих окружениях.
    Импорт внутри функции: офлайн-тестам симулятора PyAV не нужен."""
    import av

    container = av.open(path)
    stream = container.streams.audio[0]
    sample_rate = stream.rate
    resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono",
                                                  rate=sample_rate)
    chunks = []
    for frame in container.decode(stream):
        for rframe in resampler.resample(frame):
            chunks.append(rframe.to_ndarray().reshape(-1))
    for rframe in resampler.resample(None):
        chunks.append(rframe.to_ndarray().reshape(-1))
    container.close()
    audio = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    return audio, sample_rate


def write_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    """Пишет моно float32 [-1, 1] в WAV PCM16 (stdlib wave, без зависимостей)."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def garble(audio: np.ndarray, sr: int, low_hz: float = 300.0,
           high_hz: float = 900.0, clip_quantile: float = 0.3,
           seed: int = None) -> np.ndarray:
    """Делает участок речи неразборчивым, НЕ убирая энергию.

    Провал передачи (тишина или шум) на приёмнике неотличим от паузы
    диктора, поэтому на нём ядро метода проверить нельзя: восстанавливать
    по определению нечего. Нужен другой случай — «передача шла, речь
    слышна, разобрать нельзя». Он и делается здесь: полоса режется до
    узкой (согласные живут выше), остаток жёстко ограничивается по
    амплитуде, затем уровень возвращается к исходному. Основной тон и ритм
    при этом частично сохраняются — так и ведёт себя плохой АМ-канал.

    Фильтр через rfft, а не scipy: симулятор обходится одним numpy."""
    if not len(audio):
        return audio
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)
    spec[(freqs < low_hz) | (freqs > high_hz)] = 0.0
    narrow = np.fft.irfft(spec, n=len(audio)).astype(np.float32)

    level = float(np.sqrt(np.mean(audio ** 2)))
    if level <= 0:
        return audio
    limit = float(np.quantile(np.abs(narrow), 1.0 - clip_quantile)) or 1e-6
    clipped = np.clip(narrow, -limit, limit)
    # Немного шума: чистый ограниченный тон распознаватель иногда вовсе
    # игнорирует, а в канале шум есть всегда.
    clipped = clipped + rng.normal(0, limit * 0.2, len(clipped)).astype(np.float32)
    # Ограничение рождает гармоники далеко за полосой канала, поэтому
    # полоса режется ещё раз: иначе вместо плохого канала получается треск.
    spec = np.fft.rfft(clipped)
    spec[freqs > high_hz * 2] = 0.0
    clipped = np.fft.irfft(spec, n=len(audio)).astype(np.float32)
    out_level = float(np.sqrt(np.mean(clipped ** 2))) or 1e-6
    return np.clip(clipped * (level / out_level), -1.0, 1.0).astype(np.float32)


def simulate_am_channel(audio: np.ndarray, sr: int, snr_db: float = 8.0,
                        fade_rate_hz: float = 0.25, repeat_prob: float = 0.5,
                        n_events: int = 1, event_len_s: float = 3.0,
                        n_repeats: int = 2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(audio)
    t = np.arange(n) / sr

    # Медленное замирание уровня: сумма синусоид со случайными фазами.
    fade = np.ones(n)
    for _ in range(4):
        f = fade_rate_hz * rng.uniform(0.3, 2.0)
        phase = rng.uniform(0, 2 * np.pi)
        fade *= (1.0 + 0.9 * np.sin(2 * np.pi * f * t + phase))
    # Нормировка по 75-му процентилю, а не по максимуму: произведение
    # синусоид резко пиковое, и от максимума канал получается нерабочим.
    fade = fade / np.percentile(fade, 75)
    fade = np.clip(fade, 0.03, 1.0)

    out = audio.copy()

    # Замирания длиной в секунды: на меньшей длительности распознаватель не
    # успевает распознать фразу заново, и артефакт повтора не возникает.
    event_len = int(event_len_s * sr)
    # VAD faster-whisper закрывает сегмент примерно после 2 с тишины.
    gap = int(2.2 * sr)

    def silence(a: int, b: int) -> None:
        """Провал сигнала на интервале — и в самом звуке, и в огибающей."""
        a, b = max(0, a), min(n, b)
        if a < b:
            out[a:b] *= 0.02
            fade[a:b] = np.minimum(fade[a:b], 0.05)

    min_start = gap + 1
    # Событие повтора занимает: тишина + фраза + (тишина + копия) * n_repeats.
    event_span = gap + event_len + (gap + event_len) * n_repeats
    if n > min_start + event_span:
        for _ in range(n_events):
            start = int(rng.uniform(min_start, n - event_span))
            if rng.random() < repeat_prob:
                # ПОВТОР — целевой артефакт метода, структура
                # [тишина][фраза][тишина][та же фраза].
                phrase = audio[start + gap: start + gap + event_len].copy()
                silence(start, start + gap)
                pos = start + gap + event_len
                for _ in range(n_repeats):
                    silence(pos, pos + gap)
                    pos += gap
                    end = min(pos + event_len, n)
                    out[pos:end] = phrase[: end - pos]
                    pos = end
                silence(pos, pos + gap)
            else:
                # ПРОВАЛ — сигнала нет, содержание безвозвратно теряется.
                silence(start, start + gap)
                out[start + gap: start + gap + event_len] *= 0.05
                fade[start + gap: start + gap + event_len] = np.minimum(
                    fade[start + gap: start + gap + event_len], 0.1)
                silence(start + gap + event_len, start + gap + event_len + gap)

    out = out * fade

    # Аддитивный шум, сильнее там, где сигнал слабее (типично для AM/КВ).
    sig_power = np.mean(out ** 2) + 1e-12
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), n) * (1.5 - 0.8 * fade)
    out = out + noise

    peak = np.max(np.abs(out)) + 1e-9
    if peak > 0.98:
        out = out / peak * 0.98
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_wav")
    ap.add_argument("output_wav")
    ap.add_argument("--snr-db", type=float, default=8.0)
    ap.add_argument("--fade-rate-hz", type=float, default=0.25)
    ap.add_argument("--repeat-prob", type=float, default=0.5,
                    help="вероятность того, что глубокое замирание даст ПОВТОР "
                    "предыдущего фрагмента (иначе — провал сигнала в тишину)")
    ap.add_argument("--n-events", type=int, default=1,
                    help="сколько событий глубокого замирания наложить")
    ap.add_argument("--n-repeats", type=int, default=2,
                    help="сколько раз повторяется фраза при замирании-повторе")
    ap.add_argument("--event-len-s", type=float, default=3.0,
                    help="длительность одного события замирания, с "
                    "(меньше ~2с сегмент Whisper не разбивается и артефакт не возникает)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    audio, sr = read_audio(args.input_wav)
    noisy = simulate_am_channel(audio, sr, snr_db=args.snr_db,
                                fade_rate_hz=args.fade_rate_hz,
                                repeat_prob=args.repeat_prob,
                                n_events=args.n_events,
                                event_len_s=args.event_len_s,
                                n_repeats=args.n_repeats,
                                seed=args.seed)
    write_wav(args.output_wav, noisy, sr)
    print(f"OK: {args.input_wav} -> {args.output_wav} (SNR={args.snr_db}dB, "
          f"fade_rate={args.fade_rate_hz}Hz, repeat_prob={args.repeat_prob}, "
          f"n_events={args.n_events}, seed={args.seed})")


if __name__ == "__main__":
    main()
