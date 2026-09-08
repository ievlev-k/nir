"""
Симулятор шумного AM-канала для контролируемой оценки метода.

Берёт чистую речь (WAV) и накладывает искажения, характерные для реального
AM-тракта на КВ/радиосвязи, задокументированные в index.md:
  - медленные замирания (fading) уровня сигнала;
  - во время глубоких замираний — либо повтор предыдущего фрагмента речи
    (артефакт "зацикливания", из-за которого Whisper распознаёт одну и ту
    же фразу 3-4 раза подряд), либо полный провал (дропаут);
  - аддитивный шум, обратно пропорциональный текущей глубине замирания
    (чем слабее сигнал — тем хуже SNR).

Так как искажения моделируются на уровне уже демодулированного аудио (а не
полной RF-модуляции), результат напрямую пригоден как вход для pipeline.py
и faster-whisper — именно с этим они и работают на практике.

Запуск:
  python am_channel_sim.py clean.wav noisy.wav --snr-db 5 --seed 1
"""

import argparse
import wave

import av
import numpy as np


def read_audio(path: str):
    """Читает любой поддерживаемый аудиофайл (wav/mp3/...) в моно float32.

    Через PyAV, а не soundfile: PyAV уже нужен pipeline.py и стоит в ОБОИХ
    рабочих окружениях (ml-gpu и radioconda с GNU Radio), а soundfile — только
    в ml-gpu, из-за чего симулятор и оценка метрик не запускались рядом с
    приёмной частью проекта."""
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


def simulate_am_channel(audio: np.ndarray, sr: int, snr_db: float = 8.0,
                        fade_rate_hz: float = 0.25, repeat_prob: float = 0.5,
                        n_events: int = 1, event_len_s: float = 3.0,
                        n_repeats: int = 2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(audio)
    t = np.arange(n) / sr

    # Медленное замирание уровня: сумма нескольких синусоид со случайными
    # фазами/частотами (грубая, но достаточная для теста модель Rayleigh-
    # подобных замираний без необходимости в полноценной RF-модели).
    fade = np.ones(n)
    for _ in range(4):
        f = fade_rate_hz * rng.uniform(0.3, 2.0)
        phase = rng.uniform(0, 2 * np.pi)
        fade *= (1.0 + 0.9 * np.sin(2 * np.pi * f * t + phase))
    # Нормировка по 75-му процентилю, а не по максимуму: произведение
    # четырёх синусоид резко пиковое, и деление на максимум опускало
    # типичный уровень до 0.15 — такой канал не замирающий, а нерабочий.
    fade = fade / np.percentile(fade, 75)
    fade = np.clip(fade, 0.03, 1.0)

    out = audio.copy()

    # Замирания длиной в СЕКУНДЫ, а не в доли секунды: только на такой
    # длительности Whisper успевает распознать фразу заново и породить
    # артефакт зацикливания, ради устранения которого метод и создан.
    event_len = int(event_len_s * sr)
    # VAD faster-whisper закрывает сегмент примерно после 2 с тишины.
    # Более короткий провал сегмент не разбивает, повтор склеивается с
    # оригиналом, и межсегментная дедупликация его не видит.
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
                # ПОВТОР — целевой артефакт метода. Воспроизводится
                # структура из test.wav: [тишина][фраза][тишина][та же
                # фраза]. Простое копирование куска поверх следующего
                # артефакта не давало вовсе: копия попадала в середину
                # чужого сегмента, и тексты совпадали слабо.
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
                # ПРОВАЛ — сигнала нет вовсе, содержание безвозвратно теряется.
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
                    "предыдущего фрагмента (иначе — провал сигнала в тишину). "
                    "Раньше флаг назывался --dropout-prob, хотя задавал ровно "
                    "обратное — вероятность повтора, а не провала")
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
    # Только именованные аргументы: раньше seed передавался позиционно и
    # попадал в n_events, поэтому --seed молча не менял результат, а вместо
    # этого умножал число замираний.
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
