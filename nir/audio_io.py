"""Декодирование и кодирование аудио для файлового и потокового режимов."""


import numpy as np


TTS_SAMPLE_RATE = 24000


def decode_mp3_to_pcm(path: str, target_sr: int = TTS_SAMPLE_RATE) -> np.ndarray:
    """Декодирует mp3 в моно PCM int16 на фиксированной частоте дискретизации."""
    pcm, _ = decode_audio_to_pcm(path, target_sr)
    return pcm


def decode_audio_to_pcm(path: str, target_sr: int = None):
    """Возвращает моно PCM int16 и его частоту. По умолчанию сохраняет исходную."""
    import av

    chunks = []
    with av.open(path) as container:
        stream = container.streams.audio[0]
        sample_rate = stream.rate if target_sr is None else target_sr
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono",
                                                      rate=sample_rate)
        for frame in container.decode(stream):
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray().reshape(-1))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.int16), sample_rate
    return np.concatenate(chunks), sample_rate


def make_silence(duration_s: float, target_sr: int = TTS_SAMPLE_RATE) -> np.ndarray:
    return np.zeros(max(0, int(round(duration_s * target_sr))), dtype=np.int16)


def encode_pcm_to_mp3(pcm: np.ndarray, sample_rate: int, out_path: str) -> None:
    import av

    container = av.open(out_path, mode="w")
    stream = container.add_stream("libmp3lame", rate=sample_rate)
    stream.layout = "mono"
    chunk = 4096
    idx = 0
    n = len(pcm)
    pts = 0
    while idx < n:
        block = pcm[idx: idx + chunk]
        frame = av.AudioFrame.from_ndarray(block.reshape(1, -1), format="s16", layout="mono")
        frame.rate = sample_rate
        frame.pts = pts
        for packet in stream.encode(frame):
            container.mux(packet)
        pts += block.shape[0]
        idx += chunk
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()
