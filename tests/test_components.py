"""Офлайн-тесты компонентов: симулятор АМ-канала, параметры приёмного
тракта GNU Radio и классические шумоочистители.
Без GPU, сети, Ollama и самого GNU Radio.

Запуск: python tests/test_components.py
"""

import os
import sys

import numpy as np

# Тест лежит в tests/, а пакет nir/ и каталог recordings/ — в корне проекта.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "recordings"))

from nir.am_channel_sim import garble, simulate_am_channel

import rf_frontend

SR = 16000


def _speech_like(seconds: float, seed: int = 0) -> np.ndarray:
    """Амплитудно-модулированный тон: похож на речь по уровню и полностью
    воспроизводим."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t) ** 2
    carrier = np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)
    return (0.3 * envelope * carrier + 0.001 * rng.normal(size=t.size)).astype(np.float32)


# ---------------------------------------------------------------------------
# Симулятор АМ-канала
# ---------------------------------------------------------------------------

def test_am_channel_preserves_length_and_is_finite():
    """Симулятор не должен менять длину записи: стенды сравнивают по времени."""
    clean = _speech_like(20.0)
    for repeat_prob in (0.0, 1.0):
        out = simulate_am_channel(clean, SR, snr_db=5.0, seed=1,
                                  repeat_prob=repeat_prob, n_events=1)
        assert len(out) == len(clean)
        assert np.all(np.isfinite(out))


def test_am_channel_is_reproducible_by_seed():
    """Один сид даёт одну и ту же запись, разные сиды — разные."""
    clean = _speech_like(20.0)
    a = simulate_am_channel(clean, SR, snr_db=5.0, seed=7)
    b = simulate_am_channel(clean, SR, snr_db=5.0, seed=7)
    c = simulate_am_channel(clean, SR, snr_db=5.0, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_am_channel_noise_follows_snr():
    """Больше SNR — ближе к исходнику."""
    clean = _speech_like(20.0)
    errors = []
    for snr in (0.0, 10.0, 20.0):
        out = simulate_am_channel(clean, SR, snr_db=snr, seed=3, n_events=0)
        errors.append(float(np.mean((out - clean) ** 2)))
    assert errors[0] > errors[1] > errors[2]


def test_am_channel_repeat_changes_the_signal():
    """Сценарий «повтор фразы» обязан реально вставлять повтор."""
    clean = _speech_like(20.0)
    with_repeat = simulate_am_channel(clean, SR, snr_db=20.0, seed=5,
                                      repeat_prob=1.0, n_events=1)
    without = simulate_am_channel(clean, SR, snr_db=20.0, seed=5,
                                  repeat_prob=0.0, n_events=1)
    assert not np.allclose(with_repeat, without)


# ---------------------------------------------------------------------------
# Приёмный тракт GNU Radio (параметры, без самого GNU Radio)
# ---------------------------------------------------------------------------

def test_rf_frontend_modes_reach_audio_rate_exactly():
    """После ресемплера тракт должен выдавать ровно частоту ИИ-блока."""
    assert {"am", "nbfm", "wbfm"} <= set(rf_frontend.MODES)
    for mode in rf_frontend.MODES:
        p = rf_frontend.preset(mode)
        assert p["samp_rate"] % p["chan_decim"] == 0, mode
        interp, decim = rf_frontend.resampler_ratio(mode)
        assert rf_frontend.quad_rate(mode) * interp == rf_frontend.AUDIO_RATE * decim, mode


def test_rf_frontend_fm_detector_only_for_fm():
    assert rf_frontend.demod_gain("nbfm") > 0
    try:
        rf_frontend.demod_gain("am")
    except ValueError:
        pass
    else:
        raise AssertionError("у АМ нет частотного детектора — ожидалась ошибка")


# ---------------------------------------------------------------------------
# Классические шумоочистители — аналоги в сравнении
# ---------------------------------------------------------------------------

def _filters():
    from bench.compare_analogues import spectral_subtraction, wiener_filter
    return {"спектральное вычитание": spectral_subtraction, "Винер": wiener_filter}


def test_classical_filters_keep_length_and_do_not_clip():
    rng = np.random.default_rng(0)
    noisy = (_speech_like(6.0) + 0.1 * rng.normal(size=6 * SR)).astype(np.float32)
    for name, fn in _filters().items():
        out = fn(noisy, SR)
        assert len(out) == len(noisy), name
        assert float(np.max(np.abs(out))) <= 0.95 + 1e-6, name


def test_classical_filters_suppress_stationary_noise():
    """Иначе сравнение шло бы с неработающим аналогом."""
    rng = np.random.default_rng(1)
    noise = (0.2 * rng.normal(size=6 * SR)).astype(np.float32)
    for name, fn in _filters().items():
        out = fn(noise, SR)
        assert float(np.sqrt(np.mean(out ** 2))) < 0.5 * float(np.sqrt(np.mean(noise ** 2))), name


def check(name, condition):
    print(f"[{'OK  ' if condition else 'FAIL'}] {name}")
    return condition


def _band_share(audio: np.ndarray, low: float, high: float) -> float:
    """Доля энергии спектра в полосе [low, high)."""
    spectrum = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / SR)
    total = spectrum.sum() or 1e-9
    return float(spectrum[(freqs >= low) & (freqs < high)].sum() / total)


def test_garble_keeps_level_and_length():
    """Неразборчивый участок должен остаться слышимым: уровень и длина те
    же. Иначе он неотличим от паузы диктора, и ядру метода нечего делать."""
    x = _speech_like(2.0, seed=3)
    y = garble(x, SR, seed=3)
    assert len(y) == len(x)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    assert abs(rms(y) - rms(x)) < 1e-4
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 1.0


def test_garble_destroys_the_upper_band():
    """Разборчивость держится на верхней части полосы (согласные). Она и
    должна исчезнуть, а сигнал — остаться."""
    x = _speech_like(2.0, seed=4)
    y = garble(x, SR, seed=4)
    assert _band_share(y, 1800.0, SR / 2) < 0.01
    assert not np.allclose(x, y)


def test_garble_is_reproducible_by_seed():
    """Замер должен повторяться."""
    x = _speech_like(1.0, seed=5)
    assert np.array_equal(garble(x, SR, seed=7), garble(x, SR, seed=7))


def _voice_like(seconds: float, seed: int = 0) -> np.ndarray:
    """Речеподобный сигнал с ПЛЫВУЩИМ основным тоном.

    Для режекции узкополосных помех это принципиально: `_speech_like` —
    ровный тон, и честный режектор обязан его вырезать, так что проверять
    на нём нельзя."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 120.0 + 30.0 * np.sin(2 * np.pi * 1.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t) ** 2
    voice = envelope * (0.4 * np.sin(phase) + 0.25 * np.sin(3 * phase)
                        + 0.15 * np.sin(7 * phase))
    return (voice + 0.02 * rng.normal(size=t.size)).astype(np.float32)


def _energy_at(audio: np.ndarray, freq: float, half: float = 60.0) -> float:
    spectrum = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / SR)
    return float(spectrum[(freqs > freq - half) & (freqs < freq + half)].sum())


def test_notch_suppresses_a_steady_tone_and_keeps_speech():
    """Гетеродинный свист — тон на одной частоте. Он должен исчезнуть, а
    речь остаться: этим режекция и отличается от шумоподавителя."""
    from bench.compare_analogues import notch_tones
    voice = _voice_like(2.0, seed=11)
    t = np.arange(len(voice)) / SR
    tone = (0.3 * np.sin(2 * np.pi * 1500 * t)).astype(np.float32)
    y = notch_tones(voice + tone, SR)

    assert _energy_at(y, 1500.0) < 0.15 * _energy_at(voice + tone, 1500.0)
    assert _energy_at(y, 360.0, 150.0) > 0.8 * _energy_at(voice, 360.0, 150.0)
    assert len(y) == len(voice) and np.all(np.isfinite(y))


def test_notch_leaves_speech_without_interference_alone():
    """Без помехи резать нечего: условия не выполняются, и запись остаётся
    почти такой же. Иначе фильтр портил бы чистый сигнал."""
    from bench.compare_analogues import notch_tones
    voice = _voice_like(2.0, seed=12)
    y = notch_tones(voice, SR)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    assert abs(rms(y) - rms(voice)) < 0.05 * rms(voice)


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    results = []
    for t in tests:
        try:
            t()
            results.append(check(t.__name__, True))
        except AssertionError as e:
            print(f"      {e}")
            results.append(check(t.__name__, False))
    if all(results):
        print(f"\n{len(results)} тестов пройдено.")
    else:
        raise SystemExit(f"\n{results.count(False)} из {len(results)} тестов упали.")


if __name__ == "__main__":
    main()
