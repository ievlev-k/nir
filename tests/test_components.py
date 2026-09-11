"""Офлайн-тесты компонентов, которые оставались без покрытия.

`test_pipeline_units.py` проверяет чистые функции конвейера и метрики. Здесь —
всё остальное, от чего зависят замеры: симулятор АМ-канала (на нём стоят все
количественные выводы), настройка окружения, параметры приёмного тракта
GNU Radio и классические шумоочистители, с которыми метод сравнивается.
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

from nir import env_setup  # noqa: E402
from nir.am_channel_sim import simulate_am_channel  # noqa: E402

import rf_frontend  # noqa: E402

SR = 16000


def _speech_like(seconds: float, seed: int = 0) -> np.ndarray:
    """Амплитудно-модулированный тон — достаточно похож на речь для
    проверок уровня и длины, и полностью воспроизводим."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t) ** 2
    carrier = np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)
    return (0.3 * envelope * carrier + 0.001 * rng.normal(size=t.size)).astype(np.float32)


# ---------------------------------------------------------------------------
# Симулятор АМ-канала
# ---------------------------------------------------------------------------

def test_am_channel_preserves_length_and_is_finite():
    """Все стенды сравнивают выход с эталоном по времени: симулятор не
    должен ни укорачивать, ни удлинять запись."""
    clean = _speech_like(20.0)
    for repeat_prob in (0.0, 1.0):
        out = simulate_am_channel(clean, SR, snr_db=5.0, seed=1,
                                  repeat_prob=repeat_prob, n_events=1)
        assert len(out) == len(clean)
        assert np.all(np.isfinite(out))


def test_am_channel_is_reproducible_by_seed():
    """Воспроизводимость замеров держится на том, что один сид даёт одну и
    ту же запись, а разные сиды — разные."""
    clean = _speech_like(20.0)
    a = simulate_am_channel(clean, SR, snr_db=5.0, seed=7)
    b = simulate_am_channel(clean, SR, snr_db=5.0, seed=7)
    c = simulate_am_channel(clean, SR, snr_db=5.0, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_am_channel_noise_follows_snr():
    """Больше SNR — ближе к исходнику. Без событий замирания разница между
    уровнями шума — единственное, что меняется."""
    clean = _speech_like(20.0)
    errors = []
    for snr in (0.0, 10.0, 20.0):
        out = simulate_am_channel(clean, SR, snr_db=snr, seed=3, n_events=0)
        errors.append(float(np.mean((out - clean) ** 2)))
    assert errors[0] > errors[1] > errors[2]


def test_am_channel_repeat_changes_the_signal():
    """Сценарий «повтор фразы» обязан реально вставлять повтор: иначе
    замер на целевом артефакте измерял бы пустое место — такой дефект в
    истории проекта уже был."""
    clean = _speech_like(20.0)
    with_repeat = simulate_am_channel(clean, SR, snr_db=20.0, seed=5,
                                      repeat_prob=1.0, n_events=1)
    without = simulate_am_channel(clean, SR, snr_db=20.0, seed=5,
                                  repeat_prob=0.0, n_events=1)
    assert not np.allclose(with_repeat, without)


# ---------------------------------------------------------------------------
# Настройка окружения
# ---------------------------------------------------------------------------

def test_env_setup_reads_cuda_dirs_from_environment():
    """Пути к библиотекам CUDA задаются переменной окружения, а не
    захардкожены: иначе на другой машине они молча не срабатывают."""
    old = os.environ.get("NIR_CUDA_DLL_DIRS")
    try:
        os.environ["NIR_CUDA_DLL_DIRS"] = os.pathsep.join(["dir_a", "dir_b"])
        assert env_setup.cuda_dll_dirs() == ["dir_a", "dir_b"]
    finally:
        if old is None:
            os.environ.pop("NIR_CUDA_DLL_DIRS", None)
        else:
            os.environ["NIR_CUDA_DLL_DIRS"] = old


def test_env_setup_skips_missing_dirs_without_touching_path():
    path_before = os.environ.get("PATH", "")
    found = env_setup.register_cuda_dll_dirs([os.path.join(ROOT, "нет_такого_каталога")])
    assert found == []
    assert os.environ.get("PATH", "") == path_before


# ---------------------------------------------------------------------------
# Приёмный тракт GNU Radio (параметры, без самого GNU Radio)
# ---------------------------------------------------------------------------

def test_rf_frontend_modes_reach_audio_rate_exactly():
    """После ресемплера каждый тракт должен выдавать РОВНО частоту ИИ-блока:
    иначе речь идёт с неверной скоростью, а распознаватель её не узнаёт."""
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
    """Без этого сравнение с аналогами было бы нечестным: если бы
    шумоочиститель не работал, метод выигрывал бы у сломанного аналога."""
    rng = np.random.default_rng(1)
    noise = (0.2 * rng.normal(size=6 * SR)).astype(np.float32)
    for name, fn in _filters().items():
        out = fn(noise, SR)
        assert float(np.sqrt(np.mean(out ** 2))) < 0.5 * float(np.sqrt(np.mean(noise ** 2))), name


def check(name, condition):
    print(f"[{'OK  ' if condition else 'FAIL'}] {name}")
    return condition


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
