"""Приёмный тракт (АМ и ЧМ): единый источник параметров для схем и кода.


"""

from fractions import Fraction
from math import pi

AUDIO_RATE = 24_000  # частота на выходе тракта: её ждёт ИИ-блок, в ней же
                     # работает edge-tts

MODES = {
    "am": {
        "label": "амплитудная модуляция (радиосвязь)",
        "kind": "am",
        "samp_rate": 250_000,
        "chan_decim": 5,          # 250 кГц -> 50 кГц на детектор
        "chan_cutoff": 5_000,     # речевой АМ-канал: несущая ±5 кГц
        "chan_transition": 2_000,
        "audio_pass": 3_000,      # полоса огибающей после детектора
        # 5 кГц, а не 4: на 50 кГц проектировщик фильтра внутри am_demod_cf
        # при переходе 3->4 кГц не сходится.
        "audio_stop": 5_000,
        "static_gain": 6.0,       # вместо АРУ: она срезала бы огибающую
        "squelch_db": -45.0,
        "freq_offset": 50_000,
    },
    "nbfm": {
        "label": "узкополосная ЧМ (голосовая связь)",
        "kind": "fm",
        "samp_rate": 250_000,
        "chan_decim": 5,          # 250 кГц -> 50 кГц на демодулятор
        "chan_cutoff": 8_000,     # полоса Карсона 2*(5к+3к)=16 кГц -> половина 8 кГц
        "chan_transition": 2_000,
        "fm_dev": 5_000,          # девиация узкополосной ЧМ
        "deemph_tau": 50e-6,      # 50 мкс - стандарт Европы и РФ (в США 75 мкс)
        "squelch_db": -45.0,
        "freq_offset": 50_000,
    },

    "wbfm": {
        "label": "широкополосная ЧМ (вещательный диапазон 88-108 МГц)",
        "kind": "fm",
        "samp_rate": 1_024_000,
        "chan_decim": 4,
        "chan_cutoff": 100_000,
        "chan_transition": 25_000,
        "fm_dev": 75_000,
        "deemph_tau": 50e-6,
        "squelch_db": -40.0,
        "freq_offset": 250_000,
    },
}


def preset(mode: str) -> dict:
    """Параметры режима по имени. Осмысленная ошибка вместо KeyError."""
    try:
        return MODES[mode]
    except KeyError:
        raise ValueError(
            f"неизвестный режим: {mode!r}; доступны: {', '.join(MODES)}")


def is_fm(mode: str) -> bool:
    """Частотная модуляция? От этого зависят и детектор, и допустимость АРУ."""
    return preset(mode)["kind"] == "fm"


def samp_rate(mode: str) -> int:
    """Частота дискретизации приёмника, Гц."""
    return preset(mode)["samp_rate"]


def quad_rate(mode: str) -> int:
    """Частота на входе детектора (после канального фильтра)."""
    p = preset(mode)
    return p["samp_rate"] // p["chan_decim"]


def demod_gain(mode: str) -> float:
    """Коэффициент частотного детектора (только для ЧМ).

    `quadrature_demod_cf` выдаёт разность фаз в радианах на отсчёт; чтобы
    амплитуда была нормированной, её делят на разность фаз полной девиации
    2*pi*fm_dev/quad_rate."""
    if not is_fm(mode):
        raise ValueError(f"режим {mode!r} не частотный: детектора нет")
    return quad_rate(mode) / (2 * pi * preset(mode)["fm_dev"])


def resampler_ratio(mode: str):
    """(интерполяция, децимация) для приведения quad_rate к AUDIO_RATE."""
    ratio = Fraction(AUDIO_RATE, quad_rate(mode))
    return ratio.numerator, ratio.denominator


def channel_taps(mode: str):
    """Коэффициенты канального фильтра, выделяющего одну станцию."""
    from gnuradio.filter import firdes
    p = preset(mode)
    return firdes.low_pass(1.0, p["samp_rate"], p["chan_cutoff"],
                           p["chan_transition"])


def describe(mode: str) -> str:
    """Строка с параметрами тракта - для журнала запуска."""
    p = preset(mode)
    interp, decim = resampler_ratio(mode)
    detector = (f"частотный детектор K={demod_gain(mode):.3f}" if is_fm(mode)
                else f"детектор огибающей, полоса {p['audio_pass']/1e3:.0f} кГц")
    return (f"{mode} ({p['label']}): приём {p['samp_rate']/1e6:.3f} МГц/с -> "
            f"канал {p['chan_cutoff']/1e3:.0f} кГц -> {quad_rate(mode)/1e3:.0f} кГц, "
            f"{detector} -> звук {AUDIO_RATE/1e3:.0f} кГц ({interp}/{decim})")


def tune_source(src, mode: str, freq: float, rf_gain: float, log=print):
    """Настраивает osmosdr.source на станцию `freq` в режиме `mode`:
    приёмник встаёт на `freq + freq_offset` (см. пункт 1 в описании)."""
    p = preset(mode)
    src.set_sample_rate(p["samp_rate"])
    src.set_center_freq(freq + p["freq_offset"], 0)
    src.set_gain(rf_gain, 0)
    src.set_if_gain(20, 0)
    src.set_bb_gain(20, 0)
    src.set_bandwidth(p["samp_rate"], 0)
    src.set_dc_offset_mode(2, 0)
    log(f"Приём: станция {freq/1e6:.4f} МГц, приёмник настроен на "
        f"{(freq + p['freq_offset'])/1e6:.4f} МГц (сдвиг "
        f"{p['freq_offset']/1e3:.0f} кГц от паразитного пика), усиление {rf_gain} дБ")
    return src


def build_chain(tb, src, mode: str, squelch_db=None, log=print):
    """Собирает тракт от источника до звука 24 кГц и возвращает конец цепи.

    `src` — настроенный `tune_source()` приёмник либо файловый источник IQ.
    Возвращённый блок отдаёт принятый звук со всеми помехами: его подают на
    ИИ-блок и на запись «до обработки»."""
    from gnuradio import analog, blocks, filter as gr_filter

    p = preset(mode)
    interp, decim = resampler_ratio(mode)

    # Выделение канала и перенос станции из freq_offset на нуль. Знак минус:
    # блок сдвигает спектр на -center_freq.
    chan_filter = gr_filter.freq_xlating_fir_filter_ccf(
        p["chan_decim"], channel_taps(mode), -p["freq_offset"], p["samp_rate"])

    squelch = analog.pwr_squelch_cc(
        p["squelch_db"] if squelch_db is None else squelch_db,
        alpha=1e-3, ramp=0, gate=False)

    tb.connect(src, chan_filter, squelch)
    tail = squelch

    if is_fm(mode):
        demod = analog.quadrature_demod_cf(demod_gain(mode))
        deemph = analog.fm_deemph(quad_rate(mode), p["deemph_tau"])
        resampler = gr_filter.rational_resampler_fff(interpolation=interp,
                                                     decimation=decim)
        # max_gain ограничен: иначе в паузах АРУ вытягивает остаточный шум
        # до уровня речи и сводит на нет работу шумоподавителя.
        level = analog.agc2_ff(attack_rate=1e-1, decay_rate=1e-3,
                               reference=0.3, gain=1.0)
        level.set_max_gain(10.0)
        tb.connect(tail, demod, deemph, resampler, level)
    else:
        # Детектор огибающей; АРУ здесь нельзя — речь лежит в огибающей.
        demod = analog.am_demod_cf(channel_rate=quad_rate(mode),
                                   audio_decim=1,
                                   audio_pass=p["audio_pass"],
                                   audio_stop=p["audio_stop"])
        # Огибающая АМ содержит постоянную составляющую несущей: без её
        # удаления статическое усиление загоняет звук в клиппинг.
        dc_block = gr_filter.dc_blocker_ff(1024, True)
        resampler = gr_filter.rational_resampler_fff(interpolation=interp,
                                                     decimation=decim)
        level = blocks.multiply_const_ff(p["static_gain"])
        tb.connect(tail, demod, dc_block, resampler, level)

    log(f"Тракт: {describe(mode)}")
    return level
