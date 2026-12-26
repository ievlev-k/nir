"""Общий приёмный тракт АМ и ЧМ для GNU Radio и CLI."""

from fractions import Fraction
from math import pi

import numpy as np

AUDIO_RATE = 24_000  # частота на выходе тракта: её ждёт ИИ-блок, в ней же
                     # работает edge-tts
AM_SIDEBANDS = ("am", "usb", "lsb", "auto")
SIDEBAND_LOW_HZ = 180
SIDEBAND_TRANSITION_HZ = 160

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


def describe(mode: str, am_sideband="am") -> str:
    """Строка с параметрами тракта - для журнала запуска."""
    p = preset(mode)
    interp, decim = resampler_ratio(mode)
    if is_fm(mode):
        detector = f"частотный детектор K={demod_gain(mode):.3f}"
    elif am_sideband == "am":
        detector = f"детектор огибающей, полоса {p['audio_pass']/1e3:.0f} кГц"
    else:
        detector = f"{am_sideband.upper()} {SIDEBAND_LOW_HZ}–{p['audio_pass']} Гц"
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


def am_sideband_taps(channel_rate, audio_pass, sideband):
    """Комплексный фильтр верхней или нижней боковой полосы."""
    from gnuradio.filter import firdes

    if sideband not in ("usb", "lsb"):
        raise ValueError(f"Неизвестная боковая полоса: {sideband!r}")
    low, high = ((SIDEBAND_LOW_HZ, audio_pass) if sideband == "usb"
                 else (-audio_pass, -SIDEBAND_LOW_HZ))
    return firdes.complex_band_pass(1.0, channel_rate, low, high, SIDEBAND_TRANSITION_HZ)


class SidebandSelector:
    """Сравнивает зеркальные частоты в синхронных аудиопотоках USB и LSB."""

    def __init__(self, rate, audio_pass):
        self.size = round(rate * 0.1)
        self.window = np.hanning(self.size).astype(np.float32)
        self.frames = np.empty((2, self.size), np.float32)
        self.used = 0
        self.band = slice(round(SIDEBAND_LOW_HZ * self.size / rate),
                          round(audio_pass * self.size / rate) + 1)
        self.selected = 0
        self.previous_peak = None
        self.fade = np.linspace(0, 1, round(rate * 0.005), dtype=np.float32)
        self.fade_pos = len(self.fade)
        self.switches = 0
        self.samples = [0, 0]

    def _update(self):
        power = np.abs(np.fft.rfft(self.frames * self.window)[:, self.band]) ** 2
        loud = self.selected
        peak = int(power[loud].argmax())
        local = slice(max(0, peak - 2), peak + 3)
        level = power[loud, peak]
        # При двух сопоставимых тонах в разных полосах избегаем переключений туда-обратно.
        if (level <= 0.2 * power[loud].sum()
                or level <= 10 * power[1 - loud, local].max()
                or level <= 2 * power[1 - loud].max()):
            self.previous_peak = None
            return
        if self.previous_peak is None or abs(self.previous_peak - peak) > 2:
            self.previous_peak = peak
            return
        self.selected = 1 - loud
        self.switches += 1
        self.fade_pos = 0
        self.previous_peak = None

    def process(self, usb, lsb, out):
        """Решение действует со следующего кадра, без ожидания конца потока."""
        signals = (usb, lsb)
        start = 0
        while start < len(out):
            count = min(self.size - self.used, len(out) - start)
            part = slice(start, start + count)
            for index, signal in enumerate(signals):
                self.frames[index, self.used:self.used + count] = signal[part]
            out[part] = signals[self.selected][part]
            if self.fade_pos < len(self.fade):
                weights = self.fade[self.fade_pos:self.fade_pos + count]
                span = slice(start, start + len(weights))
                out[span] *= weights
                out[span] += (1 - weights) * signals[1 - self.selected][span]
                self.fade_pos += len(weights)
            self.samples[self.selected] += count
            start += count
            self.used += count
            if self.used == self.size:
                self._update()
                self.used = 0
        return len(out)

    def stats(self):
        return dict(usb_samples=self.samples[0], lsb_samples=self.samples[1],
                    switches=self.switches, selected=("usb", "lsb")[self.selected])


def am_detector(channel_rate, audio_pass, audio_stop, sideband="am", *, selector=None):
    """Детектор огибающей или выделение одной полосы из IQ у нулевой несущей."""
    from gnuradio import analog, blocks, filter as gr_filter, gr

    if sideband not in AM_SIDEBANDS:
        raise ValueError(f"Неизвестный режим АМ: {sideband!r}")
    if sideband == "am":
        return analog.am_demod_cf(channel_rate=channel_rate, audio_decim=1,
                                  audio_pass=audio_pass, audio_stop=audio_stop)

    detector = gr.hier_block2(f"AM {sideband.upper()}",
                              gr.io_signature(1, 1, gr.sizeof_gr_complex),
                              gr.io_signature(1, 1, gr.sizeof_float))
    if sideband == "auto":
        selector = selector or SidebandSelector(channel_rate, audio_pass)

        class Switch(gr.sync_block):
            def __init__(self):
                super().__init__(name="USB/LSB", in_sig=[np.float32, np.float32],
                                 out_sig=[np.float32])

            def work(self, input_items, output_items):
                return selector.process(*input_items, output_items[0])

        # GNU Radio хранит C++-обёртку. Python-блок должен жить до остановки графа.
        detector.switch = switch = Switch()
        detector.connect(switch, detector)
    for port, band in enumerate(("usb", "lsb") if sideband == "auto" else (sideband,)):
        taps = am_sideband_taps(channel_rate, audio_pass, band)
        target = (switch, port) if sideband == "auto" else detector
        detector.connect(detector, gr_filter.fir_filter_ccc(1, taps),
                         blocks.complex_to_real(1), target)
    return detector


def build_chain(tb, src, mode: str, squelch_db=None, log=print, *, am_sideband="am",
                selector=None):
    """Собирает тракт от источника до звука 24 кГц и возвращает конец цепи.

    `src` — настроенный `tune_source()` приёмник либо файловый источник IQ.
    Возвращённый блок отдаёт принятый звук со всеми помехами: его подают на
    ИИ-блок и на запись «до обработки»."""
    from gnuradio import analog, blocks, filter as gr_filter

    p = preset(mode)
    if is_fm(mode) and am_sideband != "am":
        raise ValueError("USB/LSB доступны только в режиме АМ")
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
        demod = am_detector(quad_rate(mode), p["audio_pass"], p["audio_stop"], am_sideband,
                            selector=selector)
        # Огибающая АМ содержит постоянную составляющую несущей: без её
        # удаления статическое усиление загоняет звук в клиппинг.
        dc_block = gr_filter.dc_blocker_ff(1024, True)
        resampler = gr_filter.rational_resampler_fff(interpolation=interp,
                                                     decimation=decim)
        level = blocks.multiply_const_ff(p["static_gain"])
        if am_sideband == "auto":
            tb.sideband_switch = demod.switch
        tb.connect(tail, demod, dc_block, resampler, level)

    log(f"Тракт: {describe(mode, am_sideband)}")
    return level
