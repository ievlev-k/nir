r"""
AM-приёмник на GNU Radio: RTL-SDR -> AM-демодулятор (analog.am_demod_cf,
включает канальную фильтрацию и децимацию) -> статическое усиление -> WAV. Используется для
сбора реальных AM-записей (гражданская авиация VHF, 118-137 МГц - в
пределах диапазона тюнера Fitipower FC0012, ~22-948 МГц) для конвейера
pipeline.py.

Запуск (окружение radioconda, D:\radio):
  D:\radio\python.exe capture_am.py --freq 119.9933e6 --duration 30 -o out.wav
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import time

import osmosdr
from gnuradio import analog, blocks, filter as gr_filter, gr

SAMP_RATE = 250_000  # достаточно низкая частота — иначе pm_remez не может
                      # спроектировать узкий фильтр 3-4 кГц (insufficient extremals)
AUDIO_RATE = 24_000  # совпадает с TTS_SAMPLE_RATE пайплайна


class AMReceiver(gr.top_block):
    def __init__(self, freq, out_path, gain=30.0):
        gr.top_block.__init__(self, "AM Receiver")

        self.src = osmosdr.source(args="numchan=1")
        self.src.set_sample_rate(SAMP_RATE)
        self.src.set_center_freq(freq, 0)
        self.src.set_gain(gain, 0)
        self.src.set_if_gain(20, 0)
        self.src.set_bb_gain(20, 0)
        self.src.set_bandwidth(SAMP_RATE, 0)
        self.src.set_dc_offset_mode(2, 0)  # автоматическая коррекция DC (LO leakage у RTL-SDR)

        # доп. DC-блокер на комплексном сигнале: RTL-SDR настроен точно на
        # несущую, поэтому DC-выброс гетеродина совпадает с несущей и после
        # детектора огибающей превращается в насыщение AGC.
        self.dc_block = gr_filter.dc_blocker_cc(32, True)

        self.demod = analog.am_demod_cf(
            channel_rate=SAMP_RATE,
            audio_decim=1,
            audio_pass=3000,
            audio_stop=4000,
        )
        self.resampler = gr_filter.rational_resampler_fff(
            interpolation=24, decimation=250)  # 250000 -> 24000, ровно
        # Обычный agc_ff — это быстрая обратная связь, стремящаяся держать
        # КАЖДЫЙ отсчёт около reference=1.0: она уничтожает саму огибающую,
        # в которой закодирована AM-модуляция (звук становится плоским
        # "кирпичом" на полной шкале). Вместо неё — статическое усиление,
        # при необходимости пик нормализуется постобработкой отдельно.
        self.gain_block = blocks.multiply_const_ff(6.0)
        self.wav_sink = blocks.wavfile_sink(
            out_path, 1, AUDIO_RATE,
            blocks.wavfile_format_t.FORMAT_WAV, blocks.wavfile_subformat_t.FORMAT_PCM_16)

        self.connect(self.src, self.dc_block, self.demod, self.resampler, self.gain_block, self.wav_sink)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=float, required=True, help="частота в Гц")
    ap.add_argument("--duration", type=float, default=30.0, help="длительность записи, с")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--gain", type=float, default=30.0)
    args = ap.parse_args()

    tb = AMReceiver(args.freq, args.output, gain=args.gain)
    tb.start()
    time.sleep(args.duration)
    tb.stop()
    tb.wait()
    print(f"Записано {args.duration}с на {args.freq/1e6:.4f} МГц -> {args.output}")


if __name__ == "__main__":
    main()
