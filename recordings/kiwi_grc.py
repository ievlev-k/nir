"""Источник озвученного АМ-потока KiwiSDR для GNU Radio Companion."""

import json
import math
import queue
import subprocess
import sys
import threading
import wave
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gnuradio import gr

from recordings import rf_frontend as rf
from recordings.kiwi_live_am import receive
from recordings.windows_tts import synthesize


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIENT = "runs/manual_radio_kiwiclient/kiwirecorder.py"


class KiwiSpeechSource(gr.sync_block):
    """Запускает штатный тракт KiwiSDR и передаёт PCM в Audio Sink."""

    def __init__(self, kiwiclient=DEFAULT_CLIENT, host="norfolk.george-smart.co.uk",
                 port=8073, frequency_khz=1089.0, seconds=48.0, am_sideband="am",
                 chunk_sec=4.0, ollama_model="qwen3.5:9b", translate=True,
                 voice="Microsoft Irina Desktop", second_voice=""):
        super().__init__(name="KiwiSDR → AM → Whisper → Qwen → TTS",
                         in_sig=None, out_sig=[np.float32])
        client = ROOT / Path(kiwiclient).expanduser()
        self.lowered_voice = f"{voice} (пониженный тон)" if not second_voice else None
        self.synthesizer = partial(synthesize, lowered_voice=self.lowered_voice)
        self.args = SimpleNamespace(
            kiwiclient=client, host=host, port=port, frequency_khz=frequency_khz,
            seconds=seconds, am_sideband=am_sideband, chunk_sec=chunk_sec,
            ollama_model=ollama_model, translate=translate, tts_voice=voice,
            second_voice=second_voice or self.lowered_voice, whisper_size="small",
            compute_type="float16", restore_tts=True, asr=False, play=False, out_wav=None,
        )
        self.worker = None

    def start(self):
        args = self.args
        if self.worker is not None and self.worker.is_alive():
            return self._error("Предыдущий сеанс ещё завершается.")
        if sys.platform != "win32":
            return self._error("Для локальных голосов схемы нужен Windows System.Speech.")
        if not args.kiwiclient.is_file():
            return self._error(f"Укажи путь к kiwirecorder.py в поле kiwiclient. "
                               f"Проверен путь {args.kiwiclient}")
        if not (math.isfinite(args.seconds) and args.seconds > 0
                and math.isfinite(args.chunk_sec) and args.chunk_sec >= 1 / rf.AUDIO_RATE
                and math.isfinite(args.frequency_khz) and args.frequency_khz > 0):
            return self._error("Частота, длительность и окно должны быть положительными.")
        if not args.tts_voice or args.tts_voice.casefold() == args.second_voice.casefold():
            return self._error("Укажи первый голос и оставь второй пустым или выбери другой голос.")
        self.stopped = threading.Event()
        self.finished = threading.Event()
        self.pcm = queue.Queue(maxsize=12)
        self.pending = np.empty(0, dtype=np.float32)
        self.report = None
        self.error = None
        self.worker = threading.Thread(target=self._receive, daemon=True)
        self.worker.start()
        return True

    @staticmethod
    def _error(message):
        print(f"KiwiSDR | {message}", file=sys.stderr, flush=True)
        return False

    def _receive(self):
        try:
            print(f"KiwiSDR | {self.args.host}:{self.args.port}, "
                  f"{self.args.frequency_khz:g} кГц. Загрузка моделей.", flush=True)
            report = receive(self.args, inspect_synthesized=self._queue_audio,
                             synthesizer=self.synthesizer, stop_requested=self.stopped)
            if report is None or self.stopped.is_set():
                return
            report["asr"].pop("playback_enabled")
            report["audio_output"] = "GNU Radio Companion (float32 PCM, mono)"
            report["lowered_second_voice"] = self.lowered_voice is not None
            self.report = ROOT / "runs" / f"kiwi_grc_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
            self.report.parent.mkdir(parents=True, exist_ok=True)
            self.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
            print(f"KiwiSDR | Отчёт {self.report}", flush=True)
        except (OSError, EOFError, ImportError, ValueError, RuntimeError,
                wave.Error, subprocess.TimeoutExpired) as exc:
            if not self.stopped.is_set():
                self.error = str(exc) or type(exc).__name__
                self._error(self.error)
        finally:
            self.finished.set()

    def _queue_audio(self, samples):
        pcm = samples.copy()
        while not self.stopped.is_set():
            try:
                self.pcm.put(pcm, timeout=0.1)
                return
            except queue.Full:
                continue

    def work(self, input_items, output_items):
        if not len(self.pending):
            try:
                self.pending = self.pcm.get(timeout=0.1)
            except queue.Empty:
                return -1 if self.finished.is_set() and self.pcm.empty() else 0
        out = output_items[0]
        count = min(len(out), len(self.pending))
        out[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        return count

    def stop(self):
        if self.worker is not None:
            self.stopped.set()
            self.worker.join(timeout=1)
        return True
