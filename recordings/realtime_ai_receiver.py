r"""
Схема GNU Radio с «ИИ-блоком» для приёма и ВОССТАНОВЛЕНИЯ речи в
(почти-)реальном времени. Модуляция — АМ (исходная тема НИР) или ЧМ.

Полный тракт, целиком внутри одного flowgraph GNU Radio:

    RTL-SDR ─► канальный ─► шумо-  ─► детектор ─► ресемплер ─► уровень
              фильтр       подави-   (АМ или                     │
           (приём со сдвигом) тель     ЧМ)                        ▼
                                                        ┌───────────────────────┐
                                                        │   AIRestoreBlock      │
                                                        │  окно chunk_sec       │
                                                        │  ├ ASR (whisper)      │
                                                        │  ├ разметка потерь    │
                                                        │  ├ [опц.] LLM + пер.  │
                                                        │  └ пересинтез (TTS)   │
                                                        └───────────┬───────────┘
                                                                    │ чистая речь
                                                    ┌───────────────┴───────────┐
                                                    ▼                           ▼
                                             audio.sink                  wavfile_sink
                                          (слушать вживую)             (записать итог)

То есть на выходе схемы — не только очищенный ТЕКСТ (как было раньше), но и
чистая озвучка принятого сигнала: приём, распознавание, восстановление и
работа со звуком идут одним потоком обработки, по мере поступления сигнала.

ВАЖНО про «реальное время». Тракт буферизованный, а не сэмпл-синхронный:
окно длительностью chunk_sec накапливается, затем обрабатывается целиком.
Задержка = длительность окна + время обработки. Замеры на этой машине
(RTX 4070 Ti, Whisper small): окно 8с обрабатывается за ~1.1с вместе с
пересинтезом речи, то есть 0.14 от реального времени — схема устойчиво
успевает за эфиром, очередь окон не растёт. Флаги `--use-llm` и
`--translate` добавляют по запросу к локальной LLM на окно и увеличивают
отставание до единиц секунд, оставаясь потоковыми. Сэмпл-точная задержка
для моделей такого размера физически недостижима; буферизованный потоковый
режим — стандартный паттерн для ИИ-инференса поверх GNU Radio.

Запуск (окружение radioconda, D:\radio — GNU Radio + все ML-зависимости уже
установлены туда, отдельно настраивать PATH/окружение не нужно):

  # офлайн-проверка всей схемы на файле, с озвучкой результата в колонки
  D:\radio\python.exe realtime_ai_receiver.py --input-file ..\data\testdata\atc_ru_am.wav --speak

  # то же, с записью восстановленной речи в файл и переводом на русский
  D:\radio\python.exe realtime_ai_receiver.py --input-file ..\data\test.wav ^
      --use-llm --translate --out-wav restored.wav

  # живой приём АМ с RTL-SDR
  D:\radio\python.exe realtime_ai_receiver.py --mode am --freq 119.9933e6 --speak

  # живой приём ЧМ с записью ОБЕИХ дорожек для сравнения на слух
  D:\radio\python.exe realtime_ai_receiver.py --mode wbfm --freq 99.0e6 --gain 40 ^
      --raw-wav live_raw.wav --out-wav live_restored.wav

  # проверка тракта целиком без приёмника, на записанном IQ
  D:\radio\python.exe realtime_ai_receiver.py --mode am --iq-file rf_test_am.cfile ^
      --raw-wav am_raw.wav --out-wav am_restored.wav

ЧМ-режимы (`--mode nbfm|wbfm`) добавлены для демонстрации на приёмнике,
который принимает только 24–1750 МГц и потому не берёт ни СВ/КВ, ни
уверенного сигнала авиационной АМ. Меняется РОВНО детектор внутри приёмного
тракта (`rf_frontend.py`); содержательная часть метода — разметка потерь,
дедупликация, восстановление содержания, перевод, пересинтез — работает с
уже демодулированным звуком и о виде модуляции ничего не знает.

`--raw-wav` пишет принятый звук ДО обработки, `--out-wav` — после. Обе
дорожки снимаются с одного прогона, поэтому их можно сравнивать напрямую;
обработанная отстаёт от принятой ровно на задержку метода (окно накопления
плюс инференс).

Графические версии этих схем для gnuradio-companion — `am_ai_receiver.grc`,
`fm_ai_receiver.grc`, `fm_ai_receiver_qtgui.grc` и их варианты со входом из
файла, в этом каталоге.
"""

import os
import sys

# GNU Radio (OpenMP из MKL/сборки блоков) и scipy/numpy иногда линкуют два
# разных рантайма OpenMP в одном процессе — без этого падает с
# "OMP: Error #15" при импорте. Плюс каталоги с библиотеками CUDA, которые
# ctranslate2 ищет в PATH. Всё до любых тяжёлых импортов, подробности и
# переменная окружения NIR_CUDA_DLL_DIRS — в env_setup.py. Корень проекта
# в sys.path нужен уже здесь: env_setup лежит рядом с pipeline.py, а этот
# файл запускается из каталога recordings.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nir import env_setup  # noqa: E402

# utf8=True: описания флагов содержат «ёлочки» и тире, а при
# перенаправлении вывода в файл Python на Windows берёт cp1251 — даже
# `--help` падал с UnicodeEncodeError.
env_setup.prepare(utf8=True)

import argparse
import asyncio
import logging
import queue
import tempfile
import threading
import time

import numpy as np
from gnuradio import analog, audio, blocks, filter as gr_filter, gr
from scipy.signal import resample_poly

WHISPER_SR = 16_000  # faster-whisper на ndarray-входе ожидает ровно 16кГц,
                     # ресемплинг из файла/ffmpeg тут не подключается

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nir.pipeline import (  # noqa: E402
    RESTORE_MARKER,
    RESTORE_PROMPT,
    TRANSLATE_MARKER,
    TRANSLATE_PROMPT,
    build_timeline,
    chat,
    clean_response,
    count_blocks,
    count_lost,
    cyrillic_ratio,
    decode_mp3_to_pcm,
    extract_after_marker,
    filter_invented_pauses,
    gap_classifier_from_samples,
    looks_like_russian,
    merge_duplicates,
    parse_llm_timeline,
    restore_gaps_with_llm,
    synth_block_to_file,
    timeline_to_text,
)

import rf_frontend  # noqa: E402  (лежит рядом со схемами)

AUDIO_RATE = 24_000  # частота и на выходе демодулятора, и у edge-tts —
                     # поэтому пересинтезированную речь можно отдавать в тот
                     # же тракт без дополнительного ресемплинга


class AIRestoreBlock(gr.sync_block):
    """Единый «ИИ-блок» схемы: вход — демодулированное AM-аудио, выход —
    восстановленная (пересинтезированная) речь.

    Внутри: буферизация окнами по chunk_sec -> фоновый поток с ASR
    (faster-whisper) -> разметка утраченного и дедупликация AM-артефактов ->
    опционально LLM-восстановление и перевод (Ollama) -> пересинтез речи
    (edge-tts) -> очередь готового звука, из которой блок отдаёт PCM на
    выход.

    Почему один блок со входом И выходом, а не пара «сток + источник»: так
    это корректная схема GNU Radio с отношением 1:1 по отсчётам (вход и
    выход на одной частоте дискретизации AUDIO_RATE), её можно собрать
    мышью в gnuradio-companion, и она нормально завершается на конечном
    входном файле. Вариант «сток + отдельный бесконечный источник» такой
    схемой не является: источник никогда не заканчивается, и flowgraph не
    завершается вовсе (проверено — `tb.wait()` висел).

    Пока ИИ-часть считает очередное окно, блок обязан что-то выдавать —
    иначе он застопорит планировщик всего flowgraph. Поэтому в отсутствие
    готового звука он выдаёт тишину: схема продолжает идти в реальном
    времени, а восстановленная речь появляется на выходе с задержкой на
    обработку."""

    def __init__(self, model=None, chunk_sec=8.0, sample_rate=AUDIO_RATE, use_llm=False,
                 ollama_url="http://localhost:11434", ollama_model="qwen3.5:9b",
                 translate=False, speak=True, voice="ru-RU-DmitryNeural",
                 whisper_size="small", device="cuda", compute_type="float16"):
        gr.sync_block.__init__(self, name="ai_restore",
                               in_sig=[np.float32], out_sig=[np.float32])
        self.sample_rate = sample_rate
        self.chunk_len = int(chunk_sec * sample_rate)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.queue = queue.Queue()
        self.use_llm = use_llm
        self.translate = translate
        self.speak = speak
        self.voice = voice
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        # model=None означает «загрузить Whisper самостоятельно при первом
        # окне». Это нужно для gnuradio-companion: он инстанцирует блок уже
        # на этапе редактирования схемы, чтобы вычитать его порты, и грузить
        # ради этого модель в память было бы неприемлемо долго.
        self.model = model
        self.whisper_size = whisper_size
        self.device = device
        self.compute_type = compute_type
        self.chunk_idx = 0
        self.log = logging.getLogger("realtime")
        # Текст предыдущего окна. Окна идут подряд, но обрабатываются
        # изолированно, поэтому пропуск в начале окна восстанавливать не из
        # чего: слева от него в этом окне ничего нет. Передаём хвост
        # прошлого окна как контекст.
        self.prev_text = ""

        # Готовая к выдаче восстановленная речь.
        self.out_queue = queue.Queue()
        self.pending = np.zeros(0, dtype=np.float32)

        # Сколько окон принято в обработку и ещё не доведено до выхода.
        # Считать по пустоте очередей нельзя: между `queue.get()` и
        # появлением результата в `out_queue` обе очереди пусты, и
        # `idle()` объявлял схему доработавшей прямо посреди инференса
        # последнего окна — в файл и в колонки не попадал его хвост,
        # несмотря на `flush()`. Счётчик увеличивается ДО постановки окна
        # в очередь и уменьшается после того, как результат отдан.
        self._inflight = 0
        self._inflight_lock = threading.Lock()

        self.worker = None

    def start(self) -> bool:
        """Планировщик GNU Radio вызывает это при запуске flowgraph. Фоновый
        поток поднимаем здесь, а не в конструкторе: иначе каждый разбор схемы
        в gnuradio-companion оставлял бы висеть по потоку."""
        if self.worker is None:
            self.worker = threading.Thread(target=self._worker_loop, daemon=True)
            self.worker.start()
        return True

    # --- потоковая часть (планировщик GNU Radio) -----------------------

    def work(self, input_items, output_items):
        chunk = input_items[0]
        self.buffer = np.concatenate([self.buffer, chunk])
        while len(self.buffer) >= self.chunk_len:
            piece = self.buffer[: self.chunk_len].copy()
            self.buffer = self.buffer[self.chunk_len:]
            self._enqueue(piece)

        out = output_items[0]
        filled = 0
        while filled < len(out):
            if len(self.pending) == 0:
                try:
                    self.pending = self.out_queue.get_nowait()
                except queue.Empty:
                    break
            take = min(len(out) - filled, len(self.pending))
            out[filled:filled + take] = self.pending[:take]
            self.pending = self.pending[take:]
            filled += take
        out[filled:] = 0.0
        return len(out)

    def set_input_rate(self, sample_rate: int) -> None:
        """Подстраивает блок под фактическую частоту дискретизации входа
        (у файлов она своя; у живого тракта всегда AUDIO_RATE). Вызывать
        до запуска flowgraph."""
        chunk_sec = self.chunk_len / self.sample_rate
        self.sample_rate = int(sample_rate)
        self.chunk_len = int(chunk_sec * self.sample_rate)

    def _enqueue(self, piece: np.ndarray) -> None:
        """Ставит окно в обработку, отметив его как незавершённое."""
        with self._inflight_lock:
            self._inflight += 1
        self.queue.put(piece)

    def flush(self, min_sec: float = 1.0) -> None:
        """Отдаёт в обработку последний неполный буфер. Нужно в конце файла:
        иначе хвост короче окна (на 26-секундной записи с окном 8с — почти
        две секунды речи) просто терялся."""
        if len(self.buffer) >= int(min_sec * self.sample_rate):
            self._enqueue(self.buffer.copy())
        self.buffer = np.zeros(0, dtype=np.float32)

    def idle(self) -> bool:
        """Все принятые окна обработаны и вся готовая речь выдана."""
        with self._inflight_lock:
            inflight = self._inflight
        return (inflight == 0 and self.queue.empty() and self.out_queue.empty()
                and len(self.pending) == 0)

    # --- фоновая ИИ-часть ----------------------------------------------

    def _worker_loop(self):
        client = None
        if self.use_llm or self.translate:
            from openai import OpenAI
            client = OpenAI(base_url=self.ollama_url + "/v1", api_key="ollama")

        while True:
            piece = self.queue.get()
            if self.model is None:
                print(f"Загрузка Whisper {self.whisper_size} ({self.device})...")
                from faster_whisper import WhisperModel
                self.model = WhisperModel(self.whisper_size, device=self.device,
                                          compute_type=self.compute_type)
            self.chunk_idx += 1
            t0 = time.time()
            try:
                self._process_chunk(piece, client)
            except Exception as e:
                print(f"[окно {self.chunk_idx}] ошибка обработки: {e}")
            finally:
                with self._inflight_lock:
                    self._inflight -= 1
            dt = time.time() - t0
            window_s = self.chunk_len / self.sample_rate
            # Отношение времени обработки к длительности окна — главный
            # показатель того, успевает ли схема за эфиром: <1 значит, что
            # обработка быстрее реального времени и очередь не растёт.
            print(f"[окно {self.chunk_idx}] обработано за {dt:.1f}с "
                  f"({dt / window_s:.2f}x реального времени, "
                  f"в очереди окон: {self.queue.qsize()})")

    def _restore_with_llm(self, client, cleaned, pause_durations, lost_durations=None):
        block_lines = []
        for n, item in enumerate(cleaned):
            if item["type"] == "pause":
                block_lines.append(f"БЛОК {n}: [[ПАУЗА {item['duration']}с]]")
            elif item["type"] == "lost":
                block_lines.append(f"БЛОК {n}: [[ПРОПУСК {item['duration']}с]]")
            else:
                block_lines.append(f"БЛОК {n}: {item['text']}")
        raw = chat(client, self.ollama_model, system="",
                   user=RESTORE_PROMPT.format(lang_hint="",
                                              timeline_text="\n".join(block_lines)),
                   temperature=0.4, log=self.log)
        restored = merge_duplicates(parse_llm_timeline(
            clean_response(extract_after_marker(raw, RESTORE_MARKER))))
        if not restored:
            return cleaned
        return filter_invented_pauses(restored, pause_durations, self.log,
                                      allowed_lost=lost_durations)

    def _translate_with_llm(self, client, timeline, pause_durations,
                            lost_durations=()):
        """Перевод окна на русский с той же детерминированной проверкой на
        транслитерацию, что и в офлайн-конвейере. В реальном времени
        ретраить до посинения нельзя (окна идут потоком), поэтому попытка
        одна: не прошла — отдаём исходный текст и сообщаем об этом."""
        raw = chat(client, self.ollama_model,
                   system="Ответ должен быть на русском языке, без китайских символов.",
                   user=TRANSLATE_PROMPT.format(blocks_text=timeline_to_text(timeline)),
                   temperature=0.2, log=self.log)
        candidate = parse_llm_timeline(
            clean_response(extract_after_marker(raw, TRANSLATE_MARKER)))
        if not candidate:
            return timeline
        # allowed_lost обязателен и здесь: невосстановленный пропуск —
        # это законная цифровая тишина в результате, а без списка
        # разрешённых фильтр снимал его как выдуманный, и из ответа
        # пропадала отметка о потерянном фрагменте вместе с её паузой.
        candidate = filter_invented_pauses(candidate, pause_durations, self.log,
                                           allowed_lost=list(lost_durations))
        text = timeline_to_text(candidate)
        if cyrillic_ratio(text) >= 0.5 and looks_like_russian(text):
            return candidate
        print(f"[окно {self.chunk_idx}] перевод не прошёл проверку на русский — "
              f"озвучиваю исходный текст")
        return timeline

    def _synthesize(self, timeline):
        """Пересинтез восстановленного текста и отправка PCM на выход блока."""
        text = " ".join(t["text"] for t in timeline if t["type"] == "speech").strip()
        if not text:
            return

        async def render():
            with tempfile.TemporaryDirectory(prefix="rt_tts_", ignore_cleanup_errors=True) as tmp:
                path = os.path.join(tmp, "chunk.mp3")
                await synth_block_to_file(text, self.voice, 0, path, log=self.log)
                return decode_mp3_to_pcm(path)

        pcm = asyncio.run(render())
        if not len(pcm):
            return
        speech = pcm.astype(np.float32) / 32768.0
        # Блок работает 1:1 по отсчётам, поэтому выход обязан быть на той же
        # частоте, что и вход. edge-tts всегда отдаёт 24 кГц; на файле с
        # другой частотой (реальный test.wav — 12 кГц) без ресемплинга речь
        # звучала бы вдвое медленнее и ниже.
        if self.sample_rate != AUDIO_RATE:
            speech = resample_poly(speech, self.sample_rate, AUDIO_RATE).astype(np.float32)
        self.out_queue.put(speech)
        print(f"[окно {self.chunk_idx}] озвучено {len(speech) / self.sample_rate:.1f}с речи")

    @staticmethod
    def _chunk_gap_classifier(samples: np.ndarray, sample_rate: int,
                              margin: float = 0.35):
        """Классификатор пропусков по окну, лежащему в памяти блока.

        Раньше здесь была своя копия логики, сравнивавшая промежуток со
        средней энергией окна. Копия повторяла и дефект оригинала (в шумной
        записи пропуском объявлялась почти каждая пауза), поэтому теперь
        обе схемы используют одну общую реализацию из `pipeline.py`."""
        return gap_classifier_from_samples(samples, sample_rate, margin=margin)

    def _process_chunk(self, audio_chunk: np.ndarray, client):
        if self.sample_rate != WHISPER_SR:
            audio_chunk = resample_poly(audio_chunk, WHISPER_SR,
                                        self.sample_rate).astype(np.float32)
        segments, info = self.model.transcribe(
            audio_chunk, condition_on_previous_text=False, temperature=0.0,
            vad_filter=True, word_timestamps=True)
        segments = list(segments)
        if not segments:
            print(f"[окно {self.chunk_idx}] (тишина/нет речи)")
            return
        timeline = build_timeline(
            segments, pause_gap=2.5, conf_threshold=-0.8, word_conf_threshold=0.4,
            log=self.log,
            gap_classifier=self._chunk_gap_classifier(audio_chunk, WHISPER_SR))

        cleaned = merge_duplicates(timeline)
        pause_durations = [t["duration"] for t in timeline if t["type"] == "pause"]
        lost_durations = [t["duration"] for t in timeline if t["type"] == "lost"]
        cleaned = filter_invented_pauses(cleaned, pause_durations, self.log,
                                         allowed_lost=lost_durations)

        unclear = sum(t.get("unclear_words", 0) for t in timeline if t["type"] == "speech")
        lost_before = count_lost(cleaned)

        if self.use_llm and client is not None:
            cleaned = self._restore_with_llm(client, cleaned, pause_durations,
                                             lost_durations)
            # Восстановление содержимого пропусков — то, ради чего метод и
            # создан. В потоковом режиме это по одному запросу на пропуск,
            # поэтому шаг включается только вместе с --use-llm.
            cleaned, filled = restore_gaps_with_llm(
                client, self.ollama_model, cleaned,
                lang_hint=f"Язык оригинала: {info.language}." if info.language else "",
                log=self.log, prev_context=self.prev_text)
            if lost_before:
                print(f"[окно {self.chunk_idx}] пропусков восстановлено: "
                      f"{filled} из {lost_before}")
        if self.translate and client is not None:
            cleaned = self._translate_with_llm(
                client, cleaned, pause_durations,
                lost_durations=[t["duration"] for t in cleaned
                                if t["type"] == "lost"])

        s_raw, _ = count_blocks(timeline)
        s_clean, _ = count_blocks(cleaned)
        print(f"[окно {self.chunk_idx}] сегментов: {s_raw} -> {s_clean} "
              f"(дублей объединено: {max(0, s_raw - s_clean)}, "
              f"неразобранных слов: {unclear}, пропусков: {lost_before})")
        print(f"[окно {self.chunk_idx}] текст: {timeline_to_text(cleaned)!r}")

        # Хвост окна пойдёт контекстом для следующего.
        spoken = " ".join(t["text"] for t in cleaned if t["type"] == "speech").strip()
        if spoken:
            self.prev_text = " ".join(spoken.split()[-40:])

        if self.speak:
            self._synthesize(cleaned)


def build_flowgraph(args, model):
    tb = gr.top_block()

    ai_block = AIRestoreBlock(model, args.chunk_sec, use_llm=args.use_llm,
                              ollama_url=args.ollama_url,
                              ollama_model=args.ollama_model,
                              translate=args.translate,
                              speak=bool(args.speak or args.out_wav),
                              voice=args.voice)

    if args.input_file:
        # Частоту берём из самого файла, а не из AUDIO_RATE. Реальная
        # запись test.wav — 12 кГц, и при жёстком 24 кГц она разгонялась
        # вдвое, ресемплировалась из неверной частоты и Whisper не
        # находил в ней речи вообще (VAD молчал на всех окнах).
        file_rate = wav_sample_rate(args.input_file)
        if file_rate != AUDIO_RATE:
            print(f"Входной файл на {file_rate} Гц (тракт рассчитан на {AUDIO_RATE} Гц) — "
                  f"подстраиваю темп и ресемплинг под файл.")
        ai_block.set_input_rate(file_rate)
        src = blocks.wavfile_source(args.input_file, repeat=False)
        throttle = blocks.throttle(gr.sizeof_float, file_rate)
        tb.connect(src, throttle)
        chain_out = throttle
        tb.connect(chain_out, ai_block)
    elif args.iq_file:
        # Записанный IQ вместо приёмника. Тракт тот же самый целиком, но не
        # зависит ни от подключённого приёмника, ни от того, ведёт ли
        # кто-нибудь передачу в эфире прямо сейчас. throttle обязателен:
        # ИИ-блок буферизует окна ПО ВРЕМЕНИ, и без него файл проглатывается
        # мгновенно, а «реальное время» перестаёт что-либо значить.
        samp_rate = rf_frontend.samp_rate(args.mode)
        src = blocks.file_source(gr.sizeof_gr_complex, args.iq_file, False)
        throttle = blocks.throttle(gr.sizeof_gr_complex, samp_rate)
        tb.connect(src, throttle)
        chain_out = rf_frontend.build_chain(tb, throttle, args.mode,
                                            squelch_db=args.squelch_db)
        tb.connect(chain_out, ai_block)
    else:
        # Живой приём. Тракт один и тот же для АМ и ЧМ: различается только
        # детектор внутри build_chain. ИИ-подсистема за детектором работает
        # с обычным звуком и о виде модуляции не знает.
        import osmosdr
        src = osmosdr.source(args="numchan=1")
        rf_frontend.tune_source(src, args.mode, args.freq, args.gain)
        chain_out = rf_frontend.build_chain(tb, src, args.mode,
                                            squelch_db=args.squelch_db)
        tb.connect(chain_out, ai_block)

    # Запись «до обработки»: тот же звук, что уходит в ИИ-блок, — принятый
    # из эфира, со всеми помехами. Нужна для прямого сравнения на слух с
    # восстановленным: без неё сравнивать не с чем, потому что эфир не
    # повторяется. Пишется в ТОТ ЖЕ момент времени, что и вход ИИ-блока,
    # поэтому обработанная дорожка отстаёт от неё ровно на задержку метода.
    if args.raw_wav:
        raw_rate = ai_block.sample_rate
        tb.connect(chain_out, blocks.wavfile_sink(
            args.raw_wav, 1, raw_rate,
            blocks.wavfile_format_t.FORMAT_WAV,
            blocks.wavfile_subformat_t.FORMAT_PCM_16))

    # Выходная ветка: слушать и/или записывать восстановленную речь.
    # Частота — та же, что на входе блока (он работает 1:1 по отсчётам).
    out_rate = ai_block.sample_rate
    if args.speak:
        tb.connect(ai_block, audio.sink(out_rate, "", True))
    if args.out_wav:
        tb.connect(ai_block, blocks.wavfile_sink(
            args.out_wav, 1, out_rate,
            blocks.wavfile_format_t.FORMAT_WAV,
            blocks.wavfile_subformat_t.FORMAT_PCM_16))
    if not args.speak and not args.out_wav:
        # Выход блока обязан быть подключён, даже если восстановленная речь
        # никому не нужна (режим «только текст»).
        tb.connect(ai_block, blocks.null_sink(gr.sizeof_float))

    return tb, ai_block


def iq_duration_seconds(path: str, mode: str) -> float:
    """Длительность записи IQ: complex64 — это 8 байт на отсчёт."""
    return os.path.getsize(path) / 8.0 / rf_frontend.samp_rate(mode)


def wav_duration_seconds(path: str) -> float:
    import wave
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def wav_sample_rate(path: str) -> int:
    import wave
    with wave.open(path, "rb") as w:
        return w.getframerate()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-file", help="WAV-файл вместо живого приёма (офлайн-тест схемы)")
    ap.add_argument("--freq", type=float, help="частота приёма в Гц (живой RTL-SDR)")
    ap.add_argument("--mode", default="am", choices=sorted(rf_frontend.MODES),
                    help="вид модуляции при живом приёме: am — авиационная/КВ "
                    "радиосвязь (исходная тема НИР); nbfm — узкополосная ЧМ "
                    "голосовой связи; wbfm — вещательный диапазон 88–108 МГц. "
                    "Параметры ЧМ-режимов — в rf_frontend.py")
    ap.add_argument("--iq-file", help="файл IQ (complex64) вместо приёмника: "
                    "проверка ЧМ-тракта целиком без железа, см. make_fm_iq.py")
    ap.add_argument("--squelch-db", type=float, default=None,
                    help="порог шумоподавителя ЧМ-тракта, дБ (по умолчанию — из "
                    "пресета режима). Выше порога — сигнал, ниже — цифровая "
                    "тишина вместо шипения, на котором Whisper выдумывает текст")
    ap.add_argument("--gain", type=float, default=20.0)
    ap.add_argument("--chunk-sec", type=float, default=8.0,
                    help="длительность окна обработки, с")
    ap.add_argument("--use-llm", action="store_true",
                    help="доп. LLM-восстановление на каждом окне (медленнее, качественнее)")
    ap.add_argument("--translate", action="store_true",
                    help="переводить каждое окно на русский перед озвучкой (требует Ollama)")
    ap.add_argument("--speak", action="store_true",
                    help="выводить восстановленную речь на звуковую карту в реальном времени")
    ap.add_argument("--out-wav", help="записать восстановленную речь в WAV-файл")
    ap.add_argument("--raw-wav", help="записать ПРИНЯТЫЙ звук (до обработки, со "
                    "всеми помехами) — для прямого сравнения на слух с тем, "
                    "что выдал метод. Эфир не повторяется, поэтому без такой "
                    "записи сравнивать не с чем")
    ap.add_argument("--voice", default="ru-RU-DmitryNeural",
                    help="голос edge-tts для пересинтеза")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--ollama-model", default="qwen3.5:9b",
                    help="модель для потокового режима. gemma3:4b быстрее и втрое "
                    "меньше и на стенде набирает те же 5/5, но в реальной схеме она "
                    "дописывает выдуманные реплики (один сегмент превратился в "
                    "четыре) — см. model_benchmarks.md")
    ap.add_argument("--whisper-size", default="small",
                    help="для near-real-time лучше small/base, не large-v3")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--duration", type=float, default=60.0,
                    help="для живого приёма: сколько секунд слушать (офлайн-файл идёт до конца сам)")
    ap.add_argument("--drain-sec", type=float, default=30.0,
                    help="сколько секунд после конца входа ждать, пока доиграет "
                    "восстановленная речь (обработка отстаёт от входа на время инференса)")
    args = ap.parse_args()

    if not args.input_file and not args.iq_file and args.freq is None:
        sys.exit("Укажите --input-file (звук), --iq-file (записанный эфир) "
                 "или --freq (живой приём).")

    logging.basicConfig(level=logging.ERROR)

    from faster_whisper import WhisperModel
    print("Загрузка Whisper...")
    model = WhisperModel(args.whisper_size, device=args.device, compute_type=args.compute_type)

    tb, ai_block = build_flowgraph(args, model)
    print("Схема запущена. Ctrl+C для остановки.")
    tb.start()
    try:
        if args.input_file:
            # Ждём ровно длительность входного файла: throttle проигрывает
            # его в реальном времени. tb.wait() здесь не годится — при
            # включённой звуковой карте ветка вывода не заканчивается сама.
            time.sleep(wav_duration_seconds(args.input_file) + 1.0)
        elif args.iq_file:
            time.sleep(iq_duration_seconds(args.iq_file, args.mode) + 1.0)
        else:
            time.sleep(args.duration)
    except KeyboardInterrupt:
        pass

    # Хвост короче окна обработки иначе теряется, а ИИ-часть к моменту
    # конца входа ещё не доработала последние окна — без ожидания
    # восстановленная речь не успевает ни прозвучать, ни попасть в файл.
    ai_block.flush()
    deadline = time.time() + args.drain_sec
    while time.time() < deadline and not ai_block.idle():
        time.sleep(0.3)

    tb.stop()
    tb.wait()
    if args.out_wav:
        print(f"Восстановленная речь записана: {args.out_wav}")


if __name__ == "__main__":
    main()
