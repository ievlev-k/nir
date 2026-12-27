"""Локальная Silero v5_6_ru. Один процесс с PyTorch на весь сеанс GNU Radio."""

import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading

import numpy as np


RATE = 24000
MODEL = "v5_6_ru"
MODEL_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
WEIGHTS = Path(__file__).resolve().parents[1] / "runs/manual_radio_silero" / f"{MODEL}.pt"
DIGITS = "ноль один два три четыре пять шесть семь восемь девять".split()


def _python():
    if os.environ.get("NIR_TTS_PYTHON"):
        return Path(os.environ["NIR_TTS_PYTHON"]).expanduser()
    registry = Path.home() / ".conda" / "environments.txt"
    if registry.is_file():
        for line in registry.read_text(encoding="utf-8-sig").splitlines():
            env = Path(line.strip())
            python = env / ("python.exe" if os.name == "nt" else "bin/python")
            if env.name == "ml-gpu" and python.is_file():
                return python
    raise RuntimeError("Укажи путь к Python с torch в NIR_TTS_PYTHON (окружение ml-gpu)")


def _prepare(timeline):
    parts, skipped = [], []
    for index, item in enumerate(timeline):
        if item["type"] != "speech":
            parts.append({"silence": round(item["duration"] * RATE)})
            continue
        text = item["text"].strip()
        if not re.search("[а-яёА-ЯЁ]", text) and (
                any(c.isalpha() for c in text) or not re.search("[0-9]", text)):
            if text:
                skipped.append(index)
                if "start" in item and "end" in item:
                    parts.append({"silence": max(0, round((item["end"] - item["start"]) * RATE))})
            continue
        text = re.sub("[0-9]", lambda m: f" {DIGITS[int(m[0])]} ", text)
        text = " ".join(text.split())
        # На границе фрагментов одной фразы Silero иначе дважды сбрасывает интонацию.
        speaker = item["tts_voice"]
        end = timeline[index - 1].get("end") if index else None
        start = item.get("start")
        previous = parts[-1] if parts and "speaker" in parts[-1] else None
        if (previous and previous["speaker"] == speaker and end is not None and start is not None
                and 0 <= start - end <= .25 and not previous["text"].endswith((".", "!", "?", "…"))
                and len(previous["text"]) + len(text) < 400):
            previous["text"] += " " + text
        else:
            if previous and previous["speaker"] != speaker:
                parts.append({"silence": round(.12 * RATE)})
            parts.append({"text": text, "speaker": speaker})
    return parts, skipped


class SileroSynthesizer:
    """Обмен с отдельным окружением через stdin/stdout, без временных WAV."""

    def __init__(self, voice, second_voice):
        weights = Path(os.environ.get("NIR_SILERO_MODEL", WEIGHTS)).expanduser()
        if not weights.is_file():
            raise FileNotFoundError(f"Нет модели Silero {weights}. См. раздел «Запуск KiwiSDR с Silero» в README.md")
        python = _python()
        if not python.is_file():
            raise FileNotFoundError(f"Проверь NIR_TTS_PYTHON, файл не найден {python}")
        env = os.environ.copy()
        root = python.parent
        env["PATH"] = os.pathsep.join(map(str, (root, root / "Library/bin", root / "bin",
                                               root / "Scripts", env.get("PATH", ""))))
        self._responses = queue.Queue()
        self.process = subprocess.Popen(
            [str(python), "-I", "-u", "-X", "utf8", str(Path(__file__).resolve()), str(weights)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            self.info = self._response(timeout=60)
            speakers = self.info["speakers"]
            if voice == second_voice or not {voice, second_voice}.issubset(speakers):
                raise ValueError(f"Выбери два разных голоса Silero из {', '.join(speakers)}")
        except Exception:
            self.close()
            raise

    def _read(self):
        with self.process.stdout as output:
            try:
                for line in output:
                    self._responses.put(line)
            finally:
                self._responses.put(None)

    def _response(self, timeout):
        try:
            line = self._responses.get(timeout=timeout)
        except queue.Empty:
            self.process.kill()
            raise RuntimeError(f"Silero не ответила за {timeout} с") from None
        if line is None:
            raise RuntimeError("Процесс Silero остановлен. Проверь Python, torch и модель")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def synthesize(self, timeline):
        parts, skipped = _prepare(timeline)
        voices = sorted({part["speaker"] for part in parts if "speaker" in part})
        if not voices:
            return np.empty(0, dtype=np.int16), [], skipped
        if self.process.poll() is not None:
            raise RuntimeError("Процесс Silero завершился")
        self.process.stdin.write(json.dumps(parts).encode("ascii") + b"\n")
        self.process.stdin.flush()
        data = base64.b64decode(self._response(timeout=30)["pcm"], validate=True)
        return np.frombuffer(data, dtype="<i2"), voices, skipped

    def cancel(self):
        if self.process.poll() is None:
            self.process.kill()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.cancel()
            self.process.wait()
        self._reader.join(timeout=1)


def _load_model(path):
    # Torch package содержит исполняемый код. Принимаем только проверенную версию.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError(f"Файл не совпадает с Silero {MODEL}. Проверь {path}")
    import torch

    torch.set_num_threads(4)
    model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    return model, dict(speakers=list(model.speakers), torch=torch.__version__,
                       python=sys.version.split()[0], model=MODEL, sha256=MODEL_SHA256)


def _render(model, parts):
    import torch

    pcm = bytearray()
    with torch.inference_mode():
        for part in parts:
            if "silence" in part:
                pcm.extend(bytes(part["silence"] * 2))
                continue
            audio = model.apply_tts(text=part["text"], speaker=part["speaker"], sample_rate=RATE)
            samples = (audio.clamp(-1, 1) * 32767).round().to(torch.int16)
            pcm.extend(samples.numpy().astype("<i2", copy=False).tobytes())
    return base64.b64encode(pcm).decode("ascii")


def _serve(path):
    try:
        with contextlib.redirect_stdout(sys.stderr):
            model, info = _load_model(path)
        print(json.dumps(info), flush=True)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__} {exc}"}), flush=True)
        return
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                pcm = _render(model, json.loads(line))
            result = {"pcm": pcm}
        except Exception as exc:
            result = {"error": f"Silero {type(exc).__name__} {exc}"}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))
