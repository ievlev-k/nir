r"""Настройка окружения, которую надо выполнить ДО тяжёлых импортов.

Зачем отдельный модуль. Три точки входа — `pipeline.py`, `snr_sweep.py` и
`recordings/realtime_ai_receiver.py` — обязаны поправить окружение раньше,
чем импортируют `faster_whisper` или `gnuradio`, поэтому импортировать ради
этого сам конвейер нельзя: его импорт как раз и тянет тяжёлые библиотеки.
Раньше один и тот же блок был скопирован в три файла, причём с
захардкоженными путями машины разработки — на любом другом компьютере они
молча не срабатывали, а поправить их было негде, кроме исходников.

Модуль намеренно не импортирует ничего, кроме стандартной библиотеки.
"""

import os
import sys

# Каталоги с библиотеками CUDA (cublas64_12.dll и подобные), которые ищет
# ctranslate2 при работе faster-whisper на GPU. Переопределяются переменной
# окружения NIR_CUDA_DLL_DIRS (каталоги через разделитель путей ОС).
# Значения по умолчанию — расположение на машине разработки: ml-gpu и
# radioconda, оба рабочих окружения проекта.
DEFAULT_CUDA_DLL_DIRS = (
    r"C:\Users\kiril\miniconda3\envs\ml-gpu\bin",
    r"D:\radio\cuda_runtime_dlls",
)


def cuda_dll_dirs() -> list:
    """Каталоги из NIR_CUDA_DLL_DIRS либо значения по умолчанию."""
    raw = os.environ.get("NIR_CUDA_DLL_DIRS",
                         os.pathsep.join(DEFAULT_CUDA_DLL_DIRS))
    return [d for d in raw.split(os.pathsep) if d]


def register_cuda_dll_dirs(dirs=None) -> list:
    """Добавляет каталоги с CUDA-библиотеками в PATH, возвращает найденные.

    `os.add_dll_directory()` здесь НЕ работает: ctranslate2 грузит cublas
    при первом обращении к CUDA (лениво, изнутри C++), а не при импорте
    модуля, и это обращение не учитывает AddDllDirectory. Помогает только
    классический PATH."""
    if sys.platform != "win32":
        return []
    found = []
    for d in (cuda_dll_dirs() if dirs is None else dirs):
        if os.path.isdir(d):
            found.append(d)
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    return found


def allow_duplicate_openmp() -> None:
    """В окружении radioconda (GNU Radio/MKL) и ctranslate2 в один процесс
    попадают две копии рантайма OpenMP, и Whisper падает с «OMP: Error #15»
    ещё на транскрибации."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def force_utf8_output() -> None:
    """Вывод длинных прогонов обычно перенаправляют в файл, а там Python на
    Windows берёт кодовую страницу консоли (cp1251), в которой нет даже
    «Δ». Один такой символ ронял весь замер после часа работы."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def prepare(utf8: bool = False) -> list:
    """Всё сразу: OpenMP, CUDA-библиотеки и при необходимости UTF-8-вывод.
    Вызывать первой строкой после импортов стандартной библиотеки."""
    allow_duplicate_openmp()
    if utf8:
        force_utf8_output()
    return register_cuda_dll_dirs()
