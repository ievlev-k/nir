"""Метаданные прогона для отчётов стендов.

Без них по числам в `reports/` нельзя сказать, какому состоянию кода и каким
версиям моделей они принадлежат, а документы положено приводить к числам
после каждого перезапуска замеров.
"""

import platform
import subprocess
import sys
from datetime import datetime


def _git(*args):
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True,
                             timeout=10)
    except Exception:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def run_meta(**extra) -> dict:
    """Дата, коммит и окружение прогона. В `extra` стенд кладёт то, что
    знает только он: версии моделей, адрес Ollama, число прогонов."""
    meta = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    meta.update({k: v for k, v in extra.items() if v is not None})
    return meta


def ollama_version(base_url: str) -> str:
    """Версия Ollama, если она отвечает; иначе None."""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/version",
                                    timeout=5) as r:
            return json.loads(r.read()).get("version")
    except Exception:
        return None
