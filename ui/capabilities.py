"""What this machine can do, decided at run time, so the console says so instead of failing."""
from __future__ import annotations

import os
import urllib.error
import urllib.request


def ollama_up(timeout: float = 1.5) -> bool:
    """True if a model server answers. With no model server reachable it is False, and the console
    then offers mock mode and the recorded real runs only."""
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError, ValueError):
        return False
