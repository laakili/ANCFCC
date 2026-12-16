"""Démarrage à la demande du service carte (``bina.web.map_api``)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request

from bina import config

API_LOG = config.RESULTS_DIR / "logs" / "map_api.log"


def api_alive(timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{config.MAP_API_PORT}/health", timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def ensure_api(wait_s: float = 15.0) -> bool:
    """Démarre le service de tuiles / extraction s'il ne répond pas."""
    if api_alive():
        return True
    API_LOG.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    with open(API_LOG, "a") as log:
        subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "bina.web.map_api:app", "--host", "0.0.0.0",
             "--port", str(config.MAP_API_PORT), "--log-level", "warning"],
            cwd=str(config.ROOT), stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t = time.time()
    while time.time() - t < wait_s:
        time.sleep(0.5)
        if api_alive():
            return True
    return False
