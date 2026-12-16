"""Configuration de BINA Footprint (variables d'environnement / fichier ``.env``).

Toutes les valeurs ont un défaut raisonnable : le fichier ``.env`` (copie de
``.env.example``) ne sert qu'à adapter l'installation (dossiers d'images, ports,
GPU, nom de l'organisme qui teste la solution).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_env_file(path: Path) -> None:
    """Lit KEY=VALUE (sans écraser l'environnement déjà défini)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


_load_env_file(ROOT / ".env")


def _path(key: str, default: Path) -> Path:
    v = os.environ.get(key, "").strip()
    return Path(v).expanduser() if v else default


# ── Modèles ───────────────────────────────────────────────────────
MODELS_DIR = _path("BINA_MODELS_DIR", ROOT / "models")
YOLO_WEIGHTS = _path("BINA_YOLO_WEIGHTS", MODELS_DIR / "yolo" / "bina_detect_yolo11_ft.pt")
SAM3_WEIGHTS = _path("BINA_SAM3_WEIGHTS", MODELS_DIR / "sam3" / "bina_seg_sam3_ft.pt")
SAM3_PORT = int(os.environ.get("BINA_SAM3_PORT", "8078"))
SAM3_URL = os.environ.get("BINA_SAM3_URL", f"http://127.0.0.1:{SAM3_PORT}").rstrip("/")

# ── Données / résultats ───────────────────────────────────────────
# Dossiers du serveur où chercher les orthophotos (séparés par « : »)
DATA_DIRS = [Path(p).expanduser() for p in
             os.environ.get("BINA_DATA_DIRS", str(ROOT / "data")).split(":") if p.strip()]
RESULTS_DIR = _path("BINA_RESULTS_DIR", ROOT / "results")
JOBS_DIR = RESULTS_DIR / "jobs"
EXPORT_DIR = RESULTS_DIR / "exports"
TILE_CACHE = RESULTS_DIR / "map_tiles"

# ── Ports ─────────────────────────────────────────────────────────
APP_PORT = int(os.environ.get("BINA_APP_PORT", "8501"))
MAP_API_PORT = int(os.environ.get("BINA_MAP_API_PORT", "8510"))

# ── Paramètres du pipeline (valeurs validées sur le jeu de test CRTS) ──
DEFAULT_CONF = float(os.environ.get("BINA_CONF", "0.20"))
DEFAULT_IOU = float(os.environ.get("BINA_IOU", "0.45"))
DEFAULT_MIN_AREA_PX = int(os.environ.get("BINA_MIN_AREA_PX", "50"))
TRAIN_RES_M = 0.15   # résolution des images d'entraînement (m/pixel)

# ── Identité ──────────────────────────────────────────────────────
CLIENT_NAME = os.environ.get("BINA_CLIENT_NAME", "ANCFCC")
CLIENT_LONG = os.environ.get(
    "BINA_CLIENT_LONG", "Agence Nationale de la Conservation Foncière, du Cadastre et de la Cartographie")
