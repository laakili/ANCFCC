"""Configuration du micro-service BINA-Seg (SAM 3 fine-tuné) — variables d'environnement."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SAM3_HOST = os.environ.get("SAM3_HOST", "127.0.0.1")
SAM3_PORT = int(os.environ.get("SAM3_PORT", os.environ.get("BINA_SAM3_PORT", "8078")))
SAM3_DEVICE = os.environ.get("SAM3_DEVICE", "cuda")
SAM3_DTYPE = os.environ.get("SAM3_DTYPE", "float16")  # float16 | bfloat16 | float32
# Poids BINA-Seg : SAM 3 de base + fine-tuning bâtiments déjà fusionnés (format sam3.pt).
_DEFAULT_WEIGHTS = Path(os.environ.get("BINA_MODELS_DIR", ROOT / "models")) / "sam3" / "bina_seg_sam3_ft.pt"
SAM3_CHECKPOINT = os.environ.get("SAM3_CHECKPOINT", "") or os.environ.get("BINA_SAM3_WEIGHTS", "") \
    or (str(_DEFAULT_WEIGHTS) if _DEFAULT_WEIGHTS.is_file() else "")
# Optionnel : checkpoint d'entraînement à fusionner au démarrage (déjà fait dans les poids livrés)
SAM3_FT_CHECKPOINT = os.environ.get("SAM3_FT_CHECKPOINT", "")
SAM3_HF_REPO = os.environ.get("SAM3_HF_REPO", "facebook/sam3")
SAM3_CONFIDENCE = float(os.environ.get("SAM3_CONFIDENCE", "0.25"))
SAM3_LABEL = os.environ.get("SAM3_LABEL", "BINA-Seg")   # affiché dans /health
