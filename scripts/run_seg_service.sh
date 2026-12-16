#!/usr/bin/env bash
# ============================================================
# run_seg_service.sh — micro-service BINA-Seg (SAM 3 fine-tuné) au premier plan
#
#   ./scripts/run_seg_service.sh            # port BINA_SAM3_PORT (8078)
#   SAM3_PORT=8071 ./scripts/run_seg_service.sh   # instance supplémentaire
# Utilisé par start.sh et par le service systemd. ~5 Go de VRAM par instance.
# ============================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && source .env && set +a

PY="${BINA_SEG_PYTHON:-}"
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  PY="$(conda info --base 2>/dev/null)/envs/bina-seg/bin/python"
fi
[ -x "$PY" ] || { echo "❌ Python de l'environnement bina-seg introuvable (BINA_SEG_PYTHON)"; exit 1; }

export PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export SAM3_HOST="${SAM3_HOST:-127.0.0.1}"
export SAM3_PORT="${SAM3_PORT:-${BINA_SAM3_PORT:-8078}}"
export SAM3_DEVICE="${SAM3_DEVICE:-cuda}"
export SAM3_DTYPE="${SAM3_DTYPE:-float16}"
export SAM3_LABEL="BINA-Seg"
export BINA_MODELS_DIR="${BINA_MODELS_DIR:-$ROOT/models}"
export SAM3_CHECKPOINT="${BINA_SAM3_WEIGHTS:-$BINA_MODELS_DIR/sam3/bina_seg_sam3_ft.pt}"
export HF_HUB_OFFLINE=1     # poids complets fournis : aucun téléchargement Hugging Face
[ -f "$SAM3_CHECKPOINT" ] || { echo "❌ Poids BINA-Seg absents : $SAM3_CHECKPOINT (./scripts/fetch_models.sh)"; exit 1; }

echo "BINA-Seg → http://$SAM3_HOST:$SAM3_PORT  ($SAM3_CHECKPOINT)"
exec "$PY" -m services.sam3_service.server
