#!/usr/bin/env bash
# ============================================================
# install.sh — installation de BINA Footprint sur un serveur Linux + GPU NVIDIA
#
#   git clone <dépôt> bina_footprint && cd bina_footprint
#   ./scripts/install.sh
#   ./scripts/fetch_models.sh <source des modèles>     # voir README
#   ./start.sh
#
# Crée deux environnements conda :
#   bina-app : interface Streamlit, BINA-Detect (YOLO11), traitement, carte web
#   bina-seg : micro-service BINA-Seg (SAM 3 fine-tuné, PyTorch CUDA 12.8)
# Sans conda sur la machine, Miniforge est installé dans ~/miniforge3.
# Variables utiles : BINA_TORCH_INDEX (défaut cu128), BINA_SKIP_SEG=1 (pas de BINA-Seg).
# ============================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SAM3_REPO="${SAM3_GIT_URL:-https://github.com/facebookresearch/sam3.git}"
SAM3_COMMIT="${SAM3_COMMIT:-5dd401d1c5c1d5c3eedff06d41b77af824517619}"   # version validée au CRTS
TORCH_INDEX="${BINA_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

say() { printf '\n\033[1;34m▶ %s\033[0m\n' "$*"; }
ok()  { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn(){ printf '  \033[33m!\033[0m %s\n' "$*"; }

say "Vérifications"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/  GPU : /'
else
  warn "nvidia-smi introuvable : sans GPU NVIDIA, BINA-Seg sera très lent (CPU)."
fi
command -v git >/dev/null || { echo "❌ git requis"; exit 1; }

# ── conda / mamba ────────────────────────────────────────────────
if ! command -v conda >/dev/null 2>&1; then
  for c in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda; do
    [ -x "$c/bin/conda" ] && export PATH="$c/bin:$PATH" && break
  done
fi
if ! command -v conda >/dev/null 2>&1; then
  say "Installation de Miniforge dans ~/miniforge3"
  inst="/tmp/miniforge_$$.sh"
  curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh" -o "$inst"
  bash "$inst" -b -p "$HOME/miniforge3"
  rm -f "$inst"
  export PATH="$HOME/miniforge3/bin:$PATH"
fi
CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
SOLVER=conda; command -v mamba >/dev/null 2>&1 && SOLVER=mamba
ok "conda : $CONDA_BASE ($SOLVER)"

env_exists() { conda env list | awk '{print $1}' | grep -qx "$1"; }

# ── environnement application ────────────────────────────────────
say "Environnement bina-app"
if env_exists bina-app; then
  (cd envs && $SOLVER env update -n bina-app -f app.yml)
else
  (cd envs && $SOLVER env create -f app.yml)
fi
APP_PY="$CONDA_BASE/envs/bina-app/bin/python"
PYTHONNOUSERSITE=1 "$APP_PY" -c "import rasterio, geopandas, streamlit, ultralytics, torch; print('  torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
ok "bina-app prêt"

# ── environnement BINA-Seg (SAM 3) ───────────────────────────────
SEG_PY="$CONDA_BASE/envs/bina-seg/bin/python"
if [ "${BINA_SKIP_SEG:-0}" != "1" ]; then
  say "Environnement bina-seg (SAM 3)"
  env_exists bina-seg || (cd envs && $SOLVER env create -f seg.yml)
  PYTHONNOUSERSITE=1 "$SEG_PY" -m pip install --upgrade pip wheel setuptools
  PYTHONNOUSERSITE=1 "$SEG_PY" -m pip install torch torchvision --index-url "$TORCH_INDEX"
  mkdir -p third_party
  if [ ! -d third_party/sam3/.git ]; then
    git clone "$SAM3_REPO" third_party/sam3
  fi
  git -C third_party/sam3 fetch --quiet origin || true
  git -C third_party/sam3 checkout --quiet "$SAM3_COMMIT"
  PYTHONNOUSERSITE=1 "$SEG_PY" -m pip install -e "third_party/sam3[notebooks,train]"
  PYTHONNOUSERSITE=1 "$SEG_PY" -m pip install -r requirements-seg.txt
  PYTHONNOUSERSITE=1 "$SEG_PY" -m pip install "git+https://github.com/ultralytics/CLIP.git" || true
  PYTHONNOUSERSITE=1 "$SEG_PY" -c "import torch; from sam3.model_builder import build_sam3_image_model; print('  torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
  ok "bina-seg prêt"
fi

# ── configuration ────────────────────────────────────────────────
say "Configuration"
if [ ! -f .env ]; then
  cp .env.example .env
  ok ".env créé depuis .env.example (à adapter : dossiers d'images, ports)"
fi
grep -q '^BINA_APP_PYTHON=' .env || echo "BINA_APP_PYTHON=$APP_PY" >> .env
grep -q '^BINA_SEG_PYTHON=' .env || echo "BINA_SEG_PYTHON=$SEG_PY" >> .env
mkdir -p results/logs data models

if [ -f models/SHA256SUMS ]; then
  ok "modèles présents dans models/"
else
  warn "modèles absents : lance ./scripts/fetch_models.sh <source> (voir README)"
fi
say "Terminé"
echo "  Démarrer : ./start.sh    État : ./status.sh    Arrêter : ./stop.sh"
