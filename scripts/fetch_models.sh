#!/usr/bin/env bash
# ============================================================
# fetch_models.sh — installe les poids des modèles dans models/ (non versionnés dans git)
#
#   ./scripts/fetch_models.sh /media/usb/bina_footprint_models          # disque / clé USB
#   ./scripts/fetch_models.sh crts@serveur-crts:/data/bina_footprint_models   # rsync / ssh
#   ./scripts/fetch_models.sh https://serveur/bina_footprint_models     # HTTP(S)
#   ./scripts/fetch_models.sh /chemin/bina_footprint_models.tar         # archive
#
# Contenu attendu (produit au CRTS par scripts/build_model_bundle.py) :
#   yolo/bina_detect_yolo11_ft.pt   sam3/bina_seg_sam3_ft.pt   SHA256SUMS
# Les sommes SHA-256 sont vérifiées à la fin.
# ============================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${BINA_MODELS_DIR:-$ROOT/models}"
SRC="${1:-}"
FILES=(SHA256SUMS yolo/bina_detect_yolo11_ft.pt sam3/bina_seg_sam3_ft.pt)
[ -n "$SRC" ] || { sed -n '3,13p' "$0"; exit 1; }
mkdir -p "$DEST/yolo" "$DEST/sam3"

case "$SRC" in
  *.tar|*.tar.gz|*.tgz)
    tar -xf "$SRC" -C "$DEST" --strip-components=1 ;;
  http://*|https://*)
    for f in "${FILES[@]}"; do
      echo "↓ $f"; curl -fL --retry 3 -C - "${SRC%/}/$f" -o "$DEST/$f"
    done ;;
  *:*)
    command -v rsync >/dev/null || { echo "❌ rsync requis"; exit 1; }
    for f in "${FILES[@]}"; do
      echo "↓ $f"; rsync -ah --progress "${SRC%/}/$f" "$DEST/$f"
    done ;;
  *)
    [ -d "$SRC" ] || { echo "❌ dossier introuvable : $SRC"; exit 1; }
    for f in "${FILES[@]}"; do
      echo "→ $f"; cp "${SRC%/}/$f" "$DEST/$f"
    done ;;
esac

echo "Vérification des sommes SHA-256…"
(cd "$DEST" && sha256sum -c SHA256SUMS)
echo "✓ Modèles installés dans $DEST"
