#!/usr/bin/env bash
# ============================================================
# fetch_models.sh — installe les poids des modèles dans models/ (non versionnés dans git)
#
#   ./scripts/fetch_models.sh github      # release GitHub du dépôt (jeton : GITHUB_TOKEN ou saisi)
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
[ -n "$SRC" ] || { sed -n '3,14p' "$0"; exit 1; }
mkdir -p "$DEST/yolo" "$DEST/sam3"

# Release GitHub : dépôt déduit de « origin », tag BINA_MODELS_TAG (models-v1.0).
# Le gros fichier BINA-Seg y est découpé en morceaux < 2 Go (limite GitHub), recollés ici.
fetch_github() {
  local url repo tag tmp py
  url="$(git -C "$ROOT" remote get-url origin)"
  repo="$(echo "$url" | sed -E 's#^(https://github.com/|git@github.com:)##; s#\.git$##')"
  tag="${BINA_MODELS_TAG:-models-v1.0}"
  py="$(command -v python3 || echo "${BINA_APP_PYTHON:-python}")"
  if [ -z "${GITHUB_TOKEN:-}" ]; then
    read -rsp "Jeton GitHub (lecture du dépôt $repo) : " GITHUB_TOKEN; echo
  fi
  local auth=(-H "Authorization: Bearer $GITHUB_TOKEN" -H "X-GitHub-Api-Version: 2022-11-28")
  tmp="$DEST/.download"; mkdir -p "$tmp"
  curl -fsS "${auth[@]}" "https://api.github.com/repos/$repo/releases/tags/$tag" -o "$tmp/release.json" \
    || { echo "❌ release $tag introuvable sur $repo (jeton ou droits ?)"; exit 1; }
  "$py" -c "import json,sys; [print(a['id'], a['name'], a['size']) for a in json.load(open(sys.argv[1]))['assets']]" \
    "$tmp/release.json" > "$tmp/assets.txt"
  while read -r id name size; do
    if [ -f "$tmp/$name" ] && [ "$(stat -c %s "$tmp/$name")" = "$size" ]; then
      echo "• $name déjà téléchargé"; continue
    fi
    echo "↓ $name ($((size / 1048576)) Mo)"
    curl -fL --retry 5 -C - "${auth[@]}" -H "Accept: application/octet-stream" \
      "https://api.github.com/repos/$repo/releases/assets/$id" -o "$tmp/$name"
  done < "$tmp/assets.txt"
  (cd "$tmp" && sha256sum -c PARTS.sha256)
  cat "$tmp"/bina_seg_sam3_ft.pt.part* > "$DEST/sam3/bina_seg_sam3_ft.pt"
  cp "$tmp/bina_detect_yolo11_ft.pt" "$DEST/yolo/"
  cp "$tmp/SHA256SUMS" "$DEST/"
  [ -f "$tmp/SAM_LICENSE.txt" ] && cp "$tmp/SAM_LICENSE.txt" "$DEST/"
  rm -rf "$tmp"
}

case "$SRC" in
  github)
    fetch_github ;;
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
