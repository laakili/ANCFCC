#!/usr/bin/env bash
# ============================================================
# start.sh — démarre BINA Footprint en tâche de fond
#   1. BINA-Seg (SAM 3 fine-tuné) : BINA_SAM3_INSTANCES instance(s), ~5 Go VRAM chacune
#   2. service carte (tuiles + extraction QGIS)
#   3. application web (Streamlit)
# Journaux : results/logs/   Pid : run/   Arrêt : ./stop.sh   État : ./status.sh
# ============================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && source .env && set +a
mkdir -p run results/logs

APP_PY="${BINA_APP_PYTHON:-$(conda info --base 2>/dev/null)/envs/bina-app/bin/python}"
[ -x "$APP_PY" ] || { echo "❌ Python bina-app introuvable (BINA_APP_PYTHON, ./scripts/install.sh)"; exit 1; }
APP_PORT="${BINA_APP_PORT:-8501}"
MAP_PORT="${BINA_MAP_API_PORT:-8510}"
SEG_PORT="${BINA_SAM3_PORT:-8078}"
N_SEG="${BINA_SAM3_INSTANCES:-1}"
POOL_FIRST="${BINA_SAM3_POOL_FIRST_PORT:-8071}"

running() { [ -f "run/$1.pid" ] && kill -0 "$(cat "run/$1.pid")" 2>/dev/null; }
launch() {  # nom, commande…
  local name="$1"; shift
  if running "$name"; then echo "• $name déjà démarré (pid $(cat "run/$name.pid"))"; return; fi
  nohup setsid "$@" >> "results/logs/$name.log" 2>&1 < /dev/null &
  echo $! > "run/$name.pid"
  echo "▶ $name (pid $!) — journal results/logs/$name.log"
}

# 1. BINA-Seg
pool=""
for ((k = 0; k < N_SEG; k++)); do
  if [ "$k" = 0 ]; then port="$SEG_PORT"; else port=$((POOL_FIRST + k - 1)); pool="${pool:+$pool,}http://127.0.0.1:$port"; fi
  launch "bina-seg-$port" env SAM3_PORT="$port" ./scripts/run_seg_service.sh
done
export BINA_SAM3_POOL="${BINA_SAM3_POOL:-$pool}"

# 2. service carte
launch bina-map env PYTHONNOUSERSITE=1 "$APP_PY" -m uvicorn bina.web.map_api:app \
  --host 0.0.0.0 --port "$MAP_PORT" --log-level warning

# 3. application
launch bina-app env PYTHONNOUSERSITE=1 BINA_SAM3_POOL="$BINA_SAM3_POOL" "$APP_PY" -m streamlit run app.py \
  --server.port "$APP_PORT" --server.address 0.0.0.0 --server.headless true

echo
echo "Attente de BINA-Seg (chargement du modèle, 1 à 3 min)…"
for _ in $(seq 1 90); do
  if curl -sf -m 3 "http://127.0.0.1:$SEG_PORT/health" | grep -q '"ready":true'; then
    echo "✓ BINA-Seg prêt"; break
  fi
  running "bina-seg-$SEG_PORT" || { echo "❌ BINA-Seg s'est arrêté : voir results/logs/bina-seg-$SEG_PORT.log"; break; }
  sleep 4
done
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo
echo "Application : http://${IP:-localhost}:$APP_PORT"
echo "(ports à ouvrir sur le réseau : $APP_PORT application, $MAP_PORT carte)"
