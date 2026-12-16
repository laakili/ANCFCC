#!/usr/bin/env bash
# status.sh — état des services BINA Footprint
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && source .env && set +a
for f in run/*.pid; do
  [ -f "$f" ] || { echo "Aucun service démarré par start.sh"; break; }
  name="$(basename "$f" .pid)"; pid="$(cat "$f")"
  if kill -0 "$pid" 2>/dev/null; then echo "🟢 $name (pid $pid)"; else echo "🔴 $name (arrêté)"; fi
done
echo
printf 'BINA-Seg   : '; curl -s -m 3 "http://127.0.0.1:${BINA_SAM3_PORT:-8078}/health" || echo "injoignable"; echo
printf 'Carte      : '; curl -s -m 3 "http://127.0.0.1:${BINA_MAP_API_PORT:-8510}/health" || echo "injoignable"; echo
printf 'Application: '; curl -s -m 3 -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:${BINA_APP_PORT:-8501}/_stcore/health" || echo "injoignable"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
