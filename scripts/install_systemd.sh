#!/usr/bin/env bash
# ============================================================
# install_systemd.sh — démarrage automatique au boot (services systemd, sudo requis)
#
#   sudo ./scripts/install_systemd.sh            # installe et démarre
#   sudo ./scripts/install_systemd.sh remove     # désinstalle
# Utiliser soit systemd, soit start.sh/stop.sh, pas les deux en même temps.
# ============================================================
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ "$(id -u)" = 0 ] || { echo "❌ à lancer avec sudo"; exit 1; }
RUN_USER="${SUDO_USER:-$(stat -c %U "$ROOT")}"
set -a; [ -f "$ROOT/.env" ] && source "$ROOT/.env"; set +a
: "${BINA_APP_PORT:=8501}" "${BINA_MAP_API_PORT:=8510}" "${BINA_SAM3_PORT:=8078}"
N_SEG="${BINA_SAM3_INSTANCES:-1}"; POOL_FIRST="${BINA_SAM3_POOL_FIRST_PORT:-8071}"
APP_PY="${BINA_APP_PYTHON:?BINA_APP_PYTHON absent de .env : lancer d abord scripts/install.sh}"
ports=("$BINA_SAM3_PORT"); for ((k = 1; k < N_SEG; k++)); do ports+=($((POOL_FIRST + k - 1))); done

if [ "${1:-}" = "remove" ]; then
  systemctl disable --now bina-app bina-map "${ports[@]/#/bina-seg@}" 2>/dev/null || true
  rm -f /etc/systemd/system/bina-app.service /etc/systemd/system/bina-map.service /etc/systemd/system/bina-seg@.service
  systemctl daemon-reload; echo "✓ services retirés"; exit 0
fi

for f in bina-seg@.service bina-map.service bina-app.service; do
  sed -e "s#__ROOT__#$ROOT#g" -e "s#__USER__#$RUN_USER#g" -e "s#__APP_PY__#$APP_PY#g" \
      -e "s#__SEG_PORT__#$BINA_SAM3_PORT#g" "$ROOT/deploy/systemd/$f" > "/etc/systemd/system/$f"
done
if [ "$N_SEG" -gt 1 ]; then   # instances supplémentaires connues de l'application
  pool=$(printf 'http://127.0.0.1:%s,' "${ports[@]:1}"); pool="${pool%,}"
  grep -q '^BINA_SAM3_POOL=' "$ROOT/.env" || echo "BINA_SAM3_POOL=$pool" >> "$ROOT/.env"
fi
systemctl daemon-reload
systemctl enable --now "${ports[@]/#/bina-seg@}" bina-map bina-app
echo "✓ services actifs : ${ports[*]/#/bina-seg@} bina-map bina-app"
echo "  État : systemctl status bina-app   Journaux : journalctl -u bina-app -f"
