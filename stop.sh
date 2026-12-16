#!/usr/bin/env bash
# stop.sh — arrête l'application, le service carte et BINA-Seg (les traitements
# d'orthophoto en cours continuent ; « Arrêter » dans l'application pour les stopper).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
for f in run/*.pid; do
  [ -f "$f" ] || continue
  name="$(basename "$f" .pid)"; pid="$(cat "$f")"
  if kill -0 "$pid" 2>/dev/null; then
    kill -- -"$pid" 2>/dev/null || kill "$pid"
    echo "■ $name arrêté (pid $pid)"
  fi
  rm -f "$f"
done
