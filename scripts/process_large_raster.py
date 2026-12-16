#!/usr/bin/env python
"""Extraction des emprises de bâtiments sur une grande orthophoto (tâche de fond).

Lancé par l'application ; utilisable aussi en ligne de commande :

  python scripts/process_large_raster.py /data/ortho.tif results/jobs/ortho
  # zone test (10 % du centre) :
  python scripts/process_large_raster.py ortho.tif out --roi 0.45 0.55 0.45 0.55
  # 2 workers en parallèle, une instance BINA-Seg chacun :
  python scripts/process_large_raster.py ortho.tif out \\
      --sam3-urls http://127.0.0.1:8078,http://127.0.0.1:8071

Reprise : relancer la même commande → les blocs déjà faits sont sautés.
Arrêt propre : créer le fichier <out_dir>/STOP (arrête aussi les workers).
Résultat : <out_dir>/<nom>_batiments.gpkg
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bina import config  # noqa: E402
from bina.core.large_raster import Roi, SegParams, process_large_raster, write_progress  # noqa: E402


def _spawn_helpers(a, urls: list[str]) -> list[subprocess.Popen]:
    """Workers auxiliaires : même job, une URL BINA-Seg chacun, sans progress.json."""
    procs = []
    log = open(Path(a.out_dir) / "job.log", "a")
    for k, url in enumerate(urls, start=1):
        cmd = [sys.executable, str(Path(__file__).resolve()), a.image, a.out_dir,
               "--roi", *[str(v) for v in a.roi], "--block", str(a.block),
               "--margin", str(a.margin), "--conf", str(a.conf), "--min-area", str(a.min_area),
               "--worker-only", "--sam3-url", url]
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", LARGE_WORKER_ID=str(k))
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                      env=env, start_new_session=True))
        print(f"[{time.strftime('%H:%M:%S')}] worker {k} lancé (pid {procs[-1].pid}) → {url}",
              flush=True)
    return procs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("out_dir")
    ap.add_argument("--roi", nargs=4, type=float, metavar=("X0", "X1", "Y0", "Y1"),
                    default=None, help="fractions 0..1 de l'image (défaut : toute l'image)")
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--margin", type=int, default=256)
    ap.add_argument("--conf", type=float, default=config.DEFAULT_CONF)
    ap.add_argument("--min-area", type=int, default=config.DEFAULT_MIN_AREA_PX)
    ap.add_argument("--sam3-urls", default="",
                    help="URLs BINA-Seg séparées par des virgules : 1 worker par URL")
    ap.add_argument("--sam3-url", default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-only", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    roi = Roi(*a.roi) if a.roi else Roi()
    a.roi = a.roi or (0.0, 1.0, 0.0, 1.0)
    who = f"worker {os.environ.get('LARGE_WORKER_ID', '?')}" if a.worker_only else "principal"
    print(f"[{time.strftime('%H:%M:%S')}] segment ({who}) {a.image} → {out_dir}  roi={roi}", flush=True)
    helpers: list[subprocess.Popen] = []
    if not a.worker_only:
        (out_dir / "pid").write_text(str(os.getpid()))   # lu par l'interface
    try:
        params = SegParams(block=a.block, margin=a.margin, conf=a.conf, min_area=a.min_area)
        urls = [u.strip() for u in a.sam3_urls.split(",") if u.strip()]
        own_url = a.sam3_url or (urls[0] if urls else None)
        if not a.worker_only and len(urls) > 1:
            (out_dir / "STOP").unlink(missing_ok=True)
            helpers = _spawn_helpers(a, urls[1:])
        res = process_large_raster(a.image, out_dir, params, roi=roi, sam3_url=own_url,
                                   helpers=helpers, worker_only=a.worker_only)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        if not a.worker_only:
            write_progress(out_dir, status="error", error=f"{type(exc).__name__}: {exc}")
        return 1
    print(f"[{time.strftime('%H:%M:%S')}] terminé ({who}) : {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
