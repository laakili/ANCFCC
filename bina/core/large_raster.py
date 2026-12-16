"""
Traitement des grandes orthophotos (plusieurs Go) par blocs, sans tout charger en RAM.

``process_large_raster()`` : segmentation des bâtiments bloc par bloc → un GPKG géoréférencé.

Principe :
  * l'image est parcourue en blocs (ex. 2048 px) lus en fenêtre rasterio ;
  * chaque bloc est lu avec une marge (ex. 256 px) pour ne pas couper les bâtiments ;
  * la chaîne BINA-Detect → BINA-Seg (tuiles 512 + chevauchement) tourne sur le bloc ;
  * on ne garde que les polygones dont le centroïde tombe dans le « cœur » du bloc
    (zone sans marge) → chaque bâtiment est conservé une seule fois ;
  * un fichier par bloc dans parts/ → reprise possible après arrêt ;
  * progress.json est mis à jour en continu (lu par l'interface).

Aucune dépendance Streamlit : utilisable en script (scripts/process_large_raster.py).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

STOP_FILE = "STOP"
PROGRESS_FILE = "progress.json"
PARAMS_FILE = "params.json"


# ── Infos / aperçu ────────────────────────────────────────────────

def raster_info(path: str | Path, tile: int = 512) -> dict:
    import rasterio
    with rasterio.open(path) as src:
        res_x, res_y = src.res
        return {
            "path": str(path),
            "width": src.width,
            "height": src.height,
            "count": src.count,
            "dtype": str(src.dtypes[0]),
            "crs": src.crs.to_string() if src.crs else None,
            "res_x": float(res_x),
            "res_y": float(res_y),
            "nodata": src.nodata,
            "bounds": tuple(src.bounds),
            "n_overviews": len(src.overviews(1)) if src.count else 0,
            "size_gb": Path(path).stat().st_size / 1024**3,
            "n_tiles": int(np.ceil(src.width / tile) * np.ceil(src.height / tile)),
        }


def read_preview(path: str | Path, max_side: int = 1600) -> tuple[np.ndarray, float]:
    """Aperçu RGB uint8 basse résolution (utilise les overviews si présentes).

    Renvoie (rgb, scale) avec scale = pixels_aperçu / pixels_image.
    """
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        h = max(1, int(round(src.height * scale)))
        w = max(1, int(round(src.width * scale)))
        bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        data = src.read(bands, out_shape=(3, h, w), resampling=Resampling.average)
    rgb = np.moveaxis(data, 0, -1)
    if rgb.dtype != np.uint8:
        rgb = _stretch_uint8(rgb)
    return rgb, scale


def _stretch_uint8(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    valid = a[a > 0]
    lo, hi = (np.percentile(valid, [2, 98]) if valid.size > 100 else (a.min(), a.max()))
    hi = hi if hi > lo else lo + 1
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


# ── Grille de blocs ───────────────────────────────────────────────

@dataclass
class Roi:
    """Zone d'intérêt en fractions de l'image (0..1)."""
    x0: float = 0.0
    x1: float = 1.0
    y0: float = 0.0
    y1: float = 1.0

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        c0 = int(np.floor(max(0.0, self.x0) * width))
        c1 = int(np.ceil(min(1.0, self.x1) * width))
        r0 = int(np.floor(max(0.0, self.y0) * height))
        r1 = int(np.ceil(min(1.0, self.y1) * height))
        return c0, r0, max(c1, c0 + 1), max(r1, r0 + 1)


def block_grid(width: int, height: int, block: int, roi: Roi | None = None) -> list[tuple[int, int, int, int]]:
    """Liste des blocs « cœur » (col, row, w, h) couvrant la ROI sans recouvrement."""
    c0, r0, c1, r1 = (roi or Roi()).to_pixels(width, height)
    # grille alignée sur des multiples de `block` : noms de tuiles / reprise stables
    c0, r0 = (c0 // block) * block, (r0 // block) * block
    out = []
    for r in range(r0, r1, block):
        for c in range(c0, c1, block):
            out.append((c, r, min(block, c1 - c), min(block, r1 - r)))
    return out


def _read_window_rgb(src, col: int, row: int, w: int, h: int) -> np.ndarray:
    from rasterio.windows import Window
    bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
    data = src.read(bands, window=Window(col, row, w, h))
    rgb = np.moveaxis(data, 0, -1)
    if rgb.dtype != np.uint8:
        rgb = _stretch_uint8(rgb)
    return np.ascontiguousarray(rgb)


def _valid_fraction(rgb: np.ndarray) -> float:
    """Part des pixels non-NoData (NoData = 0 sur les 3 bandes)."""
    return float(np.any(rgb > 0, axis=-1).mean()) if rgb.size else 0.0


# ── Progression / arrêt ───────────────────────────────────────────

def write_progress(out_dir: Path, **fields) -> None:
    p = out_dir / PROGRESS_FILE
    cur = read_progress(out_dir) or {}
    cur.update(fields)
    cur["updated_at"] = time.time()
    tmp = p.with_suffix(f".{os.getpid()}.tmp")   # plusieurs workers écrivent
    tmp.write_text(json.dumps(cur, indent=1, default=str))
    tmp.replace(p)


def read_progress(out_dir: str | Path) -> dict | None:
    p = Path(out_dir) / PROGRESS_FILE
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def stop_requested(out_dir: Path) -> bool:
    return (out_dir / STOP_FILE).exists()


# ── Segmentation bloc par bloc ─────────────────────────────────

@dataclass
class SegParams:
    block: int = 2048
    margin: int = 256
    conf: float = 0.20
    yolo_iou: float = 0.45
    min_area: int = 50
    min_valid: float = 0.01


def _part_path(parts_dir: Path, c: int, r: int) -> Path:
    return parts_dir / f"blk_r{r:06d}_c{c:06d}.gpkg"


def _empty_marker(parts_dir: Path, c: int, r: int) -> Path:
    return parts_dir / f"blk_r{r:06d}_c{c:06d}.empty"


def _lock_path(parts_dir: Path, c: int, r: int) -> Path:
    return parts_dir / f"blk_r{r:06d}_c{c:06d}.lock"


def _pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return b"process_large_raster" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return False


def _claim_block(parts_dir: Path, c: int, r: int) -> bool:
    """Réserve un bloc pour ce processus (plusieurs workers sur le même job).

    Un verrou laissé par un processus mort (arrêt brutal) est repris.
    """
    lock = _lock_path(parts_dir, c, r)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = int(lock.read_text().strip() or 0)
            except (OSError, ValueError):
                owner = 0
            if owner and _pid_running(owner):
                return False
            lock.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        return True
    return False


def _count_done(parts_dir: Path, grid) -> int:
    names = set(os.listdir(parts_dir))
    n = 0
    for (c, r, _, _) in grid:
        stem = f"blk_r{r:06d}_c{c:06d}"
        if f"{stem}.gpkg" in names or f"{stem}.empty" in names:
            n += 1
    return n


def _wait_sam3(url: str | None, out_dir: Path, *, report: bool) -> bool:
    """Attend que le service SAM 3 réponde « ready ».

    Sans ce garde-fou, un service tombé fait retomber le pipeline sur un repli
    qui ne trouve rien → le bloc était marqué .empty à tort et sauté à la reprise.
    Renvoie False si un arrêt est demandé pendant l'attente.
    """
    if not url:
        return True
    from .pipeline import sam3_health
    warned = False
    while True:
        try:
            if sam3_health(url).get("ready"):
                if warned and report:
                    write_progress(out_dir, status="running", waiting=None)
                return True
        except Exception:  # noqa: BLE001
            pass
        if stop_requested(out_dir):
            return False
        if not warned:
            print(f"[{time.strftime('%H:%M:%S')}] BINA-Seg injoignable ({url}) — en attente…", flush=True)
            if report:
                write_progress(out_dir, waiting=f"BINA-Seg injoignable : {url}")
            warned = True
        time.sleep(15)


def process_large_raster(path: str | Path, out_dir: str | Path, params: SegParams,
                         roi: Roi | None = None, *, sam3_url: str | None = None,
                         helpers: list | None = None, worker_only: bool = False) -> dict:
    """Segmente toute l'image (ou la ROI) bloc par bloc → out_dir/<stem>_batiments.gpkg.

    Plusieurs processus peuvent travailler sur le même job : chacun réserve ses
    blocs via un fichier .lock. Le coordinateur (worker_only=False) écrit
    progress.json, attend les workers auxiliaires (`helpers` = liste de Popen)
    puis fusionne. Un worker auxiliaire (worker_only=True) ne fait que des blocs.
    `sam3_url` remplace l'URL du service BINA-Seg (une instance par worker).
    """
    import geopandas as gpd
    import rasterio
    from affine import Affine
    from rasterio.windows import Window, transform as window_transform
    from shapely.geometry import box

    from bina import config
    from .geo import safe_crs
    from .pipeline import run_pipeline

    helpers = helpers or []
    out_dir = Path(out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    if not worker_only:
        (out_dir / STOP_FILE).unlink(missing_ok=True)
        (out_dir / PARAMS_FILE).write_text(json.dumps(
            {"path": str(path), "params": asdict(params), "roi": asdict(roi or Roi())}, indent=1))

    url = sam3_url or config.SAM3_URL

    with rasterio.open(path) as src:
        W, H = src.width, src.height
        crs_str = safe_crs(src.crs)
        full_tf: Affine = src.transform
        grid = block_grid(W, H, params.block, roi)
        t0 = time.time()
        already = _count_done(parts_dir, grid)
        if not worker_only:
            write_progress(out_dir, status="running", mode="segment", total=len(grid), done=already,
                           resumed_from=already, started_at=t0, model="BINA-Detect → BINA-Seg",
                           n_buildings=None, error=None, output=None, waiting=None,
                           buildings_this_run=None,
                           workers=1 + len(helpers))
        n_buildings = 0
        backend = None
        for i, (c, r, w, h) in enumerate(grid):
            part = _part_path(parts_dir, c, r)
            empty = _empty_marker(parts_dir, c, r)
            if part.exists() or empty.exists():
                continue
            if stop_requested(out_dir):
                break
            if not _wait_sam3(url, out_dir, report=not worker_only):
                break
            if not _claim_block(parts_dir, c, r):
                continue
            if part.exists() or empty.exists():  # fini par un autre worker entre-temps
                _lock_path(parts_dir, c, r).unlink(missing_ok=True)
                continue

            failed = parts_dir / f"{part.stem}.failed"
            try:
                # fenêtre de lecture = cœur + marge (limitée à l'image)
                rc0 = max(0, c - params.margin)
                rr0 = max(0, r - params.margin)
                rc1 = min(W, c + w + params.margin)
                rr1 = min(H, r + h + params.margin)
                rgb = _read_window_rgb(src, rc0, rr0, rc1 - rc0, rr1 - rr0)
                core_rgb = rgb[r - rr0:r - rr0 + h, c - rc0:c - rc0 + w]
                if _valid_fraction(core_rgb) < params.min_valid:
                    empty.touch()
                else:
                    win = Window(rc0, rr0, rc1 - rc0, rr1 - rr0)
                    meta = {"transform": window_transform(win, full_tf), "crs": crs_str,
                            "width": rc1 - rc0, "height": rr1 - rr0}
                    res = run_pipeline(rgb, meta["transform"], meta["crs"], conf=params.conf,
                                       yolo_iou=params.yolo_iou, min_area_px=params.min_area,
                                       tile_size=512, overlap=64, sam3_url=url,
                                       allow_fallback=False)
                    backend = res.get("backend") or backend
                    gdf = res.get("gdf")
                    if gdf is not None and len(gdf):
                        # cœur du bloc en coordonnées carte
                        x0, y0 = full_tf * (c, r)
                        x1, y1 = full_tf * (c + w, r + h)
                        core = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                        keep = gdf.geometry.representative_point().within(core)
                        gdf = gdf.loc[keep].copy()
                    if gdf is not None and len(gdf):
                        gdf = gdf[[col for col in gdf.columns if col in ("geometry", "area_m2")]]
                        gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=crs_str)
                        gdf["block"] = part.stem
                        tmp = part.with_suffix(".tmp.gpkg")
                        gdf.to_file(tmp, driver="GPKG")
                        tmp.replace(part)
                        n_buildings += len(gdf)
                    else:
                        empty.touch()
                failed.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                # un bloc en échec ne doit pas tuer tout le job : il sera retenté à la reprise
                import traceback
                traceback.print_exc()
                failed.write_text(f"{type(exc).__name__}: {exc}")
                print(f"[{time.strftime('%H:%M:%S')}] bloc {part.stem} en échec, on continue", flush=True)
            finally:
                _lock_path(parts_dir, c, r).unlink(missing_ok=True)

            if worker_only:   # avancement global visible sans attendre le principal
                _report(out_dir, parts_dir, grid, None, None, last_block=part.stem)
            else:
                _report(out_dir, parts_dir, grid, already, t0, backend=backend,
                        last_block=part.stem)

    if worker_only:
        return {"worker_done": True, "buildings": n_buildings}

    # coordinateur : attendre les workers auxiliaires en suivant la progression
    while any(p.poll() is None for p in helpers):
        _report(out_dir, parts_dir, grid, already, t0, backend=backend)
        time.sleep(5)

    done = _count_done(parts_dir, grid)
    n_failed = len(list(parts_dir.glob("*.failed")))
    if stop_requested(out_dir):
        write_progress(out_dir, status="stopped", done=done, failed=n_failed)
        return read_progress(out_dir)
    if done < len(grid):
        write_progress(out_dir, status="stopped", done=done, failed=n_failed,
                       error=f"{len(grid) - done} bloc(s) non traités (échecs : {n_failed}) — "
                             "clique « Reprendre » pour les retenter.")
        return read_progress(out_dir)
    write_progress(out_dir, status="merging", done=done)
    out = merge_parts(out_dir, Path(path).stem, crs_str)
    write_progress(out_dir, status="done", finished_at=time.time(), failed=0, **out)
    return read_progress(out_dir)


def _report(out_dir: Path, parts_dir: Path, grid, already: int | None, t0: float | None,
            **fields) -> None:
    """progress.json global (tous workers confondus, compté sur le disque).

    Un worker auxiliaire (already=None) ne met à jour que l'avancement ; la
    vitesse et l'ETA sont calculées par le principal, qui connaît le départ.
    """
    done = _count_done(parts_dir, grid)
    n_active = len(list(parts_dir.glob("*.lock")))
    if already is None or t0 is None:
        write_progress(out_dir, done=done, active_blocks=n_active, **fields)
        return
    processed = done - already
    elapsed = time.time() - t0
    rate = processed / elapsed if elapsed > 0 and processed > 0 else 0
    write_progress(out_dir, done=done, active_blocks=n_active,
                   eta_s=(len(grid) - done) / rate if rate > 0 else None,
                   sec_per_block=1 / rate if rate > 0 else None, **fields)


def merge_parts(out_dir: str | Path, stem: str, crs_str: str | None = None) -> dict:
    """Fusionne parts/*.gpkg → <stem>_batiments.gpkg (ids recalculés)."""
    import geopandas as gpd
    import pandas as pd

    out_dir = Path(out_dir)
    parts = sorted((out_dir / "parts").glob("blk_*.gpkg"))
    parts = [p for p in parts if not p.name.endswith(".tmp.gpkg")]
    dst = out_dir / f"{stem}_batiments.gpkg"
    if not parts:
        return {"n_buildings": 0, "output": None}
    frames = [gpd.read_file(p) for p in parts]
    crs = crs_str or frames[0].crs
    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=crs)
    gdf["building_id"] = np.arange(1, len(gdf) + 1)
    gdf["area_m2"] = gdf.geometry.area.round(2)
    # fichier temporaire puis remplacement : réécrire le GPKG en place échoue
    # (« Layer batiments already exists », « no such table ») et peut le corrompre
    tmp = dst.with_name(dst.stem + ".merge.tmp.gpkg")
    tmp.unlink(missing_ok=True)
    gdf.to_file(tmp, driver="GPKG", layer="batiments")
    tmp.replace(dst)
    return {"n_buildings": int(len(gdf)), "output": str(dst)}
