"""Service web de la carte (démarré par ``start.sh`` ou ``bina.web.service.ensure_api``).

* ``GET  /tiles/{job}/{z}/{x}/{y}.webp`` : tuiles XYZ (Web Mercator) de l'orthophoto
  du job, lues dans ses aperçus (overviews), avec cache disque ;
* ``POST /extract`` : emprises (et orthophoto) dans un polygone dessiné → zip pour QGIS ;
* ``GET  /download/{token}`` : le zip produit.

    python -m uvicorn bina.web.map_api:app --host 0.0.0.0 --port 8510
"""
from __future__ import annotations

import io
import json
import math
import re
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from bina import config

TILE = 256
R_EARTH = 6378137.0
MAX_RASTER_KM2 = 3.0              # orthophoto découpée : ~130 Mo/km² à 15 cm
EXPORT_TTL_S = 24 * 3600
SHP_NAMES = {"building_id": "bat_id"}
_JOB_RE = re.compile(r"^[\w.\-]+$")
_local = threading.local()
_EMPTY: bytes | None = None


def job_sources(job: str) -> dict:
    """Orthophoto et GPKG d'emprises d'un job terminé."""
    if not _JOB_RE.match(job):
        raise ValueError(f"job invalide : {job!r}")
    d = config.JOBS_DIR / job
    out: dict = {"job": job, "dir": d, "ortho": None, "seg": None}
    try:
        out["ortho"] = json.loads((d / "params.json").read_text())["path"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        p = json.loads((d / "progress.json").read_text())
    except (OSError, ValueError):
        p = {}
    if p.get("status") == "done" and p.get("output") and Path(p["output"]).is_file():
        out["seg"] = p["output"]
    return out


# ── tuiles ────────────────────────────────────────────────────────

def _open(path: str, level: int | None):
    """Datasets rasterio par thread (non partageables entre threads)."""
    import rasterio
    cache = getattr(_local, "ds", None)
    if cache is None:
        cache = _local.ds = {}
    key = (path, level)
    if key not in cache:
        cache[key] = rasterio.open(path, overview_level=level) if level is not None else rasterio.open(path)
    return cache[key]


def _webp(rgba: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "WEBP", quality=82, method=2)
    return buf.getvalue()


def _empty() -> bytes:
    global _EMPTY
    if _EMPTY is None:
        _EMPTY = _webp(np.zeros((TILE, TILE, 4), np.uint8))
    return _EMPTY


def _tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    size = 2 * math.pi * R_EARTH / 2 ** z
    minx = -math.pi * R_EARTH + x * size
    maxy = math.pi * R_EARTH - y * size
    return minx, maxy - size, minx + size, maxy


def _to_uint8(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return a
    v = a[a > 0]
    lo, hi = (np.percentile(v, [2, 98]) if v.size > 100 else (0, 1))
    hi = hi if hi > lo else lo + 1
    return (np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def render_tile(path: str, z: int, x: int, y: int) -> bytes | None:
    """Tuile RGBA 256 px ; None hors de l'image ; b"" si zoom trop faible sans aperçu."""
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds as win_bounds

    base = _open(path, None)
    tb = _tile_bounds(z, x, y)
    sb = transform_bounds("EPSG:3857", base.crs, *tb, densify_pts=8)
    B = base.bounds
    if sb[0] >= B.right or sb[2] <= B.left or sb[1] >= B.top or sb[3] <= B.bottom:
        return None
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / 2 ** z))))
    ground = (tb[2] - tb[0]) / TILE * math.cos(math.radians(lat))
    ratio = ground / base.res[0]
    level, f = None, 1
    for i, fac in enumerate(base.overviews(1)):
        if fac <= ratio:
            level, f = i, fac
    if ratio / f > 8:               # pas d'aperçu assez grossier : lecture trop lourde
        return b""
    ds = _open(path, level)
    pad = 2 * ds.res[0]
    w = win_bounds(sb[0] - pad, sb[1] - pad, sb[2] + pad, sb[3] + pad, ds.transform)
    w = w.round_offsets().round_lengths().intersection(Window(0, 0, ds.width, ds.height))
    if w.width < 1 or w.height < 1:
        return None
    bands = [1, 2, 3] if ds.count >= 3 else [1, 1, 1]
    src = _to_uint8(ds.read(bands, window=w))
    dst = np.zeros((3, TILE, TILE), np.uint8)
    reproject(src, dst, src_transform=ds.window_transform(w), src_crs=ds.crs,
              dst_transform=from_bounds(*tb, TILE, TILE), dst_crs="EPSG:3857",
              src_nodata=0, dst_nodata=0, resampling=Resampling.bilinear)
    rgba = np.zeros((TILE, TILE, 4), np.uint8)
    rgba[..., :3] = dst.transpose(1, 2, 0)
    rgba[..., 3] = np.where(dst.max(0) > 0, 255, 0)
    if not rgba[..., 3].any():
        return None
    return _webp(rgba)


def tiles(request: Request) -> Response:
    job = request.path_params["job"]
    z, x, y = (int(request.path_params[k]) for k in ("z", "x", "y"))
    try:
        path = job_sources(job).get("ortho")
    except ValueError:
        return Response(status_code=400)
    if not path or not Path(path).is_file() or not 0 <= z <= 24:
        return Response(status_code=404)
    hdr = {"Cache-Control": "public, max-age=86400"}
    cache = config.TILE_CACHE / job / str(z) / str(x) / f"{y}.webp"
    if cache.is_file() and cache.stat().st_mtime >= Path(path).stat().st_mtime:
        return Response(cache.read_bytes() or _empty(), media_type="image/webp", headers=hdr)
    data = render_tile(path, z, x, y)
    if data == b"":
        return Response(_empty(), media_type="image/webp", headers={"Cache-Control": "no-store"})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(data or b"")  # fichier vide = tuile transparente
    return Response(data or _empty(), media_type="image/webp", headers=hdr)


# ── extraction ────────────────────────────────────────────────────

def _cleanup() -> None:
    if not config.EXPORT_DIR.is_dir():
        return
    now = time.time()
    for d in config.EXPORT_DIR.iterdir():
        if d.is_dir() and now - d.stat().st_mtime > EXPORT_TTL_S:
            shutil.rmtree(d, ignore_errors=True)


def extract(body: dict) -> dict:
    """Emprises du polygone (lon/lat) → zip GPKG / GeoJSON / Shapefile (+ orthophoto)."""
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask as rio_mask
    from shapely.geometry import Polygon, mapping
    from shapely.validation import make_valid

    job = str(body.get("job", ""))
    fmt, mode = body.get("fmt", "gpkg"), body.get("mode", "intersect")
    if fmt not in ("gpkg", "geojson", "shp") or mode not in ("intersect", "clip"):
        raise ValueError("paramètres invalides")
    src = job_sources(job)
    gpkg = src.get("seg")
    if not gpkg:
        raise ValueError("résultat introuvable pour ce job (traitement non terminé ?)")
    ring = body.get("polygon") or []
    if not 3 <= len(ring) <= 5000:
        raise ValueError("polygone invalide (3 à 5000 sommets)")
    poly_ll = make_valid(Polygon([(float(a), float(b)) for a, b in ring]))
    if poly_ll.is_empty or poly_ll.area == 0:
        raise ValueError("polygone vide")

    crs = gpd.read_file(gpkg, rows=1).crs
    zone = gpd.GeoDataFrame(geometry=[poly_ll], crs="EPSG:4326").to_crs(crs)
    poly = zone.geometry.iloc[0]
    area_km2 = poly.area / 1e6
    gdf = gpd.read_file(gpkg, bbox=tuple(poly.bounds))
    gdf = gdf[gdf.geometry.intersects(poly)]
    if mode == "clip":
        gdf = gpd.clip(gdf, poly)
        gdf = gdf[~gdf.geometry.is_empty & gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
        gdf["area_m2"] = gdf.geometry.area.round(2)
    gdf = gdf.reset_index(drop=True)
    stats = {"n": int(len(gdf)), "area_km2": round(area_km2, 4),
             "built_m2": round(float(gdf.geometry.area.sum()), 1)}
    stats["built_pct"] = round(100 * stats["built_m2"] / max(poly.area, 1e-9), 2)

    _cleanup()
    token = uuid.uuid4().hex[:16]
    stem = Path(gpkg).stem.replace("_batiments", "")
    name = f"BINA_{stem}_emprises_{time.strftime('%Y%m%d_%H%M%S')}"
    work = config.EXPORT_DIR / token / name
    work.mkdir(parents=True)
    zone["surface_m2"] = round(poly.area, 1)
    zone["n_batiments"] = stats["n"]
    files: list[str] = []
    if fmt == "gpkg":
        f = work / f"{name}.gpkg"
        if len(gdf):
            gdf.to_file(f, layer="batiments", driver="GPKG")
        zone.to_file(f, layer="emprise", driver="GPKG")
        files.append(f.name)
    elif fmt == "geojson":
        if len(gdf):
            gdf.to_crs(4326).to_file(work / "batiments.geojson", driver="GeoJSON")
            files.append("batiments.geojson")
        zone.to_crs(4326).to_file(work / "emprise.geojson", driver="GeoJSON")
        files.append("emprise.geojson")
    else:
        if len(gdf):
            gdf.rename(columns=SHP_NAMES).to_file(work / "batiments.shp", encoding="UTF-8")
            files.append("batiments.shp")
        zone.rename(columns={"n_batiments": "n_bat"}).to_file(work / "emprise.shp", encoding="UTF-8")
        files.append("emprise.shp")

    warnings = []
    if body.get("raster") and src.get("ortho"):
        if area_km2 > MAX_RASTER_KM2:
            warnings.append(f"Orthophoto non incluse : zone de {area_km2:.2f} km² > "
                            f"{MAX_RASTER_KM2:.0f} km² autorisés.")
        else:
            with rasterio.open(src["ortho"]) as ds:
                nod = ds.nodata if ds.nodata is not None else 0
                arr, tf = rio_mask(ds, [mapping(poly)], crop=True, all_touched=True, nodata=nod)
                prof = {"driver": "GTiff", "width": arr.shape[2], "height": arr.shape[1],
                        "count": arr.shape[0], "dtype": arr.dtype, "crs": ds.crs, "transform": tf,
                        "nodata": nod, "tiled": True, "blockxsize": 256, "blockysize": 256,
                        "compress": "deflate", "predictor": 2, "BIGTIFF": "IF_SAFER"}
            with rasterio.open(work / "orthophoto.tif", "w", **prof) as out:
                out.write(arr)
            files.append("orthophoto.tif")

    readme = [
        "BINA Footprint — extraction des emprises de bâtiments (CRTS)",
        f"Extraction du {time.strftime('%d/%m/%Y %H:%M')}",
        f"Source : {gpkg}",
        "Modèles : BINA-Detect (YOLO11 fine-tuné) → BINA-Seg (SAM 3 fine-tuné)",
        f"Géométrie : {'bâtiments entiers touchant la zone' if mode == 'intersect' else 'bâtiments découpés à la limite de la zone'}",
        f"Système de coordonnées : {crs.name if fmt != 'geojson' else 'WGS 84 (EPSG:4326) pour les GeoJSON'}",
        f"Zone : {area_km2:.3f} km² · {stats['n']} bâtiment(s) · bâti {stats['built_pct']:.1f} %",
        "",
        "QGIS : glisser-déposer les fichiers (ou le zip) dans la fenêtre de QGIS.",
    ]
    if fmt == "shp":
        readme.append("Shapefile : noms de champs raccourcis (building_id → bat_id).")
    readme += [""] + warnings
    (work / "LISEZMOI.txt").write_text("\n".join(readme), encoding="utf-8")
    (work / "stats.json").write_text(json.dumps(stats, indent=1))

    zpath = config.EXPORT_DIR / token / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(work.iterdir()):
            zf.write(f, f"{name}/{f.name}")
    shutil.rmtree(work, ignore_errors=True)
    return {"ok": True, "stats": stats, "files": files, "warnings": warnings,
            "url": f"/download/{token}", "name": zpath.name,
            "size_mb": round(zpath.stat().st_size / 1024 ** 2, 2)}


async def extract_route(request: Request) -> JSONResponse:
    from starlette.concurrency import run_in_threadpool
    try:
        body = await request.json()
        return JSONResponse(await run_in_threadpool(extract, body))
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=500)


def download(request: Request) -> Response:
    token = request.path_params["token"]
    if not token.isalnum():
        return Response(status_code=400)
    zips = list((config.EXPORT_DIR / token).glob("*.zip"))
    if not zips:
        return Response("Export expiré ou introuvable.", status_code=404)
    return FileResponse(zips[0], filename=zips[0].name, media_type="application/zip")


def health(request: Request) -> JSONResponse:
    return JSONResponse({"ok": True})


app = Starlette(
    routes=[
        Route("/health", health),
        Route("/tiles/{job}/{z:int}/{x:int}/{y:int}.webp", tiles),
        Route("/extract", extract_route, methods=["POST"]),
        Route("/download/{token}", download),
    ],
    middleware=[Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                           allow_headers=["*"])],
)
