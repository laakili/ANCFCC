"""Carte web d'un job : scène binaire des emprises pour ``static/maps/viewer.html``.

Le JSON de pydeck plafonne à quelques dizaines de milliers de bâtiments ; pour
une ville entière (centaines de milliers), les contours sont écrits en colonnes
binaires (Float32, décalages lon/lat autour d'une origine → précision
millimétrique) et dessinés par deck.gl en mode binaire.

Fichiers : ``<app>/static/maps/<job>/scene.bin`` + ``scene.json``, servis par
Streamlit (``server.enableStaticServing``) sous ``/app/static/maps/``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from bina import config

STATIC_MAPS = config.ROOT / "static" / "maps"


def scene_dir(job: str) -> Path:
    return STATIC_MAPS / job


def _rings(geoms: np.ndarray, simplify_m: float):
    """Contours extérieurs simplifiés → (coords (N,2), offsets (M+1,), index source)."""
    import shapely

    geoms = shapely.force_2d(geoms)
    if simplify_m > 0:
        geoms = shapely.simplify(geoms, simplify_m, preserve_topology=True)
    parts, src = shapely.get_parts(geoms, return_index=True)
    keep = (shapely.get_type_id(parts) == 3) & ~shapely.is_empty(parts)
    parts, src = parts[keep], src[keep]
    ext = shapely.get_exterior_ring(parts)
    coords, ring_idx = shapely.get_coordinates(ext, return_index=True)
    counts = np.bincount(ring_idx, minlength=len(ext))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    return coords, offsets, src


def _ccw(coords: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Réordonne en anti-horaire les anneaux horaires (contrat ``_windingOrder: CCW``)."""
    x, y = coords[:, 0], coords[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    cross[offsets[1:] - 1] = 0.0
    area = 0.5 * np.add.reduceat(cross, offsets[:-1]) if len(offsets) > 1 else np.zeros(0)
    out = coords.copy()
    for i in np.flatnonzero(area < 0):
        a, b = offsets[i], offsets[i + 1]
        out[a:b] = coords[a:b][::-1]
    return out


def scene_info(job: str, src: str | Path) -> dict | None:
    meta = scene_dir(job) / "scene.json"
    if not meta.is_file():
        return None
    try:
        info = json.loads(meta.read_text())
    except (OSError, ValueError):
        return None
    info["stale"] = info.get("src_mtime") != Path(src).stat().st_mtime
    return info


def export_scene(job: str, src: str | Path, *, simplify_m: float = 0.3) -> dict:
    """GPKG d'emprises → scene.bin / scene.json (positions, startIndices, ids, surfaces)."""
    import geopandas as gpd
    from pyproj import Transformer

    gdf = gpd.read_file(src)
    gdf = gdf[gdf.geometry.notna()].reset_index(drop=True)
    coords, offsets, srci = _rings(gdf.geometry.values, simplify_m)
    tr = Transformer.from_crs(gdf.crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(coords[:, 0], coords[:, 1])
    ll = _ccw(np.column_stack([lon, lat]), offsets)
    origin = [float(np.median(ll[:, 0])), float(np.median(ll[:, 1]))]
    pos = (ll - origin).astype(np.float32)
    bid = (gdf["building_id"].to_numpy(np.int64) if "building_id" in gdf.columns
           else np.arange(1, len(gdf) + 1))[srci].astype(np.uint32)
    area = (gdf["area_m2"].to_numpy(float) if "area_m2" in gdf.columns
            else gdf.geometry.area.to_numpy(float))[srci].astype(np.float32)

    out = scene_dir(job)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "scene.bin.tmp"
    with open(tmp, "wb") as f:      # ordre et types documentés dans scene.json["layout"]
        for arr in (pos, offsets[:-1].astype(np.uint32), bid, area):
            f.write(np.ascontiguousarray(arr).tobytes())
    tmp.replace(out / "scene.bin")
    info = {
        "job": job, "src": str(src), "src_mtime": Path(src).stat().st_mtime,
        "created_at": time.time(), "n_polygons": int(len(srci)), "n_buildings": int(len(gdf)),
        "built_m2": float(gdf.geometry.area.sum()), "origin": origin,
        "bbox": [float(ll[:, 0].min()), float(ll[:, 1].min()), float(ll[:, 0].max()), float(ll[:, 1].max())],
        "layout": [["positions", "float32", 2 * len(pos)], ["startIndices", "uint32", len(srci)],
                   ["ids", "uint32", len(srci)], ["area", "float32", len(srci)]],
        "bytes": (out / "scene.bin").stat().st_size,
    }
    (out / "scene.json").write_text(json.dumps(info))
    return info


def viewer_url(job: str) -> str:
    v = int((STATIC_MAPS / "viewer.html").stat().st_mtime)
    return f"/app/static/maps/viewer.html?job={job}&api={config.MAP_API_PORT}&v={v}"
