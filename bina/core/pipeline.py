"""Chaîne BINA-Detect → BINA-Seg : image → un polygone par bâtiment.

1. BINA-Detect (YOLO11-seg fine-tuné) détecte les bâtiments (boîtes) ;
2. un point intérieur est calculé pour chaque boîte (multiprompt boîte + point,
   d'après Seo & Kim 2025) ;
3. BINA-Seg (SAM 3 fine-tuné, micro-service HTTP) segmente chaque bâtiment ;
4. les masques sont vectorisés et régularisés (angles droits, orientation par îlot) ;
5. grandes images : tuiles 512 px avec recouvrement puis fusion des bâtiments coupés.

Repris du pipeline de recherche CRTS (approche
``yolo_sam3``) sans changement de comportement.
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request

import numpy as np

from bina import config
from . import multiprompt as MP
from .detector import YOLODetector
from .geo import safe_crs
from .instances import instances_to_polygons


# ── Client du micro-service BINA-Seg (SAM 3) ──────────────────────
def sam3_health(url: str | None = None, timeout: float = 5) -> dict:
    """État du service (ready=False s'il est injoignable)."""
    url = (url or config.SAM3_URL).rstrip("/")
    try:
        with urllib.request.urlopen(url + "/health", timeout=timeout) as r:
            out = json.loads(r.read())
            out["url"] = url
            return out
    except Exception as e:  # noqa: BLE001
        return {"ready": False, "error": str(e), "url": url}


def sam3_instances(rgb, prompt="building", boxes_xyxy=None, points_xy=None,
                   conf=0.0, url=None, timeout=600, sep="per_box"):
    """POST /predict_instances → (carte d'instances int32 HxW, méta par bâtiment)."""
    from PIL import Image
    url = (url or config.SAM3_URL).rstrip("/")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    payload = {"image": base64.b64encode(buf.getvalue()).decode(), "prompt": prompt,
               "conf": float(conf), "sep": sep}
    if boxes_xyxy:
        payload["boxes_xyxy"] = [[float(v) for v in b] for b in boxes_xyxy]
    if points_xy:
        payload["points_xy"] = [[float(p[0]), float(p[1])] if p is not None else None
                                for p in points_xy]
    req = urllib.request.Request(url + "/predict_instances", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read())
    if "label_b64" not in res:
        raise RuntimeError(f"Service BINA-Seg /predict_instances : {res.get('error')}")
    h, w = res["shape"]
    label = np.frombuffer(base64.b64decode(res["label_b64"]), dtype="<i4").reshape(h, w).astype(np.int32)
    return label, res.get("instances", [])


# ── Une tuile ─────────────────────────────────────────────────────
def _filter_min_area(label: np.ndarray, min_area_px: int) -> np.ndarray:
    if min_area_px <= 1:
        return label
    out = np.zeros_like(label)
    nid = 0
    for lab in range(1, int(label.max()) + 1):
        m = label == lab
        if m.sum() >= min_area_px:
            nid += 1
            out[m] = nid
    return out


def instances_on_tile(rgb, *, conf=0.20, yolo_iou=0.45, min_area_px=50, sam3_url=None,
                      yolo_weights=None, sep="per_box", allow_fallback=True):
    """Carte d'instances d'une tuile → (label, backend, boîtes BINA-Detect).

    Si le service BINA-Seg ne répond pas et ``allow_fallback``, les masques de
    BINA-Detect seuls sont renvoyés (backend ``yolo_segment``, moins précis).
    """
    det = YOLODetector.get(yolo_weights or config.YOLO_WEIGHTS)
    out = det.detect_instances(rgb, conf=conf, iou=yolo_iou)
    boxes = out["boxes_xyxy"]
    if not boxes:
        return np.zeros(rgb.shape[:2], np.int32), "empty", []
    points = MP.points_for_boxes(rgb, boxes)
    try:
        label, _ = sam3_instances(rgb, prompt="building", boxes_xyxy=boxes, points_xy=points,
                                  conf=0.0, url=sam3_url, sep=sep)
        backend = "sam3_service"
    except (urllib.error.URLError, OSError, RuntimeError):
        if not allow_fallback or int(out["instances"].max()) == 0:
            raise
        label, backend = out["instances"].astype(np.int32), "yolo_segment"
    return _filter_min_area(label, min_area_px), backend, boxes


# ── Fusion des bâtiments coupés entre tuiles ──────────────────────
def _stitch_polygons(gdf, crs_str, overlap_frac=0.5):
    """Fusionne les polygones qui se recouvrent fortement (doublons + coutures)."""
    import geopandas as gpd
    from shapely.ops import unary_union
    from shapely.strtree import STRtree
    from shapely.validation import make_valid

    def _valid(geom):
        if geom is None or geom.is_empty:
            return geom
        return geom if geom.is_valid else make_valid(geom)

    geoms = [_valid(g) for g in gdf.geometry]
    n = len(geoms)
    if n <= 1:
        return gdf.reset_index(drop=True)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = STRtree(geoms)
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j = int(j)
            if j <= i:
                continue
            inter = g.intersection(geoms[j]).area
            if inter > 0 and inter / min(g.area, geoms[j].area) >= overlap_frac:
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    rows = []
    for members in groups.values():
        merged = unary_union([geoms[i] for i in members])
        if merged.is_empty:
            continue
        if merged.geom_type in ("MultiPolygon", "GeometryCollection"):
            polys = [g for g in merged.geoms if g.geom_type == "Polygon" and not g.is_empty]
            if not polys:
                continue
            merged = max(polys, key=lambda p: p.area)
        rows.append({"geometry": merged, "area_m2": round(merged.area, 2)})
    return gpd.GeoDataFrame(rows, crs=crs_str).reset_index(drop=True)


def _tile_positions(H, W, tile_size, overlap):
    if H <= tile_size and W <= tile_size:
        return [(0, 0, H, W)]
    stride = max(1, tile_size - overlap)
    rows = list(range(0, max(H - tile_size, 0) + 1, stride))
    cols = list(range(0, max(W - tile_size, 0) + 1, stride))
    if not rows or rows[-1] + tile_size < H:
        rows.append(max(0, H - tile_size))
    if not cols or cols[-1] + tile_size < W:
        cols.append(max(0, W - tile_size))
    return [(r, c, min(tile_size, H - r), min(tile_size, W - c))
            for r in sorted(set(rows)) for c in sorted(set(cols))]


# ── Pipeline complet ──────────────────────────────────────────────
def run_pipeline(rgb, transform=None, crs=None, *, conf=None, yolo_iou=None, min_area_px=None,
                 tile_size=512, overlap=64, sam3_url=None, yolo_weights=None,
                 allow_fallback=True, progress_cb=None) -> dict:
    """Image RGB → {gdf, instances, n_buildings, latency_ms, backend, boxes_xyxy}.

    ``transform``/``crs`` (rasterio) géoréférencent les polygones ; sinon
    coordonnées pixel.
    """
    import geopandas as gpd
    import pandas as pd
    from affine import Affine
    from rasterio.windows import Window, transform as window_transform

    conf = config.DEFAULT_CONF if conf is None else conf
    yolo_iou = config.DEFAULT_IOU if yolo_iou is None else yolo_iou
    min_area_px = config.DEFAULT_MIN_AREA_PX if min_area_px is None else min_area_px
    H, W = rgb.shape[:2]
    transform = transform if transform is not None else Affine.identity()
    crs_str = safe_crs(crs)

    positions = _tile_positions(H, W, tile_size, overlap)
    global_inst = np.zeros((H, W), np.int32)
    parts, all_boxes, backends = [], [], set()
    t0 = time.perf_counter()
    next_id = 0
    for k, (r, c, th, tw) in enumerate(positions):
        tile = np.ascontiguousarray(rgb[r:r + th, c:c + tw])
        label, backend, boxes = instances_on_tile(
            tile, conf=conf, yolo_iou=yolo_iou, min_area_px=min_area_px, sam3_url=sam3_url,
            yolo_weights=yolo_weights, allow_fallback=allow_fallback)
        if backend != "empty":
            backends.add(backend)
        all_boxes += [[x1 + c, y1 + r, x2 + c, y2 + r] for x1, y1, x2, y2 in boxes]
        if label.max() > 0:
            m = label > 0
            global_inst[r:r + th, c:c + tw][m] = label[m] + next_id
            next_id += int(label.max())
            tile_tf = window_transform(Window(c, r, tw, th), transform)
            gdf = instances_to_polygons(label, tile_tf, crs_str, min_area_px=min_area_px)
            if len(gdf):
                parts.append(gdf)
        if progress_cb:
            progress_cb((k + 1) / len(positions))

    backend = "yolo_segment" if "yolo_segment" in backends else (backends.pop() if backends else "empty")
    if not parts:
        empty = gpd.GeoDataFrame(columns=["geometry", "building_id", "area_m2"], crs=crs_str)
        return {"gdf": empty, "instances": global_inst, "n_buildings": 0,
                "latency_ms": (time.perf_counter() - t0) * 1000, "backend": backend,
                "boxes_xyxy": all_boxes}
    merged = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=crs_str)
    if len(positions) > 1:
        merged = _stitch_polygons(merged, crs_str)
    merged = merged.reset_index(drop=True)
    merged["building_id"] = range(1, len(merged) + 1)
    merged["area_m2"] = merged.geometry.area.round(2)
    return {"gdf": merged, "instances": global_inst, "n_buildings": len(merged),
            "latency_ms": (time.perf_counter() - t0) * 1000, "backend": backend,
            "boxes_xyxy": all_boxes}
