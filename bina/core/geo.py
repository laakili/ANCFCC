"""
Geospatial utilities: read GeoTIFFs, tile, mosaic, vectorize.
Handles 4-band uint16 satellite imagery (Bands 1-4, range ~1-4000).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rasterio
import rasterio.features
from rasterio.crs import CRS
from scipy.ndimage import gaussian_filter
from shapely.geometry import shape
import geopandas as gpd


# ── Image loading ─────────────────────────────────────────────

def load_geotiff(
    path: str | Path,
    display_mode: str = "rgb",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Load a GeoTIFF and return:
        rgb_inference : (H, W, 3) uint8 for models (no destructive stretch on WHU)
        rgb_display   : (H, W, 3) uint8 for UI (percentile stretch on uint16 / 4-band)
        meta          : dict with CRS, transform, bounds, shape, n_bands, dtype
    """
    with rasterio.open(path) as src:
        data = src.read()                          # (bands, H, W)
        meta = {
            "path":      str(path),
            "crs":       str(src.crs),
            "transform": src.transform,
            "bounds":    src.bounds,
            "width":     src.width,
            "height":    src.height,
            "n_bands":   src.count,
            "dtype":     str(src.dtypes[0]),
            "stem":      Path(path).stem,
        }

    rgb_inference, profile = _to_rgb_uint8(data)
    rgb_display = _to_rgb_uint8_display(data, mode=display_mode)
    meta["rgb_profile"] = profile
    meta["display_mode"] = display_mode
    meta["whu_compatible"] = profile == "whu_uint8"
    return rgb_inference, rgb_display, meta


def _to_rgb_uint8(data: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Convert raster bands → RGB uint8 for **model inference** (not display).

    WHU / giswqs / UAGLNet models were trained on:
      - 512×512 RGB uint8 aerial tiles
      - ImageNet-style normalization (no per-image percentile stretch)

    Profiles returned:
      - whu_uint8        : already uint8 RGB — used as-is (WHU tiles)
      - uint16_stretched : 12/16-bit → uint8 via percentile stretch (satellite 4-band)
      - float_scaled     : float / unusual range
    """
    n_bands = data.shape[0]
    if n_bands >= 3:
        bands = [data[0], data[1], data[2]]
    elif n_bands == 2:
        bands = [data[0], data[1], data[0]]
    else:
        bands = [data[0], data[0], data[0]]

    dtype = bands[0].dtype
    max_val = max(float(b.max()) for b in bands)

    # Already WHU-like uint8 RGB — do NOT re-stretch (breaks trained models)
    if dtype == np.uint8 and max_val <= 255:
        rgb = np.stack([np.clip(b, 0, 255).astype(np.uint8) for b in bands], axis=-1)
        return rgb, "whu_uint8"

    # 12/16-bit satellite: linear /4095 leaves images too dark (~20/255 mean).
    # Percentile stretch matches what the eye sees and what DL needs.
    if max_val > 255:
        rgb = np.stack([_stretch_band_uint8(b) for b in bands], axis=-1)
        return rgb, "uint16_stretched"

    # Float or unusual range — gentle min-max per channel
    channels = []
    for b in bands:
        b = b.astype(np.float32)
        lo, hi = float(b.min()), float(b.max())
        if hi > lo:
            b = (b - lo) / (hi - lo) * 255.0
        channels.append(np.clip(b, 0, 255).astype(np.uint8))
    return np.stack(channels, axis=-1), "float_scaled"


def _select_display_bands(data: np.ndarray, mode: str = "rgb") -> list[np.ndarray]:
    """
    Pick 3 bands for visualization.

    Modes:
      - rgb : bands 1,2,3 (R,G,B) — standard for 3- or 4-band stacks
      - cir : color infrared — R=NIR (band 4), G=band 1, B=band 2
    """
    n = data.shape[0]
    if mode == "cir" and n >= 4:
        return [data[3], data[0], data[1]]
    if n >= 3:
        return [data[0], data[1], data[2]]
    if n == 2:
        return [data[0], data[1], data[0]]
    return [data[0], data[0], data[0]]


def _stretch_band_uint8(band: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    """Per-band percentile stretch → uint8 (handles uint16 4-band satellite)."""
    b = band.astype(np.float32)
    valid = b[b > 0]
    if valid.size > 100:
        lo, hi = np.percentile(valid, [p_lo, p_hi])
    else:
        lo, hi = float(b.min()), float(b.max())
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((b - lo) / (hi - lo), 0.0, 1.0)
    # Mild gamma lifts dark urban imagery after stretch
    out = np.power(out, 0.92)
    return (out * 255.0).astype(np.uint8)


def _to_rgb_uint8_display(data: np.ndarray, mode: str = "rgb") -> np.ndarray:
    """RGB pour l'UI (galerie, overlays, aperçus).

    Tuiles déjà uint8 propres (dataset_bati_vector, WHU) : utilisées telles
    quelles — un étirement percentile les ternit inutilement (contraste déjà
    correct). Seul le satellite brut 12/16-bit (uint16, valeurs > 255) a
    besoin d'un étirement percentile pour devenir visible.
    """
    bands = _select_display_bands(data, mode=mode)
    max_val = max(float(b.max()) for b in bands)
    if bands[0].dtype == np.uint8 and max_val <= 255:
        return np.stack([np.clip(b, 0, 255).astype(np.uint8) for b in bands], axis=-1)
    channels = [_stretch_band_uint8(b) for b in bands]
    return np.stack(channels, axis=-1)


def get_thumbnail(
    path: str | Path,
    size: int = 200,
    display_mode: str = "rgb",
) -> np.ndarray:
    """Return a small RGB thumbnail (size x size) for gallery display."""
    with rasterio.open(path) as src:
        data = src.read()
    rgb = _to_rgb_uint8_display(data, mode=display_mode)
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def load_label_mask(path: str | Path) -> np.ndarray:
    """Load binary ground-truth mask (H, W) uint8 with values 0/1."""
    with rasterio.open(path) as src:
        band = src.read(1)
    return (band > 0).astype(np.uint8)


# ── Tiling ────────────────────────────────────────────────────

def tile_for_inference(
    data: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """
    Slice (H, W, 3) uint8 image into overlapping tiles.
    Returns tiles list and (row, col) positions.
    """
    H, W = data.shape[:2]
    stride = tile_size - overlap
    rows = list(range(0, max(H - tile_size, 0) + 1, stride))
    cols = list(range(0, max(W - tile_size, 0) + 1, stride))
    if not rows or rows[-1] + tile_size < H:
        rows.append(max(0, H - tile_size))
    if not cols or cols[-1] + tile_size < W:
        cols.append(max(0, W - tile_size))
    rows = sorted(set(rows))
    cols = sorted(set(cols))

    tiles, positions = [], []
    for r in rows:
        for c in cols:
            rh = min(tile_size, H - r)
            cw = min(tile_size, W - c)
            tile = data[r:r+rh, c:c+cw]
            # Pad edge tiles with reflect (zeros confuse building models)
            if rh < tile_size or cw < tile_size:
                tile = cv2.copyMakeBorder(
                    tile, 0, tile_size - rh, 0, tile_size - cw,
                    borderType=cv2.BORDER_REFLECT_101,
                )
            tiles.append(tile.astype(np.uint8))
            positions.append((r, c))

    return tiles, positions


# ── Mosaic assembly ───────────────────────────────────────────

def assemble_mosaic(
    prob_tiles: list[np.ndarray],
    positions: list[tuple[int, int]],
    image_shape: tuple[int, int],
    tile_size: int,
) -> np.ndarray:
    """
    Blend overlapping probability tiles with Gaussian kernel weighting.
    Returns (H, W) float32 probability map in [0,1].
    """
    H, W = image_shape
    prob_sum   = np.zeros((H, W), dtype=np.float32)
    weight_sum = np.zeros((H, W), dtype=np.float32)

    x = np.linspace(-1, 1, tile_size)
    kernel_1d = np.exp(-2 * x ** 2).astype(np.float32)
    kernel    = np.outer(kernel_1d, kernel_1d)

    for prob, (r, c) in zip(prob_tiles, positions):
        prob = np.asarray(prob, dtype=np.float32)
        while prob.ndim > 2:
            prob = np.squeeze(prob, axis=0)
        rh = min(tile_size, H - r)
        cw = min(tile_size, W - c)
        prob_sum  [r:r+rh, c:c+cw] += prob[:rh, :cw] * kernel[:rh, :cw]
        weight_sum[r:r+rh, c:c+cw] += kernel[:rh, :cw]

    return prob_sum / np.maximum(weight_sum, 1e-8)


# ── Post-processing ───────────────────────────────────────────

def clean_mask(mask: np.ndarray, min_area: int = 50) -> np.ndarray:
    """Remove small blobs and fill holes in a binary mask."""
    mask_u8 = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN,  k, iterations=1)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    clean = np.zeros_like(mask_u8)
    for lbl in range(1, n):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == lbl] = 1
    return clean


# ── Vectorisation ─────────────────────────────────────────────

def safe_crs(crs_value) -> str:
    """Always return a valid CRS string for GeoPandas."""
    if crs_value is None:
        return "EPSG:4326"
    try:
        if hasattr(crs_value, "to_string"):
            s = crs_value.to_string()
        else:
            s = str(crs_value).strip()
    except Exception:
        s = ""
    if not s or s.lower() in ("none", "null", "unknown", "epsg:none", "none:none"):
        return "EPSG:4326"
    try:
        from pyproj import CRS
        CRS.from_user_input(s)
        return s
    except Exception:
        return "EPSG:4326"


def vectorize_mask(
    mask: np.ndarray,
    transform,
    crs_str: str,
    min_area_m2: float = 10.0,
    simplify_tol: float = 0.5,
    regularize: bool = True,
) -> gpd.GeoDataFrame:
    """Masque binaire → GeoDataFrame (régularisation géométrique optionnelle)."""
    from scipy import ndimage

    from bina.core.instances import instances_to_polygons

    mask_u8 = (mask > 0).astype(np.uint8)
    inst, _ = ndimage.label(mask_u8)
    crs = safe_crs(crs_str)
    if inst.max() == 0:
        return gpd.GeoDataFrame(columns=["geometry", "area_m2", "building_id"], crs=crs)
    gdf = instances_to_polygons(
        inst.astype(np.int32), transform, crs_str,
        simplify_tol=simplify_tol, min_area_px=1, regularize=regularize,
    )
    if min_area_m2 > 0 and len(gdf) and gdf.crs:
        gdf = gdf[gdf["area_m2"] >= min_area_m2].copy()
        gdf["building_id"] = range(1, len(gdf) + 1)
    return gdf


def export_geojson(gdf: gpd.GeoDataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = gdf.to_crs("EPSG:4326") if gdf.crs and str(gdf.crs) != "EPSG:4326" else gdf
    out.to_file(path, driver="GeoJSON")


def export_shapefile(gdf: gpd.GeoDataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="ESRI Shapefile")


def export_gpkg(gdf: gpd.GeoDataFrame, path: str | Path, layer: str = "buildings") -> None:
    """GeoPackage (.gpkg) — CRS d'origine conservé."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GPKG", layer=layer)
