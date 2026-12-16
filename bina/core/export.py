"""Exports SIG d'un résultat (zip en mémoire pour le téléchargement navigateur)."""
from __future__ import annotations

import io
import tempfile
import time
import zipfile
from pathlib import Path

FORMATS = {
    "GeoPackage (.gpkg)": "gpkg",
    "Shapefile (.shp)": "shp",
    "GeoJSON (WGS 84)": "geojson",
}
SHP_NAMES = {"building_id": "bat_id"}


def read_reference(name: str, data: bytes):
    """Couche de référence importée (GPKG, GeoJSON, ou Shapefile zippé) → GeoDataFrame."""
    import geopandas as gpd

    suffix = Path(name).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / Path(name).name
        p.write_bytes(data)
        if suffix == ".zip":
            with zipfile.ZipFile(p) as zf:
                zf.extractall(tmp)
            shps = sorted(Path(tmp).rglob("*.shp")) + sorted(Path(tmp).rglob("*.gpkg"))
            if not shps:
                raise ValueError("Le zip ne contient ni .shp ni .gpkg")
            p = shps[0]
        gdf = gpd.read_file(p)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    return gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)


def zip_result(gdf, stem: str, fmt: str, extra: dict[str, str] | None = None) -> tuple[bytes, str]:
    """GeoDataFrame → (octets du zip, nom du fichier)."""
    name = f"BINA_{stem}_emprises_{time.strftime('%Y%m%d_%H%M%S')}"
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        out = gdf.copy()
        if fmt == "gpkg":
            out.to_file(d / f"{name}.gpkg", layer="batiments", driver="GPKG")
        elif fmt == "geojson":
            (out.to_crs(4326) if out.crs is not None else out).to_file(d / "batiments.geojson", driver="GeoJSON")
        else:
            out.rename(columns=SHP_NAMES).to_file(d / "batiments.shp", encoding="UTF-8")
        for fname, text in (extra or {}).items():
            (d / fname).write_text(text, encoding="utf-8")
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(d.iterdir()):
                zf.write(f, f"{name}/{f.name}")
    return buf.getvalue(), f"{name}.zip"


def readme(source: str, n: int, crs_name: str, fmt: str, params: dict) -> str:
    lines = [
        "BINA Footprint — extraction des emprises de bâtiments (CRTS)",
        f"Extraction du {time.strftime('%d/%m/%Y %H:%M')}",
        f"Image source : {source}",
        "Modèles : BINA-Detect (YOLO11 fine-tuné) → BINA-Seg (SAM 3 fine-tuné)",
        "Paramètres : " + ", ".join(f"{k}={v}" for k, v in params.items()),
        f"Bâtiments : {n}",
        f"Système de coordonnées : {crs_name if fmt != 'geojson' else 'WGS 84 (EPSG:4326)'}",
        "",
        "QGIS : glisser-déposer les fichiers (ou le zip) dans la fenêtre de QGIS.",
    ]
    if fmt == "shp":
        lines.append("Shapefile : noms de champs raccourcis (building_id → bat_id).")
    return "\n".join(lines)
