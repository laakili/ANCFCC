"""Fonds de carte des vues pydeck (mêmes choix que la carte plein écran)."""
from __future__ import annotations

import json
import math
import re

from bina import config

MAP_STYLE_LIGHT = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"


def _raster_style(tiles: list[str], attribution: str, extra: list[str] | None = None) -> dict:
    """Style MapLibre minimal autour de tuiles raster (imagerie, OSM)."""
    sources = {"r": {"type": "raster", "tiles": tiles, "tileSize": 256, "maxzoom": 19,
                     "attribution": attribution}}
    layers = [{"id": "r", "type": "raster", "source": "r"}]
    for k, url in enumerate(extra or []):
        sources[f"x{k}"] = {"type": "raster", "tiles": [url], "tileSize": 256, "maxzoom": 19}
        layers.append({"id": f"x{k}", "type": "raster", "source": f"x{k}"})
    return {"version": 8, "sources": sources, "layers": layers}


_ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/"
_ESRI_ATTR = "Imagerie © Esri, Maxar, Earthstar Geographics"
BASEMAPS: dict[str, str | dict] = {
    "Plan clair": MAP_STYLE_LIGHT,
    "Plan détaillé (Voyager)": "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json",
    "Plan sombre": "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    "Satellite (Esri)": _raster_style([_ESRI + "World_Imagery/MapServer/tile/{z}/{y}/{x}"], _ESRI_ATTR),
    "Satellite + noms (Esri)": _raster_style(
        [_ESRI + "World_Imagery/MapServer/tile/{z}/{y}/{x}"], _ESRI_ATTR,
        extra=[_ESRI + "Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"]),
    "OpenStreetMap": _raster_style(["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
                                   "© contributeurs OpenStreetMap"),
    "Aucun": {"version": 8, "sources": {},
              "layers": [{"id": "bg", "type": "background", "paint": {"background-color": "#eef2f7"}}]},
}
_BASEMAP_DIR = config.ROOT / "static" / "basemaps"


def basemap_url(name: str) -> str:
    """URL du style : st.pydeck_chart n'accepte qu'une chaîne, les styles raster
    sont donc écrits en JSON sous static/ et servis par Streamlit."""
    style = BASEMAPS.get(name, MAP_STYLE_LIGHT)
    if isinstance(style, str):
        return style
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    path = _BASEMAP_DIR / f"{slug}.json"
    text = json.dumps(style)
    if not path.is_file() or path.read_text() != text:
        _BASEMAP_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return f"/app/static/basemaps/{slug}.json"


def footprint_deck(gdf, basemap: str, ref_gdf=None):
    """Carte 2D pydeck des emprises (orange) et de la référence éventuelle (cyan)."""
    import pydeck as pdk

    g = gdf.to_crs(4326)
    layers = []
    if ref_gdf is not None and len(ref_gdf):
        r = ref_gdf.to_crs(4326)
        layers.append(pdk.Layer(
            "GeoJsonLayer", json.loads(r[["geometry"]].to_json()), stroked=True, filled=False,
            get_line_color=[6, 182, 212, 255], line_width_min_pixels=2, pickable=False))
    layers.append(pdk.Layer(
        "GeoJsonLayer", json.loads(g[["geometry", "building_id", "area_m2"]].to_json()),
        stroked=True, filled=True, get_fill_color=[249, 115, 22, 90],
        get_line_color=[234, 88, 12, 255], line_width_min_pixels=1, pickable=True,
        auto_highlight=True))
    minx, miny, maxx, maxy = g.total_bounds
    span = max(maxx - minx, (maxy - miny) * 1.2, 1e-4)
    zoom = max(1, min(20, math.log2(360 / span) - 0.3))
    view = pdk.ViewState(longitude=(minx + maxx) / 2, latitude=(miny + maxy) / 2, zoom=zoom)
    return pdk.Deck(layers=layers, initial_view_state=view, map_style=basemap_url(basemap),
                    tooltip={"html": "Bâtiment {building_id}<br>Surface {area_m2} m²"})
