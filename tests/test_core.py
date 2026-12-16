"""Tests sans GPU ni modèles : vectorisation, évaluation, blocs, scène de carte, export.

    $BINA_APP_PYTHON -m pytest tests/        (ou : python tests/test_core.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from affine import Affine  # noqa: E402

TF = Affine(0.15, 0, 300000.0, 0, -0.15, 330000.0)   # 15 cm, Lambert Nord Maroc
CRS = "EPSG:26191"


def _two_buildings() -> np.ndarray:
    inst = np.zeros((256, 256), np.int32)
    inst[30:90, 40:120] = 1
    inst[150:220, 100:200] = 2
    return inst


def test_polygons_rectilinear():
    from bina.core.instances import instances_to_polygons
    gdf = instances_to_polygons(_two_buildings(), TF, CRS, min_area_px=50)
    assert len(gdf) == 2
    # 60×80 px à 15 cm = 108 m²
    assert abs(sorted(gdf.area_m2)[0] - 108.0) < 5


def test_evaluate_perfect_and_empty():
    from bina.core.evaluate import evaluate
    inst = _two_buildings()
    m = evaluate(inst, inst)
    assert m["F1 objet @IoU0.5"] > 0.99 and m["IoU pixel"] > 0.99
    m = evaluate(np.zeros_like(inst), inst)
    assert m["Oubliés (FN)"] == 2 and m["F1 objet @IoU0.5"] == 0


def test_reference_rasterized_in_image_frame():
    from bina.core.evaluate import reference_instances
    from bina.core.instances import instances_to_polygons
    gdf = instances_to_polygons(_two_buildings(), TF, CRS, min_area_px=50)
    gt, n = reference_instances(gdf, TF, (256, 256), CRS)
    assert n == 2 and gt.max() == 2


def test_block_grid_covers_roi():
    from bina.core.large_raster import Roi, block_grid
    grid = block_grid(10000, 6000, 2048, Roi(0.1, 0.5, 0.2, 0.9))
    c0, r0, c1, r1 = Roi(0.1, 0.5, 0.2, 0.9).to_pixels(10000, 6000)
    assert min(c for c, _, _, _ in grid) <= c0 and max(c + w for c, _, w, _ in grid) >= c1
    assert min(r for _, r, _, _ in grid) <= r0 and max(r + h for _, r, _, h in grid) >= r1


def test_stitch_merges_duplicates():
    import geopandas as gpd
    from shapely.geometry import box
    from bina.core.pipeline import _stitch_polygons
    gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(1, 1, 10, 10), box(30, 30, 40, 40)], crs=CRS)
    assert len(_stitch_polygons(gdf, CRS)) == 2


def test_scene_and_export(tmp_path, monkeypatch):
    from bina.core import export
    from bina.core.instances import instances_to_polygons
    from bina.web import scene
    gdf = instances_to_polygons(_two_buildings(), TF, CRS, min_area_px=50)
    gdf["building_id"] = range(1, len(gdf) + 1)
    src = tmp_path / "t_batiments.gpkg"
    gdf.to_file(src, driver="GPKG")
    monkeypatch.setattr(scene, "STATIC_MAPS", tmp_path / "maps")
    info = scene.export_scene("t", src)
    assert info["n_buildings"] == 2 and (tmp_path / "maps" / "t" / "scene.bin").stat().st_size == info["bytes"]
    for fmt in ("gpkg", "shp", "geojson"):
        data, name = export.zip_result(gdf, "t", fmt)
        assert name.endswith(".zip") and len(data) > 200


if __name__ == "__main__":
    import tempfile

    import pytest
    raise SystemExit(pytest.main([__file__, "-q", f"--basetemp={tempfile.mkdtemp()}"]))
