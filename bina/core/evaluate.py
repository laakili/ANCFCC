"""Évaluation d'une extraction face à une référence vectorielle (vérité-terrain).

Pour tester le modèle sur les images de l'organisme : on fournit la couche de
bâtiments de référence (GPKG / Shapefile / GeoJSON) qui couvre l'image, et on
obtient les métriques pixel (IoU, précision, rappel) et objet (F1 à IoU 0,5,
qualité panoptique, comptage).
"""
from __future__ import annotations

import numpy as np

from .instances import instance_metrics, rasterize_polygons


def pixel_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred > 0, gt > 0
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    eps = 1e-8
    prec, rec = tp / (tp + fp + eps), tp / (tp + fn + eps)
    return {"IoU": tp / (tp + fp + fn + eps), "Dice": 2 * tp / (2 * tp + fp + fn + eps),
            "Precision": prec, "Recall": rec, "F1": 2 * prec * rec / (prec + rec + eps)}


def reference_instances(ref_gdf, transform, shape_hw, crs) -> tuple[np.ndarray, int]:
    """Référence reprojetée dans le CRS de l'image puis rasterisée (1 id par bâtiment)."""
    from shapely.geometry import box
    from rasterio.transform import array_bounds

    if ref_gdf.crs is not None and crs:
        ref_gdf = ref_gdf.to_crs(crs)
    h, w = shape_hw
    west, south, east, north = array_bounds(h, w, transform)
    ref_gdf = ref_gdf[ref_gdf.geometry.intersects(box(west, south, east, north))]
    return rasterize_polygons(ref_gdf.reset_index(drop=True), transform, shape_hw), len(ref_gdf)


def evaluate(pred_inst: np.ndarray, gt_inst: np.ndarray, iou_thr: float = 0.5) -> dict:
    """Métriques pixel + objet. Clés en français pour l'affichage."""
    px = pixel_metrics(pred_inst, gt_inst)
    im = instance_metrics(gt_inst, pred_inst, iou_thr=iou_thr)
    return {
        "Bâtiments référence": im["n_GT"],
        "Bâtiments détectés": im["n_pred"],
        "Correctement détectés (TP)": im["TP"],
        "Fausses détections (FP)": im["FP"],
        "Oubliés (FN)": im["FN"],
        f"Précision objet @IoU{iou_thr}": im["Precision"],
        f"Rappel objet @IoU{iou_thr}": im["Recall"],
        f"F1 objet @IoU{iou_thr}": im["F1"],
        "Qualité panoptique (PQ)": im["PQ"],
        "IoU moyen des appariés": im["mean_IoU"],
        "IoU pixel": px["IoU"],
        "Précision pixel": px["Precision"],
        "Rappel pixel": px["Recall"],
        "F1 pixel": px["F1"],
    }
