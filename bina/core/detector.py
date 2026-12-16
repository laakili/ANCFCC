"""BINA-Detect : YOLO11-seg fine-tuné (Ultralytics) → boîtes + masques d'instance.

Repris du projet CRTS (``yolo11/detect.py``) sans changement de comportement :
mêmes seuils, même NMS de masques et même nettoyage par instance.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class YOLODetection:
    xyxy: tuple[float, float, float, float]
    conf: float
    cls_id: int
    cls_name: str


def parse_results(result, names: dict[int, str]) -> list[YOLODetection]:
    out: list[YOLODetection] = []
    if result.boxes is None or len(result.boxes) == 0:
        return out
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clss):
        out.append(YOLODetection(
            xyxy=(float(x1), float(y1), float(x2), float(y2)),
            conf=float(c), cls_id=int(cid), cls_name=str(names.get(int(cid), str(cid))),
        ))
    return out


def _as_rgb_uint8(rgb: np.ndarray) -> np.ndarray:
    """Normalise l'entrée comme à l'entraînement (RGB uint8, heuristique BGR)."""
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8) if rgb.max() > 1 else (rgb * 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    if rgb.shape[2] == 3 and rgb[..., 0].mean() < rgb[..., 2].mean() * 0.9:
        rgb = rgb[:, :, ::-1]   # probable BGR
    return rgb


@lru_cache(maxsize=1)
def resolved_device() -> str:
    import os
    want = os.environ.get("BINA_YOLO_DEVICE", "auto").strip().lower()
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        cuda = False
    if want == "cpu" or not cuda:
        return "cpu"
    return "cuda"


class YOLODetector:
    """Détecteur YOLO chargé une fois par fichier de poids."""

    _lock = threading.Lock()
    _cache: dict[str, "YOLODetector"] = {}

    def __init__(self, weights: str | Path):
        from ultralytics import YOLO
        self.weights = Path(weights)
        self.model = YOLO(str(self.weights))
        self.names = self.model.names
        self.device = resolved_device()

    @classmethod
    def get(cls, weights: str | Path) -> "YOLODetector":
        key = str(Path(weights).resolve())
        with cls._lock:
            if key not in cls._cache:
                cls._cache[key] = cls(weights)
            return cls._cache[key]

    def detect_instances(self, rgb: np.ndarray, *, conf: float = 0.20,
                         iou: float = 0.45) -> dict[str, Any]:
        """Détection + masques instance (tête segment du YOLO11 fine-tuné)."""
        t0 = time.perf_counter()
        rgb = _as_rgb_uint8(rgb)
        h, w = rgb.shape[:2]
        task = getattr(self.model, "task", None) or "detect"
        if task not in ("detect", "segment"):
            task = "detect"
        results = self.model.predict(
            rgb, task=task, conf=conf, iou=iou, imgsz=max(h, w), max_det=300,
            retina_masks=True, verbose=False, device=0 if self.device == "cuda" else "cpu",
        )
        result = results[0]
        dets = parse_results(result, self.names)
        return {
            "detections": dets,
            "instances": _masks_to_instance_map(result, h, w),
            "boxes_xyxy": [list(d.xyxy) for d in dets],
            "n_detections": len(dets),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


def _mask_nms(binaries: list[np.ndarray], confs: np.ndarray, iom_thr: float = 0.60) -> list[int]:
    """NMS au niveau des masques (IoM = intersection / aire du plus petit)."""
    order = list(np.argsort(-confs))
    kept: list[int] = []
    for idx in order:
        m = binaries[idx]
        a = float(m.sum())
        if a == 0:
            continue
        duplicate = False
        for k in kept:
            inter = float((m & binaries[k]).sum())
            if inter / min(a, float(binaries[k].sum())) >= iom_thr:
                duplicate = True
                break
        if not duplicate:
            kept.append(idx)
    return kept


def _clean_instance(binary: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Fermeture morphologique, plus grande composante, trous remplis."""
    b = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=2)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n > 2:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        b = (lbl == biggest).astype(np.uint8)
    ff = b.copy()
    hh, ww = b.shape
    mask_ff = np.zeros((hh + 2, ww + 2), np.uint8)
    cv2.floodFill(ff, mask_ff, (0, 0), 1)
    return b | (1 - ff)


def _masks_to_instance_map(result, h: int, w: int) -> np.ndarray:
    """Masques YOLO → carte d'instances propre.

    NMS masques (IoM ≥ 0.6), nettoyage par instance, masque restreint à sa boîte
    (+6 px), attribution des pixels au masque le plus confiant.
    """
    inst = np.zeros((h, w), dtype=np.int32)
    if result.masks is None or len(result.masks) == 0:
        return inst
    masks = result.masks.data.cpu().numpy()
    n = len(masks)
    has_boxes = result.boxes is not None and len(result.boxes)
    confs = result.boxes.conf.cpu().numpy() if has_boxes else np.ones(n, dtype=np.float32)
    boxes = result.boxes.xyxy.cpu().numpy() if has_boxes else None

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binaries: list[np.ndarray] = []
    for m in masks:
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        binaries.append((m > 0.5).astype(np.uint8))

    pad, nid = 6, 0
    claimed = np.zeros((h, w), dtype=bool)
    for idx in _mask_nms(binaries, confs, iom_thr=0.60):
        b = _clean_instance(binaries[idx], k)
        if boxes is not None and idx < len(boxes):
            x1, y1, x2, y2 = boxes[idx]
            clip = np.zeros_like(b)
            clip[max(0, int(y1) - pad):min(h, int(y2) + pad),
                 max(0, int(x1) - pad):min(w, int(x2) + pad)] = 1
            b = b & clip
        region = (b > 0) & ~claimed
        if int(region.sum()) == 0:
            continue
        nid += 1
        inst[region] = nid
        claimed |= region
    return inst


def draw_boxes(rgb: np.ndarray, boxes_xyxy, color=(250, 204, 21), thickness: int = 2) -> np.ndarray:
    out = rgb.copy()
    for x1, y1, x2, y2 in boxes_xyxy:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    return out
