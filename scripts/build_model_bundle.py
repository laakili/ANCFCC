#!/usr/bin/env python
"""Prépare le dossier de modèles à livrer (côté CRTS, une seule fois).

    python scripts/build_model_bundle.py \\
        --yolo   /chemin/checkpoints/yolo11/best.pt \\
        --sam3-base ~/.cache/huggingface/.../sam3.pt \\
        --sam3-ft   /chemin/sam3_logs/building_ft_seg/checkpoints/checkpoint.pt \\
        --out    /data/bina_footprint_models

Produit :
    <out>/yolo/bina_detect_yolo11_ft.pt      BINA-Detect (YOLO11-seg fine-tuné)
    <out>/sam3/bina_seg_sam3_ft.pt           BINA-Seg : SAM 3 de base + poids fine-tunés
                                             déjà fusionnés (format sam3.pt, ~3,4 Go)
    <out>/SHA256SUMS

Le checkpoint d'entraînement SAM 3 (10 Go) contient aussi l'optimiseur : seul
``ckpt["model"]`` est gardé, recopié sur les clés ``detector.*`` du sam3.pt de base
(même résultat que la fusion faite au démarrage du service, sans accès Hugging Face).
Python de l'environnement ``sam3`` (torch).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_sam3(base: Path, ft: Path, out: Path) -> None:
    import torch

    print(f"base : {base}\nFT   : {ft}", flush=True)
    sd = torch.load(base, map_location="cpu", mmap=True, weights_only=False)
    ck = torch.load(ft, map_location="cpu", mmap=True, weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    if any(k.startswith("detector.") for k in state):
        state = {k[len("detector."):]: v for k, v in state.items() if k.startswith("detector.")}
    merged = dict(sd)
    n_set, missing = 0, []
    for k, v in state.items():
        key = "detector." + k
        if key in merged:
            if merged[key].shape != v.shape:
                raise ValueError(f"forme différente pour {k} : {tuple(merged[key].shape)} ≠ {tuple(v.shape)}")
            merged[key] = v.to(merged[key].dtype).clone()
            n_set += 1
        else:
            missing.append(k)
    print(f"{n_set} tenseurs fine-tunés recopiés, {len(missing)} clés FT absentes de la base"
          + (f" (ex. {missing[:3]})" if missing else ""), flush=True)
    if missing:
        raise SystemExit("Clés FT inconnues : checkpoint incompatible avec ce sam3.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(merged, tmp)
    tmp.replace(out)
    print(f"→ {out} ({out.stat().st_size / 1024**3:.2f} Go)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", type=Path, required=True)
    ap.add_argument("--sam3-base", type=Path, required=True)
    ap.add_argument("--sam3-ft", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    yolo_out = a.out / "yolo" / "bina_detect_yolo11_ft.pt"
    sam_out = a.out / "sam3" / "bina_seg_sam3_ft.pt"
    yolo_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.yolo, yolo_out)
    print(f"→ {yolo_out}", flush=True)
    if not sam_out.is_file():
        merge_sam3(a.sam3_base, a.sam3_ft, sam_out)
    sums = [f"{sha256(p)}  {p.relative_to(a.out)}" for p in (yolo_out, sam_out)]
    (a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("\n".join(sums))


if __name__ == "__main__":
    main()
