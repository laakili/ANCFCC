"""Module « Orthophoto grande emprise » : orthophoto de plusieurs Go traitée sur le serveur.

L'image n'est jamais envoyée par le navigateur : on la choisit parmi les fichiers
du serveur (dossiers ``BINA_DATA_DIRS``). Le traitement tourne dans un processus
séparé (``scripts/process_large_raster.py``) : il continue si l'onglet est fermé et
reprend là où il s'était arrêté si on le relance.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from bina import config
from bina.core.large_raster import STOP_FILE, Roi, block_grid, merge_parts, raster_info, read_preview, read_progress
from bina.ui import branding as brand

SCRIPT = config.ROOT / "scripts" / "process_large_raster.py"
STATUS_FR = {"running": "En cours", "done": "Terminé", "stopped": "Arrêté", "error": "Erreur",
             "interrompu": "Interrompu", "merging": "Fusion des blocs"}


# ── Utilitaires ───────────────────────────────────────────────────

@st.cache_data(ttl=60, show_spinner=False)
def find_rasters() -> list[str]:
    """GeoTIFF / JP2 / VRT des dossiers de données (sous-dossiers compris, 3 niveaux)."""
    out = []
    for d in config.DATA_DIRS:
        if not d.is_dir():
            continue
        for pattern in ("*.tif", "*.tiff", "*.TIF", "*.jp2", "*.vrt", "*/*.tif", "*/*.tiff",
                        "*/*.jp2", "*/*/*.tif"):
            try:
                out += [str(p) for p in sorted(d.glob(pattern)) if p.is_file()]
            except OSError:
                pass
    return sorted(set(out))


@st.cache_data(show_spinner=False)
def _info(path: str) -> dict:
    return raster_info(path)


@st.cache_data(show_spinner=False)
def _preview(path: str) -> tuple[np.ndarray, float]:
    return read_preview(path, max_side=1600)


def _job_dir(path: str, roi: Roi) -> Path:
    h = hashlib.md5(f"{Path(path).resolve()}|{roi.x0:.4f},{roi.x1:.4f},{roi.y0:.4f},{roi.y1:.4f}"
                    .encode()).hexdigest()[:8]
    return config.JOBS_DIR / f"{Path(path).stem}__{h}"


def _pid_alive(job: Path) -> bool:
    pid_file = job / "pid"
    if not pid_file.is_file():
        return False
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        return b"process_large_raster" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except (ValueError, OSError):
        return False


def _launch(path: str, job: Path, roi: Roi, conf: float, min_area: int, urls: list[str]) -> None:
    job.mkdir(parents=True, exist_ok=True)
    (job / STOP_FILE).unlink(missing_ok=True)
    cmd = [sys.executable, str(SCRIPT), path, str(job),
           "--roi", str(roi.x0), str(roi.x1), str(roi.y0), str(roi.y1),
           "--conf", str(conf), "--min-area", str(min_area)]
    if len(urls) > 1:
        cmd += ["--sam3-urls", ",".join(urls)]
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    log = open(job / "job.log", "a")
    proc = subprocess.Popen(cmd, cwd=str(config.ROOT), stdout=log, stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
    (job / "pid").write_text(str(proc.pid))


@st.cache_data(ttl=10, show_spinner=False)
def _ready_urls() -> list[str]:
    """Instances BINA-Seg prêtes : la principale + celles de BINA_SAM3_POOL (une par worker)."""
    from bina.core.pipeline import sam3_health
    pool = [u.strip().rstrip("/") for u in os.environ.get("BINA_SAM3_POOL", "").split(",") if u.strip()]
    return [u for u in [config.SAM3_URL] + pool if sam3_health(u, timeout=3).get("ready")]


def _fmt_dur(s: float | None) -> str:
    if s is None:
        return "—"
    s = int(s)
    h, m = divmod(s // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s % 60:02d} s"


def _draw_overlay(preview: np.ndarray, scale: float, info: dict, roi: Roi,
                  job: Path | None, block: int) -> np.ndarray:
    """Aperçu + zone (jaune) + blocs traités (vert) / vides (gris) / en cours (bleu)."""
    img = preview.copy()
    c0, r0, c1, r1 = roi.to_pixels(info["width"], info["height"])
    parts = job / "parts" if job else None
    if parts and parts.is_dir():
        layer = img.copy()
        names = {p.name for p in parts.iterdir()}
        for (c, r, w, h) in block_grid(info["width"], info["height"], block, roi):
            stem = f"blk_r{r:06d}_c{c:06d}"
            color = (34, 197, 94) if f"{stem}.gpkg" in names else (
                (100, 116, 139) if f"{stem}.empty" in names else (
                    (56, 189, 248) if f"{stem}.lock" in names else None))
            if color:
                cv2.rectangle(layer, (int(c * scale), int(r * scale)),
                              (int((c + w) * scale), int((r + h) * scale)), color, -1)
        img = cv2.addWeighted(layer, 0.35, img, 0.65, 0)
    cv2.rectangle(img, (int(c0 * scale), int(r0 * scale)),
                  (int(c1 * scale) - 1, int(r1 * scale) - 1), (250, 204, 21), 2)
    return img


@st.cache_data(show_spinner=False)
def _result_overlay(gpkg: str, mtime: float, path: str) -> np.ndarray:
    import geopandas as gpd
    import rasterio
    preview, scale = _preview(path)
    with rasterio.open(path) as src:
        inv = ~src.transform
    gdf = gpd.read_file(gpkg)
    img = preview.copy()
    pts = []
    for g in gdf.geometry:
        if g is None or g.is_empty:
            continue
        for poly in getattr(g, "geoms", [g]):
            xy = np.asarray(poly.exterior.coords)
            cols, rows = inv * (xy[:, 0], xy[:, 1])
            pts.append(np.stack([np.asarray(cols) * scale, np.asarray(rows) * scale], 1).astype(np.int32))
    cv2.polylines(img, pts, True, (249, 115, 22), 1)
    return img


# ── Vue principale ────────────────────────────────────────────────

def render_large_view() -> None:
    brand.section("Module 2", "Orthophoto grande emprise", f"{brand.CHAIN_NAME} · traitement par blocs")
    st.caption("L'orthophoto est lue directement sur le disque du serveur, par blocs, sans passer "
               "par le navigateur. Le traitement tourne en tâche de fond et reprend où il s'est arrêté.")

    with st.sidebar:
        st.divider()
        st.caption("ORTHOPHOTO")
        found = find_rasters()
        choice = st.selectbox("Images du serveur", found + ["Autre chemin…"], index=0)
        path = st.text_input("Chemin du GeoTIFF sur le serveur", value="") if choice == "Autre chemin…" else choice
        st.caption("Dossiers parcourus : " + ", ".join(f"`{d}`" for d in config.DATA_DIRS)
                   + " (variable BINA_DATA_DIRS du fichier .env).")

    if not path:
        st.info("Copie l'orthophoto dans un des dossiers de données du serveur, ou indique son "
                "chemin complet dans la barre latérale.")
        return
    if not Path(path).is_file():
        st.error(f"Fichier introuvable : {path}")
        return
    try:
        info = _info(path)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Lecture impossible : {exc}")
        return

    c = st.columns(5)
    c[0].metric("Taille", f"{info['width']:,} × {info['height']:,}".replace(",", " "))
    c[1].metric("Résolution", f"{info['res_x'] * 100:.0f} cm")
    c[2].metric("Fichier", f"{info['size_gb']:.2f} Go")
    c[3].metric("Bandes", f"{info['count']} × {info['dtype']}")
    c[4].metric("Système", (info["crs"] or "—")[:18])
    if abs(info["res_x"] - config.TRAIN_RES_M) > 0.05:
        st.warning(f"Résolution {info['res_x']:.2f} m ≠ {config.TRAIN_RES_M} m des images "
                   "d'entraînement : les résultats peuvent se dégrader.")
    if not info["crs"]:
        st.warning("Image sans système de coordonnées : les emprises seront en coordonnées image.")
    if info["n_overviews"] == 0:
        st.caption("Pas d'aperçus (overviews) dans le fichier : l'aperçu et la carte web seront lents. "
                   "Conseil : `gdaladdo -r average image.tif 2 4 8 16 32 64 128`.")

    left, right = st.columns([3, 2])
    with right:
        st.markdown("**Zone à traiter** (en % de l'image)")
        xr = st.slider("Horizontal", 0, 100, (0, 100), key="lr_x")
        yr = st.slider("Vertical", 0, 100, (0, 100), key="lr_y")
        roi = Roi(xr[0] / 100, xr[1] / 100, yr[0] / 100, yr[1] / 100)
        block = 2048
        n_blocks = len(block_grid(info["width"], info["height"], block, roi))
        rc0, rr0, rc1, rr1 = roi.to_pixels(info["width"], info["height"])
        area_km2 = (rc1 - rc0) * (rr1 - rr0) * info["res_x"] * abs(info["res_y"]) / 1e6
        st.caption(f"{n_blocks} blocs de {block} px • {area_km2:.2f} km²")
        with st.expander("Réglages"):
            conf = st.slider("Seuil de confiance BINA-Detect", 0.05, 0.9, config.DEFAULT_CONF, 0.05)
            min_area = st.number_input("Surface minimale (pixels)", 10, 2000, config.DEFAULT_MIN_AREA_PX, 10)
        urls = _ready_urls()
        if urls:
            st.success(f"Service BINA-Seg prêt ({len(urls)} instance(s))")
        else:
            st.warning("Service BINA-Seg non prêt : le traitement attendra qu'il réponde. "
                       "Démarre-le avec `./start.sh`.")
        n_workers = 1
        if len(urls) > 1:
            n_workers = st.slider("Workers parallèles (1 instance BINA-Seg chacun)", 1, len(urls), len(urls))

    job = _job_dir(path, roi)
    running = _pid_alive(job)
    prog = read_progress(job)
    with right:
        b1, b2 = st.columns(2)
        label = "Reprendre" if prog and prog.get("status") in ("stopped", "error", "running") else "Démarrer"
        if b1.button(f"▶ {label}", type="primary", disabled=running, use_container_width=True):
            _launch(path, job, roi, conf, int(min_area), urls[:n_workers])
            time.sleep(1.0)
            st.rerun()
        if b2.button("■ Arrêter", disabled=not running, use_container_width=True):
            (job / STOP_FILE).touch()
            st.toast("Arrêt demandé : le bloc en cours se termine puis le traitement s'arrête.")
        st.caption(f"Dossier de travail : `{job}`")

    with left:
        _live_panel(path, info, roi, job, block)


@st.fragment(run_every=4)
def _live_panel(path: str, info: dict, roi: Roi, job: Path, block: int) -> None:
    prog = read_progress(job)
    running = _pid_alive(job)
    preview, scale = _preview(path)
    out = Path(prog["output"]) if prog and prog.get("status") == "done" and prog.get("output") else None
    if out and out.is_file():
        st.image(_result_overlay(str(out), out.stat().st_mtime, path),
                 caption="Bâtiments extraits (orange)", use_container_width=True)
    else:
        st.image(_draw_overlay(preview, scale, info, roi, job, block),
                 caption="Jaune = zone choisie • Vert = blocs traités • Gris = blocs vides • Bleu = en cours",
                 use_container_width=True)
    if not prog:
        st.info("Aucun traitement lancé pour cette image et cette zone.")
        return

    status = prog.get("status")
    if status in ("running", "merging") and not running:
        status = "interrompu"
    total, done = prog.get("total") or 0, prog.get("done") or 0
    st.progress(min(1.0, done / total) if total else 0.0,
                text=f"{STATUS_FR.get(status, status)} — {done}/{total} blocs")
    m = st.columns(3)
    if prog.get("n_buildings"):
        m[0].metric("Bâtiments", f"{prog['n_buildings']:,}".replace(",", " "))
    else:
        pdir = job / "parts"
        m[0].metric("Blocs avec bâtiments", len(list(pdir.glob("blk_*.gpkg"))) if pdir.is_dir() else 0)
    m[1].metric("Temps restant", _fmt_dur(prog.get("eta_s")) if status == "running" else "—")
    m[2].metric("s / bloc", f"{prog['sec_per_block']:.1f}" if prog.get("sec_per_block") else "—")
    if prog.get("waiting") and status == "running":
        st.warning(f"En attente : {prog['waiting']}")
    if prog.get("failed"):
        st.warning(f"{prog['failed']} bloc(s) en échec, retentés à la prochaine reprise.")
    if status == "error":
        st.error(prog.get("error"))
    if status == "interrompu":
        st.warning("Le processus s'est arrêté sans finir. Clique « Reprendre ».")

    if out and out.is_file():
        st.success(f"Terminé. Résultat : `{out}`")
        _downloads(out)
        _map_block(job, out)
    elif (job / "parts").is_dir() and any((job / "parts").glob("blk_*.gpkg")):
        n_parts = len(list((job / "parts").glob("blk_*.gpkg")))
        st.caption(f"{n_parts} bloc(s) traité(s) avec bâtiments — résultat partiel disponible.")
        state_key = f"_partial_out_{job}"
        if st.button("🗂️ Fusionner les blocs déjà traités", use_container_width=True,
                     key=f"merge_partial_{job}"):
            with st.spinner("Fusion des blocs traités…"):
                res = merge_parts(job, Path(path).stem + "_partiel")
            st.session_state[state_key] = res.get("output")
        partial = st.session_state.get(state_key)
        if partial and Path(partial).is_file():
            st.caption(f"Résultat partiel : `{partial}`")
            _downloads(Path(partial))

    log = job / "job.log"
    if log.is_file():
        with st.expander("Journal"):
            st.code("\n".join(log.read_text(errors="replace").splitlines()[-40:]) or "(vide)")


def _downloads(gpkg: Path) -> None:
    size_mb = gpkg.stat().st_size / 1024**2
    if size_mb < 300:
        st.download_button("⬇ Télécharger le GeoPackage complet", gpkg.read_bytes(),
                           file_name=gpkg.name, mime="application/geopackage+sqlite3",
                           use_container_width=True, key=f"dl_{gpkg}")
    else:
        st.caption(f"Fichier volumineux ({size_mb:.0f} Mo) : récupère-le sur le serveur, ou extrais "
                   "une zone depuis la carte interactive.")


def _map_block(job: Path, gpkg: Path) -> None:
    """Carte plein écran (nouvel onglet) : orthophoto, emprises, dessin d'une zone, export QGIS."""
    from bina.web import scene
    from bina.web.service import API_LOG, ensure_api

    info = scene.scene_info(job.name, gpkg)
    st.divider()
    a, b = st.columns([3, 2])
    with a:
        st.markdown("**Carte interactive des emprises**")
        st.caption("Nouvel onglet : fonds de carte, orthophoto superposée, dessin d'un polygone ou "
                   "d'un rectangle et extraction GeoPackage / Shapefile / GeoJSON (+ orthophoto "
                   "découpée) pour QGIS.")
        if info and info.get("stale"):
            st.caption("⚠ Le GeoPackage a changé depuis la préparation de la carte : régénère-la.")
    with b:
        if info:
            api_ok = ensure_api(wait_s=8)
            st.link_button("🗺️ Ouvrir la carte", scene.viewer_url(job.name), type="primary",
                           use_container_width=True)
            if not api_ok:
                st.caption(f"⚠ Service carte non démarré : voir `{API_LOG}`")
        if st.button("↻ Régénérer la carte" if info else "▶ Préparer la carte", key="map_prepare",
                     use_container_width=True, type="secondary" if info else "primary"):
            with st.spinner("Préparation de la carte (≈ 30 s pour 400 000 bâtiments)…"):
                scene.export_scene(job.name, gpkg)
                ensure_api()
            st.rerun()
