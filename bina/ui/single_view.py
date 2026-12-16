"""Module « Image importée » : une image → emprises, évaluation, export SIG."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st

from bina import config
from bina.ui import branding as brand

MAX_PIXELS = 120e6     # au-delà : module orthophoto (traitement par blocs)


def metric_card(col, value: str, label: str) -> None:
    col.markdown(f"<div class='metric-card'><h3>{value}</h3><p>{label}</p></div>",
                 unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=4)
def _load(data: bytes, name: str):
    from bina.core.geo import load_geotiff
    suffix = Path(name).suffix.lower() or ".tif"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        tmp = f.name
    try:
        rgb_inf, rgb_disp, meta = load_geotiff(tmp)
    finally:
        Path(tmp).unlink(missing_ok=True)
    meta["georef"] = meta.get("crs") not in (None, "None", "") and not meta["transform"].is_identity
    meta["name"] = name
    return rgb_inf, rgb_disp, meta


def render_single_view() -> None:
    brand.section("Module 1", "Image importée", f"{brand.CHAIN_NAME} sur une image (GeoTIFF, JPEG, PNG)")
    st.caption("Pour une orthophoto de plusieurs Go déjà présente sur le serveur, utilise le module "
               "« Orthophoto grande emprise » (traitement par blocs en tâche de fond).")
    left, right = st.columns([3, 2])
    with right:
        up = st.file_uploader("Image à analyser", type=["tif", "tiff", "jpg", "jpeg", "png"],
                              key="sv_img")
        ref = st.file_uploader("Référence (optionnelle) : bâtiments existants pour évaluer le modèle",
                               type=["gpkg", "geojson", "json", "zip"], key="sv_ref",
                               help="GeoPackage, GeoJSON ou Shapefile zippé (.zip avec .shp/.dbf/.shx/.prj). "
                                    "Doit couvrir l'image et être géoréférencé.")
        with st.expander("Réglages"):
            conf = st.slider("Seuil de confiance BINA-Detect", 0.05, 0.9, config.DEFAULT_CONF, 0.05,
                             key="sv_conf")
            min_area = st.number_input("Surface minimale (pixels)", 10, 2000,
                                       config.DEFAULT_MIN_AREA_PX, 10, key="sv_min")
        go = st.button("▶ Extraire les emprises", type="primary", use_container_width=True,
                       disabled=up is None)

    if up is None:
        with left:
            st.info("Importe une image (de préférence un GeoTIFF géoréférencé à ~15 cm) pour "
                    "extraire les emprises des bâtiments. Les images JPEG/PNG sans géoréférence "
                    "sont traitées en coordonnées pixel.")
        return

    data = up.getvalue()
    try:
        rgb_inf, rgb_disp, meta = _load(data, up.name)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Lecture impossible : {exc}")
        return
    h, w = rgb_inf.shape[:2]
    res = abs(meta["transform"].a) if meta["georef"] else None
    with left:
        info = f"{up.name} · {w} × {h} px"
        if res:
            info += f" · {res * 100:.0f} cm/pixel"
        st.image(rgb_disp, caption=info, width=min(560, w))
        if res and abs(res - config.TRAIN_RES_M) > 0.05:
            st.warning(f"Résolution {res:.2f} m ≠ {config.TRAIN_RES_M} m des images d'entraînement : "
                       "les résultats peuvent se dégrader.")
    if h * w > MAX_PIXELS:
        st.error(f"Image trop grande pour ce module ({h * w / 1e6:.0f} Mpx). Copie-la sur le serveur "
                 "et utilise le module « Orthophoto grande emprise ».")
        return

    key = (up.name, len(data), conf, int(min_area))
    if go:
        from bina.core.pipeline import run_pipeline, sam3_health
        if not sam3_health().get("ready"):
            st.warning("Service BINA-Seg indisponible : seuls les masques de BINA-Detect seront "
                       "utilisés (moins précis). Démarre-le avec `./start.sh`.")
        bar = st.progress(0.0, text="Analyse en cours…")
        t0 = time.time()
        out = run_pipeline(rgb_inf, meta["transform"] if meta["georef"] else None,
                           meta["crs"] if meta["georef"] else None, conf=conf,
                           min_area_px=int(min_area),
                           progress_cb=lambda f: bar.progress(f, text=f"Analyse en cours… {f:.0%}"))
        bar.empty()
        out["seconds"] = time.time() - t0
        st.session_state["sv_result"] = (key, out)
    stored = st.session_state.get("sv_result")
    if not stored or stored[0] != key:
        return
    out = stored[1]
    gdf = out["gdf"]

    ref_gdf = None
    if ref is not None:
        from bina.core.export import read_reference
        try:
            ref_gdf = read_reference(ref.name, ref.getvalue())
        except Exception as exc:  # noqa: BLE001
            st.error(f"Référence illisible : {exc}")

    brand.section("Résultat", f"{out['n_buildings']} bâtiment(s) extrait(s)", brand.CHAIN_NAME)
    built = float(gdf.geometry.area.sum()) if len(gdf) else 0.0
    c = st.columns(4)
    metric_card(c[0], f"{out['n_buildings']}", "Bâtiments")
    if meta["georef"]:
        metric_card(c[1], f"{built:,.0f}".replace(",", " "), "Surface bâtie (m²)")
        total = w * h * abs(meta["transform"].a * meta["transform"].e)
        metric_card(c[2], f"{100 * built / total:.1f} %", "Taux de bâti")
    else:
        metric_card(c[1], f"{built:,.0f}".replace(",", " "), "Surface bâtie (px²)")
        metric_card(c[2], "—", "Taux de bâti")
    metric_card(c[3], f"{out['seconds']:.1f} s", "Temps de calcul")
    if out.get("backend") == "yolo_segment":
        st.warning("BINA-Seg n'a pas répondu : masques BINA-Detect seuls (moins précis).")

    tabs = st.tabs(["Emprises", "Évaluation"] + (["Carte"] if meta["georef"] else []) +
                   ["Tableau", "Export SIG"])
    with tabs[0]:
        from bina.core.detector import draw_boxes
        from bina.core.instances import render_gdf_outlined, render_instances_outlined
        a, b = st.columns(2)
        show_boxes = b.toggle("Afficher les détections BINA-Detect (boîtes)", value=False)
        if meta["georef"]:
            vis = render_gdf_outlined(rgb_disp, gdf, meta["transform"], fill_hex="#F97316",
                                      line_hex="#EA580C", alpha=0.35, line_thickness=2)
        else:
            vis = render_instances_outlined(out["instances"], base=rgb_disp, fill_hex="#F97316",
                                            line_hex="#EA580C", alpha=0.35)
        if show_boxes:
            vis = draw_boxes(vis, out["boxes_xyxy"])
        a.image(rgb_disp, caption="Image", use_container_width=True)
        b.image(vis, caption="Emprises extraites (orange)", use_container_width=True)
    with tabs[1]:
        _evaluation(out, ref_gdf, rgb_disp, meta)
    k = 2
    if meta["georef"]:
        with tabs[k]:
            from bina.ui.basemaps import BASEMAPS, footprint_deck
            if len(gdf):
                bm = st.selectbox("Fond de carte", list(BASEMAPS), index=3, key="sv_bm")
                st.pydeck_chart(footprint_deck(gdf, bm, ref_gdf), height=620)
            else:
                st.info("Aucun bâtiment à afficher.")
        k += 1
    with tabs[k]:
        if len(gdf):
            df = gdf.drop(columns="geometry").copy()
            df["centroïde_x"] = gdf.geometry.centroid.x.round(2)
            df["centroïde_y"] = gdf.geometry.centroid.y.round(2)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("Aucun bâtiment.")
    with tabs[k + 1]:
        _export(gdf, meta, conf, int(min_area))


def _evaluation(out: dict, ref_gdf, rgb_disp, meta) -> None:
    if ref_gdf is None:
        st.info("Importe une couche de référence (bâtiments existants de la même zone) dans le "
                "panneau de droite pour mesurer la qualité de l'extraction : précision, rappel, "
                "F1 par bâtiment et IoU.")
        return
    if not meta["georef"]:
        st.warning("L'évaluation demande une image géoréférencée (GeoTIFF).")
        return
    import pandas as pd
    from bina.core.evaluate import evaluate, reference_instances
    from bina.core.instances import render_gdf_outlined

    gt, n_ref = reference_instances(ref_gdf, meta["transform"], out["instances"].shape, meta["crs"])
    if n_ref == 0:
        st.warning("La référence ne recouvre pas l'image (vérifie son système de coordonnées).")
        return
    m = evaluate(out["instances"], gt)
    c = st.columns(4)
    metric_card(c[0], f"{m['F1 objet @IoU0.5']:.3f}", "F1 par bâtiment (IoU ≥ 0,5)")
    metric_card(c[1], f"{m['Précision objet @IoU0.5']:.3f}", "Précision")
    metric_card(c[2], f"{m['Rappel objet @IoU0.5']:.3f}", "Rappel")
    metric_card(c[3], f"{m['IoU pixel']:.3f}", "IoU surfacique")
    a, b = st.columns([3, 2])
    ref_local = ref_gdf.to_crs(meta["crs"]) if ref_gdf.crs is not None else ref_gdf
    vis = render_gdf_outlined(rgb_disp, ref_local, meta["transform"], fill_hex="#06B6D4",
                              line_hex="#0891B2", alpha=0.0, line_thickness=3)
    vis = render_gdf_outlined(vis, out["gdf"], meta["transform"], fill_hex="#F97316",
                              line_hex="#EA580C", alpha=0.25, line_thickness=2)
    a.image(vis, caption="Référence (cyan) / extraction (orange)", use_container_width=True)
    b.dataframe(pd.DataFrame({"Indicateur": list(m), "Valeur": [
        f"{v:.4f}" if isinstance(v, float) else str(v) for v in m.values()]}),
        use_container_width=True, hide_index=True)
    b.caption("Un bâtiment est « correctement détecté » si son emprise recouvre un bâtiment de "
              "référence avec un IoU ≥ 0,5. PQ = qualité panoptique (détection × précision du contour).")


def _export(gdf, meta, conf: float, min_area: int) -> None:
    from bina.core.export import FORMATS, readme, zip_result
    if not len(gdf):
        st.info("Rien à exporter.")
        return
    if not meta["georef"]:
        st.caption("Image sans géoréférence : les coordonnées exportées sont en pixels.")
    fmt_lbl = st.radio("Format", list(FORMATS), horizontal=True, key="sv_fmt")
    fmt = FORMATS[fmt_lbl]
    stem = Path(meta["name"]).stem
    crs_name = getattr(gdf.crs, "name", "pixels") if gdf.crs is not None else "pixels"
    data, fname = zip_result(gdf, stem, fmt, {"LISEZMOI.txt": readme(
        meta["name"], len(gdf), crs_name, fmt, {"conf": conf, "surface_min_px": min_area})})
    st.download_button(f"⬇ Télécharger ({fmt_lbl})", data, file_name=fname, mime="application/zip",
                       type="primary", use_container_width=True)
