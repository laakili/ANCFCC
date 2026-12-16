"""BINA Footprint — extraction des emprises de bâtiments (CRTS).

    streamlit run app.py      (ou ./start.sh, qui démarre aussi le service BINA-Seg)
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from bina import config  # noqa: E402
from bina.ui import branding as brand  # noqa: E402

st.set_page_config(
    page_title=f"{brand.APP_NAME} — {brand.ORG_SHORT}",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": f"**{brand.APP_NAME} v{brand.APP_VERSION}** — {brand.ORG_NAME}.\n\n"
                         f"{brand.APP_TAGLINE}."},
)
brand.apply_theme()

MODE_SINGLE = "Image importée"
MODE_LARGE = "Orthophoto grande emprise"


@st.cache_data(ttl=15, show_spinner=False)
def _services() -> tuple[dict, bool]:
    from bina.core.pipeline import sam3_health
    return sam3_health(timeout=2), config.YOLO_WEIGHTS.is_file()


with st.sidebar:
    brand.sidebar_brand()
    mode = st.radio("Module", [MODE_SINGLE, MODE_LARGE],
                    captions=["Une image (GeoTIFF, JPEG, PNG) — évaluation possible",
                              "Orthophoto de plusieurs Go déjà sur le serveur"])
    st.divider()
    st.caption("MODÈLES")
    brand.models_panel()
    seg, yolo_ok = _services()
    st.caption("ÉTAT DU SERVEUR")
    st.markdown(("🟢" if yolo_ok else "🔴") + " BINA-Detect "
                + ("(poids chargés)" if yolo_ok else f"— poids absents : `{config.YOLO_WEIGHTS}`"))
    st.markdown(("🟢 BINA-Seg prêt" + (f" · {seg.get('gpu')}" if seg.get("gpu") else ""))
                if seg.get("ready") else f"🔴 BINA-Seg injoignable ({config.SAM3_URL})")

brand.header(active_step=3,
             subtitle=f"Évaluation {config.CLIENT_NAME}")

if not yolo_ok:
    st.error(f"Poids BINA-Detect introuvables : `{config.YOLO_WEIGHTS}`. Installe les modèles "
             "(voir README, section « Modèles »).")
    st.stop()

if mode == MODE_SINGLE:
    from bina.ui.single_view import render_single_view
    render_single_view()
else:
    from bina.ui.large_view import render_large_view
    render_large_view()

brand.footer()
