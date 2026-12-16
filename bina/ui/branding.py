"""Identité visuelle de BINA Footprint (CRTS) : noms, thème, en-tête, pied de page."""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

from bina import config

APP_NAME = "BINA Footprint"
APP_VERSION = "1.0"
APP_TAGLINE = "Extraction automatique des emprises de bâtiments sur imagerie aérienne et satellitaire"
ORG_SHORT = "CRTS"
ORG_NAME = "Centre Royal de Télédétection Spatiale"
LOGO_PATH = config.ROOT / "assets" / "crts_logo.png"


@lru_cache(maxsize=1)
def _logo_uri() -> str | None:
    """Logo CRTS en data URI (inclus dans le HTML, sans route statique)."""
    try:
        return "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode()
    except OSError:
        return None


def _logo_html(cls: str) -> str:
    uri = _logo_uri()
    if uri is None:   # logo absent : sigle texte
        return f"<div class='bina-mark'>{ORG_SHORT}</div>"
    return f"<div class='{cls}'><img src='{uri}' alt='{html.escape(ORG_NAME)}'></div>"

# Nom affiché → (rôle, architecture de base, description courte)
MODELS = {
    "BINA-Detect": ("Détection", "YOLO11 fine-tuné", "Localise chaque bâtiment (boîtes englobantes)."),
    "BINA-Seg": ("Segmentation", "SAM 3 fine-tuné", "Délimite l'emprise exacte de chaque bâtiment."),
}
CHAIN_NAME = "BINA-Detect → BINA-Seg"
PIPELINE_STEPS = ["Détection", "Segmentation", "Vectorisation", "Export SIG"]


CSS = """
<style>
/* Thème clair aux couleurs du logo CRTS : bleu marine (texte du logo), vert (globe). */
:root {
  --bina-navy: #1F3A5F; --bina-navy-2: #2B4C78; --bina-blue: #2F6DB5;
  --bina-green: #5E9E3A; --bina-line: #DCE3EC; --bina-bg-2: #F4F7FB;
  --bina-text: #1B2A3D; --bina-muted: #5D6B7E;
}
.block-container {padding-top: 1rem; padding-bottom: 2.5rem; max-width: 1500px;}
h1, h2, h3, h4 {letter-spacing: -0.01em; color: var(--bina-navy);}
h3 {font-weight: 650;}
[data-testid="stSidebar"] {background: var(--bina-bg-2); border-right: 1px solid var(--bina-line);}
[data-testid="stSidebar"] .block-container {padding-top: 1rem;}
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}

.bina-header {
  display: flex; align-items: center; gap: 22px; flex-wrap: wrap;
  background: #fff; border: 1px solid var(--bina-line); border-top: 4px solid var(--bina-navy);
  border-radius: 12px; padding: 14px 22px; margin-bottom: 14px;
  box-shadow: 0 2px 12px rgba(31,58,95,.07);
}
.bina-mark {
  width: 52px; height: 52px; border-radius: 10px; flex: none;
  display: flex; align-items: center; justify-content: center;
  background: var(--bina-navy); color: #fff; font-weight: 800; font-size: 13px; letter-spacing: .06em;
}
.bina-logo {flex: none; padding-right: 22px; border-right: 1px solid var(--bina-line);}
.bina-logo img {display: block; height: 68px; width: auto;}
.sb-logo {background: #fff; border: 1px solid var(--bina-line); border-radius: 10px;
  padding: 8px 10px; margin-bottom: 10px;}
.sb-logo img {display: block; width: 100%; height: auto;}
.bina-title {flex: 1 1 320px; min-width: 0;}
.bina-title .name {margin: 0 0 3px; font-size: 1.75rem; line-height: 1.2; font-weight: 750;
  color: var(--bina-navy);}
.bina-title .name span {color: var(--bina-muted); font-weight: 400; font-size: 1.05rem; margin-left: 10px;}
.bina-title p {margin: 0; color: var(--bina-muted); font-size: .9rem;}
.bina-steps {display: flex; gap: 6px; flex-wrap: wrap; align-items: center;}
.bina-step {font-size: .74rem; color: var(--bina-navy); padding: 4px 10px; border-radius: 999px;
  border: 1px solid #C9D6E6; background: #EEF3F9; white-space: nowrap; font-weight: 500;}
.bina-step.on {border-color: var(--bina-green); background: #EAF4E3; color: #3E6E22;}
.bina-arrow {color: #9AA8B8; font-size: .8rem;}

.bina-section {display: flex; align-items: baseline; gap: 10px; margin: 18px 0 8px;
  padding-bottom: 6px; border-bottom: 2px solid var(--bina-line);}
.bina-section .num {color: var(--bina-green); font-weight: 700; font-size: .85rem;}
.bina-section h3 {margin: 0; padding: 0; font-size: 1.12rem; color: var(--bina-navy);}
.bina-section .sub {color: var(--bina-muted); font-size: .85rem; margin-left: auto;}

.metric-card {background: #fff; border: 1px solid var(--bina-line); border-left: 4px solid var(--bina-navy);
  border-radius: 10px; padding: 12px 10px; text-align: center; box-shadow: 0 1px 4px rgba(31,58,95,.05);}
.metric-card h3 {margin: 0; color: var(--bina-navy); font-size: 1.5rem; font-variant-numeric: tabular-nums;}
.metric-card p {margin: 2px 0 0; color: var(--bina-muted); font-size: .72rem;
  text-transform: uppercase; letter-spacing: .05em;}

.model-card {border: 1px solid var(--bina-line); border-radius: 10px; padding: 9px 11px;
  margin-bottom: 7px; background: #fff;}
.model-card b {color: var(--bina-navy); font-size: .9rem;}
.model-card .role {float: right; color: var(--bina-green); font-size: .68rem; text-transform: uppercase;
  letter-spacing: .08em; margin-top: 2px; font-weight: 600;}
.model-card .arch {color: var(--bina-muted); font-size: .74rem;}

.sb-brand {display: flex; gap: 10px; align-items: center; margin-bottom: 4px;}
.sb-brand b {color: var(--bina-navy); font-size: 1.05rem;}
.sb-brand div div {color: var(--bina-muted); font-size: .72rem;}

.bina-footer {margin-top: 36px; padding-top: 12px; border-top: 1px solid var(--bina-line);
  color: var(--bina-muted); font-size: .76rem; display: flex; justify-content: space-between;
  flex-wrap: wrap; gap: 8px;}
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(active_step: int | None = None, subtitle: str | None = None) -> None:
    steps = []
    for i, s in enumerate(PIPELINE_STEPS):
        if i:
            steps.append("<span class='bina-arrow'>›</span>")
        on = " on" if active_step is not None and i <= active_step else ""
        steps.append(f"<span class='bina-step{on}'>{html.escape(s)}</span>")
    st.markdown(
        f"""
<div class="bina-header">
  {_logo_html("bina-logo")}
  <div class="bina-title">
    <div class="name">{APP_NAME}<span>{html.escape(subtitle or "Emprises du bâti")}</span></div>
    <p>{html.escape(APP_TAGLINE)}</p>
  </div>
  <div class="bina-steps">{''.join(steps)}</div>
</div>""",
        unsafe_allow_html=True,
    )


def section(num: str, title: str, sub: str = "") -> None:
    st.markdown(
        f"<div class='bina-section'><span class='num'>{html.escape(num)}</span>"
        f"<h3>{html.escape(title)}</h3><span class='sub'>{html.escape(sub)}</span></div>",
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.markdown(
        _logo_html("sb-logo") + f"<div class='sb-brand'><div><b>{APP_NAME}</b>"
        f"<div>Emprises du bâti · v{APP_VERSION}</div></div></div>",
        unsafe_allow_html=True,
    )


def models_panel(names: list[str] | None = None) -> None:
    for name in names or list(MODELS):
        role, arch, desc = MODELS[name]
        st.markdown(
            f"<div class='model-card'><span class='role'>{role}</span><b>{name}</b>"
            f"<div class='arch'>{html.escape(arch)} — {html.escape(desc)}</div></div>",
            unsafe_allow_html=True,
        )


def footer() -> None:
    st.markdown(
        f"<div class='bina-footer'><span>{ORG_SHORT} — {html.escape(ORG_NAME)}"
        f" · déploiement d'évaluation {html.escape(config.CLIENT_NAME)}</span>"
        f"<span>{APP_NAME} v{APP_VERSION} · BINA-Detect · BINA-Seg</span></div>",
        unsafe_allow_html=True,
    )
