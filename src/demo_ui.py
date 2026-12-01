"""Shared pieces of the Streamlit demo: cached loaders, page template, colours (Module 12).

Every page follows the same template:
    header(number, title, question) -> metric_row([...]) -> one main visual -> takeaway(text)
    -> how_it_works(markdown)   (hidden in presenter mode)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from src import demo_core as D
from src.analyze import LABELS, strategy_colors

REPO = Path(__file__).resolve().parents[1]
RESULTS, DATA = REPO / "results", REPO / "data"
FIGURES, DEMO_CACHE = RESULTS / "figures", RESULTS / "demo"
COLORS = strategy_colors()
CORRUPTION_COLORS = {"clean": "#b8c0cc", "brightness": "#f2a600", "blur": "#6a4ce2", "occlusion": "#00b894"}
TEXT_SECONDARY = "#666666"
PLOT_FONT = dict(family="sans-serif", color="#191919")


def label(strategy: str) -> str:
    return LABELS.get(strategy, strategy)


# ---------------------------------------------------------------- state
def seed() -> int:
    return int(st.session_state.get("seed", 0))


def presenter() -> bool:
    return bool(st.session_state.get("presenter", False))


def counter(name: str) -> int:
    """A per-button click counter (drives the seeded shuffles)."""
    return int(st.session_state.get(name, 0))


def bump(name: str) -> None:
    st.session_state[name] = counter(name) + 1


# ---------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading the saved Colab scores ...")
def instance(seed_: int) -> D.Instance:
    return D.load_instance(RESULTS, DATA, seed_)


@st.cache_resource(show_spinner="Opening the image store ...")
def images() -> D.PoolImages:
    return D.PoolImages(DATA)


@st.cache_data(show_spinner=False)
def pool_image(pool_position: int) -> np.ndarray:
    return images().image(pool_position)


@st.cache_data(show_spinner="Computing the 2-D map (first time only, about 30 s) ...")
def tsne(seed_: int) -> tuple[np.ndarray, np.ndarray]:
    return D.tsne_coords(instance(seed_), DEMO_CACHE)


@st.cache_data(show_spinner=False)
def picks(seed_: int, strategy: str, alpha: float | None = None) -> np.ndarray:
    return D.pick(instance(seed_), strategy, alpha)


@st.cache_data(show_spinner=False)
def display_classes(seed_: int) -> list[str]:
    """Class names of every candidate, through the oracle. Display only."""
    return images().display_classes(instance(seed_).pool_positions)


# ---------------------------------------------------------------- page template
def style() -> None:
    base = 18 if presenter() else 15
    st.markdown(f"""<style>
      html, body, [class*="st-"] {{ font-size: {base}px; }}
      .block-container {{ padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1400px; }}
      [data-testid="stMetricValue"] {{ font-size: {base + 13}px; }}
      .demo-q {{ color: {TEXT_SECONDARY}; font-size: {base + 3}px; margin-top: -0.6rem; margin-bottom: 1rem; }}
      .demo-num {{ color: #257de0; font-weight: 600; }}
      .demo-cap {{ color: {TEXT_SECONDARY}; font-size: {base - 2}px; line-height: 1.25; }}
    </style>""", unsafe_allow_html=True)


def header(number: int, title: str, question: str) -> None:
    style()
    st.markdown(f"## <span class='demo-num'>{number}</span> · {title}", unsafe_allow_html=True)
    st.markdown(f"<div class='demo-q'>{question}</div>", unsafe_allow_html=True)


def metric_row(items: list[tuple]) -> None:
    """items: (label, value) or (label, value, help)."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        lab, val, *rest = item
        col.metric(lab, val, help=rest[0] if rest else None, border=True)


def takeaway(text: str) -> None:
    st.info(text, icon=":material/lightbulb:")


def how_it_works(markdown: str) -> None:
    if presenter():
        return
    with st.expander("How it works"):
        st.markdown(markdown)


def caption(text: str) -> None:
    st.markdown(f"<div class='demo-cap'>{text}</div>", unsafe_allow_html=True)


def image_grid(positions, captions: list[str], cols: int) -> None:
    columns = st.columns(cols)
    for i, (p, cap) in enumerate(zip(positions, captions)):
        with columns[i % cols]:
            st.image(pool_image(int(p)), width="stretch")
            caption(cap)


def plotly_layout(fig, height: int = 420, legend_below: bool = True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), font=PLOT_FONT,
                      plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0) if legend_below else None)
    fig.update_xaxes(gridcolor="#e6e6e6", zerolinecolor="#e6e6e6")
    fig.update_yaxes(gridcolor="#e6e6e6", zerolinecolor="#e6e6e6")
    return fig


def missing_files() -> list[str]:
    need = [DATA / "images.npy", DATA / "manifest.json", DATA / "splits.json", DATA / "labels.npy"]
    out = [str(p.relative_to(REPO)) for p in need if not p.exists()]
    if not D.available_seeds(RESULTS):
        out.append("results/scores/full_s*_r0.npz")
    return out
