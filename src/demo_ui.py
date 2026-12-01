"""Shared pieces of the Streamlit demo: cached loaders, dark chart styling, colours (Module 12).

Page layout: header(number, title) -> controls in one bordered row -> one large main visual.
Colours are the dataviz palette's dark-mode steps (validated on the #0f1115 page surface);
each strategy keeps its colour on every screen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from src import demo_core as D

REPO = Path(__file__).resolve().parents[1]
RESULTS, DATA = REPO / "results", REPO / "data"
FIGURES, DEMO_CACHE = RESULTS / "figures", RESULTS / "demo"

# dark-mode categorical slots, fixed per entity
COLORS = {"full": "#338ced", "uncertainty": "#e76624", "coreset": "#00a888", "random": "#d28e05",
          "random_aug": "#e24d8b", "instability_topk": "#0aac23"}
METHOD_COLORS = {"naive": "#338ced", "lazy": "#e76624", "stochastic": "#00a888", "random": "#d28e05"}
CORRUPTION_COLORS = {"clean": "#8b95a5", "brightness": "#d28e05", "blur": "#9887ef", "occlusion": "#00a888"}
LABELS = {"random": "Random", "random_aug": "Random + aug", "uncertainty": "Uncertainty", "coreset": "Core-set",
          "instability_topk": "Instability top-k", "full": "Full"}
INK, INK_2, GRID, AXIS, SURFACE = "#e8eaed", "#a3a9b3", "#2c313a", "#474d57", "#15181e"


def label(strategy: str) -> str:
    return LABELS.get(strategy, strategy)


# ---------------------------------------------------------------- state
def seed() -> int:
    return int(st.session_state.get("seed", 0))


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


@st.cache_data(show_spinner=False)
def showcase(pool_position: int, seed_: int):
    return D.corruption_showcase(pool_image(pool_position), seed_)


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


# ---------------------------------------------------------------- layout
def style() -> None:
    st.markdown(f"""<style>
      .block-container {{ padding-top: 2.4rem; padding-bottom: 2.5rem; max-width: 1500px; }}
      h2 .demo-num {{ color: #338ced; }}
      h3 {{ margin-top: 0.4rem; }}
      [data-testid="stImageCaption"], [data-testid="caption"] {{ text-align: center; color: {INK_2};
                                                                  font-size: 0.85rem; }}
      [data-testid="stImage"] img {{ border-radius: 6px; }}
      .row-label {{ font-weight: 600; color: {INK}; }}
      .col-head {{ text-align: center; font-weight: 600; color: {INK_2}; font-size: 0.9rem; }}
    </style>""", unsafe_allow_html=True)


def header(number: int, title: str) -> None:
    style()
    st.markdown(f"## <span class='demo-num'>{number}</span> · {title}", unsafe_allow_html=True)


def metric_row(items: list[tuple]) -> None:
    """items: (label, value) or (label, value, help)."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        lab, val, *rest = item
        col.metric(lab, val, help=rest[0] if rest else None, border=True)


def chart(fig, height: int = 480, legend: str | None = "top"):
    """Dark, bright chart styling shared by every Plotly figure."""
    leg = {"top": dict(orientation="h", yanchor="bottom", y=1.01, x=0, xanchor="left"),
           "bottom": dict(orientation="h", yanchor="top", y=-0.12, x=0.5, xanchor="center")}.get(legend)
    fig.update_layout(height=height, margin=dict(l=10, r=20, t=50 if legend == "top" else 40, b=10),
                      font=dict(family="sans-serif", color=INK, size=15),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE,
                      legend=dict(**leg, font=dict(size=14), bgcolor="rgba(0,0,0,0)") if leg else None,
                      showlegend=leg is not None, hoverlabel=dict(font_size=14))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=AXIS, tickfont=dict(color=INK_2, size=13),
                     title_font=dict(color=INK_2, size=14))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=AXIS, tickfont=dict(color=INK_2, size=13),
                     title_font=dict(color=INK_2, size=14))
    return fig


def show(fig, height: int = 480, legend: str | None = "top") -> None:
    st.plotly_chart(chart(fig, height, legend), config={"displayModeBar": False})


def image_grid(positions, captions: list[str], cols: int) -> None:
    """Images in rows of `cols`, each with a centred caption underneath."""
    positions = list(positions)
    for start in range(0, len(positions), cols):
        row = st.columns(cols, gap="small")
        for col, p, cap in zip(row, positions[start:start + cols], captions[start:start + cols]):
            col.image(pool_image(int(p)), caption=cap, width="stretch")


def missing_files() -> list[str]:
    need = [DATA / "images.npy", DATA / "manifest.json", DATA / "splits.json", DATA / "labels.npy"]
    out = [str(p.relative_to(REPO)) for p in need if not p.exists()]
    if not D.available_seeds(RESULTS):
        out.append("results/scores/full_s*_r0.npz")
    return out
