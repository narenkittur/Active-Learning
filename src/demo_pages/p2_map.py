import numpy as np
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st

from src import demo_core as D
from src import demo_ui as ui

inst = ui.instance(ui.seed())
MULTS = [0, 0.1, 0.25, 0.5, 1, 2, 4, 10, 100]


def mult_name(m: float) -> str:
    if m == 0:
        return "×0 coverage only"
    if m == 1:
        return "×1 equal-potential"
    if m == MULTS[-1]:
        return f"×{m:g} ≈ uncertainty only"
    return f"×{m:g}"


ui.header(2, "The map")

with st.container(border=True):
    c1, c2, c3 = st.columns([2.3, 1.4, 1.1], gap="large", vertical_alignment="bottom")
    strategy = c1.segmented_control("Strategy", D.DEMO_STRATEGIES, default="full", format_func=ui.label,
                                    key="map_strategy", required=True)
    m = c2.select_slider("α: weight of uncertainty vs coverage (Full only)", MULTS, value=1,
                         format_func=mult_name, key="alpha_mult")
    color_by = c3.segmented_control("Colour dots by", ["Corruption", "Disease"], default="Corruption",
                                    key="map_color", required=True,
                                    help="Disease uses the true labels for display only; no strategy sees them.")

alpha = inst.alpha_default * m
sel = np.asarray(ui.picks(ui.seed(), strategy, alpha if strategy == "full" else None))
xy, xy_lab = ui.tsne(ui.seed())

disease = color_by == "Disease"
if disease:
    names = np.array(ui.display_classes(ui.seed()))
    cats = sorted(set(names))
    palette = dict(zip(cats, pc.qualitative.Vivid))
    group = names
else:
    cats = D.CORRUPTION_TYPES
    palette = ui.CORRUPTION_COLORS
    group = inst.ctype
hover = np.array([f"{t if t == 'clean' else f'{t} sev {s}'}<br>U {u:.2f} · w {v:.2f}"
                  for t, s, u, v in zip(inst.ctype, inst.severity, inst.U, inst.w)])
if disease:
    hover = np.array([f"{n_}<br>{h}" for n_, h in zip(names, hover)])

fig = go.Figure()
for c in cats:
    k = np.flatnonzero(group == c)
    fig.add_trace(go.Scattergl(x=xy[k, 0], y=xy[k, 1], mode="markers", name=c, legendgroup=c,
                               marker=dict(size=6, color=palette[c], opacity=0.6),
                               text=hover[k], hovertemplate="%{text}<extra></extra>"))
fig.add_trace(go.Scattergl(x=xy_lab[:, 0], y=xy_lab[:, 1], mode="markers", name="already labelled",
                           marker=dict(size=9, color="#ffffff", symbol="x-thin", line=dict(width=2, color="#ffffff")),
                           hovertemplate="already labelled<extra></extra>"))
fig.add_trace(go.Scattergl(x=xy[sel, 0], y=xy[sel, 1], mode="markers", name=f"picked by {ui.label(strategy)}",
                           marker=dict(size=15, color=[palette[g] for g in group[sel]],
                                       line=dict(width=2.2, color="#ffffff")),
                           text=hover[sel], hovertemplate="<b>picked</b><br>%{text}<extra></extra>"))
fig = ui.chart(fig, height=800, legend="top")
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False)
fig.update_layout(legend=dict(itemsizing="constant", font=dict(size=15)), margin=dict(l=0, r=0, t=40, b=0),
                  plot_bgcolor="rgba(0,0,0,0)")
st.plotly_chart(fig, config={"displayModeBar": False})
