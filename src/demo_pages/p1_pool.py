import plotly.graph_objects as go
import streamlit as st

from src import demo_core as D
from src import demo_ui as ui

inst = ui.instance(ui.seed())
counts = D.corruption_counts(inst)
n = inst.n

ui.header(1, "The pool")
ui.metric_row([
    ("Unlabelled pool", f"{n:,}"),
    ("Clean", f"{counts['clean'] / n:.0%}"),
    ("Corrupted", f"{1 - counts['clean'] / n:.0%}", "Brightness, blur or occlusion at severity 1-3."),
    ("Labels per round", f"{inst.budget}", "An expert labels this many images per round; 5 rounds in total."),
])

# ---------------------------------------------------------------- corruptions and severities
st.write("")
head, btn = st.columns([5, 1], vertical_alignment="bottom")
head.markdown("### Corruptions and severities")
btn.button("Another leaf", icon=":material/eco:", on_click=ui.bump, args=("leaf",), width="stretch")

leaf = D.clean_leaf(inst, ui.seed(), ui.counter("leaf"))
rows = ui.showcase(leaf, ui.seed())
WIDTHS = [1.25, 1, 1, 1, 1, 1]
with st.container(border=True):
    cols = st.columns(WIDTHS, gap="small")
    for col, text in zip(cols, ["", "Clean", "Severity 1", "Severity 2", "Severity 3", "Severity 4 · held out"]):
        col.markdown(f"<div class='col-head'>{text}</div>", unsafe_allow_html=True)
    for name, cells in rows[:-1]:
        cols = st.columns(WIDTHS, gap="small", vertical_alignment="center")
        cols[0].markdown(f"<div class='row-label'>{name}</div>", unsafe_allow_html=True)
        for col, (_, img) in zip(cols[1:], cells):
            col.image(img, width="stretch")
    name, cells = rows[-1]
    cols = st.columns(WIDTHS, gap="small", vertical_alignment="center")
    cols[0].markdown(f"<div class='row-label'>{name}<br><span style='font-weight:400;color:{ui.INK_2};"
                     f"font-size:0.85rem'>test sets only</span></div>", unsafe_allow_html=True)
    for col, (cap, img) in zip(cols[1:], cells):
        col.image(img, caption=cap, width="stretch")

# ---------------------------------------------------------------- sample and contents
st.write("")
left, right = st.columns([3, 1.15], gap="large")
with left:
    head, btn = st.columns([4, 1], vertical_alignment="bottom")
    head.markdown("### A random sample of the pool")
    btn.button("Shuffle", icon=":material/shuffle:", on_click=ui.bump, args=("shuffle",), width="stretch")
    sample = D.sample_positions(inst, 12, ui.seed(), ui.counter("shuffle"))
    pos = inst.pool_positions[sample]
    with st.container(border=True):
        ui.image_grid(pos, [ui.images().tag(p) for p in pos], cols=6)
with right:
    st.markdown("### Pool contents")
    types = D.CORRUPTION_TYPES
    fig = go.Figure(go.Bar(x=[counts[t] for t in types], y=types, orientation="h",
                           marker_color=[ui.CORRUPTION_COLORS[t] for t in types],
                           text=[f"{counts[t]:,}" for t in types], textposition="outside",
                           textfont=dict(size=15, color=ui.INK), cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} images<extra></extra>"))
    fig = ui.chart(fig, height=390, legend=None)
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=15, color=ui.INK), showgrid=False)
    fig.update_xaxes(showgrid=False, visible=False, range=[0, max(counts.values()) * 1.25])
    with st.container(border=True):
        st.plotly_chart(fig, config={"displayModeBar": False})
