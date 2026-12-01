import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import analyze as A
from src import demo_ui as ui

SYMBOLS = {"random": "circle", "random_aug": "square", "uncertainty": "triangle-up", "coreset": "diamond",
           "instability_topk": "triangle-down", "full": "cross"}


@st.cache_data(show_spinner="Reading the Colab results ...")
def load():
    df = A.load_metrics(ui.RESULTS)
    al, _ = A.complete_runs(df[df.strategy != "ceiling"])
    return al, df[df.strategy == "ceiling"]


al_all, ceiling_all = load()
seeds = sorted(int(s) for s in al_all.seed.unique())

ui.header(4, "Results")
with st.container(border=True):
    c1, c2 = st.columns([2.2, 1], gap="large", vertical_alignment="bottom")
    choice = c1.segmented_control("Training runs", ["All seeds (mean)"] + [f"Seed {s}" for s in seeds],
                                  default="All seeds (mean)", key="res_seed", required=True)
    show_all = c2.toggle("Show all 6 strategies", value=True, key="res_all")
use = seeds if choice.startswith("All") else [int(choice.split()[-1])]
al = al_all[al_all.seed.isin(use)]
ceiling = ceiling_all[ceiling_all.seed.isin(use)]
strategies = A.ordered(al.strategy.unique()) if show_all else [s for s in A.DEMO if s in set(al.strategy)]

# ---------------------------------------------------------------- learning curves
stats = A.mean_std(al[al.test_set == A.PRIMARY], ["strategy", "n_labeled"], "accuracy")
fig = go.Figure()
for s in strategies:
    sub = stats[stats.strategy == s].sort_values("n_labeled")
    x = sub.n_labeled.to_list()
    if len(use) > 1:
        fig.add_trace(go.Scatter(x=x + x[::-1], y=list(sub.hi * 100) + list(sub.lo[::-1] * 100), fill="toself",
                                 fillcolor=ui.COLORS[s], opacity=0.18, line=dict(width=0), hoverinfo="skip",
                                 showlegend=False, legendgroup=s))
    fig.add_trace(go.Scatter(x=x, y=sub["mean"] * 100, mode="lines+markers", name=ui.label(s), legendgroup=s,
                             line=dict(color=ui.COLORS[s], width=5 if s == "full" else 3),
                             marker=dict(size=11, symbol=SYMBOLS.get(s, "circle"), line=dict(width=1.5, color="#0f1115")),
                             hovertemplate=f"{ui.label(s)}<br>%{{x}} labels: %{{y:.1f}}%<extra></extra>"))
cs = ceiling[ceiling.test_set == A.PRIMARY]
if not cs.empty:
    c = cs.accuracy.mean() * 100
    fig.add_hline(y=c, line_dash="dash", line_color=ui.INK_2, line_width=2,
                  annotation_text=f"ceiling: all {int(cs.n_labeled.iloc[0]):,} labels, {c:.1f}%",
                  annotation_position="top left", annotation_font=dict(size=14, color=ui.INK_2))
fig = ui.chart(fig, height=620, legend="top")
fig.update_xaxes(title="labelled images", tickvals=sorted(stats.n_labeled.unique()))
fig.update_yaxes(title="accuracy on the mixed test set (%)")
with st.container(border=True):
    st.plotly_chart(fig, config={"displayModeBar": False})

# ---------------------------------------------------------------- details
HELD_OUT = ["test_sev4", "test_motion", "test_noise"]
tab0, tab1, tab2 = st.tabs(["Summary table", "Accuracy per corruption", "What Full vs Uncertainty picked"])
with tab0:
    R = int(al["round"].max())
    n_final = int(al.n_labeled.max())
    aulc = A.aulc_per_seed(al[al.test_set == A.PRIMARY]).groupby("strategy").aulc.mean()
    last = al[al["round"] == R].groupby(["strategy", "test_set"]).accuracy.mean().unstack()
    cols = {"AULC · mixed": aulc,
            f"Accuracy at {n_final} · mixed": last["test_mixed"],
            f"Accuracy at {n_final} · clean": last["test_clean"],
            "Held-out avg (sev4, motion, noise)": last[HELD_OUT].mean(axis=1)}
    table = pd.DataFrame(cols).loc[[s for s in strategies]] * 100
    table = table.sort_values("AULC · mixed", ascending=False)
    table.index = [ui.label(s) for s in table.index]
    table.index.name = "Strategy"
    styled = (table.reset_index().style
              .format({c: "{:.1f}" for c in cols})
              .highlight_max(subset=list(cols), props="font-weight: 700; color: #ffffff; "
                                                        "background-color: rgba(51, 140, 237, 0.35);"))
    st.dataframe(styled, hide_index=True, width="stretch",
                 height=35 * (len(table) + 1) + 3)
with tab1:
    R = int(al["round"].max())
    final = A.mean_std(al[al["round"] == R], ["strategy", "test_set"], "accuracy")
    fig = go.Figure()
    k = len(strategies)
    for j, s in enumerate(strategies):
        sub = final[final.strategy == s].set_index("test_set").reindex(A.CONDITIONS)
        xs = np.arange(len(A.CONDITIONS)) - 0.4 + 0.8 * (j + 0.5) / k
        m = sub["mean"].to_numpy() * 100
        fig.add_trace(go.Scatter(
            x=xs, y=m, mode="markers", name=ui.label(s),
            marker=dict(size=15 if s == "full" else 13, color=ui.COLORS[s], symbol=SYMBOLS.get(s, "circle"),
                        line=dict(width=1.5, color="#0f1115")),
            error_y=dict(type="data", symmetric=False, array=sub["hi"].to_numpy() * 100 - m,
                         arrayminus=m - sub["lo"].to_numpy() * 100, color=ui.COLORS[s], thickness=2, width=0),
            customdata=[A.short(t) for t in A.CONDITIONS],
            hovertemplate=f"{ui.label(s)}<br>%{{customdata}}: %{{y:.1f}}%<extra></extra>"))
    for i, t in enumerate(A.CONDITIONS):
        ct = ceiling[ceiling.test_set == t]
        if not ct.empty:
            fig.add_shape(type="line", x0=i - 0.42, x1=i + 0.42, y0=ct.accuracy.mean() * 100,
                          y1=ct.accuracy.mean() * 100, line=dict(color=ui.INK_2, width=2, dash="dash"))
    fig.add_vline(x=2.5, line_color=ui.AXIS, line_width=2)
    fig.add_annotation(x=1, y=1.0, yref="paper", text="probing corruptions (sev 1-3)", showarrow=False,
                       font=dict(size=14, color=ui.INK_2), yanchor="bottom")
    fig.add_annotation(x=4, y=1.0, yref="paper", text="held out (never used for scoring)", showarrow=False,
                       font=dict(size=14, color=ui.INK_2), yanchor="bottom")
    fig = ui.chart(fig, height=560, legend="bottom")
    fig.update_xaxes(tickvals=list(range(len(A.CONDITIONS))), ticktext=[A.short(t) for t in A.CONDITIONS],
                     tickfont=dict(size=15, color=ui.INK), showgrid=False, range=[-0.5, len(A.CONDITIONS) - 0.5])
    fig.update_yaxes(title=f"accuracy at {int(al.n_labeled.max())} labels (%)")
    fig.update_layout(margin=dict(t=40, b=80))
    st.plotly_chart(fig, config={"displayModeBar": False})

with tab2:
    seed_q = use[0]
    inst = ui.instance(seed_q)
    cols = st.columns(2, gap="large")
    for col, s in zip(cols, ("full", "uncertainty")):
        idx = inst.saved.get(s)
        with col:
            st.markdown(f"#### {ui.label(s)} · first 16 picks (seed {seed_q})")
            if idx is None:
                st.write("No saved selection.")
                continue
            pos = inst.pool_positions[np.asarray(idx)[:16]]
            classes = ui.images().display_classes(pos)
            with st.container(border=True):
                ui.image_grid(pos, [f"{c} · {ui.images().tag(p)}" for c, p in zip(classes, pos)], cols=4)
