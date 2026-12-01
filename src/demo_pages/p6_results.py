import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import analyze as A
from src import demo_ui as ui


@st.cache_data(show_spinner="Reading the Colab results ...")
def load():
    df = A.load_metrics(ui.RESULTS)
    al, _ = A.complete_runs(df[df.strategy != "ceiling"])
    return al, df[df.strategy == "ceiling"]


al_all, ceiling_all = load()
seeds = sorted(int(s) for s in al_all.seed.unique())

ui.header(6, "Results", "Does Full actually train a better model with the same labelling budget?")

c1, c2 = st.columns([2, 3])
choice = c1.segmented_control("Training runs", ["All seeds (mean)"] + [f"Seed {s}" for s in seeds],
                              default="All seeds (mean)", key="res_seed", required=True)
show_all = c2.toggle("Show all 6 strategies", value=False, key="res_all")
use = seeds if choice.startswith("All") else [int(choice.split()[-1])]
al = al_all[al_all.seed.isin(use)]
ceiling = ceiling_all[ceiling_all.seed.isin(use)]
strategies = A.ordered(al.strategy.unique()) if show_all else [s for s in A.DEMO if s in set(al.strategy)]

per_seed = A.aulc_per_seed(al)
summary = A.mean_std(per_seed, ["strategy", "test_set"], "aulc")
prim = summary[summary.test_set == A.PRIMARY].set_index("strategy")
pdiff = A.paired_diff(per_seed)
pdiff = pdiff[pdiff.test_set == A.PRIMARY].set_index("baseline") if not pdiff.empty else pdiff


def diff_tile(base: str) -> tuple:
    if base not in getattr(pdiff, "index", []):
        return (f"vs {ui.label(base)}", "—")
    r = pdiff.loc[base]
    return (f"Full vs {ui.label(base)}", f"{r.mean_diff * 100:+.1f} pts",
            f"AULC difference on mixed; Full ahead in {r.wins}/{r.n} run(s).")


ui.metric_row([("Full (ours) AULC", f"{prim.loc['full', 'mean'] * 100:.1f}" if "full" in prim.index else "—",
                "Area under the learning curve on the mixed test set, as a mean accuracy (%).")]
              + [diff_tile(b) for b in ("random", "random_aug", "uncertainty", "instability_topk")])

# learning curves
stats = A.mean_std(al[al.test_set == A.PRIMARY], ["strategy", "n_labeled"], "accuracy")
fig = go.Figure()
for s in strategies:
    sub = stats[stats.strategy == s].sort_values("n_labeled")
    x = sub.n_labeled.to_list()
    color = ui.COLORS[s]
    if len(use) > 1:
        fig.add_trace(go.Scatter(x=x + x[::-1], y=list(sub.hi * 100) + list(sub.lo[::-1] * 100), fill="toself",
                                 fillcolor=color, opacity=0.14, line=dict(width=0), hoverinfo="skip",
                                 showlegend=False, legendgroup=s))
    fig.add_trace(go.Scatter(x=x, y=sub["mean"] * 100, mode="lines+markers", name=ui.label(s), legendgroup=s,
                             line=dict(color=color, width=4 if s == "full" else 2.5),
                             marker=dict(size=9, symbol={"o": "circle", "s": "square", "^": "triangle-up",
                                                         "D": "diamond", "v": "triangle-down",
                                                         "P": "cross"}.get(A.MARKERS.get(s, "o"), "circle"),
                                         line=dict(width=1, color="#ffffff")),
                             hovertemplate=f"{ui.label(s)}<br>%{{x}} labels: %{{y:.1f}}%<extra></extra>"))
cs = ceiling[ceiling.test_set == A.PRIMARY]
if not cs.empty:
    c = cs.accuracy.mean() * 100
    fig.add_hline(y=c, line_dash="dash", line_color="#666666",
                  annotation_text=f"ceiling: all {int(cs.n_labeled.iloc[0]):,} labels, {c:.1f}%",
                  annotation_position="top left")
band = "band spans the runs" if len(use) > 1 else "one run"
fig.update_layout(title=dict(text=f"Accuracy on the mixed test set ({band})", font_size=14))
fig.update_xaxes(title="labelled images", tickvals=sorted(stats.n_labeled.unique()))
fig.update_yaxes(title="accuracy (%)")

left, right = st.columns([1.6, 1], gap="large")
with left:
    st.plotly_chart(ui.plotly_layout(fig, height=470), config={"displayModeBar": False})
with right:
    st.markdown("**Area under the learning curve, mixed test set**")
    rows = []
    for s in A.ordered(prim.index):
        r = prim.loc[s]
        rows.append({"Strategy": ui.label(s), "AULC (%)": A.fmt_stat(r["mean"], r["std"], int(r.n), r.lo, r.hi)})
    st.dataframe(rows, hide_index=True)
    ui.caption(A.spread_note(len(use)))
    noise = al[(al.test_set == "test_noise") & (al["round"] == al["round"].max())]
    noise_rank = noise.groupby("strategy").accuracy.mean().rank(ascending=False)
    if "full" in noise_rank.index:
        st.warning(f"Weak spot: on the unseen **noise** corruption Full ranks {int(noise_rank['full'])} of "
                   f"{len(noise_rank)} at {int(al.n_labeled.max())} labels.", icon=":material/report:")

tab1, tab2, tab3 = st.tabs(["Per corruption", "What Full vs Uncertainty picked", "All test sets"])
with tab1:
    p = ui.FIGURES / "per_condition_final.png"
    if p.exists():
        st.image(str(p), width="stretch")
    ui.caption("All seeds. Random + aug leads on blur, occlusion, sev4 and motion: it trains on corrupted copies, "
               "which Full does not do. Full + aug is left as future work.")
with tab2:
    p = ui.FIGURES / "qualitative_grid.png"
    if p.exists():
        st.image(str(p), width="stretch")
with tab3:
    st.dataframe(A.aulc_wide(summary), hide_index=True)
    ui.caption("AULC (%) per test set. " + A.spread_note(len(use)))

wins = [b for b in pdiff.index if pdiff.loc[b].wins == pdiff.loc[b].n] if len(pdiff) else []
ui.takeaway("Full has the best area under the curve on the mixed test set and beats every baseline in "
            f"{'every run' if len(wins) == len(pdiff) and len(pdiff) else 'most runs'}. The margin is clear over "
            "random, core-set and instability top-k, and small over uncertainty and random + aug.")
ui.how_it_works(r"""
- Each strategy: 5 rounds of 100 labels on top of 100 initial labels; the model is retrained from ImageNet
  weights every round with the same recipe (15 epochs, 150-step minimum, no per-strategy tuning).
- **AULC** = trapezoid area under accuracy vs labels, divided by the label range (a mean accuracy).
- Ceiling = the same model trained on all 3,100 labels.
- Seeds change training randomness and random selection only; splits and corruptions are fixed.
""")
