import numpy as np
import pandas as pd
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


def reset_alpha() -> None:
    st.session_state["alpha_mult"] = 1


ui.header(3, "The map", f"Which {inst.budget} images does each strategy pick, and how well do they cover the pool?")

c1, c2, c3 = st.columns([2.2, 2.6, 1.6], gap="medium")
strategy = c1.segmented_control("Strategy", D.DEMO_STRATEGIES, default="full", format_func=ui.label,
                                key="map_strategy", required=True)
with c2:
    m = st.select_slider("α: weight of uncertainty vs coverage (applies to Full)", MULTS, value=1,
                         format_func=mult_name, key="alpha_mult")
    st.button("Reset to equal-potential α", on_click=reset_alpha, type="tertiary", icon=":material/restart_alt:")
color_by = c3.radio("Colour dots by", ["corruption type", "disease (display only)"], key="map_color")

alpha = inst.alpha_default * m
all_picks = {s: ui.picks(ui.seed(), s, alpha if s == "full" else None) for s in D.DEMO_STRATEGIES}
sel = np.asarray(all_picks[strategy])
rows = {r["strategy"]: r for r in D.describe(inst, all_picks, alpha)}
me = rows[strategy]

ui.metric_row([
    ("Coverage gain", f"{me['coverage_gain'] * 100:.2f}", "How much closer the pool gets to its nearest labelled "
                                                         "image (weighted by instability), ×100."),
    ("Σ uncertainty", f"{me['sum_U']:.1f}", f"Sum of U over the {inst.budget} picks (max possible "
                                           f"{inst.U[D.top_k(inst.U, inst.budget)].sum():.1f})."),
    ("Corrupted picks", f"{me['corrupted']:.0%}", "Share of picks that are corrupted in the manifest (pool: "
                                                  f"{np.mean(inst.ctype != 'clean'):.0%})."),
    ("Shared with top-100 U", f"{me['overlap_top_u']}", "Picks that uncertainty sampling would also choose."),
])

xy, xy_lab = ui.tsne(ui.seed())
disease = color_by.startswith("disease")
if disease:
    names = np.array(ui.display_classes(ui.seed()))
    cats = sorted(set(names))
    palette = dict(zip(cats, pc.qualitative.T10))
    group = names
else:
    cats = D.CORRUPTION_TYPES
    palette = ui.CORRUPTION_COLORS
    group = inst.ctype
hover = [f"{t if t == 'clean' else f'{t} sev {s}'}<br>U {u:.2f} · w {v:.2f}"
         for t, s, u, v in zip(inst.ctype, inst.severity, inst.U, inst.w)]
if disease:
    hover = [f"{n_}<br>{h}" for n_, h in zip(names, hover)]
hover = np.array(hover)

fig = go.Figure()
for c in cats:
    k = np.flatnonzero(group == c)
    fig.add_trace(go.Scattergl(x=xy[k, 0], y=xy[k, 1], mode="markers", name=c, legendgroup=c,
                               marker=dict(size=5, color=palette[c], opacity=0.35),
                               text=hover[k], hovertemplate="%{text}<extra></extra>"))
fig.add_trace(go.Scattergl(x=xy_lab[:, 0], y=xy_lab[:, 1], mode="markers", name="already labelled",
                           marker=dict(size=7, color="#191919", symbol="x-thin", line=dict(width=1.6, color="#191919")),
                           hovertemplate="already labelled<extra></extra>"))
fig.add_trace(go.Scattergl(x=xy[sel, 0], y=xy[sel, 1], mode="markers", name=f"picked by {ui.label(strategy)}",
                           marker=dict(size=12, color=[palette[g] for g in group[sel]],
                                       line=dict(width=1.8, color="#191919")),
                           text=hover[sel], hovertemplate="<b>picked</b><br>%{text}<extra></extra>"))
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False, scaleanchor="x")
fig.update_layout(legend=dict(itemsizing="constant"))

left, right = st.columns([1.55, 1.25], gap="large")
with left:
    st.plotly_chart(ui.plotly_layout(fig, height=600), config={"displayModeBar": False})
    ui.caption("Each dot is one pool image; nearby dots look alike to the model (t-SNE of its embeddings). "
               "Big outlined dots are the 100 picks; × marks images that are already labelled."
               + (" Disease colours use the true labels for display only; no strategy sees them." if disease else ""))
with right:
    st.markdown(f"**All strategies at α = {mult_name(m)}**")
    table = pd.DataFrame([{"Strategy": ui.label(s), "f gain": rows[s]["f_gain"] * 100,
                           "Coverage": rows[s]["coverage_gain"] * 100, "ΣU": rows[s]["sum_U"]}
                          for s in D.DEMO_STRATEGIES])
    table = table.sort_values("f gain", ascending=False)
    top = float(table["f gain"].max())
    st.dataframe(table, hide_index=True, column_config={
        "Strategy": st.column_config.TextColumn(width="medium"),
        "f gain": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=top,
                                                  help="f(S) − f(∅), ×100: the objective Full maximises."),
        "Coverage": st.column_config.NumberColumn(format="%.2f", help="F(S ∪ L) − F(L), ×100."),
        "ΣU": st.column_config.NumberColumn(format="%.1f", help="Sum of uncertainty over the picks."),
    })
    ui.caption("f gain and coverage gain ×100. f(S) = α·ΣU + F(S) is the objective Full maximises. Other "
               "strategies' picks are fixed; only Full re-runs (lazy greedy) when α changes.")
    saved = inst.saved.get(strategy)
    if saved is not None and np.array_equal(saved, sel):
        st.success("Same 100 images this strategy picked on Colab.", icon=":material/check_circle:")
    elif strategy == "full":
        st.warning("α differs from the run on Colab: this is a what-if selection.", icon=":material/tune:")

ui.takeaway("Uncertainty piles its picks into a few confusing regions. Coverage alone spreads them out but ignores "
            "difficulty. Full balances both, and has the highest objective value of all strategies.")
ui.how_it_works(r"""
$$f(S) = \alpha \sum_{x \in S} U(x) + \beta \cdot \frac{1}{W} \sum_{y \in V} w(y)\, \max_{s \in S \cup L} \mathrm{sim}(y, s)$$

- $\mathrm{sim}(y, s) = (1 + \cos(e'_y, e'_s)) / 2 \in [0, 1]$ on embeddings centred on the pool mean, so $f$ is
  **monotone** and **submodular**: each extra pick helps, but less the more the batch already covers.
- The coverage term is weighted by instability $w$: covering fragile regions counts more.
- **Equal-potential α**: chosen each round so that $\alpha \cdot (\text{sum of the top-}B\ U)$ equals the gain of
  coverage-only greedy. Computed from the scores only, never from test accuracy.
- Lazy greedy picks one image at a time with the largest marginal gain; it has the $(1 - 1/e)$ guarantee.
""")
