import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import demo_core as D
from src import demo_ui as ui
from src.plotting import METHOD_COLORS

inst = ui.instance(ui.seed())
key = f"race_s{ui.seed()}"
NAMES = {"naive": "Naive greedy", "lazy": "Lazy greedy", "stochastic": "Stochastic greedy"}

ui.header(4, "Speed race", f"Three ways to run greedy on {inst.n:,} images. Same answer, very different cost?")

go_col, note_col = st.columns([1, 3], gap="large")
run = go_col.button(f"Run all three on {inst.n:,} images", type="primary", icon=":material/play_arrow:",
                    width="stretch")
note_col.markdown(f"Each picks **{inst.budget}** images by maximising the same objective f. "
                  "Naive re-evaluates every image at every step; lazy reuses old gains as upper bounds; "
                  "stochastic looks at a random sample each step.")

if run:
    results = []
    with st.status("Racing ...", expanded=True) as status:
        for m in D.RACE_METHODS:
            st.write(f"{NAMES[m]} ...")
            results.append(D.race_one(inst, m))
            st.write(f"→ {results[-1]['time_s']:.2f} s, {results[-1]['gain_evals']:,} gain evaluations")
        status.update(label="Done", state="complete", expanded=False)
    st.session_state[key] = results

results = st.session_state.get(key)
if not results:
    ui.metric_row([("Images", f"{inst.n:,}"), ("Picks", f"{inst.budget}"),
                   ("Naive: gain evaluations", f"≈ {inst.n * inst.budget:,}", "About N per step × B steps."),
                   ("Stochastic sample per step", f"{math.ceil(inst.n / inst.budget * np.log(1 / D.EPS)):,}",
                    "R = ⌈(N/B)·ln(1/ε)⌉ with ε = 0.1.")])
    st.info("Press **Run** to start the race. Naive takes 10-20 s on this laptop; the others well under a second.",
            icon=":material/timer:")
else:
    by = {r["method"]: r for r in results}
    nv, lz, sg = by["naive"], by["lazy"], by["stochastic"]
    ui.metric_row([
        ("Lazy speed-up", f"{nv['time_s'] / lz['time_s']:.0f}×", "Wall time of naive / lazy."),
        ("Fewer gain evaluations", f"{nv['gain_evals'] / lz['gain_evals']:.0f}×", "Naive / lazy."),
        ("Lazy = naive objective", "yes" if abs(nv["value"] - lz["value"]) < 1e-6 else "no",
         f"|f_naive − f_lazy| = {abs(nv['value'] - lz['value']):.1e}"),
        ("Stochastic vs naive gain", f"{sg['gain'] / nv['gain']:.1%}", "Share of naive's gain over f(∅) reached."),
    ])
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        order = D.RACE_METHODS[::-1]
        fig = go.Figure(go.Bar(
            x=[by[m]["time_s"] for m in order], y=[NAMES[m] for m in order], orientation="h",
            marker_color=[METHOD_COLORS[m] for m in order],
            text=[f"  {by[m]['time_s']:.2f} s · {by[m]['gain_evals']:,} evals" for m in order],
            textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.2f} s<extra></extra>"))
        fig.update_xaxes(title="wall time (s)", range=[0, nv["time_s"] * 1.45])
        fig.update_layout(title=dict(text="Wall time on this laptop", font_size=14), bargap=0.35)
        st.plotly_chart(ui.plotly_layout(fig, height=300, legend_below=False), config={"displayModeBar": False})
    with right:
        same = {m: len(set(by[m]["indices"].tolist()) & set(nv["indices"].tolist())) for m in D.RACE_METHODS}
        st.dataframe(pd.DataFrame([{"Method": NAMES[m], "Time (s)": by[m]["time_s"],
                                    "Gain evals": by[m]["gain_evals"], "f(S)": by[m]["value"],
                                    "Same picks as naive": f"{same[m]}/{inst.budget}"} for m in D.RACE_METHODS]),
                     hide_index=True, column_config={"Time (s)": st.column_config.NumberColumn(format="%.2f"),
                                                     "Gain evals": st.column_config.NumberColumn(format="%d"),
                                                     "f(S)": st.column_config.NumberColumn(format="%.6f")})

st.markdown("**At larger pool sizes** (Module 7, synthetic 512-d data, median of 3 runs)")
fig_path = ui.FIGURES / "runtime_scaling.png"
if fig_path.exists():
    st.image(str(fig_path), width=900)

ui.takeaway("Lazy greedy gives exactly the same batch as naive greedy at a small fraction of the cost, because "
            "submodularity means an old gain is always an upper bound on the new one.")
ui.how_it_works(r"""
- **Naive**: every step evaluates the marginal gain of all remaining images: about $N \cdot B$ evaluations.
- **Lazy** (Minoux 1978): keep a max-heap of previously computed gains. By submodularity a gain can only shrink
  as the batch grows, so a stale gain is an upper bound; re-evaluate only the top of the heap until it stays on
  top. Same result as naive, far fewer evaluations.
- **Stochastic** (Mirzasoleiman et al. 2015): each step evaluates a random sample of
  $R = \lceil (N/B) \ln(1/\varepsilon) \rceil$ images; $(1 - 1/e - \varepsilon)$ guarantee in expectation.
- Naive time includes building the $N \times N$ similarity matrix; lazy and stochastic compute similarity
  columns on demand.
""")
