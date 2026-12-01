import math

import plotly.graph_objects as go
import streamlit as st

from src import demo_core as D
from src import demo_ui as ui
from src.plotting import METHOD_COLORS

inst = ui.instance(ui.seed())


@st.cache_data(show_spinner="Checking every possible subset ...")
def solve(seed_: int, n: int, b: int, instance: int) -> dict:
    out = D.guarantee(ui.instance(seed_), n, b, instance)
    return {k: v for k, v in out.items() if k not in ("opt_indices", "greedy_indices")}


ui.header(5, "The guarantee", "How close does greedy get to the best possible batch?")

c1, c2, c3 = st.columns([2, 2, 1.4], gap="medium")
n = c1.select_slider("Images in the small problem", [20, 25, 30, 35, 40], value=30, key="g_n")
b = c2.select_slider("Images to pick", [3, 4, 5], value=5, key="g_b")
with c3:
    st.write("")
    st.button("New random instance", icon=":material/casino:", on_click=ui.bump, args=("g_inst",), width="stretch")

res = solve(ui.seed(), n, b, ui.counter("g_inst"))
r = res["ratio"]
ui.metric_row([
    ("Subsets checked by brute force", f"{res['subsets']:,}", f"All C({n}, {b}) possible batches."),
    ("Brute force time", f"{res['time_opt_s']:.2f} s"),
    ("Greedy time", f"{res['time_greedy_s'] * 1000:.1f} ms", f"{res['gain_evals_greedy']} gain evaluations."),
    ("Greedy / optimum", f"{r['greedy']:.1%}", "Gain over f(∅), as a share of the best possible gain."),
])

left, right = st.columns([1.3, 1], gap="large")
with left:
    names = {"greedy": "Greedy (lazy)", "stochastic": "Stochastic greedy (mean of 10)",
             "random": "Random batch (mean of 200)"}
    colors = {"greedy": METHOD_COLORS["lazy"], "stochastic": METHOD_COLORS["stochastic"],
              "random": METHOD_COLORS["random"]}
    order = ["random", "stochastic", "greedy"]
    fig = go.Figure(go.Bar(x=[r[k] * 100 for k in order], y=[names[k] for k in order], orientation="h",
                           marker_color=[colors[k] for k in order], text=[f"  {r[k]:.1%}" for k in order],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}% of the optimum<extra></extra>"))
    fig.add_vline(x=D.BOUND * 100, line_dash="dash", line_color="#666666",
                  annotation_text="guarantee 63.2% (1 − 1/e)", annotation_position="top")
    fig.add_vline(x=100, line_color="#191919", line_width=1,
                  annotation_text="optimum", annotation_position="top right")
    fig.update_xaxes(title="share of the optimal gain (%)", range=[0, 118])
    fig.update_layout(title=dict(text=f"Pick {b} of {n} images: methods vs the exact optimum", font_size=14),
                      bargap=0.35)
    st.plotly_chart(ui.plotly_layout(fig, height=320, legend_below=False), config={"displayModeBar": False})
with right:
    st.markdown("**Over 100 instances** (Module 7: 50 from real scores, 50 synthetic)")
    fig_path = ui.FIGURES / "approx_ratio.png"
    if fig_path.exists():
        st.image(str(fig_path), width="stretch")

ui.takeaway(f"Theory promises at least 63% of the optimum. In practice greedy reaches {r['greedy']:.0%} here, "
            f"while brute force had to check {res['subsets']:,} batches. For the real problem (pick 100 of 3,000) "
            f"brute force would need about 10^{math.log10(math.comb(3000, 100)):.0f} checks.")
ui.how_it_works(r"""
- Choosing the best batch is **NP-hard**: max-coverage is the special case where similarity is 0 or 1.
- $f$ is **monotone** (adding an image never lowers it) and **submodular** (diminishing returns).
- For such functions greedy satisfies
  $f(S_{greedy}) - f(\emptyset) \ge (1 - 1/e)\,(\mathrm{OPT} - f(\emptyset))$ (Nemhauser, Wolsey & Fisher, 1978).
  The bound is stated on the gain because $f(\emptyset) = F(L)$ is not zero.
- Each small instance is a random subset of the real pool with the real labelled set; α is that instance's
  equal-potential α.
""")
