import plotly.graph_objects as go
import streamlit as st

from src import demo_core as D
from src import demo_ui as ui

inst = ui.instance(ui.seed())
key = f"race_s{ui.seed()}"
NAMES = {"naive": "Naive greedy", "lazy": "Lazy greedy", "stochastic": "Stochastic greedy"}


@st.cache_data(show_spinner="Checking every possible subset ...")
def solve(seed_: int, n: int, b: int, instance: int) -> dict:
    out = D.guarantee(ui.instance(seed_), n, b, instance)
    return {k: v for k, v in out.items() if k not in ("opt_indices", "greedy_indices")}


ui.header(3, "The algorithm")

# ---------------------------------------------------------------- speed race
head, btn = st.columns([3, 1.1], vertical_alignment="bottom")
head.markdown(f"### Speed race · pick {inst.budget} of {inst.n:,} images")
run = btn.button(f"Run all three on {inst.n:,} images", type="primary", icon=":material/play_arrow:",
                 width="stretch")
if run:
    results = []
    for m in D.RACE_METHODS:
        with st.spinner(f"Running {NAMES[m].lower()} ..."):
            results.append(D.race_one(inst, m))
    st.session_state[key] = results

results = st.session_state.get(key)
order = D.RACE_METHODS[::-1]
if results:
    by = {r["method"]: r for r in results}
    times = [by[m]["time_s"] for m in order]
    text = [f"  {by[m]['time_s']:.2f} s   ·   {by[m]['gain_evals']:,} gain evaluations   ·   "
            f"f = {by[m]['value']:.5f}" for m in order]
    xmax = max(times) * 2.1
else:
    times, text, xmax = [0, 0, 0], ["  not run yet"] * 3, 20
fig = go.Figure(go.Bar(x=times, y=[NAMES[m] for m in order], orientation="h", width=0.55,
                       marker_color=[ui.METHOD_COLORS[m] for m in order], text=text, textposition="outside",
                       textfont=dict(size=16, color=ui.INK), cliponaxis=False,
                       hovertemplate="%{y}: %{x:.2f} s<extra></extra>"))
fig = ui.chart(fig, height=360, legend=None)
fig.update_xaxes(title="wall time on this laptop (s)", range=[0, xmax])
fig.update_yaxes(tickfont=dict(size=16, color=ui.INK), showgrid=False)
with st.container(border=True):
    st.plotly_chart(fig, config={"displayModeBar": False})

# ---------------------------------------------------------------- comparison with the optimum
st.write("")
st.markdown("### Greedy vs the exact optimum")
with st.container(border=True):
    c1, c2, c3 = st.columns([2, 2, 1.2], gap="large", vertical_alignment="bottom")
    n = c1.select_slider("Images in the small problem", [20, 25, 30, 35, 40], value=30, key="g_n")
    b = c2.select_slider("Images to pick", [3, 4, 5], value=5, key="g_b")
    c3.button("New random instance", icon=":material/casino:", on_click=ui.bump, args=("g_inst",), width="stretch")

    res = solve(ui.seed(), n, b, ui.counter("g_inst"))
    r = res["ratio"]
    names = {"greedy": "Greedy (lazy)", "stochastic": "Stochastic greedy", "random": "Random batch"}
    colors = {"greedy": ui.METHOD_COLORS["lazy"], "stochastic": ui.METHOD_COLORS["stochastic"],
              "random": ui.METHOD_COLORS["random"]}
    keys = ["random", "stochastic", "greedy"]
    fig = go.Figure(go.Bar(x=[r[k] * 100 for k in keys], y=[names[k] for k in keys], orientation="h", width=0.55,
                           marker_color=[colors[k] for k in keys], text=[f"{r[k]:.1%}  " for k in keys],
                           textposition="inside", insidetextanchor="end",
                           textfont=dict(size=17, color="#ffffff"), cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}% of the optimum<extra></extra>"))
    fig.add_vline(x=D.BOUND * 100, line_dash="dash", line_color=ui.INK_2, line_width=2,
                  annotation_text="guarantee 63.2% (1 − 1/e)", annotation_position="top",
                  annotation_font=dict(size=14, color=ui.INK_2))
    fig.add_vline(x=100, line_color=ui.INK, line_width=2, annotation_text="optimum",
                  annotation_position="top right", annotation_font=dict(size=14, color=ui.INK))
    fig = ui.chart(fig, height=380, legend=None)
    fig.update_xaxes(title="share of the best possible gain (%)", range=[0, 112])
    fig.update_yaxes(tickfont=dict(size=16, color=ui.INK), showgrid=False)
    fig.update_layout(margin=dict(t=60), title=dict(
        text=f"Pick {b} of {n}: brute force checked {res['subsets']:,} batches in {res['time_opt_s']:.2f} s; "
             f"greedy took {res['time_greedy_s'] * 1000:.1f} ms", font=dict(size=15, color=ui.INK_2), x=0, y=0.98))
    st.plotly_chart(fig, config={"displayModeBar": False})
