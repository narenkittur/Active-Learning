import plotly.graph_objects as go
import streamlit as st

from src import demo_core as D
from src import demo_ui as ui

inst = ui.instance(ui.seed())
counts = D.corruption_counts(inst)
n = inst.n

ui.header(1, "The pool", f"We have {n:,} unlabelled leaf photos and can afford to label only {inst.budget}. Which ones?")
ui.metric_row([
    ("Unlabelled pool", f"{n:,}"),
    ("Clean", f"{counts['clean'] / n:.0%}"),
    ("Corrupted", f"{1 - counts['clean'] / n:.0%}", "Brightness, blur or occlusion at severity 1-3, as in the field."),
    ("Labels per round", f"{inst.budget}", "An expert labels this many images per round; 5 rounds in total."),
])

left, right = st.columns([3, 1], gap="large")
with left:
    top = st.columns([4, 1])
    top[0].markdown("**A random sample of the pool**, exactly as the model sees it")
    top[1].button("Shuffle", icon=":material/shuffle:", on_click=ui.bump, args=("shuffle",), width="stretch")
    sample = D.sample_positions(inst, 12, ui.seed(), ui.counter("shuffle"))
    pos = inst.pool_positions[sample]
    ui.image_grid(pos, [ui.images().tag(p) for p in pos], cols=6)

with right:
    st.markdown("**What the pool contains**")
    types = D.CORRUPTION_TYPES
    fig = go.Figure(go.Bar(x=[counts[t] for t in types], y=types, orientation="h",
                           marker_color=[ui.CORRUPTION_COLORS[t] for t in types],
                           text=[f"{counts[t]:,}" for t in types], textposition="outside",
                           hovertemplate="%{y}: %{x:,} images<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(showgrid=False, visible=False, range=[0, max(counts.values()) * 1.3])
    st.plotly_chart(ui.plotly_layout(fig, height=260, legend_below=False), config={"displayModeBar": False})

ui.takeaway("Labelling is the expensive step. Picking the right 100 images matters more than picking many: "
            "the goal is images the model gets wrong now, and that also cover the variety of the pool.")
ui.how_it_works(f"""
- 10 tomato classes (9 diseases + healthy) from PlantVillage, non-augmented release.
- The pool is fixed for every experiment (`split_seed: 0`). {counts['clean']:,} images are clean; the rest carry one
  **probing** corruption (brightness, blur or occlusion, severity 1-3), recorded in `data/manifest.json`.
- Corruptions are applied on load to the original `uint8` image, before normalisation.
- Held-out corruptions (severity 4, motion blur, Gaussian noise) appear only in the test sets.
""")
