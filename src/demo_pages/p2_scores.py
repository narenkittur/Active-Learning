import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src import demo_core as D
from src import demo_ui as ui

inst = ui.instance(ui.seed())
U, w = inst.U, inst.w
corr = float(np.corrcoef(U, w)[0, 1])

ui.header(2, "The scores", "What does the current model (trained on the first 100 labels) know about each image?")
ui.metric_row([
    ("Mean uncertainty U", f"{U.mean():.2f}", "Normalised entropy of the prediction: 0 = certain, 1 = totally unsure."),
    ("Mean instability w", f"{w.mean():.2f}", "How much the prediction moves under small brightness / blur / occlusion "
                                              "changes (max-normalised to 1)."),
    ("Correlation U vs w", f"{corr:+.2f}", "Low: the two scores flag different images."),
    ("Training labels so far", f"{len(inst.emb_labeled)}"),
])


def strip(title: str, values: np.ndarray, name: str) -> None:
    st.markdown(f"**{title}**")
    idx = D.top_k(values, 5)
    pos = inst.pool_positions[idx]
    ui.image_grid(pos, [f"{name} = {values[i]:.2f}<br>{ui.images().tag(p)}" for i, p in zip(idx, pos)], cols=5)


left, right = st.columns(2, gap="large")
with left:
    strip("Most uncertain: the model is confused", U, "U")
with right:
    strip("Most fragile: small changes flip the prediction", w, "w")

st.markdown("")
h1, h2 = st.columns(2, gap="large")
for col, vals, name, color in ((h1, U, "Uncertainty U", ui.COLORS["uncertainty"]),
                               (h2, w, "Instability w", ui.COLORS["instability_topk"])):
    fig = go.Figure(go.Histogram(x=vals, nbinsx=40, marker_color=color, marker_line_color="#ffffff",
                                 marker_line_width=1, hovertemplate="%{x}: %{y} images<extra></extra>"))
    fig.update_layout(title=dict(text=f"{name} over the {inst.n:,} pool images", font_size=14))
    fig.update_xaxes(title=name)
    fig.update_yaxes(title="images")
    col.plotly_chart(ui.plotly_layout(fig, height=260, legend_below=False), config={"displayModeBar": False})

ui.takeaway("Two different signals: uncertainty finds images the model is confused about; instability finds "
            "images whose prediction breaks under small field-like changes. Neither one alone says how "
            "*diverse* a batch is; that is what the map on the next screen adds.")
ui.how_it_works(r"""
- **Uncertainty** $U(x) = H(p(x)) / \log K$: entropy of the softmax over $K = 10$ classes, in $[0, 1]$.
- **Instability** $w(x)$: mean KL divergence between the clean prediction and the predictions under the 9
  probing perturbations (3 types × severity 1-3), divided by its maximum over the pool.
- **Embedding** $e(x)$: the 512-d penultimate ResNet18 features, L2-normalised, used for similarity.
- All three come from one pass of the round's model and were saved on Colab; nothing is recomputed here.
""")
