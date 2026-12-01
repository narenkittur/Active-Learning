"""Live demo for the presentation (BUILD_PLAN Module 12).

    streamlit run src/demo_app.py

Runs on the laptop from files Colab already saved (results/scores, results/selected,
results/metrics, results/figures) and data/. Nothing is trained. Start it before presenting:
the first launch builds the 2-D maps if results/demo/ has no cache yet (about 30 s per seed).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # `streamlit run src/demo_app.py` puts src/ on the path, not the repo root
    sys.path.insert(0, str(REPO))

import streamlit as st  # noqa: E402

from src import demo_core as D  # noqa: E402
from src import demo_ui as ui  # noqa: E402

st.set_page_config(page_title="Failure-aware active learning", page_icon="🍅", layout="wide")

PAGES = Path(__file__).resolve().parent / "demo_pages"
pages = [
    st.Page(PAGES / "p1_pool.py", url_path="pool", title="1 · The pool", icon=":material/grid_view:", default=True),
    st.Page(PAGES / "p2_scores.py", url_path="scores", title="2 · The scores", icon=":material/speed:"),
    st.Page(PAGES / "p3_map.py", url_path="map", title="3 · The map", icon=":material/scatter_plot:"),
    st.Page(PAGES / "p4_speed.py", url_path="speed", title="4 · Speed race", icon=":material/timer:"),
    st.Page(PAGES / "p5_guarantee.py", url_path="guarantee", title="5 · Guarantee", icon=":material/verified:"),
    st.Page(PAGES / "p6_results.py", url_path="results", title="6 · Results", icon=":material/insights:"),
]

with st.sidebar:
    st.markdown("### 🍅 Failure-aware active learning")
    st.caption("Batch selection as monotone submodular maximisation, on tomato leaf images.")

missing = ui.missing_files()
if missing:
    st.error("The demo needs files that are not on this machine:\n\n" + "\n".join(f"- `{m}`" for m in missing))
    st.stop()

nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    seeds = D.available_seeds(ui.RESULTS)
    st.selectbox("Training seed", seeds, key="seed", help="Which Colab run's saved scores to use.")
    st.toggle("Presenter mode", key="presenter", help="Bigger text; hides the 'How it works' details.")
    st.divider()
    inst = ui.instance(ui.seed())
    st.caption(f"Pool **{inst.n:,}** unlabelled · labelled **{len(inst.emb_labeled)}** · budget **{inst.budget}** "
               f"per round · round 0 of seed {ui.seed()}")

nav.run()
