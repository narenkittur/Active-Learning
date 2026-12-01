"""Live demo for the presentation (BUILD_PLAN Module 12).

    streamlit run src/demo_app.py

Runs on the laptop from files Colab already saved (results/scores, results/selected,
results/metrics) and data/. Nothing is trained. Start it before presenting: the first launch
builds the 2-D maps if results/demo/ has no cache yet (about 30 s per seed).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # `streamlit run src/demo_app.py` puts src/ on the path, not the repo root
    sys.path.insert(0, str(REPO))

import streamlit as st  # noqa: E402

from src import demo_core as D  # noqa: E402
from src import demo_ui as ui  # noqa: E402

st.set_page_config(page_title="Failure-aware active learning", page_icon=":material/eco:", layout="wide")

PAGES = Path(__file__).resolve().parent / "demo_pages"
pages = [
    st.Page(PAGES / "p1_pool.py", url_path="pool", title="1 · The pool", icon=":material/grid_view:", default=True),
    st.Page(PAGES / "p2_map.py", url_path="map", title="2 · The map", icon=":material/scatter_plot:"),
    st.Page(PAGES / "p3_algorithm.py", url_path="algorithm", title="3 · The algorithm", icon=":material/timer:"),
    st.Page(PAGES / "p4_results.py", url_path="results", title="4 · Results", icon=":material/insights:"),
]

missing = ui.missing_files()
if missing:
    st.error("The demo needs files that are not on this machine:\n\n" + "\n".join(f"- `{m}`" for m in missing))
    st.stop()

with st.sidebar:
    st.markdown("### Failure-aware active learning")
nav = st.navigation(pages, position="sidebar")
with st.sidebar:
    st.selectbox("Training seed", D.available_seeds(ui.RESULTS), key="seed",
                 help="Which Colab run's saved scores the pool, map and algorithm screens use.")

nav.run()
