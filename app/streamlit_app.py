"""Local Streamlit demo: highlight aspect opinion spans with SYS-ML or SYS-DL (spec §5.7).

Run: streamlit run app/streamlit_app.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.pipeline import predict as pipeline  # noqa: E402
from src.pipeline.render import highlight_html, legend_html, load_examples, summary_rows  # noqa: E402

SYSTEMS = {
    "SYS-ML: CRF + TF-IDF/LR": "ml",
    "SYS-DL: PhoBERT + PhoBERT": "dl",
}


@st.cache_resource(show_spinner="Loading models...")
def load_system(system: str) -> float:
    """Load a system's models once per server process; returns the load time in seconds."""
    start = time.perf_counter()
    if system == "ml":
        pipeline.load_ml()
    else:
        raise NotImplementedError("SYS-DL is not trained yet (Phases 6-7).")
    return time.perf_counter() - start


@st.cache_data(show_spinner=False)
def examples() -> list[dict]:
    return load_examples()


def use_example() -> None:
    choice = st.session_state.example
    if choice is not None:
        st.session_state.text = examples()[choice]["text"]


st.set_page_config(page_title="ViSD4SA-Span", layout="wide")
st.title("ViSD4SA-Span demo")
st.caption("Aspect-based opinion span detection for Vietnamese phone reviews. "
           "Each predicted span is coloured by polarity and tagged with its aspect.")

with st.sidebar:
    system_name = st.radio("System", list(SYSTEMS))
    system = SYSTEMS[system_name]
    show_gold = st.checkbox("Show gold labels for test examples", value=True)
    st.markdown(legend_html(), unsafe_allow_html=True)

exs = examples()
if exs:
    st.selectbox(
        "Example comments from the test split",
        options=range(len(exs)),
        index=None,
        format_func=lambda i: exs[i]["text"][:90] + ("…" if len(exs[i]["text"]) > 90 else ""),
        key="example",
        on_change=use_example,
        placeholder="Pick an example or type your own below",
    )
else:
    st.caption("No examples: `data/raw/test.jsonl` not found (run `bash scripts/00_download_data.sh`).")

text = st.text_area("Comment", key="text", height=120, placeholder="Nhập bình luận về điện thoại...")

if not text.strip():
    st.info("Enter a comment or pick an example.")
    st.stop()

try:
    load_seconds = load_system(system)
except NotImplementedError as err:
    st.warning(f"{system_name} is not available yet: {err} Choose SYS-ML.")
    st.stop()
except FileNotFoundError as err:
    st.error(f"Missing checkpoint: {err}. Train the models first (see README).")
    st.stop()

start = time.perf_counter()
spans = pipeline.predict(text, system=system)
elapsed_ms = (time.perf_counter() - start) * 1000

st.subheader("Prediction")
st.markdown(highlight_html(text, spans), unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
c1.metric("Spans", len(spans))
c2.metric("Inference time", f"{elapsed_ms:.1f} ms")
c3.metric("Model load (once)", f"{load_seconds:.2f} s")

rows = summary_rows(text, spans)
if rows:
    st.dataframe(rows, column_order=["aspect", "polarity", "excerpt", "start", "end"],
                 hide_index=True)
else:
    st.caption("No opinion spans found.")

gold = next((ex["labels"] for ex in exs if ex["text"] == text), None)
if show_gold and gold is not None:
    st.subheader("Gold labels")
    st.markdown(highlight_html(text, gold), unsafe_allow_html=True)
    st.dataframe(summary_rows(text, gold), column_order=["aspect", "polarity", "excerpt", "start", "end"],
                 hide_index=True)

with st.expander("Raw output (dataset format)"):
    st.json(spans)
