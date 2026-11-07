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
    """Load a system's models once per server process; returns the load time in seconds.

    Streamlit's cache decides the lifetime: the pipeline's own lru_cache is cleared first, so
    "Clear cache" really reloads the checkpoints and the reported load time is real.
    """
    start = time.perf_counter()
    if system == "ml":
        pipeline.load_ml.cache_clear()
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


def text_edited() -> None:
    """Typing in the box deselects the example, so picking the same example again restores it."""
    st.session_state.example = None


st.set_page_config(page_title="ViSD4SA-Span", layout="wide")
st.title("ViSD4SA-Span demo")
st.caption("Aspect-based opinion span detection for Vietnamese phone reviews. "
           "Each predicted span is coloured by polarity and tagged with its aspect.")

with st.sidebar:
    system_name = st.radio("System", list(SYSTEMS))
    system = SYSTEMS[system_name]
    show_gold = st.checkbox("Show gold labels for test examples", value=True)
    st.html(legend_html())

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
    st.caption("No examples: `data/processed/test.jsonl` not found (run scripts 00–03, see README).")

text = st.text_area("Comment", key="text", height=120, on_change=text_edited,
                    placeholder="Nhập bình luận về điện thoại...")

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

rows = summary_rows(text, spans)

st.subheader("Prediction")
st.html(highlight_html(text, spans))
c1, c2, c3 = st.columns(3)
c1.metric("Spans", len(rows))
c2.metric("Inference time", f"{elapsed_ms:.1f} ms")
c3.metric("Model load (once)", f"{load_seconds:.2f} s")
if len(rows) < len(spans):
    st.caption(f"{len(spans) - len(rows)} predicted span(s) not shown: empty, out of range or overlapping "
               "(see raw output).")

if rows:
    st.dataframe(rows, column_order=["aspect", "polarity", "excerpt", "start", "end"],
                 hide_index=True)
else:
    st.caption("No opinion spans found.")

gold = next((ex["labels"] for ex in exs if ex["text"] == text), None)
if show_gold and gold is not None:
    st.subheader("Gold labels")
    st.html(highlight_html(text, gold))
    st.dataframe(summary_rows(text, gold), column_order=["aspect", "polarity", "excerpt", "start", "end"],
                 hide_index=True)

with st.expander("Raw output (dataset format)"):
    st.json(spans)
