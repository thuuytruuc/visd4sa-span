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
from src.pipeline.render import (  # noqa: E402
    SUMMARY_COLUMNS, TEST_PATH, highlight_html, legend_html, load_examples, summary_rows,
)

SYSTEMS = {
    "SYS-ML: CRF + TF-IDF/LR": "ml",
    "SYS-DL: PhoBERT + PhoBERT": "dl",
}


@st.cache_resource(show_spinner="Loading models...")
def load_system(system: str) -> tuple[tuple, float]:
    """Read a system's models once per server process; returns (models, load time in seconds).

    This cache owns the models and they are passed to predict(), so "Clear cache" really rereads
    the checkpoints and the pipeline's own process-wide cache is never touched.
    """
    if system != "ml":
        raise NotImplementedError("SYS-DL is not trained yet (Phases 6-7).")
    start = time.perf_counter()
    models = pipeline.read_ml()
    return models, time.perf_counter() - start


@st.cache_data(show_spinner=False, max_entries=256)
def run_prediction(text: str, system: str, _models: tuple) -> tuple[list[list], float]:
    """Spans and inference time (ms) for one comment, so reruns from other widgets reuse them."""
    start = time.perf_counter()
    spans = pipeline.predict(text, system=system, models=_models)
    return spans, (time.perf_counter() - start) * 1000


@st.cache_data(show_spinner=False)
def _examples(stamp: float | None) -> list[dict]:
    return load_examples()


def examples() -> list[dict]:
    """Test examples, reread when test.jsonl appears or changes (keyed on its modification time)."""
    return _examples(TEST_PATH.stat().st_mtime if TEST_PATH.exists() else None)


def use_example() -> None:
    choice, exs = st.session_state.example, examples()
    if choice is not None and choice < len(exs):
        st.session_state.text = exs[choice]["text"]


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
    models, load_seconds = load_system(system)
except NotImplementedError as err:
    st.warning(f"{system_name} is not available yet: {err} Choose SYS-ML.")
    st.stop()
except FileNotFoundError as err:
    st.error(f"Missing checkpoint: {err}. Train the models first (see README).")
    st.stop()
except Exception as err:  # corrupt checkpoint, library version mismatch, ...
    st.error(f"Could not load {system_name}: {type(err).__name__}: {err}. Retrain the models (see README).")
    st.stop()

try:
    spans, elapsed_ms = run_prediction(text, system, models)
except Exception as err:
    st.error(f"Prediction failed: {type(err).__name__}: {err}")
    st.stop()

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
    st.dataframe(rows, column_order=SUMMARY_COLUMNS, hide_index=True)
else:
    st.caption("No opinion spans found.")

gold = next((ex["labels"] for ex in exs if ex["text"] == text), None)
if show_gold and gold is not None:
    st.subheader("Gold labels")
    st.html(highlight_html(text, gold))
    st.dataframe(summary_rows(text, gold), column_order=SUMMARY_COLUMNS, hide_index=True)

with st.expander("Raw output (dataset format)"):
    st.json(spans)
