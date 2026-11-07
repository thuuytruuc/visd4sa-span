"""Local Streamlit demo: highlight aspect opinion spans with SYS-ML or SYS-DL (spec §5.7).

Run: streamlit run app/streamlit_app.py
"""
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import NamedTuple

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


class LoadedSystem(NamedTuple):
    models: pipeline.MLModels
    load_seconds: float
    version: str  # unique per load, so predictions cached for older models are never reused
    lock: threading.Lock  # the models are shared by all sessions; crfsuite taggers are not thread-safe


@st.cache_resource(show_spinner="Loading models...")
def load_system(system: str) -> LoadedSystem:
    """Read a system's models once per server process.

    This cache owns the models and they are passed to predict(), so "Clear cache" really rereads
    the checkpoints and the pipeline's own process-wide cache is never touched.
    """
    if system != "ml":
        raise NotImplementedError("SYS-DL is not trained yet (Phases 6-7).")
    start = time.perf_counter()
    models = pipeline.read_ml()
    return LoadedSystem(models, time.perf_counter() - start, uuid.uuid4().hex, threading.Lock())


@st.cache_data(show_spinner=False, max_entries=256)
def run_prediction(text: str, system: str, model_version: str, _loaded: LoadedSystem) -> tuple[list[list], float]:
    """Spans and inference time (ms) for one comment, so reruns from other widgets reuse them.

    Keyed on `model_version` too: reloaded models never reuse predictions from the old ones.
    """
    with _loaded.lock:
        start = time.perf_counter()
        spans = pipeline.predict(text, system=system, models=_loaded.models)
        return spans, (time.perf_counter() - start) * 1000


@st.cache_data(show_spinner=False, max_entries=4)
def _examples(stamp: float | None) -> list[dict]:
    return load_examples()


def examples() -> list[dict]:
    """Test examples, reread when test.jsonl appears or changes (keyed on its modification time)."""
    try:
        stamp = TEST_PATH.stat().st_mtime
    except FileNotFoundError:  # not built yet, or being rewritten right now
        stamp = None
    return _examples(stamp)


def use_example() -> None:
    """The option is the comment itself, so the text box gets exactly what the dropdown showed."""
    if st.session_state.example is not None:
        st.session_state.text = st.session_state.example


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
        options=[ex["text"] for ex in exs],  # texts are unique (load_examples)
        index=None,
        format_func=lambda t: t[:90] + ("…" if len(t) > 90 else ""),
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
    loaded = load_system(system)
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
    spans, elapsed_ms = run_prediction(text, system, loaded.version, loaded)
except Exception as err:
    st.error(f"Prediction failed: {type(err).__name__}: {err}")
    st.stop()

rows = summary_rows(text, spans)

st.subheader("Prediction")
st.html(highlight_html(text, spans))
c1, c2, c3 = st.columns(3)
c1.metric("Spans", len(rows))
c2.metric("Inference time", f"{elapsed_ms:.1f} ms")
c3.metric("Model load (once)", f"{loaded.load_seconds:.2f} s")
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
