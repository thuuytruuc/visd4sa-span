"""Local Streamlit demo: highlight aspect opinion spans with SYS-ML, SYS-DL or both side by side (spec §5.7).

Run: streamlit run app/streamlit_app.py
"""
import sys
import threading
import time
import uuid
from contextlib import AbstractContextManager, nullcontext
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

SYSTEM_NAMES = {"ml": "SYS-ML: CRF + TF-IDF/LR", "dl": "SYS-DL: PhoBERT + PhoBERT"}
VIEWS = {
    "SYS-ML: CRF + TF-IDF/LR": ("ml",),
    "SYS-DL: PhoBERT + PhoBERT": ("dl",),
    "Both, side by side": ("ml", "dl"),
}
# SYS-DL's checkpoints: E7 pairs stage-1 seed i with stage-2 seed i; the demo shows the first seed's pair.
DL_SEED = 42


class LoadedSystem(NamedTuple):
    system: str  # "ml" or "dl": what `models` are for
    models: pipeline.MLModels | pipeline.DLModels
    load_seconds: float
    version: str  # unique per load: run_prediction's cache key, so older models' predictions are never reused
    # SYS-DL: one prediction at a time, since sessions share torch and VnCoreNLP's JVM. SYS-ML needs none
    # (CRFTagger.predict is thread-safe), so its sessions don't queue.
    lock: AbstractContextManager


@st.cache_resource(show_spinner="Loading models...")
def load_system(system: str) -> LoadedSystem:
    """Read a system's models once per server process.

    This cache owns the models and they are passed to predict(), so "Clear cache" really rereads
    the checkpoints and the pipeline's own process-wide cache is never touched. SYS-DL also starts
    VnCoreNLP's JVM here, so its first prediction is not slower than the others and a missing Java
    or VnCoreNLP shows up as a loading error.

    A failed load is not cached, so Streamlit retries it on every rerun. SYS-DL therefore starts
    VnCoreNLP before reading PhoBERT: without Java each rerun fails at once instead of rereading ~1 GB.
    """
    start = time.perf_counter()
    if system == "ml":
        return LoadedSystem(system, pipeline.read_ml(), time.perf_counter() - start, uuid.uuid4().hex, nullcontext())
    pipeline.segment_text("pin trâu")
    models = pipeline.read_dl(DL_SEED)
    return LoadedSystem(system, models, time.perf_counter() - start, uuid.uuid4().hex, threading.Lock())


def project_path(path: str) -> str:
    """`path` relative to the project, with / on every OS; other paths as given."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path


@st.cache_data(show_spinner=False, max_entries=256, hash_funcs={LoadedSystem: lambda loaded: loaded.version})
def run_prediction(text: str, loaded: LoadedSystem) -> tuple[list[list], float]:
    """Spans and inference time (ms) for one comment, so reruns from other widgets reuse them.

    `loaded` is keyed by its version: reloaded models never reuse predictions from the old ones.
    The time excludes waiting for the lock, so it is the model's own time.
    """
    with loaded.lock:
        start = time.perf_counter()
        spans = pipeline.predict(text, system=loaded.system, models=loaded.models)
        return spans, (time.perf_counter() - start) * 1000


@st.cache_data(show_spinner=False, max_entries=4)
def _examples(stamp: float | None) -> list[dict]:
    return load_examples()


def examples() -> list[dict]:
    """Test examples, reread when test.jsonl appears or changes (keyed on its modification time)."""
    try:
        stamp = TEST_PATH.stat().st_mtime
    except FileNotFoundError:  # not built yet
        stamp = None
    return _examples(stamp)


def use_example() -> None:
    """The option is the comment itself, so the text box gets exactly what the dropdown showed."""
    if st.session_state.example is not None:
        st.session_state.text = st.session_state.example


def text_edited() -> None:
    """Typing in the box deselects the example, so picking the same example again restores it."""
    st.session_state.example = None


def show_system(system: str, text: str, compact: bool) -> None:
    """One system's prediction for `text`: highlighted text, timings and the summary table.

    A system that cannot load or predict shows its error here, so the other one in a side-by-side view still runs.
    """
    name = SYSTEM_NAMES[system]
    st.subheader(name if compact else "Prediction")
    try:
        loaded = load_system(system)
    except FileNotFoundError as err:
        hint = (f"copy `checkpoints/phobert_token_seed{DL_SEED}` and `checkpoints/phobert_seq_seed{DL_SEED}` from "
                "the GPU machine, and set up VnCoreNLP (see README)" if system == "dl" else "train the models (see README)")
        st.error(f"Missing: `{project_path(str(err.filename or err))}`. To use {name}, {hint}.")
        return
    except Exception as err:  # corrupt checkpoint, library version mismatch, no Java, ...
        st.error(f"Could not load {name}: {type(err).__name__}: {err}. See README.")
        return
    try:
        spans, elapsed_ms = run_prediction(text, loaded)
    except Exception as err:
        st.error(f"Prediction failed: {type(err).__name__}: {err}")
        return

    rows = summary_rows(text, spans)
    st.html(highlight_html(text, spans))
    c1, c2, c3 = st.columns(3)
    c1.metric("Spans", len(rows))
    c2.metric("Inference time", f"{elapsed_ms:.0f} ms" if elapsed_ms >= 10 else f"{elapsed_ms:.1f} ms")
    c3.metric("Model load (once)", f"{loaded.load_seconds:.1f} s")
    if system == "dl":
        st.caption(f"PhoBERT checkpoints of seed {DL_SEED}, on {loaded.models.tagger.device.upper()}; "
                   "words segmented by VnCoreNLP.")
    if len(rows) < len(spans):
        st.caption(f"{len(spans) - len(rows)} predicted span(s) not shown: empty, out of range or overlapping "
                   "(see raw output).")
    if rows:
        st.dataframe(rows, column_order=SUMMARY_COLUMNS, hide_index=True)
    else:
        st.caption("No opinion spans found.")
    with st.expander("Raw output (dataset format)"):
        st.json(spans)


st.set_page_config(page_title="ViSD4SA-Span", layout="wide")
st.title("ViSD4SA-Span demo")
st.caption("Aspect-based opinion span detection for Vietnamese phone reviews. "
           "Each predicted span is coloured by polarity and tagged with its aspect.")

with st.sidebar:
    view = st.radio("System", list(VIEWS))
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

systems = VIEWS[view]
for column, system in zip(st.columns(len(systems)), systems):
    with column:
        show_system(system, text, compact=len(systems) > 1)

gold = next((ex["labels"] for ex in exs if ex["text"] == text), None)
if show_gold and gold is not None:
    st.subheader("Gold labels")
    st.html(highlight_html(text, gold))
    st.dataframe(summary_rows(text, gold), column_order=SUMMARY_COLUMNS, hide_index=True)
