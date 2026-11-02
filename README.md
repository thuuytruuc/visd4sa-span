# ViSD4SA-Span

Aspect-based opinion span detection for Vietnamese phone reviews (UIT-ViSD4SA).
NLP course project, HK1 2026–2027, HCMUT. Full specification: [docs/project-spec.md](docs/project-spec.md). Implementation plan: [docs/implementation-plan.md](docs/implementation-plan.md).

Given a review, the system outputs opinion spans `[start, end)` labelled `ASPECT#POLARITY`
(10 aspects × 3 polarities), using a two-stage design:

| System | Stage 1: span + aspect (BIO tagging) | Stage 2: polarity per span |
|---|---|---|
| **SYS-ML** | CRF + hand-crafted features | Logistic Regression + TF-IDF |
| **SYS-DL** | PhoBERT token classification | PhoBERT sequence classification |

## Setup

Python 3.10 and a Java JDK (21 recommended, for `py_vncorenlp`). `torch` is installed separately because the build depends on the machine:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch==2.14.1        # laptop (CPU)
pip install -r requirements.txt
python scripts/setup_vncorenlp.py
python scripts/check_env.py
```

On macOS, `src/data/segment.py` picks JDK 21 automatically when `JAVA_HOME` is unset.

Preprocessing, the ML system and the demo run on a laptop (tested: MacBook Air M2, 16 GB). PhoBERT training runs on a rented GPU (EzyCloudX, 1× RTX 3080 10 GB). On a fresh container:

```bash
bash scripts/setup_gpu.sh && source /root/venv/bin/activate
```

See spec §8.1 and Phase 1b of the [implementation plan](docs/implementation-plan.md).

## Data

The dataset is **not** included in this repo (it has no license file). Download it at the pinned commit and verify checksums:

```bash
bash scripts/00_download_data.sh
```

## Pipeline

```bash
python scripts/01_validate.py          # schema check, sort spans, clip out-of-bounds offsets
python scripts/02_to_bio.py            # aligned tokenization + BIO
python scripts/03_preprocess.py        # NFC + word segmentation
python scripts/04_train_stage1.py --model crf|phobert
python scripts/05_train_stage2.py --model majority|lr|phobert
python scripts/06_evaluate.py          # exact/partial/triple F1, confusion matrices, LaTeX tables
python scripts/07_error_sample.py      # sample dev errors for manual analysis
```

## Tests

```bash
pytest
```

## Web demo (local only)

```bash
streamlit run app/streamlit_app.py
```

## Layout

```
configs/    YAML experiment configs (seeds, hyperparameters)
scripts/    numbered pipeline entry points
src/        data/, features/, models/, pipeline/, eval/
tests/      pytest unit tests
app/        Streamlit demo
report/     LaTeX report (English)
reports/    generated results, tables, figures, error samples
data/       downloaded dataset (git-ignored)
```

## Citation

Thanh, K. N. T., et al. (2021). *Span Detection for Aspect-Based Sentiment Analysis in Vietnamese*. PACLIC 35, 318–328. https://aclanthology.org/2021.paclic-1.34
