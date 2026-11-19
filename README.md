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

Preprocessing, the ML system and the demo run on a laptop (MacBook Air M2, 16 GB). Both PhoBERT stages were trained on Windows 11 with an RTX 5060 Ti 16 GB, Python 3.10.21, torch 2.14.1+cu130 and CUDA FP16, three seeds each (42, 1234, 2026).

The RTX 3080 EzyCloudX instance was the original cloud plan; historical setup/smoke-test notes are not a completed RTX 3080 E1 baseline. The following legacy container setup remains available:

```bash
bash scripts/setup_gpu.sh && source /root/venv/bin/activate
```

See spec §8.1 and Phase 1b of the [implementation plan](docs/implementation-plan.md) for that historical cloud option. Windows installs torch separately from the official cu130 index:

```powershell
.\.venv\Scripts\python.exe -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu130
```

## Results

Test, run once with the configs and checkpoints frozen in `configs/final/` ([table](reports/tables/test_summary.csv); SYS-DL is mean ± std over 3 seeds):

| | Stage 1 exact micro F1 | Stage 2 macro F1 (gold spans) | End-to-end exact triple micro F1 |
|---|---|---|---|
| SYS-ML (CRF + LR) | 59.90 | 81.02 | 56.53 |
| SYS-DL (PhoBERT) | 59.67 ± 0.09 | 87.01 ± 0.29 | 57.00 ± 0.11 |
| Paper (BiLSTM-CRF) | 65.89 | n/a | 62.38 |

The two taggers are level on stage 1; PhoBERT is clearly better at polarity and slightly better end to end. Dev results, the ablation (E5), the class-weight check (E6), oracle vs pipeline (E7) and the error analysis are in `reports/tables/` and the report.

Limitations of the data, kept as published: one dev comment and two test comments also appear verbatim in train, and train has four extra copies of repeated texts (`reports/data_validation.json`, `duplicates`).

Provenance of the first PhoBERT stage-1 runs (E1): they were trained from `a9ff458…-dirty`, whose source is committed as `d99b0184` and linked in [the provenance manifest](reports/e1_source_provenance.json). `python reports/reproducibility/verify_e1.py` checks that source and its results with only the standard library and Git. See also the [GPU audit](reports/local_gpu_training_audit.md) and [convergence notes](docs/phase6-e1-findings.md).

Checkpoints, data, logs and `.venv` are not in Git.

## Data

The dataset is **not** included in this repo (it has no license file). Download it at the pinned commit and verify checksums:

```bash
bash scripts/00_download_data.sh
```

## Pipeline

Preprocessing (laptop; step 03 needs Java and VnCoreNLP):

```bash
python scripts/01_validate.py          # schema check, sort spans, clip out-of-bounds offsets, duplicate texts
python scripts/02_to_bio.py            # aligned tokenization + BIO
python scripts/03_preprocess.py        # NFC + word segmentation
```

SYS-ML, trained and evaluated on dev (laptop):

```bash
python scripts/04_train_stage1.py --model crf --config configs/crf.yaml
python scripts/05_train_stage2.py --model majority --config configs/lr.yaml
python scripts/05_train_stage2.py --model lr --config configs/lr.yaml
python scripts/06_evaluate.py --system ml --split dev
python scripts/08_ablation_e5.py       # E5: CRF without each preprocessing step (about 5 min on 4 cores)
```

SYS-DL, one run per seed (42, 1234, 2026) on the GPU, then the mean ± std tables. Add `--batch-size 8 --accumulation 2` on out-of-memory errors, for every seed alike:

```bash
python scripts/04_train_stage1.py --model phobert --config configs/phobert_token.yaml --seed 42 --require-cuda
python scripts/05_train_stage2.py --model phobert --config configs/phobert_seq.yaml --seed 42 --require-cuda
python scripts/06_evaluate.py --system dl --split dev --seed 42
```

```bash
python scripts/04_train_stage1.py --model phobert --config configs/phobert_token.yaml --summarize
python scripts/05_train_stage2.py --model phobert --config configs/phobert_seq.yaml --summarize
python scripts/06_evaluate.py --system dl --split dev --summarize
```

Test is evaluated once, only with the models whose sha256 is frozen in `configs/final/checkpoints.yaml` (SYS-DL: every seed, then the summary):

```bash
python scripts/06_evaluate.py --system ml --split test --confirm-test
python scripts/06_evaluate.py --system dl --split test --seed 42 --confirm-test
python scripts/06_evaluate.py --system dl --split test --summarize --confirm-test
python scripts/09_figures.py           # test summary table, per-aspect F1 and E5 figures
```

Error analysis on dev: sample 50 errors per system, label the `manual_type` column of each CSV by hand, then count the labels. The labelled CSVs quote the dataset, so they are git-ignored.

```bash
python scripts/07_error_sample.py --system ml
python scripts/07_error_sample.py --system dl
python scripts/07_error_sample.py --tabulate-manual
```

## Tests

```bash
pytest tests
```

`pytest.ini` limits collection to `tests/`, so archived source snapshots under the ignored `logs/` are not collected.

## Web demo (local only)

```bash
streamlit run app/streamlit_app.py
```

![Both systems side by side](reports/figures/demo_side_by_side.png)

![The glued word nhưngPin split by P2](reports/figures/demo_glued_words.png)

Pick **SYS-ML**, **SYS-DL** or **Both, side by side** in the sidebar. Each system needs its trained models in `checkpoints/`; a system that is missing them shows what to copy, and the other one still runs.
- **SYS-ML** needs `crf.crfsuite` and `lr.joblib`, from scripts 04 and 05.
- **SYS-DL** needs `phobert_token_seed42/` and `phobert_seq_seed42/`, copied from the GPU machine (about 1 GB in all). It also needs VnCoreNLP (`python scripts/setup_vncorenlp.py`) and Java, because it segments raw text into words. PhoBERT runs on the laptop CPU: the first comment loads the models and starts the JVM, which takes several seconds, and later comments take well under a second.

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
