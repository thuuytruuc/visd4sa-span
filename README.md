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

Preprocessing, the ML system and the demo run on a laptop (historically tested: MacBook Air M2, 16 GB). **Completed Phase 6 E1 training ran locally on Windows 11, RTX 5060 Ti 16 GB**, Python 3.10.21, torch 2.14.1+cu130, CUDA FP16. All three seeds (42, 1234, 2026) completed eight epochs; best epoch was 8 for each. Phase 7 is intended for the same local RTX 5060 Ti unless changed later.

The RTX 3080 EzyCloudX instance was the original cloud plan; historical setup/smoke-test notes are not a completed RTX 3080 E1 baseline. The following legacy container setup remains available:

```bash
bash scripts/setup_gpu.sh && source /root/venv/bin/activate
```

See spec §8.1 and Phase 1b of the [implementation plan](docs/implementation-plan.md) for that historical cloud option. Windows installs torch separately from the official cu130 index:

```powershell
.\.venv\Scripts\python.exe -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu130
```

## Completed E1 and Phase 7 handoff

Dev exact span + aspect micro-F1: seed 42 **59.7879%**, seed 1234 **59.0803%**, seed 2026 **59.0991%**; mean **59.3225% ± 0.4032 percentage points** (sample std, n=3). Checkpoints were independently reloaded and re-evaluated. No test evaluation was run.

The historical training commit remains `a9ff458254a42209a9eaecc51aacbb21f9f36a82-dirty`; verified source is now committed as `d99b0184be10737e4b95b50bc6e1a642b7a4f51f` on `phase6-windows-fixes`. These are linked by [the provenance manifest](reports/e1_source_provenance.json), not by rewriting old run metadata.

- [Phase 7 handoff](docs/phase7-handoff.md): exact code/artifact commits, checkpoint availability and remaining implementation.
- [Convergence and research findings](docs/phase6-e1-findings.md), [GPU audit](reports/local_gpu_training_audit.md), [E1 table](reports/tables/dev_e1_stage1.csv).
- `python reports/reproducibility/verify_e1.py` checks source and results using only Python's standard library and Git, including CRLF/LF transport. It does not need data or weights, or execute training.

Under the project's descriptive mean-difference-versus-seed-std rule, there is no clear PhoBERT advantage on exact micro/macro F1 or partial micro F1; only partial macro F1 passes that rule. It is not a statistical significance test. CRF has higher exact precision; PhoBERT has higher recall. STORAGE has only 18 dev gold spans and unstable per-seed F1. The paper's test row is contextual, not a directly comparable dev result.

The official supplied split has one train/dev text overlap (and four excess duplicate train texts); this limitation is documented without changing splits. Checkpoints, data, full logs and `.venv` remain local/ignored; Git does not transfer model weights.

PhoBERT Stage 1 training/evaluation is implemented. **PhoBERT Stage 2 and full SYS-DL inference/evaluation remain unimplemented**; accepting `--model phobert` or `--system dl` does not mean those branches work yet. The error-sampling script is also a stub.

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
pytest tests
```

Scope discovery to `tests/` so archived source snapshots under ignored `logs/` are not collected. See the handoff for the verified dev-only invocation and unavailable local prerequisites.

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
