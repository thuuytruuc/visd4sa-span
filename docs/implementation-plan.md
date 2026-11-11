# ViSD4SA-Span implementation plan

This follows the §10 schedule in [project-spec.md](project-spec.md). Each phase lists its goal, tasks and a "done when" check. ⚠️ marks pitfalls the spec doesn't spell out.

**Execution update, 10/11:** Phase 6 E1 is complete on the local Windows RTX 5060 Ti 16 GB (Python 3.10.21, torch 2.14.1+cu130, FP16), three seeds × eight epochs. Phase 7 is intended for the same GPU and remains unimplemented. The original RTX 3080 cloud plan and preliminary setup/smoke notes below are history, not a completed cloud E1 baseline. See [findings](phase6-e1-findings.md) and [handoff](phase7-handoff.md).

## Rules for every phase
- **Dev results must come from inference mode.** Cutting tokens at span boundaries uses gold labels, so it is only for building training labels and gold spans. Whenever you predict on dev or test, tokenize with the regex and glued-word rules only (§5.2), then compare by character offsets. Otherwise the gold labels leak into the results.
- **Log every run.** Add a small helper (`src/utils.py`) with `set_seed()` and `save_run(config, metrics)`. It writes the config, `git rev-parse HEAD`, the seed and the metrics to `reports/results/<exp>_<model>_<split>_<seed>.json`. Every later table is generated from these files.
- **Work on branches and merge through PRs**, even with two people. It keeps `main` runnable.

---

## Phase 1: Environment and data foundation (Mon 02/11 – Tue 03/11)
**Original Phase 1 goal:** the laptop and the rented GPU both run the versions fixed in spec §8, plus validated data turned into BIO tags with a round-trip check. The cloud setup notes describe the original plan; the completed E1 environment is the local cu130 setup recorded above.

**Status:**
- GPU environment smoke-tested on 02/11 (PhoBERT ran on the RTX 3080; spec §10).
- Laptop environment and the data foundation are due 03/11.

### Originally planned work allocation (cloud history; superseded for E1)
| Work | Laptop (MacBook Air M2, 16 GB RAM, 512 GB SSD) | EzyCloudX (1× RTX 3080 10 GB, rented by the hour) |
|---|---|---|
| Data pipeline `01`–`03`, including VnCoreNLP segmentation | ✅ | – |
| CRF, LR, majority baseline, evaluation, tests | ✅ | – |
| Debugging the PhoBERT scripts (`--limit`, 1 epoch) | ✅ CPU | – |
| PhoBERT training (2 stages × 3 seeds) | – | ✅ |
| PhoBERT dev/test predictions | CPU, if fast enough | ✅ otherwise |
| Streamlit demo, including PhoBERT inference | ✅ CPU | – |

- **The GPU box never needs Java.** `03_preprocess.py` runs on the laptop and stores two segmentations: the training one (cut at gold span boundaries) and the inference-mode one for dev/test (no cuts). Upload that file with `scp`.
- **Billing is in prepaid 1-hour cycles** (spec §8.1), so debug on the laptop first and fill each rented hour with queued jobs (for example 3 seeds back to back).
- Comparability requires the same GPU type across seeds within each experiment. Actual E1 uses RTX 5060 Ti for all three seeds; Phase 7 is intended for that GPU too. The RTX 3080 allocation in this historical table did not produce the published E1.

### Fixed versions (spec §8)
| Package | Version | Notes |
|---|---|---|
| Python | 3.10.21 for E1 | Windows local `.venv`; Mac development uses Python 3.10 |
| `torch` | 2.14.1 | Actual E1 GPU: `+cu130`; original cloud plan: `+cu126`; Mac: appropriate CPU wheel. **Not in `requirements.txt`** |
| `transformers` | 5.20.2 | the newest version that supports Python 3.10 |
| Everything else | in `requirements.txt` | the newest release that supports Python 3.10 (checked on PyPI 03/11) |

Packages that had to go back to older versions for Python 3.10:

| Package | Pinned for 3.10 | Newest overall |
|---|---|---|
| scikit-learn | 1.7.2 | 1.9.1 |
| numpy | 2.2.6 | 2.5.4 |
| pandas | 2.3.3 | 3.1.0 |
| pyjnius | 1.7.0 | 1.9.0 |
| streamlit | 1.65.0 | 1.66.1 |
| matplotlib | 3.10.9 | 3.11.2 |

### 1a. Laptop setup
Already installed: Temurin JDK 21 and 23 (both arm64); Homebrew Python 3.10.

1. **Python 3.10 venv:**
   ```bash
   /opt/homebrew/bin/python3.10 -m venv .venv && source .venv/bin/activate
   pip install -U pip
   pip install torch==2.14.1
   pip install -r requirements.txt
   ```
   ⚠️ **SciPy on Apple Silicon:** SciPy 1.15.3 is the newest release for Python 3.10. On recent macOS, its `macosx_14_0_arm64` wheel fails to load (`_spropack`, "`__thread_bss` ... zero-fill section"), which breaks scikit-learn. `requirements.txt` therefore pins the `macosx_12_0_arm64` wheel (OpenBLAS build) for macOS arm64 only; Linux uses the normal `scipy==1.15.3`.

   Checked 03/11: `check_env.py` passes on CPU (fp32 training step at 16 × 256: 5.04 s), and VnCoreNLP works. That is fine for `--limit` debug runs, too slow for full training.
2. **Java:** nothing to do. `src/data/segment.py` sets `JAVA_HOME` to JDK 21 on macOS when it is unset.
3. **VnCoreNLP:** `python scripts/setup_vncorenlp.py` downloads only the jar and the word-segmenter files (28 MB, git-ignored), then segments a test sentence.
   - ⚠️ `py_vncorenlp` changes the working directory when it loads, so the wrapper restores it.
   - ⚠️ The JVM can start only once per process, so the wrapper keeps one instance.
4. **`src/utils.py`:**
   - `get_device()` returns `cuda` if available, otherwise `cpu`. The spec runs laptop PhoBERT on CPU. Pass `allow_mps=True` only for a quick local experiment; MPS results never go in the report.
   - `set_seed()` and `save_run()`, as described in the rules above.
5. **`scripts/check_env.py`** (laptop and GPU). It prints:
   - Python, `torch` and `transformers` versions; the device and GPU name
   - whether the `vinai/phobert-base` tokenizer is fast or slow (it is slow, so Phase 6 aligns word by word)
   - one fp16 training step at the worst-case shape of 16 × 256, plus peak VRAM on CUDA; this predicts whether batch 16 fits in 10 GB
   - a VnCoreNLP test, if it is installed

   On the laptop, `--skip-phobert` makes it a quick check.
6. **16 GB RAM budget.** The VnCoreNLP JVM takes ≤2 GB and each PhoBERT model about 0.6 GB in fp32 (about 1.2 GB for SYS-DL), so the demo fits easily. For the CRF grid search, run configs one at a time (or `n_jobs` ≤ 4) and close heavy apps.

### 1b. Original EzyCloudX GPU setup (historical option, not actual E1)
1. **`scripts/setup_gpu.sh`** (in the repo). Run it on every new container: `bash scripts/setup_gpu.sh && source /root/venv/bin/activate`. It:
   - creates `/root/venv` from the image's Python 3.10, keeping it apart from the image's old conda environment (torch 2.2.1, pip 23, old brotli/zstandard, mismatched torchvision)
   - upgrades pip, installs `torch==2.14.1` from the cu126 index, then `requirements.txt`
   - installs `tmux`
   - runs `check_env.py` (CUDA, PhoBERT, fp16 step, peak VRAM)
   - writes `reports/env.txt` (GPU, driver, versions, commit)
2. **Code: `git clone` the private repo** (spec §8.1).
   - Don't put your main GitHub token on a rented machine. Create a **fine-grained personal access token** limited to `thuuytruuc/visd4sa-span`, read-only (Contents: Read), expiring 2026-11-16.
   - Paste it when `git clone https://github.com/thuuytruuc/visd4sa-span.git` asks for a password. Without a credential helper, git doesn't save it.
3. **Data:** `scp` `data/processed/` from the laptop. Raw data is only needed for evaluation; get it on the box with `bash scripts/00_download_data.sh`.
4. **10 GB VRAM** (spec §5.5):
   - always `fp16=True` with dynamic padding
   - start at batch 16; if it runs out of memory, use batch 8 × `gradient_accumulation_steps=2`
   - record the configuration you actually used in the report
5. **Each rental:**
   - run jobs in `tmux`, logging to `logs/`
   - set a timer for the 1-hour cycle
   - download `reports/results/`, `logs/`, `reports/env.txt` and the best checkpoint per stage, and **check them on the laptop before deleting the container**
   - Q10 (are stopped containers billed, and is their data kept?) is still open; until EzyCloudX answers, delete the container between days

### 1c. Data foundation (laptop)
1. **`src/data/validate.py`**
   - `load_jsonl`, a schema check (allowed labels = the 30 combined labels), sort spans by start (Q-5), clip `end` to `len(text)` (Q-2), drop spans that end up empty.
   - Counters Q-1 to Q-6, written to `reports/data_validation.json`. Cleaned data goes to `data/interim/{split}.jsonl`.
   - ⚠️ Also strip leading and trailing whitespace from each gold span and count how often that happens (part of P3). Tokens never include whitespace, so without this the round-trip check fails for no real reason.
2. **`src/data/tokenize.py`**
   - `tokenize(text, cut_points=None) -> list[(tok, start, end)]`.
   - ⚠️ Use the `regex` module (`\p{L}\p{M}\p{N}`) or include combining marks `̀-ͯ` in the word class. 331 comments mix Unicode forms (Q-4), and a plain `\w` can split a syllable at a combining accent.
   - Emoji and punctuation each become a single token. Keep multi-codepoint emoji (ZWJ sequences, skin tones, variation selectors) as one token.
   - Glued-word split rules:
     - lower→Upper (`tốtPin`)
     - Upper→Upper+lower (`OKPin` → `OK|Pin`). Lower→Upper alone does **not** split `OKPin`.
   - Unit-test brand names like `iPhone`: decide whether to split them or keep a small whitelist, and apply the same rule everywhere.
3. **`src/data/to_bio.py`**
   - `spans_to_bio(tokens, spans)` and `bio_to_spans(tokens, tags)`. The second returns char offsets: the start of the first token and the end of the last.
   - BIO repair: an `I-X` after `O` or after a different aspect starts a new span.
   - Q-3b boundary snapping: snap only when the boundary falls inside a letter run, the cut-off fragment is ≤2 characters, and the boundary is **not** at a case change (a case change means a lost newline, which is Q-3a and should stay as is). Count every snap.
4. **`scripts/01_validate.py`, `02_to_bio.py`** write `data/interim/{split}.bio.jsonl` with tokens, offsets and tags.
5. **Tests**
   - `test_tokenize.py`: forced cuts, `OKPin`, emoji, combining marks.
   - `test_to_bio.py`: hand-written cases, plus a round trip over all of train/dev/test that is skipped if `data/raw` is missing.

**Results (03/11), reproduced by `01_validate.py` and `02_to_bio.py`:**
| Check | Train | Dev | Test | Total | Spec |
|---|---|---|---|---|---|
| Comments / spans | 7,785 / 24,771 | 1,112 / 3,582 | 2,225 / 7,043 | 11,122 / 35,396 | ✅ same |
| §3.3 statistics (lengths, coverage, aspects, polarities, no-diacritic comments) | | | | | ✅ all identical |
| Q-1 overlapping pairs | 0 | 0 | 0 | 0 | ✅ |
| Q-2 out-of-bounds ends clipped | 81 | 14 | 27 | 122 | ✅ |
| Q-4 non-NFC comments | 227 | 33 | 71 | 331 | ✅ |
| Q-5 comments with unsorted labels | 471 | 69 | 147 | 687 | (not in spec) |
| P3 spans with surrounding whitespace trimmed | 923 | 144 | 215 | 1,282 | (not in spec) |
| Q-3 spans with a mid-word boundary | 720 | 104 | 200 | **1,024** | ✅ (spec updated from ~1,141) |
| Q-3a boundaries kept as glued words | 611 | 86 | 139 | 836 (2.4% of spans) | ✅ |
| Q-3b boundaries snapped (P3) | 100 | 15 | 45 | 160 (0.45%) | <0.5% ✅ |
| Other mid-word boundaries kept | 122 | 20 | 35 | 177 | – |
| BIO round trip | 7,785/7,785 | 1,112/1,112 | 2,225/2,225 | **100%** | ≈100% ✅ |
| Gold boundaries unreachable without gold cuts | 122 | 20 | 34 | 176 / 70,792 (0.25%) | – |
| … same, with the glued-word split off (E5(a)) | 733 | 106 | 173 | 1,012 (1.43%) | – |

Details:
- **Q-3 count:** no word-character definition reproduces 1,141. Letters, marks and digits give 1,024 spans; `isalnum` or `\w` gives 1,021; counting boundaries rather than spans gives 1,173. The original `inspect_*.py` scripts aren't in the repo, so spec §3.5 Q-3/Q-3a/Q-3b/Q-4 and §5.3 now use the reproducible counts (NFC 1,618 and NFD 28,838 with the same definition).
- **Q-3b snap rule** (`snap_boundaries`): extend a boundary to the edge of its letter run only when
  - it is not a glued-word boundary,
  - the left-out fragment is ≤2 characters,
  - the whole run is one syllable in VnCoreNLP's vocabulary (6,250 syllables, read from `vi-vocab`),
  - the result doesn't overlap a neighbouring span.

  Boundaries never move inward. A sample of 25 snaps was all correct (`ị lỗi` → `bị lỗi`, `hận diện` → `Nhận diện`, `đuố` → `đuối`). Of the 177 kept "other" boundaries, the ones with fragments >2 characters were all glued lowercase words (`rồi|lỗi`, `4000|Màn`). The non-syllable ones were mostly glued words next to digits or acronyms, plus a few annotation slips the rule can't confirm (`o|k..`, `f|reefire`); those count as E-ANN.
- **Glued-word rule:** split lower→Upper+lower only with ≥2 letters on the left, so typos like `đIện` and `tôI` stay whole. Split UPPER(≥2)→Upper+lower (`OKPin`). Never split inside protected camel-case words (`iPhone`, `mAh`, `YouTube`, `WiFi`, `iOS`, …).
- **Inference ceiling:** without gold cuts, 0.25% of gold boundaries fall inside a token, so they can never be matched exactly. Turning off the glued-word split raises that to 1.43%, which is a direct argument for P2 in E5(a).
- `reports/bio_conversion.json` quotes dataset text (snap before/after), so it stays local and git-ignored. `reports/data_validation.json` (counts and offsets only) is committed.

**Done when:**
- `check_env.py` passes on the laptop under Python 3.10
- `setup_gpu.sh` is in the repo (rerun it on the next rental to produce `reports/env.txt` from this repo's version)
- `pytest` passes
- the round-trip match is ≈100%, with every mismatch logged
- `data_validation.json` matches the spec §3.5 numbers

## Phase 2: P1, P4 and the metrics module (Wed 04/11)
1. **`normalize.py` (P1):** NFC per token, applied after BIO tagging. Keep the raw offsets; NFC can change a token's length, but offsets always refer to the raw text.
2. **`segment.py` (P4):** VnCoreNLP word segmentation.
   - **Training data:** segment each chunk between gold cut points separately, so no word crosses a span boundary.
   - **Inference:** segment the whole text, with no cut points.
   - Map words back to tokens by splitting on `_` and aligning greedily. ⚠️ VnCoreNLP may re-tokenize punctuation or split sentences differently. If the counts don't match, fall back to one word per token and log it.
   - Output a `word → [token indices]` mapping.
   - Keep `underthesea` behind a `--segmenter` flag as the fallback.
3. **`scripts/03_preprocess.py`** writes `data/processed/{split}.jsonl` with tokens, offsets, NFC tokens, tags and the word mapping.
4. **`src/eval/span_metrics.py`**
   - Exact match.
   - Partial match: same aspect, overlap ≥1 character, greedy one-to-one matching by largest overlap.
   - Micro and macro scores (macro = unweighted mean of per-label F1 over 10 aspects or 30 labels); triple F1 (exact and partial); token accuracy.
   - A `seqeval` cross-check at the token level.
5. **`src/eval/confusion.py`:** an aspect×aspect matrix over overlapping pairs plus a "no span" row/column, and the 3×3 polarity matrix.
6. **`test_span_metrics.py`:** small cases computed by hand for exact, partial, one-to-one matching, and micro vs macro.

**Done when:** processed data exists for all splits and the metric tests pass.

### Results (04/11)
Status: done. `python scripts/03_preprocess.py` takes about 35 s for all splits; `pytest` gives 44 passed.

| Check | train | dev | test | total |
|---|---|---|---|---|
| Tokens changed by NFC (P1) | 3,342 | 420 | 1,172 | 4,934 (1.1%) |
| Chunks segmented in gold mode (between span boundaries) | 46,845 | 6,692 | 13,478 | 67,015 |
| Chunks that fell back to one word per token | 0 | 0 | 0 | **0** |
| Multi-syllable words (gold mode) | 31,125 | 4,371 | 9,036 | 44,532 |
| Tokens VnCoreNLP respelled (tone-mark position) | 414 | 66 | 128 | 608 |
| Tokens VnCoreNLP split over two words | 0 | 1 | 0 | 1 |
| Gold boundaries inside an inference-mode word | 206 | 40 | 49 | 295 / 70,792 (0.42%) |

Details:
- **Word mapping:** each record in `data/processed/{split}.jsonl` has `words` (token indices per word) and `word_text` for both gold mode and `infer` mode (no gold cuts, whole comment segmented at once). The GPU box reads `infer` instead of running VnCoreNLP.
- **What VnCoreNLP changes**, both handled by the aligner in `segment.py`:
  - It moves old-style tone marks (`khóa` → `khoá`, `tùy` → `tuỳ`). Before this was tolerated, 5% of comments fell back. `word_text` keeps VnCoreNLP's spelling, since PhoBERT's pretraining data was segmented with VnCoreNLP; CRF features keep using the NFC tokens.
  - Through pyjnius it corrupts characters outside the BMP (`😍` → U+F60D). The aligner accepts these, and `word_text` keeps the original emoji.
- **Chunk boundaries:** a chunk also breaks after a token that ends at a span boundary, not only before one that starts at it. Otherwise a span end followed by a space let VnCoreNLP glue the span's last syllable to the next word (23 cases before the fix).
- **Ceiling for word-level models:** 0.42% of gold boundaries fall inside an inference-mode word (0.25% inside a token), so word segmentation costs PhoBERT very little exact-match recall.
- **Metrics:** `span_metrics.py` gives exact/partial micro, macro (over the 10 aspects or 30 labels; all 30 labels occur in dev and test) and per-label scores, triple F1, token accuracy, a `seqeval` cross-check and stage-2 polarity scores. `confusion.py` pairs same-aspect spans first, then other overlapping spans, then counts the rest as NO_SPAN.

## Phase 3: SYS-ML stage 1, CRF (Thu 05/11)
1. **`crf_features.py` (R1):**
   - token features: lowercase, shape (`Xx`, `d`, punctuation), is_upper/title/digit/punct, prefixes and suffixes of 1–3 characters
   - context: a ±2 window, token bigrams, BOS/EOS markers
2. **`models/crf.py`:** a `sklearn-crfsuite` wrapper with fit, predict, save and load.
3. **`04_train_stage1.py --model crf`:**
   - Train on the gold-cut train tokenization.
   - Predict on dev in **inference mode**, decode to char spans and compute exact F1.
   - Grid search over c1 × c2 (15 configs: c1 ∈ {0.01, 0.1, 0.5}, c2 ∈ {0.01, 0.1, 0.5, 1, 2}; `max_iter` 200), selecting by dev exact micro-F1.
4. Save `checkpoints/crf.crfsuite` and `reports/results/e1_crf_dev.json`.

**Done when:** you have the dev exact and partial F1 (micro and macro) and per-aspect F1 for the CRF.

### Results (03/11)
Status: done. `python scripts/04_train_stage1.py --model crf --config configs/crf.yaml` trains the 15 configs, 5 at a time, in about 8 minutes (≈2.5 min each on the full train set). All numbers are on dev, inference-mode tokens (no gold cuts), exact match unless noted.

| c1 \ c2 | 0.01 | 0.1 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| 0.01 | 0.5584 | 0.5795 | 0.5882 | 0.5851 | 0.5822 |
| 0.1 | 0.5675 | 0.5801 | **0.5906** | 0.5850 | 0.5846 |
| 0.5 | 0.5794 | 0.5795 | 0.5845 | 0.5866 | 0.5837 |

Selected c1 = 0.1, c2 = 0.5 → `checkpoints/crf.crfsuite`, `reports/results/e1_crf_dev.json`.

| Dev, selected CRF | P | R | F1 |
|---|---|---|---|
| Exact, micro | 0.6275 | 0.5578 | **0.5906** |
| Exact, macro (10 aspects) | | | 0.5575 |
| Partial, micro | | | 0.8259 |
| Partial, macro | | | 0.7806 |
| Exact micro on gold-cut tokens (upper bound from tokenization) | | | 0.5923 |
| seqeval on gold-cut tokens (cross-check) | | | 0.5923 ✅ |
| Token accuracy on gold-cut tokens | | | 0.7341 |

Per-aspect exact F1: BATTERY 0.672, CAMERA 0.670, DESIGN 0.648, GENERAL 0.622, SCREEN 0.559, SER&ACC 0.548, PERFORMANCE 0.538, FEATURES 0.517, STORAGE 0.444 (18 gold spans), PRICE 0.357.

Notes:
- **Inference mode costs almost nothing:** 0.5906 without gold cuts vs 0.5923 with them, matching the 0.25% unreachable boundaries of Phase 1c.
- **Partial vs exact:** partial F1 is 23 points higher, so most CRF errors are boundary errors (E-BND), not missed spans.
- **For reference only (paper numbers are on test):** the paper's "Aspect" row is 65.89 micro / 62.76 macro. Test is not run until Phase 9.
- **Grid extended to c2 ∈ {1, 2}** because the first best config sat on the edge (c2 = 0.5). Both are worse for every c1, so the optimum is inside the grid; the 9 original configs reproduced exactly (L-BFGS is deterministic).
- R1 has one feature beyond the spec's list: `glued`, whether a token touches the previous one with no whitespace (the lost-newline signal of Q-3a).

## Phase 4: SYS-ML stage 2 and end-to-end, the safety milestone (Fri 06/11)
1. **`features/tfidf.py` (R2):** a `FeatureUnion` of syllable 1–2-gram TF-IDF and `char_wb` 2–5-gram TF-IDF on the NFC span text. Add the aspect as a feature, either a prefix token `__ASP_BATTERY__` or a one-hot.
2. **`models/linear.py`:** a majority baseline and LR. Grid over C ∈ {0.1, 1, 10, 30, 100} × `class_weight` ∈ {None, balanced}. This grid is also E6, so record NEUTRAL recall for every config.
3. **`05_train_stage2.py --model majority|lr`**, trained on gold spans (E2).
4. **`pipeline/predict.py`:** `predict(text, system="ml")` runs inference tokenization → NFC → CRF → spans → LR → `[[s, e, "ASP#POL"], ...]`. Load models once and cache them.
5. **`06_evaluate.py`**
   - Takes a predictions file and the gold data and computes stage 1, stage 2 and triple metrics.
   - E7: oracle mode (stage 2 on gold spans) vs pipeline mode (stage 2 on predicted spans).
   - Writes `reports/tables/*.csv`/`.tex`.

**Done when:** `python scripts/06_evaluate.py --system ml --split dev` produces the E1, E2, E6 and E7 numbers for SYS-ML. At that point the project has one complete system.

### Results (03/11)
Status: done; SYS-ML is complete end to end. Commands: `05_train_stage2.py --model majority|lr --config configs/lr.yaml` (LR grid of 10 configs ≈1.5 min; the TF-IDF features are fit once and shared), then `06_evaluate.py --system ml --split dev` (≈6 s for 1,112 comments). `pytest`: 51 passed.

**E2 and E6 (dev, 3,582 gold spans).** Selected by macro-F1: C = 10, no class weight → `checkpoints/lr.joblib`. The numbers are generated, not copied here: the 10-config grid (accuracy, macro-F1, NEUTRAL recall and F1) is `reports/tables/dev_ml_e6_class_weight.{csv,tex}`; E2 against the majority baseline is `reports/tables/dev_ml_stage2.{csv,tex}`; per-config lbfgs iterations and convergence are in `reports/results/e2_lr_dev.json` (all 10 converge, far below `max_iter` 5000).

Per class for the selected LR: POSITIVE F1 0.945, NEGATIVE 0.894, NEUTRAL 0.607 (P 0.680, R 0.549).

**E1 and E7 (dev).** Stage 1 through `predict.py` reproduces the Phase 3 number exactly (0.5906), so the demo path is the evaluated path.

| Dev, SYS-ML | micro P | micro R | micro F1 | macro F1 |
|---|---|---|---|---|
| Stage 1, exact | 0.6275 | 0.5578 | 0.5906 | 0.5575 |
| Stage 1, partial | | | 0.8259 | 0.7806 |
| Triple, oracle (gold spans) | | | 0.9104 | 0.7924 |
| Triple, pipeline, exact | 0.5873 | 0.5221 | **0.5528** | **0.4203** |
| Triple, pipeline, partial | 0.8021 | 0.7130 | 0.7550 | 0.5861 |
| Paper, aspect-polarity, exact (**test**) | 0.6178 | 0.6299 | 0.6238 | 0.4570 |

Notes:
- **E6:** `balanced` always raises NEUTRAL recall, by less as C grows, but lowers accuracy, and raises macro-F1 only at the smallest C. At the selected C = 10 it trades a little macro-F1 for clearly higher NEUTRAL recall (see the E6 table).
- **E7:** stage 1 is the bottleneck. Stage 2 alone loses 9 points (oracle 0.91); the pipeline loses 36 more, almost all from exact span boundaries (pipeline partial is 0.755).
- **Aspect confusion** (`reports/figures/dev_ml_confusion_aspect.pdf`): wrong-aspect pairs are rare; most errors are missed gold spans (NO_SPAN column, most for GENERAL 168 and PERFORMANCE 126) and, less often, extra predictions (238, mostly GENERAL).
- **Grid extended to C ∈ {30, 100}** because C = 10 sat on the edge. Neither beats C = 10, so it stays, but unlike the CRF's c2 this is not a clear interior optimum: macro-F1 is flat across C = 10–100 and rises again from 30 to 100, so C = 100 is itself on the new edge. The gaps are about the size of numerical noise (fitting C = 100 on the same features in a different sparse layout moved its macro-F1 by 0.001). Read it as a plateau for C ≥ 10, not a tuned optimum. Training runs now record `selected_on_grid_edge` and stamp `-dirty` commits.
- Outputs: `reports/results/eval_ml_dev.json`, `e2_{majority,lr}_dev.json`; tables `reports/tables/dev_ml_*.{csv,tex}` (booktabs; floats as percentages); figures `reports/figures/dev_ml_confusion_{aspect,polarity}.pdf`; predictions (offsets only, git-ignored) `checkpoints/predictions/ml_dev.jsonl`. `--split test` refuses to run without `--confirm-test`.

## Phase 5: Demo v1 with SYS-ML (Sat 07/11)
- `app/streamlit_app.py`:
  - a text area, plus 5–8 example comments **loaded at runtime** from `data/processed/test.jsonl` (no data copied into the repo)
  - a system selector
  - the comment shown as HTML with spans coloured by polarity and an aspect badge on each; escape the text before inserting it
  - a summary table (aspect → polarity → excerpt) and timing via `time.perf_counter()`
  - models loaded once with `@st.cache_resource`

**Done when:** `streamlit run app/streamlit_app.py` works on localhost with SYS-ML.

### Results (07/11)
Status: done. `streamlit run app/streamlit_app.py` serves the demo on `localhost:8501` with SYS-ML; checked in a browser.
- Helpers live in `src/pipeline/render.py` (unit-tested in `tests/test_render.py`), so the app itself is thin and calls the same `predict()` as `06_evaluate.py`.
- Examples: 6 test comments of 40–220 characters with 2–5 spans, picked greedily in file order to cover all 10 aspects and 3 polarities. They are read at runtime from `data/processed/test.jsonl` (the plan said `data/raw`; the processed file's `spans` are the validated, P3-snapped gold that `06_evaluate.py` scores against), so no comment is stored in the repo. For an example the app also shows those gold spans under the prediction.
- All comment text and labels go through `html.escape` and are rendered with `st.html`, not `st.markdown`, so blank lines, `$` or `*` in a comment are not read as markdown (a typed `<script>` shows as text). Overlapping or out-of-range spans are clipped or dropped for display only.
- Timing: CRF + LR load once via `@st.cache_resource` (≈0.3 s); inference ≈5–20 ms per comment on the M2.
- SYS-DL is listed in the selector and shows a "not available yet" notice until Phases 6–7. `pytest`: 56 passed.

## Phase 6: SYS-DL stage 1, PhoBERT token classification (Sun 08/11 – Mon 09/11)
Code/debug on the laptop CPU; full E1 actually completed on local Windows RTX 5060 Ti, not the original EzyCloudX plan. The historical debug notes remain below; no additional training is authorized by this completion update.

1. **Data** (`models/phobert_token.py`)
   - Input is the segmented words, joined with spaces and keeping the `_`.
   - A word's label is the label of its first syllable.
   - Only the first subword of each word carries a label; the other subwords get `-100`. PhoBERT's tokenizer is slow (`PhobertTokenizer`, `is_fast=False`, confirmed in Phase 1a), so `word_ids()` isn't available: align by tokenizing each word separately and concatenating.
   - Use `max_length` 256 with truncation, and count truncated comments (Q-7).
2. **Decoding:** word tag → syllable tags (`B-X` becomes B on the first syllable and I on the rest), then BIO repair, then char offsets.
3. **Training**
   - `AutoModelForTokenClassification` with 21 labels: `vinai/phobert-base`, lr 3e-5, 8 epochs, warmup 10%, `fp16=True`.
   - Dynamic padding with `DataCollatorForTokenClassification`, never fixed padding to 256. Effective batch 16: batch 16, or batch 8 × `gradient_accumulation_steps=2` on OOM. The actual 5060 Ti E1 used batch 16 × accumulation 1 without OOM.
   - Select the checkpoint by **dev exact span F1 from your own metric** in inference mode: decode at the end of each epoch rather than using the Trainer's token-level metrics.
   - ⚠️ `transformers` v5 has changed some APIs, so check the Trainer and TrainingArguments arguments against the v5 docs instead of copying v4 tutorials.
4. Run 3 seeds (42, 1234, 2026). Save the best checkpoint per seed.
5. **Historical contingency:** a larger GPU was planned if batch 8 × 2 failed. It was not needed for local E1. Any later hardware/config change must be recorded separately and applied consistently to every seed of that experiment.
6. **Parallel suggestion:** while one of you does Phases 3–5, the other can write and debug the PhoBERT data and alignment code from day 4 on a 200-sentence subset. That way days 7–8 are spent only on training.

**Done:** three-seed E1 dev results and checkpoint verification are available. The paper's test row is reference context only, not a direct comparison with dev.

### Completed status (10/11; original debugging notes retained below)
Full GPU E1 completed on local RTX 5060 Ti 16 GB, Windows 11, Python 3.10.21, torch 2.14.1+cu130, FP16. Seeds 42/1234/2026 each ran eight epochs and selected epoch 8. Exact micro-F1: 59.7879%, 59.0803%, 59.0991%; mean 59.3225% ± 0.4032 pp (sample std). All checkpoints passed independent full-dev re-evaluation. No test evaluation or new training in the publication audit.

Source commit `d99b0184be10737e4b95b50bc6e1a642b7a4f51f` preserves the archived implementation; original run metadata remains `a9ff458-dirty` with digest `59560f64de4bc0d2201a4c4af505ea690453c25f246f0d9fbbcd00588644f793`. See the [manifest](../reports/e1_source_provenance.json) and [handoff](phase7-handoff.md).

All best epochs are at the horizon. [Epoch analysis](phase6-e1-findings.md) recommends **considering a separately authorized fresh ten-epoch experiment**, not resuming/appending to the eight-epoch scheduler or replacing E1 with a higher dev score. Phase 7 can use the existing frozen eight-epoch checkpoints.

CRF comparison: no clear PhoBERT advantage on exact micro/macro or partial micro F1 under the project's std heuristic; partial macro F1 passes the rule. This is not statistical significance. CRF precision is higher; PhoBERT recall is higher. STORAGE support is only 18 dev spans. The supplied split has one train/dev text overlap, retained and documented.

Original implementation/debug notes:
- `src/models/phobert_token.py` aligns tokens ↔ words ↔ subwords and trains with a plain PyTorch loop instead of the HF Trainer, because each epoch is scored on the inference-mode dev tokens, which the Trainer would not batch. `tests/test_phobert_token.py` covers alignment, decoding, a round trip over all splits, and checkpoint reload.
- **Q-7:** the longest comment is 248 subwords, so no comment in any split is truncated at `max_length` 256.
- **Debug run** (`--limit 200 --epochs 15`, CPU, seed 42): the first 3 epochs predict all `O` (F1 0), then dev exact micro-F1 climbs to 0.30 and partial micro-F1 to 0.62. This only shows the model learns; it is not a result.

Historical invocation template (do not rerun automatically or reuse completed output names). Actual E1 ran on Windows with explicit `--allow-dirty --require-cuda`, a source snapshot and guarded paths; see the audit. A future clean-source run records its new commit, never rewrites historical metadata:
```bash
for s in 42 1234 2026; do python scripts/04_train_stage1.py --model phobert --config configs/phobert_token.yaml --seed $s 2>&1 | tee logs/e1_phobert_$s.log; done
python scripts/04_train_stage1.py --model phobert --config configs/phobert_token.yaml --summarize
```
On OOM, add `--batch-size 8 --accumulation 2` and rerun every seed with the same settings: `--summarize` refuses seeds whose settings, GPU or commit differ. `--epochs` is for debugging only and saves under a `_debug` name.

Before full training, the tree must be clean unless `--allow-dirty` explicitly archives/hashes source; effective batch must be 16. `--require-cuda` forbids CPU fallback. The best epoch is kept in `<checkpoint>.in_progress`, reloaded and scored before publication. Directory replacement uses backup/rollback and bounded Windows retries, but its two renames are not one atomic transaction; final checkpoint and JSON publication are separate too. A kill between operations can leave a missing destination or mismatched checkpoint/result pair; preserve backup directories and verify consistency before recovery. This limitation does not invalidate the independently verified completed runs.

## Phase 7: SYS-DL stage 2 and end-to-end (Tue 10/11)
**Planned, not implemented:** train on the same local RTX 5060 Ti used for E1 unless later changed explicitly. Develop/test on Mac, transfer required weights separately with hash verification, and keep all E1 artifacts. No Stage 2 or E7 SYS-DL run has happened yet; use [phase7-handoff.md](phase7-handoff.md).

1. **`models/phobert_seq.py`**
   - A pair input of aspect and the segmented span.
   - Suggestion: use Vietnamese aspect words PhoBERT knows (`pin`, `camera`, `thiết_kế`, `tính_năng`, `chung`, `hiệu_năng`, `giá`, `màn_hình`, `dịch_vụ phụ_kiện`, `bộ_nhớ`) rather than the English label names.
   - Specification range: 3–5 epochs, 3 seeds, selected by dev macro-F1 on **gold dev spans** (E2 oracle/diagnostic). Current `phobert_seq.yaml` requests 5 epochs; its training branch remains a stub. Implement and verify before authorizing full runs.
2. **`predict(text, system="dl")`:** VnCoreNLP on the whole text → stage 1 → stage 2. Load VnCoreNLP once; it starts a JVM. On the GPU box there is no Java, so dev/test predictions read the inference-mode segmentation that `03_preprocess.py` precomputed on the laptop.
3. **E7 for DL:** pair stage-1 seed *i* with stage-2 seed *i* for three runs. Gold spans + Stage 2 is an oracle diagnostic. Genuine end-to-end uses Stage 1 **predicted** spans/aspects + Stage 2 polarity and scores exact/partial joint triples by original character offsets; report mean ± sample std. Never present gold-span polarity scores as pipeline performance.

**Done when:** E2 and E7 are complete for both systems on dev.

### Status (10/11)
Code done and debugged on the laptop CPU; full training on the RTX 5060 Ti is still to run.
- `src/models/phobert_seq.py` classifies each span from the pair `<s> aspect words </s></s> segmented span </s>`, with the Vietnamese aspect words above. Training and oracle spans read the gold-mode words; pipeline spans read the inference-mode words. Both PhoBERT stages share one training loop (`train_epochs`).
- No span in train or dev is truncated at `max_length` 256 (longest is 113 subwords).
- **Debug run** (200 train comments, CPU, seed 42): stage 2 reached dev accuracy 0.887 and macro-F1 0.605, with NEUTRAL recall 0 on this small sample. SYS-DL ran end to end on dev, and its stage-1 and oracle scores matched the training runs exactly. This only shows the code works; it is not a result.

Commands for the GPU machine, in PowerShell, from a clean commit. E1's eight-epoch checkpoints stay where they are; the evaluation step reads them.
```powershell
foreach ($s in 42, 1234, 2026) { python scripts/05_train_stage2.py --model phobert --config configs/phobert_seq.yaml --seed $s --require-cuda 2>&1 | Tee-Object -FilePath "logs\e2_phobert_$s.log" }
python scripts/05_train_stage2.py --model phobert --config configs/phobert_seq.yaml --summarize
foreach ($s in 42, 1234, 2026) { python scripts/06_evaluate.py --system dl --seed $s 2>&1 | Tee-Object -FilePath "logs\eval_dl_$s.log" }
python scripts/06_evaluate.py --system dl --summarize
```
Stage-2 results are in `reports/tables/dev_e2_stage2.*` and E7 in `reports/tables/dev_dl_e7_triple.*`.

**Provenance checks (added after the GPU run, PR #7 review).**
- Training runs now record `checkpoint_sha256`, a hash of the saved checkpoint directory.
- Before predicting, `06_evaluate.py --system dl` checks each checkpoint against that hash and stops on a mismatch. E1 and E2 ran before hashes were recorded, so for those runs the dev evaluation instead has to reproduce the training dev score (E1 exact micro F1, E2 macro F1), or it stops before writing anything.
- Each evaluation records its device, fp16 setting, GPU, `max_length` and checkpoint hashes. `--summarize` refuses seeds that were evaluated differently.
- A test-split evaluation of an unhashed checkpoint needs the dev evaluation of the same hash first.
- `read_dl` takes `max_length`, batch size and fp16 from the two configs.
- `--name` now writes `<name>_<seed>` and `checkpoints/<name>_seed<seed>`, plus `_debug` for a debug run.
- Stage 2 also accepts `--allow-dirty`.
- `pytest.ini` limits collection to `tests/`.
- CSV tables print percentages like the `.tex` tables; raw values stay in `reports/results/`.

## Phase 8: Ablations and demo v2 (Wed 11/11)
- **E5(a):** turn off the glued-word split in both training and inference, retrain the CRF and record dev exact F1.
- **E5(b):** CRF on segmented words instead of syllables (word label = first syllable's label; decode back to syllables).
- **E5(c)** [COULD]: no NFC.
- **Demo:** add SYS-DL and a side-by-side view of both systems.

**Done when:** the ablation table is done and the demo shows both systems.

### Status (10/11)
**E5 is done on the Mac.** `scripts/08_ablation_e5.py` trains one CRF per variant, all at E1's selected c1 = 0.1 and c2 = 0.5, so the only difference is the preprocessing step. Each variant changes training and inference alike and is scored like E1 (dev, inference mode). The full variant must reproduce E1's dev score, or the script writes nothing; it reproduced it exactly.

| Variant | Exact micro F1 | Change | Dev gold boundaries inside a unit |
|---|---|---|---|
| Full: NFC, glued-word split, syllables | 59.06 | | 20 of 7,164 |
| E5(a) without the glued-word split | 58.17 | −0.89 | 106 |
| E5(b) words (P4) instead of syllables | 58.47 | −0.59 | 40 |
| E5(c) without NFC | 58.44 | −0.62 | 20 |

- **(a)** Without the split, 86 more gold boundaries fall inside a glued token, where no tagger can place them exactly.
- **(b)** Tagging words loses 20 boundaries that a VnCoreNLP word crosses, and gives about 10% fewer units (287,179 vs 318,860 in train), each rarer as a feature. Its partial F1 is slightly higher (82.91 vs 82.59), so the loss is in exact edges.
- **(c)** NFC changes no boundary. It merges spelling variants of the same syllable, so the CRF's word features see each one more often.
- **Caveat:** each variant is one deterministic run, so the changes have no spread. They are small (under 1 point) and should be reported as such.

**Demo:** the sidebar offers SYS-ML, SYS-DL or both side by side. SYS-DL uses the seed-42 checkpoints on the laptop CPU and VnCoreNLP for raw text. Each system loads once, and a system that cannot load (for example, missing checkpoints) shows its error in its own column while the other still runs.

## Phase 9: Freeze, run test once, error analysis (Thu 12/11)
1. **Freeze:** copy the chosen configs to `configs/final/`, commit, and `git tag final-configs`. Then run **test once** for both systems and all seeds. Run PhoBERT on the laptop CPU, or on the GPU if the CPU is too slow.
2. **`07_error_sample.py`**
   - List dev errors from the one-to-one matching:
     - unmatched gold → E-MISS
     - unmatched prediction → E-FP
     - overlap with the same aspect but a different boundary → E-BND
     - same boundary, different aspect → E-ASP
     - correct span, wrong polarity → E-POL
   - Pre-fill a suggested type, sample 50 per system with seed 42, and write a CSV with an empty `manual_type` column.
   - Each of you labels it by hand, adding E-TOK and E-ANN where relevant; then compare.
3. **Figures:** confusion matrices, per-aspect F1 next to the paper's Table 4, and the ablation chart, saved as matplotlib PDFs in `reports/figures/`.
4. **Tables:** `pandas.to_latex` with booktabs into `reports/tables/`.
5. Take 2–3 demo screenshots.

## Phase 10: Report (Fri 13/11 – Sat 14/11)
- Sections 1–4 on 13/11; sections 5–8, the appendix and the README (with screenshots) on 14/11, which is the **internal deadline**.
- Include every number with `\input{../reports/tables/...}`; don't type numbers by hand.
- Required mentions:
  - the macro-F1 definition, with micro-F1 as the main comparison with the paper
  - the P3 offset fixes (<1% of spans)
  - why stop-words are kept
  - the BIO repair rule
  - limitations

## Phase 11: Final check and submission (Sun 15/11)
- Do a fresh clone and run: download data → `pytest` → evaluation from checkpoints → demo. Check that every number in the PDF matches `reports/`.
- Package the code (no `data/` or checkpoints) and the PDF with its `.tex` source, then upload to the Drive folder.

---

**Cut order if you run out of time** (from the spec): E3 → E5(c) → E6. Keep E1, E2, E7 and E5(a)(b) whatever happens.
