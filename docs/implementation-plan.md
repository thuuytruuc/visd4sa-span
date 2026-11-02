# ViSD4SA-Span implementation plan

This follows the §10 schedule in [project-spec.md](project-spec.md). Each phase lists its goal, tasks and a "done when" check. ⚠️ marks pitfalls the spec doesn't spell out.

## Rules for every phase
- **Dev results must come from inference mode.** Cutting tokens at span boundaries uses gold labels, so it is only for building training labels and gold spans. Whenever you predict on dev or test, tokenize with the regex and glued-word rules only (§5.2), then compare by character offsets. Otherwise the gold labels leak into the results.
- **Log every run.** Add a small helper (`src/utils.py`) with `set_seed()` and `save_run(config, metrics)`. It writes the config, `git rev-parse HEAD`, the seed and the metrics to `reports/results/<exp>_<model>_<split>_<seed>.json`. Every later table is generated from these files.
- **Work on branches and merge through PRs**, even with two people. It keeps `main` runnable.

---

## Phase 1: Environment and data foundation (Tue 03/11)
**Goal:** both machines working (Mac and a rented vast.ai GPU), plus validated data turned into BIO tags with a round-trip check.

### Where each part runs
| Work | Mac (MacBook Air M2, 8 cores, **16 GB RAM**, 512 GB SSD) | vast.ai (1× RTX 4090, 24 GB VRAM) |
|---|---|---|
| Data pipeline `01`–`03`, including VnCoreNLP segmentation | ✅ | – |
| CRF, LR, majority baseline, evaluation, tests | ✅ | – |
| PhoBERT data/alignment code, debugging on a 200-sentence subset | ✅ (MPS or CPU) | – |
| PhoBERT training (2 stages × 3 seeds) and DL dev/test predictions | ❌ too slow | ✅ |
| Streamlit demo, including PhoBERT inference | ✅ (MPS or CPU) | – |

- **The GPU box never needs Java.** `03_preprocess.py` runs on the Mac and stores two segmentations: the training one (cut at gold span boundaries) and the inference-mode one for dev/test (no cuts). Upload that file to the box.
- **Rent GPU time only for training.** Everything else is CPU-cheap on the Mac.
- Every number in the report comes from runs on the 4090 (DL) or the Mac CPU (ML). MPS is only for debugging and the demo.

### 1a. Mac setup
Already installed: Homebrew Python 3.12.11, and Temurin JDK 21 and 23 (both arm64).

1. **Python 3.12 venv.** The system default is 3.13; use 3.12 on both machines so they run the same version (`transformers` 5 needs ≥3.11).
   ```bash
   /opt/homebrew/bin/python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -U pip && pip install -r requirements.txt
   ```
   The PyPI `torch` wheel for macOS already includes MPS support.
2. **Java.** Pin JDK 21 (LTS) instead of the default 23: add `export JAVA_HOME=$(/usr/libexec/java_home -v 21)` to `~/.zshrc`. `pyjnius` (used by `py_vncorenlp`) finds the JVM through `JAVA_HOME`.
3. **`scripts/setup_vncorenlp.py`.** Calls `py_vncorenlp.download_model(save_dir=<absolute path>/vncorenlp)`, then loads `VnCoreNLP(annotators=["wseg"], max_heap_size="-Xmx2g")`.
   - ⚠️ `py_vncorenlp` changes the working directory to `save_dir` when it loads. Wrap it in `src/data/segment.py` and restore `cwd` afterwards.
   - ⚠️ The JVM can start only once per process, so create one segmenter instance and reuse it.
4. **`src/utils.py`:**
   - `get_device()` picks `cuda` → `mps` → `cpu`; set `PYTORCH_ENABLE_MPS_FALLBACK=1` for ops MPS lacks
   - `set_seed()` and `save_run()`, as described in the rules above
5. **`scripts/check_env.py`.** Runs on both machines and prints:
   - Python, `torch` and `transformers` versions, plus the chosen device and GPU name and whether bf16 is supported
   - whether the `vinai/phobert-base-v2` tokenizer is fast or slow (this decides the Phase 6 alignment method)
   - the time for one forward and backward pass of `AutoModelForTokenClassification` (21 labels) on a dummy batch of 16 × 256 tokens
   - a VnCoreNLP segmentation of one sentence, if Java is available
6. **16 GB RAM budget.** The VnCoreNLP JVM takes ≤2 GB and each PhoBERT model about 0.6 GB in fp32 (about 1.2 GB for SYS-DL's two models), so the demo fits easily. For the CRF grid search, run configs one at a time (or `n_jobs` ≤ 4) and close heavy apps.

### 1b. vast.ai setup: a ~30-minute smoke test now, real training from Phase 6
Doing this today catches CUDA, image and `transformers` 5 problems before day 7.

1. **Account and key.** Add a small credit. Create a dedicated key so you can revoke it later: `ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_vast`, and add the `.pub` file under Account → SSH Keys.
2. **Choosing an offer:**
   - 1× RTX 4090
   - **on-demand**, not interruptible (an interruptible instance can be stopped mid-training)
   - host reliability ≥ 99%, a recent CUDA driver (check `nvidia-smi` once connected)
   - **disk ≈ 50 GB**, since it is fixed when the instance is created
   - a PyTorch template image
3. **Moving code and data. Don't put GitHub credentials on a rented machine;** push from the Mac with rsync instead:
   ```bash
   rsync -az --exclude .venv --exclude checkpoints --exclude vncorenlp -e "ssh -p <PORT> -i ~/.ssh/id_ed25519_vast" ./ root@<HOST>:/workspace/visd4sa-span/
   ```
   `data/processed/` goes along with that command. If you need the raw data on the box, run `bash scripts/00_download_data.sh` there; the dataset repo is public.
4. **On the box:**
   - Use the image's Python if it is ≥3.11; otherwise install 3.12.
   - `pip install -r requirements.txt` (the Linux `torch` wheel on PyPI ships its own CUDA libraries).
   - `python scripts/check_env.py` must report `cuda`, the RTX 4090 and bf16 support.
5. **Working habits:**
   - Run training inside `tmux` so a dropped SSH connection doesn't kill it, and log to a file.
   - Copy back only the best checkpoint per seed (safetensors, about 0.5 GB each, about 3 GB total) and `reports/results/*.json`, using rsync in the other direction.
   - **Destroy the instance** when finished; a stopped instance still bills for its disk.

### 1c. Data foundation (Mac)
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

**Done when:**
- `check_env.py` passes on the Mac and on the vast.ai box
- `pytest` passes
- the round-trip match is ≈100%, with every mismatch logged
- `data_validation.json` matches the spec §3.5 numbers
- the working versions are pinned in `requirements.txt`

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

## Phase 3: SYS-ML stage 1, CRF (Thu 05/11)
1. **`crf_features.py` (R1):**
   - token features: lowercase, shape (`Xx`, `d`, punctuation), is_upper/title/digit/punct, prefixes and suffixes of 1–3 characters
   - context: a ±2 window, token bigrams, BOS/EOS markers
2. **`models/crf.py`:** a `sklearn-crfsuite` wrapper with fit, predict, save and load.
3. **`04_train_stage1.py --model crf`:**
   - Train on the gold-cut train tokenization.
   - Predict on dev in **inference mode**, decode to char spans and compute exact F1.
   - Grid search over c1 × c2 (9 configs, `max_iter` 200), selecting by dev exact micro-F1.
4. Save `checkpoints/crf.crfsuite` and `reports/results/e1_crf_dev.json`.

**Done when:** you have the dev exact and partial F1 (micro and macro) and per-aspect F1 for the CRF.

## Phase 4: SYS-ML stage 2 and end-to-end, the safety milestone (Fri 06/11)
1. **`features/tfidf.py` (R2):** a `FeatureUnion` of syllable 1–2-gram TF-IDF and `char_wb` 2–5-gram TF-IDF on the NFC span text. Add the aspect as a feature, either a prefix token `__ASP_BATTERY__` or a one-hot.
2. **`models/linear.py`:** a majority baseline and LR. Grid over C ∈ {0.1, 1, 10} × `class_weight` ∈ {None, balanced}. This grid is also E6, so record NEUTRAL recall for every config.
3. **`05_train_stage2.py --model majority|lr`**, trained on gold spans (E2).
4. **`pipeline/predict.py`:** `predict(text, system="ml")` runs inference tokenization → NFC → CRF → spans → LR → `[[s, e, "ASP#POL"], ...]`. Load models once and cache them.
5. **`06_evaluate.py`**
   - Takes a predictions file and the gold data and computes stage 1, stage 2 and triple metrics.
   - E7: oracle mode (stage 2 on gold spans) vs pipeline mode (stage 2 on predicted spans).
   - Writes `reports/tables/*.csv`/`.tex`.

**Done when:** `python scripts/06_evaluate.py --system ml --split dev` produces the E1, E2, E6 and E7 numbers for SYS-ML. At that point the project has one complete system.

## Phase 5: Demo v1 with SYS-ML (Sat 07/11)
- `app/streamlit_app.py`:
  - a text area, plus 5–8 example comments **loaded at runtime** from `data/raw/test.jsonl` (no data copied into the repo)
  - a system selector
  - the comment shown as HTML with spans coloured by polarity and an aspect badge on each; escape the text before inserting it
  - a summary table (aspect → polarity → excerpt) and timing via `time.perf_counter()`
  - models loaded once with `@st.cache_resource`

**Done when:** `streamlit run app/streamlit_app.py` works on localhost with SYS-ML.

## Phase 6: SYS-DL stage 1, PhoBERT token classification (Sun 08/11 – Mon 09/11)
Write and debug the code on the Mac with a 200-sentence subset; run the full training on vast.ai (Phase 1b).

1. **Data** (`models/phobert_token.py`)
   - Input is the segmented words, joined with spaces and keeping the `_`.
   - A word's label is the label of its first syllable.
   - Only the first subword of each word carries a label; the other subwords get `-100`. PhoBERT's tokenizer is slow (`PhobertTokenizer`, `is_fast=False`, confirmed in Phase 1a), so `word_ids()` isn't available: align by tokenizing each word separately and concatenating.
   - Use `max_length` 256 with truncation, and count truncated comments (Q-7).
2. **Decoding:** word tag → syllable tags (`B-X` becomes B on the first syllable and I on the rest), then BIO repair, then char offsets.
3. **Training**
   - `AutoModelForTokenClassification` with 21 labels: lr 3e-5, 8 epochs, batch 16, warmup 10%, fp16/bf16.
   - Select the checkpoint by **dev exact span F1 from your own metric** in inference mode: decode at the end of each epoch rather than using the Trainer's token-level metrics.
   - ⚠️ `transformers` v5 has changed some APIs, so check the Trainer and TrainingArguments arguments against the v5 docs instead of copying v4 tutorials.
4. Run 3 seeds (42, 1234, 2026). Save the best checkpoint per seed.
5. **Fallback if vast.ai fails:** on the Mac (MPS), one step at batch 16×256 took 1.57 s in Phase 1a, which is about 13 min per epoch at full padding (less with dynamic padding). A fanless MacBook Air also throttles under sustained load. That's too slow for 6 runs × 5–8 epochs, but enough to finish one seed per stage in an emergency.
6. **Parallel suggestion:** while one of you does Phases 3–5, the other can write and debug the PhoBERT data and alignment code from day 4 on a 200-sentence subset. That way days 7–8 are spent only on training.

**Done when:** E1 dev results for PhoBERT (mean ± std over 3 seeds) sit next to the CRF and the paper's "Aspect" row.

## Phase 7: SYS-DL stage 2 and end-to-end (Tue 10/11)
Train on vast.ai in the same rental as Phase 6 if you can, then destroy the instance once the checkpoints are copied back to the Mac.

1. **`models/phobert_seq.py`**
   - A pair input of aspect and the segmented span.
   - Suggestion: use Vietnamese aspect words PhoBERT knows (`pin`, `camera`, `thiết_kế`, `tính_năng`, `chung`, `hiệu_năng`, `giá`, `màn_hình`, `dịch_vụ phụ_kiện`, `bộ_nhớ`) rather than the English label names.
   - 3–5 epochs, 3 seeds, selected by dev macro-F1.
2. **`predict(text, system="dl")`:** VnCoreNLP on the whole text → stage 1 → stage 2. Load VnCoreNLP once; it starts a JVM.
3. **E7 for DL:** pair stage-1 seed *i* with stage-2 seed *i* to get 3 end-to-end runs, and report mean ± std.

**Done when:** E2 and E7 are complete for both systems on dev.

## Phase 8: Ablations and demo v2 (Wed 11/11)
- **E5(a):** turn off the glued-word split in both training and inference, retrain the CRF and record dev exact F1.
- **E5(b):** CRF on segmented words instead of syllables (word label = first syllable's label; decode back to syllables).
- **E5(c)** [COULD]: no NFC.
- **Demo:** add SYS-DL and a side-by-side view of both systems.

**Done when:** the ablation table is done and the demo shows both systems.

## Phase 9: Freeze, run test once, error analysis (Thu 12/11)
1. **Freeze:** copy the chosen configs to `configs/final/`, commit, and `git tag final-configs`. Then run **test once** for both systems and all seeds.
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
