# ViSD4SA-Span implementation plan

This follows the §10 schedule in [project-spec.md](project-spec.md). Each phase lists its goal, tasks and a "done when" check. ⚠️ marks pitfalls the spec doesn't spell out.

## Rules for every phase
- **Dev results must come from inference mode.** Cutting tokens at span boundaries uses gold labels, so it is only for building training labels and gold spans. Whenever you predict on dev or test, tokenize with the regex and glued-word rules only (§5.2), then compare by character offsets. Otherwise the gold labels leak into the results.
- **Log every run.** Add a small helper (`src/utils.py`) with `set_seed()` and `save_run(config, metrics)`. It writes the config, `git rev-parse HEAD`, the seed and the metrics to `reports/results/<exp>_<model>_<split>_<seed>.json`. Every later table is generated from these files.
- **Work on branches and merge through PRs**, even with two people. It keeps `main` runnable.

---

## Phase 1: Environment and data foundation (Tue 03/11)
**Goal:** a working environment, plus validated data turned into BIO tags with a round-trip check.

1. **Environment**
   - Python venv, JDK 17, `pip install -r requirements.txt`.
   - Download the VnCoreNLP model with `py_vncorenlp.download_model(save_dir=<absolute path>/vncorenlp)`. It requires an absolute path, and the folder is already git-ignored.
   - **Smoke test now, not on day 7:** check `torch.cuda.is_available()`, load the `vinai/phobert-base-v2` tokenizer and model under `transformers` 5.x, and run VnCoreNLP on one sentence.
   - ⚠️ PhoBERT probably has no fast tokenizer, which means `word_ids()` and offset mapping aren't available. Check this today, because it decides the alignment method in Phase 6.
   - Pin the versions that work into `requirements.txt`.
2. **`src/data/validate.py`**
   - `load_jsonl`, a schema check (allowed labels = the 30 combined labels), sort spans by start (Q-5), clip `end` to `len(text)` (Q-2), drop spans that end up empty.
   - Counters Q-1 to Q-6, written to `reports/data_validation.json`. Cleaned data goes to `data/interim/{split}.jsonl`.
   - ⚠️ Also strip leading and trailing whitespace from each gold span and count how often that happens (part of P3). Tokens never include whitespace, so without this the round-trip check fails for no real reason.
3. **`src/data/tokenize.py`**
   - `tokenize(text, cut_points=None) -> list[(tok, start, end)]`.
   - ⚠️ Use the `regex` module (`\p{L}\p{M}\p{N}`) or include combining marks `̀-ͯ` in the word class. 331 comments mix Unicode forms (Q-4), and a plain `\w` can split a syllable at a combining accent.
   - Emoji and punctuation each become a single token. Keep multi-codepoint emoji (ZWJ sequences, skin tones, variation selectors) as one token.
   - Glued-word split rules:
     - lower→Upper (`tốtPin`)
     - Upper→Upper+lower (`OKPin` → `OK|Pin`). Lower→Upper alone does **not** split `OKPin`.
   - Unit-test brand names like `iPhone`: decide whether to split them or keep a small whitelist, and apply the same rule everywhere.
4. **`src/data/to_bio.py`**
   - `spans_to_bio(tokens, spans)` and `bio_to_spans(tokens, tags)`. The second returns char offsets: the start of the first token and the end of the last.
   - BIO repair: an `I-X` after `O` or after a different aspect starts a new span.
   - Q-3b boundary snapping: snap only when the boundary falls inside a letter run, the cut-off fragment is ≤2 characters, and the boundary is **not** at a case change (a case change means a lost newline, which is Q-3a and should stay as is). Count every snap.
5. **`scripts/01_validate.py`, `02_to_bio.py`** write `data/interim/{split}.bio.jsonl` with tokens, offsets and tags.
6. **Tests**
   - `test_tokenize.py`: forced cuts, `OKPin`, emoji, combining marks.
   - `test_to_bio.py`: hand-written cases, plus a round trip over all of train/dev/test that is skipped if `data/raw` is missing.

**Done when:** `pytest` passes; the round-trip match is ≈100% with every mismatch logged; `data_validation.json` matches the spec §3.5 numbers.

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
1. **Data** (`models/phobert_token.py`)
   - Input is the segmented words, joined with spaces and keeping the `_`.
   - A word's label is the label of its first syllable.
   - Only the first subword of each word carries a label; the other subwords get `-100`. Without a fast tokenizer, align by tokenizing each word separately and concatenating.
   - Use `max_length` 256 with truncation, and count truncated comments (Q-7).
2. **Decoding:** word tag → syllable tags (`B-X` becomes B on the first syllable and I on the rest), then BIO repair, then char offsets.
3. **Training**
   - `AutoModelForTokenClassification` with 21 labels: lr 3e-5, 8 epochs, batch 16, warmup 10%, fp16/bf16.
   - Select the checkpoint by **dev exact span F1 from your own metric** in inference mode: decode at the end of each epoch rather than using the Trainer's token-level metrics.
   - ⚠️ `transformers` v5 has changed some APIs, so check the Trainer and TrainingArguments arguments against the v5 docs instead of copying v4 tutorials.
4. Run 3 seeds (42, 1234, 2026). Save the best checkpoint per seed.
5. **Parallel suggestion:** while one of you does Phases 3–5, the other can write and debug the PhoBERT data and alignment code from day 4 on a 200-sentence subset. That way days 7–8 are spent only on training.

**Done when:** E1 dev results for PhoBERT (mean ± std over 3 seeds) sit next to the CRF and the paper's "Aspect" row.

## Phase 7: SYS-DL stage 2 and end-to-end (Tue 10/11)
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
