# Phase 7 handoff: verified E1 source, Stage 2 still to implement

Prepared 2026-11-10 (Asia/Saigon). No new E1 experiment or Phase 7 implementation was executed during publication.

## Branch and exact revisions

- Remote branch to obtain: `origin/phase6-windows-fixes`.
- **Verified E1 implementation commit:** `d99b0184be10737e4b95b50bc6e1a642b7a4f51f`.
- **Pinned code + result baseline for starting Phase 7:** `9dbbf9f89f6ff7ea6fa850e0b4c7a7ae849b969c` (contains the source commit and the E1 artifacts).
- This handoff, updated hardware descriptions and convergence interpretation are in the subsequent documentation-only commit on that branch. They do not change the training implementation. The publisher's final response identifies that branch-tip commit; inspect `git log -3 --oneline` after fetching it.

On Mac, preserve unrelated work, fetch this branch, and use the pinned code/result baseline for Phase 7. The documentation successor contains the same E1 source. No merge or PR is part of publication.

```text
git fetch origin phase6-windows-fixes
git show origin/phase6-windows-fixes:docs/phase7-handoff.md
git log -3 --oneline origin/phase6-windows-fixes
```

## What is complete

Stage 1 is implemented in `src/models/phobert_token.py` and `scripts/04_train_stage1.py`: 21 BIO labels, first-subword supervision, inference-mode dev decoding to original character offsets, and per-epoch selection by exact micro-F1. All three checkpoints passed independent reload/full-dev re-evaluation.

| Seed | Epochs completed | Best epoch | Exact P (%) | Exact R (%) | Exact micro F1 (%) |
|---|---:|---:|---:|---:|---:|
| 42 | 8 | 8 | 55.6840 | 64.5449 | 59.7879 |
| 1234 | 8 | 8 | 54.9760 | 63.8470 | 59.0803 |
| 2026 | 8 | 8 | 55.0917 | 63.7353 | 59.0991 |

Dev exact micro F1 mean = **59.3225% ± 0.4032 percentage points**, sample std, n=3. Other means/stds are in [the E1 CSV](../reports/tables/dev_e1_stage1.csv) and [summary JSON](../reports/results/e1_phobert_dev.json). Metrics are span + aspect in inference mode, not token F1 or polarity accuracy.

The [convergence audit](phase6-e1-findings.md) recommends **CONSIDER A NEW TEN-EPOCH EXPERIMENT**, separately authorized and fresh, because two seeds still improve at 7→8. Do not append to the old scheduler or replace E1 just for a higher dev score. Use the completed eight-epoch checkpoints for Phase 7; no ten-epoch run occurred.

Only partial macro F1 passes the project's descriptive std heuristic; exact micro/macro and partial micro do not. This is not significance testing. CRF precision is higher; PhoBERT recall is higher. The paper's test row cannot directly rank these dev results.

## Actual training environment and intended next environment

E1: Windows 11, **RTX 5060 Ti 16 GB**, driver 610.88, Python **3.10.21**, torch **2.14.1+cu130**, transformers 5.20.2, CUDA 13.0 FP16. Unchanged `phobert_token.yaml`: lr 3e-5, eight epochs, batch 16 × accumulation 1, max_length 256, warmup 0.1, weight decay 0, max_grad_norm 1.

The RTX 3080 cloud infrastructure in historical notes was the original plan; there is no completed cloud E1 baseline evidenced by these artifacts. **Phase 7 is intended for the same local RTX 5060 Ti** unless explicitly changed later. Mac is the development/test machine; full Phase 7 training is not verified or scheduled by this handoff.

## Checkpoint naming and availability

The Windows workstation has:

- `F:\visd4sa-span\checkpoints\phobert_token_seed42\`
- `F:\visd4sa-span\checkpoints\phobert_token_seed1234\`
- `F:\visd4sa-span\checkpoints\phobert_token_seed2026\`

Each directory has `model.safetensors` (~538 MB), tokenizer and config. **Weights are ignored, not on GitHub**: transfer complete directories separately and verify [manifest hashes](../reports/e1_source_provenance.json). Do not retrain/overwrite them to obtain copies. On Mac, normalize old JSON's backslash path strings in the consumer, preserving historical files.

Data, `.venv`, caches and full logs are excluded too. The [local audit](../reports/local_gpu_training_audit.md) references workstation-only `logs/` helpers; those paths are not supplied by Git.

## Provenance and portable verification

Historical identity stays **`a9ff458254a42209a9eaecc51aacbb21f9f36a82-dirty`**, digest **`59560f64de4bc0d2201a4c4af505ea690453c25f246f0d9fbbcd00588644f793`**. All 51 covered files and the committed four-file patch matched the archive; no post-training implementation/config changes were added.

Git normalizes the original 45 CRLF/six LF files to LF. The standard-library verifier checks LF hashes/Git blobs, reconstructs historical bytes in memory, verifies the original digest, and checks result hashes/statistics without training or inference:

```text
python reports/reproducibility/verify_e1.py
```

Add `--check-local-files` after transferring all original train/dev files and checkpoints to check their hashes. Original CUDA re-evaluation was part of E1; this verifier does not repeat it. LF transport checks do not certify macOS runtime behavior.

The [Windows freeze](../reports/reproducibility/pip_freeze_windows.txt) is evidence, not a Mac lockfile. Mac needs compatible CPU torch and the existing arm64 SciPy wheel marker. JDK/VnCoreNLP models are needed for fresh segmentation; the wrapper handles macOS `JAVA_HOME` and cwd restoration. Pre-segmented GPU inputs need no Java.

Relevant Windows publication tests: **117 passed, 6 skipped, 2 deselected**, with tiny synthetic CPU fixtures and cached tokenizer. Invoke `python -m pytest tests`, not unscoped discovery (which can collect archived test copies under ignored `logs/`). For the same dev-only scope, add:

```text
--deselect=tests/test_phobert_token.py::test_gold_word_round_trip[test]
--deselect=tests/test_to_bio.py::test_roundtrip_on_full_split[test]
```

Skips concern Windows symlink/POSIX permissions, VnCoreNLP models and CRF/LR weights. Mac pytest is unverified and must be rerun there. `--require-cuda` intentionally fails on CPU-only Mac; omit it only for isolated CPU debugging. MPS is not an E1 result device.

## Actual missing implementation

1. `src/models/phobert_seq.py`: docstring only; no Stage 2 model/data/fit/load code.
2. `scripts/05_train_stage2.py --model phobert`: explicitly raises `NotImplementedError`. Existing majority/LR code trains on gold train spans and evaluates gold dev spans.
3. `src/pipeline/predict.py`: only `MLModels`/CRF→LR implemented; `_ml_models` rejects `dl`. Public signatures are currently typed around ML models; extend them deliberately and retain existing callers/tests.
4. `scripts/06_evaluate.py`: accepts `--system dl` but calls the unimplemented DL pipeline. Its generic tables do not make the DL system executable.
5. `scripts/07_error_sample.py`: raises `NotImplementedError`; no successful SYS-DL error sample is available.
6. The demo's SYS-DL selection is not evidence of a working pipeline. Update/verify it after both DL stages and pipeline loading work.

## Intended Phase 7 experiment structure (not implemented)

- **Stage 2 input/target:** specification M4 pairs aspect with segmented opinion-span text (`<aspect> </s> <span>`); three polarity classes POSITIVE/NEGATIVE/NEUTRAL. The plan suggests Vietnamese aspect names, but that mapping/input format must be explicitly chosen, documented, serialized and tested before training; no implementation choice has already been verified here. Keep extraction by original character offsets and segmentation consistent between gold spans and predicted spans.
- **Current configuration:** `configs/phobert_seq.yaml` requests `vinai/phobert-base`, seeds 42/1234/2026, lr 3e-5, five epochs, batch 16 × accumulation 1, max_length 256, warmup 0.1, FP16. The specification permits 3–5 epochs and selects by dev macro-F1. The stub config does not yet specify every optimizer/clipping detail from the Stage 1 loop; implement and record actual defaults explicitly. Do not describe missing training/save/load/summary CLI support as already present.
- **E2 / oracle polarity diagnostic:** train on gold train spans with their gold aspects; select using **gold dev spans**, dev polarity macro-F1. Report accuracy, per-polarity P/R/F1, NEUTRAL recall and 3×3 confusion. Compare with existing majority/LR gold-span E2 metrics. This isolates Stage 2; it is not genuine end-to-end performance.
- **E7 oracle:** apply Stage 2 to gold spans/aspects and score exact/partial joint triples as a diagnostic upper route that supplies Stage 1. Label it oracle explicitly.
- **E7 genuine pipeline:** for each seed i, pair **E1 Stage 1 seed i** with Stage 2 seed i. Generate Stage 1 spans/aspects from inference-mode tokenization/words (no gold cuts), classify their polarity, and score `(start, end, aspect, polarity)` against gold. Use the repository's original-character exact/partial matching and macro over 30 labels. Report three-seed mean ± sample std; keep oracle and pipeline results separate.
- Preserve all E1 paths and use isolated Stage 2/debug/result namespaces. Check train/dev schema, offset and word/subword alignment, deterministic label IDs, FP16/device gating, save/reload and per-seed comparability before full GPU runs. New architecture and training work requires its own implementation/validation; this handoff does not certify it.
- Keep model selection on dev. Test remains sealed until final configs are frozen under the specification; do not run test to debug Phase 7 or decide the 8-versus-10-epoch question.

## Remaining risks and blockers

- Stage 2 and full SYS-DL are not implemented; Phase 7 readiness is source handoff readiness, not readiness to launch full training.
- Mac data/checkpoint transfer and platform dependencies still need verification. Git source/results alone cannot run the complete demo or independent model inference.
- All Stage 1 best epochs are at 8, so convergence is not established. A longer schedule would be a new experiment, not a resume; existing model-only checkpoints omit optimizer/scheduler/scaler/RNG state.
- The official supplied split contains one train/dev text overlap and four excess duplicate train texts. Keep the split fixed and disclose possible leakage. STORAGE has only 18 dev gold spans; its F1 varies strongly across seeds.
- Checkpoint replacement retries transient Windows `PermissionError` (10 attempts, 0.1 s) and keeps/restores backups on handled failures. The two renames are not a single atomic swap; checkpoint and result JSON publication are not one transaction. A hard kill can leave a missing destination/backup or mismatched metadata. Preserve evidence and recheck hashes/metrics before trusting interrupted-run artifacts. Standard CLI names can overwrite previous runs: preflight paths before future execution.
- Historical results keep their dirty training identity. Publication commits, new verifier and documentation are subsequent evidence, not a rewritten claim that those clean commits were used during the old run.

No dataset splits, checkpoints or historical metrics were changed by this handoff.
