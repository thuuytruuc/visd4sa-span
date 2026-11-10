# Phase 6 E1: convergence and research findings

Publication audit: 2026-11-10 (Asia/Saigon). This is a read-only analysis of the completed eight-epoch runs. No E1 retraining, checkpoint replacement, test evaluation or Phase 7 implementation was performed.

## Evidence and provenance

Training used `a9ff458254a42209a9eaecc51aacbb21f9f36a82-dirty`, source digest `59560f64de4bc0d2201a4c4af505ea690453c25f246f0d9fbbcd00588644f793`. All 51 covered Python/config/test/requirements files still matched the archived bytes before publication. Source commit `d99b0184be10737e4b95b50bc6e1a642b7a4f51f` commits exactly the four-file archived E1 patch. Results commit `9dbbf9f89f6ff7ea6fa850e0b4c7a7ae849b969c` adds the historical metrics and portable provenance evidence. Later documentation and publication tools did not produce the historical models.

See [provenance manifest](../reports/e1_source_provenance.json), [full GPU audit](../reports/local_gpu_training_audit.md), [history CSV](../reports/tables/dev_e1_epoch_history.csv), and [convergence CSV](../reports/tables/dev_e1_convergence.csv). Original per-seed/summary JSON and original CSV/LaTeX result files retain their bytes locally and their measured values and run metadata in Git. Git normalizes CRLF to LF: the verifier reconstructs historical line endings in memory and checks the original aggregate digest as well as LF hashes and committed blob IDs.

## Every epoch: dev exact span + aspect micro F1 (%)

Scores are from `metrics.history[].exact_micro_f1` × 100, inference-mode words decoded to original character offsets. They are not token accuracy or gold-cut seqeval scores.

| Epoch | Seed 42 | Seed 1234 | Seed 2026 |
|---|---:|---:|---:|
| 1 | 46.6206 | 45.7509 | 48.1682 |
| 2 | 54.9357 | 54.9431 | 53.4110 |
| 3 | 56.6292 | 56.1829 | 56.3857 |
| 4 | 57.7268 | 58.9082 | 57.4192 |
| 5 | 59.1736 | 58.4138 | 58.3621 |
| 6 | 59.0688 | 57.9375 | 58.5185 |
| 7 | 59.0022 | 58.5744 | 59.0469 |
| 8 | 59.7879 | 59.0803 | 59.0991 |

## Final transitions

F1 columns are percentages; changes are percentage points (pp), not relative percent improvements. The 0.3 pp reference is diagnostic only.

| Seed | Epoch 6 F1 (%) | Epoch 7 F1 (%) | Epoch 8 F1 (%) | Δ6→7 (pp) | Δ7→8 (pp) | Best epoch | Assessment |
|---|---:|---:|---:|---:|---:|---:|---|
| 42 | 59.0688 | 59.0022 | 59.7879 | -0.0666 | +0.7858 | 8 | No clear plateau; late rebound after a small dip. |
| 1234 | 57.9375 | 58.5744 | 59.0803 | +0.6369 | +0.5060 | 8 | Still improving in both final transitions; not a clear plateau. |
| 2026 | 58.5185 | 59.0469 | 59.0991 | +0.5284 | +0.0523 | 8 | Last increment small; preceding +0.5284 pp prevents a clear sustained-plateau claim. |

All best epochs are at the eight-epoch boundary. The final transition exceeds 0.3 pp for two seeds. Seed 2026's final +0.0523 pp alone is not evidence of convergence across seeds. Dev trajectories are noisy; seed 42 dips before recovering and seed 1234 recovers from epochs 5–6. None establishes that another schedule will improve generalization.

## Training loss

| Epoch | Seed 42 loss | Seed 1234 loss | Seed 2026 loss |
|---|---:|---:|---:|
| 1 | 1.578036 | 1.584450 | 1.561247 |
| 2 | 0.712571 | 0.722822 | 0.707917 |
| 3 | 0.530096 | 0.535317 | 0.526819 |
| 4 | 0.410874 | 0.416091 | 0.415512 |
| 5 | 0.326466 | 0.336737 | 0.328278 |
| 6 | 0.267803 | 0.276372 | 0.273586 |
| 7 | 0.227869 | 0.234660 | 0.233966 |
| 8 | 0.202255 | 0.209949 | 0.207245 |

Training loss decreases at every epoch for every seed. This supports continued fitting, not proof of improved unseen-data performance. Validation loss, learning-rate traces and skipped GradScaler-update counts were not recorded; no values are inferred for them.

## Recommendation: CONSIDER A NEW TEN-EPOCH EXPERIMENT

The boundary best epochs, two substantial final improvements and decreasing train losses scientifically justify considering a controlled longer-horizon diagnostic. They do not require retraining, invalidate the completed E1, or justify replacing it with whichever run scores higher on dev. Keep the eight-epoch E1 as the completed, published experiment and proceed with its frozen checkpoints for the Phase 7 handoff. A ten-epoch experiment needs separate explicit authorization and an experiment plan decided before execution.

The actual loop uses AdamW (lr 3e-5, weight decay 0), linear warmup/decay, warmup ratio 0.1, FP16 GradScaler and gradient clipping 1.0. At 7,785 comments and batch 16 × accumulation 1, there are 487 loader batches/epoch: the configured eight-epoch schedule plans 3,896 optimizer-update slots and 389 warmup steps. A fresh ten-epoch schedule plans 4,870 slots and 487 warmup steps. Scheduler steps occur only on successful scaled optimizer updates; actual skipped counts are unavailable. The eight-epoch schedule targets zero LR at its own horizon, so appending two epochs cannot reproduce the LR trajectory of a ten-epoch run configured from the start.

Saved checkpoints contain model/tokenizer/config, not full optimizer/scheduler/scaler/RNG resume state. Any authorized ten-epoch experiment should therefore start fresh from the same pinned PhoBERT base, use all three seeds and the same RTX 5060 Ti, preserve effective batch 16, and use new config/result/checkpoint names. Keep both eight- and ten-epoch results; report all seeds and the planned comparison, do not select a winner merely because a dev score is higher. Do not use test for this decision. Nothing in this publication task runs that experiment or changes `configs/phobert_token.yaml`.

## CRF versus PhoBERT on the same development split

Project heuristic: call a mean advantage clear only if the difference exceeds PhoBERT's sample standard deviation across its three seeds. This is a descriptive rule; it is not a significance test, confidence interval, or estimate of CRF uncertainty. Three seeds and a single split do not establish formal statistical significance.

| Metric (%) | CRF | PhoBERT mean ± sample std | Difference (pp) | Interpretation |
|---|---:|---:|---:|---|
| exact micro F1 | 59.0600 | 59.3225 ± 0.4032 | +0.2625 | No clear PhoBERT advantage |
| exact macro F1 | 55.7504 | 56.8612 ± 1.2340 | +1.1108 | No clear PhoBERT advantage |
| partial micro F1 | 82.5894 | 82.9068 ± 0.4624 | +0.3174 | No clear PhoBERT advantage |
| partial macro F1 | 78.0552 | 81.2661 ± 0.6782 | +3.2109 | PhoBERT advantage under the heuristic |

CRF exact precision is higher (62.75% versus PhoBERT 55.25%); PhoBERT exact recall is higher (64.04% versus CRF 55.78%). PhoBERT has **not conclusively beaten CRF on exact F1**. Its partial macro result passes the project's stated heuristic, with that qualification.

STORAGE has only **18 gold dev spans**. Exact F1 is CRF 44.44% versus PhoBERT 46.85% ± 11.32 pp, with seed scores 50.00%, 56.25%, 34.29%. This is especially unstable; avoid strong per-aspect conclusions from that support.

## Dataset, hardware and comparison limits

Actual E1: local Windows 11, RTX 5060 Ti 16 GB, Python 3.10.21, torch 2.14.1+cu130, CUDA FP16, seeds 42/1234/2026, eight epochs. Originally planned RTX 3080 cloud infrastructure and historical smoke-test notes are retained only as planning/history; no completed RTX 3080 E1 baseline is evidenced by these artifacts. Phase 7 is intended for the same local RTX 5060 Ti unless explicitly changed later.

The supplied official splits contain one exact/normalized text overlap between train and dev, plus four excess duplicate train texts. This is a leakage limitation. All eight copied train/dev files and all checkpoint files still matched the original hashes in this publication audit. Official splits are preserved, not deduplicated.

The original paper's reference row is **test**, whereas these CRF/PhoBERT numbers are **dev**, with the project's P3 annotation cleanup. The paper's row is context only; it cannot support a direct ranking or a claim of a performance gap on the same evaluation set. No test-set evaluation occurred here.

## Checkpoint and publication limitations

`_replace` retries PermissionError only on Windows, at most ten attempts with 0.1 s between retries; on other systems it raises immediately. Unique temporary directories, closed model/tokenizer save calls, releasing the reloaded model before renaming, and backup/rollback reduce Windows locking risk. Injected-failure tests cover transient locks, swap failure and failed rollback preserving the old backup.

Each rename is a filesystem operation, but moving the old destination aside and installing the new directory is **not one atomic directory transaction**: readers can see a temporary missing path. A process kill can leave the previous checkpoint in `.old.tmp`. Checkpoint-directory publication and atomic result-JSON writing are also separate operations; a kill between them can leave a new checkpoint with an old/missing result. The historical successful runs were independently verified, so this risk did not invalidate their recorded outputs. Future interrupted runs require explicit checkpoint/result/hash consistency checks. No unmeasured strengthening of these guarantees is claimed.

The standard CLI can replace an existing run with the same name. The original local runner preflighted output paths; that ignored runtime runner is not shipped by Git. Use fresh output paths and explicit preflight checks in future work, preserving completed E1 outputs.

The original audit references ignored local logs/scripts at `F:\visd4sa-span\logs`; these paths document the workstation evidence, not files automatically available on the Mac. The new published verifier and compact manifest provide portable source/result integrity checks; datasets and model weights require a separate authorized transfer.

## Publication validation

Relevant suite: `python -m pytest tests -q -rs` with the two actual test-split round-trip cases deselected: **117 passed, 6 skipped, 2 deselected**. Skips: unavailable Windows symlink privilege/POSIX permissions, VnCoreNLP models, and local CRF/LR weights. The first root-discovery call collected duplicate tests inside the source archive and failed collection; its log was retained and the scoped command passed. Run the scoped command to avoid traversing archived snapshots. Tests use synthetic tiny CPU models; no new E1 experiment was executed.

Portable verifier: `python reports/reproducibility/verify_e1.py` (standard library + Git only). Add `--check-local-files` only on a machine with the original data/checkpoints; it hashes those files, without inference, training or test access. Mac execution and Phase 7 training are not claimed to have been tested in this task.
