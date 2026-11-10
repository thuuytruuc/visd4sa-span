# Phase 7 GPU training audit: PhoBERT Stage 2 (E2) and end-to-end SYS-DL (E7)

Ngày chạy: 2026-11-10 (Asia/Saigon), Windows 11, RTX 5060 Ti. Mọi số liệu dưới đây là **dev**; không đọc hay đánh giá `test.jsonl` (file này không có trong `data/processed` của máy này).

## Environment

| Thành phần | Giá trị thực tế |
|---|---|
| OS | Windows 11 Pro 10.0.26200 |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB (15.9 GiB khả dụng), compute capability 12.0 |
| Driver | 610.88 (CUDA UMD 13.3) |
| Python | 3.10.21 (`F:\visd4sa-span\.venv`) |
| PyTorch | 2.14.1+cu130, CUDA runtime 13.0 |
| transformers / scikit-learn | 5.20.2 / 1.7.2 |
| Base model | `vinai/phobert-base`, revision `01daacda68afe13d83023d16ec647239e344a1e6` (giống E1), `HF_HUB_OFFLINE=1`; resolver offline đọc `pytorch_model.bin` của snapshot này |

Kiểm tra: `nvidia-smi`; phép nhân ma trận FP16 thật trên CUDA cho kết quả hữu hạn; `pip check` không lỗi; `scripts/check_env.py` OK (train step FP16 0.11 s/batch 16×256, peak 3.3 GiB). VnCoreNLP/Java không cài vì E7 đọc segmentation đã tính sẵn trong `data/processed`.

## Dataset and checkpoints

| Input | SHA-256 | Khớp audit Phase 6 |
|---|---|---|
| `data/processed/train.jsonl` | `1F3B0947…B558D135` | có (`logs/local_audit_20261109/data_copy_manifest.json`) |
| `data/processed/dev.jsonl` | `12C05ED6…7BBC41E` | có |
| `checkpoints/phobert_token_seed42/model.safetensors` | `584cab4f…db694` | có (`e1_phobert_dev_42_verified.json`) |
| `checkpoints/phobert_token_seed1234/model.safetensors` | `dc392e31…a1b05` | có |
| `checkpoints/phobert_token_seed2026/model.safetensors` | `c30e9af1…46ce6` | có |

Ba checkpoint E1 được load trên CUDA: `RobertaForTokenClassification`, 21 nhãn, `label2id` khớp `TAGS`, mọi weight hữu hạn. E1 không bị train lại hay ghi đè. Nhãn Stage 2: `POSITIVE=0, NEGATIVE=1, NEUTRAL=2` (`POLARITIES` trong `src/data/validate.py`), lưu trong `config.json` của mỗi checkpoint.

Stage 2 artifacts (không commit, nằm trong `checkpoints/`): `phobert_seq_seed42`, `phobert_seq_seed1234`, `phobert_seq_seed2026` (`RobertaForSequenceClassification`, reload thành công, mọi weight hữu hạn).

## Testing

`pytest tests --deselect "tests/test_phobert_token.py::test_gold_word_round_trip[test]" --deselect "tests/test_to_bio.py::test_roundtrip_on_full_split[test]"`:
**152 passed, 6 skipped, 2 deselected, 0 failed** (42.7 s), gồm toàn bộ `tests/test_phobert_seq.py`.

Skip: symlink không có quyền (Windows), POSIX permission bits, VnCoreNLP chưa cài (3), `checkpoints/crf.crfsuite`/`lr.joblib` không có trên máy này (1).

Ghi chú: chạy `pytest` không chỉ định thư mục sẽ lỗi collection (11 errors) vì pytest quét cả bản snapshot nguồn trong `logs/source_snapshots/`; phải chạy `pytest tests`. Không sửa code nào.

## Stage 2 smoke test

`05_train_stage2.py --model phobert --config configs/phobert_seq.yaml --limit 200 --epochs 1 --require-cuda --name phase7_smoke_debug`: cuda, fp16, 599 span train thật / 3582 span dev, loss 0.8500, dev accuracy 0.6441, macro-F1 0.2683, NEUTRAL recall 0 (mẫu nhỏ), peak VRAM 2.59 GiB, checkpoint lưu → reload → predict được, weights hữu hạn, không OOM / lỗi kernel / lỗi khóa file. Artifacts debug (`checkpoints/phase7_smoke_debug`, `reports/results/phase7_smoke_debug.json`) bị git-ignore và không được báo cáo như kết quả.

## Execution state and independent E2 verification

Kiểm tra lại sau khi training kết thúc: không còn tiến trình `python.exe` nào, GPU 1% / 2.4 GiB (chỉ ứng dụng desktop). `logs/e2_exitcodes.txt`: seed 42 exit 0 (10:33:05–10:46:34), 1234 exit 0 (10:46:34–11:00:40), 2026 exit 0 (11:00:40–11:15:01); dòng cuối mỗi log là `wrote checkpoints\phobert_seq_seed<seed> …`, khớp exit code. Thời điểm ghi `model.safetensors` (10:41, 10:57, 11:09) trùng thời điểm kết thúc best epoch (3, 4, 3).

Script độc lập (process riêng, `logs/e2_verify.log`) cho mỗi seed: đủ 6 file (`config.json`, `model.safetensors` 540,026,460 B, `vocab.txt`, `bpe.codes`, `tokenizer_config.json`, `added_tokens.json`); `RobertaForSequenceClassification`, 135,000,579 tham số; `id2label` = `{0: POSITIVE, 1: NEGATIVE, 2: NEUTRAL}`; mọi weight hữu hạn; `seed`, `limit=None`, 5/5 epoch, GPU RTX 5060 Ti, `fp16_used=True`, selection "dev macro-F1 per epoch, gold spans", commit sạch `abc100e`; `best_epoch` = argmax macro-F1 của history; **chấm lại toàn bộ 3,582 gold dev span từ checkpoint cho accuracy/macro-F1 trùng giá trị đã lưu** (sai số < 1e-9). Kết quả: 15/15 kiểm tra OK cho cả ba seed.

| Seed | `model.safetensors` SHA-256 (prefix) |
|---|---|
| 42 | `186772c5dc942490` |
| 1234 | `29f52d6a8cd72d62` |
| 2026 | `4e7b29330d50de9e` |

## E2 results

Cấu hình (`configs/phobert_seq.yaml`, không đổi): lr 3e-5, 5 epochs, batch 16 × accumulation 1, max_length 256, warmup 0.1, weight decay 0, max_grad_norm 1, FP16. Input `<s> aspect words </s></s> segmented span </s>`. Train trên 24,771 gold train spans, chọn epoch theo **macro-F1 trên 3,582 gold dev spans** (oracle/diagnostic, không phải pipeline). Không span nào bị truncate.

| Seed | Best epoch | Accuracy | Macro F1 | POS P/R/F1 | NEG P/R/F1 | NEU P/R/F1 | Thời gian | Peak VRAM |
|---|---:|---:|---:|---|---|---|---:|---:|
| 42 | 3 | 95.28 | 90.41 | 95.71 / 98.17 / 96.93 | 97.14 / 92.84 / 94.94 | 81.60 / 77.23 / 79.36 | 788 s | 2.62 GiB |
| 1234 | 4 | 94.78 | 88.30 | 96.90 / 96.65 / 96.77 | 94.85 / 95.29 / 95.07 | 72.89 / 73.21 / 73.05 | 826 s | 2.61 GiB |
| 2026 | 3 | 94.89 | 89.00 | 96.90 / 96.56 / 96.73 | 94.34 / 95.67 / 95.00 | 76.50 / 74.11 / 75.28 | 839 s | 2.61 GiB |
| **Mean ± sample std** | | **94.98 ± 0.26** | **89.24 ± 1.08** | F1 96.81 ± 0.10 | F1 95.00 ± 0.06 | R 74.85 ± 2.11, F1 75.90 ± 3.20 | | |

Với phân loại một nhãn 3 lớp, micro F1 = accuracy. Best epoch khớp argmax history cho cả ba seed; cả 5 epoch hoàn tất, loss giảm đều (≈0.37 → 0.08), không NaN/Inf. `--summarize` (`reports/tables/dev_e2_stage2.csv`) khớp với mean/std tính lại từ từng file seed.

**NEUTRAL analysis.** LR baseline (C=10, class_weight None, `reports/results/e2_lr_dev.json`) có NEUTRAL recall **54.91%** (123/224). PhoBERT: **77.23 / 73.21 / 74.11%** (173, 164, 166 / 224), trung bình **74.85 ± 2.11%**, tức +19.9 điểm, cùng định nghĩa (recall trên gold dev spans, cùng `polarity_scores`). Không có regression, nên không cần điều tra prediction collapse. Confusion matrix (hàng = gold POS/NEG/NEU):

- seed 42: `[[2254,15,27],[64,986,12],[37,14,173]]`
- seed 1234: `[[2219,32,45],[34,1012,16],[37,23,164]]`
- seed 2026: `[[2217,41,38],[33,1016,13],[38,20,166]]`

NEUTRAL vẫn là lớp khó nhất (6.3% span dev); lỗi chủ yếu là NEUTRAL→POSITIVE (37–38 span mỗi seed). NEUTRAL F1 có std lớn nhất (3.20), dễ thấy với 224 mẫu.

**Phân bố lớp và collapse.** Train: POS 15,203 (61.4%), NEG 7,999 (32.3%), NEU 1,569 (6.3%); dev: 2,296 (64.1%), 1,062 (29.6%), 224 (6.3%) — cùng tỷ lệ NEUTRAL. Số dự đoán theo lớp (POS/NEG/NEU) trên dev: seed 42 2355/1015/212, 1234 2290/1067/225, 2026 2288/1077/217 — gần phân bố gold, không dồn về lớp đa số. LR dự đoán 2283/1118/181: ít NEUTRAL hơn hẳn, nên recall NEUTRAL thấp (54.91) dù precision 67.96. PhoBERT tăng cả precision (72.9–81.6) lẫn recall NEUTRAL.

**Epoch history (train loss / dev macro-F1).** Loss giảm đều 0.38 → 0.08 trong khi dev macro-F1 đạt đỉnh ở epoch 3–4 rồi đi ngang hoặc giảm nhẹ (42: 90.41 → 89.09; 1234: 88.30 → 87.94; 2026: 89.00 → 88.98). Đây là dấu hiệu overfit nhẹ sau epoch 3–4; chọn checkpoint theo dev macro-F1 đã tránh nó, đổi lại số dev hơi lạc quan vì dev vừa dùng để chọn epoch. NEUTRAL recall dao động 63–79% giữa các epoch: lớp nhỏ nhạy với từng cập nhật.

**Quan sát và giả thuyết.** Quan sát: trên cùng tập 3,582 gold dev span, PhoBERT hơn LR ở mọi lớp (F1 POS +2.3, NEG +5.6, NEU +15.2 điểm; macro +7.7 > std 1.08, theo heuristic dự án là lợi thế rõ). Giả thuyết (chưa kiểm chứng): PhoBERT dùng ngữ cảnh và thứ tự từ trong span (phủ định, so sánh, "tạm được"), còn TF-IDF + LR chỉ thấy n-gram; cặp đầu vào aspect–span cũng cho phép mô hình phụ thuộc aspect.

## E7 results

Ghép theo seed (đọc từ `config.checkpoint` của mỗi file kết quả):

| Seed | Stage 1 | Stage 2 |
|---|---|---|
| 42 | `checkpoints/phobert_token_seed42` | `checkpoints/phobert_seq_seed42` |
| 1234 | `checkpoints/phobert_token_seed1234` | `checkpoints/phobert_seq_seed1234` |
| 2026 | `checkpoints/phobert_token_seed2026` | `checkpoints/phobert_seq_seed2026` |

Pipeline: Stage 1 trên inference-mode segmentation (không thông tin gold) → span dự đoán → Stage 2 trên inference-mode words của span dự đoán. Oracle dùng gold span + gold-mode words, chỉ là diagnostic. Đánh giá bộ `[start, end, ASPECT#POLARITY]` theo offset ký tự gốc.

**Stage 1 consistency** (exact micro F1 tính lại trong E7 so với E1): 42: 59.7879 = 59.7879; 1234: 59.0803 = 59.0803; 2026: 59.0991 = 59.0991 (chênh 0.0e+00). Không có `WARNING: differs`.

| Seed | Pipeline exact P / R / F1 | Exact macro F1 | Pipeline partial P / R / F1 | Partial macro F1 | Oracle micro / macro F1 |
|---|---|---:|---|---:|---|
| 42 | 53.71 / 62.26 / 57.67 | 46.50 | 73.00 / 84.62 / 78.38 | 64.00 | 95.28 / 87.70 |
| 1234 | 52.84 / 61.36 / 56.78 | 46.57 | 72.00 / 83.61 / 77.37 | 65.87 | 94.78 / 87.81 |
| 2026 | 52.82 / 61.11 / 56.67 | 45.36 | 72.73 / 84.14 / 78.02 | 66.82 | 94.89 / 87.42 |
| **Mean ± std** | **53.12 ± 0.51 / 61.58 ± 0.60 / 57.04 ± 0.55** | **46.14 ± 0.68** | **72.58 ± 0.52 / 84.12 ± 0.50 / 77.92 ± 0.51** | **65.56 ± 1.44** | **94.98 ± 0.26 / 87.64 ± 0.21** |

Nguồn: `reports/tables/dev_dl_e7_triple.csv`, `reports/results/eval_dl_dev*.json`. Kiểm tra lại từ `checkpoints/predictions/dl_dev_<seed>.jsonl` (1,112 comment mỗi seed): offset và aspect của triple pipeline trùng đúng span Stage 1 dự đoán (không dùng gold span), oracle trùng gold span; 809/814/816 comment có tập span pipeline khác gold. Mean ± std tính lại từ ba JSON khớp CSV summary. Stage 1 dự đoán ~4,150 span so với 3,582 gold, nên precision thấp hơn recall.

Per-polarity pipeline (tự tổng hợp từ `per_label` tp/pred/gold của evaluator, không phải bảng chính thức), exact F1: POSITIVE 64.30 ± 0.15, NEGATIVE 44.67 ± 1.02, NEUTRAL 40.59 ± 0.41; partial F1: 81.89 ± 0.30, 74.20 ± 1.41, 54.31 ± 0.52. Per-label exact F1 (30 nhãn) có trong `per_label` của từng file seed; các nhãn hiếm (STORAGE#*, DESIGN#NEUTRAL, SER&ACC#NEUTRAL, gold ≤ 4) dao động rất lớn giữa các seed và không nên diễn giải.

**Error propagation.** Oracle exact 94.98 → pipeline exact 57.04 (−37.9 điểm). Trên các span Stage 1 dự đoán đúng exact, Stage 2 gán đúng polarity 96.15 ± 0.29% (2230/2312, 2198/2287, 2189/2283), nên triple exact F1 (57.04) ≈ Stage 1 exact F1 (59.32) × ~0.96. Gần như toàn bộ mất mát đến từ ranh giới span và aspect ở Stage 1; partial pipeline (77.92) cho thấy phần lớn span bị lệch ranh giới chứ không bị bỏ sót.

## Comparison (dev, SYS-ML vs SYS-DL)

| Mức | Metric | SYS-ML (CRF + TF-IDF/LR, 1 run) | SYS-DL (PhoBERT, 3 seeds) |
|---|---|---:|---:|
| Stage 1 | exact micro F1 | 59.06 | 59.32 ± 0.40 |
| Stage 1 | partial micro F1 | 82.59 | 82.91 ± 0.46 |
| Stage 2 (gold spans) | accuracy | 91.04 | 94.98 ± 0.26 |
| Stage 2 (gold spans) | macro F1 | 81.54 | 89.24 ± 1.08 |
| Stage 2 (gold spans) | NEUTRAL recall | 54.91 | 74.85 ± 2.11 |
| E7 oracle | triple exact micro / macro F1 | 91.04 / 79.24 | 94.98 / 87.64 |
| E7 pipeline | exact P / R | 58.73 / 52.21 | 53.12 / 61.58 |
| E7 pipeline | exact micro / macro F1 | 55.28 / 42.03 | 57.04 ± 0.55 / 46.14 ± 0.68 |
| E7 pipeline | partial micro / macro F1 | 75.50 / 58.61 | 77.92 ± 0.51 / 65.56 ± 1.44 |

Quy tắc dự án (`docs/project-spec.md` §7): chỉ gọi là lợi thế rõ khi chênh lệch trung bình lớn hơn std giữa seed; đây là heuristic mô tả, không phải kiểm định thống kê. SYS-ML tất định, chạy 1 lần.

| Metric (dev, pipeline) | SYS-ML | SYS-DL mean ± SD | Chênh lệch | Kết luận (heuristic) |
|---|---:|---:|---:|---|
| Exact triple micro F1 | 55.28 | 57.04 ± 0.55 | +1.76 | DL hơn rõ (1.76 > 0.55) |
| Exact triple macro F1 | 42.03 | 46.14 ± 0.68 | +4.11 | DL hơn rõ |
| Partial triple micro F1 | 75.50 | 77.92 ± 0.51 | +2.42 | DL hơn rõ |
| Partial triple macro F1 | 58.61 | 65.56 ± 1.44 | +6.95 | DL hơn rõ |
| Stage 1 exact micro F1 (tham chiếu) | 59.06 | 59.32 ± 0.40 | +0.26 | Không rõ (0.26 < 0.40) |
| Stage 2 macro F1, gold span (tham chiếu) | 81.54 | 89.24 ± 1.08 | +7.70 | DL hơn rõ |

Cả hai hệ được chấm trên cùng 1,112 comment / 3,582 gold span dev, cùng evaluator.

SYS-DL hơn rõ ở Stage 2 (macro F1 +7.7, NEUTRAL recall +19.9). Ở Stage 1 hai hệ gần như ngang nhau (+0.26 exact, nhỏ hơn std giữa seed). End-to-end exact micro F1 hơn +1.8 điểm, chủ yếu nhờ Stage 2; SYS-ML thiên precision, SYS-DL thiên recall. SYS-ML chỉ có một run nên không có std; đây không phải kiểm định ý nghĩa thống kê. Dòng "Paper, exact (test)" trong bảng E7 (62.38 / 45.70) là số **test** của bài gốc, không xếp hạng trực tiếp với số dev.

## Reproducibility

- Source commit cho mọi run E2/E7: `abc100e365eec9ca59b369c1d835eb2729318e87` (sạch, ghi trong trường `commit` của mỗi JSON). Kết quả commit ở `bab029c`.
- Config: `configs/phobert_seq.yaml` (Stage 2), `configs/phobert_token.yaml` (E1, không dùng để train lại). Seeds 42, 1234, 2026.
- Env: `HF_HUB_OFFLINE=1`, `PYTHONIOENCODING=utf-8`, interpreter `.\.venv\Scripts\python.exe`.
- Lệnh:
  - `scripts\05_train_stage2.py --model phobert --config configs\phobert_seq.yaml --seed <seed> --require-cuda` (tuần tự qua `logs\run_e2.ps1`, kiểm `$LASTEXITCODE` từng seed)
  - `scripts\05_train_stage2.py --model phobert --config configs\phobert_seq.yaml --summarize`
  - `scripts\06_evaluate.py --system dl --seed <seed>` rồi `--summarize`
- Logs (workstation, không commit): `logs/e2_phobert_{42,1234,2026}.log`, `logs/e2_exitcodes.txt`, `logs/e2_summary.log`, `logs/eval_dl_{42,1234,2026}.log`, `logs/eval_dl_summary.log`, `logs/phase7_smoke.log`, `logs/phase7_pytest.log`.
- Outputs: `reports/results/e2_phobert_dev{,_42,_1234,_2026}.json`, `reports/results/eval_dl_dev{,_42,_1234,_2026}.json`, `reports/tables/dev_e2_stage2.{csv,tex}`, `reports/tables/dev_dl_e7_triple.{csv,tex}`, `reports/figures/dev_dl_seed{42,1234,2026}_confusion_{aspect,polarity}.pdf`; predictions offsets-only ở `checkpoints/predictions/dl_dev_<seed>.jsonl` (không commit).

## Issues

1. `pytest` không có đối số thu thập nhầm `logs/source_snapshots/` → dùng `pytest tests`. Có thể thêm `testpaths = tests` vào cấu hình pytest sau; chưa sửa vì không cần cho Phase 7.
2. Transformers in LOAD REPORT về head pooler/lm_head UNEXPECTED và `classifier.*` MISSING khi khởi tạo từ base model: đúng kỳ vọng với head phân loại mới.
3. PowerShell `Get-Content` hiển thị `±` thành `Â±` (đọc UTF-8 không BOM theo codepage hệ thống); file CSV thực tế là UTF-8 đúng.
4. Rủi ro còn lại: chọn epoch E2 theo dev nên số dev hơi lạc quan; NEUTRAL chỉ có 224 span dev; SYS-ML chỉ 1 run; chưa đánh giá test (đúng spec: test chạy một lần sau khi đóng băng config).
5. Không có lỗi, OOM, NaN hay khác biệt Stage 1 nào; không sửa source.

## Git

- Branch: `phase7-phobert-seq` (tracking `origin/phase7-phobert-seq`).
- Results commit: `bab029c` "E2 and E7 PhoBERT results on RTX 5060 Ti", push `abc100e..bab029c` thành công, không force push.
- Audit report: `b2bddc7`, sau đó bổ sung phần kiểm tra độc lập và so sánh ở commit kế tiếp trên cùng nhánh. E2/E7 không chạy lại khi bổ sung; kết quả ở `bab029c` giữ nguyên.
- PR: https://github.com/thuuytruuc/visd4sa-span/pull/7 (không merge).
