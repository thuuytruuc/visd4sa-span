# ViSD4SA-Span — kiểm toán huấn luyện GPU cục bộ

Thời điểm lập: 2026-11-10T00:09:42+07:00 (Asia/Saigon).
**Kết quả: PASS toàn bộ tiêu chí E1 được yêu cầu.** Ba seed đã chạy đủ 8 epoch trên RTX 5060 Ti; checkpoint được tải lại ở tiến trình độc lập và metric dev khớp hoàn toàn. Không chạy đánh giá test.

## A. Environment audit

| Thành phần | Giá trị thực tế |
|---|---|
| Windows | Microsoft Windows 11 Pro, 10.0.26200, build 26200 |
| Shell | PowerShell Core 7.6.9; `powershell_version.txt` |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| VRAM | 16.0 GB thương mại; 15.928 GiB; nvidia-smi 16.311 MiB |
| Driver | NVIDIA 610.88, WDDM |
| Driver-supported CUDA UMD | 13.3 (theo nvidia-smi; không phải phiên bản Toolkit cài riêng) |
| Python | CPython 3.10.21 (uv managed), `F:\visd4sa-span\.venv\Scripts\python.exe` |
| PyTorch | 2.14.1+cu130, bundled CUDA 13.0 |
| Compute capability | 12.0; arch list `sm_75, sm_80, sm_86, sm_90, sm_100, sm_120` |
| transformers / accelerate | 5.20.2 / 1.15.0 |
| safetensors / tokenizers | 0.8.0 / 0.23.3 |
| numpy / scikit-learn / scipy | 2.2.6 / 1.7.2 / 1.15.3 |

Python 3.10 không có sẵn ban đầu; dùng `uv python install 3.10`, tạo đúng `.venv`. Không sửa execution policy hệ thống. Dùng đường dẫn interpreter trực tiếp, không cần activate. Toàn bộ requirements giữ nguyên phiên bản; pip giữ torch CUDA đã cài. `python -m pip check`: **No broken requirements found**. Phiên bản đầy đủ: `F:\visd4sa-span\logs\local_audit_20261109\pip_freeze.txt` và `pip_list.json`.

Wheel lấy từ [chỉ mục PyTorch cu130 chính thức](https://download.pytorch.org/whl/cu130/torch/). Runtime đã xác minh bằng CUDA allocation, matmul, forward, backward, optimizer đổi trọng số, synchronization và kiểm tra hữu hạn cho cả FP32/FP16. `sm_120` được build hỗ trợ. Driver hiện tại chạy được cu130; không cần cài CUDA Toolkit độc lập.

`scripts/check_env.py` thực sự đã chạy, exit 0, `OK`: PhoBERT FP16 batch 16 × 256, trung bình ~0,12 s/step, peak allocated ~3,3 GiB. Checker gốc không đủ assertion về số hữu hạn/kiến trúc nên bổ sung gate độc lập `gpu_gate.py`. Bằng chứng: `F:\visd4sa-span\logs\local_audit_20261109\gpu_gate.json`, `gpu_gate_final.log`, `check_env.log`.

## B. Repository audit

- Root: `F:\visd4sa-span`; branch `main`; HEAD `a9ff458254a42209a9eaecc51aacbb21f9f36a82`.
- Remote: `https://github.com/thuuytruuc/visd4sa-span.git`; `git ls-remote origin refs/heads/main` trùng HEAD lúc bắt đầu. Worktree ban đầu sạch, không cần pull/fast-forward. Không commit/push.
- Đã đọc README, specification, implementation plan, requirements, configs, source, CLI và tests. Phase 6 có code Stage 1 hoàn chỉnh; chưa có kết quả PhoBERT full trước lần chạy này. Kết quả CRF/LR và báo cáo cũ được giữ nguyên.
- CLI gốc hỗ trợ `--model`, `--config`, `--seed`, `--limit`, `--epochs`, `--batch-size`, `--accumulation`, `--name`, `--summarize`, `--allow-mixed-commits`; `--jobs` dùng cho CRF. Thêm `--allow-dirty`, `--require-cuda` để thực thi đúng yêu cầu không commit và không CPU fallback.
- Training dùng DataLoader `num_workers=0` mặc định; entry point có main guard, chạy được Windows. Mỗi epoch đánh giá toàn bộ dev bằng inference-mode words, không dùng gold cuts để chọn model. Chọn F1 cao nhất, hòa điểm giữ epoch trước; không early stopping, chạy đủ 8 epoch.
- Vòng training AdamW, linear scheduler + warmup, autocast + GradScaler, dynamic padding, clip norm 1.0. Seed đặt cho Python/NumPy/PyTorch/Hugging Face và DataLoader generator. Không bật chế độ deterministic algorithms cứng; ba seed là các lần khởi tạo độc lập, không cam kết bitwise khi đổi driver/runtime.
- Training và kết quả có thể thay thế file/thư mục trùng tên. `run_e1.ps1` kiểm tra không tồn tại checkpoint, in_progress, log và summary trước khi chạy; smoke có tên riêng. Không xóa checkpoint có sẵn.
- Best checkpoint lưu trong `.in_progress`, score lại từ checkpoint đã tải rồi mới publish thư mục cuối. Bản cũ được chuyển sang thư mục backup duy nhất trước swap; rollback nếu swap thất bại. Bản sửa thêm retry Windows và giải phóng model đọc checkpoint trước rename.

### Cấu hình E1 thực tế (giữ nguyên phương pháp)

```yaml
model_name: vinai/phobert-base
seeds: [42, 1234, 2026]
lr: 3.0e-5
epochs: 8
batch_size: 16
gradient_accumulation_steps: 1
max_length: 256
warmup_ratio: 0.1
fp16: true
weight_decay: 0.0
max_grad_norm: 1.0
```

Base-model cache revision: `01daacda68afe13d83023d16ec647239e344a1e6`; chạy offline sau khi tải để cả ba seed dùng cùng revision. Đã gọi resolver thật của transformers ở offline mode: base weights đọc từ `pytorch_model.bin` của revision này; hash trước và sau training không đổi. Hash base weights: `F:\visd4sa-span\logs\local_audit_20261109\base_model_hash.json`; resolver/cache manifest: `base_cache_resolution.log`, `base_cache_manifest.json` (bao gồm bản safetensors conversion được tải nền khi check_env online; full training offline dùng bin). Model = RobertaForTokenClassification của PhoBERT, 21 nhãn (O + B/I × 10 aspect). Không đổi architecture, nhãn, split hay mục tiêu.

Mã nguồn thay đổi được ghi trung thực `a9ff458254a42209a9eaecc51aacbb21f9f36a82-dirty`. `--allow-dirty` tạo bản sao source/config/tests/requirements và manifest SHA-256; tất cả smoke + 3 seed có cùng source digest `59560f64de4bc0d2201a4c4af505ea690453c25f246f0d9fbbcd00588644f793`. Snapshot: `F:\visd4sa-span\logs\source_snapshots\59560f64de4bc0d2201a4c4af505ea690453c25f246f0d9fbbcd00588644f793`. Patch: `F:\visd4sa-span\logs\local_audit_20261109\source_changes.patch`. Summary dùng `--allow-mixed-commits` chỉ vì suffix dirty; thực tế cả ba run cùng commit và cùng source hash, các settings vẫn được kiểm tra đồng nhất.

## C. Dataset verification

Nguồn: `G:\UserData\Downloads\data copy\data copy`. Chỉ chép train/dev trong `raw`, `interim`, `processed` (8 file), đúng vào `F:\visd4sa-span\data`; bỏ metadata macOS, không tạo `data/data`. Không overwrite file khác hash. Manifest nguồn/đích/bytes/SHA-256: `F:\visd4sa-span\logs\local_audit_20261109\data_copy_manifest.json`. Các file đích được hash lại sau training và giữ nguyên.

| Split | Mẫu | Gold spans | Gold tokens | Gold words | Raw SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| train | 7.785 | 24.771 | 318.860 | 287.179 | `5c958ea9fea7ce20` |
| dev | 1.112 | 3.582 | 45.206 | 40.754 | `b6c423509120eaa3` |

Raw checksum khớp pinned dataset commit `0a503883101dd6ead3c55a4c4a3e382d35981c6a` trong `00_download_data.sh`. Không tải dataset khác. Source đã có BIO và VnCoreNLP-segmented words; **không tái sinh split hoặc preprocessing**. Đã recompute validation raw trong bộ nhớ và so sánh chính xác với interim; kiểm tra lineage interim BIO → processed, văn bản gốc, ID duy nhất, offset hợp lệ và đúng lát cắt văn bản, tag set, BIO round trip, word partition, NFC và inference tokenization không gold cuts trên toàn bộ train/dev.

10 aspect: BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE. 3 polarity: POSITIVE, NEGATIVE, NEUTRAL. Stage 1 bỏ polarity khi chấm span. Nhãn loss chỉ ở subword đầu mỗi word; special/padding/các subword còn lại = -100. Gold words không đi qua biên span; word tag → syllable tags round trip đúng. Prediction đi qua word → syllable → BIO repair → offset ký tự gốc; không chấm trực tiếp BPE token.

**Hạn chế dữ liệu gốc:** train có 4 bản sao văn bản dư; train/dev trùng 1 văn bản (cả exact và normalized). Giữ nguyên official split như yêu cầu, không deduplicate để đổi protocol. Đây là một rủi ro leakage cần ghi khi diễn giải kết quả. Script không đọc nội dung test; test không được chép vào checkout.

Q-7 thực đo sau BPE: train tối đa 248 subword kể cả special tokens, dev tối đa 208; **0/7.785 train, 0/1.112 dev truncated**. Audit JSON: `F:\visd4sa-span\logs\local_audit_20261109\dataset_audit.json`.

## D. Smoke-test result

```powershell
.\.venv\Scripts\python.exe -u scripts/04_train_stage1.py --model phobert --config configs/phobert_token.yaml --seed 42 --limit 200 --epochs 1 --name local_smoke_20261109_debug --allow-dirty --require-cuda
.\.venv\Scripts\python.exe -u logs/local_audit_20261109/verify_checkpoint.py --name local_smoke_20261109_debug --epochs 1 --limit 200
```

**PASS, exit 0 cả hai lệnh.** Dùng CUDA, FP16, 200 train / 1.112 dev, 1 epoch, batch 16. Loss 2.584112; dev exact P/R/F1 = 0/0/0 sau một epoch nhỏ. Đây là gate kỹ thuật, không phải kết quả E1. Training + epoch validation/save: 5 s; peak allocated 2.6 GiB. Không OOM/NaN/Inf/file-lock error. Checkpoint `F:\visd4sa-span\checkpoints\local_smoke_20261109_debug` được load trong training rồi load lại trong tiến trình riêng; mọi tensor hữu hạn, mapping đúng, metric dev tính lại khớp.

Bằng chứng: `F:\visd4sa-span\logs\local_audit_20261109\smoke.log`, `verify_smoke.log`, `local_smoke_20261109_debug_verified.json`. Unit test checkpoint đã kiểm tra replacement, rollback, giữ backup khi restore lỗi và transient Windows lock trước khi full training.

## E. E1 full experiment

**Metric chính: exact span + aspect micro P/R/F1 (%)**, khớp cả start/end/aspect trên ký tự gốc, inference-mode segmentation. Macro là trung bình F1 trên 10 aspect. Partial là overlap ≥1 ký tự cùng aspect, ghép 1–1 greedy theo overlap lớn nhất.

| Seed | Status | Best epoch | Dev precision (%) | Dev recall (%) | Dev F1 (%) | Training time | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---|
| 42 | PASS, 8/8 epoch | 8 | 55.6840 | 64.5449 | 59.7879 | 407 s | `F:\visd4sa-span\checkpoints\phobert_token_seed42` |
| 1234 | PASS, 8/8 epoch | 8 | 54.9760 | 63.8470 | 59.0803 | 370 s | `F:\visd4sa-span\checkpoints\phobert_token_seed1234` |
| 2026 | PASS, 8/8 epoch | 8 | 55.0917 | 63.7353 | 59.0991 | 284 s | `F:\visd4sa-span\checkpoints\phobert_token_seed2026` |

Thời gian trên là phạm vi `fit` của repository: gồm training, validation từng epoch và lưu best checkpoint; không gồm tải model ban đầu và độc lập re-evaluation. Mỗi seed chạy đủ 8 epoch, không early stopping; `history` lưu train loss/thời gian/dev metrics từng epoch. Script **không tính validation loss**, do đó không có con số validation loss để báo cáo.

Seed có best epoch nằm ở biên lịch 1–8: **[42, 1234, 2026]** (repository tự gắn `selected_on_grid_edge`). Giữ nguyên 8 epoch theo protocol đã giao; không tự mở rộng lịch hoặc tune bằng test. Đây là lưu ý khi diễn giải, không phải lỗi thực thi.

| Metric inference-mode dev | Mean ± sample std (%), n=3, ddof=1 |
|---|---:|
| Exact micro P | 55.2506 ± 0.3798 |
| Exact micro R | 64.0424 ± 0.4388 |
| Exact micro F1 | 59.3225 ± 0.4032 |
| Exact macro F1 | 56.8612 ± 1.2340 |
| Partial micro F1 | 82.9068 ± 0.4624 |
| Partial macro F1 | 81.2661 ± 0.6782 |

| Seed | Exact macro F1 (%) | Partial micro F1 (%) | Partial macro F1 (%) | Gold-cut BIO seqeval F1 (%) | Gold-cut token accuracy (%) | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 57.5709 | 83.3204 | 81.9880 | 60.4164 | 79.4341 | 3.3 |
| 1234 | 57.5765 | 82.4076 | 80.6423 | 59.5333 | 78.7506 | 3.3 |
| 2026 | 55.4363 | 82.9925 | 81.1681 | 59.6587 | 78.7639 | 3.31 |

Gold-cut seqeval là entity/chunk F1 trên chuỗi BIO dùng gold-cut tokens, **không phải token-classification accuracy hay metric chọn checkpoint**. Chỉ số này dùng tokenization khác inference nên không thay thế span F1 chính. Không có metric F1 phân loại từng token riêng biệt trong code; token accuracy được báo cáo tách biệt.

| Aspect | Dev gold | Seed 42 F1 (%) | Seed 1234 F1 (%) | Seed 2026 F1 (%) | Mean ± sample std (%) |
|---|---:|---:|---:|---:|---:|
| BATTERY | 573 | 66.6114 | 66.7780 | 67.0000 | 66.7965 ± 0.1949 |
| CAMERA | 318 | 67.1598 | 68.0352 | 68.5294 | 67.9081 ± 0.6936 |
| DESIGN | 234 | 68.6747 | 66.4000 | 66.6667 | 67.2471 ± 1.2435 |
| FEATURES | 383 | 52.3585 | 50.2884 | 51.3674 | 51.3381 ± 1.0354 |
| GENERAL | 802 | 60.8396 | 60.8997 | 60.1729 | 60.6374 ± 0.4034 |
| PERFORMANCE | 739 | 57.7385 | 55.9848 | 56.2814 | 56.6682 ± 0.9386 |
| PRICE | 135 | 41.2903 | 40.5145 | 42.9967 | 41.6005 ± 1.2699 |
| SCREEN | 144 | 57.0552 | 58.3072 | 53.6278 | 56.3301 ± 2.4225 |
| SER&ACC | 236 | 53.9806 | 52.3077 | 53.4351 | 53.2411 ± 0.8531 |
| STORAGE | 18 | 50.0000 | 56.2500 | 34.2857 | 46.8452 ± 11.3169 |

Mỗi checkpoint đã được reload độc lập trên CUDA, kiểm tra tất cả weights hữu hạn, label mapping, SHA-256 từng file; chạy lại toàn bộ dev cả infer/gold-cut bằng hàm evaluate thật của repository. **Stored results = independent results** cho cả ba seed; best epoch khớp argmax history (tie giữ epoch đầu), không thiếu epoch, source snapshot trùng mã đang chạy.

GPU sampler mỗi 5 giây: tổng VRAM toàn card cao nhất 5719 MiB (bao gồm desktop/các app nền; khác allocated memory của PyTorch). `F:\visd4sa-span\logs\local_audit_20261109\gpu_samples.csv`.

Artifact summary thật: `F:\visd4sa-span\reports\tables\dev_e1_stage1.csv`, `dev_e1_stage1.tex`, `dev_e1_aspects.csv/.tex`, `F:\visd4sa-span\reports\results\e1_phobert_dev.json`. Mean/sample std JSON được tính lại độc lập và đối chiếu CSV làm tròn 2 chữ số. Dòng CRF lấy từ kết quả lịch sử có sẵn; dòng Paper (test) là số tham khảo đã được repo định nghĩa, **không phải test evaluation trong lần chạy này**.

### Đường dẫn kết quả và bằng chứng

- `F:\visd4sa-span\checkpoints\phobert_token_seed42`
- `F:\visd4sa-span\checkpoints\phobert_token_seed1234`
- `F:\visd4sa-span\checkpoints\phobert_token_seed2026`
- `F:\visd4sa-span\reports\results\e1_phobert_dev_42.json`
- `F:\visd4sa-span\reports\results\e1_phobert_dev_1234.json`
- `F:\visd4sa-span\reports\results\e1_phobert_dev_2026.json`
- `F:\visd4sa-span\logs\e1_phobert_42.log`
- `F:\visd4sa-span\logs\e1_phobert_1234.log`
- `F:\visd4sa-span\logs\e1_phobert_2026.log`
- `F:\visd4sa-span\logs\local_audit_20261109\e1_phobert_dev_42_verified.json`
- `F:\visd4sa-span\logs\local_audit_20261109\e1_phobert_dev_1234_verified.json`
- `F:\visd4sa-span\logs\local_audit_20261109\e1_phobert_dev_2026_verified.json`
- `F:\visd4sa-span\reports\tables\dev_e1_stage1.csv`
- `F:\visd4sa-span\reports\tables\dev_e1_aspects.csv`
- `F:\visd4sa-span\reports\results\e1_phobert_dev.json`
- `F:\visd4sa-span\logs\local_audit_20261109\pip_freeze.txt`
- `F:\visd4sa-span\logs\local_audit_20261109\dataset_audit.json`
- `F:\visd4sa-span\logs\local_audit_20261109\gpu_samples.csv`
- `F:\visd4sa-span\logs\local_audit_20261109\source_changes.patch`
- `F:\visd4sa-span\logs\local_audit_20261109\run_e1.ps1`
- `F:\visd4sa-span\logs\local_audit_20261109\base_cache_manifest.json`

## F. Issues and fixes

1. **Thiếu Python 3.10:** cài CPython 3.10.21 bằng uv, tạo `.venv`; giữ các Python khác và package toàn hệ thống.
2. **Windows rename lock:** `replace_dir` dùng helper retry `_replace` đã có trong `src/utils.py` (tối đa 10 lần, nghỉ 0,1 s khi PermissionError trên Windows); `del best` + `gc.collect()` trước final rename để bỏ safetensors mapping. Giữ cơ chế unique temp/backup/rollback; không tắt antivirus hoặc xóa checkpoint cũ thủ công.
3. **Không commit theo yêu cầu:** thêm `--allow-dirty`, archive source cùng SHA-256; giữ nguyên suffix dirty, không giả thành clean commit. Comparability vẫn kiểm tra config và source hash giống nhau. Thêm `--require-cuda` để thất bại rõ ràng nếu GPU mất khả dụng.
4. **Số không hữu hạn:** bổ sung fail-fast khi train loss không hữu hạn. Tất cả losses/metrics và weights thực tế hữu hạn; không ghi nhận OOM, lỗi kernel không hỗ trợ, file-lock error hoặc Python exception trong các run hoàn tất.
5. **Warnings:** uv hardlink fallback (cache/venv khác ổ); HF cache symlink không hỗ trợ và download không token (chỉ chi phí disk/rate-limit); missing classifier/unexpected pretraining heads khi chuyển nhiệm vụ là dự kiến. Warning NumPy ở GPU gate đầu xảy ra trước khi requirements cài xong; gate đã chạy lại sau cài đặt, không warning này. Không đổi quyền hệ thống để xử lý warning.
6. **Unit test:** 117 passed, 6 skipped, 2 deselected. Skips do Windows không có quyền symlink/POSIX bits, thiếu Java/VnCoreNLP models và checkpoint CRF/LR cục bộ. Hai ca round-trip test split được deselect để giữ test data chưa sử dụng. Train/dev đã có integrity audit độc lập toàn bộ. Không viết lại báo cáo cũ để ép khớp số.
7. **Hardware:** đây là E1 cục bộ RTX 5060 Ti. RTX 3080 trong specification là kế hoạch cloud ban đầu / ghi chú smoke-test lịch sử, không phải baseline E1 cloud đã hoàn tất được chứng minh bởi các artifact này. Phase 7 dự kiến cùng RTX 5060 Ti. Không trộn kết quả giữa GPU trong thống kê ba seed.

## G. Reproduction commands

Lệnh được chạy bằng PowerShell tại `F:\visd4sa-span`. Dùng **checkout/đầu ra trống** nếu chạy lại cùng tên: runner cố ý từ chối overwrite kết quả đang có. Bản patch/source snapshot ở trên chứa chính xác mã đã dùng. Với fresh checkout cùng HEAD, áp dụng patch trước; không chạy git apply lần nữa trong worktree hiện tại.

```powershell
Set-Location -LiteralPath 'F:\visd4sa-span'
$env:PYTHONUTF8 = '1'
uv python install 3.10
uv venv --python 3.10 --seed .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Để khôi phục đúng transitive dependencies của lần chạy này, dùng `logs/local_audit_20261109/pip_freeze.txt` sau khi cài torch cu130; lưu ý chọn đúng index cho torch và giữ Python 3.10.21. Raw/processed files phải khớp manifest SHA-256; không tái xử lý từ raw bằng phiên bản segmenter khác.

```powershell
# Guarded copy theo manifest đã lưu; chỉ dùng file dataset người dùng cung cấp.
$manifest = Get-Content logs/local_audit_20261109/data_copy_manifest.json -Raw | ConvertFrom-Json
foreach ($item in $manifest) {
    if ((Get-FileHash -LiteralPath $item.source -Algorithm SHA256).Hash -ne $item.sha256) { throw 'Source hash differs' }
    if (Test-Path -LiteralPath $item.destination) {
        if ((Get-FileHash -LiteralPath $item.destination -Algorithm SHA256).Hash -ne $item.sha256) { throw 'Destination differs; preserving it' }
    } else {
        New-Item -ItemType Directory -Path (Split-Path $item.destination) -Force | Out-Null
        Copy-Item -LiteralPath $item.source -Destination $item.destination
    }
}
.\.venv\Scripts\python.exe logs/local_audit_20261109/gpu_gate.py
.\.venv\Scripts\python.exe scripts/check_env.py
.\.venv\Scripts\python.exe logs/local_audit_20261109/audit_dataset.py
.\.venv\Scripts\python.exe -m pytest -q --deselect='tests/test_phobert_token.py::test_gold_word_round_trip[test]' --deselect='tests/test_to_bio.py::test_roundtrip_on_full_split[test]'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
# Chạy hai lệnh smoke ở mục D, ghi exit codes và verify như execution artifacts.
# Sau khi smoke_verified.json PASS, chạy runner (có guard chống overwrite):
& .\logs\local_audit_20261109\run_e1.ps1
```

Runner chứa lệnh từng seed, kiểm tra exit code ngay sau pipeline Tee-Object, xác minh checkpoint riêng sau từng seed, rồi gọi:

```powershell
.\.venv\Scripts\python.exe scripts/04_train_stage1.py --model phobert --config configs/phobert_token.yaml --summarize --allow-mixed-commits
```

Log cài đặt/gate/test: `F:\visd4sa-span\logs\local_audit_20261109`. Lệnh, argv, UTC start/end, exit status của full workflow: `execution_ledger.jsonl`; transcript: `full_workflow_transcript.log`. Re-evaluation: `verify_checkpoint.py`; kiểm tra CSV/artifacts và báo cáo: `build_report.py`.

## H. Next steps

E1 PhoBERT Stage 1 cục bộ hoàn tất. Giữ checkpoint, source snapshot, package freeze, dataset hashes và log cùng nhau. Giải thích một văn bản trùng train/dev khi công bố kết quả; không đổi official splits chỉ để cải thiện số.

**PhoBERT Stage 2 chưa được triển khai**: `src/models/phobert_seq.py` chỉ có docstring, nhánh phobert trong `05_train_stage2.py` ném NotImplementedError. **Full SYS-DL end-to-end chưa dùng được**: `src/pipeline/predict.py` nhánh dl ném NotImplementedError, dù `06_evaluate.py` nhận `--system dl`. `07_error_sample.py` cũng ném NotImplementedError; vì vậy không báo cáo một error sample script đã chạy thành công. Bước tiếp theo hợp lý là triển khai Stage 2/pipeline và unit test alignment, rồi train/validate ba seed trên dev theo protocol; chỉ test sau khi freeze cấu hình theo kế hoạch.

### Acceptance checklist

- [x] PASS — Repository và remote audited; code/CLI/checkpoint risks kiểm tra.
- [x] PASS — Python 3.10 venv; pinned dependencies; pip check.
- [x] PASS — RTX 5060 Ti, sm_120, CUDA kernels, forward/backward/optimizer/FP16.
- [x] PASS — Dataset train/dev và integrity; không dùng test.
- [x] PASS — Smoke training, validation, checkpoint save/load độc lập.
- [x] PASS — Seed 42 đủ 8 epoch và independent dev validation.
- [x] PASS — Seed 1234 đủ 8 epoch và independent dev validation.
- [x] PASS — Seed 2026 đủ 8 epoch và independent dev validation.
- [x] PASS — Tất cả checkpoint weights, labels, hashes và metrics verified.
- [x] PASS — E1 summary; mean ± sample std (n=3) đối chiếu JSON/CSV.
- [x] PASS — Environment/source/config/dataset/log/result artifacts documented.

Không có blocker E1 còn lại. Stage 2, full SYS-DL và error-sample entry point nằm ngoài phần triển khai hiện có và được ghi rõ chưa hoàn tất.


## Publication addendum — 2026-11-10

Các sửa đổi mô tả dưới đây được viết **sau huấn luyện**, không thay đổi đo đạc E1, checkpoint, config hoặc metadata gốc. Các câu “không commit/push” ở phần audit bên trên mô tả lượt huấn luyện ban đầu; lượt publication tiếp theo được người dùng cho phép commit và push riêng trên `phase6-windows-fixes`, không lên main.

- Mã nguồn E1 được commit chính xác ở `d99b0184be10737e4b95b50bc6e1a642b7a4f51f`; artifact ở `9dbbf9f89f6ff7ea6fa850e0b4c7a7ae849b969c`. Không thay metadata `a9ff458-dirty` bằng commit mới. Manifest giữ raw-byte digest lịch sử cùng hash LF/Git blob để chuyển Windows/Mac; source khớp đủ 51 file trước publication. Không có source/config thay sau E1.
- [Verifier portable](reproducibility/verify_e1.py), [manifest](e1_source_provenance.json), [kết luận/hội tụ](../docs/phase6-e1-findings.md), [handoff](../docs/phase7-handoff.md) bổ sung bằng chứng có thể lấy từ Git; đường dẫn `logs/` phía trên là bằng chứng cục bộ, không tự có trên Mac.
- Cơ chế backup/rollback có retry Windows không phải một giao dịch atomic duy nhất qua hai rename. Checkpoint và JSON kết quả cũng publish riêng; crash giữa các bước có thể để lại backup hoặc cặp checkpoint/result không đồng nhất. Chỉ các run hoàn tất đã đối chiếu độc lập ở đây được xác nhận hợp lệ.
- Mọi best epoch = 8; hai seed còn tăng >0,3 pp ở 7→8. Cân nhắc thí nghiệm 10 epoch **mới, khi được cho phép**, không nối scheduler 8 epoch hoặc tự thay E1. Không có huấn luyện bổ sung trong lượt publication.
- Chưa có lợi thế PhoBERT rõ trên exact micro/macro hoặc partial micro F1 theo heuristic std của dự án; partial macro F1 vượt quy tắc mô tả đó, không phải ý nghĩa thống kê. STORAGE chỉ 18 span dev nên kết luận bất ổn. Bài gốc dùng test, E1 này dùng dev, không so trực tiếp.
- Pytest publication có lần collection từ root bị trùng module với snapshot; log lỗi được giữ lại. Lệnh scoped `pytest tests` sau đó: 117 passed, 6 skipped, 2 deselected; không đọc/evaluate test split. Dùng phạm vi `tests/` cho các lần kiểm tra sau.
