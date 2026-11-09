# ViSD4SA-Span: Phát hiện span ý kiến theo khía cạnh trong bình luận điện thoại tiếng Việt

**Project specification (tài liệu gốc của dự án)**

| Mục | Giá trị |
|---|---|
| Phiên bản spec | v2.5 (2026-11-10: ghi nhận E1 thực chạy RTX 5060 Ti cục bộ; giữ lịch sử kế hoạch cloud v2.4 và provenance E1) |
| Căn cứ | Đề bài *Course Project: Natural Language Processing*, HK1 2026–2027, Khoa KH&KT Máy tính, ĐH Bách Khoa TP.HCM, GVHD TS. Trương Vĩnh Lân, **v1.1** (file `mlAssignments_v1.1_english.pdf`) |
| Hướng trong đề | 3.2 Information Extraction (gán nhãn chuỗi) + 3.1 Text Classification (phân loại cảm xúc) |
| Thời lượng | 2026-11-02 → **2026-11-15 (deadline)**, 14 ngày |
| Nhóm | 2 thành viên; không thuyết trình; E1 thực chạy **RTX 5060 Ti 16 GB cục bộ**; RTX 3080 EzyCloudX là kế hoạch cloud ban đầu (mục 8.1) |
| Báo cáo | **LaTeX, tiếng Anh, ngắn gọn** |

Quy tắc dùng tài liệu này:
- Đây là **nguồn sự thật** cho phạm vi, dữ liệu, pipeline, thí nghiệm và đánh giá. Nếu chat mâu thuẫn với spec thì chỉ ra và cập nhật spec.
- **Đề bài luôn được ưu tiên hơn spec.** Mọi mục trong spec phải truy được về một yêu cầu trong đề (xem mục 2).
- Nguyên tắc phạm vi: **đáp ứng đủ yêu cầu đề với lượng việc tối thiểu hợp lý**, không làm thừa.
- Mức ưu tiên: **[MUST]** = bắt buộc; **[SHOULD]** = nên có để lấy điểm cao; **[COULD]** = chỉ làm khi dư thời gian.

---

## 1. Mô tả dự án

### 1.1 Bài toán

Đầu vào: một bình luận mua hàng tiếng Việt về điện thoại (văn bản tự do, có teencode, viết tắt, emoji, câu dính liền).

Đầu ra: danh sách các **span ý kiến**, mỗi span gồm:
- vị trí ký tự `[start, end)` trong bình luận,
- **khía cạnh** (1 trong 10: BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE),
- **cảm xúc** (POSITIVE, NEGATIVE, NEUTRAL).

Ví dụ (lấy từ train):

```
"Lag và hao pin là cái tóm tắt về máy. Sam làm tệ quá, không bằng mấy con tàu cùng phân khúc"
→ [Lag]                         PERFORMANCE#NEGATIVE
→ [hao pin]                     BATTERY#NEGATIVE
→ [Sam làm tệ quá, không bằng…] GENERAL#NEGATIVE
```

### 1.2 Động lực

- Phân tích cảm xúc mức câu không cho biết *khách khen/chê cái gì*. Span theo khía cạnh cho phép tổng hợp kiểu "pin: 70% tích cực, camera: 55% tiêu cực" và trích dẫn đúng câu chữ của khách.
- Là bài toán NLP điển hình, kết hợp **trích xuất thông tin (sequence labeling)** và **phân loại văn bản**, nên phủ được toàn bộ yêu cầu kỹ thuật của đề (mục 4 của đề).
- Dữ liệu thật, nhiễu, có lỗi gán offset, tạo chất liệu cho phần tiền xử lý (20% điểm) và error analysis.

### 1.3 Mục tiêu (map với mục 2 "Objectives" của đề)

| Objective trong đề | Thể hiện trong dự án |
|---|---|
| Formulate a real-world problem as an NLP task | Phân tích đánh giá sản phẩm → bài toán span detection + phân loại cảm xúc (mục 4) |
| Implement a complete NLP pipeline | JSONL thô → căn chỉnh offset → BIO → tiền xử lý → biểu diễn → mô hình → giải mã span → đánh giá → web demo (mục 5) |
| Apply ML and/or DL models | ML: CRF, Logistic Regression. DL: PhoBERT |
| Evaluate and analyze results | P/R/F1 exact và partial, confusion matrix, so sánh hệ thống ML vs DL, so sánh với bài gốc, error analysis (mục 7) |

### 1.4 Phạm vi

Trong phạm vi:
- Dataset UIT-ViSD4SA, đúng split train/dev/test của tác giả.
- Thiết kế **hai bước** (span + khía cạnh, rồi cảm xúc), với **2 hệ thống** được so sánh: ML truyền thống và deep learning (mục 4.2).
- **Web demo Streamlit chạy local** [MUST].
- Bản một bước 30 nhãn làm đối chứng [COULD].

Ngoài phạm vi:
- Tự thu thập hay gán nhãn thêm dữ liệu.
- Dùng LLM làm hệ thống chính.
- Từ điển chuẩn hoá teencode, fastText, BiLSTM-CRF, SVM (đã cắt ở v2.2 vì không cần cho yêu cầu đề).
- Đưa demo lên mạng với link công khai (chỉ chạy local).
- Slide thuyết trình (không có thuyết trình); bằng chứng làm việc nhóm (không cần).

---

## 2. Ánh xạ yêu cầu của đề → thành phần dự án

### 2.1 Yêu cầu kỹ thuật (mục 4 của đề)

| Mục đề | Yêu cầu | Dự án đáp ứng bằng | Mục spec | Ưu tiên |
|---|---|---|---|---|
| 4.1 | Dùng dataset có sẵn hoặc tự thu thập; báo cáo mô tả **nguồn, kích thước, ví dụ** | UIT-ViSD4SA (GitHub, PACLIC 2021); thống kê đầy đủ ở mục 3; ví dụ thật ở mục 1.1 và 3.4 | 3 | MUST |
| 4.2 | **≥3 kỹ thuật tiền xử lý**, giải thích lý do từng kỹ thuật | **4 kỹ thuật** P1–P4: normalization, tokenization, làm sạch offset, word segmentation; mỗi kỹ thuật gắn với một con số đo được trong dữ liệu | 5.3 | MUST |
| 4.3 | **≥2 phương pháp biểu diễn**, có so sánh | **3 biểu diễn**: R1 đặc trưng thủ công, R2 TF-IDF, R3 PhoBERT contextual. So sánh R1 vs R3 (bước 1), R2 vs R3 (bước 2) | 5.4 | MUST |
| 4.4 | **≥2 mô hình** | **2 hệ thống**: ML (CRF → LR) vs DL (PhoBERT → PhoBERT). Mỗi hệ thống cần một mô hình cho mỗi bước | 4.2, 5.5 | MUST |
| 4.5 | Accuracy, Precision, Recall, F1; **confusion matrix**; **so sánh mô hình**; **error analysis** | Mục 7 định nghĩa đầy đủ từng chỉ số, ma trận và quy trình phân tích lỗi | 7 | MUST |

### 2.2 Sản phẩm nộp (mục 5 của đề)

| Mục đề | Sản phẩm | Ghi chú |
|---|---|---|
| 5.1 Report | Báo cáo **LaTeX, tiếng Anh, ngắn gọn**, đủ **8 mục** | Dàn ý ở mục 9.1 |
| 5.2 Source code | Code **tiền xử lý**, **huấn luyện**, **script đánh giá** | Cấu trúc repo ở mục 8 |
| 5.4 Demo | **Web app Streamlit chạy local** (bắt buộc theo quyết định của nhóm) | Mục 5.7 |
| Mục 6 | **Bảng phân công + % đóng góp** trong báo cáo | Cả 2 thành viên **100%**; liệt kê công việc chung (mục 9.1) |
| Mục 8 | Nộp qua thư mục Google Drive của giảng viên | **Deadline 2026-11-15** |

Ghi chú: thiếu mục 5.3 trong đề là **lỗi đánh máy** (đã xác nhận). Không dùng Colab.

### 2.3 Tiêu chí chấm (mục 7 của đề) và cách dự án lấy điểm

| Tiêu chí | Trọng số | Dự án lấy điểm bằng |
|---|---|---|
| Dataset preparation and preprocessing | 20% | Kiểm định dữ liệu có số liệu (mục 3.5); 4 kỹ thuật tiền xử lý có lý do định lượng; ablation (E5) |
| Model design and implementation | 30% | Thiết kế hai bước có lập luận; 2 hệ thống ML vs DL; code sạch, mỗi giai đoạn một script |
| Experiments and evaluation | 25% | E1–E7; exact và partial F1; 3 seed cho PhoBERT; confusion matrix; oracle vs pipeline; so sánh với bài gốc |
| Report quality | 15% | Đủ 8 mục, ngắn gọn, bảng/hình sinh tự động, trích dẫn đúng |
| Demo / creativity | 10% | Web app Streamlit tô màu span, chọn được hệ thống ML hoặc DL; sáng tạo: thiết kế hai bước, xử lý lỗi offset, partial vs exact |

---

## 3. Dataset

### 3.1 Nguồn và định danh

| Thuộc tính | Giá trị |
|---|---|
| ID nguồn | `SRC-01` |
| Tên | UIT-ViSD4SA |
| Bài báo | Thanh, K. N. T., Khai, S. H., Huynh, P. P., Luc, L. P., Nguyen, D.-V., Van, K. N. (2021). *Span Detection for Aspect-Based Sentiment Analysis in Vietnamese*. PACLIC 35, tr. 318–328. https://aclanthology.org/2021.paclic-1.34 (arXiv: 2110.07833) |
| Repo | https://github.com/kimkim00/UIT-ViSD4SA |
| Commit đã kiểm tra | `0a503883101dd6ead3c55a4c4a3e382d35981c6a` (2022-10-04) |
| File | `data/train.jsonl` (2.538.856 B), `data/dev.jsonl` (362.126 B), `data/test.jsonl` (729.377 B) |
| SHA-256 (16 ký tự đầu) | train `5c958ea9fea7ce20`, dev `b6c423509120eaa3`, test `81a4620c9551e699` |
| Miền | Bình luận về điện thoại trên một sàn thương mại điện tử (theo bài báo) |
| License | **Không có file LICENSE.** README chỉ yêu cầu trích dẫn; bài báo ghi dữ liệu công khai miễn phí cho mục đích nghiên cứu |

Chính sách sử dụng:
- Trích dẫn bài PACLIC 2021 trong báo cáo.
- **Không đưa file dữ liệu vào bản nộp hay repo công khai.** Chỉ cung cấp script `scripts/00_download_data.sh` tải đúng commit trên và kiểm tra checksum.

### 3.2 Định dạng

Mỗi dòng JSONL:

```json
{"text": "<bình luận>", "labels": [[start, end, "ASPECT#POLARITY"], ...]}
```

- `start`, `end`: chỉ số ký tự (code point Python) trên **văn bản thô**, `end` không tính (exclusive).
- Nhãn: chuỗi `ASPECT#POLARITY`.

### 3.3 Thống kê (đo bằng `scripts/inspect_visd4sa.py`, `scripts/stats_visd4sa.py`)

| | Train | Dev | Test | Tổng |
|---|---|---|---|---|
| Bình luận | 7.785 | 1.112 | 2.225 | 11.122 |
| Span | 24.771 | 3.582 | 7.043 | 35.396 |
| Bình luận không có span | 160 | 26 | 39 | 225 |
| Span / bình luận (TB; max) | 3,18; 11 | 3,22; 11 | 3,17; 11 | |
| Độ dài bình luận (token theo khoảng trắng): trung vị / p95 / p99 / max | 29 / 77 / 106 / 193 | 29 / 79 / 115 / 205 | 29 / 77 / 109 / 168 | |
| Độ dài span (ký tự): trung vị / max | 22 / 406 | 23 / 271 | 23 / 294 | |
| Tỉ lệ ký tự nằm trong span | 63,4% | 64,5% | 62,8% | |
| Bình luận hoàn toàn không dấu | 4 | 0 | 3 | 7 |

README ghi train 7.784 / dev 1.113; dữ liệu thực tế là 7.785 / 1.112. Tổng số câu và số span khớp bài báo. Spec dùng số đếm thực tế.

**Phân bố khía cạnh (số span):**

| Khía cạnh | Train | Dev | Test |
|---|---|---|---|
| GENERAL | 5.637 | 802 | 1.618 |
| PERFORMANCE | 4.799 | 739 | 1.368 |
| BATTERY | 3.943 | 573 | 1.114 |
| FEATURES | 2.788 | 383 | 823 |
| CAMERA | 2.182 | 318 | 617 |
| SER&ACC | 1.875 | 236 | 524 |
| DESIGN | 1.497 | 234 | 410 |
| PRICE | 995 | 135 | 259 |
| SCREEN | 962 | 144 | 276 |
| STORAGE | 93 | 18 | 34 |

**Phân bố cảm xúc (số span):** train POS 15.203 / NEG 7.999 / NEU 1.569; dev 2.296 / 1.062 / 224; test 4.333 / 2.289 / 421. NEUTRAL chỉ khoảng 6%.

**30 nhãn kết hợp (toàn bộ dữ liệu)**, các nhãn hiếm nhất: STORAGE#NEUTRAL 29, STORAGE#NEGATIVE 32, SER&ACC#NEUTRAL 43, SCREEN#NEUTRAL 58, DESIGN#NEUTRAL 66, STORAGE#POSITIVE 84. Nhãn nhiều nhất: GENERAL#POSITIVE 6.338.

### 3.4 Ví dụ mẫu cho báo cáo (mục "Dataset Description")

```
"kiểu dáng thì đẹp,cầm chắc tay,nhưng loa nhỏ quá,nhân viên phục vụ rất nhiệt tình"
  [0,30)  "kiểu dáng thì đẹp,cầm chắc tay"     DESIGN#POSITIVE
  [37,48) "loa nhỏ quá"                        FEATURES#NEGATIVE
  [49,81) "nhân viên phục vụ rất nhiệt tình"   SER&ACC#POSITIVE

"Tất cả đều ổn ngoại trừ lúc máy nóng lên thì pin tụt nhanh hơn tụt quần haizz. Cam chụp cũng gọi là tầm trung. ..."
  [28,71)   "máy nóng lên thì pin tụt nhanh hơn tụt quần"   BATTERY#NEGATIVE
  [79,109)  "Cam chụp cũng gọi là tầm trung"                CAMERA#NEUTRAL
```

Ví dụ thứ hai cho thấy: viết tắt ("Cam" = camera), cách nói ví von, nhãn NEUTRAL, và thứ tự span trong JSON không theo vị trí (phải sắp xếp lại khi xử lý).

### 3.5 Kết quả kiểm định chất lượng dữ liệu

| # | Kiểm tra | Kết quả | Quyết định xử lý |
|---|---|---|---|
| Q-1 | Span chồng lấn / lồng nhau | **0 cặp** trên cả 3 tập | BIO 1–1, không cần quy tắc giải quyết chồng lấn |
| Q-2 | Span vượt độ dài văn bản (`end > len(text)`) | 122 span (train 81, dev 14, test 27); dư 1–2 ký tự, nội dung span vẫn đúng | Cắt `end = len(text)` (P3); ghi log số lượng |
| Q-3 | Span cắt ngang "từ" (biên nằm giữa 2 ký tự chữ/số) | 1.024 span (2,9%) trên văn bản thô, gồm 1.173 biên cắt từ (định nghĩa chữ/số: `[\p{L}\p{M}\p{N}]`; `scripts/01_validate.py`, `02_to_bio.py`) | Chia hai loại (Q-3a, Q-3b) bên dưới; 177 biên còn lại không thuộc hai loại được giữ nguyên |
| Q-3a | ↳ Do câu dính liền vì mất xuống dòng, ví dụ `máy quá OK][Pin trâu` | Phần lớn Q-3: 836 biên (≈2,4% tổng span) | Span đúng, **bắt buộc cắt token tại biên span** (P2) |
| Q-3b | ↳ Lệch biên thật 1–2 ký tự, ví dụ `N[hận định chung…]` | 160 biên được kéo (0,45% tổng span) | Kéo biên ra ranh giới từ gần nhất khi phần bị cắt ≤2 ký tự và cả chuỗi là âm tiết có trong từ điển `vi-vocab` của VnCoreNLP (P3); ghi log và đếm |
| Q-4 | Dạng Unicode của văn bản | 331 bình luận (3,0%) ở dạng lẫn lộn, không phải NFC thuần | **Offset tính trên văn bản thô**: số span cắt từ thấp nhất khi dùng văn bản thô (raw 1.024 < NFC 1.618 < NFD 28.838). Vì vậy gán BIO trên văn bản thô trước, chuẩn hoá NFC sau (P1) |
| Q-5 | Thứ tự span trong `labels` | Không đảm bảo theo vị trí | Sắp xếp theo `start` trước khi chuyển BIO |
| Q-6 | Bình luận không có span | 225 | Giữ lại (toàn O) |
| Q-7 | Độ dài so với giới hạn PhoBERT (256 subword) | 99% bình luận ≤ ~115 token khoảng trắng; dài nhất 205 | Đặt `max_length=256`, đếm số câu bị cắt sau khi tách subword và báo cáo số lượng |
| Q-8 | Nhãn thưa | STORAGE chỉ 145 span (test 34); NEUTRAL ~6% | Thiết kế hai bước (mục 4); báo cáo macro và micro riêng; **giữ nguyên 10 khía cạnh** |

Mọi số liệu ở bảng trên phải được **tái tạo bằng script** và đưa vào báo cáo, không chép tay.

---

## 4. Định nghĩa bài toán và thiết kế

### 4.1 Hai bước

**Bước 1: Phát hiện span + khía cạnh (sequence labeling).**
- Lược đồ **BIO**, 10 khía cạnh → 21 tag: `O`, `B-BATTERY`, `I-BATTERY`, …, `B-STORAGE`, `I-STORAGE`.
- Đơn vị gán nhãn: **âm tiết** (token sau P2). Cùng cấp với bài gốc, nên so sánh được. Với PhoBERT, gom âm tiết thành từ (P4) rồi tới subword.

**Bước 2: Phân loại cảm xúc cho từng span (text classification).**
- Đầu vào: chuỗi span + khía cạnh.
- Đầu ra: POSITIVE / NEGATIVE / NEUTRAL.
- Dữ liệu bước 2 = các span gốc của từng tập (train 24.771, dev 3.582, test 7.043 mẫu).

Lý do chọn hai bước:
1. Với 30 nhãn kết hợp, nhiều nhãn chỉ có vài chục mẫu (Q-8). Tách bước giúp mỗi bước học trên nhãn dày hơn.
2. Bài gốc cho thấy macro-F1 của bản 30 nhãn chỉ đạt 45,70%, so với 62,76% của bản chỉ khía cạnh (mục 4.3).
3. Error analysis tách được: sai do biên / khía cạnh (bước 1) hay do cảm xúc (bước 2).

Nhược điểm cần ghi trong báo cáo: lỗi bước 1 lan sang bước 2. Vì vậy bước 2 được đánh giá hai chế độ: với span gốc (oracle) và với span dự đoán (pipeline) (E7).

### 4.2 Hai hệ thống được so sánh (đáp ứng "≥2 mô hình")

| Hệ thống | Bước 1 | Bước 2 | Họ |
|---|---|---|---|
| **SYS-ML** | CRF + đặc trưng thủ công (R1) | Logistic Regression + TF-IDF (R2) | Machine learning truyền thống |
| **SYS-DL** | PhoBERT token classification (R3) | PhoBERT sequence classification (R3) | Deep learning (transformer) |

- Mỗi hệ thống cần một mô hình cho mỗi bước thì mới chạy được end-to-end. Vì vậy đây là **2 mô hình được so sánh theo nghĩa của đề**, không phải 4 thí nghiệm độc lập.
- Các bảng kết quả trình bày theo hệ thống: so sánh SYS-ML vs SYS-DL ở từng bước và end-to-end.
- Mô hình LR rất rẻ (train vài giây), nên không tăng khối lượng việc đáng kể.
- Hệ thống lai (ví dụ PhoBERT bước 1 + LR bước 2) chỉ là một dòng phụ trong bảng nếu dư thời gian [COULD]; không cần train thêm gì.

### 4.3 Baseline tham chiếu (bài gốc)

**Cách bài gốc đánh giá** (đọc từ bài PACLIC 2021): ba thiết lập gán nhãn chuỗi riêng biệt (chỉ khía cạnh, chỉ cảm xúc, khía cạnh#cảm xúc), lược đồ IOB, **cấp âm tiết**, **khớp tuyệt đối**: "a predicted span is correct only if it exactly matches the gold standard span". Bài báo báo cáo cả micro và macro, nhưng **không định nghĩa cách lấy macro**. Mô hình tốt nhất: BiLSTM-CRF với embedding âm tiết + ký tự + XLM-R Large.

| Thiết lập của bài gốc (test) | P/R/F1 micro | P/R/F1 macro | So với chỉ số nào của dự án |
|---|---|---|---|
| **Aspect** (chỉ khía cạnh) | 64,96 / 66,85 / **65,89** | 62,00 / 63,56 / **62,76** | **Exact span F1 của Bước 1**. So sánh trực tiếp |
| **Aspect-polarity** (30 nhãn) | 61,78 / 62,99 / **62,38** | 46,84 / 45,46 / **45,70** | **Triple F1 exact end-to-end** (mục 7.3) |
| Polarity (chỉ cảm xúc, gán nhãn chuỗi) | 56,89 / 59,78 / 58,30 | 49,00 / 50,60 / 49,77 | **Không so sánh** với Bước 2 (khác bài toán) |

Bài gốc còn có F1 theo từng khía cạnh (Table 4, ví dụ CAMERA 76,43, STORAGE 45,90, PRICE 47,35), dùng để đối chiếu. Bài báo không nói rõ bảng này lấy từ mô hình nào.

Quy tắc khi so sánh, ghi trong báo cáo:
- Dự án định nghĩa **macro = trung bình không trọng số của F1 từng nhãn**. Bài gốc không định nghĩa macro, nên **micro-F1 là con số so sánh chính**.
- Dự án sửa offset nhãn vàng (P3, <1% span). Ghi rõ đây là khác biệt nhỏ về dữ liệu đánh giá.

| Baseline khác | Dùng cho | Ghi chú |
|---|---|---|
| Majority class (luôn POSITIVE) | Bước 2 | Mốc dưới cho accuracy/macro-F1; không tính là mô hình |

---

## 5. Pipeline chi tiết

```
JSONL thô
  │ 01 validate: kiểm tra schema, sắp span, cắt OOB (P3), log thống kê
  ▼
  │ 02 tokenize + BIO: tách token trên văn bản THÔ (P2), cắt cưỡng bức tại biên span,
  │                    kéo biên lệch (P3), gán BIO theo token
  ▼
  │ 03 preprocess: NFC (P1) mức token, giữ nguyên nhãn; tách từ cho PhoBERT (P4)
  ▼
  ├── Bước 1:  SYS-ML: đặc trưng R1 → CRF      │  SYS-DL: PhoBERT token classification
  │            giải mã BIO → span (start, end, aspect) theo offset văn bản gốc
  ▼
  ├── Bước 2:  SYS-ML: TF-IDF R2 → LR           │  SYS-DL: PhoBERT sequence classification
  ▼
  │ 06 evaluate: exact/partial span F1, triple F1, confusion matrix, bảng LaTeX
  ▼
  07 web demo (Streamlit, chạy local)
```

### 5.1 Đọc và kiểm định (`src/data/validate.py`) [MUST]

- Kiểm tra mỗi dòng có `text` (str) và `labels` (list các bộ 3 hợp lệ, nhãn thuộc tập 30 nhãn).
- Sắp span theo `start`. Cắt `end` vượt độ dài (Q-2). Bỏ span rỗng sau khi cắt (nếu có) và ghi log.
- Xuất `reports/data_validation.json` với các bộ đếm ở mục 3.5.

### 5.2 Tách token có căn chỉnh và chuyển BIO (`src/data/tokenize.py`, `src/data/to_bio.py`) [MUST]

Thuật toán:
1. Lấy tập điểm cắt `C = {start, end của mọi span}`.
2. Tách văn bản **thô** thành token bằng regex: chuỗi chữ/số liên tiếp, hoặc một ký tự dấu câu / emoji riêng lẻ. **Cưỡng bức cắt tại mọi điểm thuộc C**, kể cả khi điểm đó nằm giữa một chuỗi chữ. Tách thêm chỗ chữ thường dính chữ hoa (`OKPin` → `OK` `Pin`), áp dụng giống nhau cho train, test và suy luận.
3. Mỗi token giữ `(text, char_start, char_end)` theo văn bản thô.
4. Gán nhãn: token đầu tiên nằm trong span → `B-ASPECT`, các token tiếp theo trong span → `I-ASPECT`, còn lại → `O`.
5. Kéo biên (P3) chỉ áp dụng khi span bắt đầu hoặc kết thúc giữa một chuỗi chữ mà phần bị cắt ngắn (≤2 ký tự) và không có ranh giới hợp lý khác. Quy tắc cụ thể phải được unit test và đếm số lần áp dụng. Mặc định **ưu tiên giữ nguyên offset** (Q-3a là span đúng).
6. Kiểm tra vòng: ghép lại span từ BIO → so với span gốc (sau P3). Tỉ lệ khớp phải ≈100%; mọi trường hợp không khớp được ghi log.

Lưu ý: điểm cắt cưỡng bức dùng nhãn vàng nên **chỉ áp dụng cho train/đánh giá**. Lúc suy luận (demo, dự đoán test) chỉ dùng regex và quy tắc tách chữ dính. Đánh giá quy về **offset ký tự** (mục 7.1), không so sánh theo token.

### 5.3 Tiền xử lý: 4 kỹ thuật (đề yêu cầu ≥3)

| ID | Kỹ thuật | Tương ứng trong đề | Lý do (gắn với dữ liệu) | Áp dụng cho |
|---|---|---|---|---|
| P1 | **Chuẩn hoá Unicode NFC**, làm **sau** khi gán BIO, ở mức token | Text normalization | 331 câu (3,0%) dạng Unicode lẫn lộn. Offset tính trên văn bản thô, nên chuẩn hoá trước sẽ lệch nhãn (Q-4). Sau NFC, các biến thể cùng một chữ trở thành một token, giảm từ vựng | Mọi mô hình |
| P2 | **Tách token có căn chỉnh**: cắt tại biên span, tách chữ dính, tách emoji/dấu câu thành token riêng | Tokenization | ~2,4% span nằm trong chuỗi chữ dính do mất xuống dòng (Q-3a); emoji và dấu câu dính vào chữ | Mọi mô hình |
| P3 | **Làm sạch offset nhãn**: cắt `end` vượt độ dài; kéo biên lệch | Data cleaning | 122 span vượt độ dài (Q-2); 0,45% span lệch biên thật (Q-3b). Không sửa thì BIO sai | Dữ liệu train/đánh giá |
| P4 | **Tách từ tiếng Việt bằng VnCoreNLP RDRSegmenter** (`py_vncorenlp`) | Word segmentation | PhoBERT được pretrain trên văn bản tách từ bằng RDRSegmenter, nên dùng cùng công cụ để tránh lệch phân phối đầu vào. Tách từ gom âm tiết thành từ ghép ("kiểu_dáng", "nhân_viên") | PhoBERT; CRF trong ablation E5 |

Ghi chú:
- P4: `py_vncorenlp` cần **Java**, chỉ cài và chạy **trên laptop** của nhóm. Kết quả tách từ được lưu thành file và tải lên máy GPU, nên máy GPU không cần Java. Dự phòng `underthesea`, chỉ dùng nếu VnCoreNLP không chạy; nếu chuyển thì ghi rõ trong báo cáo. Tách từ phải làm **riêng trên từng đoạn giữa các điểm cắt biên span**, để không gộp hai âm tiết ở hai bên biên thành một từ. Lúc suy luận trong demo (chạy trên laptop), P4 gọi VnCoreNLP trực tiếp.
- Chữ thường hoá chỉ là **một đặc trưng của CRF** (R1), không tính là kỹ thuật tiền xử lý riêng.
- **Không bỏ stop-word**: với bước 1 nó phá chuỗi token cần gán nhãn; với bước 2 các từ phủ định ("không", "chẳng", "chưa") mang nghĩa đảo cảm xúc. Nêu lý do này trong báo cáo, vì stop-word removal có trong danh sách gợi ý của đề.
- Không chuẩn hoá teencode và không khôi phục dấu (chỉ 7 câu không dấu). Nêu trong phần hạn chế.

### 5.4 Biểu diễn văn bản: 3 phương pháp (đề yêu cầu ≥2)

| ID | Biểu diễn | Dùng ở | Mô tả |
|---|---|---|---|
| R1 | **Đặc trưng thủ công cho token** | SYS-ML bước 1 (CRF) | Token chữ thường, hình dạng (viết hoa, số, dấu câu), tiền tố/hậu tố 1–3 ký tự, cửa sổ ngữ cảnh ±2, bigram token |
| R2 | **TF-IDF n-gram** (âm tiết 1–2 gram + ký tự 2–5 gram) | SYS-ML bước 2 (LR) | Fit trên train; tham số chọn theo dev |
| R3 | **PhoBERT contextual embedding** (fine-tune) | SYS-DL cả hai bước | Đầu vào đã tách từ (P4) |

So sánh biểu diễn trong báo cáo: **R1 vs R3** ở bước 1, **R2 vs R3** ở bước 2. Cả hai là so sánh thưa/thủ công với dày/ngữ cảnh.

### 5.5 Mô hình

| ID | Mô hình | Hệ thống / bước | Họ | Cấu hình khởi đầu (chọn lại trên dev) |
|---|---|---|---|---|
| M1 | **CRF** (`sklearn-crfsuite`) | SYS-ML / bước 1 | ML (mô hình xác suất cho chuỗi) | L-BFGS, c1 ∈ {0,01; 0,1; 0,5}, c2 ∈ {0,01; 0,1; 0,5; 1; 2}, max_iter 200 |
| M2 | **Logistic Regression** (`scikit-learn`) | SYS-ML / bước 2 | ML | C ∈ {0,1; 1; 10; 30; 100}; `class_weight` ∈ {None, balanced} |
| M3 | **PhoBERT token classification** | SYS-DL / bước 1 | DL (transformer) | `vinai/phobert-base` (đã chạy thử trên GPU ngày 2026-11-03); lr 2e-5–5e-5; 5–10 epoch; batch hiệu dụng 16; max_len 256; warmup 10%; fp16 |
| M4 | **PhoBERT sequence classification** | SYS-DL / bước 2 | DL (transformer) | Như M3; đầu vào `"<khía cạnh> </s> <span>"` |
| M5 | Bản một bước 30 nhãn (CRF và/hoặc PhoBERT) | Đối chứng | | Như M1/M3. **[COULD]** |

Lưu ý triển khai PhoBERT:
- Gán nhãn theo **từ** (sau P4): nhãn của một từ = nhãn của âm tiết đầu tiên của nó.
- Subword: chỉ subword đầu của mỗi từ mang nhãn, các subword còn lại gán `-100` (bỏ qua khi tính loss).
- Giải mã: nhãn dự đoán theo từ → âm tiết → offset ký tự gốc.
- Sửa chuỗi BIO không hợp lệ (I đứng sau O) theo quy tắc chuẩn: coi I mở đầu một span mới. Ghi rõ quy tắc trong báo cáo.
- E1 đã huấn luyện trên **RTX 5060 Ti 16 GB cục bộ**, Windows 11, Python 3.10.21, torch 2.14.1+cu130, CUDA FP16; 3 seed × 8 epoch. Phase 7 dự kiến dùng cùng máy/GPU. RTX 3080 cloud ở mục 8.1 là kế hoạch ban đầu; không phải baseline E1 đã quan sát. Giữ checkpoint tốt nhất theo dev F1 và chuyển riêng sang laptop khi cần.
- **Kế hoạch cloud ban đầu có giới hạn VRAM 10 GB (E1 cục bộ thực tế 16 GB):** luôn bật `fp16=True` và **dynamic padding** (`DataCollatorForTokenClassification` / `DataCollatorWithPadding`), không pad cố định 256. Bắt đầu với batch 16; nếu OOM thì dùng **batch 8 × `gradient_accumulation_steps=2`** (batch hiệu dụng vẫn 16). Ghi cấu hình thực tế vào báo cáo.
- Debug trên laptop (CPU, `--limit` nhỏ, 1 epoch) trước full GPU training; kế hoạch thuê GPU đã được thay bằng máy cục bộ cho E1.

### 5.6 Suy luận end-to-end (`src/pipeline/predict.py`)

1. Tách token (P2, phần không dùng nhãn) → P1 → P4 (với SYS-DL).
2. Bước 1 → danh sách `(start, end, aspect)` theo offset văn bản gốc.
3. Bước 2 cho từng span → `polarity`.
4. Trả về JSON giống định dạng dataset: `[[start, end, "ASPECT#POLARITY"], ...]`. Script đánh giá dùng chung cho cả hai hệ thống.
5. Hàm `predict(text, system="ml"|"dl")` dùng chung cho script đánh giá và web demo, để demo chạy đúng pipeline đã được đánh giá.

### 5.7 Web demo (`app/streamlit_app.py`) [MUST]

Yêu cầu:
- Ứng dụng web Streamlit **chạy local** bằng `streamlit run app/streamlit_app.py`, mở trên trình duyệt tại `localhost`. **Không dùng Colab, không cần link công khai.**
- Ô nhập bình luận, kèm vài ví dụ mẫu lấy từ **test** để chọn nhanh.
- Chọn hệ thống: **SYS-ML** (CRF + LR) hoặc **SYS-DL** (PhoBERT + PhoBERT); hiển thị cả hai cạnh nhau là [SHOULD].
- Hiển thị văn bản với span được tô màu: màu theo cảm xúc, nhãn khía cạnh gắn kèm.
- Bảng tóm tắt: khía cạnh → cảm xúc → đoạn trích.
- Hiển thị thời gian xử lý của mỗi hệ thống.
- Tải model một lần khi khởi động (`st.cache_resource`), không huấn luyện trong app. PhoBERT chạy suy luận trên **CPU của laptop** bằng checkpoint đã tải về từ máy GPU.
- Chụp 2–3 ảnh màn hình đưa vào báo cáo và README; README ghi rõ các bước để người chấm tự chạy demo trên máy của mình.
- [COULD] Dán nhiều bình luận → biểu đồ tỉ lệ cảm xúc theo khía cạnh.

---

## 6. Thí nghiệm

Mọi thí nghiệm: chọn siêu tham số trên **dev**; **test chỉ dùng một lần ở cuối** cho cấu hình đã chốt. PhoBERT chạy **3 seed** (42, 1234, 2026), báo cáo mean ± std. Mô hình ML tất định chạy 1 lần. Các seed trong một thí nghiệm PhoBERT dùng **cùng một loại GPU** để mean ± std nhất quán. E1 thực tế dùng RTX 5060 Ti 16 GB; Phase 7 dự kiến cùng GPU. RTX 3080 là kế hoạch cloud ban đầu, không trộn với các run E1 cục bộ.

| ID | Câu hỏi | Thiết lập | Chỉ số chính | Ưu tiên |
|---|---|---|---|---|
| E1 | SYS-ML hay SYS-DL tốt hơn ở bước 1? So với bài gốc thế nào? | CRF (R1) vs PhoBERT (R3); đặt cạnh dòng "Aspect" của bài gốc | Exact span F1 (micro, macro), partial F1, F1 từng khía cạnh | MUST |
| E2 | SYS-ML hay SYS-DL tốt hơn ở bước 2? | Majority vs LR (R2) vs PhoBERT (R3), dùng span gốc | Accuracy, macro-F1, confusion matrix 3×3 | MUST |
| E7 | Lỗi bước 1 làm giảm toàn hệ thống bao nhiêu? | Mỗi hệ thống: bước 2 trên span gốc (oracle) vs span dự đoán (pipeline); đặt cạnh dòng "Aspect-polarity" của bài gốc | Triple F1 exact và partial | MUST |
| E5 | Tiền xử lý đóng góp bao nhiêu? | Ít nhất 2 ablation trên dev: (a) bỏ phần tách chữ dính trong P2; (b) CRF trên âm tiết vs trên từ đã tách (P4); (c) [COULD] bỏ NFC (P1) | Exact span F1 bước 1 | SHOULD |
| E6 | Class weight có giúp NEUTRAL không? | LR có/không `class_weight="balanced"` (chi phí gần như bằng 0) | Recall NEUTRAL, macro-F1 | SHOULD |
| E3 | Hai bước hay một bước? | Hệ thống tốt nhất vs M5 (30 nhãn) | Triple F1 | COULD |

Thứ tự cắt khi thiếu thời gian: E3 → E5(c) → E6. **E1, E2, E7 và E5(a)(b) phải giữ.**

---

## 7. Đánh giá

### 7.1 Bước 1: phát hiện span + khía cạnh

Mọi so sánh quy về **span theo offset ký tự trên văn bản gốc**, sau P3 cho nhãn vàng.

| Chỉ số | Định nghĩa |
|---|---|
| **Exact span F1** (chỉ số chính, so được với bài gốc) | Span dự đoán đúng khi trùng `start`, `end` **và** khía cạnh. P = đúng / dự đoán, R = đúng / vàng. Báo cáo micro và macro (trung bình không trọng số trên 10 khía cạnh). Dùng thêm `seqeval` ở mức token BIO làm kiểm tra chéo |
| **Partial (overlap) span F1** | Span dự đoán đúng khi cùng khía cạnh và chồng lấn ≥1 ký tự với một span vàng chưa được ghép. Ghép 1–1 tham lam theo độ chồng lấn lớn nhất |
| **Token accuracy** | Báo cáo cho đủ yêu cầu "accuracy" của đề, nhưng **không** dùng làm chỉ số chính, vì nó không phản ánh việc nhận đúng span |
| **F1 theo từng khía cạnh** | Bảng 10 dòng, đối chiếu với Table 4 của bài gốc |

**Confusion matrix bước 1:** ma trận khía cạnh × khía cạnh trên các cặp span chồng lấn nhau, cộng một hàng/cột "không có span" (bỏ sót / dự đoán thừa).

### 7.2 Bước 2: cảm xúc

| Chỉ số | Ghi chú |
|---|---|
| Accuracy | |
| Precision / Recall / F1 từng lớp | Đặc biệt chú ý NEUTRAL |
| **Macro-F1** | Chỉ số chính, vì mất cân bằng (NEUTRAL ~6%) |
| **Confusion matrix 3×3** | Bắt buộc theo đề |

### 7.3 End-to-end (toàn hệ thống)

- **Triple F1**: dự đoán đúng khi span khớp (exact hoặc partial) **và** đúng khía cạnh **và** đúng cảm xúc. Báo cáo micro và macro (trên 30 nhãn).
- Triple F1 exact được đặt cạnh dòng "Aspect-polarity" của bài gốc (micro 62,38, macro 45,70).
- Hai chế độ: **oracle** (span vàng) và **pipeline** (span dự đoán) (E7).

### 7.4 Độ ổn định

- 3 seed cho PhoBERT, báo cáo mean ± sample std (n−1). Quy tắc dự án chỉ gọi lợi thế rõ khi chênh lệch trung bình lớn hơn std giữa seed; đây là heuristic mô tả, **không chứng minh ý nghĩa thống kê**.
- E1 dev: exact micro F1 59,3225 ± 0,4032 điểm phần trăm; CRF 59,0600. Chưa có lợi thế PhoBERT rõ theo heuristic cho exact micro/macro F1 và partial micro F1; partial macro F1 có lợi thế theo quy tắc đó. Precision exact của CRF cao hơn; recall của PhoBERT cao hơn.
- STORAGE chỉ có 18 gold span trên dev (PhoBERT F1 46,85 ± 11,32 điểm phần trăm); không kết luận mạnh cho nhãn này. Có 1 văn bản trùng train/dev và 4 bản sao dư trong train; giữ nguyên official split và ghi hạn chế leakage.
- Dòng bài gốc là **test**; E1 hiện tại là **dev**, có sửa offset P3. Chỉ đặt làm ngữ cảnh, không suy ra thứ hạng trực tiếp hoặc chiến thắng so với bài gốc.
- Cả 3 seed chọn epoch 8; xem [phân tích hội tụ](phase6-e1-findings.md). Có cơ sở cân nhắc thí nghiệm 10 epoch mới khi được cho phép, không tự nối thêm vào scheduler 8 epoch hay thay kết quả E1 hiện có.

### 7.5 Error analysis [MUST]

Quy trình:
1. Lấy ngẫu nhiên (seed cố định) 50 lỗi của SYS-DL và 50 lỗi của SYS-ML trên **dev** (không dùng test để phân tích rồi sửa mô hình).
2. Gán mỗi lỗi vào **một** loại:

| Mã | Loại lỗi | Ví dụ điển hình cần tìm |
|---|---|---|
| E-BND | Đúng khía cạnh, sai biên (dài/ngắn hơn) | Span bao cả mệnh đề nối "nhưng…" |
| E-ASP | Đúng biên, sai khía cạnh | "máy nóng" → PERFORMANCE hay BATTERY |
| E-POL | Đúng span, đúng khía cạnh, sai cảm xúc | Câu mỉa mai, phủ định kép, so sánh ("không bằng…") |
| E-MISS | Bỏ sót span | Viết tắt hiếm ("Cam", "Sam") |
| E-FP | Dự đoán thừa span | Câu chào hỏi, cảm ơn nhân viên bị gán nhầm |
| E-TOK | Lỗi do token hoá / câu dính liền | `OKPin` |
| E-ANN | Nghi lỗi gán nhãn vàng | Lệch biên thật (Q-3b), nhãn không nhất quán |

3. Báo cáo bảng tần suất từng loại cho mỗi hệ thống, kèm 2–3 ví dụ thật cho các loại quan trọng. Trong báo cáo tiếng Anh, giữ nguyên văn bản tiếng Việt và kèm bản dịch ngắn.
4. So sánh phân bố lỗi SYS-ML vs SYS-DL. Ví dụ: PhoBERT giảm chủ yếu E-ASP hay E-BND?
5. Rút ra nguyên nhân và hướng cải thiện cụ thể.

### 7.6 Kết quả đầu ra của đánh giá

- `reports/results/*.json`: số liệu thô từng lần chạy.
- `reports/tables/*.tex` (và `.csv`): bảng tổng hợp đưa thẳng vào báo cáo LaTeX.
- `reports/figures/*.pdf`: confusion matrix, F1 theo khía cạnh, ablation.
- `reports/errors/dev_errors_{ml,dl}.csv`: lỗi kèm loại đã gán tay.

---

## 8. Cấu trúc repo và tính tái lập

```
visd4sa-span/
├── README.md                    # cài đặt, tải dữ liệu, chạy từng bước, chạy web demo local
├── requirements.txt             # phiên bản cố định; KHÔNG ghi torch (cài riêng theo CUDA)
├── configs/                     # YAML cho từng thí nghiệm (seed, siêu tham số)
├── scripts/
│   ├── 00_download_data.sh      # clone đúng commit + kiểm tra SHA-256 (không commit dữ liệu)
│   ├── 01_validate.py
│   ├── 02_to_bio.py
│   ├── 03_preprocess.py
│   ├── 04_train_stage1.py       # --model crf|phobert; --seed; --limit (chạy thử)
│   ├── 05_train_stage2.py       # --model majority|lr|phobert; --seed; --limit
│   ├── 06_evaluate.py           # exact/partial/triple F1, confusion matrix, bảng LaTeX
│   ├── 07_error_sample.py
│   ├── setup_gpu.sh             # dựng môi trường trên container GPU mới (mục 8.1)
│   ├── inspect_visd4sa.py       # thống kê dữ liệu (đã có)
│   ├── inspect_bad_spans.py     # kiểm tra span lỗi (đã có)
│   └── stats_visd4sa.py         # thống kê bổ sung (đã có)
├── src/
│   ├── data/   (validate.py, tokenize.py, to_bio.py, normalize.py, segment.py)
│   ├── features/ (crf_features.py, tfidf.py)
│   ├── models/ (crf.py, linear.py, phobert_token.py, phobert_seq.py)
│   ├── pipeline/predict.py      # dùng chung cho đánh giá và demo
│   └── eval/   (span_metrics.py, confusion.py)
├── tests/                       # pytest: tokenize, to_bio round-trip, span_metrics
├── app/streamlit_app.py         # web demo (chạy local)
├── report/                      # LaTeX: main.tex, references.bib; bảng/hình lấy từ reports/
├── reports/                     # kết quả, bảng, hình, lỗi; env.txt (phiên bản môi trường GPU)
└── data/                        # .gitignore — không nộp
```

Quy tắc tái lập:
- Seed cố định cho `random`, `numpy`, `torch`, và trong `transformers`.
- **Phiên bản E1 thực tế, kiểm tra 09–10/11/2026** (ghi chú cloud 03/11 giữ ở lịch sử mục 8.1):

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Python | **3.10.21** | Windows local `.venv`; Mac development giữ Python 3.10, xác minh runtime riêng |
| `torch` | **2.14.1+cu130** | E1 Windows: `https://download.pytorch.org/whl/cu130`; CUDA runtime 13.0; Mac cài wheel CPU phù hợp, không dùng wheel CUDA Windows |
| `transformers` | **5.20.2** | Bản mới nhất còn hỗ trợ Python 3.10 (từ 5.21.0 yêu cầu Python ≥ 3.11). Thay cho 5.22.1 ở v2.3 |
| Driver GPU | **610.88** | RTX 5060 Ti, compute capability 12.0; driver CUDA UMD 13.3; đã kiểm tra kernel/FP16 thực tế |

- Các gói còn lại (`sklearn-crfsuite` 0.5.0, `seqeval` 1.2.2, `py_vncorenlp` 0.1.4, `underthesea` 9.5.0, `scikit-learn`, `streamlit`) chốt phiên bản trong `requirements.txt` khi dựng repo, và kiểm tra cài được trên Python 3.10. `transformers` v5 khác API v4: đọc tài liệu v5 thay vì chép code mẫu cũ.
- `py_vncorenlp` cần Java (JDK), chỉ trên laptop (mục 5.3).
- Mỗi lần chạy lưu config + commit hash + kết quả vào `reports/results/`. `setup_gpu.sh` ghi tên GPU, driver và phiên bản thư viện vào `reports/env.txt` cho phần Experiments của báo cáo.
- Unit test bắt buộc [MUST]:
  - `to_bio` round-trip: BIO → span khớp span gốc trên toàn bộ train/dev/test (trừ các trường hợp đã log ở P3).
  - Tách token cắt đúng tại điểm cưỡng bức và tách đúng chữ dính.
  - `span_metrics`: các ca nhỏ tính tay cho exact, partial, ghép 1–1, micro/macro.
- Checkpoint **không đưa vào bản nộp** (quá nặng). Sau mỗi lần train, tải checkpoint tốt nhất của mỗi bước về laptop (dùng cho demo). README ghi cách tái huấn luyện và cách chạy demo.

### 8.1 Hạ tầng GPU: thực tế E1 và kế hoạch cloud lịch sử

**E1 hoàn tất 09–10/11/2026:** RTX 5060 Ti 16 GB cục bộ, Windows 11, Python 3.10.21, torch 2.14.1+cu130, FP16, batch 16, lr 3e-5, 8 epoch, seed 42/1234/2026. Best epoch cả ba = 8, exact micro F1 dev = 59,7879 / 59,0803 / 59,0991%; mean ± sample std = 59,3225 ± 0,4032 điểm phần trăm. Checkpoint và dev re-evaluation đã kiểm tra. [Audit](../reports/local_gpu_training_audit.md), [manifest](../reports/e1_source_provenance.json), [handoff](phase7-handoff.md).

**Phase 7 dự kiến:** cùng RTX 5060 Ti cục bộ; Mac dùng phát triển/kiểm thử và nhận checkpoint riêng. Stage 2 chưa triển khai, chưa có kết quả E2/E7 SYS-DL.

**Phần dưới là kế hoạch cloud ban đầu / ghi chú setup và smoke-test lịch sử, không phải một baseline E1 RTX 3080 đã hoàn tất.** Các ghi chú smoke-test trước đây không được tái kiểm định trong lần xuất bản này.

| Mục | Giá trị |
|---|---|
| Nhà cung cấp | EzyCloudX (GPU cloud Việt Nam), loại **Docker GPU** |
| Cấu hình | 1× **RTX 3080 10 GB**, Xeon Gold 6152, 22 nhân, RAM 28 GB, khu vực `na-ca` |
| Template / ổ đĩa / port | `pytorch/pytorch:latest` (Ubuntu 22.04, Python 3.10); 100 GB; port 22 (SSH), 8888 (Jupyter) |
| Giá | 6.500 đ/giờ GPU + 200 đ/giờ lưu trữ = **6.700 đ/giờ** |
| Cách tính tiền | **Chu kỳ 1 giờ, trả trước**; xoá container giữa chu kỳ không được hoàn (đã xác nhận 2026-11-03: dùng 23 phút, bị trừ 6.700 đ) |
| Ước tính tổng | ~5–8 chu kỳ ≈ **35.000–55.000 đ** |
| Lý do chọn | Vast.ai từ chối thẻ thanh toán; EzyCloudX nhận chuyển khoản. RTX 3080 rẻ hơn 3090 (11.000 đ/giờ) khoảng 40%, 10 GB đủ cho PhoBERT-base với fp16 + dynamic padding |

Quy trình mỗi lần thuê:
1. Debug script trên laptop trước (`--limit`, 1 epoch).
2. Tạo container → SSH → `bash scripts/setup_gpu.sh && source /root/venv/bin/activate`. Script tạo **venv riêng** (tách khỏi conda cũ của image), nâng pip, cài torch cu126, cài `requirements.txt`, cài tmux, kiểm tra PhoBERT trên CUDA, ghi `reports/env.txt`.
3. Đưa dữ liệu đã tiền xử lý (đã tách từ P4 trên laptop) lên bằng `scp`; code bằng `git clone` repo private.
4. Chạy train trong **tmux**, gom nhiều việc (3 seed) vào một lần thuê để tận dụng trọn chu kỳ.
5. Tải `reports/results/`, `logs/`, `reports/env.txt` và checkpoint tốt nhất về laptop, kiểm tra, rồi **xoá container** trước khi sang chu kỳ mới.

Lý do dùng venv riêng: môi trường gốc của image quá cũ (torch 2.2.1, pip 23, `brotli`/`zstandard` cũ, torchvision lệch phiên bản) và gây 3 lỗi liên tiếp khi nâng cấp tại chỗ (ngày 2026-11-03).

---

## 9. Sản phẩm nộp

### 9.1 Báo cáo (mục 5.1 của đề): LaTeX, tiếng Anh, ngắn gọn

Định dạng:
- LaTeX; nộp PDF và mã nguồn `.tex`.
- Độ dài: **ngắn gọn, vừa đủ**; gợi ý khoảng 6–8 trang nội dung chính, không tính phụ lục. Ưu tiên bảng và hình thay cho văn dài.
- Viết **tiếng Anh**; ví dụ dữ liệu giữ nguyên tiếng Việt, có bản dịch ngắn.
- Bảng và hình sinh tự động từ `reports/` để số liệu luôn khớp với code.

Dàn ý (đúng 8 mục của đề), kèm độ dài gợi ý:

1. **Introduction** (~0,5 trang): bài toán, động lực, đóng góp.
2. **Related Work** (~0,3 trang): ABSA và span detection; bài gốc UIT-ViSD4SA; CRF cho sequence labeling; PhoBERT. Chỉ trích dẫn tài liệu nhóm đã đọc.
3. **Dataset Description** (~1 trang): nguồn, license, kích thước, phân bố, một ví dụ, kiểm định chất lượng (rút gọn mục 3.5).
4. **Methodology** (~1,5 trang): định nghĩa bài toán, hình pipeline, bảng 4 kỹ thuật tiền xử lý **kèm lý do**, 3 biểu diễn, 2 hệ thống.
5. **Experiments** (~0,5 trang): thiết lập, siêu tham số, seed, phần cứng thực chạy (E1: RTX 5060 Ti 16 GB, Python 3.10.21, torch 2.14.1+cu130; audit/manifest E1), chỉ số; phân biệt với kế hoạch cloud RTX 3080.
6. **Results** (~1,5 trang): bảng E1 (kèm dòng bài gốc), bảng E2 + confusion matrix, bảng E7, ablation E5, F1 theo khía cạnh.
7. **Error Analysis** (~1 trang): bảng loại lỗi SYS-ML vs SYS-DL, ví dụ thật, nguyên nhân.
8. **Conclusion** (~0,3 trang): kết quả chính, hạn chế (miền điện thoại, dataset 2021, câu dính liền, nhãn thưa, không chuẩn hoá teencode), hướng phát triển.

**Phụ lục: bảng phân công (mục 6 của đề).** Cả hai thành viên đóng góp **100%**; liệt kê công việc chung:

| Thành viên | Công việc | Đóng góp |
|---|---|---|
| Thành viên 1 | Cùng thực hiện: kiểm định và tiền xử lý dữ liệu, xây dựng và huấn luyện SYS-ML và SYS-DL, đánh giá và phân tích lỗi, web demo, viết báo cáo | 100% |
| Thành viên 2 | Cùng thực hiện: như trên | 100% |

Phụ lục tuỳ chọn: hướng dẫn chạy code, ảnh màn hình demo.

### 9.2 Source code (mục 5.2 của đề)

| Yêu cầu | File |
|---|---|
| Data preprocessing | `scripts/01_validate.py`, `02_to_bio.py`, `03_preprocess.py`, `src/data/` |
| Model training | `scripts/04_train_stage1.py`, `05_train_stage2.py`, `src/models/`, `scripts/setup_gpu.sh` |
| Evaluation scripts | `scripts/06_evaluate.py`, `07_error_sample.py`, `src/eval/` |

### 9.3 Web demo (mục 5.4 của đề): `app/streamlit_app.py`, chạy local (mục 5.7) [MUST].

---

## 10. Kế hoạch (2026-11-02 → 2026-11-15)

| Ngày | Ngày tháng | Việc | Đầu ra kiểm tra được | Ưu tiên |
|---|---|---|---|---|
| 1 | T2 02/11 | Kiểm tra dữ liệu, thống kê, viết spec, chốt Q1–Q9; **thuê thử GPU EzyCloudX, chốt môi trường** | ✅ Đã xong (PhoBERT chạy trên RTX 3080; `setup_gpu.sh`) | MUST |
| 2 | T3 03/11 | Cài môi trường **laptop** (Python 3.10, Java, `py_vncorenlp`, `transformers` 5.20.2, `streamlit`; chốt `requirements.txt`); `validate.py`, `tokenize.py`, `to_bio.py` + unit test | Test pass; `data_validation.json` | MUST |
| 3 | T4 04/11 | P1 + P4 (tách từ có tôn trọng biên span) + test; `span_metrics.py` + test | Dữ liệu đã xử lý; test metrics pass | MUST |
| 4 | T5 05/11 | SYS-ML bước 1: CRF, chọn c1/c2 trên dev | Kết quả dev E1 (CRF) | MUST |
| 5 | T6 06/11 | SYS-ML bước 2: majority + LR (E6 kèm theo); `predict.py` cho SYS-ML; E7 cho SYS-ML | Kết quả dev E2, E7 (ML). **Mốc an toàn** | MUST |
| 6 | T7 07/11 | Bản đầu web demo với SYS-ML (khung giao diện, tô màu span); **viết script PhoBERT và chạy thử trên CPU laptop** (`--limit`, 1 epoch) | App chạy local với SYS-ML; script PhoBERT chạy được | MUST |
| 7–8 | CN 08/11 – T3 10/11 | SYS-DL bước 1, 3 seed; **thực chạy RTX 5060 Ti cục bộ** | ✅ E1 dev đủ 8 epoch/seed; checkpoint local verified; mean F1 59,3225 ± 0,4032 pp | MUST |
| 9 | T3 10/11 (kế hoạch) | SYS-DL bước 2, 3 seed; `predict.py` và E7; dự kiến RTX 5060 Ti cục bộ | Chưa triển khai; mục tiêu E2/E7 dev đầy đủ | MUST |
| 10 | T4 11/11 | Ablation E5 (a)(b) (CRF, laptop); gắn SYS-DL vào web demo, hiển thị hai hệ thống cạnh nhau | Bảng ablation; demo hoàn chỉnh | MUST / SHOULD |
| 11 | T5 12/11 | Chốt cấu hình, **chạy test một lần** (PhoBERT trên GPU nếu CPU laptop quá chậm); error analysis trên dev; xuất bảng/hình LaTeX; ảnh màn hình demo | Bảng test; `dev_errors_*.csv`; `reports/tables/*.tex` | MUST |
| 12 | T6 13/11 | Khung LaTeX; viết mục 1–4 | Bản nháp mục 1–4 | MUST |
| 13 | T7 14/11 | Viết mục 5–8 + phụ lục; README. **Hạn nội bộ** | Bản nháp đầy đủ | MUST |
| 14 | CN 15/11 | Rà soát số liệu khớp `reports/`, đóng gói code + PDF, **nộp lên Drive** | Bản nộp | MUST |

Mốc an toàn: **cuối ngày 5 (06/11) phải có SYS-ML chạy end-to-end trên dev.** Khi đó dù PhoBERT gặp sự cố, dự án vẫn có một hệ thống hoàn chỉnh để báo cáo và demo.

---

## 11. Rủi ro và giảm thiểu

| Rủi ro | Khả năng | Ảnh hưởng | Giảm thiểu |
|---|---|---|---|
| Không kịp deadline 15/11 | Trung bình | Cao | Phạm vi đã thu gọn ở v2.2; mốc an toàn 06/11; hạn nội bộ 14/11 |
| Cài môi trường mất thời gian (Java cho VnCoreNLP trên laptop, `transformers` v5 khác API cũ) | Trung bình | Trung bình | Môi trường GPU đã chốt và có `setup_gpu.sh`; môi trường laptop làm ngày 2; dự phòng `underthesea`; đọc tài liệu v5 |
| **OOM trên RTX 3080 10 GB** | Thấp–TB | Trung bình | fp16 + dynamic padding; batch 8 × accumulation 2; theo dõi `nvidia-smi` khi chạy thử; phương án cuối: thuê RTX 3090 24 GB (11.000 đ/giờ), code không đổi |
| **Image GPU cũ gây xung đột thư viện** | Đã xảy ra | Thấp | Luôn dùng venv riêng qua `setup_gpu.sh`, không cài vào conda gốc của image |
| **Mất kết quả khi xoá container** | Trung bình | Cao | Tải `reports/`, `logs/`, checkpoint về laptop và kiểm tra trước khi xoá |
| **Chi phí GPU vượt dự kiến** (tính theo chu kỳ 1 giờ trả trước; quên xoá container) | Trung bình | Thấp | Debug trên laptop trước; gom việc vào một lần thuê; đặt báo thức theo chu kỳ; xoá container khi xong |
| Căn nhãn từ/subword cho PhoBERT sai | Trung bình | Cao | Unit test round-trip trên mẫu nhỏ trước khi train; in 20 câu căn chỉnh để kiểm tra mắt |
| Web demo chậm hoặc nặng khi tải PhoBERT + VnCoreNLP trên CPU laptop | Thấp–TB | Thấp | `st.cache_resource`; tải model một lần; SYS-ML làm mặc định nếu cần |
| F1 exact thấp (~60%) bị đánh giá kém | Thấp | Trung bình | Đặt cạnh bài gốc (Aspect: micro 65,89 / macro 62,76); báo cáo kèm partial F1 |
| Nhãn hiếm (STORAGE, NEUTRAL) làm kết quả nhiễu | Cao | Thấp–TB | Macro vs micro; class weight (E6); bài gốc cũng chỉ đạt STORAGE F1 45,90 |
| So sánh macro với bài gốc không chuẩn | Trung bình | Thấp | Dùng micro-F1 làm so sánh chính; ghi rõ định nghĩa macro |
| Bị hỏi vì sao chỉ 4 kỹ thuật tiền xử lý / không bỏ stop-word | Thấp | Thấp | Đề chỉ yêu cầu ≥3; mỗi kỹ thuật có lý do định lượng; lý do không bỏ stop-word ghi ở 5.3 |
| License không rõ | Thấp | Thấp | Trích dẫn; không phân phối lại dữ liệu |

---

## 12. Câu hỏi mở và trả lời

| # | Câu hỏi | Trả lời / quyết định | Trạng thái |
|---|---|---|---|
| Q1 | Deadline? | **2026-11-15** | Đã chốt |
| Q2 | Số thành viên? | **2 người**; không chia việc; phụ lục ghi cả hai 100% | Đã chốt |
| Q3 | Thuyết trình? Định dạng, ngôn ngữ báo cáo? | **Không thuyết trình.** Báo cáo **LaTeX, tiếng Anh, ngắn gọn** | Đã chốt |
| Q4 | Thiếu mục 5.3 trong đề? | **Lỗi đánh máy** | Đã chốt |
| Q5 | GPU? | E1 đã chạy RTX 5060 Ti 16 GB cục bộ; Phase 7 dự kiến cùng máy. Kế hoạch EzyCloudX RTX 3080 ngày 03/11 được giữ làm lịch sử ở mục 8.1; không có baseline E1 cloud trong artifact hiện tại. Mac dùng phát triển/demo | Cập nhật 2026-11-10 |
| Q6 | 62,76% của bài gốc tính thế nào? | Macro-F1 thiết lập **chỉ khía cạnh**, khớp span **tuyệt đối**, cấp âm tiết. So với exact span F1 bước 1. Chi tiết mục 4.3 | Đã chốt |
| Q7 | Công cụ tách từ? | **VnCoreNLP RDRSegmenter**; dự phòng `underthesea` | Đã chốt |
| Q8 | Gộp STORAGE? | **Không gộp** | Đã chốt |
| Q9 | Web demo chạy local hay cần link công khai? | **Chỉ chạy local**, không cần link công khai | Đã chốt |

Câu hỏi mới:

| # | Câu hỏi | Trạng thái |
|---|---|---|
| Q10 | Container EzyCloudX ở trạng thái **dừng** có bị trừ tiền theo chu kỳ không, và dữ liệu có còn giữ không? (Quyết định dừng hay xoá giữa các ngày 08–10/11) | Mở; hỏi hỗ trợ EzyCloudX |

---

## 13. Nhật ký quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-11-02 | Chọn bài toán phát hiện span ý kiến theo khía cạnh trên UIT-ViSD4SA | Vừa khung thời gian; phủ đủ yêu cầu đề; dữ liệu có sẵn và đã kiểm định |
| 2026-11-02 | Thiết kế hai bước | Nhãn kết hợp thưa (Q-8); bài gốc cho thấy macro-F1 30 nhãn thấp (45,70) |
| 2026-11-02 | Gán BIO trên văn bản thô, chuẩn hoá NFC sau | Offset tính trên văn bản thô (Q-4) |
| 2026-11-02 | Không đưa dữ liệu vào bản nộp; tải bằng script + checksum | Repo không có license |
| 2026-11-02 | Chỉ số chính: exact span F1 (so với bài gốc) + partial F1; macro-F1 bước 2; triple F1 | Exact để so sánh với bài gốc; partial vì span dài; dữ liệu mất cân bằng |
| 2026-11-02 | Deadline 15/11; 2 thành viên; không thuyết trình; báo cáo LaTeX tiếng Anh ngắn gọn | Trả lời của sinh viên (Q1–Q4) |
| 2026-11-02 | Tách từ bằng VnCoreNLP RDRSegmenter; giữ 10 khía cạnh; gán nhãn bước 1 ở cấp âm tiết | Q7, Q8; so sánh trực tiếp với bài gốc |
| 2026-11-02 | **Thu gọn phạm vi (v2.2):** 4 kỹ thuật tiền xử lý (P1–P4), bỏ chuẩn hoá teencode và kỹ thuật chữ thường riêng; 3 biểu diễn, bỏ fastText; bỏ SVM và BiLSTM-CRF | Đề chỉ yêu cầu ≥3 tiền xử lý, ≥2 biểu diễn, ≥2 mô hình; giữ những gì pipeline thực sự cần |
| 2026-11-02 | Trình bày kết quả theo **2 hệ thống**: SYS-ML (CRF → LR) vs SYS-DL (PhoBERT → PhoBERT) | Mỗi bước cần một mô hình; so sánh ML vs DL đáp ứng "≥2 mô hình" và "so sánh mô hình" |
| 2026-11-02 | **Web demo Streamlit là bắt buộc**, chạy local trên trình duyệt, không dùng Colab, không cần link công khai | Quyết định của nhóm (Q9) |
| 2026-11-02 | Bỏ bằng chứng làm việc nhóm; bảng phân công ghi cả hai 100% với công việc chung | Quyết định của nhóm |
| 2026-11-03 | **Hạ tầng GPU: EzyCloudX Docker RTX 3080 10 GB** (thay cho GPU riêng); chỉ thuê ngày train PhoBERT | Vast.ai từ chối thẻ; EzyCloudX nhận chuyển khoản; 3080 rẻ hơn 3090 khoảng 40% và đủ VRAM cho PhoBERT-base với fp16 + dynamic padding (Q5) |
| 2026-11-03 | **Chốt phiên bản:** Python 3.10, torch 2.14.1+cu126, transformers 5.20.2 (thay 5.22.1); laptop dùng cùng phiên bản | Image GPU dùng Python 3.10; transformers ≥ 5.21 yêu cầu Python ≥ 3.11; đã chạy thử PhoBERT trên GPU thành công |
| 2026-11-03 | Môi trường GPU dựng bằng **venv riêng** qua `scripts/setup_gpu.sh`; `requirements.txt` không ghi torch | Môi trường gốc của image gây 3 lỗi liên tiếp (torch cũ, brotli/zstandard cũ, torchvision lệch) |
| 2026-11-03 | Tách từ P4 chạy trên laptop, tải kết quả lên GPU; demo chạy PhoBERT trên CPU laptop | Máy GPU không cần Java; demo chỉ chạy local |
| 2026-11-03 | **Cập nhật số liệu Q-3** theo script: 1.024 span cắt từ (thay ~1.141), Q-3a 836 biên, Q-3b 160 biên; Q-4 raw 1.024 < NFC 1.618 < NFD 28.838 | Số cũ không tái lập được với định nghĩa ký tự chữ/số nào (`isalnum` cho 1.021, đếm theo biên cho 1.173); mọi số trong báo cáo phải sinh từ script |
| 2026-11-03 | **Mở rộng lưới CRF:** c2 thêm {1; 2} (15 cấu hình) | Cấu hình tốt nhất của lưới 3×3 (c1 = 0,1; c2 = 0,5) nằm ở biên; c2 = 1 và 2 đều kém hơn trên dev, nên lựa chọn giữ nguyên |
| 2026-11-03 | **Mở rộng lưới LR:** C thêm {30; 100} (10 cấu hình) | C = 10 nằm ở biên lưới; C = 30 và 100 không tốt hơn trên dev nên giữ C = 10, không class weight. Đây không phải tối ưu rõ ràng bên trong lưới: macro-F1 gần như phẳng với C = 10–100 (chênh lệch cỡ nhiễu số) và C = 100 lại nằm ở biên mới, nên coi C ≥ 10 là vùng bằng phẳng. Số liệu: `reports/tables/dev_ml_e6_class_weight.csv` |
| 2026-11-10 | **Ghi nhận E1 thực tế:** RTX 5060 Ti local, Python 3.10.21, torch 2.14.1+cu130, 3 seed × 8 epoch | Giữ nguyên metadata `a9ff458-dirty`, liên kết source commit và digest bằng manifest; Phase 7 dự kiến cùng GPU; không dùng test |
