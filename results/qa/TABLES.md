# Kết quả thực nghiệm Extractive QA & Reader S6 (TV1)

Tệp này được tạo tự động bởi `python scripts/table.py` từ các file kết quả trong `results/qa/` và `results/rag/`.

## Bảng 1. Thống kê bộ dữ liệu `taidng/UIT-ViQuAD2.0` sau khi chia theo bài viết (seed=42, 0% rò rỉ)

| Tập dữ liệu | Số bài viết | Số đoạn văn | Tổng câu hỏi | Có đáp án (HasAns) | Không đáp án (NoAns) | % NoAns | Dài Context TB (từ) | Dài Đáp án TB (từ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (90% train gốc) | 124 | 3.588 | 24.932 | 16.875 | 8.057 | 32.32% | 179.8 | 10.1 |
| Validation (10% train gốc) | 14 | 513 | 3.522 | 2.363 | 1.159 | 32.91% | 186.6 | 9.2 |
| Test (Official Dev, độc lập) | 19 | 557 | 3.814 | 2.653 | 1.161 | 30.44% | 170.7 | 9.8 |

## Bảng 2. Kết quả tinh chỉnh siêu tham số & Ablation `xlm-roberta-base` (Validation & Test)

Tất cả các cấu hình dùng `doc_stride = 128` (trừ run tắt sliding window), batch hiệu dụng = 16, `cosine` schedule, `max_answer_length = 80`, `fp16`, chọn checkpoint theo **Val F1** tốt nhất qua mỗi epoch và chốt ngưỡng từ chối $\tau_{\text{null}}$ trên Validation (3.522 câu) trước khi đánh giá cố định trên Test (3.814 câu: 2.653 HasAns, 1.161 NoAns).

| Cấu hình | `lr` | Epochs (Best) | `max_len` | $\tau_{\text{null}}$ (Val) | Val EM | Val F1 | Test EM | Test F1 | Test HasAns EM / F1 | Test NoAns Acc (EM) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vòng 1: lr=2e-5, ep=4, len=384 | `2e-05` | 4 (4) | 384 | -0.6016 | 50.40 | 64.07 | 53.15 | 62.04 | 51.38 / 64.15 | 57.19 |
| Vòng 1: lr=3e-5, ep=4, len=384 | `3e-05` | 4 (4) | 384 | -1.5039 | 51.02 | 64.23 | 54.25 | 62.50 | 49.34 / 61.20 | 65.46 |
| Vòng 1: lr=5e-5, ep=4, len=384 (**Best Val F1**) | `5e-05` | 4 (4) | 384 | -0.8125 | **51.65** | **64.92** | **54.30** | **62.48** | 49.64 / 61.41 | 64.94 |
| Vòng 2: lr=5e-5, ep=4, len=512 | `5e-05` | 4 (4) | 512 | -0.2363 | 50.77 | 64.48 | 53.80 | 62.84 | 51.90 / 64.90 | 58.14 |
| Vòng 2: lr=5e-5, ep=4, len=384 (No SW) | `5e-05` | 4 (4) | 384 | -0.2656 | 48.61 | 62.39 | 53.49 | 63.14 | 53.15 / 67.02 | 54.26 |

## Bảng 3. Ảnh hưởng của tinh chỉnh ngưỡng từ chối $\tau_{\text{null}}$ trên tập Validation (n = 3.522)

| Cấu hình | Val F1 ($\tau=0$) | Val HasAns F1 ($\tau=0$) | Val NoAns Acc ($\tau=0$) | $\tau_{\text{null}}^*$ tối ưu | Val F1 ($\tau^*$) | Val HasAns F1 ($\tau^*$) | Val NoAns Acc ($\tau^*$) | $\Delta$ Val F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vòng 1: lr=2e-5, ep=4, len=384 | 63.24 | 70.90 | 47.63 | -0.6016 | 64.07 | 68.38 | 55.31 | +0.83 |
| Vòng 1: lr=3e-5, ep=4, len=384 | 62.14 | 72.26 | 41.50 | -1.5039 | 64.23 | 65.82 | 61.00 | +2.09 |
| Vòng 1: lr=5e-5, ep=4, len=384 | 64.49 | 69.80 | 53.67 | -0.8125 | 64.92 | 66.46 | 61.78 | +0.43 |
| Vòng 2: lr=5e-5, ep=4, len=512 | 64.22 | 69.18 | 54.10 | -0.2363 | 64.48 | 68.17 | 56.95 | +0.26 |
| Vòng 2: lr=5e-5, ep=4, len=384 (No SW) | 61.48 | 68.61 | 46.94 | -0.2656 | 62.39 | 67.60 | 51.77 | +0.91 |

### Bảng 3B. Diễn biến `eval_loss` và Val EM/F1 qua từng epoch (`run1_xlmr_lr5e-5_ep4_len384`)

| Epoch | Step | `eval_loss` | $\tau_{\text{null}}^*$ | Val EM | Val F1 | Val HasAns F1 | Val NoAns Acc |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1662 | 1.4189 | -0.3340 | 38.67 | 53.59 | 66.21 | 27.87 |
| 2 | 3324 | 1.2804 | +0.9297 | 44.21 | 58.81 | 70.48 | 35.03 |
| 3 | 4986 | 1.2229 | +0.6846 | 49.01 | 63.70 | 72.52 | 45.73 |
| 4 | 6648 | 1.3131 | -0.8125 | 51.65 | 64.92 | 66.46 | 61.78 |

## Bảng 4. Phân rã kết quả và lỗi trên tập Test (`run1_xlmr_lr5e-5_ep4_len384`, EM = 54.30, F1 = 62.48)

| Nhóm câu hỏi | Phân loại kết quả / lỗi | Số câu | Tỉ lệ trong nhóm (%) | Tỉ lệ toàn tập Test (%) |
|---|---|---:|---:|---:|
| HasAns (Có đáp án) | Đúng hoàn toàn (`EM = 1`) | 1,317 | 49.64% | 34.53% |
| HasAns (Có đáp án) | Đúng một phần / lệch biên (`0 < F1 < 1`) | 492 | 18.55% | 12.90% |
| HasAns (Có đáp án) | Trích xuất sai hoàn toàn (`F1 = 0, pred != ''`) | 80 | 3.02% | 2.10% |
| HasAns (Có đáp án) | Từ chối sai / bỏ sót đáp án (False Negative) | 764 | 28.80% | 20.03% |
| NoAns (Không đáp án) | Từ chối đúng (True Negative) | 754 | 64.94% | 19.77% |
| NoAns (Không đáp án) | Trả lời bừa câu không có đáp án (False Positive) | 407 | 35.06% | 10.67% |

## Bảng 5A. Hiệu năng theo loại câu hỏi trên tập Test (n = 3.814)

| Loại câu hỏi | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Khi nào / Thời gian | 287 | 7.52% | 63.07 | 67.54 |
| Cái gì / Sự vật | 1,112 | 29.16% | 53.42 | 64.23 |
| Ai / Con người | 305 | 8.00% | 59.34 | 63.47 |
| Khác | 917 | 24.04% | 56.49 | 63.16 |
| Bao nhiêu / Con số | 371 | 9.73% | 54.99 | 61.49 |
| Như thế nào / Cách thức | 349 | 9.15% | 45.85 | 58.42 |
| Ở đâu / Địa điểm | 207 | 5.43% | 54.11 | 58.20 |
| Tại sao / Nguyên nhân | 266 | 6.97% | 45.49 | 56.27 |

## Bảng 5B. Hiệu năng theo độ dài đáp án trên tập Test (n = 3.814)

| Nhóm độ dài đáp án | Số câu (n) | Tỉ lệ (%) | EM (%) | F1 (%) | Nhận xét |
|---|---:|---:|---:|---:|---|
| Ngắn (1–3 từ) | 964 | 25.28% | 52.49 | 59.12 | Thực thể/con số ngắn: EM khá cao, nhưng dễ bị từ chối nhầm nếu lệch cách diễn đạt |
| Trung bình (4–10 từ) | 951 | 24.93% | 49.74 | 63.42 | Cụm từ vừa phải: F1 cao nhất trong nhóm HasAns |
| Dài (>10 từ) | 738 | 19.35% | 45.80 | 61.79 | Mệnh đề/giải thích dài: dễ lệch biên (F1 cao hơn EM ~16 điểm) |
| NoAns (0 từ) | 1,161 | 30.44% | 64.94 | 64.94 | Câu không có đáp án: đo độ chính xác từ chối (EM = F1) |

## Bảng 6. Kết quả dùng XLM-R làm Extractive Reader trong RAG (Cấu hình S6, 124 câu hỏi)

Mô hình `run1_xlmr_lr5e-5_ep4_len384` ($\tau_{\text{null}} = -0.8125$) đọc độc lập từng chunk trong top-3, chọn span có `null_score_diff` nhỏ nhất (tự tin có đáp án nhất) rồi áp ngưỡng từ chối.

| Cấu hình Reader + Retriever | Overall Token-F1 | In-corpus Token-F1 (n=92) | Hit Token-F1 | Miss Token-F1 | Từ chối sai trên câu có đáp án | Từ chối đúng trên câu ngoài kho (n=32) |
|---|---:|---:|---:|---:|---:|---:|
| S6 – Dense (`e5-base`, top-3) | **35.32** | 16.09 | 18.25 (n=80) | 1.71 (n=12) | 61.96% | **90.62%** |
| S6_bm25 – BM25 (`pyvi`, top-3) | **36.61** | 16.74 | 18.33 (n=84) | 0.00 (n=8) | 60.87% | **93.75%** |

### Bảng 6B. Phân tích S6 theo loại câu hỏi trên bộ test RAG (124 câu)

| Loại câu hỏi | Số câu (n) | S6 (Dense top-3) Token-F1 | S6 (Dense) Tỉ lệ từ chối | S6 (BM25 top-3) Token-F1 | S6 (BM25) Tỉ lệ từ chối |
|---|---:|---:|---:|---:|---:|
| `fact` (Tra cứu sự kiện) | 22 | 26.03 | 59.09% | 34.68 | 50.00% |
| `number` (Con số / Thời hạn) | 29 | 14.45 | 58.62% | 11.07 | 65.52% |
| `condition` (Điều kiện) | 24 | 18.51 | 58.33% | 16.94 | 54.17% |
| `multi` (Ghép nhiều Điều) | 17 | 2.60 | 76.47% | 2.90 | 76.47% |
| `out_of_corpus` (Ngoài kho) | 32 | 90.62 | 90.62% | 93.75 | 93.75% |

## Phụ lục: Mã LaTeX chuẩn ACL (`booktabs`) cho Báo cáo Overleaf

```latex
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
\textbf{Cấu hình XLM-R} & $\tau_{\text{null}}$ & \textbf{Val F1} & \textbf{Test EM} & \textbf{Test F1} & \textbf{HasAns F1} & \textbf{NoAns EM} \\
\midrule
lr=2e-5, ep=4, L=384 & -0.60 & 64.07 & 53.15 & 62.04 & 64.15 & 57.19 \\
lr=3e-5, ep=4, L=384 & -1.50 & 64.23 & 54.25 & 62.50 & 61.20 & 65.46 \\
\textbf{lr=5e-5, ep=4, L=384} & -0.81 & \textbf{64.92} & \textbf{54.30} & \textbf{62.48} & 61.41 & 64.94 \\
lr=5e-5, ep=4, L=512 & -0.24 & 64.48 & 53.80 & 62.84 & 64.90 & 58.14 \\
lr=5e-5, ep=4, L=384 (No SW) & -0.27 & 62.39 & 53.49 & 63.14 & 67.02 & 54.26 \\
\bottomrule
\end{tabular}
\caption{Kết quả tinh chỉnh siêu tham số và ablation của XLM-RoBERTa-base trên UIT-ViQuAD 2.0 (Val $n=3{,}522$; Test $n=3{,}814$).}
\label{tab:qa-results}
\end{table}
```
