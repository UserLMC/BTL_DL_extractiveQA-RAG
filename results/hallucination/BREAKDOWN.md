# Phân tích ảo giác theo loại câu hỏi và chất lượng truy hồi

124 câu hỏi; câu trả lời từ `results/rag/generations.jsonl`, `results/rag/s6_bm25_k3.jsonl`, `results/rag/s6_dense_k3.jsonl` (mô hình: Qwen/Qwen2.5-7B-Instruct, xlmr_run2_lr5e5_ep3_len384).

_Chưa có nhãn thủ công: chỉ có bảng chấm tự động._

## Bảng D. Chấm tự động theo hit/miss (câu có đáp án, mọi cấu hình có ngữ cảnh)

| Cấu hình | Nhóm | n | token-F1 | Chứa đáp án | Từ chối sai |
|---|---|---|---|---|---|
| S1 | hit | 84 | 53.7 | 13.1% (11/84) | 0.0% (0/84) |
| S1 | miss | 8 | 15.9 | 0.0% (0/8) | 37.5% (3/8) |
| S2 | hit | 80 | 52.6 | 11.2% (9/80) | 2.5% (2/80) |
| S2 | miss | 12 | 6.3 | 0.0% (0/12) | 66.7% (8/12) |
| S3 | hit | 92 | 56.2 | 13.0% (12/92) | 0.0% (0/92) |
| S4 | hit | 82 | 51.2 | 13.4% (11/82) | 4.9% (4/82) |
| S4 | miss | 10 | 5.5 | 0.0% (0/10) | 80.0% (8/10) |
| S5 | hit | 80 | 53.6 | 12.5% (10/80) | 0.0% (0/80) |
| S5 | miss | 12 | 27.0 | 0.0% (0/12) | 0.0% (0/12) |
| S6 | hit | 80 | 23.4 | 2.5% (2/80) | 43.8% (35/80) |
| S6 | miss | 12 | 0.4 | 0.0% (0/12) | 91.7% (11/12) |
| S6_bm25 | hit | 84 | 22.0 | 2.4% (2/84) | 45.2% (38/84) |
| S6_bm25 | miss | 8 | 0.0 | 0.0% (0/8) | 100.0% (8/8) |
