# Nội dung Slide phần TV2 – Kho quy chế & Truy hồi RAG

> **Phân bổ trong khung chung (12–14 slide / 10–12 phút):** TV2 dùng **4 slide** (~3–3,5 phút).
> Chữ trên slide giữ ngắn gọn (ý chính + số liệu + hình), phần giải thích chi tiết nằm ở mục *Gợi ý lời nói*.

---

## Slide 1 (TV2): Kiến trúc hệ thống RAG & Xây dựng kho quy chế (~50 giây)

- **Hình chính (chiếm ~60% diện tích slide):** chèn `results/figures/rag_architecture.png`
- **Các ý chính (cột/dải tóm tắt ngắn):**
  - **Kho 6 văn bản quy chế ĐHQGHN & ĐHCN** (~43.000 từ): 4 PDF lớp chữ + 2 bản scan (81 trang) — có tài liệu gây nhiễu.
  - **Xử lý sạch:** EasyOCR + bảng sửa lỗi thống kê (`ocr_fixes.tsv`, lỗi `đ→d`) + chép tay phụ lục nhiều cột (`vnu_32`).
  - **Chia đoạn theo Điều:** **224 chunk** (TB 210 từ; Điều >300 từ cắt gối 50 từ, giữ tiêu đề Điều + metadata).
  - **Bộ test 124 câu:** 92 trong kho (4 loại) + 32 ngoài kho; gán **đoạn trích nguyên văn** (phủ ≥50% = đúng) → dùng chung cho mọi cách chia đoạn.

**Gợi ý lời nói:**
> *"Từ bài toán Extractive QA, nhóm mở rộng sang hệ thống RAG trên kho quy chế thực tế gồm 6 văn bản của ĐHQGHN và Trường ĐH Công nghệ. Với 2 văn bản scan 81 trang, chúng em dùng EasyOCR kết hợp bảng sửa lỗi lập bằng thống kê để lọc lỗi `đ/d`, và chép tay bảng phụ lục phức tạp. Thay vì cắt cố định ngay từ đầu, chúng em chia theo cấu trúc Điều để mỗi chunk giữ trọn một quy định, thu được 224 chunk. Đặc biệt, bộ 124 câu test không gắn cứng mã chunk mà gắn đoạn trích nguyên văn, nhờ đó so sánh công bằng được giữa các cách chia đoạn khác nhau."*

---

## Slide 2 (TV2): So sánh Retriever — BM25 vs Dense (~50 giây)

- **Bên trái — Bảng kết quả (92 câu có đáp án, chia theo Điều):**

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| **BM25 (tách từ `pyvi`)** | **0,699** | **0,868** | **0,917** | **0,967** | **0,851** |
| Dense `multilingual-e5-base` | 0,678 | 0,819 | 0,846 | 0,933 | 0,818 |
| Dense `bkai` (PhoBERT, 256 tok) | 0,598 | 0,712 | 0,808 | 0,889 | 0,720 |

- **Bên phải — Biểu đồ:** chèn `results/figures/recall_at_k.png`
- **Thông điệp chốt (1 dòng nổi bật dưới slide):**
  - Recall tăng mạnh từ $k=1 \to 3$ (**+0,17** với BM25) nhưng chỉ thêm **+0,05** khi lên $k=5$ → chọn **top-3** làm cấu hình chính đưa vào LLM (kiểm chứng $k=5$ ở S4).

**Gợi ý lời nói:**
> *"Trên 92 câu có đáp án, BM25 tách từ bằng pyvi đạt cao nhất trên mọi chỉ số (Recall@3 0,868, MRR 0,851), e5-base theo rất sát (MRR 0,818), còn bkai kém rõ một phần do giới hạn 256 token. Nhìn biểu đồ Recall@k, đường cong dốc mạnh từ k=1 lên k=3 rồi phẳng dần sau k=3, nên chúng em chốt top-3 làm ngữ cảnh chính đưa cho LLM ở phần sau."*

---

## Slide 3 (TV2): Ablation & Vì sao BM25 / Dense mạnh ở văn bản khác nhau (~50 giây)

- **Cột trái — Ablation chia đoạn & tách token (MRR@10):**
  - Chia theo **Điều** vượt cửa sổ cố định rõ nhất ở `e5-base` (**0,818** vs 0,749 ở 300 từ & 0,710 ở 150 từ — cửa sổ nhỏ cắt rời tiêu đề Điều).
  - Tách từ `pyvi` tốt hơn tách âm tiết ở BM25 (**0,851** vs **0,814**).
  - BM25 ít nhạy với $k_1, b$ (MRR ổn định **0,83–0,86** trên toàn lưới).

- **Cột phải — Tỉ lệ trúng ở hạng 1 theo văn bản:**

| Văn bản | $n$ | BM25 | e5-base |
|---|---:|---:|---:|
| Quy chế đào tạo | 40 | **0,85** | 0,70 |
| Học bổng | 11 | **0,91** | 0,73 |
| Công tác sinh viên | 17 | 0,71 | **0,88** |
| Khen thưởng | 7 | 0,57 | **0,86** |

- **Giải thích:** CTSV & Khen thưởng lặp từ khoá chung khắp kho (*"rèn luyện"* 51/224 chunk, *"khen thưởng"* 42) → **IDF thấp**, BM25 khó phân biệt; ngược lại Quy chế đào tạo nhiều từ khoá hiếm (*"tin học cơ sở"* chỉ 1 chunk) → BM25 bắt trúng ngay.

**Gợi ý lời nói:**
> *"Ablation xác nhận hai quyết định thiết kế: chia theo Điều giúp e5-base tăng gần 7 điểm MRR so với cửa sổ 300 từ, và tách từ tiếng Việt cải thiện rõ BM25. Một phát hiện thú vị khi tách theo văn bản: BM25 áp đảo ở Quy chế đào tạo và Học bổng nhờ bắt trúng từ khóa hiếm, nhưng e5-base lại thắng rõ ở Quy chế CTSV và Khen thưởng — nơi các từ như 'rèn luyện', 'khen thưởng' xuất hiện dày đặc khiến trọng số IDF giảm mạnh."*

---

## Slide 4 (TV2): Phân tích 27 câu lỗi truy hồi & Kiểm soát chất lượng kho (~45 giây)

- **Phân loại 27 câu chưa đủ evidence trong top-3 (BM25 hoặc e5-base):**
  - **(E) Cần ghép nhiều Điều:** **12/27 câu** — khó nhất khi Điều thứ 2 nằm ở văn bản khác hoặc tham chiếu chéo.
  - **(C) Dense bỏ sót từ khoá/con số hiếm:** **7 câu** (chỉ dense sai).
  - **(A) Từ khoá quá phổ biến (IDF thấp):** **3 câu** (chỉ BM25 sai).
  - **(B) Lệch cách diễn đạt** (*"lớp tiếng Anh"* vs *"lớp học phần ngoại ngữ"*): **3 câu**.
  - **(D) Tiêu đề Điều không khớp chủ đề** (giới hạn 18 tín chỉ nằm ở Điều *"Rút bớt học phần"*): **2 câu**.
- **Hai bài học rút ra:**
  1. Lỗi nhóm **(A)** và **(C)** hầu như tách biệt → gợi ý rõ ràng cho hướng **Hybrid Retrieval** (BM25 + Dense) ở công việc tương lai.
  2. Bước kiểm tra tự động `gold.py` đã phát hiện sớm lỗi mất phụ lục `uet_dc2025` (nằm sau chữ ký) ảnh hưởng 4 câu hỏi và làm lệch ablation chia đoạn.

**Gợi ý lời nói:**
> *"Khi đọc tay toàn bộ 27 câu mà BM25 hoặc e5-base trượt ở top-3, nguyên nhân lớn nhất là câu hỏi cần ghép nhiều Điều (12 câu). Đáng chú ý, BM25 và dense sai ở những nhóm câu hoàn toàn khác nhau — dense bỏ sót mã/con số hiếm còn BM25 thua ở từ khóa quá phổ biến — cho thấy kết hợp hybrid retrieval là bước cải tiến tự nhiên nhất. Cuối cùng, việc tự động kiểm tra mọi đoạn trích vàng giúp chúng em phát hiện sớm lỗi bỏ sót phụ lục của văn bản sửa đổi 2025 trước khi chốt toàn bộ thí nghiệm."*

---

## Tóm tắt nhanh ôn vấn đáp cho TV2 (30% điểm — có thể bị hỏi chéo)

1. **Công thức BM25 & ý nghĩa $k_1, b$:**
   - $\text{score}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d)(k_1 + 1)}{f(t, d) + k_1 (1 - b + b \cdot |d|/\text{avgdl})}$.
   - $k_1$ (mặc định 1,5) kiểm soát tốc độ **bão hòa tần suất từ (TF saturation)** — từ xuất hiện quá nhiều lần trong 1 đoạn không làm tăng điểm tuyến tính mãi.
   - $b$ (mặc định 0,75) kiểm soát mức **chuẩn hóa theo độ dài văn bản** ($b=0$ bỏ chuẩn hóa độ dài, $b=1$ phạt mạnh văn bản dài).
2. **Bi-encoder khác Cross-encoder thế nào?**
   - *Bi-encoder* (`e5-base`, `bkai`) mã hóa câu hỏi và chunk **độc lập** thành vector → lập chỉ mục FAISS trước, truy hồi cực nhanh; nhược điểm là không có cross-attention giữa từng token của câu hỏi và đoạn văn.
   - *Cross-encoder* (reranker) ghép `[CLS] Q [SEP] D [SEP]` qua Transformer → chính xác hơn nhưng không index trước được, chỉ dùng để xếp hạng lại top-$k$.
3. **Vì sao chuẩn hóa vector L2 trước khi dùng `FAISS IndexFlatIP`?**
   - Khi $\|u\|_2 = \|v\|_2 = 1$, tích vô hướng $u \cdot v = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = \cos(u, v)$. Dùng `IndexFlatIP` trên vector đã chuẩn hóa L2 cho ra tìm kiếm **cosine similarity chính xác**.
4. **Recall@$k$ khác MRR@10 thế nào?**
   - *Recall@$k$* đo tỉ lệ bằng chứng (evidence) cần thiết xuất hiện trong top-$k$ (không phân biệt hạng 1 hay hạng $k$; với câu cần 2 evidence mà lấy được 1 thì tính 0,5).
   - *MRR@10* (Mean Reciprocal Rank) tính $1/\text{rank}$ của chunk đúng **đầu tiên** (trong top-10), thưởng mạnh cho việc đưa chunk đúng lên hạng 1.
5. **Vì sao chia theo Điều tốt hơn cửa sổ cố định?**
   - Mỗi Điều trong văn bản quy chế thường khép kín một quy định và mang tiêu đề chủ đề rõ ràng; giữ tiêu đề Điều ở đầu mọi phần cắt của Điều dài giúp cả BM25 lẫn dense không bị mất ngữ cảnh chủ đề.
6. **Ôn chéo ngắn phần TV1 & TV3:**
   - *TV1:* `doc_stride=128` tránh cắt đứt đáp án ở rìa cửa sổ 384 token; câu NoAns gán nhãn về `CLS` (`<s>`), suy luận so `null_score_diff` với ngưỡng $\tau_{\text{null}} = -0{,}8125$ quét trên Validation.
   - *TV3:* 4-bit NF4 giảm VRAM để Qwen2.5-7B chạy trên T4; greedy decoding (`do_sample=False`) giúp tái lập kết quả; S3 (oracle) vẫn ảo giác 6/60 vì 5 câu là câu **ngoài kho** (ngữ cảnh rỗng, LLM tự bịa kèm trích dẫn giả `[1]`).
