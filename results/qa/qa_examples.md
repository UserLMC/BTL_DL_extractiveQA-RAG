# Ví dụ Phân tích lỗi Extractive QA (`run1_xlmr_lr5e-5_ep4_len384`, $\tau_{\text{null}} = -0.8125$)

Các ví dụ được trích trực tiếp từ [error_examples.json](error_examples.json) trên tập Test chính thức của `taidng/UIT-ViQuAD2.0` ($n = 3{,}814$, 19 bài viết độc lập).

## 1. Ba ví dụ dự đoán ĐÚNG tiêu biểu

### Đúng 1 – HasAns khớp hoàn toàn (đáp án ngắn, độ tự tin rất cao)
- **ID:** `0001-0006-0002` | **Loại câu:** Cái gì / Sự vật | **EM:** 100.0 | **F1:** 100.0 | **null_score_diff:** `-6.4121`
- **Câu hỏi:** Công trình nào nằm trên đỉnh Montmartre?
- **Đáp án chuẩn:** nhà thờ Saint-Pierre
- **Dự đoán XLM-R:** nhà thờ Saint-Pierre
- **Ngữ cảnh:** Tại trung tâm của bồn Paris, trên một vùng trầm tích bằng phẳng rộng lớn, Paris nằm hai bên bờ sông Seine. Hai đảo của sông tạo nên trung tâm lịch sử của thành phố: Île de la Cité ở phía tây và Île Saint-Louis ở phía đông. Từ tâm này, thành phố trải rộng ra xung quanh, nhưng phần diện tích Paris ở phía bắc - tức hữu ngạn sông Seine - rộng hơn bên tả ngạn phía nam rõ rệt. Cả hai bên sông Seine, một số vùng đất tạo bởi đá thạch cao nhô lên thành những quả đồi nhỏ. Ở hữu ngạn: đồi Montmartre có độ cao là 131 mét, đỉnh là vị trí nhà thờ Saint-Pierre; Belleville cao 128,5 m tại phố Télégraphe; Ménilmontant 108 m; công viên Buttes-Chaumont 103 m; Passy 71 m. Bên tả ngạn: Montparnasse cao 66 m; Butte aux Cailles 63 m; đồi Sainte-Geneviève 61 m.

### Đúng 2 – HasAns khớp hoàn toàn (đáp án giải thích dài 28 từ)
- **ID:** `0001-0003-0003` | **Loại câu:** Cái gì / Sự vật | **EM:** 100.0 | **F1:** 100.0 | **null_score_diff:** `-4.3516`
- **Câu hỏi:** Tên gọi The City of Lights bắt nguồn từ sự việc gì?
- **Đáp án chuẩn:** cuối thế kỷ 17, trung tướng cảnh sát đầu tiên của Paris Gabriel Nicolas de La Reynie ra lệnh thắp sáng những khu vực công cộng nhiều tệ nạn của thành phố
- **Dự đoán XLM-R:** cuối thế kỷ 17, trung tướng cảnh sát đầu tiên của Paris Gabriel Nicolas de La Reynie ra lệnh thắp sáng những khu vực công cộng nhiều tệ nạn của thành phố
- **Ngữ cảnh:** Paris nổi tiếng với tên gọi "Kinh đô ánh sáng", vốn từ trong tiếng Pháp là "Ville lumière", dịch chính xác là Thành phố ánh sáng, cũng giống trong tiếng Anh: The City of Lights. Tên gọi này được bắt đầu từ nghĩa đen của nó: cuối thế kỷ 17, trung tướng cảnh sát đầu tiên của Paris Gabriel Nicolas de La Reynie ra lệnh thắp sáng những khu vực công cộng nhiều tệ nạn của thành phố. Nhưng bởi Paris nổi tiếng với vị trí trung tâm văn hóa, tri thức của cả thế giới, nên tên gọi này thường được hiểu theo nghĩa bóng.
- **Nhận xét:** Nhờ mở rộng `max_answer_length = 80` subword token và hội tụ đủ 4 epoch, mô hình trích trọn vẹn mệnh đề dài mà không bị cắt cụt biên.

### Đúng 3 – NoAns từ chối đúng (câu đánh lạc hướng tráo đối tượng)
- **ID:** `0001-0002-0003` | **Loại câu:** Cái gì / Sự vật | **EM:** 100.0 | **F1:** 100.0 | **null_score_diff:** `+5.0693`
- **Câu hỏi:** Điều gì đã nói lên New York là thành phố lý tưởng để khách du lịch?
- **Đáp án chuẩn:** *(Không có đáp án)*
- **Dự đoán XLM-R:** *(Từ chối / Rỗng)*
- **Ngữ cảnh:** Nổi tiếng với tên gọi Kinh đô ánh sáng, Paris là một trung tâm văn hóa lớn của thế giới và cũng là một trong những thành phố du lịch thu hút nhất. Sự nhộn nhịp, các công trình kiến trúc và không khí nghệ sĩ đã giúp Paris mỗi năm có đến 30 triệu khách nước ngoài. Thành phố còn được xem như kinh đô của thời trang cao cấp với nhiều khu phố xa xỉ cùng các trung tâm thương mại lớn. Là nơi đặt trụ sở chính của các tổ chức quốc tế như OECD, UNESCO... cộng với những hoạt động đa dạng về tài chính, kinh doanh, chính trị và du lịch đã khiến Paris trở thành một trong những trung tâm trung chuyển lớn nhất trên thế giới và được coi như một trong bốn "thành phố toàn cầu" cùng với New York, Luân Đôn và Tokyo.
- **Nhận xét:** Mặc dù thực thể "New York" có xuất hiện cuối đoạn, mô hình nhận ra thông tin du lịch chỉ nói về Paris chứ không phải New York nên từ chối với độ tự tin cao (`+5.0693`).

---

## 2. Ba ví dụ dự đoán SAI điển hình

### Sai 1 – NoAns bị trả lời bừa (False Positive — bẫy trái nghĩa "trên" vs "dưới")
- **ID:** `0001-0006-0007` | **Loại câu:** Cái gì / Sự vật | **EM:** 0.0 | **F1:** 0.0 | **null_score_diff:** `-6.7383`
- **Câu hỏi:** Công trình nào nằm **dưới** đỉnh Montmartre?
- **Đáp án chuẩn:** *(Không có đáp án)*
- **Dự đoán XLM-R:** nhà thờ Saint-Pierre
- **Ngữ cảnh:** *(Cùng đoạn văn với Đúng 1: "...đồi Montmartre có độ cao là 131 mét, đỉnh là vị trí nhà thờ Saint-Pierre...")*
- **Nhận xét:** Đây là cặp đối kháng trực tiếp của *Đúng 1*: câu hỏi chỉ đổi duy nhất một giới từ `"trên"` thành `"dưới"`, khiến mô hình vẫn bị cuốn theo khớp từ khóa mạnh (`Montmartre`, `đỉnh`, `công trình`) và trả lời bừa với `null_score_diff = -6.7383`.

### Sai 2 – HasAns bị từ chối sai (False Negative — do dùng tên gọi gián tiếp & ngưỡng âm)
- **ID:** `0001-0001-0005` | **Loại câu:** Cái gì / Sự vật | **EM:** 0.0 | **F1:** 0.0 | **null_score_diff:** `-0.7207`
- **Câu hỏi:** Kinh đô ánh sáng nổi tiếng về lĩnh vực gì?
- **Đáp án chuẩn:** nghệ thuật và giải trí *(hoặc: trung tâm văn hóa của thế giới, thủ đô của nghệ thuật và giải trí)*
- **Span thô XLM-R trích được:** `nghệ thuật và giải trí` *(khớp 100% đáp án chuẩn!)*
- **Dự đoán cuối cùng sau ngưỡng $\tau = -0.8125$:** *(Từ chối / Rỗng)*
- **Ngữ cảnh:** Paris nằm ở điểm gặp nhau của các hành trình thương mại đường bộ và đường sông, và là trung tâm của một vùng nông nghiệp giàu có. Vào thế kỷ 10, Paris đã là một trong những thành phố chính của Pháp cùng các cung điện hoàng gia, các tu viện và nhà thờ. Từ thế kỷ 12, Paris trở thành một trong những trung tâm của châu Âu về giáo dục và nghệ thuật. Thế kỷ 14, Paris là thành phố quan trọng bậc nhất của Cơ Đốc giáo và trong các thế kỷ 16, 17, đây là nơi diễn ra Cách mạng Pháp cùng nhiều sự kiện lịch sử quan trọng của Pháp và châu Âu. Đến thế kỷ 19 và 20, thành phố trở thành một trong những trung tâm văn hóa của thế giới, thủ đô của nghệ thuật và giải trí.
- **Nhận xét:** Đoạn văn chỉ nhắc tới `"Paris"` mà không chứa cụm `"Kinh đô ánh sáng"`, làm giảm độ tự tin của mô hình (`null_score_diff = -0.7207 > -0.8125`). Dù trích đúng hoàn toàn span gốc, câu vẫn bị loại bởi ngưỡng từ chối — minh họa trực tiếp cho đánh đổi giữa giảm False Positive và tăng False Negative.

### Sai 3 – HasAns cắt lệch biên đáp án (Partial Match — thừa giới từ biên)
- **ID:** `0001-0001-0006` | **Loại câu:** Khi nào / Thời gian | **EM:** 0.0 | **F1:** 85.71 | **null_score_diff:** `-1.8574`
- **Câu hỏi:** Paris là một thành phố quan trọng của nước Pháp bắt đầu từ thời gian nào?
- **Đáp án chuẩn:** thế kỷ 10
- **Dự đoán XLM-R:** Vào thế kỷ 10
- **Ngữ cảnh:** *(Cùng đoạn văn với Sai 2: "...Vào thế kỷ 10, Paris đã là một trong những thành phố chính của Pháp...")*
- **Nhận xét:** Lỗi điển hình của nhóm `HasAns_Partial` (18.55% câu HasAns): mô hình xác định đúng hoàn toàn thông tin nhưng lấy dư giới từ `"Vào"` ở biên trái nên bị `EM = 0` dù `F1 = 85.71%`.
