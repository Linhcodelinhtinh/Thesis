# Nhận xét bản nháp khóa luận: Nâng cao khả năng xử lý tác vụ chuỗi dài cho mô hình VLA trong điều khiển robot

**Đánh giá chung:** bản nháp có khung thực nghiệm khá bài bản: bốn cấu hình đối chứng (B0, F0, F1, F1-off), so sánh ghép cặp theo trạng thái khởi tạo, đối chứng dừng ngẫu nhiên, phép can thiệp xóa bộ nhớ, và kiểm tra việc giữ kỹ năng gốc. Số liệu giữa các bảng khớp nhau khi tính lại. Vấn đề chính là kết quả không đỡ được tên đề tài và giọng văn kết luận. Việc đưa bộ nhớ vào lời nhắc không cải thiện, thậm chí làm kém đi; kết quả dương duy nhất đến từ một quy tắc dừng bên ngoài, trên một mô hình, chủ yếu ở tác vụ một chu kỳ. Mục 4.7 và Chương 5 lại dùng các cụm như "giải quyết triệt để", "vững chắc", "tiên phong", và có chỗ mâu thuẫn với chính bảng số liệu.

## Việc cần ưu tiên trong 5 ngày

1. **Viết lại Mục 4.7 và Chương 5 cho khớp số liệu,** và sửa các chỗ tự mâu thuẫn (liệt kê ở phần Kết luận bên dưới).
2. **Thêm ba đối chứng còn thiếu:** mô hình gốc B0 trên T1 và T3; bộ nhớ lý tưởng (đưa số chu kỳ thật vào lời nhắc); và cơ chế dừng áp trên F0.
3. **Nói rõ ảnh hưởng của lỗi tái lập môi trường** (chai bị đổ sau 20 bước khởi động) tới độ tin cậy của mọi kết quả, và đặt kết quả cạnh số đã công bố của LIBERO-Mem.
4. **Làm rõ nguồn của số chu kỳ mục tiêu N** mà quy tắc dừng sử dụng, và tách phần khung tổng quát với phần thực sự đã cài đặt.
5. **Viết lại tóm tắt:** thêm khoảng trống nghiên cứu, số liệu chính và kết quả âm.
6. **Dọn trình bày:** từ tiếng Anh xen lẫn ở Chương 4, lỗi chính tả, số trang mục lục lệch, lỗi trong chứng minh ở Phụ lục A.4.

## Phần 1. Tính mới và đóng góp

### Phát biểu bài toán

- **Mục 3.1 mang tên "Phát biểu bài toán" nhưng nội dung là quy trình của phương pháp** (cập nhật bộ nhớ, chiếu thành văn bản, sinh hành động). Chưa có phát biểu về mục tiêu cần tối ưu và tiêu chí thành công; tiêu chí này chỉ xuất hiện ở Mục 4.1.
- **Phần hình thức hóa theo POMDP nằm ở Mục 2.2,** tức trong chương cơ sở lý thuyết.
- **Ba câu hỏi nghiên cứu rõ ràng,** nhưng mỗi câu gộp hai ý.

### Tính mới và đóng góp

- **Khung bộ nhớ ở Chương 3 rộng hơn phần đã làm.** Chương 3 mô tả thực thể, quan hệ, che khuất, năm trạng thái nhận thức; thực nghiệm chỉ cài bộ đếm chu kỳ cho hai tác vụ T1 và T3 trong mười tác vụ.
- **Các tính chất hình thức là kết quả hiển nhiên.** Mệnh đề 1 (không nhìn trước) đúng với mọi hàm chỉ dùng dữ liệu quá khứ; bất biến của máy trạng thái là phép đếm. Câu "chứng minh hai tính chất hình thức" ở tóm tắt nên hạ giọng.
- **Mệnh đề 2 và các cận ở phụ lục không được nối với thực nghiệm.** Nên thay các xác suất đo được (ví dụ 16 trên 40 lượt hoàn thành, 16 trên 16 lượt bị thừa chu kỳ) vào công thức.
- **Phụ lục A.4 có lỗi lập luận:** cận dưới dạng tích ba xác suất cần giả thiết độc lập; bất đẳng thức Fréchet không cho dạng tích.
- **Kết quả dương duy nhất không cần đến phần huấn luyện với bộ nhớ.** Quy tắc dừng hoạt động bên ngoài mô hình và chủ yếu nhờ tín hiệu cảm nhận bản thể; nó chưa được thử trên F0. -> stupid shitty observation F0 overshoot thấp hơn thì cơ chế dừng trên F0 cũng sẽ cho kết quả kém hơn thats kinda obvious.

### Thực nghiệm đã đủ kết quả chưa

- **Đưa bộ nhớ vào lời nhắc không giúp.** Trên SmolVLA, F1 đạt 0 trên 40 so với 4 trên 40 của F0, khoảng tin cậy của chênh lệch không chứa 0. Trên X-VLA, cả hai đạt 0 trên 40.
- **Mọi tỷ lệ thành công đều sát sàn,** nên các so sánh giữa cấu hình có rất ít thông tin.
- **Thiếu B0 trên LIBERO-Mem.** Không biết mô hình gốc đạt bao nhiêu trên T1 và T3, cũng không có số đã công bố để đối chiếu. => B0 trên T1 và T3 hiển nhiên bằng 0 do distribution shift, không cần chứng minh.
- **Thiếu đối chứng bộ nhớ lý tưởng.** Chưa tách được hai nguyên nhân: bộ ghi phát hiện kém, hay mô hình không dùng được thông tin dạng văn bản. => đã có abalation study breakdown chi tiết phần này mà. và bộ ghi cũng đang phát hiện khá tốt, thông tin văn bản ở F1 cho thấy sub task completence rate cao hơn F0. vấn đề là chưa tối ưu được fine motot movement theo môi trường bài toán, i guess?
- **Bộ ghi thị giác chỉ phát hiện 20% số mốc** trên quỹ đạo do mô hình sinh ra (Bảng 4.6), so với 49–65% trên dữ liệu mẫu. Đây là thành phần mang tên "bộ nhớ sự kiện có bằng chứng". => stupid obsservation bot or outdated, where does it lie
- **Cơ chế dừng: 9 trên 40, gồm 8 lượt T1 và 1 lượt T3.** Với tác vụ ba chu kỳ, tức phần "chuỗi dài" đúng nghĩa, gần như chưa có cải thiện.
- **Lợi thế so với dừng ngẫu nhiên chưa được kiểm định.** Các điều kiện ngẫu nhiên đạt 1–5 trên 40; chưa có phép so sánh thống kê giữa 9 và 5. Các giá trị p ở Bảng 4.7 là so với không dừng (0 trên 40).
- **Con số "28 lượt mô phỏng" ở Mục 4.4 không rõ cách tính** (hai kiểu ngẫu nhiên nhân ba lần rút, cộng ba mốc cố định, trên 40 trạng thái).
- **Phép can thiệp xóa bộ nhớ chỉ có ba ca,** và việc xóa cũng làm đổi độ dài lời nhắc; bản nháp đã ghi nhận.
- **Kết luận về suy giảm kỹ năng dựa trên một lần huấn luyện.** Chênh lệch 18 điểm giữa F0 và F1-off trên SmolVLA (9 trên 50 lượt) chưa có kiểm định ghép cặp và có thể do khác biệt giữa hai lần huấn luyện.

### Quy trình thực nghiệm

Phần đúng: bốn cấu hình tách được tác động của tinh chỉnh và của lời nhắc; ghép cặp theo trạng thái và seed; chạy lại vòng kín thật để kiểm chứng phép mô phỏng dừng; có tập 12 trạng thái riêng cho quy tắc dừng; ghi rõ đây là giao thức riêng, không phải điểm benchmark.

- **Môi trường chưa tái lập đúng.** Mục 4.1 cho thấy sau 20 bước khởi động, chai nghiêng 107° trong khi dữ liệu gốc chai đứng thẳng. Nguyên nhân chưa rõ. Điều này có thể ảnh hưởng tới mọi tỷ lệ thành công và cần được nêu như một giới hạn chính, không chỉ là lý do chọn tác vụ.
=>chưa tái lập được là do tác giả, tôi chưa mention sao?
- **Hai mô hình có ngân sách thích ứng rất khác nhau** (645 nghìn so với 11,87 triệu tham số), và Mục 3.4 mô tả cùng một cấu hình LoRA cho cả hai. Cần nói rõ X-VLA được tinh chỉnh thế nào.
=> its about lora and stuff mate
- **Các ngưỡng hình học được đặt tay** (0,30; 0,15; 0,40; 0,055 m; 0,08 m…). Cần nói chúng được chọn trên dữ liệu nào.
- **Chi phí thời gian tăng gấp năm** (trung vị 213 giây lên 1.066 giây mỗi lượt) khi chạy bộ nhớ, trái với động lực "gọn nhẹ" ở Chương 1. gọn nhẹ là nói về mô hình, bộ nhớ latency cao là 1 điểm yếu thì đúng. 
- **Mô tả tập 12 trạng thái không nhất quán:** Mục 4.4 viết là chưa dùng để chọn cấu hình, Mục 4.7 gọi là "nhóm phát triển 12 trạng thái seen". take care of this

### Ý nghĩa bài toán

Bài toán có ý nghĩa: khi quan sát giống nhau nhưng tiến độ khác nhau, mô hình cần thông tin lịch sử. Kết quả đáng giá nhất của bản nháp thực ra là một chẩn đoán: X-VLA hoàn thành chu kỳ nhưng không biết dừng, và lời nhắc không đủ để buộc dừng. Nên định vị khóa luận quanh phát hiện này thay vì quanh việc "nâng cao khả năng xử lý chuỗi dài".

## Phần 2. Trình bày

### Tóm tắt

- **Đặt vấn đề:** có, nhưng hai câu đầu lủng củng ("Giải pháp thường thấy… Để giải quyết vấn đề này…").
- **Gap nghiên cứu:** thiếu. Không nói các cơ chế bộ nhớ hiện có thiếu gì.
- **Ý nghĩa:** mờ; câu kết chỉ nói cần xác nhận thêm.
- **Không sa đà chi tiết;** vấn đề là quá chung.
- **Giọng tóm tắt thận trọng hơn hẳn Mục 4.7 và Chương 5;** cần thống nhất theo giọng của tóm tắt.

### Cấu trúc và mục lục

- **Độ dài:** Chương 1 năm trang, Chương 2 chín trang, Chương 3 mười một trang, Chương 4 mười bảy trang, Chương 5 gần hai trang, phụ lục bảy trang.
- **Số trang trong mục lục lệch một trang** từ Chương 5 trở đi.
- **Tiêu đề chung chung:** "3 PHƯƠNG PHÁP", "A PHỤ LỤC".
- **Mục 4.1 mở đầu bằng một trang về lỗi tái lập môi trường** trước khi giới thiệu thiết lập; nên đảo thứ tự.
- **Lặp ý:** nhận xét "hộp đen, tốn tài nguyên" về các phương pháp bộ nhớ lặp gần nguyên văn ở 1.2, 2.1 và 2.3. Hiện tượng thừa chu kỳ được giải thích lại ở 3.5.3, 4.2, 4.3 và 4.4.

### Mở đầu

- **Đủ bối cảnh, hai khoảng trống, ba câu hỏi, phạm vi, ba đóng góp, bố cục.**
- **Ba đóng góp viết dài và khẳng định trước kết quả** ("bóc tách nguyên nhân gây suy giảm kỹ năng gốc"); nên rút gọn và nêu cả kết quả âm.
- **Nhiều tính từ mạnh** ("hết sức nghiêm ngặt", "cốt lõi", "rạch ròi").

### Background

Dài chín trang, đúng mức mong muốn.

- **Lẫn phần của khóa luận:** công thức (2.3) và đoạn cuối Mục 2.1 đã trình bày cách tiếp cận; Mục 2.5 dùng tên F0, F1 trước khi định nghĩa.
- **Thiếu bảng so sánh** các cơ chế bộ nhớ (MEM, MemoryVLA, Embodied-SlotSSM, SmoLSTM, EventSync, Clock VLA) theo loại thông tin lưu, chi phí và khả năng kiểm chứng.
- **Thiếu trích dẫn cho công cụ:** SigLIP, SmolLM2, Florence-2, MuJoCo, robosuite.

### Method

- **Thiếu mô tả các thành phần dùng trong thực nghiệm:** ba phiên bản bộ ghi V1, V3, V4 (không có V2) và quy tắc cảm nhận bản thể chỉ xuất hiện ở Chương 4 và bảng phụ lục.
- **Ký hiệu chưa định nghĩa hoặc chưa cho giá trị:** điều kiện ψ trong quy tắc dừng, số bước tối thiểu k_min, ký hiệu "E2".
- **Không có mã giả** cho bộ ghi và bộ điều phối.
- **Hình 3.4 chỉ vẽ SmolVLA.**
- **Ví dụ ở Mục 3.2 (vật A vào hộp X) không thuộc phần đã cài đặt;** nên dùng ví dụ đếm chu kỳ của T3.

### Experiment

- **Bảng gọn, không thưa;** hình chủ yếu là chuỗi ảnh chụp, phù hợp.
- **Xen nhiều từ tiếng Anh không cần thiết:** performance, gap, edge case, latency, set up, policy, task, state, logged trace.
- **Lỗi chính tả:** "Covarage", "cầu hình tương từ", "quy đạo", "overshot".
- **Tên mã khó nhớ:** B0, F0, F1, F1-off, V1/V3/V4, E2, "chế độ giám sát ngầm". Nên có một bảng giải thích ngay đầu chương.

### Kết luận

- **Dài gần hai trang,** hơi vượt mức 1,5 trang.
- **Nhiều nhận định mâu thuẫn với số liệu:**
  - "Giải quyết triệt để điểm nghẽn": thực tế 9 trên 40.
  - "Không phát sinh trường hợp dừng non gây hại": Bảng 4.7 có hai lượt dừng sớm, cả hai thất bại.
  - "Ý nghĩa thống kê vững chắc ở mức p = 0,031": dựa trên 12 cặp.
  - "Năng lực nhận biết lịch sử hoàn toàn có thể tích hợp qua giao diện ngôn ngữ": kết quả F1 cho thấy điều ngược lại.
  - "Kiểm chứng thành công khả năng chuyển giao trên hai kiến trúc": cả hai đạt 0 trên 40.
- **Từ ngữ phóng đại:** "tiên phong", "bước nhảy vọt", "giàu triển vọng", "tiệm cận năng lực hành động tự chủ".
- **Hướng phát triển quá rộng** (đa robot, suy luận nhân quả trong không gian mở); nên bám vào các hạn chế cụ thể.
- **Đoạn hạn chế viết tốt và trung thực;** nên lấy làm chuẩn cho cả chương.

### Tài liệu tham khảo

30 tài liệu.

- **Có DOI:** [11], [16], [18], [19], [20], [22].
- **Có thể bổ sung DOI:** các bản arXiv [1], [2], [6], [7], [21], [23]; [4] (kỷ yếu AAAI).
- **Thường không có DOI:** PMLR, ICLR, NeurIPS ([3], [5], [10], [12]–[15], [17], [24]–[27], [30]) và kho mã ([8], [9], [28]).
- **[29] chỉ dẫn tới trang dự án;** cần đường dẫn bài báo.
- **Ghi chú thừa trong mục:** "Bản mới nhất được rà soát: v2", "Phiên bản paper tách biệt với revision code…", "chưa phải bản xuất bản hội nghị".
- **Danh sách tác giả quá dài** ở [14], [19], [25] (40–50 tên); nên theo quy cách rút gọn.
- **Nhiều tài liệu then chốt là bản arXiv năm 2026** chưa qua bình duyệt.

Lưu ý: các tài liệu chưa được tra cứu trực tuyến từng mục.

### Phần đầu khóa luận

Đầy đủ. Từ khóa có "Tác vụ long-horizon"; nên dùng "tác vụ chuỗi dài" như tên đề tài.
