# Khung slide bảo vệ khóa luận

## Thông điệp chính và thời gian

Cùng một cảnh bát đã được trả về có thể là lần thứ nhất hoặc lần thứ ba. **Bộ nhớ ghi nhận những chu kỳ đã được xác nhận trong từng lượt, để bộ điều phối biết khi nào robot đã làm đủ và có thể giữ yên.** Trên 40 lượt X-VLA F1 ở E2, 16 lượt làm đủ chu kỳ rồi thao tác tiếp và thất bại. Lời nhắc bộ nhớ chưa chuyển tiến độ đó thành thành công. Khi dùng lịch sử sự kiện để điều phối dừng, kết quả vòng kín trên cùng 40 trạng thái tăng từ **0/40 lên 9/40**.

Khung gồm 16 slide chính trong 16 phút. Với bản 10 phút, gộp 4–5 và 7–8, đưa chi tiết 11–12 xuống phần hỏi đáp, gộp slide 14 thành một dòng dưới kết quả slide 13. Giữ ví dụ mở bài, kiểm tra tái lập, một ca T1 và kết quả duy trì kỹ năng.

| Phần | Slide | Thời lượng |
| --- | --- | --- |
| Mở đầu: vấn đề, khoảng trống, câu hỏi | 1–5 | 3,5 phút |
| Phương pháp | 6–8 | 3,5 phút |
| Thực nghiệm và kết quả | 9–15 | 8 phút |
| Kết luận | 16 | 1 phút |

Nguyên tắc chung: chương 3 trên slide chỉ giữ ý tưởng và một quy tắc dừng, không trình bày chứng minh. Mỗi slide kết quả có một câu kết luận ở tiêu đề (dạng "X cho thấy Y"), không để tiêu đề chung chung kiểu "Kết quả E2".

## Khung từng slide

Hình và bảng đều lấy từ `docs/thesis/latex/figures` hoặc từ bảng trong chương 4; bảng nên vẽ lại gọn hơn, chỉ giữ cột cần cho câu kết luận.

| # | Tiêu đề slide | Ý chính cần nói | Hình / bảng dùng lại | Phút |
| --- | --- | --- | --- | --- |
| 1 | Nâng cao khả năng xử lý tác vụ chuỗi dài cho mô hình VLA trong điều khiển Robot | Tên chính thức trên bìa, sinh viên, GVHD, ngày bảo vệ. Câu dẫn sang slide 2: “Khi nào robot nên dừng?” | Không | 0,3 |
| 2 | Cảnh gần như giống nhau, quyết định khác nhau | T3 LIBERO-Mem. Sau lần trả bát thứ nhất, robot cần làm tiếp. Sau lần thứ ba, robot cần giữ yên. Hai ảnh cho thấy số chu kỳ đã hoàn thành là thông tin nằm trong lịch sử | Hình 1.1 `nhap-nhang-t3-1.png`, `nhap-nhang-t3-3.png` | 0,9 |
| 3 | X-VLA có những lượt làm đủ chu kỳ rồi vẫn gắp tiếp | Mở một ca T1 ở nhánh không dừng: trả bát, mở kẹp, gắp lại. Gọi hành vi vượt mốc là overshoot. Quay lại đúng trạng thái này ở slide 13 để cho thấy cơ chế can thiệp tại đâu | Ba khung có số bước từ video hoặc trace E2 của ca đã đối chiếu | 0,8 |
| 4 | Bộ nhớ sự kiện cần cho biết sự kiện nào đã được xác nhận | Nêu hai trục so sánh với công trình liên quan: cách biểu diễn lịch sử và cách đưa tiến độ vào điều khiển. Giữ bảng chi tiết ở B1 và dẫn sang câu hỏi liệu sự kiện đã xác nhận có thể quyết định lúc dừng | Hai dòng so sánh, dẫn nguồn từ Chương 2 | 0,6 |
| 5 | Lịch sử thao tác giúp robot quyết định lúc dừng như thế nào? | Nêu một câu hỏi trung tâm. Giữ ba câu hỏi nghiên cứu làm chỉ dẫn ngắn: RQ1 lời nhắc, RQ2 độ tin cậy của bằng chứng và kiểm soát chu kỳ, RQ3 duy trì kỹ năng trên hai mô hình. Ba đóng góp cần nêu: chẩn đoán overshoot, xây bộ nhớ sự kiện cho hai cách sử dụng, thiết kế đánh giá đối chứng | Sơ đồ ba nhánh nhỏ, dùng lại ở kết luận | 0,9 |
| 6 | Cùng một lịch sử sự kiện hỗ trợ hai quyết định | Vòng điều khiển: quan sát → bộ ghi FSM → bản tóm tắt ≤ 48 token cho VLA. Bộ điều phối dùng số chu kỳ đã xác nhận để chọn tiếp tục, truy vấn sớm hoặc dừng tùy cấu hình. Chỉ rõ hai nhánh dùng bộ nhớ ở đâu | Hình 3.1 `vong-dieu-khien.pdf` | 1,1 |
| 7 | Mỗi sự kiện có bằng chứng và thời điểm được phép dùng | Bản ghi có τ (xảy ra) và ν (xác nhận, ν ≥ τ), xác nhận qua p = 3 khung · thiếu bằng chứng thì ghi "chưa xác định", không đoán · FSM đếm chu kỳ bằng quy tắc nhấc lên rồi trả về mốc với kẹp mở · Mệnh đề 1 chỉ nói một câu: ngữ cảnh không nhìn trước nên dữ liệu huấn luyện không rò rỉ tương lai | Hình `truc-bang-chung.pdf`; có thể thêm `su-kien-che-khuat.pdf` nếu còn chỗ | 1,2 |
| 8 | Đủ số chu kỳ và kẹp đã mở thì giữ yên | Kiểm tra tại ranh giới truy vấn. Bộ đếm tích lũy xác nhận từ thị giác V4 và trạng thái đầu gắp, mỗi pha kẹp tăng tối đa một lần. Khi đếm đủ N và độ mở kẹp đạt 0,055 m, bộ điều phối giữ yên. Minh họa thứ tự hoàn thành → xác nhận → dừng trước overshoot. Tín hiệu proprio dùng cho dừng | Một quy tắc dừng và trục thời gian của ca T1. Công thức Δ chuyển xuống B11 | 1,2 |
| 9 | Từ kiểm tra tái lập đến thiết kế đối chứng trên hai mô hình | Dành khoảng 30 giây nêu phần em trực tiếp thực hiện: kiểm tra tái lập, xây bộ ghi, tích hợp SmolVLA và X-VLA, đối chiếu kết quả vòng kín. Với `demo_33`, sai số khôi phục trạng thái bằng 0 nhưng chai nghiêng quá 90° ở bước khởi động 13, trước hành động đầu tiên. Dùng chi tiết này để giải thích phạm vi T1/T3. Giới thiệu LIBERO-10 và B0/F0/F1/F1-off bằng sơ đồ nhỏ | Cặp ảnh chai phục dựng/ảnh công bố và bảng điều kiện rút gọn | 1,5 |
| 10 | Lời nhắc bộ nhớ cải thiện tiến độ X-VLA, thành công vẫn là 0/40 | Định nghĩa SCR là tỷ lệ hoàn thành các mốc chu kỳ. X-VLA F0 và F1 đều đạt 0/40 dù SCR tăng từ 0,350 lên 0,492. Trong F1, 16/40 lượt làm đủ chu kỳ và đều overshoot. SmolVLA đạt 4/40 với F0 và 0/40 với F1 | Bảng 4.4 rút gọn, làm nổi bật 16 lượt hoàn thành rồi vượt mốc | 1,1 |
| 11 | Truy vấn sớm đã hoạt động, lỗi vượt mốc vẫn còn | Có truy vấn sớm ở 22/24 lượt X-VLA trong chế độ theo sự kiện. Trên T1, overshoot là 11/12 ở chế độ giám sát và 10/12 ở chế độ theo sự kiện. Mỗi chế độ đạt 0/24 thành công. Để số đo L2 của can thiệp văn bản ở B14 | Bảng 4.5 rút gọn cho X-VLA | 0,65 |
| 12 | Hai nguồn bằng chứng kết hợp bắt được 20/35 mốc | Trên quỹ đạo X-VLA, thị giác đạt 17–20%, proprio 51%, hợp nhất 57% (Wilson 41–72%). Bản hợp nhất đạt 99% trên tập demo phát triển. Khoảng cách này giải thích vì sao cần đo bộ ghi trên quỹ đạo do chính sách tạo | Bảng 4.6 vẽ lại, ghi rõ tập và số mốc | 0,8 |
| 13 | Dừng theo lịch sử sự kiện đưa X-VLA từ 0/40 lên 9/40 | Cùng 40 trạng thái F1, chạy vòng kín trong mô phỏng, T1 đạt 8/20 và T3 đạt 1/20. Quay lại ca T1 ở slide 3 và chỉ ra lúc xác nhận chu kỳ, lúc bộ điều phối giữ yên và kết quả. Có 9 lần dừng kịp và 2 lần dừng sớm. Phát lại và vòng kín đều đạt 9/40, nhưng hai lượt đổi kết quả theo hai chiều, trong đó có lượt T3 thành công duy nhất | Kết quả vòng kín **0/40 → 9/40** và trục thời gian ca T1. So sánh nguồn dừng trên quỹ đạo phát lại để ở B6 | 2,0 |
| 14 | Kiểm tra thăm dò trên 12 trạng thái cho kết quả 0/12 → 6/12 | 12 trạng thái chưa dùng để chọn cấu hình dừng. Sáu cặp cải thiện, sáu cặp giữ nguyên, không có cặp xấu đi. Wilson 25–75%, kiểm định dấu hai phía p = 0,031. Bản 10 phút giữ một dòng kết quả dưới slide 13 | Bảng 4.8 rút gọn | 0,85 |
| 15 | Mức duy trì kỹ năng sau tinh chỉnh khác nhau giữa hai mô hình | Trên 50 trạng thái LIBERO-10 ghép cặp, theo thứ tự B0 / F0 / F1-off, SmolVLA đạt 37 / 32 / 23 và X-VLA đạt 47 / 44 / 46. Chênh lệch F0 và F1-off ở SmolVLA có p = 0,035 theo McNemar. Phạm vi kết luận là hai mô hình, các cấu hình và mẫu đã đo | `duy-tri-e6.pdf`, ghi rõ nhãn B0, F0 và F1-off | 1,1 |
| 16 | Bộ nhớ sự kiện cho bộ điều phối biết robot đã làm đủ khi nào | RQ1: lời nhắc chưa cải thiện thành công trong E2. RQ2: dùng tiến độ đã xác nhận để dừng giúp X-VLA thành công ở 9/40 lượt, chủ yếu ở T1. RQ3: mức giữ kỹ năng khác nhau trên hai mô hình. Nêu giới hạn mô phỏng, một seed, mới có một thành công T3 và chưa có kiểm chứng riêng cho lịch sử bị gián đoạn. Hướng tiếp theo là kiểm chứng khả năng xác nhận sự kiện trên các tác vụ nhiều chu kỳ | Ba dòng trả lời RQ, dùng lại bố cục slide 5 | 1,0 |
| 17 | Cảm ơn và hỏi đáp | Chuyển sang slide dự phòng khi được hỏi | Không | — |

## Ca T1 dùng xuyên suốt

Dùng X-VLA F1, T1 unseen state 1 từ `demo_102`. Hai lượt có cùng mã băm trạng thái ban đầu và seed 42. Nhánh lời nhắc bộ nhớ hoàn thành 1/1 chu kỳ rồi thất bại vì overshoot. Nhánh thêm dừng theo bộ đếm hợp nhất giữ yên từ bước 130 và được chấm thành công.

- Slide 3 cho xem diễn biến của nhánh không dừng. [Kết quả lượt không dừng](../../../experiments/evaluation/xvla_e2_f1_mem_on_20261122/episodes/T1_F1_mem-on_unseen_state1/summary.json) · [Video góc nhìn chính](../../../experiments/evaluation/xvla_e2_f1_mem_on_20261122/episodes/T1_F1_mem-on_unseen_state1/agentview_image.mp4)
- Slide 8 và 13 cho xem bộ đếm, độ mở kẹp và quyết định giữ yên ở bước 130. Khi dựng hình, lấy bước xác nhận và khung ảnh tương ứng từ trace của chính lượt có dừng. [Nhật ký dừng](../../../experiments/evaluation/xvla_e2_f1_halt_h3_20261123/episodes/T1_F1_mem-on-halt-hold-fused_unseen_state1/memory_halt.json) · [Video góc nhìn chính](../../../experiments/evaluation/xvla_e2_f1_halt_h3_20261123/episodes/T1_F1_mem-on-halt-hold-fused_unseen_state1/agentview_image.mp4)

## Các claim cần nói cẩn thận

Hội đồng sẽ soi đúng những chỗ này; bản chương 4 hiện tại còn vài câu mạnh hơn số liệu, nên slide nên dùng cách nói ở cột phải.

| Chủ đề | Tránh nói | Nên nói |
| --- | --- | --- |
| Mức cải thiện của cơ chế dừng | "Giải quyết triệt để overshoot" (tóm tắt RQ2 ở cuối chương 4) | 16 lượt hoàn thành đủ chu kỳ, cơ chế dừng cứu được 9; vẫn còn 7 lượt overshoot trước khi kịp dừng |
| Vai trò của lịch sử | Gọi tín hiệu tức thời “kẹp mở” là dấu hiệu đã hoàn thành | Kẹp mở là một điều kiện dừng. Bộ đếm lưu các chu kỳ đã xác nhận từ lịch sử của chính lượt chạy để phân biệt đã làm được 1 lần hay đủ 3 lần |
| Dừng sớm | "Không phát sinh dừng non gây hại" | Có 2 lần dừng sớm, cả hai thất bại; vì không dừng thì cũng 0/40 nên không mất lượt thành công nào |
| 12 trạng thái | "Ý nghĩa thống kê vững chắc" | 6/12 so với 0/12, p = 0,031, mang tính thăm dò, cỡ mẫu nhỏ, một seed |
| Vai trò của proprio | "Bộ nhớ thị giác giúp dừng đúng" | Riêng proprio đã được 7/40, riêng V4 được 5/40; phần lớn độ phủ đến từ kênh proprio, thị giác bổ sung thêm 2 lượt |
| Bộ nhớ trong lời nhắc | "Mô hình hiểu nội dung bộ nhớ" | Mô hình nhạy với việc có hay không có đoạn văn bản (3 ca can thiệp), nhưng cắt văn bản cũng đổi độ dài token, nên chưa chứng minh hiểu ngữ nghĩa |
| RQ2 về lịch sử bị gián đoạn | Trình bày như đã kiểm chứng | Cờ "History incomplete" và trạng thái chưa xác định là thiết kế; chưa có thí nghiệm riêng che khuất hay gián đoạn |
| So với benchmark | So trực tiếp với số của tác giả LIBERO-Mem hay X-VLA | Giao thức riêng của khóa luận, môi trường tái lập lệch (chai nghiêng ở demo_33), không phải điểm benchmark |
| Hai phép đo 9/40 | Đặt phát lại và chạy vòng kín cạnh nhau mà thiếu nhãn | Slide 13 lấy kết quả từ chạy vòng kín. B6 ghi rõ từng cấu hình nào được đo bằng phát lại |

Ngoài ra, bảng 4.6 đang viết "Covarage" (sai chính tả) và câu mở đầu đoạn 12 trạng thái có "cầu hình tương từ"; nên sửa trước khi chụp bảng lên slide.

## Slide dự phòng cho câu hỏi hội đồng

Các câu hỏi sắp theo khả năng bị hỏi, hai câu đầu gần như chắc chắn vì trùng góp ý của GVHD. Mỗi câu nên có sẵn một slide dự phòng (B1, B2, …) đặt sau slide cảm ơn.

| Slide | Câu hỏi dự kiến | Trả lời ngắn | Nội dung slide dự phòng |
| --- | --- | --- | --- |
| B1 | Phương pháp mới ở đâu, khác gì MEM, MemoryVLA, EventSync? | Đóng góp của khóa luận là biến chuỗi quan sát thành tiến độ có thể truy vết đến bằng chứng và thời điểm xác nhận, rồi kiểm tra hai cách dùng tiến độ đó: làm lời nhắc và làm điều kiện dừng. Kết quả vòng kín cho thấy tác dụng của cơ chế dừng trên X-VLA | Bảng so sánh đối chiếu nguồn ở Chương 2: biểu diễn · truy vết bằng chứng · dùng để dừng · yêu cầu huấn luyện |
| B2 | Vì sao SmolVLA F1 đạt 0/40? | Số liệu cho thấy F1 hoàn thành ít mốc hơn F0 ở E2 và F1-off thấp hơn F0 ở E6. Nguyên nhân cụ thể vẫn mở. Quy tắc dừng cần chính sách đi đến được mốc mục tiêu | Bảng E2 và E6 của SmolVLA |
| B3 | Sao không dạy VLA tự dừng (thêm khung đứng yên, đầu dự đoán dừng)? | Demo có khoảng 20 khung đứng yên cuối nhưng bộ xử lý dữ liệu X-VLA bỏ phần lớn; nhãn kết thúc từ bộ nhớ đã chuẩn bị nhưng chưa huấn luyện. Đây là hướng tiếp theo, dừng ngoài là bước không cần huấn luyện lại | Sơ đồ đầu dự đoán dừng và nguồn nhãn |
| B5 | Kết quả mô phỏng can thiệp (fork replay) có đáng tin? | 7/8 lượt kiểm tra tái hiện đúng kết quả; chạy lại vòng kín thật cho 9/40, bước dừng trùng 40/40, lệch ở 2 lượt (T1 s4 lệch quỹ đạo 1,75 cm, T3 s15) | Bảng mô phỏng so với chạy thật theo từng lượt |
| B6 | Proprio và bộ nhớ đóng vai trò gì? | Proprio cung cấp bằng chứng từ chuyển động và độ mở kẹp. Bộ đếm giữ tiến độ tích lũy qua các chu kỳ. Trên quỹ đạo phát lại, V4 đạt 5/40, proprio 7/40, hợp nhất 9/40. Cấu hình hợp nhất chạy vòng kín cũng đạt 9/40, gồm 8 lượt T1 và 1 lượt T3 | Bảng 4.7 với nhãn phép đo cho từng dòng |
| B7 | Sao bộ ghi thị giác chỉ bắt 20% mốc trên quỹ đạo mô hình? | Quỹ đạo X-VLA khác phong cách demo; trong 17 mốc proprio bỏ sót: 11 nhấc thấp dưới 8 cm, 3 chạm đáy cao, 1 không có pha kẹp, 2 nhấc trước mốc. Che khuất là giả thuyết chưa tách riêng | Bảng phân loại mốc bị sót |
| B8 | Cỡ mẫu nhỏ, một seed, có đủ để kết luận? | Kết quả ghép cặp cho thấy hiệu quả trên các trạng thái đã thử. Độ ổn định qua nhiều seed và tác vụ vẫn cần kiểm chứng, nhất là T3 | Bảng tổng hợp số cặp, p-value hai phía và khoảng Wilson |
| B9 | Sao chỉ làm T1 và T3? | Phát lại demo_33 với phiên bản đã khóa làm chai nghiêng quá 90° trước hành động đầu tiên, nên các tác vụ gắp chai không dùng được; giao thức T_spec vẫn mô tả được các nhóm tác vụ còn lại | Hình 4.1 `tai-lap-chai-replay.png`, `tai-lap-chai-cong-bo.png` |
| B10 | Sao X-VLA giữ kỹ năng tốt hơn SmolVLA? | Không quy được cho một yếu tố: hai mô hình khác kích thước, số tham số tinh chỉnh, biểu diễn hành động và checkpoint gốc. X-VLA B0/F0 p = 0,375, F0/F1-off p = 0,727 | Bảng ghép cặp E6 cho cả hai mô hình |
| B11 | Mệnh đề 1 có quá hiển nhiên không? | Đúng, đó là bảo đảm thiết kế chứ không phải định lý sâu: nó cho phép sinh dữ liệu huấn luyện không rò rỉ tương lai và biến τ_h thành thời điểm dừng hợp lệ. Giá trị phân tích nằm ở Mệnh đề 2 | Công thức Δ của Mệnh đề 2 với số liệu X-VLA thay vào |
| B12 | Triển khai thật có kịp không? | Bộ ghi mất khoảng 800 ms mỗi khung (chủ yếu do Grounding DINO), trung vị mỗi lượt SmolVLA tăng từ 213 s lên 1.066 s; mô phỏng đồng bộ nên không ảnh hưởng kết quả. Hướng giảm: ghi thưa 1/8 khung, chạy bất đồng bộ | Bảng thời gian chạy và độ trễ |
| B13 | Ngân sách 48 token có phải điểm nghẽn? | Không: lời nhắc trung bình 21 token (T1) và 26 token (T3); cắt còn 2/3 không mất dữ kiện, còn 1/3 thì mất | Hình `loi-nhac-bo-nho.pdf` kèm số liệu ngân sách |
| B14 | Khi bỏ đoạn văn bản bộ nhớ, hành động thay đổi thế nào? | Trong ba ca can thiệp tại một truy vấn, chênh lệch L2 của hành động là 0,15–0,19 ở SmolVLA và 0,009 ở X-VLA. Bỏ đoạn văn bản cũng đổi số token, nên kết quả đo phản ứng cục bộ với can thiệp | Đối chiếu hành động trước và sau can thiệp theo Chương 4 |
