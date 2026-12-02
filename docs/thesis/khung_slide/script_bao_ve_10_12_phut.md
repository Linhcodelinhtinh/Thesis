# Lời thoại bảo vệ khóa luận trong 10–12 phút

Lời thoại theo [bản slide có minh chứng](https://www.canva.com/d/4977Kw2uaAIQ7Ar), từ trang 1 đến trang 17. Mốc tập nói là **11 phút 10 giây**, tính cả chuyển trang và ngắt nhịp. Chữ nghiêng là chỉ dẫn sân khấu. Đọc phần lời thoại, dùng bảng trên màn hình để người nghe tự xem các con số phụ.

## Trang 1 · Bìa — 0:00–0:20

Kính thưa quý thầy cô trong Hội đồng, em là Lưu Quang Linh. Em xin trình bày khóa luận “Nâng cao khả năng xử lý tác vụ chuỗi dài cho mô hình VLA trong điều khiển Robot”. Em bắt đầu bằng một quyết định mà robot phải đưa ra sau khi đặt bát xuống: đã nên dừng hay còn phải làm tiếp?

## Trang 2 · Hai cảnh giống nhau — 0:20–1:00

*Chỉ lần lượt hai ảnh, ngừng một nhịp trước khi nói “giữ yên”.*

Đây là tác vụ nhấc bát rồi đặt lại đĩa ba lần. Ở ảnh bên trái, robot vừa xong lượt thứ nhất và cần làm tiếp. Ở ảnh bên phải, robot đã xong lượt thứ ba và cần giữ yên. Vị trí bát và đĩa trong hai ảnh gần như giống nhau. Sự khác biệt quyết định hành động tiếp theo là số chu kỳ robot đã thực hiện.

Trong bài toán quan sát một phần này, em dùng bộ nhớ để giữ lại tiến độ đã xác nhận qua từng lần nhấc và đặt bát.

## Trang 3 · Một lượt X-VLA vượt mốc — 1:00–1:35

*Chỉ hai khung hình theo thứ tự. Giữ lại cùng ca này để quay lại ở trang 13.*

Đây là một lượt X-VLA chỉ cần thực hiện một chu kỳ. Robot nhấc và trả bát đúng yêu cầu, rồi lại tiếp tục thao tác với bát. Lượt chạy được ghi nhận là đã hoàn thành mốc nhưng thất bại vì vượt số chu kỳ, gọi là overshoot. Để phân tích trường hợp này, em đo riêng việc đi đến mốc và việc giữ được kết quả cuối.

## Trang 4 · Sự kiện đã xác nhận — 1:35–2:00

Khi đọc các công trình liên quan, em đối chiếu hai điểm: lịch sử được lưu dưới dạng gì, và tiến độ được dùng ở đâu trong vòng điều khiển. Khóa luận biểu diễn tiến độ thành các mốc có thể truy về bằng chứng quan sát. Cách biểu diễn này cho phép phân biệt lúc sự kiện xảy ra với lúc hệ thống có đủ bằng chứng để sử dụng nó.

## Trang 5 · Câu hỏi nghiên cứu — 2:00–2:30

Em kiểm tra ba câu hỏi. Khi đưa tiến độ vào lời nhắc, mô hình có hoàn thành tác vụ tốt hơn không? Khi dùng các mốc đã xác nhận cho bộ điều phối, robot có kiểm soát chu kỳ tốt hơn không? Và sau khi tinh chỉnh, mô hình còn giữ được kỹ năng trên các tác vụ gốc ở mức nào?

Ba câu hỏi này dẫn đến ba phép đo trong bài: thành công của chính sách, hiệu quả điều phối và mức duy trì kỹ năng.

## Trang 6 · Vòng điều khiển — 2:30–3:20

*Đi theo nhánh giữa trước, rồi sang nhánh phải.*

VLA là mô hình nhận quan sát và chỉ dẫn ngôn ngữ để sinh một đoạn hành động. Trong vòng điều khiển em xây dựng, bộ ghi đọc chuỗi quan sát và cập nhật những mốc như nhấc bát hay trả bát. Lịch sử ấy được dùng theo hai cách.

Ở nhánh giữa, bản tóm tắt tối đa 48 token bổ sung tiến độ vào lời nhắc cho VLA. Ở nhánh bên phải, các mốc thị giác được kết hợp với tín hiệu từ đầu gắp để theo dõi số chu kỳ đã xác nhận. Bộ điều phối nhận đoạn hành động do VLA sinh và quyết định có thực thi tiếp, gọi lại mô hình sớm hay giữ yên, tùy cấu hình. Quan sát sau mỗi hành động tiếp tục cập nhật bộ ghi.

## Trang 7 · Khi nào được dùng một sự kiện? — 3:20–4:00

*Trỏ từ điểm sự kiện xảy ra tới điểm xác nhận, rồi đến truy vấn.*

Một sự kiện có hai mốc thời gian. Mốc thứ nhất là lúc chuyển động xảy ra. Mốc thứ hai là lúc bằng chứng đủ để xác nhận. Chẳng hạn, bộ ghi thị giác cần quan sát tín hiệu ổn định qua ba khung. Khi thiếu quan sát, bản ghi có thể giữ trạng thái chưa xác định.

Em hình thức hóa quy tắc này thành tính không nhìn trước. Nếu hai lượt có cùng lịch sử quan sát và hành động đến lúc truy vấn, bộ nhớ cấp cùng một ngữ cảnh. Đây cũng là điều kiện để tạo lời nhắc huấn luyện mà không lấy sự kiện từ các khung hình đến sau.

## Trang 8 · Quy tắc dừng — 4:00–4:35

Tại mỗi ranh giới truy vấn, bộ điều phối hỏi hai điều: bộ đếm đã đạt số chu kỳ yêu cầu chưa, và kẹp đã mở ít nhất năm phẩy năm xăng-ti-mét chưa? Khi cả hai điều kiện thỏa mãn, robot giữ nguyên tư thế với kẹp mở.

Bộ đếm hợp nhất lấy bằng chứng từ thị giác và trạng thái đầu gắp, mỗi pha kẹp chỉ cộng tối đa một lần. Nhờ đó, số đếm phản ánh tiến độ tích lũy của lượt đang chạy.

## Trang 9 · Tái lập và đối chứng — 4:35–5:45

*Chỉ cặp ảnh chai trước, rồi chuyển sang các điều kiện thực nghiệm.*

Trước khi đánh giá mô hình, em dựng lại môi trường mô phỏng theo phiên bản đã khóa và kiểm tra phát lại minh họa. Ở ca trên hình, sai số khi khôi phục vector trạng thái bằng không, nhưng chai nghiêng quá 90 độ ngay trong giai đoạn khởi động, trước hành động đầu tiên của chính sách. Phép kiểm tra này giúp em xác định phạm vi đánh giá chu kỳ ở hai tác vụ bát T1 và T3. Em dùng LIBERO-10 để đo mức duy trì kỹ năng.

Em xây bộ ghi, tạo dữ liệu có ngữ cảnh bộ nhớ và tích hợp cùng giao thức đánh giá trên SmolVLA và X-VLA. Hai mô hình có giao diện hành động khác nhau. Một bên dự đoán độ dời tương đối, bên kia dự đoán tư thế tuyệt đối của đầu gắp.

Em dùng hai cấu hình tinh chỉnh: F0 học với chỉ dẫn gốc, còn F1 học với chỉ dẫn kèm bộ nhớ. B0 là mốc trước tinh chỉnh. F1-off giữ trọng số F1 và tắt lời nhắc lúc chạy. Để đo riêng tác dụng của cơ chế dừng, em giữ nguyên F1 và so sánh hai lượt có và không có dừng trên cùng trạng thái.

## Trang 10 · Tiến độ và thành công — 5:45–6:30

Khi đánh giá lời nhắc, em đo cả tỷ lệ hoàn thành các mốc chu kỳ, gọi là SCR, và thành công toàn phần. Với X-VLA, SCR tăng từ 0,350 lên 0,492 khi chuyển từ F0 sang F1. Tuy vậy, cả hai đều đạt không trên 40 lượt thành công. Với SmolVLA, thành công giảm từ bốn trên 40 xuống không trên 40.

Khi đối chiếu hành vi của X-VLA F1, em thấy **16 trên 40 lượt đã làm đủ chu kỳ, rồi đều vượt mốc**. Nếu chỉ nhìn cột thành công, 16 lượt này sẽ bị gộp với những lượt chưa làm được thao tác.

## Trang 11 · Truy vấn sớm — 6:30–6:55

Em chạy 96 lượt vòng kín trên hai mô hình để kiểm tra việc gọi lại VLA sớm khi có sự kiện mới. Với X-VLA, cơ chế kích hoạt ở 22 trên 24 lượt theo sự kiện. Cả hai chế độ vẫn đạt không trên 24 lượt thành công. Vì vậy em kiểm tra tiếp việc dùng mốc đã xác nhận để ra quyết định dừng.

## Trang 12 · Độ phủ bằng chứng — 6:55–7:30

Để kiểm tra đầu vào cho quyết định dừng, em đối chiếu bộ ghi với 35 mốc trên các quỹ đạo X-VLA. Chỉ dùng thị giác thì bắt được khoảng một phần năm số mốc. Dùng trạng thái đầu gắp thì được 51 phần trăm. Hợp nhất cả hai bắt được 20 trên 35 mốc, tức 57 phần trăm.

Trên demo phát triển, bản hợp nhất đạt 99 phần trăm. Khoảng cách này cho thấy vì sao em phải kiểm tra bộ ghi trên chính quỹ đạo mô hình sinh ra.

## Trang 13 · Dừng theo lịch sử sự kiện — 7:30–8:55

*Chỉ lần lượt bước 120, bước 130 rồi quay về kết quả lớn bên trái. Ngắt một nhịp sau “chín trên 40”.*

Quay lại ca T1 ở đầu bài. Em chạy hai cấu hình từ cùng trạng thái khởi tạo. Ở cấu hình có dừng, tại bước 120 bộ đếm đã ghi nhận một chu kỳ, nhưng kẹp còn đóng nên bộ điều phối cho chạy tiếp. Đến bước 130, số chu kỳ đã đủ và kẹp đã mở. Bộ điều phối giữ yên, và lượt này được chấm thành công. Đây là chỗ lịch sử đi vào hành động: số đếm cho biết robot đã làm đủ, còn trạng thái kẹp cho biết lúc có thể giữ yên.

Em bật cơ chế này và chạy vòng kín lại trên cùng 40 trạng thái X-VLA F1 trong mô phỏng. Thành công tăng từ **không trên 40 lên chín trên 40**. Tám lượt đến từ T1, một lượt đến từ T3. Cả hai lần dừng sớm đều thất bại.

Em cũng đối chiếu kết quả chạy vòng kín với phép phát lại từng quỹ đạo. Hai phép đo cùng ra chín trên 40, nhưng có hai lượt đổi kết quả theo hai chiều. Một trong số đó là lượt thành công duy nhất ở T3 khi chạy vòng kín. Việc đối chiếu từng lượt giúp em giữ kết luận đúng phạm vi: hiệu quả quan sát được tập trung ở tác vụ một chu kỳ.

## Trang 14 · Kiểm tra trên 12 trạng thái khác — 8:55–9:30

Em kiểm tra tiếp trên 12 trạng thái chưa dùng để chọn cấu hình dừng. Trong phép so sánh ghép cặp, bật cơ chế dừng đưa số lượt thành công từ không lên sáu. Sáu cặp cải thiện, sáu cặp giữ nguyên. Khoảng tin cậy 95 phần trăm cho tỷ lệ thành công trải từ 25 đến 75 phần trăm. Đây là kết quả thăm dò trên một tập nhỏ.

## Trang 15 · Duy trì kỹ năng — 9:30–10:15

Trên 50 trạng thái ghép cặp của LIBERO-10, em đánh giá các cấu hình với chỉ dẫn gốc. Ở SmolVLA, mô hình gốc đạt 37 trên 50, F0 đạt 32 và F1-off đạt 23. Chênh lệch giữa F0 và F1-off cho thấy phần suy giảm gắn với cấu hình huấn luyện có lời nhắc vẫn xuất hiện khi đã tắt lời nhắc lúc chạy.

Ở X-VLA, ba cấu hình đạt lần lượt 47, 44 và 46 trên 50. Vì hai mô hình khác cả kiến trúc lẫn cách biểu diễn hành động, em giới hạn nhận xét ở các cấu hình đã đo.

## Trang 16 · Kết luận — 10:15–11:00

Kết quả trả lời ba câu hỏi ban đầu. Lời nhắc bộ nhớ có thể đi cùng tiến độ tốt hơn, nhưng chưa cải thiện thành công trong phép thử này. Khi dùng số chu kỳ đã xác nhận để dừng, X-VLA đạt chín trên 40 lượt thành công. Mức duy trì kỹ năng sau tinh chỉnh khác nhau giữa hai mô hình.

Đóng góp của khóa luận là một bộ nhớ sự kiện có thể truy vết, một cách đưa tiến độ đã xác nhận vào quyết định dừng, và một quy trình đối chứng để đo riêng các tác động đó. Phạm vi hiện tại là mô phỏng với một seed. Bước tiếp theo là mở rộng đánh giá trên các tác vụ nhiều chu kỳ và kiểm tra khi lịch sử bị gián đoạn.

## Trang 17 · Cảm ơn — 11:00–11:10

Em xin trân trọng cảm ơn quý thầy cô đã lắng nghe. Em xin phép tiếp nhận câu hỏi của Hội đồng.

## Mốc tập và cách rút thời lượng

| Mốc chuyển trang | Giờ dự kiến | Phần cần giữ khi rút |
| --- | --- | --- |
| Vào trang 6 | 2:30 | Cặp ảnh T3 và sự khác biệt giữa hoàn thành mốc với thành công |
| Vào trang 9 | 4:35 | Hai nhánh sử dụng bộ nhớ và hai điều kiện dừng |
| Vào trang 13 | 7:30 | Ca tái lập, 16 lượt vượt mốc, 20/35 mốc được phát hiện |
| Vào trang 16 | 10:15 | Kết quả ghép cặp vòng kín, kiểm tra 12 trạng thái và so sánh giữ kỹ năng |

Nếu lần tập vượt 12 phút, rút trang 4 còn một câu về thời điểm xác nhận, trang 11 còn một câu về truy vấn sớm và trang 14 còn kết quả 0/12 lên 6/12 cùng chữ “thăm dò”. Ở trang 9 có thể lược câu so sánh biểu diễn hành động, nhưng giữ cặp ảnh chai và lý do đặt đối chứng. Chuyển qua slide dự phòng sau khi Hội đồng đặt câu hỏi.

Đối chiếu số liệu khi tập với [phương pháp ở Chương 3](../latex/content/chapter3.tex), [thực nghiệm ở Chương 4](../latex/content/chapter4.tex) và [nhật ký quyết định của ca T1](../../../experiments/evaluation/xvla_e2_f1_halt_h3_20261123/episodes/T1_F1_mem-on-halt-hold-fused_unseen_state1/decisions.jsonl).
