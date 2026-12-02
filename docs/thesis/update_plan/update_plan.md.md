# Đối chiếu review của thầy Linh với khóa luận

December 2, 2026 · @tun

Đối chiếu từng ý trong `docs/thesis/review_KL_Luu Quang Linh.md` với LaTeX hiện tại (`docs/thesis/latex`, sửa lúc 12:01 hôm nay) và dữ liệu trong `experiments/`. Chỉ đọc, không sửa tex. Số dòng là của file hiện tại.

Ký hiệu kết luận: **Còn** = vấn đề có thật và chưa xử lý; **Một phần** = đã sửa một phần hoặc đúng nhưng cần chỉnh cách nói; **Đã sửa** = bản hiện tại không còn lỗi này; **Sai/không chính xác** = nhận xét không khớp dữ liệu.

## Tóm tắt nhanh

Thầy review một bản cũ hơn. Khoảng một phần ba ý đã được xử lý từ trước (Mục 3.1 phát biểu bài toán, Mệnh đề không nhìn trước, F0/F1 ở Chương 2, lỗi chính tả "Covarage" và "cầu hình tương từ", mục lục lệch trang, "giải quyết triệt để", "dừng non", "tiên phong"). Các ý còn lại phần lớn là có thật. Năm việc nặng nhất còn mở:

1. **Lợi thế so với dừng ngẫu nhiên chưa đứng vững.** Tính ghép cặp trên dữ liệu: 9/40 so với các điều kiện ngẫu nhiên đạt 5/40 cho p = 0,13 đến 0,34 (McNemar hai phía). Câu "lợi ích đến từ nội dung tiến độ trong bộ nhớ" ở ch4:364 hiện chưa có căn cứ thống kê.
2. **Cấu hình X-VLA mô tả sai.** ch3:147 nói LoRA r=16, α=16 trên W_q, W_v cho cả hai mô hình. Config X-VLA thực tế là LoRA r=8 "all-linear" cộng huấn luyện toàn phần action encoder/decoder và soft prompt (ra 11,87 triệu tham số).
3. **Nguồn của N mô tả sai.** ch3:215 nói N "được đọc trực tiếp từ prompt". Code lấy `env.target_cycles` từ đặc tả tác vụ (T1=1, T3=3).
4. **12 trạng thái của thí nghiệm dừng bị mô tả mâu thuẫn và thổi phồng.** Thực chất là 6 trạng thái seen (demo_1 đến demo_6) × 2 tác vụ, là tập con của nhóm phát triển D2 (ch4:151). ch4:364 lại gọi là "kiểm chứng độc lập".
5. **Chương 5 và 4.7 vẫn còn câu trái số liệu:** "hoàn toàn có thể tích hợp qua giao diện ngôn ngữ" (ch5:3), "kiểm chứng thành công khả năng chuyển giao" (ch4:366), "củng cố vững chắc" (ch4:368).

Có sẵn dữ liệu để vá rẻ ba ý thầy nêu mà chưa có trong khóa luận: SmolVLA B0 trên E2 (0/40), dừng với tiến độ lý tưởng (oracle) đạt 11 lượt dừng kịp lúc, và McNemar F0 với F1-off p = 0,035.

## A. Nội dung khoa học và số liệu

| # | Ý của thầy | Kết luận | Bằng chứng | Đề xuất sửa | Ưu tiên |
| --- | --- | --- | --- | --- | --- |
| A2 | "28 lượt mô phỏng" không rõ cách tính | **Còn** (con số đúng nhưng diễn đạt sai) | 9 điều kiện (2 kiểu ngẫu nhiên × 3 lần rút + 3 bước cố định) × 40 lượt. Chỉ mô phỏng phân nhánh cho các lượt đã hoàn thành chu kỳ; các bước dừng trùng nhau gộp lại còn 28 mô phỏng (`placebo/results-shard*.jsonl` có 14 + 14 dòng). ch4:261 | Viết: "9 điều kiện trên cùng 40 lượt; các lượt chưa hoàn thành chắc chắn thất bại nên chỉ cần 28 mô phỏng phân nhánh khác nhau" | Trung bình |
| A3 | Mô tả 12 trạng thái không nhất quán | **Còn** | Kết quả dừng (`evaluation/xvla_seen12_f1_h3_20261124`) dùng trạng thái 0–5 (demo_1–6) × T1, T3, tức 6 trạng thái × 2 tác vụ, và là tập con của 12 trạng thái seen mà ch4:151 gọi là "nhóm phát triển". ch4:265 nói "chưa dùng để chọn cấu hình", ch4:364 gọi là "kiểm chứng độc lập". Seen nghĩa là trạng thái đầu của demo đã dùng để huấn luyện | Một câu thống nhất: "6 trạng thái seen × 2 tác vụ (12 cặp), tập con của nhóm phát triển D2, không dùng khi chọn cấu hình dừng (cấu hình được chọn trên E2)". Bỏ chữ "độc lập" | Cao |
| A4 | Thiếu B0 trên LIBERO-Mem. Ghi chú của bạn: "hiển nhiên bằng 0" | **Một phần**. Bạn đúng về kết quả, nhưng thầy vẫn đúng là bảng thiếu dòng này | Đã chạy SmolVLA B0 E2: 0/40, SCR 0,017 (`evaluation/e2_b0_unseen_paired_20261121_analysis.json`). X-VLA B0 trên E2 chưa chạy nhưng 0/40 là kết quả predictable. | Thêm dòng SmolVLA B0 (0/40, SCR 0,017) vào Bảng 4.4. Với X-VLA, đang chạy 40 lượt trên GPU. Không cần lập luận "hiển nhiên": một dòng số liệu thuyết phục hơn | Trung bình |
| A5 | Thiếu đối chứng bộ nhớ lý tưởng. Ghi chú của bạn: "đã có ablation, bộ ghi phát hiện khá tốt" | **Còn**. Ghi chú của bạn không khớp số liệu | "SCR F1 cao hơn F0" chỉ đúng với X-VLA (0,492 so với 0,350); trên SmolVLA thì ngược lại (0,042 so với 0,208). Ablation hiện có (Mục 4.5) chỉ có 3 ca và chỉ xóa lời nhắc, chưa tách được "bộ ghi kém" với "mô hình không dùng được văn bản". Có sẵn một nửa: dừng oracle (đọc mốc thật của mô phỏng) cho 11 lượt dừng kịp lúc, so với 9 của V4 + proprio (`plan_placebo.json` summary), nhưng chưa có trong khóa luận | Thêm dòng oracle vào Bảng 4.7 (phần dừng: chất lượng bộ ghi chỉ mất khoảng 2 lượt). Với lời nhắc: hoặc chạy F1 + lời nhắc oracle trên X-VLA E2 (40 lượt), hoặc ghi rõ là hạn chế | Cao |
| A6 | Dừng chưa thử trên F0. Ghi chú của bạn: "F0 overshoot thấp hơn nên hiển nhiên kém hơn" | **Còn**. Không hiển nhiên, và thí nghiệm này có lợi cho bạn | X-VLA F0 E2: 10/20 T1 và 1/20 T3 hoàn thành rồi overshoot, tức 11 lượt có thể cứu, so với 16 của F1. Nếu F0 + dừng khoảng 6/40 còn F1 + dừng 9/40, phần chênh chính là đóng góp của huấn luyện có bộ nhớ (tăng p_c), đúng luận điểm "hai bộ đọc". Nếu không có số này, hội đồng có thể nói kết quả dương không cần F1. Quỹ đạo F0 đã ghi sẵn (`evaluation/xvla_e2_f0_mem_on_20261122`), nên phát lại có dừng chạy được bằng CPU | Chạy phát lại có dừng H3 trên X-VLA F0 E2 bằng `fork_halt_replay.py` (giống H3 trên F1), thêm một dòng vào Bảng 4.7 | Cao |
| A7 | Bộ ghi thị giác chỉ 20% (Bảng 4.6). Ghi chú của bạn: "stupid hoặc outdated" | **Đúng, không lỗi thời** | ch4:219–221: V1 20%, V3 17%, V4 20% trên E2, so với 49–65% ở tập phát triển. Bản hiện tại đã nêu thẳng và có bản hợp nhất 57% | Giữ số liệu. Đổi cách định vị: kênh thị giác nuôi lời nhắc, còn tiến độ dùng để dừng là hợp nhất đa kênh. Đây cũng là framing của bản đề xuất "halt là một phần bộ nhớ" | Trung bình |
| A8 | Dừng 9/40 = 8 T1 + 1 T3; chuỗi dài chưa cải thiện | **Đúng** | ch4:251, ch4:259 | Nói thẳng ở 4.7 và Ch5 rằng bằng chứng cho đa chu kỳ chỉ là 1/20 (cộng 1/6 ở tập seen) | Trung bình |
| A9 | Mệnh đề 2 không nối với thực nghiệm | **Còn** (nay là Mệnh đề 1) | ch3:219–228 chỉ bình luận định tính. Thay số E2: p_c = 16/40, p_o = 16/16, r = 9/16, ρ = 9/9 cho Δ = 0,4 × 1 × 1 × 9/16 = 9/40, khớp đúng kết quả | Thêm một câu thay số này vào ch4 (Mục 4.4) | Trung bình (rẻ, lợi lớn) |
| A10 | Lỗi Fréchet ở phụ lục | **Còn** (nay ở A.3) | proofs.tex:82: bất đẳng thức Fréchet cho P(A∩B∩C) ≥ P(A)+P(B)+P(C)−2, không cho dạng tích. Dòng 79 (c^N) cũng cần độc lập giữa các chu kỳ | Hoặc thêm giả định độc lập, hoặc đổi thành cận Fréchet: r ≥ c^N − m̄ε − (1 − κ_s) | Trung bình |
| A11 | Mệnh đề 1 (không nhìn trước) và bất biến FSM là hiển nhiên | **Đã sửa** | Mệnh đề không nhìn trước đã bỏ, nay là ràng buộc (ch3:27). Bất biến đã hạ thành "Nhận xét 1" (ch3:87). Tóm tắt không còn câu "chứng minh hai tính chất" | Không cần làm thêm. Có thể bỏ "chứng minh rằng không thể tồn tại" ở proofs.tex:106, vì dữ liệu cho thấy bước cố định chọn nhìn lại cũng đạt 9/40 | Thấp |
| A12 | 3.1 không phát biểu mục tiêu và tiêu chí thành công | **Đã sửa** | ch3:5–36 (S, SCR, SR = p_c(1−p_o), mục tiêu, 3 ràng buộc). ch4:97 trỏ về | Không | — |
| A14 | Hai mô hình có ngân sách khác nhau; 3.4 mô tả một cấu hình LoRA cho cả hai. | **Còn**, và text đang sai | ch3:147 ghi r=16, α=16, W_q/W_v action expert. Config X-VLA (`xvla_mem_adapter_v2.json`): r=8, α=16, all-linear, cộng huấn luyện toàn phần soft_prompt_hub, action_encoder, action_decoder; LR theo nhóm; 5.000 bước, batch 32 | Tách hai cấu hình trong 3.3 hoặc thêm hai dòng vào Bảng 4.1 (rank, module, tham số) | Cao |
| A15 | Lỗi tái lập môi trường cần là hạn chế chính. | **Một phần** | ch4:27 đã dẫn hướng dẫn của tác giả về replay không ổn định, nhưng ch4:42 chỉ nói ảnh hưởng tới việc chọn tác vụ, và ch5:7 không liệt kê. Khóa luận ghi "nguyên nhân chưa xác định", nên không nên quy cho tác giả | Thêm một câu vào hạn chế ở Ch5: mọi tỷ lệ đo trên môi trường tái dựng, không so được với số công bố. Đưa đoạn tái lập xuống cuối 4.1 hoặc vào phụ lục | Trung bình |
| A16 | Kết luận suy giảm SmolVLA chưa có kiểm định ghép cặp | **Một phần** | Đã có McNemar F0/F1-off p = 0,035, bootstrap [−30; −4] (bản e6 ngày 25/11), nhưng bảng đó không còn trong ch4 hiện tại (ch4:337, ch4:366 không có p). Vẫn chỉ một lần huấn luyện | Thêm lại một câu có p = 0,035 và ghi rõ một seed huấn luyện | Trung bình |
| A17 | Ngưỡng hình học đặt tay | **Còn** | Bảng A.5 (proofs.tex:113–131) chỉ có giá trị và ý nghĩa, không có nguồn | Thêm cột "chọn trên": demo tác giả (tập phát triển 198 quỹ đạo) hay giá trị mặc định | Trung bình |
| A18 | Thời gian tăng gấp 5 lần, trái với "gọn nhẹ" | **Một phần**, ghi chú của bạn đúng | ch4:130 đã nêu 213 s lên 1.066 s; ch5:7 có nêu độ trễ. "Gọn nhẹ" ở ch1 nói về mô hình | Thêm một vế ở ch1/ch3 rằng "gọn nhẹ" chỉ ngữ cảnh, còn bộ ghi tốn thời gian | Thấp |
| A19 | F1 kém F0 trên SmolVLA; mọi tỷ lệ sát sàn | **Đúng** | Bảng 4.2. ch4:130 viết "chênh lệch là 10 điểm" nhưng khoảng là [−20; −2,5], sai dấu | Ghi "F1 thấp hơn F0 10 điểm". Nói rõ ở 4.7 rằng lời nhắc không giúp SR | Trung bình |
| A20 | Can thiệp xóa bộ nhớ chỉ 3 ca | **Đúng**, đã thừa nhận | ch4:311 | Không cần thêm | — |
| A21 | Định vị lại quanh chẩn đoán "hoàn thành nhưng không biết dừng" | Gợi ý, không phải lỗi | ch4:199 và ch3:3 đã đi theo hướng p_c/p_o | Đưa câu chẩn đoán này lên tóm tắt và đóng góp | Trung bình |

## B. Trình bày

| # | Ý của thầy | Kết luận | Bằng chứng | Đề xuất | Ưu tiên |
| --- | --- | --- | --- | --- | --- |
| B1 | Ch5 "giải quyết triệt để", "không dừng non", "vững chắc p=0,031", "tiên phong", "bước nhảy vọt" | **Đã sửa** | Không còn trong tex | — | — |
| B2 | Ch5 "hoàn toàn có thể tích hợp qua giao diện ngôn ngữ" | **Còn** | ch5:3 | Thay bằng câu đúng với số liệu: lời nhắc tăng SCR trên X-VLA nhưng không tăng SR; tín hiệu kết thúc phải đọc từ bộ nhớ | Cao |
| B3 | "Kiểm chứng thành công khả năng chuyển giao trên hai kiến trúc" | **Còn** (ở 4.7) | ch4:366; ch4:368 "củng cố vững chắc" | Đổi thành "triển khai được trên hai kiến trúc"; bỏ "vững chắc" | Cao |
| B4 | "Giàu triển vọng", "tiệm cận năng lực hành động tự chủ", hướng đa robot | **Còn** | ch5:9 | Viết lại hướng phát triển theo hạn chế: lời nhắc oracle, đa chu kỳ, bộ ghi async, robot thật | Trung bình |
| B5 | Tóm tắt thiếu gap và số liệu; hai câu đầu lủng củng | **Còn** | abstract:5 ("Giải pháp thường thấy… Để giải quyết…"), abstract:9 không có số | Thêm gap (bộ nhớ hiện có là hộp đen, khó kiểm chứng), 3 con số (0/40 → 9/40, SCR 0,35 → 0,49, 32/50 so với 23/50) và kết quả âm | Cao |
| B6 | Từ khóa "Tác vụ long-horizon" | **Còn** | abstract:11 | Đổi thành "Tác vụ chuỗi dài" | Thấp |
| B7 | Mục lục lệch một trang từ Ch5 | **Đã sửa** | PDF hiện tại: Ch5 trang 46, tài liệu tham khảo 48, phụ lục 54, khớp mục lục | — | — |
| B8 | Tiêu đề chung chung "3 PHƯƠNG PHÁP", "A PHỤ LỤC" | **Còn** | main.toc | Tùy quy định của trường. Phụ lục nên có tên, ví dụ "CHỨNG MINH VÀ THAM SỐ" | Thấp |
| B9 | 4.1 mở đầu bằng một trang về lỗi tái lập | **Còn** | ch4:27–42 đứng trước bảng cấu hình | Đưa xuống cuối 4.1 hoặc vào phụ lục (gộp với A15) | Trung bình |
| B10 | Lặp ý "hộp đen, tốn tài nguyên"; overshoot giải thích nhiều lần | **Còn** | ch1:31, ch2:20, ch2:56; overshoot ở ch3:207, ch4:132, ch4:180, ch4:199 | Giữ một chỗ cho mỗi ý, các chỗ khác trỏ về | Thấp |
| B11 | Ba đóng góp dài, khẳng định trước; tính từ mạnh | **Còn** | ch1:25 "hết sức nghiêm ngặt", ch1:35 "cốt lõi", ch1:55 "rạch ròi", ch1:59 "bóc tách nguyên nhân" | Rút gọn, thêm kết quả âm | Trung bình |
| B12 | RQ gộp hai ý | **Còn** | ch1:43–47 (RQ2 và RQ3 mỗi câu có hai câu hỏi) | Tách hoặc gộp thành một câu hỏi chính | Thấp |
| B13 | Ch2 lẫn phần của khóa luận (2.3) và dùng F0/F1 trước khi định nghĩa | **Một phần** | F0/F1 không còn ở Ch2. Phương trình (2.3) C_t = R_B(ℓ, M_t) và đoạn cuối 2.1 vẫn trình bày cách tiếp cận (ch2:22–27) | Chuyển phương trình sang Ch3 | Thấp |
| B14 | Thiếu bảng so sánh các cơ chế bộ nhớ | **Còn** | Ch2 không có bảng | Thêm bảng 6 phương pháp × (thông tin lưu, chi phí, kiểm chứng được không) | Trung bình |
| B15 | Thiếu trích dẫn SigLIP, SmolLM2, Florence-2, MuJoCo, robosuite | **Còn** | references.bib không có các khóa này | Thêm 5 mục bib | Thấp |
| B16 | Ch3 thiếu V1/V3/V4 và quy tắc proprio | **Một phần** | ch3:130 và ch3:217 tả kênh thị giác, proprio, hợp nhất nhưng không gọi tên V1/V3/V4; tên chỉ xuất hiện ở ch4:207 | Thêm một bảng nhỏ V1, V3, V4, proprio (khác nhau ở đâu, dùng cho lời nhắc hay để dừng) | Trung bình |
| B17 | ψ, k_min, E2 chưa định nghĩa | **Một phần** | ψ nay "đúng theo mặc định" (ch3:215), nên định nghĩa mà không có tác dụng. k_min không có giá trị ở đâu. "E2" dùng ở ch4:207, ch4:211, ch4:281 mà không định nghĩa | Bỏ ψ; ghi giá trị k_min; thay "E2" bằng "tập unseen 40 lượt" hoặc định nghĩa ở Bảng 4.0 | Trung bình |
| B18 | Không có mã giả | **Còn** | — | Thêm một Algorithm cho vòng điều phối (cập nhật bộ nhớ, truy vấn sớm, dừng) | Thấp |
| B19 | Hình 3.4 chỉ vẽ SmolVLA | **Còn** | ch3:149–154 | Thêm chú thích X-VLA hoặc một hình con (gộp với A14) | Thấp |
| B20 | Ví dụ "vật A vào hộp X" không thuộc phần đã cài | **Còn** | ch3:50–57 | Đổi sang ví dụ chu kỳ T3 (bát trở về đĩa) | Thấp |
| B21 | Từ tiếng Anh xen lẫn | **Còn** | performance (ch2:71, ch4:204), gap và edge case (ch4:257), latency (ch4:229), set up và policy (ch4:42), task/state (ch4:42, ch4:195), logged trace (ch4:197), overshot (ch4:281) | Thay toàn bộ | Thấp |
| B22 | Lỗi chính tả | **Một phần** | "Covarage" và "cầu hình tương từ" đã sửa. Còn "quy đạo" (ch4:229) | Sửa | Thấp |
| B23 | Tên mã khó nhớ, cần bảng đầu chương | **Một phần** | Bảng 4.1 có B0/F0/F1/F1-off/F1 + điều phối. Chưa có V1/V3/V4, E2, "chế độ giám sát ngầm" | Mở rộng bảng | Thấp |
| B24 | Ch5 gần 2 trang | **Còn** | PDF: trang 46–47 | Rút còn khoảng 1,5 trang khi viết lại B2–B4 | Thấp |
| B25 | Tài liệu tham khảo: ghi chú thừa, trang dự án, danh sách tác giả dài | **Còn** | Ghi chú "Bản mới nhất được rà soát: v2", "chưa phải bản xuất bản hội nghị", "Phiên bản paper tách biệt…" (references.bib:48, 62, 87); balanceddiet2026 trỏ tới sgs-rl.github.io (:76); rt22023 54 tác giả, rt12022 51, saycan2022 45 | Xóa ghi chú; dùng link arXiv; dùng style rút gọn "et al." sau 3–6 tác giả | Thấp |

## Gợi ý thứ tự trong 5 ngày

1. **Sửa sai sự thật, gần như không tốn gì**
2. **Hạ giọng theo số liệu:** A1, B2, B3, B4, B5, kèm A9 (thay số vào Mệnh đề 1) và A10 (Fréchet).
3. **Thêm dữ liệu đã có sẵn:** SmolVLA B0 0/40 (A4), dòng oracle trong Bảng 4.7 (A5), McNemar p = 0,035 (A16).
4. **Chạy thêm nếu còn thời gian:** phát lại có dừng trên X-VLA F0 (A6, chạy CPU, quỹ đạo đã có) là ưu tiên. Lời nhắc oracle trên X-VLA (A5) và X-VLA B0 trên E2 (A4) tốn GPU hơn.
5. **Trình bày:** B9–B25.