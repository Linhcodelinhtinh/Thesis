# Rà soát hình và ảnh chụp trong khóa luận — 28/11/2026

## Phạm vi và cách đọc kết quả

- Đối tượng là 12 hình thực sự xuất hiện trong `docs/thesis/latex/main.pdf` (67 trang; SHA-256 `e55cd073dc8dbc4e419fe3ecb82aa64816e12315486e482ac95f38e4da26eae6`), đối chiếu với nguồn chính `docs/thesis/latex/content/`. Các trang dưới đây là số in trên bản thảo, không phải số trang của trình đọc PDF.
- Đã xem trực quan từng trang chứa hình; đối chiếu caption, đoạn giải thích, mã tạo hình, log/summary/manifest hiện có và một số file cấu hình gốc. Đã kiểm tra hash của các nguồn trực tiếp trong `evidence/thesis_figure_sources.json`, hash hai ảnh mở đầu và ảnh Hình 4.4; các hash này khớp. Kiểm tra số cột Hình 4.6 với sáu dãy số theo task trong summary local.
- Đây là review, không chỉnh ảnh hoặc kết quả. Không khẳng định đã xác minh độc lập toàn bộ hình học, động lực học mô phỏng, điều kiện benchmark, hoặc độ đúng của từng nhãn sự kiện. Các hình khác trong thư mục nhưng không được nhúng vào bản PDF nằm ngoài phạm vi; các bảng không được kiểm toán toàn diện.
- Phân loại: **Cao**: dễ gây kết luận sai; **Vừa**: cần bổ sung để tránh hiểu lầm hoặc phục dựng; **Thấp**: chất lượng trình bày. Mức độ nói về rủi ro của cách trình bày, không mặc định rằng ảnh bị tạo giả.

## Các vấn đề cần ưu tiên trước bảo vệ

1. **Cao — Hình 4.2: ví dụ memory không trùng thời điểm bộ chấm ghi nhận hoàn thành.** Cùng episode T1 event state 7, `queries.jsonl` tại bước 312 ghi `bowl: 1 observed returns. History incomplete.`; `observations.jsonl` tại bước 312 ghi `completed_subgoals=0`, và mốc đầu tiên của bộ chấm là 409. Hình chép đúng prompt, nhưng mô tả phải tách **đếm do writer dự đoán** khỏi **mốc của evaluator**. Chênh lệch 97 bước không tự nó chứng minh annotation vật lý nào đúng, vì tiêu chí và độ trễ của hai bộ có thể khác nhau. Không gọi fact ở bước 312 là mốc hoàn thành đã được bộ chấm xác thực. Cần kiểm tra video/nhãn độc lập nếu muốn khẳng định writer đúng hay false positive. Nguồn: `experiments/evaluation/decision_event_dev12_t1_t3_20261120_wsl/episodes/T1_F1_seen_state7/{queries,observations}.jsonl`.
2. **Cao — Hình 4.3: diễn giải coi nhiều lần truy vấn như một chunk.** Text nói từ tiếp cận ở 110, trượt ở 142 tới nâng rỗng ở 240 là tiếp tục thực thi quỹ đạo đã hoạch định trước. Nhưng `queries.jsonl` của chính nhánh shadow state 7 ghi truy vấn tại 110, 120, 130, 140, 150, …, 240. Không thể nói hành động tại 240 thuộc cùng chunk với hành động ở 110 hoặc 142. Ảnh vẫn là ví dụ một lượt thất bại; muốn chứng minh lỗi stale chunk cần quan sát sát trong **một** khoảng 10 bước, log action, thời điểm thay đổi và bằng chứng tương ứng. Đổi đoạn hiện tại sang mô tả quan sát, tránh khẳng định nguyên nhân chưa được cô lập.
3. **Cao — Hình 4.3 và 4.4 đang đảo trái–phải tương đối.** Hai episode có cùng hash trạng thái ban đầu; frame 0 của hai video agentview thô gần như trùng (MAE 0,335/255). Script `scripts/generate_failure_figure.py` lật dọc Hình 4.3; nguồn Hình 4.4 ghi xoay 180°. Kiểm tra pixel cho thấy ô đầu Hình 4.3 đúng bằng frame video lật dọc. Hai cách này khác nhau đúng một phép lật ngang, nên ảnh cặp ghép thể hiện bố cục gương. Xác minh quy ước camera bằng renderer và metadata gốc, rồi thống nhất phép biến đổi cho hai nhánh; không suy đoán cách nào đúng chỉ từ hai hình.
4. **Cao — Hình 3.4 và đoạn giải thích ghi sai phạm vi LoRA; alpha cũng sai.** Hai adapter SmolVLA F0/F1 được export có `r=16`, `lora_alpha=16`, target là `lm_expert` `q_proj`/`v_proj`; không phải `alpha=32` như Chương 3 dòng 147. Script training cũng đặt `lora_alpha=args.rank`. Màu đỏ toàn bộ Action Expert và biểu tượng lửa tạo ấn tượng toàn bộ expert được cập nhật, trong khi run config chỉ liệt kê các ma trận LoRA trainable. Vẽ rõ trọng số expert nền đóng băng và các nhánh LoRA Q/V được học; ghi thông số riêng theo từng backbone. Kiểm tra thêm câu learning rate chung ở Chương 4: run config SmolVLA ghi `2e-5`, còn bản thảo nêu `5e-5` cho hai mô hình. Nguồn: `experiments/training/results_f{0,1}_author_split_v2/output_f{0,1}/pretrained_model/adapter_config.json`, run config F1 và `scripts/train_memory_sft.py` dòng 147–153.
5. **Cao — Hình 4.4: không coi một cặp thành công/thất bại là bằng chứng trigger gây thành công.** Hai nhánh state 7 có cùng initial-state hash và seed; shadow 0/1, event 1/1, nhưng chúng có thể rẽ nhánh sau các lần truy vấn trước đó. D2 toàn bộ 24 cặp SmolVLA có một thành công mỗi nhánh; paired success difference bằng 0. Do đó câu “truy vấn đúng lúc giúp robot hoàn thành” và “ngắt sớm giúp cải thiện” cần chuyển thành mô tả kết quả mẫu và chênh lệch quan sát được, không khẳng định nguyên nhân/lợi ích tổng quát. Đối chứng can thiệp tại một query được báo riêng và không chứng minh toàn bộ hiệu ứng lịch truy vấn. Nguồn: `evidence/closed_loop_cases.md`, `evidence/d2_t1_event_success_video_20261121.json`.
6. **Vừa–cao — Hình 4.6: truy vết và độ mạnh kết luận.** Các cột theo task khớp summary local hiện có: SmolVLA B0/F0/F1-off = 37/32/23 trên 50; X-VLA = 47/44/46. Nhưng `build_thesis_figures.py` có dãy số dự phòng hard-code khi thiếu summary X-VLA (và F0 SmolVLA), trong khi manifest hình không ghi ba summary X-VLA. Hiện ba summary X-VLA tồn tại và khớp các dãy fallback, song không chứng minh được từ manifest rằng lần dựng PDF đã đọc chính những file đó. Nên bỏ fallback để fail-fast, bổ sung hash cho cả sáu đầu vào và ghi ngày/giao thức. Chỉ 5 lượt/task, custom local NON-COMPARABLE_OFFICIAL_PAPER; không suy ra “dung lượng lớn và biểu diễn tư thế tuyệt đối” là nguyên nhân duy trì tốt hơn vì hai mô hình thay đổi đồng thời nhiều yếu tố. Thử tái lập B0 SmolVLA ở môi trường khác đạt 33/50 so với 37/50 lịch sử, chỉ 34/50 kết quả cặp trùng; đây là diagnostic có nhiều khác biệt môi trường, không phải hiệu ứng riêng của một thư viện.

## Kiểm tra từng hình

### Hình 1.1 — Nhập nhằng quan sát T3 (trang 1)

Hai ảnh có hash khớp sổ `closed_loop_cases.md`; lấy từ cùng rollout T3 F1 lịch sử, bước 190 và 863. Tiến độ 1/3 và 3/3 là mốc của bộ chấm, không phải đếm do writer; hình không ghi nguồn, step, điều kiện này. “Tiếp tục/kết thúc” là hành động cần thiết theo mục tiêu, không phải đã chứng minh policy tự dừng. Ảnh có sự khác nhau về tư thế robot, do đó minh họa quan sát **tương tự**, không chứng minh hai đầu vào đầy đủ (RGB và proprioception) trùng nhau. Đề nghị bổ sung caption ghi nguồn, bước, góc nhìn, 1/3–3/3 theo evaluator và phạm vi minh họa.

### Hình 3.1 — Vòng điều khiển (trang 16)

Sơ đồ có ích nhưng chưa biểu đạt đủ phương trình 3.1: thiếu đường quan sát `o_q` trực tiếp vào VLA; hình hiện vẽ thông tin qua writer/text. Hộp điều phối ghi dừng khi `k ≥ K` nhưng quy tắc thực tế còn điều kiện kẹp mở, ranh giới query và có thể có điều kiện phụ; ví dụ `k ← k+1` chỉ là giản lược writer. Nhãn đầu vào `o_t` bao cả ảnh biểu diễn “trạng thái robot”, trong khi chỉ dẫn `ℓ` được dùng sau đó; cần làm rõ. Hình ảnh `overview_assets/libero_frame.png` và `franka_panda.png` chưa có receipt nguồn/hash trong manifest figure. Ghi “sơ đồ khái niệm”, thêm mũi tên quan sát vào policy và điều kiện dừng hoặc tham chiếu công thức; lập provenance cho hai ảnh nhúng.

### Hình 3.2 — Sự kiện và quan hệ khi che khuất (trang 18)

Logic phân biệt quan hệ hiện tại `unknown` và sự kiện lịch sử phù hợp với ý tưởng bảo thủ. Tuy nhiên tình huống A/hộp X–Y là minh họa khái niệm, không phải kết quả T1/T3 hay xác nhận khả năng theo dõi identity khi che khuất. Caption nên nói rõ giả định nhận dạng A đúng sau che khuất, ảnh là ví dụ, và một sự kiện lịch sử từng được ghi có thể sai nếu detector sai; không hàm ý sự kiện tồn tại vĩnh viễn thì luôn đúng.

### Hình 3.3 — Trục thời gian bằng chứng (trang 19)

Thứ tự `τ ≤ ν ≤ q` minh họa sự kiện đã được xác nhận trước truy vấn, phù hợp tính không nhìn trước. Nhãn đỏ “Chưa khả dụng tại q” đặt bên phải q dễ bị hiểu là **cùng sự kiện** vừa khả dụng lại không khả dụng; các ô phía trên cũng không gắn ranh giới rõ. Nên ghi rõ đây là sự kiện khác có `ν₂ > q` hoặc bỏ ô đỏ; làm rõ không nhìn trước không đảm bảo fact đúng hoặc quan sát đầy đủ.

### Hình 3.4 — SmolVLA / LoRA (trang 21)

Các mô-đun khái quát có cơ sở: SmolVLA dùng SmolVLM2 và action expert/flow matching ([nguồn tác giả](https://huggingface.co/blog/smolvla)). Tuy vậy biểu diễn toàn bộ expert được huấn luyện gây hiểu lầm; alpha và learning rate có bất nhất như ưu tiên 4. Nên thể hiện các nhánh LoRA trên Q/V và giải thích hình chỉ mô tả SmolVLA, không phải thông số X-VLA.

### Hình 3.5 — Truy vấn sớm (trang 23)

Hình vẽ ví dụ một query ở bước 3 thay vì chờ 10, khớp kiểu hiện tượng D2 có lưu vết. Nhưng hình không nêu đó là ví dụ cụ thể hay sơ đồ giả định, và không hiển thị `p`, `k_min`, trường hợp không đủ evidence hoặc hết horizon. Ghi rõ mốc 2 là thời điểm fact khả dụng, mốc 3 là query sau 3 action; không suy ra mỗi biến cố thực tế đều gây query sớm hay giảm độ trễ. Kiểm tra lại điều kiện tồn tại trigger khi dùng công thức ở đoạn kế bên.

### Hình 4.1 — Chai trong replay (trang 27)

Diagnostic `demo_33` ghi restore max error 0, warm-up 20 bước, chai nghiêng 107,261° ở replay; ảnh refined frame 0 cho thấy chai đứng. Ảnh mô tả chênh lệch một ca, không chứng minh nguyên nhân cũng như không suy rộng toàn benchmark. Ảnh released không chứa pose số để đối chiếu trực tiếp. Nêu rõ dataset revision `6df130c05b82e09294fa9534e84a069687b72d33`, nhãn replay vs ảnh refined và phép biến đổi; giữ nguồn trace và hash theo `docs/LIBERO_MEM_AUTHOR_RUNTIME.md`. Không gọi phần trăm góc là giá trị của ảnh published.

### Hình 4.2 — Ví dụ prompt (trang 28)

Nội dung bước 0 và 312 khớp `queries.jsonl`. Phải phân biệt fact do writer tạo với evaluator: tại 312 evaluator 0/1 và tại 409 mới ghi 1/1. Thêm episode, writer, chế độ và lưu ý này vào caption/đoạn giải thích. Lời “có bằng chứng” mô tả nguồn gắn evidence ID, không phải bảo đảm chính xác; xem ưu tiên 1.

### Hình 4.3 — Thất bại chunk SmolVLA (trang 31)

Đúng nguồn là F1 shadow T1 seen state 7, seed 42, source demo_8; summary là thất bại 0/1. Bốn khung trích từ hai video ở 0, 110, 142, 240. Kiểm tra phép lật và sửa diễn giải nhiều chunk theo ưu tiên 2–3. Các nhãn “trượt kẹp” và “nâng rỗng” cần được xác nhận từ video liên tục và log, thay vì suy nguyên nhân từ bốn frame; hiện script không ghi hash video, output hay phép cắt trong manifest. Thêm tên camera, state/seed, điều kiện và mốc vào caption.

### Hình 4.4 — Lượt event T1 (trang 33)

Receipt và hash ảnh khớp; source là event state 7, bước 0/142/409/1000, agentview ở trên và wrist ở dưới. Bước 409 là mốc subgoal; terminal success chỉ được ghi ở cuối 1.000 bước. Là cặp với Hình 4.3 nhưng bị lật ngang tương đối. Ghi hai góc nhìn và phân biệt mốc subgoal/terminal, giới hạn kết luận theo ưu tiên 3 và 5. Đoạn Chương 4 nói cả 56 requery SmolVLA xuất phát từ “bằng chứng sự kiện mới được xác thực” quá mạnh: audit ghi 56 quyết định đều có evidence ID, nhưng chỉ 41 bổ sung ID mới; 15 còn lại là thay đổi `History incomplete` dùng ID đã có. Có ID không bảo đảm fact đúng hoặc evidence mới tại thời điểm query.

### Hình 4.5 — Không đặt được sách (trang 39)

Manifest hash khớp video F1-off và file hình; script kiểm tra cùng seed 3559, init 17, B0 success, F1-off failure, `ever_lifted=true`, `ever_placed=false`. Bốn ảnh là một episode F1-off, không trực quan chứng minh mọi episode hay bản thân nguyên nhân suy giảm. Có thể nêu rõ task ID đánh số từ 0, init 17, seed, sample F1-off, chỉ số khung video 0/77/103/1000; phân biệt frame với action step nếu chưa đối chiếu quy ước ghi. Kích thước nhỏ khiến quyển sách và tiếp xúc khó nhìn: phóng to vùng tương tác có ghi crop, giữ một khung toàn cảnh.

### Hình 4.6 — Biểu đồ E6 (trang 40)

Đã đối chiếu cả 60 cột với summary local, các tổng và task 5 SmolVLA 5/1/0 khớp. Có 5 episode/task; màu và hatch hỗ trợ phân biệt nhưng biểu đồ, legend và chữ nhỏ trong PDF. Ghi số mẫu, ID task bắt đầu từ 0, nguồn local/phiên bản và nhãn NON-COMPARABLE trong caption; phóng to hoặc tách hai panel. Không dùng biểu đồ để gán nguyên nhân theo kích thước hay biểu diễn hành động. Khắc phục provenance và fallback như ưu tiên 6.

## Ghi chú vận hành

- Thư mục có nhiều PDF/ZIP xuất cũ. Hai ZIP `output/thesis_overleaf.zip` và `docs/thesis/thesis_overleaf.zip` là các snapshot khác nhau, không nên mặc định phản ánh PDF đã review; cả hai không chứa hai ảnh mở đầu mới nhưng source trong từng ZIP được kiểm tra không có tham chiếu `includegraphics` thiếu file. Khi tạo bản nộp cần đồng bộ source/ảnh, dựng lại và kiểm tra list of figures, hash bản PDF và nội dung ZIP.
- Không tái chạy benchmark hay training trong review này. Một số file experiment bị `.gitignore`; cần bảo quản riêng video, log, run config, adapter config, bản kê hash và mã dựng để tái kiểm.
- Mã dựng hình và các file gốc có nhiều phiên bản; không tự tái sinh hình hoặc sửa luận văn trong đợt review để tránh ghi đè các thay đổi hiện có.
