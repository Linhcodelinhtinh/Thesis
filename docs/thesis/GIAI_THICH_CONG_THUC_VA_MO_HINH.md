# Giải thích công thức và mô hình của khóa luận VLA

Tài liệu đi theo bản LaTeX chính của khóa luận *Nâng cao khả năng xử lý tác vụ chuỗi dài cho mô hình VLA trong điều khiển Robot*. Các mục dưới đây giải thích 34 phương trình đánh số, các biểu thức viết trong dòng, giả định của các chứng minh và cách mã thực nghiệm tính những đại lượng đó. Các ví dụ số có ghi rõ mục đích minh họa. Số phương trình theo bản LaTeX trong workspace ngày 29/11/2026. [Bản thảo chính](latex/main.tex)

## 1. Một lượt điều khiển diễn ra như thế nào

Ở bước $t$, camera và cảm biến tư thế cho quan sát $o_t$. Bộ ghi cập nhật bộ nhớ $M_t$. Tại một bước truy vấn $q$, bộ đọc lấy dữ kiện đã khả dụng trong $M_q$, kết hợp với chỉ dẫn gốc $\ell$ và sinh văn bản $C_q$. VLA nhận ảnh, trạng thái robot và văn bản để dự đoán một đoạn hành động. Bộ điều khiển OSC thực thi từng lệnh và sinh ra quan sát tiếp theo thông qua mô phỏng. Bộ điều phối chọn tiếp tục đoạn cũ, bỏ phần chưa chạy để hỏi VLA sớm, hoặc chuyển sang giữ tư thế với kẹp mở. Bộ chấm đọc trạng thái mô phỏng để đo tiến độ và thành công. Hai luồng này dùng thông tin khác nhau.

| Ký hiệu | Cách đọc |
|---|---|
| $t,q,q'$ | Bước quan sát hoặc điều khiển, bước truy vấn hiện tại, bước truy vấn kế tiếp |
| $T,H,s$ | Horizon của cả lượt, số hành động VLA dự đoán trong một lần gọi, số hành động tối đa trước lần gọi định kỳ |
| $x_t,o_t,h_t$ | Trạng thái đầy đủ, phần quan sát được phép dùng, lịch sử quan sát và hành động |
| $z_t,\hat z_t,N$ | Tiến độ theo định nghĩa tác vụ, tiến độ bộ ghi suy ra, số chu kỳ đích |
| $\tau,\nu,\tau_h$ | Mốc sự kiện ước lượng, mốc bằng chứng khả dụng, mốc kích hoạt giữ yên |
| $p,r,\rho,\kappa$ | $p$ là số quan sát xác nhận trong Chương 3 và có nghĩa khác trong kiểm định. $r$ lần lượt chỉ hạng LoRA, bước sự kiện hoặc xác suất dừng kịp. $\rho$ là xác suất bảo toàn thành công. $\kappa$ là thời gian nội suy flow matching |
| $B,\theta,\phi$ | Ngân sách token, tham số nền, tham số thích ứng. $\phi_k$ trong bộ ghi là một vị từ, còn $\theta_g$ là ngưỡng độ mở kẹp |

Điều khiển **vòng kín** có nghĩa là các hành động được sinh lại theo quan sát hậu quả của các hành động trước. Một đoạn giữa hai truy vấn vẫn là điều khiển mở ở tầng VLA. OSC tiếp tục dùng phản hồi tư thế trong từng bước, còn bộ nhớ vẫn có thể đọc quan sát sau mỗi hành động. Tại 20 Hz, một bước tương ứng 50 ms thời gian mô phỏng, nên $s=10$ tương ứng 0,5 giây mô phỏng. Thời gian thực để tính một lượt còn bao gồm detector, xử lý ảnh, giao tiếp và suy luận. $H=50$ cho SmolVLA và $H=30$ cho X-VLA, cả hai đều có thể chỉ chạy 10 hành động đầu của đoạn. [Giao thức T1/T3](../../configs/benchmarks/libero_mem_t1_t3_protocol.json) · [Vòng lặp thực thi](../../src/evaluation/libero_mem_rollout.py)

## 2. Cơ sở toán học ở Chương 2

### 2.1 Tích lũy sai số trong học bắt chước (2.1)

$$
J(\pi)\le J(\pi^\star)+\mathcal O(\epsilon T^2).
$$

$\pi$ là chính sách học từ minh họa, $\pi^\star$ là chính sách chuyên gia, $J$ là tổng chi phí kỳ vọng trong $T$ bước. Trong kết quả của Ross và Bagnell, $\epsilon$ biểu thị sai số dự đoán hành động theo phân phối trạng thái của chuyên gia, với giả định chi phí từng bước bị chặn. Ở bước $t$, xác suất đã từng rẽ khỏi quỹ đạo chuyên gia bị chặn bởi tổng xác suất các lỗi trước đó. Nếu sai số trung bình là $\epsilon$ thì tổng trên toàn horizon có cỡ $T\epsilon$. Sau khi rẽ nhánh, phần chi phí tăng thêm có thể kéo dài đến $T$ bước. Hai yếu tố cho cận bậc $\epsilon T^2$. Đây là cận xấu nhất về dịch chuyển phân phối. $\epsilon$ trong định lý có nghĩa xác suất/sai số học bắt chước, khác với sai lệch cơ học tính bằng mét. Cận này không dự đoán trực tiếp SR hay SCR của một checkpoint cụ thể. [Ross và Bagnell, `2.1](https://proceedings.mlr.press/v9/ross10a.html)

Với không gian hành động rời rạc có $m$ lựa chọn ở mỗi bước, có thể có $m^T$ chuỗi độ dài $T$. Với hành động liên tục, phát biểu “tăng theo cấp số nhân” có thể hiểu sau khi rời rạc hóa để đếm. *Credit assignment* là bài toán suy ra hành động nào đóng góp vào thành công cuối lượt từ tín hiệu thưa. Nó giải thích độ khó chung của bài toán, còn SFT trong khóa luận có nhãn hành động chuyên gia ở từng mẫu.



### 2.3 Xấp xỉ chính sách dùng lịch sử (2.3)

$$
C_t=R_B(\ell,M_t),\qquad
\pi(a_t\mid h_t,\ell)\approx\pi(a_t\mid o_t,C_t),
\qquad |C_t|\le B\ll KN_v.
$$

Vế trái là xác suất hay mật độ hành động nếu chính sách có toàn bộ lịch sử và chỉ dẫn. Vế phải dùng quan sát hiện tại cùng văn bản được chiếu từ bộ nhớ. Dấu $\approx$ biểu đạt mục tiêu thiết kế là giữ các khác biệt lịch sử có ích cho quyết định bằng một biểu diễn nhỏ. Bản thảo không định nghĩa độ đo sai khác giữa hai phân phối hoặc chứng minh chất lượng xấp xỉ. $|C_t|$ phải đọc là số token, được viết rõ bằng $|\operatorname{Enc}(C_q)|$ ở Chương 3. $B\ll KN_v$ diễn tả động cơ khi lịch sử thị giác dài, còn mức tiết kiệm phụ thuộc vào encoder và độ dài cụ thể. Trong runner, việc đọc prompt xảy ra tại bước truy vấn $q$.

### 2.4 POMDP, bộ lọc niềm tin và nhập nhằng quan sát (2.4)

Một POMDP có tập trạng thái $\mathcal X$, hành động $\mathcal A$, quan sát $\mathcal O$, nhân chuyển $P(x'\mid x,a)$, mô hình quan sát $\Omega(o'\mid x',a)$ và phân phối ban đầu. Khi phát biểu bài toán tối ưu tuần tự, người ta còn chỉ định thưởng hoặc chi phí và horizon hoặc hệ số chiết khấu $\gamma$. Tính Markov nói rằng khi đã biết $x_t,a_t$, phân phối trạng thái kế tiếp được xác định mà không cần thêm lịch sử. Với tác vụ lặp, có thể mô hình hóa $x_t=(x_t^{\rm phys},z_t)$ để trạng thái đầy đủ mang cả tiến độ. Trạng thái này có thể chứa tư thế, vận tốc và cấu hình vật mà camera và cảm biến tay gắp chỉ quan sát một phần.

$$
h_t=(o_0,a_0,\ldots,a_{t-1},o_t),\qquad
b_t(\mathcal S)=\Pr(x_t\in\mathcal S\mid h_t,\ell),\quad \mathcal S\subseteq\mathcal X .
$$

$b_t$ là phân phối hậu nghiệm trên trạng thái đầy đủ. Với trạng thái rời rạc, quy tắc Bayes dự đoán rồi hiệu chỉnh theo quan sát.

$$
\bar b_{t+1}(x')=\sum_x P(x'\mid x,a_t)b_t(x),\qquad
b_{t+1}(x')=\frac{\Omega(o_{t+1}\mid x',a_t)\bar b_{t+1}(x')}
{\sum_y\Omega(o_{t+1}\mid y,a_t)\bar b_{t+1}(y)}.
$$

Dạng liên tục thay tổng bằng tích phân thích hợp. Khi mô hình đã biết và điều kiện Markov đúng, các lịch sử cho cùng $b_t$ có cùng cơ sở dự đoán tương lai và ra quyết định. Đó là ý nghĩa của *thống kê đủ*. Khóa luận dùng $M_t=f(h_t)$ như một xấp xỉ có cấu trúc hướng tới quyết định cụ thể. [Kaelbling, Littman và Cassandra, `3](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf)

Giả sử $h_t^{(1)}$ và $h_t^{(2)}$ dẫn đến cùng $o_t,\ell$ nhưng có $z_t^{(1)}\ne z_t^{(2)}$ và hai tập hành động đúng rời nhau $\mathcal A_1\cap\mathcal A_2=\varnothing$. Chính sách chỉ thấy $o_t,\ell$ phải dùng cùng phân phối $p(a)$ nên $p(\mathcal A_1)+p(\mathcal A_2)\le1$. Nếu hai tình huống đồng xác suất, độ đúng tối đa trong bài toán hai trạng thái này là $1/2$. Trong T3, bát có thể nằm trên cùng chiếc đĩa sau lần trả thứ 2 và thứ 3. Hai mốc đòi hỏi tiếp tục và kết thúc tương ứng. Với ảnh chỉ *gần giống*, một chính sách vẫn có thể tận dụng dấu vết tức thời hoặc đường tắt liên quan thời gian.

**Liên hệ RL.** Một chính sách RL thường tối đa hóa $J_{\rm RL}(\pi)=\mathbb E_\pi[\sum_{t=0}^{T-1}\gamma^t r_t]$ bằng tín hiệu thưởng. Bản thảo dùng POMDP để mô hình hóa thông tin, dùng học bắt chước ngoại tuyến để thích ứng VLA, và dùng đánh giá vòng kín để đo kết quả. Các công thức huấn luyện không có cập nhật Q-value, Bellman, policy gradient hay thu thập rollout để tối ưu thưởng. FSM có liên hệ với Reward Machines ở cách mã hóa tiến trình bằng các chuyển tiếp, còn trạng thái FSM ở đây phục vụ bộ nhớ và điều phối. [Reward Machines, Icarte và cộng sự](https://proceedings.mlr.press/v80/icarte18a.html)



| Suy luận | Sinh hành động từ nhiễu qua trường vận tốc | Khử nhiễu lặp từ nhiễu và dự đoán đoạn sạch |

Soft prompt của X-VLA là các vector tham số học được chọn theo miền robot. Trong thí nghiệm LIBERO, cấu hình tác giả dùng `domain_id=3`. Văn bản `Memory: ...` là prompt ngôn ngữ của khóa luận, đi qua tokenizer như chỉ dẫn. [SmolVLA, công trình gốc](https://arxiv.org/html/2506.01844v1) · [Cấu hình SmolVLA đã pin](https://huggingface.co/lerobot/smolvla_libero/blob/31d453f7edd78c839a8bbc39744a292686daf0de/config.json) · [X-VLA, công trình gốc](https://arxiv.org/abs/2510.10274) · [Cấu hình X-VLA LIBERO](../../configs/models/x_vla_libero.yaml)

### 2.6 Flow matching tổng quát và hai hiện thực (2.5)

$$
\mathcal L_{\rm FM}=
\mathbb E_{\kappa,A,\epsilon,c}\!
\left[\|v_{\theta,\phi}(A_\kappa,\kappa,c)-u_\kappa(A,\epsilon)\|_2^2\right].
$$

$A$ là đoạn hành động sạch từ demo, $\epsilon$ là nhiễu Gaussian cùng kích thước, $\kappa\in[0,1]$ là thời gian của đường nhiễu, $c$ gồm đặc trưng ảnh, trạng thái robot và văn bản. Theo quy ước của mã SmolVLA, $A_\kappa=(1-\kappa)A+\kappa\epsilon$ đi từ hành động sạch tại 0 đến nhiễu tại 1. Lấy đạo hàm theo $\kappa$ cho $u_\kappa=\epsilon-A$. Mô hình học dự đoán vận tốc này bằng sai số bình phương. Khi suy luận, bắt đầu từ nhiễu và tích phân ngược từ 1 về 0. Với Euler, $x_{j+1}=x_j+\Delta\kappa\,v_{\theta,\phi}(x_j,\kappa_j,c)$ và $\Delta\kappa<0$. Ví dụ số một chiều $A=2,\epsilon=-1,\kappa=0{,}25$ cho $A_\kappa=1{,}25$ và $u_\kappa=-3$. $\kappa$ và số bước tích phân nằm trong một lần gọi chính sách.

SmolVLA trong LeRobot dùng $\kappa=0{,}001+0{,}999\,\mathrm{Beta}(1{,}5,1)$, 10 bước lấy mẫu theo cấu hình checkpoint, và mask ở phần đệm của đoạn demo. Chuẩn hóa trạng thái/hành động dùng thống kê checkpoint theo dạng $u_{\rm norm}=(u-\mu)/(\sigma+\epsilon_{\rm num})$, đảo về đơn vị checkpoint bằng biến đổi affine tương ứng. Ký hiệu $\epsilon_{\rm num}$ là hằng ổn định số, khác với nhiễu Gaussian và sai số bắt chước. Hai camera vào bộ tiền xử lý theo thứ tự và quy ước ảnh đã kiểm định. [Flow Matching, Lipman và cộng sự](https://arxiv.org/abs/2210.02747) · [LeRobot 0.6.1, mã SmolVLA](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/smolvla/modeling_smolvla.py) · [Adapter SmolVLA](../../src/models/smolvla/adapter.py)

**X-VLA dùng tham số hóa dự đoán đoạn sạch.** Cùng dạng hỗn hợp $A_\kappa=(1-\kappa)A+\kappa\epsilon$, nhưng mạng xuất $\widehat A_\theta$ để so với $A$. Với $\kappa>0$, có thể suy ra vận tốc tương đương qua phép đổi tham số.

$$
\widehat u_\kappa=\frac{A_\kappa-\widehat A_\theta}{\kappa},\qquad
\widehat u_\kappa-u_\kappa=\frac{A-\widehat A_\theta}{\kappa}.
$$

Với một kênh hồi quy MSE, MSE dự đoán hành động sạch bằng $\kappa^2$ lần MSE của vận tốc quy đổi. Điều này giải thích quan hệ với flow matching, đồng thời chỉ ra hai hàm mất mát thực tế có trọng số khác nhau. Tổng loss trong mã `ee6d` gồm ba thành phần.

$$
\mathcal L_{\rm X}=
100\!\sum_{j=1}^2\operatorname{MSE}(\widehat{\mathbf p}_j,\mathbf p_j)
+10\!\sum_{j=1}^2\operatorname{MSE}(\widehat{\mathbf r}_j,\mathbf r_j)
+\frac12\sum_{j=1}^2\operatorname{BCEWithLogits}(\widehat g_j,g_j).
$$

$j$ chỉ slot tay trong vector 20D. $\operatorname{MSE}(y,\hat y)$ là trung bình bình phương sai số. Với logit $l$ và nhãn nhị phân $g$, $\operatorname{BCEWithLogits}(l,g)=-g\log\sigma(l)-(1-g)\log(1-\sigma(l))$ với $\sigma(l)=1/(1+e^{-l})$. LIBERO dùng một tay, slot thứ hai được đệm trong dữ liệu. Khi suy luận, mã giữ một nhiễu $A_{\rm noise}$, giảm $\kappa$ từ $1$ xuống $1/10$, tạo $A_\kappa=\kappa A_{\rm noise}+(1-\kappa)\widehat A_{\rm prev}$ ở mỗi vòng và dự đoán lại $\widehat A$. Cuối cùng mã áp dụng sigmoid cho kẹp. Mười vòng này nằm trong một lần gọi chính sách. Công thức (2.5) là mô tả chung. Script SFT X-VLA cộng MSE có trọng số và BCE ở trên. [Forward và lấy mẫu X-VLA đã pin](https://huggingface.co/2toINF/X-VLA-Libero/blob/129e71460678b7236cee6fc9707f09d9fa0c3590/modeling_xvla.py) · [Action space ee6d](https://huggingface.co/2toINF/X-VLA-Libero/blob/129e71460678b7236cee6fc9707f09d9fa0c3590/action_hub.py) · [Script huấn luyện](../../scripts/xvla_v2/train_xvla_mem.py)

Loss đo việc dự đoán mục tiêu ngoại tuyến, trong khi SR đo kết quả của một quỹ đạo mà chính sách tự tạo, bao gồm phản hồi, sai số cơ học, chất lượng bộ ghi và quyết định giữ/dừng. Vì vậy giảm validation loss không suy ra cải thiện SR.

### 2.7 điều khiển robot

OSC điều khiển đầu gắp trong không gian thao tác. Gọi $q_{\rm joint}$ là vị trí khớp và $\mathbf J$ là Jacobian, vận tốc đầu gắp xấp xỉ $\mathbf J\dot q_{\rm joint}$. Sai số tư thế và vận tốc sinh gia tốc mong muốn $u=K_p e-K_d v$ với $K_d=2\sqrt{K_p}\,\zeta$ theo cấu hình robosuite. OSC đưa tín hiệu qua quán tính không gian thao tác $\Lambda=(\mathbf JM^{-1}\mathbf J^\mathsf T)^+$ với $M$ là ma trận khối lượng khớp và $+$ là nghịch đảo giả khi cần. Dạng minh họa của mô-men là $\mathbf J^\mathsf T\Lambda u+\tau_{\rm compensation}+\tau_{\rm null}$. Mã robosuite còn có lựa chọn tách vị trí/hướng và mô-men không gian null để giữ cấu hình khớp. Policy gửi đích pose và kênh kẹp. Trong giao thức SmolVLA T1/T3, `kp=150`, `damping_ratio=1`, lệnh delta được bão hòa theo cấu hình controller. [OSC của robosuite 1.4.0](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/controllers/osc.py) · [Cấu hình T1/T3](../../configs/benchmarks/libero_mem_t1_t3_protocol.json)

Để huấn luyện X-VLA trên dữ liệu từng ghi lệnh delta, script tạo đích tuyệt đối cho mỗi cặp trạng thái và hành động đã căn chỉ số. Gọi $\bar a=\operatorname{clip}(a_{1:6},-1,1)$, $\mathbf p_i$ là vị trí đầu gắp và $R_{{\rm site},i}$ là hướng của `grip_site`. Công thức sau cho đích tịnh tiến và đích xoay.

$$
\mathbf p_{{\rm goal},i}=\mathbf p_i+0{,}05\,\bar a_{1:3},\qquad
R_{{\rm goal},i}=\operatorname{Exp}_{SO(3)}(0{,}5\,\bar a_{4:6})\,R_{{\rm site},i}.
$$

Trường hợp ba delta xoay bằng 0 giữ **đích xoay trước đó**. Hướng được đưa về đúng hệ trục bằng $R_{\rm site}=R_{\rm body}R_z(-90^\circ)$ với quaternion nguồn `xyzw`. $\operatorname{Exp}_{SO(3)}$ chuyển vector trục-góc sang ma trận quay. Đo sai khác giữa hai ma trận $R_1,R_2$ dùng $\arccos(\operatorname{clip}((\operatorname{tr}(R_1^\mathsf T R_2)-1)/2,-1,1))$, rồi đổi sang độ khi báo cáo.

Biểu diễn xoay 6D lấy hai **cột** đầu của ma trận $R$. Khi giải mã hai vector $v_1,v_2$, Gram–Schmidt cho $b_1=v_1/\|v_1\|$, $u_2=v_2-(b_1^\mathsf T v_2)b_1$, $b_2=u_2/\|u_2\|$, $b_3=b_1\times b_2$. Sau đó $R=[b_1,b_2,b_3]$ được đổi thành axis-angle để gửi OSC tuyệt đối. Mã dùng hằng số ổn định trong phép chuẩn hóa. “6D” trong tên pose có thể chỉ 6 bậc tự do vật lý, còn “xoay 6D” là 6 giá trị để mã hóa **3** bậc tự do quay. Đó là lý do một hành động trên dây của X-VLA dùng $3+6+1=10$ giá trị cho một tay nhưng lệnh OSC cuối có 7. [Mã chuyển delta sang đích tuyệt đối](../../scripts/xvla_v2/abs_actions.py) · [Biểu diễn quay 6D, Zhou và cộng sự](https://arxiv.org/abs/1812.07035)

Nhãn kẹp X-VLA trong SFT là $\mathbf 1[a_{\rm grip}>0]$. Sau sigmoid ở inference, lệnh OSC kẹp là $+1$ nếu xác suất đóng lớn hơn $0{,}5$, và $-1$ ở các trường hợp còn lại. Ngưỡng này áp dụng cho **lệnh do chính sách phát ra**. Ngưỡng 0,055 m đo **độ mở vật lý** và dùng để chốt dừng. [Tạo nhãn X-VLA](../../scripts/xvla_v2/shard_handler.py) · [Giải mã lệnh OSC](../../src/simulator/xvla_mem_env.py)

## 3. Bộ nhớ và bộ điều phối ở Chương 3

### 3.1 Cập nhật, chiếu và sinh hành động (3.1)

$$
\begin{aligned}
M_t &= U(M_{t-1},o_t,a_{t-1}),\\
C_q &= R_B(\ell,M_q),\quad |\operatorname{Enc}(C_q)|\le B,\\
A_q &\sim \pi_{\theta,\phi}(\cdot\mid o_q,C_q),\qquad
A_q=(a_q,\ldots,a_{q+H-1}).
\end{aligned}
$$

$U$ là quy tắc cập nhật trực tuyến, có thể dùng hành động trước và quan sát hiện tại. Trước hành động đầu tiên, khởi tạo bộ nhớ và dùng $o_0$, chưa có $a_{-1}$. $R_B$ chọn và định dạng dữ kiện, $\operatorname{Enc}$ là tokenizer theo mô hình. Ký hiệu $\sim$ diễn tả lấy mẫu đoạn hành động có điều kiện. Hai hành động có cùng biểu diễn nếu đi qua cùng quy ước checkpoint và bộ giải mã. Trong công thức $A_q$, các $a_{q+j}$ là đề xuất tại $q$. Nếu truy vấn lại sớm, đề xuất chưa chạy bị bỏ nên lệnh thực tế ở các chỉ số ấy có thể khác. [Chương 3, `3.1](latex/content/chapter3.tex#L5) · [Vòng lặp thực thi](../../src/evaluation/libero_mem_rollout.py)

### 3.2 Bản ghi, thời điểm khả dụng và trạng thái bộ nhớ (3.2)–(3.4)

$$
f=(k,v,\sigma,\tau,\nu,I,\mathcal P).
$$

$k$ là vị từ có thứ tự vai trò của thực thể, chẳng hạn $\operatorname{In}(A,X)$. $v$ có thể là đúng/sai, nhãn danh tính hoặc số đếm. $\sigma$ thể hiện trạng thái hiểu biết của hệ thống. `candidate` là ứng viên đang gom bằng chứng. `confirmed` là đã đủ điều kiện. `unknown` là hiện thiếu căn cứ. `conflicted` là bằng chứng hoặc danh tính chưa phân giải. `aborted` là một ứng viên/quá trình đã bị hủy. $\tau$ là thời điểm ước lượng sự kiện xảy ra. $\nu\ge\tau$ là lúc bằng chứng thực sự khả dụng. $I=[t_{\rm start},t_{\rm end}]$ là thời gian hiệu lực của nội dung. $\mathcal P$ là chỉ mục tới nguồn bằng chứng, ví dụ camera, khung hình, hộp và số đo kẹp.

$$
f_{\rm ex}=\big(\operatorname{In}(\operatorname{obj}_A,\operatorname{box}_X),
\mathrm{true},\mathrm{confirmed},10,12,[10,\infty),\mathcal P_{10:12}\big).
$$

Đây là ví dụ ở (3.3). Điều kiện bắt đầu ở 10 và tiếp tục ở 11, 12. Dù gán mốc xảy ra $\tau=10$, bộ đọc tại $q=11$ chưa được sử dụng bản ghi. Từ $q=12$ bản ghi mới đủ điều kiện xét, nếu quan hệ vẫn còn hiệu lực và phù hợp chỉ dẫn. Khoảng hiệu lực mở về sau mang nghĩa chưa có mốc kết thúc trong ví dụ. Nếu vật bị che khuất, mệnh đề “đã đặt ở bước 10” vẫn là lịch sử có bằng chứng, còn mệnh đề “hiện đang trong hộp” có thể chuyển sang chưa xác định.

$$
M_t=(\mathcal O_t,\mathcal R_t,\mathcal E_t,\mathcal P_t).
$$

$\mathcal O_t$ giữ thực thể và giả thuyết danh tính, $\mathcal R_t$ giữ quan hệ hiện hành, $\mathcal E_t$ giữ sự kiện lịch sử đã xác nhận, $\mathcal P_t$ giữ nguồn gốc bằng chứng. $\mathcal O_t$ ở đây là thành phần bộ nhớ, khác không gian quan sát $\mathcal O$ ở POMDP. Mất dấu tạm thời có thể làm quan hệ hiện hành thành chưa xác định mà vẫn giữ danh tính và sự kiện trước đó. Cấu trúc (3.2)–(3.4) mô tả giao thức khái niệm. Mã phiên bản cụ thể biểu diễn các trường qua trạng thái quan hệ, danh sách sự kiện và ID bằng chứng. [Bản thảo về bản ghi](latex/content/chapter3.tex#L32) · [Bộ ghi quan hệ V1](../../src/memory/relation_memory.py)

### 3.3 Xác nhận theo thời gian và máy trạng thái (3.5), (3.6), (A.2)

$$
\sigma_t=\mathrm{confirmed}
\iff \forall i\in\{t-p+1,\ldots,t\},\ \phi_k(o_i)=\mathrm{true}.
$$

$\phi_k$ là vị từ rút từ quan sát cho ứng viên $k$. Với $p=3$, chuỗi đúng, sai, đúng, đúng mới có hai frame đúng liên tiếp ở cuối. Một frame đúng nữa sẽ đủ xác nhận. Phép kiểm giảm nhận nhầm do một frame nhiễu nhưng tăng độ trễ và dễ bỏ sót qua đoạn che khuất. Nếu xác suất dương tính giả mỗi frame là $\eta$ và các lỗi độc lập thì một cửa sổ $p$ frame sai toàn bộ có xác suất $\eta^p$. Lỗi detector liền kề có thể tương quan, nên khóa luận không được mặc định mức giảm này. Dấu $\iff$ áp dụng cho quyết định xác nhận ứng viên theo quy tắc đang xét. Sự kiện lịch sử đã xác nhận vẫn được lưu sau khi cửa sổ điều kiện vật lý kết thúc. Giám sát truy vấn có bộ đếm persistence riêng.

$$
J_t-\hat z_t-X_t=\chi_t,\qquad\chi_t\in\{0,1\}.
$$

$J_t$ đếm số lần bắt đầu, $\hat z_t$ đếm số lần hoàn tất hợp lệ theo bộ ghi, $X_t$ đếm các lần hủy và $\chi_t$ báo có một chu kỳ đang dở. Quy nạp (A.2) bắt đầu với bốn biến đều bằng 0. Khi bắt đầu, $J$ và $\chi$ cùng tăng 1. Khi hoàn tất, $\hat z$ tăng 1 và $\chi$ giảm 1. Khi hủy, $X$ tăng 1 và $\chi$ giảm 1. Nếu không đổi pha, bốn biến giữ nguyên. Do đó $J=\hat z+X+\chi$ sau mọi chuyển tiếp. Ví dụ $J=5,\hat z=3,X=1$ cho $\chi=1$. Bất biến kiểm tra sổ đếm nội bộ theo mô hình mỗi lúc chỉ có tối đa một chu kỳ. Nếu bộ ghi bỏ lỡ cả một chu kỳ vật lý, sổ đếm vẫn có thể cân, nên phép chứng minh không bảo đảm $\hat z=z$ hay loại trừ bỏ sót tín hiệu.

### 3.4 Tính không nhìn trước và giao thức tác vụ (3.7)

$$
h_q=h'_q\ \Longrightarrow\ M_q=M'_q\
\Longrightarrow\ R_B(\ell,M_q)=R_B(\ell,M'_q).
$$

Giữ cùng trạng thái ban đầu của bộ nhớ, chỉ dẫn, cấu hình và bộ đọc. Giả sử $U,R_B$ đơn trị hoặc điều kiện hóa trên cùng hạt giống nếu có ngẫu nhiên. Do tiền tố giống nhau, quy nạp qua $U$ cho cùng $M_t$ ở mọi $t\le q$. Áp dụng $R_B$ tại $q$ cho cùng $C_q$. Điều kiện $\nu\le q$ được giữ cả khi chạy lại demo để sinh prompt. Dùng hành động chuyên gia từ $q$ về sau làm nhãn là hợp lệ trong SFT. Dùng sự kiện chỉ xác nhận sau $q$ làm đặc trưng đầu vào tại $q$ mới tạo rò rỉ tương lai. Tính không nhìn trước chỉ bảo đảm thời điểm và nguồn dữ liệu hợp lệ. Tín hiệu vẫn có thể sai hoặc chưa đủ.

Giao thức $T_{\rm spec}=(\Phi,\Delta,\mathcal F)$ gom tập vị từ $\Phi$, quy tắc chuyển FSM $\Delta$, và định dạng chiếu văn bản $\mathcal F$. $\Delta$ ở đây là quy tắc chuyển, khác $\Delta$ chênh lệch tỉ lệ thành công ở (3.16). Khi đổi loại tác vụ, thay các vị từ và chuyển tiếp theo quan hệ cần nhớ. T1/T3 dùng lịch sử nhấc và đặt bát. T7/T8 cần gắn danh tính ổn định với lịch sử hoán đổi. T9/T10 cần biểu diễn quan hệ chứa và mốc che khuất. [Phụ lục A.7](latex/appendices/proofs.tex#L159) · [LIBERO-Mem](https://ojs.aaai.org/index.php/AAAI/article/view/37337)

### 3.5 Từ hộp bao và tay kẹp đến sự kiện (3.8), (3.9)

Với hộp bao $(x_1,y_1,x_2,y_2)$, tâm mép dưới là $((x_1+x_2)/2,y_2)$ nếu tọa độ ảnh $y$ tăng xuống dưới. Grounding DINO nhận ảnh và cụm từ định danh như bát hoặc đĩa, trả các đề xuất hộp bao và điểm tương hợp. Điểm detector dùng làm ngưỡng sàng lọc. Khi hai hộp trùng đáng kể, độ giao trên hợp là $\operatorname{IoU}(A,B)=|A\cap B|/(|A|+|B|-|A\cap B|)$. Checkpoint detector là IDEA-Research/grounding-dino-tiny tại revision a2bb814dd30d776dcf7e30523b00659f4f141c71. Detector quan hệ sắp đề xuất theo điểm và loại hộp có IoU trên 0,5 với hộp đã giữ của cùng nhãn. Sau đó tracker liên kết hộp theo danh tính, hình học và độ tin cậy. Nội suy vô điều kiện qua mất dấu có thể làm phát sinh bằng chứng giả. [Grounding DINO chính thức](https://github.com/IDEA-Research/GroundingDINO) · [Detector quan hệ](../../src/perception/relation_detector.py)

$$
\begin{aligned}
d_t&=(\mathbf b_t-\mathbf q_t)-(\mathbf b_0-\mathbf q_0),\\
D_t&=\|d_t\oslash(w_b,h_b)\|_2
=\sqrt{(d_{t,x}/w_b)^2+(d_{t,y}/h_b)^2},\\
L_t&=-d_{t,y}/h_b .
\end{aligned}
$$

$\mathbf b_t$ là tâm mép dưới hộp bát, $\mathbf q_t$ là điểm mốc trên ảnh. Subscript 0 chỉ lúc xác lập mốc. $(w_b,h_b)$ là chiều rộng và cao của hộp bát lúc ấy, cần dương. $\oslash$ chia theo phần tử. Lấy hiệu tương đối với mốc giúp loại bỏ tịnh tiến chung trên ảnh. Chia theo kích thước tham chiếu giúp ngưỡng bớt phụ thuộc kích cỡ hộp. Đây là hình học 2D trên ảnh. $D_t$ có cả thành phần $x,y$, nên “độ lệch mặt bằng” trong bản thảo nên hiểu là độ lệch tổng hợp trên mặt phẳng ảnh. Dấu trừ trong $L_t$ làm giá trị dương khi vật lên cao trên ảnh.

Ví dụ số, với hộp gốc $40\times30$ pixel và $d_t=(4,-3)$ pixel, $D_t\approx0{,}141$, $L_t=0{,}10$. Cả hai qua ngưỡng hình học lúc về mốc. Tuy nhiên, một frame gần mốc chỉ có thể kết thúc chu kỳ nếu trước đó đã thực sự vào pha nhấc theo máy trạng thái và điều kiện nhả/ổn định cũng đạt.

$$
\operatorname{Event}_{\rm cycle\_complete}(t)\iff
(\mathrm{State}_{t-1}=\mathrm{lifted})\land(D_t\le0{,}30)
\land(L_t\le0{,}15)\land\operatorname{Stable}(t,p)
\land\operatorname{GripperOpen}(t).
$$

Trong mô hình trình bày ở `3.3 và bảng A.6, pha nhấc yêu cầu $L_t\ge0{,}40$, pha về mốc dùng $D_t\le0{,}30$ và $L_t\le0{,}15$, ổn định chuẩn hóa có ngưỡng 0,15, thường xét $p=3$ quan sát, và kẹp mở nếu $g_t\ge0{,}055$ m. $\operatorname{Stable}$ và $\operatorname{GripperOpen}$ là vị từ Boolean. Độ mở kẹp đo bằng $g_t=|g_{1,t}|+|g_{2,t}|$ từ hai vị trí ngón trong mã. Sau sự kiện, $\hat z_t\leftarrow\hat z_{t-1}+1$ và FSM về `idle`. Sai số âm lớn của $L_t$ tự nó qua kiểm tra một phía, vì vậy còn cần điều kiện gần mốc và trạng thái ổn định. [Chương 3, `3.3](latex/content/chapter3.tex#L109) · [Ngưỡng trong Phụ lục A.6](latex/appendices/proofs.tex#L131)

Các ngưỡng ghi trên mô tả quy tắc của bản thảo. V1 dùng reducer quan hệ, mặc định ba frame xác nhận và điều kiện ổn định/tương quan riêng. V3 dùng cả tâm và mép dưới hộp để kiểm nhấc đồng hướng, đo hồi về bằng chuyển động và dung sai vùng đỡ. V4 thêm mốc đĩa đã quan sát khi đĩa hiện bị mất hoặc mơ hồ, và ghi lại việc dùng mốc cùng ID bằng chứng gốc. Cấu hình V3 được V4 nạp có 2 frame xác nhận, ngưỡng điểm theo dõi 0,15, điểm dùng để đo 0,18, ngưỡng mở trong bộ ghi 0,05 m, và tham số riêng cho nâng tâm/mép và độ ổn định. Dấu hiệu mở cho **quyết định dừng** vẫn dùng 0,055 m. V4 dựa trên giả định đĩa mục tiêu đứng yên trong T1/T3. [V1](../../src/memory/relation_memory.py) · [V3](../../src/memory/relation_cycle_writer_v3.py) · [Cấu hình V3](../../configs/memory/relation_cycle_v3.json) · [V4](../../src/memory/relation_cycle_writer_v4.py)

### 3.6 Dữ liệu, hàm mục tiêu và thích ứng tham số (3.10)

Tại $q$, replay ngoại tuyến sinh bộ ba $(o_q,C_q,A_q^{\rm demo})$. Bộ ghi có quyền đọc tiền tố đến $q$ và nhãn là đoạn $H$ hành động chuyên gia bắt đầu ở $q$. Mẫu F0 dùng chỉ dẫn gốc $\ell$ ở cả hai miền, còn F1 thêm phần nhớ từ bộ ghi V1 ở miền Mem và dùng chỉ dẫn gốc ở miền base. F1-off nạp đúng trọng số F1 và bỏ phần nhớ lúc suy luận.

Căn chỉnh dữ liệu được thực hiện trước khi lấy mẫu. Theo hợp đồng shard, miền base dùng `obs[i]` với `actions[i+1]`, còn miền Mem dùng `obs[i]` với `actions[i]` trước khi chuẩn hóa chỉ số. Sau khi cả hai đã thành hàng “quan sát ngay trước hành động”, handler X-VLA lấy pose đích tuyệt đối ở hàng $i$ làm điều kiện khởi điểm, lấy ảnh và prompt ở hàng $i+1$, rồi tạo mục tiêu từ các hành động kế tiếp. Cụ thể, cho $t_i=i/30$ trên trục thời gian dữ liệu của handler và $t_{\rm end}=\min(t_i+1,t_{\rm max})$, script lấy $H+1$ điểm $u_j=t_i+j(t_{\rm end}-t_i)/H$ với $j=0,\ldots,H$. Ở đoạn giữa hai timestamp, nội suy theo $A(u)=(1-\lambda)A_i+\lambda A_{i+1}$, $\lambda=(u-t_i)/(t_{i+1}-t_i)$. Sau đó pose đầu là proprioception và $H$ hàng sau là nhãn đoạn. Con số 30 ở đây là tần số dùng để dựng đoạn nhãn X-VLA, còn 20 Hz trước đó là nhịp controller mô phỏng. Việc đồng bộ prompt với ảnh ở $i+1$ giữ ranh giới nhân quả của đầu vào. [Căn chỉnh lệnh demo](../../scripts/xvla_v2/abs_actions.py) · [Handler X-VLA](../../scripts/xvla_v2/shard_handler.py)

$$
\min_\phi\left[
\tfrac12 \mathbb E_{\mathcal D_{\rm base}}\mathcal L(\theta,\phi;o,C,A)
+\tfrac12 \mathbb E_{\mathcal D_{\rm mem}}\mathcal L(\theta,\phi;o,C,A)
\right].
$$

Hai hệ số $1/2$ là trọng số lấy mẫu hai miền. Tỷ lệ 1:1 không có nghĩa hai miền có cùng số demo, số task, hay cùng mức đóng góp gradient. Corpus khóa cho cặp SmolVLA 5.000 bước gồm 400 demo base và 198 demo Mem train. Việc trộn trong từng ngân sách cập nhật cho chính sách tiếp xúc lại với kỹ năng gốc. Nếu batch hiệu dụng 32 được chia đều, mỗi cập nhật nhận khoảng 16 ví dụ mỗi miền theo đơn vị mà sampler quy định. F0/F1 khớp nguồn demo, ngân sách và recipe trong từng họ mô hình. Base replay có thể hạn chế quên nhưng độ duy trì vẫn phải đo vòng kín. Loss cho SmolVLA là flow matching trực tiếp, còn X-VLA dùng loss ở mục 2.6. $\phi$ là toàn bộ tham số được tối ưu, bao gồm các mô-đun cập nhật nguyên khối ở X-VLA.

| Cấu hình train | SmolVLA F0/F1 | X-VLA F0/F1 |
|---|---|---|
| LoRA | $r=16$, $\alpha=16$, các lớp `q_proj` và `v_proj` trong action expert, 645.120 tham số | $r=8$, $\alpha=16$, `all-linear`, huấn luyện nguyên khối action encoder, action decoder và soft prompt hub |
| Ngân sách | 5.000 cập nhật, batch hiệu dụng 32, learning rate $2\times10^{-5}$ | 5.000 cập nhật, batch hiệu dụng 32, learning rate $5\times10^{-5}$ cho LoRA Transformer và action head, hệ số $0{,}5$ cho LoRA VLM và soft prompt |
| Tham số cập nhật thực tế | 645.120 | 4.849.664 LoRA VLM + 3.178.496 LoRA Transformer + 3.840.600 mô-đun cập nhật toàn phần = 11.868.760 |

Ở X-VLA, batch hiệu dụng là $4$ mẫu/GPU $\times2$ GPU $\times4$ lượt tích lũy gradient = $32$. Chu kỳ học của X-VLA tăng tuyến tính trong 250 cập nhật đầu, sau đó giảm cosine tới 0,1 lần tốc độ cực đại ở bước 5.000. Dạng cosine sau warmup là $\eta(u)=\eta_{\max}[0{,}1+0{,}9(1+\cos(\pi u))/2]$ với $u$ là tỷ phần đã đi qua pha decay. Nhánh chính dùng AdamW với $\beta_1=0{,}9,\beta_2=0{,}95$, clipping chuẩn gradient ở 1 và weight decay bằng 0 theo cấu hình X-VLA. Learning rate và hạng LoRA trong bản thảo cần đọc theo từng backbone. Con số 11,87 triệu là từ export, còn cấu hình có một ước lượng header lớn hơn số thực tế. [Kiểm định adapter SmolVLA](GOAL_REVIEW_F0_F1_READY_2026-11-15.md) · [Cấu hình train X-VLA](../../configs/training/xvla_mem_adapter_v2.json) · [Export manifest X-VLA F1](../../tmp/kaggle_xvla_report/runs/f1/ckpt-5000/export_manifest.json)

SmolVLA xây lịch cân bằng theo miền, rồi xoay vòng tác vụ trong miền, lấy một demo của tác vụ và lấy một chỉ số ngẫu nhiên trong demo đó. Nhờ đó, một demo dài không tự động nhận trọng số theo số frame và hai nhánh cùng seed có thể dùng cùng lịch lấy mẫu. Về tối ưu, gọi $g_u$ là gradient tại lần cập nhật $u$. Clipping chuẩn giới hạn nó bằng $g'_u=g_u\min(1,c_{\rm grad}/\|g_u\|_2)$ khi $g_u\ne0$. AdamW tích lũy moment $m_u=\beta_1m_{u-1}+(1-\beta_1)g'_u$ và $v_u=\beta_2v_{u-1}+(1-\beta_2)(g'_u)^2$ theo phần tử. Sau hiệu chỉnh bias $\hat m_u=m_u/(1-\beta_1^u)$ và $\hat v_u=v_u/(1-\beta_2^u)$, bước cập nhật dạng $\phi_u=(1-\eta_u\lambda_{\rm wd})\phi_{u-1}-\eta_u\hat m_u/(\sqrt{\hat v_u}+\epsilon_{\rm num})$. Đây là bước tối ưu các tham số cho phép học trong SFT. [Sampler SmolVLA](../../src/training/replay_sampler.py) · [Script SFT SmolVLA](../../scripts/train_memory_sft.py) · [AdamW](https://arxiv.org/abs/1711.05101)

### 3.7 Chọn và định dạng dữ kiện trong ngân sách (3.11)

$$
S_q=\operatorname{Select}(\ell,M_q,B),\qquad
C_q=\operatorname{Render}(\ell,S_q),\qquad
|\operatorname{Enc}(C_q)|\le B .
$$

$S_q$ là dữ kiện được chọn, còn $C_q$ là chỉ dẫn cùng hậu tố bộ nhớ. Bộ đọc dùng dữ kiện hợp lệ tại $q$, sắp thứ tự theo chiến lược và chỉ nhận thêm dữ kiện nếu tokenizer đếm toàn prompt vẫn vừa. $B=48$ là giới hạn trên cho văn bản trong giao thức, kể cả chỉ dẫn. Số token nội dung dao động theo truy vấn. Một cấu hình tokenizer có thể thêm padding nội bộ. Với chỉ dẫn gốc đã dài hơn ngân sách, mã giữ chỉ dẫn và báo truncation thay vì coi bất đẳng thức luôn đúng với mọi chuỗi văn bản thô. Cam kết (3.11) áp dụng với các chỉ dẫn hợp lệ của giao thức. `History incomplete.` biểu thị rằng số lần ghi nhận chỉ phản ánh những lần có bằng chứng, có thể còn mốc đã xảy ra nhưng chưa thấy. [Bộ đọc quan hệ](../../src/interfaces/relation_memory_text.py)

### 3.8 Tái truy vấn sớm và độ trễ (3.12)–(3.14), (A.3)–(A.5)

$$
q'=\min\left(q+s,\inf\{t>q:t-q\ge k_{\min},\ e_t=1\}\right).
$$

$k_{\min}$ là số hành động tối thiểu trước khi ngắt, $e_t$ đánh dấu thay đổi đủ điều kiện. Quy ước $\inf\varnothing=\infty$ để trở về nhịp định kỳ $q+s$ khi không có ứng viên. Nếu môi trường đã kết thúc, truy vấn kế tiếp không còn được gọi. Trong D2, hai nhánh shadow/event có nhịp định kỳ 10. $k_{\min}=2$ và supervisor đòi thay đổi ngữ nghĩa kéo dài 2 quan sát. Mốc 8 trong decision protocol thuộc nhánh đối chứng `periodic` khác. Shadow ghi trigger và vẫn chạy tiếp. Event ghi trigger và hủy phần chưa thực thi. Supervisor so với dữ kiện đã bind tại truy vấn trước và có thể phản ứng với thay đổi trạng thái “lịch sử chưa đầy đủ”, ngay cả khi ID bằng chứng không tăng. [Decision protocol](../../configs/benchmarks/libero_mem_decision_dev_v1.json) · [Supervisor](../../src/evaluation/memory_supervisor.py) · [Runner](../../src/evaluation/libero_mem_rollout.py)

Nếu một biến cố xuất hiện ở $r$ với $q<r\le q+s$ và đúng trong $p$ quan sát liên tiếp tính cả $r$, mốc xác nhận lý tưởng là $r+p-1$. Khi tín hiệu được giữ đủ lâu để vượt chặn tối thiểu, hoặc có cờ pending lưu chờ, thời điểm truy vấn tuân theo ba đẳng thức dưới đây.

$$
\begin{aligned}
t^*&=\max(q+k_{\min},r+p-1) &&\text{(A.3)},\\
q'&=\min(q+s,t^*) &&\text{(3.13), (A.4)},\\
q'-r&=\min\big(q+s-r,\max(q+k_{\min}-r,p-1)\big)\le q+s-r
&&\text{(3.14), (A.5)}.
\end{aligned}
$$

Lấy max để đồng thời thỏa hai điều kiện, rồi lấy min vì lịch định kỳ có thể tới trước. Ví dụ minh họa $q=100$, $s=10$, $k_{\min}=4$, $r=102$, $p=3$. Xác nhận ở 104, truy vấn lại ở 104, độ trễ 2 bước so với 8 bước nếu chờ đến 110. Nếu xác nhận ở 111, lịch định kỳ hỏi ở 110 và dữ kiện ấy chưa thể xuất hiện trong lần hỏi này. Cận (3.14) nói về thời điểm **lần gọi kế tiếp**. Để kết luận chính sách nhận bằng chứng tại lần gọi ấy cần $r+p-1\le q'$ và dữ kiện được giữ, còn hiệu lực, được chiếu. Nếu $e_t$ chỉ là xung một bước trước $q+k_{\min}$, công thức (3.13) có thể sai vì (3.12) sẽ bỏ qua xung. Chẳng hạn $q=0,s=10,k_{\min}=5$ và chỉ $e_2=1$ thì (3.12) cho 10 còn công thức max/min sẽ cho 5. Cần dùng dấu hiệu đủ điều kiện còn tồn tại hoặc nêu giả định giữ trigger. Độ trễ đo trên trace còn gồm che khuất, tracker, sai biệt định nghĩa mốc so với evaluator và thời gian tính chương trình.

### 3.9 Quy tắc dừng và phép hợp nhất cảm biến (3.15)

$$
T_c=\inf\{t:z_t\ge N\},\qquad W=[T_c,T_o),\qquad
\tau_h=\min\{q\in\mathcal Q:\hat z_q\ge N,\ g_q\ge\theta_g,\ \psi_q\},\qquad
a_t=a^{\rm hold}(x_{\tau_h})\quad(t\ge\tau_h).
$$

$T_c$ là mốc đạt đủ số chu kỳ theo evaluator trên quỹ đạo tham chiếu. $T_o$ là mốc vi phạm thừa không hồi phục trong giao thức, quy ước $\infty$ khi không vi phạm. Ở thời gian rời rạc, $T_c$ được tính vào cửa sổ, $T_o$ bị loại. $\mathcal Q$ là tập ranh giới đã thực sự có cơ hội gọi policy. $\psi_q$ là điều kiện xác thực tùy cấu hình, chẳng hạn cần thấy quan hệ với mặt đỡ. Với cấu hình hợp nhất không có chặn thị giác, mục tiêu đếm và kẹp mở đủ để latch. Tập trống cho $\tau_h=\infty$.

Sau khi latch, X-VLA thôi được forward. Wrapper chụp vị trí và hướng đầu gắp đo được rồi tạo những lệnh OSC tuyệt đối giữ pose với kẹp mở. Viết $a^{\rm hold}(x_{\tau_h})$ trong mô hình hóa cần hiểu là hàm của **thành phần pose đo được** tại mốc ấy. Đọc toàn bộ $x_{\tau_h}$ sẽ vượt hợp đồng quan sát. Môi trường vẫn tiến bước và được chấm ở terminal, vì giữ yên có thể bảo toàn hoặc làm mất điều kiện vật lý tùy quỹ đạo. [Hiện thực giữ yên](../../src/evaluation/memory_halt.py)

Tín hiệu proprioception dùng pha kẹp bắt đầu lúc $g_t\le0{,}045$ m và kết thúc lúc $g_t\ge0{,}055$ m. Gọi $s_g$ là mốc đóng, $z_g$ là độ cao nhỏ nhất trong tối đa 8 frame đầu pha hiện có, $z_{\rm peak}$ là độ cao lớn nhất đã thấy, $\mathbf p_{g,xy}$ là tọa độ ngang lúc đóng. Ba bất đẳng thức dưới đây xác định sự kiện chạm đáy trong pha kẹp.

$$
z_{\rm peak}-z_g\ge0{,}08\ {\rm m},\qquad
z_t^{\rm eef}\le z_g+0{,}03\ {\rm m},\qquad
\|\mathbf p_{t,xy}-\mathbf p_{g,xy}\|_2\le0{,}06\ {\rm m}.
$$

Mỗi pha phát tối đa một touchdown. Mã công bố mốc khả dụng ở `occurred_at + confirmation_frames`, mặc định cộng 2 bước. Đây là độ trễ khả dụng được quy định trong mã, dù báo cáo có thể gọi dấu hiệu chạm đáy là phát hiện tức thời ở mốc hình học. Độ cao $z_t^{\rm eef}$ ở đây là tọa độ đầu gắp tính bằng mét, khác với số chu kỳ thực $z_t$. Một cử động nhấc rồi hạ kẹp rỗng vẫn có thể đạt ba điều kiện.

Nếu đánh chỉ số pha kẹp bằng $j$, bộ hợp nhất đếm số pha đã có tín dụng.

$$
\hat z_t^{\rm fused}=\sum_j
\mathbf 1\{\text{pha }j\text{ có tín dụng từ thị giác hoặc proprioception khả dụng đến }t\}.
$$

Thị giác được gắn vào pha gần nhất đã bắt đầu tại hoặc trước $\tau$ của sự kiện, hoặc một slot “trước khi kẹp” nếu chưa có pha nào. Tín hiệu proprioception gắn vào pha đang xét và chỉ được tính khi tới mốc khả dụng. Mục tiêu là khử đếm trùng cho một pha dù hai nguồn báo lệch thời điểm. Giá trị là phép hợp theo định danh pha, không phải cộng thô hai số đếm hay hợp nhất Bayes. Hai nguồn có thể sai phụ thuộc nhau vì cùng chịu ảnh hưởng của một hành vi robot. Luồng hợp nhất phục vụ quyết định dừng ngoại vi. Prompt F1 trong đối chứng vẫn dùng renderer và bộ ghi của điều kiện ngôn ngữ. [Proprioception](../../src/memory/proprio_cycle_cue.py) · [Hợp nhất theo pha](../../src/memory/cycle_fusion.py) · [Nguồn tín hiệu dừng](../../src/evaluation/halt_sources.py)

### 3.10 Công thức lợi ích của dừng (3.16)

$$
\Delta=p_c\big[p_o\rho r-(1-p_o)\{f+(1-\rho)r'\}\big].
$$

$p_c$ đo xác suất quỹ đạo gốc tới $N$ chu kỳ. Trong nhóm đó, $p_o$ là tỷ lệ overshoot. $r$ là xác suất bắt đúng cửa sổ $W$ trong nhóm có overshoot. $\rho$ là xác suất giữ được thành công khi dừng hợp lệ. $f$ là dừng non **trong nhóm vốn thành công** để hệ số của nhánh tổn hại đúng, còn $r'$ là xác suất dừng trong $W$ của nhóm vốn thành công. Ý nghĩa của $r'$ là xác suất *can thiệp*, xác suất *gây hỏng vì can thiệp trong cửa sổ* mới là $(1-\rho)r'$. Phân rã, giả định và điểm cần sửa của bản thảo được dẫn xuất đầy đủ ở mục 5.4.

## 4. Giao thức đánh giá và thống kê ở Chương 4

### 4.1 Tiến độ, thành công và overshoot

LIBERO cung cấp các tác vụ thao tác và LIBERO-10 là nhóm tác vụ chuỗi dài dùng để đo duy trì kỹ năng. LIBERO-Mem bổ sung trạng thái lịch sử và tiêu chí trình tự. Trong T1/T3, BDDL xác định vị từ đích `On(bowl,plate)` và chuỗi một hoặc ba mốc. Mã đánh giá chính thức đếm lịch sử vị từ đúng/sai. Khi gặp trạng thái vị từ đúng, điều kiện cấp mốc gồm bộ đếm `live > 5` và `nonlive > 15` giữa các mốc. Các bộ đếm này tích lũy theo evaluator và khác với cửa sổ $p$ frame liên tiếp của bộ ghi. Sau mốc cuối, nếu quan hệ đích bị phá đủ lâu, evaluator gắn cờ overshoot hấp thụ. Vì vậy “overshoot” được đo bằng tiêu chí evaluator. Robot có thể phá điều kiện đích trước khi kết thúc thêm một chu kỳ đầy đủ. [LIBERO](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html) · [LIBERO-Mem](https://ojs.aaai.org/index.php/AAAI/article/view/37337) · [Logic đánh giá LIBERO-Mem đã pin](https://github.com/libero-mem/libero-mem/blob/0eee0defa4024e51511b6e15a79f30e9620209de/libero/libero/envs/problems/libero_kitchen_tabletop_manipulation.py)

$$
S_i=\mathbf 1[z_i=N\land P_i\land\neg O_i],\qquad
\mathrm{SCR}_i=z_i/N,\qquad
\widehat{\mathrm{SR}}=\frac1n\sum_{i=1}^n S_i,\qquad
\overline{\mathrm{SCR}}=\frac1n\sum_{i=1}^n\mathrm{SCR}_i .
$$

$i$ là chỉ số lượt, $z_i$ là số mốc **evaluator** đã xác nhận, $P_i$ báo vị từ đích còn đúng và $O_i$ báo overshoot. Wrapper còn yêu cầu đang ở terminal khi trả về `full_success`. $z_i$ tích lũy tới $\max N$ theo checker nên $\mathrm{SCR}_i\in[0,1]$. Khi một lượt T3 mới xong hai chu kỳ, SCR bằng $2/3$ và $S_i=0$. Nếu đã xong ba nhưng về sau vi phạm overshoot, SCR bằng 1 và $S_i=0$. Báo cáo SCR trung bình của nhiều task tính phần đã chuẩn hóa *theo từng lượt* rồi trung bình. Nó khác tỷ lệ lấy tổng chu kỳ chia tổng số mốc mục tiêu khi T1 và T3 có trọng số khác nhau. [Wrapper chỉ số](../../src/evaluation/libero_mem_metrics.py) · [Adapter môi trường](../../src/simulator/libero_mem_env.py)

T1/T3 chính dùng giao thức có khóa trạng thái ban đầu, 20 bước warmup, tần số 20 Hz, tối đa 1.000 lệnh điều khiển, và đếm tiến độ độc lập với bộ nhớ. Thử nghiệm tái lập `demo_33` ở `4.1 dùng stack tác giả ứng viên khác, robosuite 1.4.1 đi kèm và MuJoCo 3.2.2. Sai số cực đại bước khôi phục trạng thái là $\|x_{\rm restored}-x_{\rm ref}\|_\infty=\max_j|x_{{\rm restored},j}-x_{{\rm ref},j}|=0$ trong ca nêu. Trạng thái bằng nhau ở bước khôi phục vẫn có thể cho ảnh khác sau 20 lần tiến động lực học khi runtime/điều kiện thực tạo demo khác. Chai vượt $90^\circ$ từ bước 13 và đạt khoảng $107{,}26^\circ$ ở bước 20 trước hành động policy. Hiện tượng này hỗ trợ việc chọn tác vụ theo phạm vi tái lập và chưa xác định nguyên nhân vật lý cụ thể. [Thiết lập và kiểm tra tái lập](latex/content/chapter4.tex#L21) · [Giao thức T1/T3](../../configs/benchmarks/libero_mem_t1_t3_protocol.json)

LIBERO-Mem Derived tạo demo cục bộ bằng replay lệnh đã pin của tác giả sau reset/warmup, giữ quan sát trước hành động và chỉ nhận quỹ đạo đủ điều kiện. Đây là xây dựng nguồn dữ liệu có provenance. Chạy đánh giá Derived F1 trong hồ sơ bị chặn ở preflight vì lệch hash bộ ghi, nên kết quả cặp F0/F1 được báo dựa trên export và split đã khóa tương ứng. V1 là mốc chính sách gốc trước bộ nhớ. Những số điểm trong Chương 4 là kết quả theo giao thức khóa luận trên các subset cụ thể. [Đặc tả Derived](../LIBERO_MEM_DERIVED_SPEC.md) · [Bản kê cấu hình và kết quả](EXPERIMENT_CONFIGURATION_REGISTER.md)

### 4.2 So sánh theo cặp, bootstrap, kiểm định dấu và khoảng Wilson

Mỗi cặp dùng cùng task, trạng thái khởi tạo và seed. Với hai điều kiện $A,B$, đặt $d_i=S_i^{(B)}-S_i^{(A)}\in\{-1,0,1\}$. Nếu $b$ là số cặp chỉ $B$ thành công và $c$ là số cặp chỉ $A$ thành công, hiệu SR là $\widehat\Delta=\bar d=(b-c)/n$. Có thể thay $S_i$ bằng SCR để đo tiến độ. Chênh lệch từ 74% xuống 46% là $-28$ **điểm phần trăm**. Tỷ lệ giảm tương đối là $28/74\approx37{,}8\%$, một đại lượng khác.

**Bootstrap ghép cặp.** E2 rút có hoàn lại 20 nhóm trạng thái, mỗi nhóm giữ cả cặp F0/F1 và cả T1/T3. E6 giữ 10 tác vụ cố định, rút có hoàn lại 5 trạng thái *trong từng tác vụ* và giữ nguyên hai nhánh của mỗi cặp. Với 10.000 lần và seed bootstrap 42, khoảng percentile 95% lấy phân vị 2,5% và 97,5% của $\widehat\Delta^*$. Seed của bootstrap chỉ kiểm soát lấy mẫu lại thống kê. Giữ nhóm giúp bảo toàn phụ thuộc đã thiết kế, còn khoảng thu được không mô tả biến thiên giữa các seed huấn luyện hoặc rollout chưa chạy. [Bootstrap E2](../../scripts/analyze_e2_paired_group_bootstrap.py) · [Bootstrap E6](../../scripts/analyze_e6_retention_paired_bootstrap.py)

**Kiểm định dấu chính xác hai phía.** Với $m=b+c$ cặp bất đồng, dưới giả thuyết đối xứng, số cặp có lợi là $X\sim\operatorname{Binomial}(m,1/2)$. Kiểm định dấu trên các $d_i$ khác 0 tương đương McNemar chính xác cho dữ liệu nhị phân ghép cặp.

$$
p_{\rm two}=\min\left(1,\ 2\sum_{k=0}^{\min(b,c)}\binom{m}{k}2^{-m}\right).
$$

Nếu $m=0$ thì $p=1$. Ví dụ 6 có lợi, 0 bất lợi cho $2/2^6=0{,}03125$, còn 9 có lợi, 0 bất lợi cho $2/2^9=0{,}00390625$. Hai phép tính này khớp số làm tròn 0,031 và 0,004 ở `4.4. Số dừng non và số cặp bất lợi đo hai việc khác nhau. Một ca dừng non làm hỏng nỗ lực hiện tại có thể vẫn là cặp hòa về SR nếu nhánh đối chứng cũng thất bại. $p$ phụ thuộc giả thiết đối xứng và độc lập ở đơn vị cặp được dùng. Nếu T1/T3 dùng trạng thái chung, cần đọc kiểm định không điều chỉnh theo nhóm như chỉ số mô tả, đặc biệt khi chọn cấu hình trên cùng dữ liệu. [McNemar trong kiểm định E6](../../scripts/analyze_e6_smolvla_f0_paired.py) · [Thử nghiệm dừng](latex/content/chapter4.tex#L197)

**Khoảng Wilson.** Với $\hat p=k/n$ và $z=\Phi^{-1}(0{,}975)\approx1{,}96$, công thức dưới đây cho khoảng Wilson 95% của một tỷ lệ nhị thức.

$$
\frac{\hat p+z^2/(2n)\ \pm\
z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

Với $6/12$, kết quả xấp xỉ $[0{,}254,0{,}746]$. Với $20/35$ là $[0{,}409,0{,}720]$. Khoảng thứ hai coi các mốc như phép thử nhị thức, trong khi nhiều mốc có thể nằm trong cùng episode. Nó mô tả độ bất định kiểu nhị thức và không thay thế khoảng có điều chỉnh theo nhóm episode. Wilson ở đây dùng cho một tỷ lệ, còn bootstrap ghép cặp ở trên dùng cho chênh lệch hai điều kiện.

### 4.3 Độ phủ sự kiện, độ trễ và ngân sách token

So mốc của bộ ghi với mốc evaluator theo quy tắc ghép một-một trong từng lượt. Mỗi dự đoán ghép với một mốc tham chiếu chưa được dùng nếu $|t_{\rm pred}-t_{\rm ref}|\le20$ bước, ưu tiên mốc gần nhất theo script. TP là số cặp ghép, FP là dự đoán dư, FN là mốc tham chiếu bị sót. Coverage ở bảng `4.4 là recall $\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$. Precision là $\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$, một mẫu số khác. Với tín hiệu hợp nhất, TP = 20, FP = 6, FN = 15, nên recall $20/35=57{,}1\%$ và precision $20/26=76{,}9\%$. Tập phát triển là 394 mốc từ 198 demo và độ phủ của hợp nhất khoảng 99%. Khoảng cách giữa demo và rollout có thể đến từ hình thái chuyển động, che khuất hoặc định nghĩa ghép mốc. [Mã ghép sự kiện](../../scripts/audit_libero_mem_writer.py) · [Replay hợp nhất X-VLA](../../scripts/replay_xvla_e2_fused_halt.py)

Khi nói độ trễ cần ghi rõ phép trừ và đại lượng được ghép. Trễ công bố có thể đo $\nu-\tau\ge0$ trong bản ghi. Sai lệch với evaluator có thể đo $t_{\rm pub}-t_{\rm eval}$, với kết quả âm nếu bộ ghi đi trước mốc được upstream công nhận. Trễ truy vấn sau bằng chứng là $q'-\nu$ nếu dữ kiện đã khả dụng và được dùng ở $q'$. Trễ hành vi trong giải tích ở `3.8 lại là $q'-r$. Các số trung vị 7 bước đến hàng chục bước so với mốc tham chiếu và wall time 213 giây so với 1.066 giây của hai cấu hình đo việc khác nhau. Ở 20 Hz, dung sai 20 bước tương ứng 1 giây thời gian mô phỏng. [Bản kê kết quả D3/D5 và chi phí](EXPERIMENT_CONFIGURATION_REGISTER.md) · [Đối chiếu mốc ordinal X-VLA](../../experiments/evaluation/xvla_d3_d5_d2_trace_analysis_20261123_results/report.md)

Phân tích E3 lấy ngân sách còn lại $R=B-L_\ell$ sau chỉ dẫn có $L_\ell$ token. Với một mức tỷ phần $\lambda\in\{0,\frac13,\frac23,1\}$, giới hạn mới là $L_\ell+\lfloor\lambda R\rfloor$. Dùng cùng trace để xác định có còn chỗ cho dữ kiện hay không. X-VLA chạy lại renderer trên 383 truy vấn T1 và 936 truy vấn T3. Ở mức $1/3$, 134/383 = 35,0% và 53/936 = 5,7% của **tất cả truy vấn** mang được dữ kiện. Tỷ lệ trên các truy vấn có ứng viên lần lượt là 134/272 = 49,3% và 53/825 = 6,4%. Mức $2/3$ đưa được toàn bộ 272 và 825 dữ kiện của hai task, cùng số lượng với ngân sách đầy đủ. Độ dài trung bình E3 X-VLA là 21,20 và 26,11 token tại hai mức này. E3 SmolVLA là một phép đo khác trên 2.397 query, dùng mẫu số query có ứng viên và ghi tỷ lệ 90,2%/35,1% tại mức $1/3$. Hai báo cáo đều là chạy lại renderer trên trace cố định. Quan sát mỗi query lặp trong episode và giảm token chưa được kiểm tra bằng rollout mới. [E3 X-VLA](../../experiments/evaluation/xvla_e3_token_budget_d2_20261123/report.md) · [E3 SmolVLA](../../experiments/evaluation/e3_token_budget_d2_dev12_20261121/report.md)

### 4.4 Can thiệp một truy vấn và khoảng cách hành động

Nhánh đối chứng gọi F1 với prompt gốc. Nhánh can thiệp dùng đúng trọng số, ảnh, trạng thái, seed và tiền tố đã phát lại, bỏ hậu tố bộ nhớ tại $q^*$ rồi trở về cơ chế bình thường. Gọi $a^{\rm off}_{q^*+j}$ và $a^{\rm on}_{q^*+j}$ là các hành động được so.

$$
d_{\rm first}=\|a^{\rm off}_{q^*}-a^{\rm on}_{q^*}\|_2,\qquad
d_{\rm prefix}=\left(\sum_{j=0}^{s-1}\sum_{k=1}^{d}(a^{\rm off}_{q^*+j,k}-a^{\rm on}_{q^*+j,k})^2\right)^{1/2}.
$$

$k$ chỉ thành phần hành động. Mã `numpy.linalg.norm` trên ma trận hiệu $s\times d$ cho chuẩn Frobenius, tức chuẩn Euclid của toàn đoạn đã trải phẳng. Nó không chia cho $s$ như mô tả “trung bình” trong bản thảo. Các trục có đơn vị khác nhau và hai backbone có biểu diễn hành động khác nhau, nên $L_2$ hữu ích để chẩn đoán trong một cấu hình. Ba ca cho $d_{\rm first}$ khoảng 0,188, 0,150 và 0,009, còn $d_{\rm prefix}$ khoảng 0,529, 0,618 và 0,043. Tiền tố trùng khớp ở hai nhánh trước $q^*$ hỗ trợ suy luận về tác động cục bộ của việc bỏ văn bản. Chuỗi bị bỏ đồng thời mang nội dung và độ dài token, nên phép thử chưa nhận dạng được hiệu ứng riêng của ngữ nghĩa. Hai ca SmolVLA được chọn từ lượt hiếm hoi thành công. [Can thiệp SmolVLA](../../scripts/audit_prompt_counterfactual.py) · [Can thiệp X-VLA](../../scripts/xvla_v2/intervene_one_query.py) · [Bảng kết quả](latex/content/chapter4.tex#L279)

### 4.5 Các đối chứng trả lời câu hỏi nào

| Thực nghiệm | Đại lượng và kết quả | Cách diễn giải |
|---|---|---|
| E2, F1 so với F0 | SmolVLA $0/40$ so với $4/40$, $\Delta=-10$ điểm phần trăm, bootstrap $[-20,-2{,}5]$ điểm. SCR $0{,}042$ so với $0{,}208$. X-VLA cùng $0/40$, SCR $0{,}492$ so với $0{,}350$ | F1 đổi cách huấn luyện prompt và tiếp tục cấp prompt khi rollout. Dấu chênh lệch SmolVLA là âm theo thứ tự F1 trừ F0. X-VLA hoàn thành nhiều mốc hơn nhưng SR chưa tăng khi chưa hỗ trợ dừng |
| D2, event so với shadow | Mỗi kiến trúc 24 cặp. SmolVLA cùng $1/24$, X-VLA cùng $0/24$. Có gọi sớm ở 11/12 lượt mỗi task trong nhánh event ở bảng Chương 4 | Xác nhận điều phối đã ngắt thực sự. Thay đổi lịch thực thi có thể cứu một ca và làm hỏng một ca khác. Thiết kế và kết quả hiện tại chưa chứng minh tăng SR |
| Dừng X-VLA F1 | Trên E2, từ $0/40$ lên $9/40$ vòng kín, gồm $8/20$ T1 và $1/20$ T3. Có hai ca dừng non theo `4.4. Trong nhóm kiểm tra thêm 12 lượt, từ $0/12$ lên $6/12$, không ghi nhận dừng non trong nhóm đó | Bộ đếm hợp nhất đưa ra điểm dừng, rồi OSC giữ yên. Việc đến đúng bước trong replay và trong rollout mới không bảo đảm trùng trạng thái. Chênh lệch 9/40 cùng tập chọn cấu hình mang tính mô tả, còn nhóm 12 cung cấp một phép kiểm tra thêm quy tắc |
| Stop placebo và fork replay | Đối chứng thời gian cố định hoặc ngẫu nhiên đạt 1–5/40, trung bình 3,7/40 ở các phép replay chẩn đoán. Kiểm tra replay hậu quả cuối trùng 7/8 ca | Fork phát lại tiền tố hành động rồi đổi sang giữ yên. Nó kiểm tra hậu quả của mốc dừng và độ nhạy với sai khác phát lại. Các điều kiện placebo đã thử là một tập hữu hạn, không đại diện cho mọi quy tắc theo thời gian |
| E6, SmolVLA | B0 $37/50=74\%$, F0 $32/50=64\%$, F1-off $23/50=46\%$. $\Delta_{\rm F0-B0}=-10$, $\Delta_{\rm F1off-F0}=-18$ điểm | Cùng roster với chỉ dẫn gốc giúp định lượng suy giảm đi kèm SFT và phần chênh lệch đi kèm huấn luyện bằng prompt nhớ. Phép đối chiếu F0 chạy bổ sung có commit mã nguồn khác nên cần giữ điều kiện tái lập khi diễn giải nhân quả |
| E6, X-VLA | B0 $47/50=94\%$, F0 $44/50=88\%$, F1-off $46/50=92\%$. F1-off trừ B0 là $-2$ điểm và trừ F0 là $+4$ điểm | Mức duy trì gần mốc gốc trong mẫu này. Hai kiến trúc khác nhau đồng thời ở backbone, LoRA, tổng tham số cập nhật và biểu diễn hành động, nên kết quả không cô lập tác dụng của riêng dung lượng hay pose tuyệt đối |

Trong E6 SmolVLA, đẳng thức $-28=(-10)+(-18)$ chỉ là phân rã theo hiệu nối tiếp trên cùng thang đo và roster. Bootstrap ghép theo task lần lượt cho $[-24,+2]$, $[-30,-4]$, và $[-42,-14]$ điểm phần trăm đối với F0 trừ B0, F1-off trừ F0, và F1-off trừ B0. Đây là chứng cứ về mức suy giảm trong mẫu đánh giá và điều kiện thực nghiệm đã ghi. [Kết quả Chương 4](latex/content/chapter4.tex) · [Chứng cứ ghép cặp E6 SmolVLA](evidence/e6_smolvla_f0_paired_20261125.json) · [Nguồn và môi trường tái lập](latex/appendices/provenance.tex)

## 5. Chứng minh và giới hạn trong Phụ lục A

### 5.1 Sai số quyết định có quyền trả về chưa xác định (A.1)

Gọi $c=\Pr(\text{bộ nhớ đưa ra khẳng định})$ và $\epsilon=\Pr(\text{khẳng định sai}\mid\text{có khẳng định})$. Giả sử hệ thống đoán đều hai lựa chọn khi bộ nhớ trả về chưa xác định. Tính sai số bằng công thức xác suất toàn phần.

$$
\mathbb E[\mathrm{err}]=\Pr(\mathrm{err})
=c\epsilon+(1-c)\frac12
=\frac12-c\left(\frac12-\epsilon\right).
$$

Ở đây $\mathrm{err}$ là biến nhị phân đo quyết định sai. Nếu $c>0$, sai số nhỏ hơn $1/2$ khi và chỉ khi $\epsilon<1/2$. Nếu $c=0$, hệ thống luôn đoán và sai số bằng $1/2$. Nếu $\epsilon=1/2$, tăng độ phủ không thay đổi kỳ vọng. Nếu $\epsilon>1/2$ và giữ $\epsilon$ cố định, tăng $c$ làm kết quả xấu đi. Ví dụ minh họa $c=0{,}6$ và $\epsilon=0{,}1$ cho $0{,}06+0{,}20=0{,}26$. Điều này giải thích cơ chế tiết chế khẳng định khi mất bằng chứng. Nếu hai khả năng có prior khác nhau hoặc cơ chế đoán khi chưa xác định có sai số $e_0$ khác $1/2$, công thức tổng quát là $c\epsilon+(1-c)e_0$. $\epsilon$ ở đây là sai số có điều kiện của bộ nhớ, khác với $\epsilon$ của Ross–Bagnell và nhiễu flow matching.

### 5.2 Bất biến sổ đếm (A.2)

Chứng minh quy nạp ở mục 3.3 bao phủ cả bốn chuyển tiếp của Phụ lục A.2. Cách đọc trực tiếp là mỗi chu kỳ đã bắt đầu hoặc đã hoàn tất, hoặc bị hủy, hoặc còn đang diễn ra. Điều kiện mỗi lúc tối đa một chu kỳ khiến chỉ báo $\chi_t$ nằm trong $\{0,1\}$. Việc chứng minh đúng tiến độ vật lý còn đòi hỏi tính đúng và độ phủ của các vị từ kích hoạt chuyển tiếp.

### 5.3 Chặn trên độ trễ (A.3)–(A.5)

Các phép lấy max, min và trừ $r$ đã được dẫn xuất ở mục 3.8. Độ trễ giảm **nghiêm ngặt** so với định kỳ khi $q+k_{\min}<q+s$ và $r+p-1<q+s$, với giả định trigger còn khả dụng khi hết thời gian chờ. Tính theo số bước robot khác với thời gian tính wall-clock. Việc không bỏ lỡ mốc overshoot còn đòi hỏi một ranh giới đủ điều kiện trước $T_o$, ngay cả khi lần truy vấn kế tiếp đã được đẩy lên.

### 5.4 Xác suất thành công khi thêm dừng ngoại vi (A.6)–(A.8)

Các biến $T_c,T_o,W$ được định nghĩa trên **quỹ đạo gốc không dừng**, để phân nhóm trước khi tính kết quả phản thực tế của can thiệp. Phụ lục giả định quy tắc dừng dùng thông tin hiện có, dừng trong cửa sổ bảo toàn trạng thái đích với xác suất $\rho$, dừng trước $T_c$ gây thất bại, overshoot sau $T_o$ là hấp thụ, và phần đạt $T_c$ chỉ gồm hai nhóm “overshoot” và “tự giữ thành công”. Giả thiết cuối gộp các tình huống khác vào mô hình đơn giản. Nếu quỹ đạo đủ mốc nhưng kết thúc với predicate sai trước khi cờ overshoot bật, phân hoạch hai nhóm cần bổ sung trạng thái thất bại ấy. Để công thức trên nhóm vốn thành công áp dụng, $W$ xét trong horizon và hành vi không dừng giữ nguyên kết quả.

Ký hiệu $C=\{T_c\le T\}$, $O=\{T_o\le T\}$, $G=C\cap O^c$. Trong mô hình, $G$ là nhóm gốc thành công. Trên nhóm $C\cap O$, $r=\Pr(\tau_h\in W\mid C,O)$. Trên $G$, đặt $f=\Pr(\tau_h<T_c\mid G)$ và $r'=\Pr(\tau_h\in W\mid G)$. Hai sự kiện ở $f,r'$ rời nhau. Giả sử dùng chung xác suất bảo toàn $\rho$ trong hai nhóm đã dừng kịp. Nếu khác nhau, thay $\rho$ ở phần cứu và phần hại bằng hai xác suất có điều kiện riêng.

$$
\begin{aligned}
P_0&=p_c(1-p_o) &&\text{(A.6)},\\
P_{\rm halt}&=p_c p_o\rho r+
p_c(1-p_o)\big[(1-f-r')+\rho r'\big] &&\text{(A.7)},\\
\Delta&=P_{\rm halt}-P_0
=p_c\big[p_o\rho r-(1-p_o)(f+(1-\rho)r')\big]
&&\text{(A.8), (3.16)}.
\end{aligned}
$$

Nhóm chưa đủ chu kỳ không đóng góp thành công theo giả định. Trong nhóm overshoot, chỉ cứu được tỷ phần $r$ dừng kịp và tỷ phần $\rho$ trong số đó giữ đích. Trong nhóm vốn tự thành công, xác suất $1-f-r'$ là phần không kích hoạt sớm và không dừng trong cửa sổ. Trong phần $r'$ có thêm tỷ phần $\rho$ duy trì thành công. Trừ $P_0$ lấy ra phần cứu trừ phần hại. Với $p_c>0$, lợi ích dương khi $p_o\rho r>(1-p_o)(f+(1-\rho)r')$. Nếu $p_c=0$, lợi ích bằng 0 trong mô hình. Nếu $p_o=1$, mức tăng là $p_c\rho r$, dương khi cả ba thừa số dương.

**Điều kiện hóa trong bản thảo.** A.4.2 viết $f=\Pr(\tau_h<T_c\mid C)$, gộp cả nhóm sẽ overshoot. Cách viết đó không cho phép nhân $f$ với $\Pr(G)$ trong (A.7). Dùng $f$ điều kiện theo $G$ như trên, hoặc nêu thêm xác suất dừng non bằng nhau giữa các nhóm. Định nghĩa $r'$ cần nhất quán với (A.7) là tỷ lệ can thiệp đúng cửa sổ trong nhóm vốn thành công, không phải tỷ lệ hỏng đã nhân sẵn $(1-\rho)$.

Ví dụ minh họa $p_c=0{,}4,\ p_o=0{,}75,\ r=0{,}6,\ \rho=0{,}9,\ f=0{,}1,\ r'=0{,}2$. Khi đó $P_0=0{,}1$, phần cứu $0{,}162$, phần hại $0{,}012$, nên $P_{\rm halt}=0{,}25$ và $\Delta=+0{,}15$. Đây là ví dụ tính toán. Dữ liệu X-VLA quan sát 16/40 lượt đủ mốc, và đo được 9 lượt thành công khi thêm dừng. Điều này minh họa vai trò của $p_c$ và $r$, nhưng số đếm ấy không nhận dạng riêng mọi xác suất trong công thức.

### 5.5 Chặn trên dừng non bằng bất đẳng thức Markov (A.9)

$$
f\le \bar m\,\varepsilon.
$$

Trước $T_c$, số mốc thật nhỏ hơn $N$. Nếu quy tắc đạt $\hat z_q\ge N$ trước $T_c$ thì đã cấp ít nhất một tín dụng sai theo định nghĩa mốc dùng chung. Gọi $F$ là số tín dụng sai ở các pha trước $T_c$ và $M$ là số pha có cơ hội cấp tín dụng. Giả sử mỗi pha có xác suất cấp sai không quá $\varepsilon$ dưới các điều kiện cần để suy ra $\mathbb E[F\mid M]\le M\varepsilon$, và $\mathbb E[M]=\bar m$. Lấy kỳ vọng cho $\mathbb E[F]\le \bar m\varepsilon$. Vì $F$ nguyên không âm, $\Pr(F\ge1)\le\mathbb E[F]$ là bất đẳng thức Markov. Do đó $f\le\min(1,\bar m\varepsilon)$, với $f,\bar m,\varepsilon$ đo trên cùng nhóm điều kiện hóa, và mọi slot có thể cấp tín dụng sai đã tính vào $M$. Không cần độc lập giữa các lỗi. Nếu chỉ biết sai số trung bình trên demo phát triển, còn $f$ là ở rollout vốn thành công, cần nêu giả định chuyển miền trước khi gắn con số vào cận.

### 5.6 Chặn dưới dừng kịp và giả định phụ thuộc (A.10)

Phụ lục viết $r\ge c^N(1-\bar m\varepsilon)\kappa_s$. Xét trong nhóm $C\cap O$. Gọi $A$ là biến cố mọi chu kỳ được ghi đúng và khả dụng với độ trễ tối đa $D$. $D$ ở đây tính bằng bước, khác $D_t$ là lệch hình học. Gọi $B_{\rm safe}$ là biến cố không kích hoạt dừng non, và $G_{\rm query}$ là tồn tại ranh giới đủ điều kiện trong $[T_c+D,T_o)$. Để giao ba biến cố đủ cho dừng, ranh giới ấy phải còn thỏa kiểm tra tay kẹp, $\psi_q$ và các yêu cầu bổ sung của cấu hình. $\kappa_s$ phải được định nghĩa tương ứng hoặc có thêm điều kiện trong mô hình.

Áp dụng cận Fréchet khi chỉ biết cận dưới biên $a,b,d$ cho ba xác suất.

$$
r\ge \Pr(A\cap B_{\rm safe}\cap G_{\rm query}\mid C,O)
\ge\max(0,a+b+d-2).
$$

Nếu $a=c^N$ có căn cứ, $b=\max(0,1-\bar m\varepsilon)$ và $d=\kappa_s$, có thể thế ba giá trị vào cận trên dòng này. Để $a=c^N$ có căn cứ, cần độc lập giữa các lần ghi đúng với độ phủ mỗi lần ít nhất $c$, hoặc cần cận có điều kiện $\Pr(A_j\mid A_1,\ldots,A_{j-1},C,O)\ge c$ tại mọi chu kỳ. Nếu chỉ biết độ phủ biên trên mỗi chu kỳ, Fréchet cho cận $\max(0,1-N(1-c))$ cho giao tất cả chu kỳ.

Dạng tích (A.10) đúng nếu có độc lập phù hợp, hoặc nếu $b$ chặn $\Pr(B_{\rm safe}\mid A,C,O)$ và $d$ chặn $\Pr(G_{\rm query}\mid A,B_{\rm safe},C,O)$. Đó là quy tắc nhân xác suất có điều kiện, không suy ra từ Fréchet. Trong một phản ví dụ với $N=1$, ba biến cố $A,B_{\rm safe},G_{\rm query}$ lần lượt bỏ một kết quả khác nhau trong không gian có ba kết quả đồng xác suất. Mỗi biến cố có xác suất $2/3$ nhưng giao rỗng. Dạng tích sẽ cho $8/27>0$, còn cận Fréchet cho 0, đúng với ví dụ. Vì lỗi bộ ghi, tín hiệu kẹp và vị trí ranh giới có thể liên quan, bản thảo cần nêu giả định bổ sung nếu muốn giữ dạng tích.

Một mô hình tham khảo cho $\kappa_s$ là ranh giới đều cách $s$ bước và pha của $T_c+D$ đều theo modulo $s$, với $L$ bước hợp lệ liên tiếp trong cửa sổ. Nếu các bước ấy đồng thời đều mở kẹp và đủ điều kiện, xác suất cửa sổ gặp ít nhất một ranh giới là $\min(1,L/s)$. Công thức này xuất phát từ việc cửa sổ $L<s$ phủ đúng $L$ trong $s$ pha. Đây là ví dụ minh họa. Pha thực tế và điều kiện mở kẹp phải được đo trên quỹ đạo.

### 5.7 Giá trị thông tin và quy tắc thời điểm mù (A.11)–(A.13)

Gọi $\mathcal H=(\mathcal H_t)_{t\ge0}$ là dòng thông tin mà bộ điều phối nhìn thấy. Một thời điểm dừng hợp lệ $\tau_h$ có biến cố $\{\tau_h\le t\}$ đo được bằng $\mathcal H_t$ với mọi $t$. Hàm giá trị $V(\mathcal H)=\sup_{\tau_h\text{ thích nghi với }\mathcal H}\Pr(\tau_h\in W)$ dùng cùng tập cơ hội dừng và cùng quỹ đạo tham chiếu khi so sánh. Nếu thông tin thời gian nằm trong thông tin của bộ nhớ, và nguồn đầy đủ thấy ít nhất mọi dữ liệu mà bộ nhớ dùng để cập nhật, hàm giá trị tăng yếu theo thứ tự thông tin.

$$
V(\mathcal H_{\rm time})\le V(\mathcal H_{\rm mem})\le V(\mathcal H^*)\qquad\text{(A.11)}.
$$

Lý do là bộ quyết định có nhiều thông tin hơn có thể bỏ qua phần thêm và tái tạo mọi quyết định admissible của bộ ít thông tin hơn. Dấu $\le$ cho phép bằng nhau. Phát biểu lồng nhau nên ghi rõ cả đồng hồ của bộ nhớ lẫn lịch sử quan sát/hành động trong nguồn đầy đủ nếu chúng không là hàm của $x_{0:t}$, chẳng hạn camera có nhiễu riêng hoặc thuật toán có seed độc lập. “Nguồn hoàn hảo” có thể biết $T_c$ ngay lúc đạt mốc, nhưng cơ hội dừng $\mathcal Q$ vẫn có thể tới sau $T_o$. Mục tiêu $V$ đo xác suất rơi vào cửa sổ. Công thức thành công toàn phần còn có $\rho$ và tổn hại như (3.16).

Với thời điểm mù $\tilde\tau$ độc lập với cửa sổ $W$ của lượt chạy, phép phân rã theo từng bước thời gian cho cận dưới đây.

$$
\Pr(\tilde\tau\in W)
=\sum_t\Pr(\tilde\tau=t)\Pr(T_c\le t<T_o)
\le\max_t\Pr(T_c\le t<T_o)\qquad\text{(A.12)}.
$$

Tổng là trung bình có trọng số của xác suất thành công ứng với từng mốc cố định. Tối ưu về mặt oracle trên cùng phân phối đạt giá trị cực đại tại một mốc cố định tốt nhất, nếu chỉ có hữu hạn mốc. Điều này chưa cho biết cách tìm mốc ấy trên dữ liệu độc lập. Đối chứng “rút trong các bước kẹp đang mở” dùng thêm proprioception; đối chứng đó có thể phụ thuộc vào cửa sổ và không thỏa ngay giả định độc lập của (A.12).

Giả sử $T_c,T_o$ nguyên và độ dài cửa sổ tối đa $L_{\max}=T_o-T_c$ hữu hạn, hoặc đã cắt mọi cửa sổ ở horizon hữu hạn. Nếu $t\in[T_c,T_o)$ thì $t-T_c<L_{\max}$, suy ra $T_c\in\{t-L_{\max}+1,\ldots,t\}$. Tập này có đúng $L_{\max}$ chỉ số.

$$
\Pr(T_c\le t<T_o)
\le\sum_{u=t-L_{\max}+1}^t\Pr(T_c=u)
\le L_{\max}\max_u\Pr(T_c=u)\qquad\text{(A.13), dạng chỉ số đúng}.
$$

Bản thảo viết cận dưới của tổng là $t-L_{\max}$, thành $L_{\max}+1$ số hạng nếu giữ cả hai đầu. Cần tăng cận dưới một bước như trên để giữ hệ số $L_{\max}$. Nếu $T_o=\infty$ cho lượt không overshoot và không cắt theo horizon hoặc giới hạn nhóm quỹ đạo, $L_{\max}$ vô hạn và cận mất thông tin. Ví dụ minh họa nếu $T_c$ đều trên 100 bước và mỗi cửa sổ dài tối đa 7 bước, mọi mốc dừng mù chỉ phủ tối đa 7% các lượt theo mô hình này. Lợi thế phản ứng theo bằng chứng lớn hay nhỏ còn tùy độ dài cửa sổ, độ phủ và sai số bộ ghi.

### 5.8 Phạm vi các ngưỡng và primitive lịch sử

Bảng A.6 bao gồm điểm detector $\ge0{,}15$, nâng ảnh $L_t\ge0{,}40$, về ảnh $D_t\le0{,}30$ và $L_t\le0{,}15$, ổn định chuẩn hóa $\le0{,}15$ trong cửa sổ $p=3$, mở kẹp $\ge0{,}055$ m, và các ngưỡng proprioception 0,08 m, 0,03 m, 0,06 m. Mục 3.5 giải nghĩa nhóm hình học. Mục 3.9 giải nghĩa nhóm proprioception và độ mở. Bảng mô tả quy tắc của bản thảo. Cấu hình V1/V3/V4 và supervisor phải được đối chiếu riêng khi tái lập.

| Tác vụ | Thông tin cần giữ theo Phụ lục A.7 |
|---|---|
| T1 | Một chu kỳ nhấc và đặt vật trở về mốc |
| T2 | Trạng thái tương tác/tiếp xúc giữa hai thực thể |
| T3 | Ba chu kỳ nhấc và đặt bát, cần biết tiến độ lặp |
| T4 | Số lần tương tác có chủ đích |
| T5, T6 | Bộ đếm qua lần lượt năm và bảy chu kỳ |
| T7 | Danh tính và lịch sử hoán đổi của hai vật |
| T8 | Danh tính của ba vật qua chuỗi đổi vị trí |
| T9 | Quan hệ chứa khi vật chứa được di chuyển |
| T10 | Nhận ra vật chứa nào có đồ sau che khuất |

OM, OS, OR, OO lần lượt chỉ chuyển động vật thể, trình tự tương tác, quan hệ giữa vật thể, và che khuất. Bảng A.7 nêu các dạng thông tin cần biểu diễn. Kết quả định lượng chính của bộ ghi và bộ điều phối trong khóa luận tập trung vào T1 và T3. [Phụ lục A.6 và A.7](latex/appendices/proofs.tex#L131)

## 6. Kết luận đọc từ các mô hình và số liệu

- **RQ1 về ngữ cảnh bộ nhớ.** Xóa prompt tại một lần gọi làm đổi hành động trong cả ba ca đã kiểm tra. Đối chứng F0/F1 không cho tăng SR trên tập E2 ở hai kiến trúc. Mức tăng SCR của X-VLA là bằng chứng về tiến độ mốc trong giao thức đó.
- **RQ2 về bằng chứng và điều phối.** Tính không nhìn trước, FSM và cửa sổ dừng tách được câu hỏi “bằng chứng sẵn ở đâu” khỏi “robot có hành động kịp và đúng không”. D2 xác nhận truy vấn sớm đã chạy nhưng SR tổng bằng nhánh shadow. Phép dừng X-VLA có cải thiện quan sát được và hai ca dừng non trên E2. Điều kiện dừng phụ thuộc đồng thời vào độ phủ, sai số nhận diện và cửa sổ dừng.
- **RQ3 về thích ứng và kỹ năng.** Cùng ý tưởng bộ nhớ dùng được với hai giao diện VLA. Phép đo SmolVLA trên LIBERO-10 cho giảm 28 điểm phần trăm ở F1-off so với B0, trong khi X-VLA giảm 2 điểm trên cùng quy mô 50 trạng thái mỗi mô hình. Kết quả thuộc hai recipe thích ứng và hai giao diện điều khiển, chưa cô lập được nguyên nhân khác biệt.

Ba chỗ ảnh hưởng trực tiếp đến độ đúng hình thức của bản thảo là điều kiện giữ trigger trong (3.13), điều kiện hóa term dừng non trong (A.7)–(A.8) và suy luận từ Fréchet trong (A.10). Ngoài ra, (A.1) cần $c>0$ cho kết luận nghiêm ngặt, (A.13) cần chỉnh đầu mút rời rạc, và Chương 4 cần nhất quán về dấu chênh lệch, mô tả chuẩn $L_2$ và nhóm có dừng non. Các cách đọc và dạng hiệu chỉnh ở trên áp dụng cho tài liệu giải thích này. [Chương 4](latex/content/chapter4.tex) · [Kết luận](latex/content/chapter5.tex) · [Phụ lục chứng minh](latex/appendices/proofs.tex)
