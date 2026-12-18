# jodd-crf-lab

Mô phỏng Python thuần cơ chế **đầu CRF chuỗi tuyến tính cho discrete diffusion** trong bài *Joint Discrete Diffusion* ([arXiv:2612.29437](https://arxiv.org/abs/2612.29437), nộp 17/12/2026).

Discrete diffusion sinh nhiều token song song nhưng thường lấy mẫu từng token **độc lập** trong một bước; chất lượng sụp ở số bước thấp. JoDD gắn một đầu CRF chuỗi tuyến tính ~100k tham số lên backbone đóng băng để mô hình hoá phân phối **chung** của các token còn thiếu — chuẩn hoá, marginal và lấy mẫu chính xác toàn vocab — với tham số hoá pairwise hạng thấp theo ngữ cảnh và mục tiêu huấn luyện **reveal-all**. Tác giả báo thắng native decoding ở nửa số bước (throughput 1,9×) trên 4 backbone, ở entropy token khớp nhau.

Repo này tách cơ chế ra khỏi mô hình ngôn ngữ thật: phân phối thật là một chuỗi mà ta kiểm soát chính xác, `p(x) ∝ exp(Σ u_i[x_i] + Σ W[x_i][x_{i+1}])` với unary `u` (đầu ra backbone) và tương thích kề `W` (thưởng β khi offset thuộc tập cho phép). Forward-backward cho marginal, pair marginal, entropy và mẫu joint **chính xác**, nên mọi so sánh đều có oracle: lấy mẫu độc lập từ marginal chính xác (decoder độc lập mạnh nhất có thể), từ softmax unary (native), giải mã nhiều bước reveal theo block/thứ tự ngẫu nhiên, giám sát reveal-all vs small-reveal, xấp xỉ pairwise hạng thấp, khớp entropy bằng temperature, và phụ thuộc tầm xa mà chuỗi không biểu diễn được.

## Kết quả chính (mô phỏng tổng hợp, L=32, V=8, β=2 trừ khi ghi khác)

- **Độc lập thua ngay cả khi marginal hoàn hảo:** entropy joint 43,08 nat/chuỗi; lấy mẫu độc lập từ marginal *chính xác* có NLL kỳ vọng 64,98 (+21,90 nat = KL(product‖joint), lớn hơn hẳn total correlation 10,69 = KL chiều ngược) và tỉ lệ cặp kề không tương thích 0,650 so với 0,297 của joint. Từ softmax unary còn tệ hơn: NLL 69,85, vi phạm 0,759. β=0 thì mọi cách trùng nhau chính xác (assert trong test); gap/token ~0,68 nat gần như không đổi theo L=8–256.
- **Số bước là giá của độc lập:** JoDD lấy mẫu joint từng block nên chính xác ở *mọi* số bước (NLL ~43,0–43,6 từ 1 tới 32 bước, Monte-Carlo 400 chuỗi). Native (marginal điều kiện chính xác, độc lập trong bước) đi 65,2 → 64,3 → 62,6 → 58,9 → 52,5 → 43,6 khi bước 1→2→4→8→16→32: cần reveal từng token một mới ngang joint 1 bước. Thứ tự reveal ngẫu nhiên giúp native nhiều hơn block liên tục (2 bước: 53,9 so với 64,3) nhưng vẫn thua joint rõ; 32 bước hai cách trùng nhau chính xác.
- **Reveal-all là điều kiện nhận dạng, không chỉ là mẹo huấn luyện:** gradient theo β của một ví dụ huấn luyện bằng **đúng 0** khi không có cặp kề nào cùng được reveal (assert). Với tỉ lệ reveal r=0,05, 95,5% ví dụ có gradient 0 và ước lượng β từ cặp co-masked có độ lệch chuẩn 3,82 quanh giá trị thật 2; r=0,1 còn 76,0% gradient 0, sd 0,54; reveal-all (r=1) sd 0,078. Tín hiệu phụ thuộc tỉ lệ với r² (xác suất cặp kề cùng reveal).
- **Khớp entropy không cứu được độc lập:** product-of-marginals thừa entropy đúng bằng total correlation (53,77 so với 43,08). Hạ temperature τ=0,634 để khớp entropy vẫn cho NLL 53,10 và vi phạm 0,553 — entropy khớp, cấu trúc vẫn sai. Đây là lý do so sánh ở entropy khớp của bài báo là điều kiện cần, và cũng cho thấy NLL thô không phải thước đo công bằng giữa các sampler khác entropy: đầu CRF với β̂=3 (quá sắc) đạt NLL 34,18, *thấp hơn* entropy thật 43,08, trong khi vi phạm 0,139 (ít hơn thật 0,297) — nó thắng metric bằng cách bóp méo phân phối.
- **Hạng thấp chỉ rẻ khi cấu trúc thật hạng thấp:** ma trận tương thích circulant ở đây có phổ kỳ dị gần phẳng (4,00; 3,92; 3,92; 3,70; …; 0,78; 0,78; 0), nên KL của xấp xỉ hạng r còn 9,92 nat ở r=1, 1,79 ở r=8, 0,18 ở r=12 (V=16). Tham số hoá hạng thấp của JoDD đặt cược rằng pairwise *học được theo ngữ cảnh* có cấu trúc hạng thấp hơn nhiều so với tương thích cứng kiểu này. Kế toán chi phí: forward-backward đầy đủ tốn V² phép nhân/vị trí (V=32.768 là ~1,07 tỷ), hạng r tốn V·r (r=16: 524k), độc lập tốn V.
- **Đầu CRF chịu nhiễu unary tốt hơn hẳn độc lập:** nhiễu unary σ=1,0 (bằng độ lệch của chính unary) đẩy NLL của CRF 43,08 → 46,84, trong khi độc lập từ unary nhiễu là 71,93. Nhưng β̂ bằng nửa giá trị thật (1 thay vì 2) đã tốn NLL 56,99 — ước lượng đúng cường độ phụ thuộc quan trọng hơn độ sạch của unary.
- **Giới hạn chuỗi:** phụ thuộc tầm xa (thưởng η khi x₀=x_{L-1}, liệt kê chính xác L=8, V=4) vô hình với mô hình chuỗi: η=4 cho P(x₀=x_{L-1})=0,948 thật so với 0,250 của chuỗi, trong khi tỉ lệ tương thích kề gần như không đổi (0,820) — metric cục bộ không phát hiện được cái chuỗi bỏ sót.
- **Đảo ngược số liệu bài báo:** nửa số bước mà throughput 1,9× hàm ý chi phí đầu CRF chỉ ~5,3% một bước backbone (2/1,9−1); nếu đầu tốn 25% thì chỉ còn 1,60×, 50% thì 1,33×. Đầu ~100k tham số không thể là bảng pairwise V×V vật chất hoá (đạt 100k ngay ở V=316) — nó phải là chiếu hạng thấp từ chiều ẩn, ví dụ d×r với (d,r)=(2048,49) hay (4096,24).

Số liệu đầy đủ: [docs/benchmark-results.md](docs/benchmark-results.md).

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 18 test
python3 benchmarks/bench_jodd_crf.py       # 10 bảng, ~79 giây
```

Không cần thư viện ngoài.

## Giới hạn

- Không huấn luyện mô hình ngôn ngữ, không tái lập số liệu của bài báo; unary ở đây là Gaussian đặt tay và tương thích kề là cấu trúc cứng, trong khi JoDD học pairwise theo ngữ cảnh từ backbone thật.
- Reveal theo block liên tục trái→phải là đơn giản hoá của lịch reveal theo độ tự tin; bảng thứ tự ngẫu nhiên cho thấy kết luận định tính giữ nguyên nhưng khoảng cách native–joint hẹp lại.
- Ước lượng β bằng khớp moment trên chuỗi đồng nhất tách riêng cơ chế giám sát; huấn luyện CRF thật còn học unary/pairwise theo ngữ cảnh đồng thời.

## English summary

Pure-Python simulation of the linear-chain CRF head mechanism from Joint Discrete Diffusion (arXiv:2612.29437). Ground truth is an exactly controlled chain distribution, so forward-backward gives oracle marginals, entropy and joint samples. Independent sampling from the *exact* marginals still pays +21.9 nats/sequence (KL(product‖joint), twice the total correlation) and 0.65 vs 0.30 incompatible adjacent pairs at L=32, V=8, beta=2. Joint block sampling is exact at any step count, while the strongest independent-within-step decoder needs all 32 steps to match one joint step (random reveal order helps it, 53.9 vs 64.3 NLL at 2 steps, but does not close the gap). The beta-gradient of a training example is exactly zero when no neighbouring pair is co-revealed: at reveal rate 0.05, 95.5% of examples carry no dependence signal and beta estimates have sd 3.82 around the truth 2, vs 0.078 for reveal-all. Matching entropy by temperature (tau=0.634) leaves NLL at 53.1 vs 43.1 and violations at 0.55 vs 0.30; raw NLL also rewards over-sharpening (beta_hat=3 scores 34.2, below the true entropy). The hard compatibility matrix here has a near-flat singular spectrum, so low-rank approximation stays expensive (KL 1.79 nats at rank 8 of 16) — the paper's low-rank head bets that learned contextual pairwise structure is far more compressible. Inverting the headline numbers: half the steps at 1.9x throughput implies the head costs only ~5.3% of a backbone step, and a ~100k-parameter head cannot be a materialised V×V table (that hits 100k at V=316).
