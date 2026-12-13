# RESEARCH LOG — ML Independent Research Blueprint V1.0

Nhật ký đầy đủ của phiên triển khai blueprint (12–13/12/2026). Nội dung gồm: bối cảnh, quyết định, kết quả,
lỗi gặp phải, kinh nghiệm vận hành, giả thuyết, suy luận và hướng phát triển đề xuất. Số liệu chi tiết nằm trong
`wave_report.md`, `experiment_manifest.json` và thư mục `*/outputs/`.

---

## 0. Bối cảnh và quy ước

* Nguồn yêu cầu: `ML_Independent_Research_Blueprint_V1.0.pdf` (gốc repo). Archive cũ
  `ML_Three_Independent_Research_Directions_V3.1.zip` (SRRG, CISIR, GCMR) **không bị sửa**. 26 legacy jobs + 1 optional
  vẫn ở trạng thái PENDING và chỉ dùng làm historical controls, theo đúng blueprint §3.
* Branch làm việc: `claude/kind-brown-mmpr29`. Mọi code và kết quả nằm trong `research_v1/` (DICE, LQSA, MIRAGE,
  PRISM, common, kaggle).
* Quy tắc blueprint đã áp dụng:
  * Mỗi nhánh có gate riêng; không có phụ thuộc giữa các nhánh. Gate fail thì đánh dấu `SKIPPED_BY_GATE`.
  * Mọi job đều ghi `run_metadata_<job>.json`: phiên bản package, phần cứng, runtime, peak RAM, commit, câu lệnh, seed.
  * Không dùng "first/novel/SOTA". Kết quả âm được báo cáo đầy đủ.
  * Config xác nhận được **khóa và commit trước khi chạy** (D4: `DICE/configs_locked_D4.yaml`;
    M4: `MIRAGE/configs_locked_M4.yaml`).
* Seed gốc: 20261212. Môi trường: `requirements.lock.txt` (Python 3.13, numpy 2.5.3, scipy 1.18.1, sklearn 1.10.0,
  lightgbm 4.7.0, pandas 3.0.5, statsmodels 0.15.0). Trên Kaggle dùng image mặc định; phiên bản thực tế được ghi
  trong run metadata.

---

## 1. Tóm tắt kết quả cuối

| Hướng | Wave 0 | Wave 1 | Wave 2 | Wave 3 | Kết luận |
|---|---|---|---|---|---|
| **DICE** | D0 CONTINUE (claim thu hẹp, độ tin cậy thấp); D1 PASS | D2 PASS* | D3 PASS* | **D4 PASS (locked)** | Hướng duy nhất qua mọi gate |
| **MIRAGE** | M0 CONTINUE; M1 PASS | M2 PASS* | **M3 FAIL** | **M4 FAIL** (owner override; G1 hiệu chỉnh đạt, G2 abstention 0/6) | Lý thuyết đúng, khoảng có hiệu chỉnh; không có lợi thế quyết định |
| **LQSA** | L0 **NO_GO**; L1 PASS | L2–L4 SKIPPED_BY_GATE | | | Ý tưởng đã có trong prior art |
| **PRISM** | P0 **NO_GO**; P1 SKIPPED | P2–P3 SKIPPED_BY_GATE | | | Ý tưởng đã có trong prior art (MLKR 2007) |

\* PASS kèm caveat, chi tiết ở các mục dưới.

GPU đã dùng: **0 giờ**. Toàn bộ job chạy trên CPU (container cloud 4 vCPU, hoặc Kaggle CPU kernel).

---

## 2. Kaggle và hạ tầng — kinh nghiệm vận hành

### 2.1 Số tài khoản
* Theo blueprint (4 hướng, 19 job): **3 tài khoản**, với quy tắc 1 GPU + 3 CPU mỗi tài khoản cùng lúc. Lý do: đỉnh
  Wave 0 là 8 CPU, đỉnh Wave 2 là 3 GPU.
* Sau Wave 0 chỉ còn 2 hướng, nên **2 tài khoản là đủ**. Thực tế không cần GPU.
* Tài khoản đã dùng: `caohuyen74` và `duckzuykobip` (cả hai chạy nhanh, không phải xếp hàng). `nhannguyen24` bị một
  dự án khác của chủ repo (kernel `req-r0x`) chiếm slot, khiến M3 xếp hàng hơn 75 phút. M3 đã được chuyển sang 2
  tài khoản kia. Hai kernel M3 cũ trên `nhannguyen24` có thể vẫn tự chạy khi đến lượt; chúng chỉ tốn quota.
* Bài học: kiểm tra `kaggle kernels list --mine --sort-by dateRun` trước khi giao job, vì các dự án khác có thể đang
  dùng chung tài khoản.

### 2.2 Cơ chế chạy (`research_v1/kaggle/`)
* `build_kernel.py`: nhúng toàn bộ code `research_v1` (trừ outputs) thành base64 tar vào một kernel script, nên kernel
  tự chứa đủ code và không cần quyền đọc repo. Commit hash được truyền qua biến môi trường `RESEARCH_COMMIT`.
  Kernel **không** pip-install lại phiên bản đã khóa, để tránh lệch phiên bản Python trên Kaggle.
* `kpush.sh <user> <JOB> <gpu0|1> <cmd...>`: build rồi push. Token đọc từ `~/.kaggle/tokens/<user>`, nằm ngoài repo
  và không bao giờ được commit.
* `kwait.sh user/slug ...`: poll mỗi 120 giây, thoát khi mọi kernel đã kết thúc. Chạy nền để tiết kiệm token.
* `kget.sh user/slug dest`: tải output của kernel.
* Kaggle CLI 2.2.5 dùng token dạng `KGAT_...` qua `KAGGLE_API_TOKEN` + `KAGGLE_USERNAME`.
* Mạng: môi trường cloud cá nhân "ML" cho phép `www.kaggle.com`, `kaggle.com`, `api.kaggle.com` và
  `www.kaggleusercontent.com`. Host cuối là nơi chứa output kernel và ban đầu bị thiếu.
* Không truy cập được arxiv.org, nature.com, doi/crossref hay các trang proceedings, nên các audit prior-art chỉ đọc
  được abstract và snippet.

### 2.3 Thời gian chạy thực đo
| Job | Nơi chạy | Runtime |
|---|---|---|
| D1, L1, M1 | container | 10–35 giây |
| D2 (4 shard) | Kaggle CPU | 50–54 phút/shard |
| D3 synthetic / real | Kaggle | khoảng 14 phút / 8 phút |
| D4 synthetic / real | Kaggle | khoảng 15 phút |
| M2 | container | khoảng 2 phút (100 run) |
| M3 adult / bank | Kaggle | khoảng 12 / 15 phút |
| M4 credit / magic | Kaggle | khoảng 10–15 phút (magic chạy 2 lần) |

Số CPU-giờ trong blueprint là cận trên rất rộng: thực tế chỉ khoảng 5–10% con số kế hoạch.

### 2.4 Bảo mật
* Token HF và Kaggle đã bị dán vào chat. **Nên thu hồi và tạo lại.** Không token nào nằm trong repo; `.gitignore`
  chặn `kaggle.json`, `.env` và `kaggle/build/`.

---

## 3. DICE — Direct Interaction Conditional Estimation

### 3.1 Estimand
`psi_ij(x) = m(x) - E_{Xi'|z} m - E_{Xj'|z} m + E_{Xi'|z}E_{Xj'|z} m`, với reference measure là **conditional product**.
Với biến nhị phân: `psi = (x_i - pi_i(z))(x_j - pi_j(z)) Delta_ij(z)`, trong đó `Delta` là mixed difference của m.

### 3.2 D0 — prior art (`DICE/outputs/prior_art_matrix_DICE.csv`, `estimand_spec.md`)
* Null hypothesis (cộng tính có điều kiện, tức mixed partial bằng 0 tại z cố định) **không mới**: đã có trong Hooker
  generalized fANOVA, total interaction index (Fruth et al. 2014), Vansteelandt et al. 2008 và định nghĩa của
  Friedman–Popescu.
* ALE bậc 2 lấy trung bình mixed partial theo Z|(x_i,x_j). Null của DICE kéo theo null của ALE2 nhưng chiều ngược lại
  không đúng (phản ví dụ: tương tác 3 chiều với E[X_k|x_i,x_j]=0).
* Khi các input độc lập, DICE trùng với total interaction index. Phiên bản dùng conditional measure thì chưa tìm thấy
  trong các tài liệu đã đọc.
* Việc tách tương tác trực tiếp khỏi tương tác bắc cầu **không phải đặc điểm riêng của DICE**: mọi định nghĩa có điều
  kiện và nằm trên support đều làm được. Diamond (Chen et al. 2025, NMI) có nêu đây là open problem.
* Claim còn lại: phép kiểm định orthogonal/doubly robust cho conditional-product interaction functional, hợp lệ tại
  boundary null, và có FDR trên mọi cặp. Độ tin cậy: **thấp**, vì chỉ đọc được abstract.
* Baseline mạnh nhất **chưa chạy**: interaction VIM theo khung Williamson et al. 2023 (so m với fit tốt nhất cộng tính
  theo (i,j)); ngoài ra còn ALE2 kèm bootstrap/permutation và Diamond.

### 3.3 D1 — kiểm tra toán học (exact, 16/16 check)
* Ψ = 0 ở null bắc cầu (chain, proxy/common-cause) và Ψ > 0 ở tương tác trực tiếp. Phương pháp abstain khi overlap
  không đủ (conditional suy biến, hoặc product support nằm ngoài joint support).
* Screen marginal-pair cho tương tác giả 0,25–0,49.
* **Kết quả âm quan trọng:** nếu biết đúng m, PD-based H² trên toàn mô hình cũng tách được tương tác bắc cầu. DICE khác
  về estimand ở hai trường hợp: (a) tương tác 3 chiều bị triệt tiêu khi lấy trung bình marginal; (b) vùng không
  overlap (PD-H báo H²=1 ở nơi không nhận diện được).
* Plug-in Ψ̂ bị lệch dương bậc O(1/n). Vì vậy cần phép kiểm định debiased; D2 dùng sample split cộng AIPW.

### 3.4 D2 — prototype và FDR (Kaggle, 50 seed × n ∈ {2000, 5000} × 4 kịch bản × 45 cặp)
* Kiểm định: chia mẫu S1/S2; m̂ là LightGBM; propensity 4 ô e_ab(z) là multinomial logit; hướng h = Δ̂(z); score AIPW;
  thống kê z một phía; BH ở q = 0,10.
* FDR của DICE: 0,06–0,10. Power: 0,93–1,0; giảm còn 0,37–0,70 khi overlap yếu (S4, overlap 0,39).
* Marginal-pair OLS: FDR 0,46–0,90 và bác bỏ cặp bắc cầu ở 98–100% số seed.
* **Full pairwise OLS ngang hàng** trong DGP toàn nhị phân (gần như đúng đặc tả): FDR 0,06–0,16; một lần vượt
  tolerance (S3, n=5000: 0,16).
* Ablation:
  * m bị đặc tả sai (dùng m cộng tính trong score) mà propensity đúng: FDR vẫn ≤ 0,12, tức double robustness hoạt động.
  * Propensity bỏ qua Z: FDR lên tới 0,88. **Tính hợp lệ phụ thuộc vào propensity**, vì m̂ không bao giờ chính xác.
* Dùng nuisance oracle: FDR 0, tức kiểm định bảo thủ.

### 3.5 D3 — stress test (biến ordinal K=3, ρ ∈ {0,3; 0,6; 0,9}, 30 seed) và dữ liệu thật
* Tổng quát hoá cho K mức: hướng h_ab là ma trận double-centered không trọng số, nên mọi m cộng tính theo (a,b) cho kỳ
  vọng 0. Thống kê doubly robust.
* **Lỗi phát hiện khi smoke test 1 seed** (trước lần chạy chính thức): propensity coi Z là biến số tuyến tính, nên
  P(X3|X2) (proxy) bị đặc tả sai và cặp bắc cầu (3,4) bị bác bỏ sai. Đã sửa bằng one-hot Z. Việc sửa được ghi trong
  header của script.
* Kết quả:
  * FDR của DICE: 0,146 / 0,067 / 0,067 (ρ = 0,3 / 0,6 / 0,9). Kết quả ở ρ = 0,3 sát ngưỡng tolerance 0,15.
  * OLS: 0,55–0,74.
  * Bẫy độ cong (0,1): OLS bác bỏ 100%, DICE 0%. Bẫy bắc cầu: DICE 0%.
  * Power: 1,0 / 0,97 / 0,30. Ở ρ = 0,9 chỉ khoảng 2% khối z có đủ overlap, nên phương pháp abstain.
* California housing (biến chia tertile, 20 lần chia đôi ngẫu nhiên): các cặp ổn định gồm MedInc×HouseAge (overlap
  0,56) và HouseAge×AveOccup (overlap 0,95). Một số cặp địa lý ổn định nhưng overlap < 0,15. Không có ground truth.

### 3.6 D4 — xác nhận khóa (config commit trước khi chạy)
* DGP mới (p=10, ρ=0,5, n=6000), 40 seed chưa từng dùng (1000000–1000039):
  * FDR (BH) **0,113**, power **0,988**.
  * Bẫy độ cong: DICE 0,025, OLS 1,00. Bẫy bắc cầu: DICE 0,05.
  * Với BY: FDR 0, power 0,962.
  * Gate PASS.
* Wine quality (dữ liệu chưa dùng): DICE có 0 cặp được chọn ở ≥ 80% số lần chia. OLS có 7 cặp, trong đó
  density×alcohol có overlap 0,01 (ngoại suy ra ngoài support).

### 3.7 Suy luận về DICE
* Claim có bằng chứng: khi propensity đúng, DICE kiểm soát FDR và tránh được hai loại tương tác giả mà các screen phổ
  biến mắc phải: (i) do độ cong không được mô hình hoá trong OLS tuyến tính×tuyến tính khi các biến tương quan;
  (ii) do bắc cầu trong marginal screen. DICE abstain thay vì ngoại suy ra ngoài support.
* Đánh đổi: power sụt mạnh khi tương quan cao. Đây là hệ quả đúng của định nghĩa (không có thông tin trong dữ liệu),
  không phải bug. Mọi claim phải đi kèm báo cáo overlap.
* Rủi ro tính mới: kiểm định có thể bị xem là hệ quả của Williamson et al. 2023 cộng DML chuẩn.

---

## 4. LQSA — Label-Query Safe Adaptation (dừng ở Wave 0)

* L1 (đúng về kỹ thuật):
  * Ước lượng Horvitz–Thompson của paired risk không lệch; đã kiểm bằng cách liệt kê đủ 2^10 mẫu.
  * Đồng nhất thức Brier: Var[d|x] = 4(p0−p1)²η(1−η) ≤ (p0−p1)².
  * Cận miền giá trị biết trước khi query: B_i = |p0−p1|·max(p0+p1, 2−p0−p1).
  * Các cận Hoeffding/Bernstein với mẫu hữu hạn có độ phủ ≥ 0,99 và false-safe = 0. Cận CLT phủ thiếu (0,91), nên
    **không dùng được** cho safety gate.
  * Lấy mẫu theo disagreement giảm phương sai 1,3–1,9 lần, và trên 30 lần khi disagreement thưa. Lấy mẫu theo entropy
    của source có thể **tệ hơn uniform** (0,44 lần).
  * Đã sửa lỗi hằng số Bernstein (cần 2cL/3, không phải cL/3) trước khi chạy.
  * Đã sửa seed phụ thuộc `hash()` (không tất định giữa các process) trước khi chạy.
* L0: đã được bao phủ bởi Sawade, Landwehr & Scheffer 2012 (active comparison), Zrnic & Candès 2024 (active inference),
  Hara et al. 2024, và DISCERN 2026 ("Pay Only for Disagreement", preprint: gắn nhãn chỉ ở chỗ hai model bất đồng, có
  phán quyết SAFE/REGRESSION với mẫu hữu hạn). Kết luận NO_GO, độ tin cậy trung bình.
* Có thể mở lại nếu đọc bản đầy đủ cho thấy DISCERN không bao phủ setting pool cố định, loss Brier, design-based.

## 5. MIRAGE — MNAR Identification and Robust Generalization Envelope

### 5.1 M0 — prior art
* Với giả định A0 (R ⊥ Y | X), m được nhận diện từ các dòng đầy đủ; phần chưa biết chỉ là P(X_j | X_-j, R=0). Ràng
  buộc odds-ratio ≡ **Tan's marginal sensitivity model**. Vì vậy khoảng cho một biến, không có shift, là hệ quả của
  Dorn–Guo 2023 / Zhao–Small–Bhattacharya 2019, **không mới**.
* Le Morvan et al. 2021: impute-then-regress là Bayes-optimal dưới một cơ chế cố định. Nghĩa là khi không có shift,
  MIRAGE quy về pattern embedding.
* Phần có thể mới: (i) hai cơ chế khác nhau ở train và deploy (Γ_tr, Γ_dep); (ii) nhiều biến MNAR; (iii) predictor
  minimax, tipping point và abstention có bảo đảm.
* Đối thủ gần nhất (chưa đọc bản đầy đủ): Xu & Jiang ICML 2026, "Robust contextual optimization with missing
  covariates" (theo tóm tắt, giả định MAR).

### 5.2 M1 — LP chính xác (300 bài toán, 7 họ check, tất cả 100%)
* Charnes–Cooper LP cho khoảng sharp; Γ=1 cho điểm MAR; Γ→∞ cho cận Manski với sai số ≤ 1/(Γ·min p).
* Tập composite hai cơ chế rộng bằng 0,54–0,84 lần tập gộp Γ_tr·Γ_dep (binary X2). **Chưa chứng minh cho K > 2**, vì
  bài toán khi đó là bilinear.
* Ghi chú kỹ thuật: lần check giới hạn Γ→∞ đầu tiên fail 1,3% do sai số hội tụ đúng lý thuyết (~1/(Γ·p_min)), không
  phải bug. Tolerance đã được sửa theo đúng tốc độ hội tụ.
* Dưới Brier, minimax là trung điểm khoảng. Giá trị này không bao giờ tệ hơn MAR plug-in theo worst case.

### 5.3 M2 — synthetic (20 seed × 5 kịch bản, n = 20000)
* Khi Γ_decl ≥ Γ_true: độ phủ 0,976–0,991 (nuisance ước lượng) và 1,0 (oracle).
* Ở Γ=1 (MAR), khoảng có độ rộng 0, nên với nuisance ước lượng độ phủ bằng 0. Bài học: **cần một lớp sai số mẫu**.
* Trung điểm không phải predictor điểm tốt nhất: MICE+LR tốt hơn ở kịch bản B, C; MAR plug-in tốt hơn ở D, E.
  Dưới shift, pattern model và LightGBM-NaN tệ hơn 2–3 lần.
* Độ rộng ở Γ=3 khoảng 0,25; abstention ở width ≤ 0,2 chỉ giữ khoảng 19% số dòng.
* Tolerance 0,005 được chọn trước khi xem kết quả, nhưng không ghi vào file trước khi chạy. Đã ghi minh bạch điều này.

### 5.4 M3 — bán-tổng-hợp (adult, bank; bootstrap B = 10) — FAIL
* Adult (chia ngẫu nhiên): khoảng có bootstrap đạt kiểm tra decile calibration 92–100%. Độ phủ so với proxy μ_ref chỉ
  0,64–0,67, một phần vì proxy cũng có nhiễu. Brier của trung điểm không thắng LightGBM-NaN hay MICE-LightGBM.
* Bank (chia theo thời gian): mọi predictor có Brier 0,16–0,19, trong khi model tham chiếu của giai đoạn deploy đạt
  0,12. Đây là **concept drift theo thời gian**, nằm ngoài giả định. Decile calibration chỉ 0–12%.
* Abstention giữ khoảng 50% dòng với Brier chọn lọc 0,016–0,026, nhưng **thiếu baseline abstention khớp độ tự tin**,
  nên không thể ghi công cho MIRAGE.

### 5.5 Suy luận về MIRAGE
* Phần lý thuyết đúng và kiểm được. Vấn đề thực dụng là khoảng chỉ có ý nghĩa với Γ ≤ 2; lớn hơn thì quá rộng.
* Mô hình chỉ bảo vệ trước shift của cơ chế missingness, **không** bảo vệ trước concept shift của P(Y|X). Mọi ứng dụng
  thật phải kiểm tra drift trước khi dùng.
* Giá trị thực sự (nếu có) nằm ở uncertainty có hiệu chỉnh và abstention, không nằm ở độ chính xác điểm. M4 kiểm định
  đúng điều này bằng một so sánh công bằng.

### 5.6 M4 — xác nhận khóa (OWNER_OVERRIDE)
Chủ repo yêu cầu chạy M4 dù M3 fail. Config `MIRAGE/configs_locked_M4.yaml` được commit trước khi chạy, gồm:
* dữ liệu chưa dùng: credit_default (OpenML 42477) và magic_telescope (OpenML 1120);
* cơ chế chưa dùng: pattern không đơn điệu [0, 1, 0,5];
* Γ_decl ∈ {1; 2,5; 4};
* so sánh abstention với LightGBM-NaN và MICE ở cùng tỉ lệ giữ lại.

Kết quả (`MIRAGE/outputs/M4/mirage_confirmatory_report.json`): **FAIL.**
* X2 được chọn theo quy tắc khóa: credit_default chọn `x6` (trạng thái trả nợ gần nhất); magic chọn `fAlpha`.
* **G1 PASS:** decile calibration của khoảng bootstrap ở Γ ≥ 2,5 đạt 0,97 / 0,97 / 1,00 (P / Q / R).
* **G2 FAIL (0/3 kịch bản, 0/6 ô):** Brier chọn lọc của MIRAGE ở τ = 0,1 luôn tệ hơn abstention theo |p−0,5| của
  LightGBM-NaN ở cùng tỉ lệ giữ lại. Credit: 0,080–0,086 so với 0,074–0,079. Magic: 0,031–0,037 so với 0,024–0,029.
* Brier điểm của trung điểm không thắng LightGBM-NaN hay MICE-LightGBM. Pattern model luôn tệ nhất.
* Sự cố kỹ thuật: lần chạy magic đầu lỗi vì LightGBM không nhận ký tự đặc biệt trong tên feature. Đã sửa bằng chuẩn
  hoá tên cột rồi chạy lại; không đổi config khoa học.
* **Kết luận MIRAGE:** khoảng nhận diện hợp lệ và có hiệu chỉnh trên dữ liệu chưa dùng, nhưng **không** có giá trị
  quyết định vượt baseline đơn giản. Abstention theo độ rộng khoảng kém hơn abstention theo độ tự tin. Chỉ nên định vị
  như công cụ phân tích độ nhạy (sensitivity analysis), không phải predictor. Lý do suy luận: độ rộng khoảng phản ánh
  sự mơ hồ của X2, không phản ánh độ khó dự đoán Y; còn độ tự tin của model đo trực tiếp rủi ro Brier.

## 6. PRISM — dừng ở Wave 0
* Mục tiêu tối ưu chính là MLKR (Weinberger & Tesauro 2007), cộng ARD/low-rank GP được tune bằng LOO/CV (từ
  1998–2006). Các thành phần bổ sung đều đã có: shrinkage về isotropic (Cawley & Talbot 2007); max theo fold tương
  đương Group DRO trên các fold hoán vị được, nên phần lớn chỉ theo dõi nhiễu chia fold; phạt dispersion có trong
  Stability-Regularized CV (2025).
* "Fallback về M=I" chỉ là phát biểu in-sample, không phải bảo đảm về test risk. Chen et al. (arXiv 2310.11736) đã chứng
  minh metric tối ưu trong KRR là low-rank.
* Điều kiện mở lại: một oracle inequality không tầm thường cho test risk, hoặc ablation thắng rõ CV metric learning
  trung bình theo fold có shrinkage.

---

## 7. Bài học về phương pháp
1. **Smoke test trước khi chạy chính thức** đã bắt được 3 lỗi đặc tả hoặc code: propensity ordinal tuyến tính,
   hằng số Bernstein, seed dùng `hash()`. Mọi lỗi được sửa trước lần chạy chính thức và ghi lại.
2. **Đặc tả nuisance quan trọng hơn mô hình outcome.** Tính hợp lệ của DICE phụ thuộc propensity. Biến phân loại phải
   được one-hot.
3. **Baseline đúng đặc tả rất khó thắng.** Trong DGP nhị phân, full pairwise OLS ngang hàng DICE. Lợi thế chỉ xuất
   hiện khi có độ cong hoặc tương tác bậc cao chưa được mô hình hoá.
4. **Kiểm tra không cần truth proxy** (decile calibration với Y thật) đáng tin hơn so với proxy μ_ref ước lượng.
5. **Chia theo thời gian lộ ra concept drift.** Đây là kiểm tra quan trọng mà chia ngẫu nhiên che mất.
6. **Abstention cần baseline khớp độ tự tin.** Khoảng hẹp thường trùng với dự đoán tự tin, nên selective risk thấp
   chưa phải bằng chứng. M4 xác nhận: khi có baseline khớp, MIRAGE thua 6/6.
9. Tên feature từ OpenML có thể chứa ký tự LightGBM không nhận; luôn chuẩn hoá tên cột khi nạp dữ liệu.
7. Kế hoạch compute trong blueprint là cận trên rất rộng. Nên đo thực tế ở Wave 0 (blueprint cũng yêu cầu vậy).
8. Audit prior-art chỉ dựa trên abstract là chưa đủ. Mọi quyết định NO_GO/CONTINUE đều ghi độ tin cậy.

## 8. Giả thuyết còn mở và hướng phát triển đề xuất
### DICE (ưu tiên cao nhất)
1. Đọc bản đầy đủ của Diamond, Gablenz (aLKF), Williamson 2023 và Fruth 2014; xác nhận DICE không tương đương.
2. Chạy baseline interaction-VIM kiểu Williamson và ALE2 với permutation; đó là baseline mạnh nhất chưa chạy.
3. Chứng minh hình thức: tính hợp lệ tại boundary null của thống kê chia mẫu dùng hướng Δ̂, và FDR dưới sự phụ thuộc
   giữa các cặp (BH so với BY).
4. Cross-fitting thay cho chia mẫu đơn (tăng power), với cách kết hợp p-value hợp lệ.
5. Mở rộng sang biến liên tục: conditional density hoặc bin thích nghi; propensity linh hoạt (multinomial GBM).
6. Báo cáo bản đồ overlap cho từng cặp như một sản phẩm diễn giải.
7. Kiểm tra trên benchmark có ground truth tương tác (ví dụ synthetic mô phỏng sinh học).

### MIRAGE
1. Chứng minh tính sharp của tập composite với K > 2 (bilinear).
2. Kết hợp với phát hiện concept drift; kịch bản bank cho thấy đây là điều kiện tiên quyết.
3. Abstention nên kết hợp độ rộng khoảng với độ tự tin, ví dụ abstain khi khoảng cắt qua ngưỡng quyết định. M4 cho thấy
   độ rộng khoảng đơn thuần là tín hiệu abstention kém. So sánh với conformal và selective classification.
4. Nhiều biến MNAR đồng thời (nghiệm xấp xỉ có cấu trúc).

### LQSA / PRISM
* Chỉ mở lại nếu đọc bản đầy đủ thấy có khoảng trống, theo các điều kiện đã nêu ở §4 và §6.

---

## 9. Danh mục file quan trọng
* `wave_report.md`: báo cáo theo wave. `experiment_manifest.json`: trạng thái mọi job.
* `DICE/scripts/`: dice_estimand.py (D1), d2_fdr_screen.py, d3_stress.py, d4_confirm.py.
  `DICE/configs_locked_D4.yaml`.
* `LQSA/scripts/`: lqsa_core.py, coverage_simulation.py. `LQSA/tests/estimator_unit_tests.py`.
* `MIRAGE/scripts/`: mirage_lp_solver.py (M1), m2_synthetic.py, m3_semisynthetic.py, m4_confirm.py.
  `MIRAGE/configs_locked_M4.yaml`.
* `PRISM/outputs/`: claim chart, prior art matrix, novelty decision, P1_skipped.json.
* `kaggle/`: build_kernel.py, kpush.sh, kwait.sh, kget.sh, README.md.
* `common/runmeta.py`: ghi run metadata.
