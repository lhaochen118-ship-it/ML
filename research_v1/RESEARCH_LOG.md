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

---

## 10. Ghi chú xác minh tài liệu tham khảo (audit Wave 0)
Cả 4 audit đều do agent nền thực hiện, chỉ đọc được abstract, listing và snippet (arxiv, nature, doi, crossref,
pmc, proceedings bị chặn). Ma trận prior art: DICE 26 dòng, LQSA 26, MIRAGE 32, PRISM 27 (file
`*/outputs/prior_art_matrix_*.csv`). Những điểm **chưa xác minh hoặc đã đính chính**:
* **DICE:** Tchetgen Tchetgen & Robins 2010 (trích từ trí nhớ); tiêu đề chính xác của Hooker 2004 KDD và Liu & Owen
  2006; năm của LOCO (Lei et al., JASA 2018; arXiv 1604.04173 đã xác minh). Câu trích "Diamond cannot distinguish
  between direct interactions and interactions caused by transitive effects" lấy từ excerpt tìm kiếm, chưa đối chiếu
  với PDF.
* **LQSA:** dạng chính xác của phân phối lấy mẫu tối ưu và tính tiệm cận của phép kiểm định trong Sawade 2012;
  chi tiết phần mở rộng soft-loss của DISCERN (Balachandran 2026, arXiv 2609.17560); arXiv id của Schmutz 2026
  (2612.05567) chỉ thấy qua mirror; Usama & Qadir 2026 (arXiv 2611.04192) chỉ thấy qua mirror.
* **MIRAGE:** không tìm thấy bài Stempfle & Johansson 2024 theo đúng tiêu đề (các bài liên quan đã xác minh:
  arXiv 2206.11161, 2505.03393); DOI JRSSB của Ma–Wang–Samworth chưa resolve (bản arXiv 2504.15388 đã xác minh);
  venue của Zaffran 2024 (arXiv 2405.15641); chi tiết Xu & Jiang ICML 2026 chỉ có từ tóm tắt thứ cấp; Stokes 2025
  (arXiv 2504.00322); danh sách tác giả của Goldwasser 2021; workshop NeurIPS 2023 về MNAR outcomes; số volume/trang
  của Tan 2006.
* **PRISM:** bản đầy đủ của xRFM (R1) và arXiv 1712.09001 chưa đọc. Đính chính: Vivarelli & Williams là NIPS 11 (1998),
  không phải 1999; bài consistent-EGOP là của Trivedi, Wang, Kpotufe, Shakhnarovich (không phải Belkin).
* Bổ sung so với blueprint: các tài liệu có trong ma trận nhưng blueprint không nêu: MLKR 2007, Cawley & Talbot 2007,
  Stability-Regularized CV (Cory-Wright & Gomez 2025), Chen et al. arXiv 2310.11736, Hara 2024, DISCERN 2026,
  Thomas 2015 HCPI, Dorn–Guo 2023, Le Morvan 2021, Fruth 2014, Vansteelandt 2008, Williamson 2023, Apley & Zhu 2020 (ALE).

## 11. Dòng thời gian của phiên và chỉ đạo của chủ repo
1. **12/12, khoảng 15:30 UTC:** đọc blueprint và archive V3.1. Trả lời số tài khoản Kaggle: **3** (theo blueprint);
   tối thiểu 2 nếu dùng 4 CPU/tài khoản và giới hạn 2 GPU.
2. Wave 0 chạy trong container (agent nền làm 4 audit song song; D1, L1, M1 tự code). Commit đầu: Wave 0.
3. Chủ repo cung cấp 3 token Kaggle và yêu cầu: **"chạy sao cho ít tốn token nhất mà không ảnh hưởng chất lượng"**,
   chạy tự động 8 tiếng không hỏi, ước tính GPU dự phòng. Trả lời: **không cần GPU dự phòng** (kế hoạch khoảng
   8 GPU-giờ, dự phòng ×1,5 khoảng 12 GPU-giờ, ít hơn nhiều so với quota của 3 tài khoản; thực tế dùng 0).
4. Tạo môi trường cloud "ML" cho phép Kaggle (rồi thêm `www.kaggleusercontent.com` khi tải output bị chặn).
5. Chiến lược tiết kiệm token: job nhẹ (M2) chạy tại container; job nặng (D2–D4, M3, M4) chạy trên Kaggle; chờ bằng
   `kwait.sh` chạy nền (không tốn token khi chờ); chỉ in bảng tóm tắt gọn.
6. Chỉ đạo "nếu chạm giới hạn 5 tiếng thì tạm dừng, reset thì chạy tiếp": đã đặt 3 lịch nhắc tự đánh thức phiên
   (19:17, 21:47, 23:47 UTC). Lịch đã được **xoá** khi mọi job hoàn tất sớm (khoảng 2 tiếng); không lịch nào chạy.
7. Câu hỏi "cần thêm tài khoản không?": không cần; nhannguyen24 bận với dự án khác.
8. **13/12:** chủ repo yêu cầu chạy M4 dù M3 fail (owner override), rồi yêu cầu ghi toàn bộ thông tin lên repo.

## 12. Tóm tắt các thiết kế đã đăng ký trước
* **D2:** p=10 biến nhị phân (latent AR(1)); X3 là proxy của X2 (lật nhãn 15%, ở S4 là 7%). Hiệu ứng chính
  [1, 1, 0,5, 0, 0,5, 0,5, 0,3, 0,3, 0,3, 0]; cặp thật (1,2)=1,0 và (4,5)=0,8.
  * S1: ρ = 0,5.
  * S2: thêm tương tác 3 chiều (6,7,8)=1,2.
  * S3: global null (không có cặp thật).
  * S4: ρ = 0,85.
  * Mức q = 0,10, ε overlap = 0,02. Chia mẫu S1/S2 50/50.
* **D3:** K=3 ordinal, p=8. Y = 1,2(X0−1)² + 0,8X2 + (X2−1)(X4−1) + 0,6X5 + N(0,1). Bẫy độ cong (0,1), bẫy bắc cầu (3,4),
  ε = 0,01. Dữ liệu thật: California housing.
* **D4:** xem `DICE/configs_locked_D4.yaml` (p=10, ρ=0,5, n=6000; cặp thật (0,6), (4,8); dữ liệu wine quality OpenML 287).
* **M2:** W ~ N(0, Σ) (d=3, tương quan 0,5); X2 có 3 mức qua softmax(WA); Y logistic. Theta = log Γ·[0; 0,5; 1].
  * A: MAR (Γ=1), không shift.
  * B: MNAR Γ=3, không shift.
  * C: Γ=3, tỉ lệ missing tăng (a0 −1 → 0).
  * D: Γ=3, đảo chiều cơ chế.
  * E: MAR → MNAR Γ=4.
  * n = 20000, 20 seed, Γ_decl ∈ {1; 1,5; 2; 3; 5; 8}.
* **M3:**
  * Adult (OpenML 1590, X2 = tertile của tuổi; chia ngẫu nhiên).
  * Bank (OpenML 1461, X2 = tertile của balance V6, bỏ V12 duration vì leak; chia theo thứ tự thời gian).
  * Chia dữ liệu: TRAIN 50% / REF 40% và DEPLOY 60% của phần còn lại. Kịch bản B, C, D, E giống M2.
  * B = 10 bootstrap, 5 seed.
* **M4:** xem `MIRAGE/configs_locked_M4.yaml`.

## 13. Danh mục kernel Kaggle (private)
| Tài khoản | Kernel | Job |
|---|---|---|
| caohuyen74 | research-v1-d2-s1, -d2-s2, -d3-syn, -m3-adult, -d4-syn, -m4-credit | D2 S1/S2, D3 synthetic, M3 adult, D4 synthetic, M4 credit |
| duckzuykobip | research-v1-d2-s3, -d2-s4, -d3-real, -m3-bank, -d4-real, -m4-magic (v1 lỗi, v2 OK) | D2 S3/S4, D3 real, M3 bank, D4 real, M4 magic |
| nhannguyen24 | research-v1-m3-adult, -m3-bank | bị kẹt hàng đợi rồi chuyển đi; kết quả không dùng |

## 14. Ghi chú tính toàn vẹn
* `run_metadata` của D1, L1, M1 (Wave 0) ghi commit hash `6dd4755` (commit gốc), vì code lúc chạy chưa được commit.
  Code tương ứng có trong commit Wave 0 ngay sau đó. Các job Kaggle ghi đúng commit qua `RESEARCH_COMMIT`.
* Archive V3.1: blueprint nói đã kiểm CRC 36/36. Phiên này **không** tự kiểm lại SHA256SUMS. Archive chỉ được giải nén
  vào thư mục tạm để đọc, không bị sửa.
* Phản biện archive V3.1 (từ blueprint §3, vẫn đúng): pilot SRRG chỉ là probe synthetic; CISIR chọn cặp giả ở khoảng
  33% seed dưới null (không phải FDR control); GCMR thua Naive Bayes và max-entropy (Brier 0,1775 so với 0,1456 và
  0,1545), có gain âm ở 5/12 lần lật nhãn, và "max_entropy_brier" thực ra là phép chiếu bình phương có trọng số.

## 15. Phụ lục số liệu và chi tiết bổ sung (trước đây chỉ có trong chat)
* **Bảng tổng hợp mới được lưu:** `DICE/outputs/D2/fdr_power_report_all.csv`; `MIRAGE/outputs/M2/oracle_coverage_min_by_gamma.csv`;
  `MIRAGE/outputs/M2/baseline_mse_to_mu_x1000.csv`; `MIRAGE/outputs/M3/m3_summary.csv`; `MIRAGE/outputs/M4/m4_summary.csv`.
* **M2 — tipping point (độ phủ tối thiểu với nuisance oracle, theo Γ_decl):**
  * B (Γ thật = 3): 0,649 ở Γ=2, tăng lên 1,0 ở Γ=3.
  * C: 1,0 ngay từ Γ=2.
  * D (đảo chiều): 0,997 ngay ở Γ=1,5, vì hai chiều bù trừ nhau.
  * E (Γ thật = 4): 0,973 ở Γ=2, 1,0 ở Γ=3.

  Suy luận: tập composite bảo thủ; tipping point thực nghiệm thường thấp hơn Γ thật.
* **M2 — MSE-to-μ của baseline (×1000):**

  | Kịch bản | MAR plug-in | pattern | LightGBM-NaN | MICE-LR | missForest |
  |---|---|---|---|---|---|
  | A | 0,13 | 9,30 | 3,23 | 1,87 | 2,54 |
  | B | 7,67 | 6,88 | 2,84 | 2,49 | 3,78 |
  | C | 4,44 | 7,01 | 3,10 | 1,74 | 2,69 |
  | D | 0,56 | 17,06 | 13,59 | 7,26 | 7,15 |
  | E | 3,76 | 13,85 | 7,81 | 6,15 | 6,57 |

  Nhận xét: MICE-LR mạnh bất ngờ dưới MNAR không shift. Pattern model (Bayes-optimal về lý thuyết khi không shift)
  bị nhiễu vì chỉ học trên các dòng missing.
* **M3 — Brier ×1000 của baseline:**

  | | LightGBM-NaN | MAR | MICE-LightGBM | pattern | REF μ |
  |---|---|---|---|---|---|
  | adult | 87–105 | 89–108 | 88–106 | 91–113 | 90–109 |
  | bank | 162–183 | 163–185 | 163–183 | 164–187 | 116–128 |

  Ở bank, khoảng cách lớn so với REF μ là bằng chứng của concept drift theo thời gian.
* **M4 — độ rộng và tỉ lệ giữ lại (MIRAGE-boot):**
  * credit: width 0,141 / 0,170 / 0,185 và keep 0,41 / 0,30 / 0,26 (Γ = 1 / 2,5 / 4).
  * magic: width 0,142 / 0,274 / 0,341 và keep 0,45 / 0,24 / 0,19.
  * Khi so ở cùng tỉ lệ giữ lại, MIRAGE cũng thua abstention theo độ tự tin của MICE-LightGBM (ví dụ credit P:
    0,083 so với 0,073).
  * Credit chọn X2 = `x6` (PAY_0, trạng thái trả nợ tháng gần nhất).
* **D2 — thời gian chạy thử tại chỗ:** khoảng 15–20 giây mỗi seed-run (n=2000, 45 cặp, 4 lõi). Bước tốn thời gian nhất
  là oracle propensity với pool 400k và các LR 4 lớp.
* **Token Hugging Face** đã được cung cấp nhưng **không cần dùng** cho job nào. Dữ liệu lấy từ OpenML/sklearn trên
  Kaggle, nơi có internet. Token không được lưu ở đâu.
* **Kaggle dùng chung với dự án khác:** trên các tài khoản có kernel của dự án khác (`qsa-cpu-w1r-*`,
  `qtri-asset-qmoe-*`, `cdq-e05-*`, `req-r0x-*`). Chúng chiếm slot và có thể làm job xếp hàng.
* **Quyết định không chạy lại 26 legacy job** (blueprint §3): không có pilot nào trong archive V3.1 được chạy lại trong
  phiên này.

## 16. Kiểm tra tái lập và tổng thời gian tính toán (rà soát lần 3)
* **Tái lập độc lập M3:** hai kernel M3 bị kẹt trên `nhannguyen24` cuối cùng đã chạy xong. Chúng chạy cùng code và cùng
  seed nhưng trên tài khoản khác, máy khác và commit khác (`d96a574` so với `a82dc5f`; code M3 giữa hai commit không
  đổi). So với kết quả chính thức: **600/600 dòng khớp, sai lệch tuyệt đối tối đa = 0** trên Brier, MSE, coverage và
  width (`MIRAGE/outputs/M3/reproducibility_check_duplicate_run.json`). Pipeline seed + LightGBM tất định trên cùng
  image Kaggle.
* **Môi trường Kaggle thực tế:** Python 3.13.18, **LightGBM 4.6.0** (bản lock tại chỗ là 4.7.0), 4 CPU. Kết quả tại chỗ
  và trên Kaggle có thể lệch nhẹ do khác phiên bản LightGBM. Mọi kết quả chính thức của D2–D4 và M3–M4 đều chạy trên
  Kaggle với 4.6.0.
* **Tổng runtime đo được** (16 file run_metadata): **khoảng 4,96 CPU-kernel-giờ**, so với kế hoạch blueprint là 76
  CPU-giờ + 12 GPU-giờ. Chi tiết từng job nằm trong `experiment_manifest.json` (`measured_runtime_sec_by_metadata`).
* **Thời gian thực:** Wave 0–3 từ khoảng 15:30 đến 17:50 UTC ngày 12/12. M4 từ khoảng 03:00 đến 03:25 UTC ngày 13/12.
* **Branch:** archive V3.1 có prompt yêu cầu tạo các branch `research/srrg-v1`, `research/cisir-v2`, `research/gcmr-v3`.
  Phiên này **không** tạo chúng, vì blueprint V1.0 thay thế kế hoạch legacy và quy định làm trong `research_v1/`; ngoài
  ra phiên chỉ được push lên `claude/kind-brown-mmpr29`.
* Rủi ro của DICE do audit D0 nêu, ghi lại đầy đủ:
  * khi tương quan rất cao, vùng overlap sụp, nên DICE mất power thay vì tách được tương tác trực tiếp và bắc cầu
    (D3/ρ=0,9 xác nhận);
  * guarantee có thể bị xem là hệ quả của Williamson 2023 cộng DML;
  * mảng sensitivity analysis với input phụ thuộc chưa được tìm kiếm hết.
* Điều kiện mở lại LQSA do audit L0 nêu: phải chứng minh được lợi ích vượt hằng số so với audit tuần tự (kiểu DISCERN),
  hoặc chỉ ra setting khác về bản chất.

## 17. Các sửa lỗi kỹ thuật nhỏ còn thiếu (rà soát lần 4)

Những lỗi dưới đây chỉ là lỗi code hoặc hạ tầng. Không lỗi nào làm đổi config khoa học hay kết quả đã báo cáo.

* **LQSA `coverage_simulation.py`**: gặp `ZeroDivisionError` khi tính tỉ lệ phương sai lúc `var_d = 0` (không có cặp
  nào bất đồng). Đã sửa để trả về `None` thay vì chia cho 0. Lỗi này xảy ra trước lần chạy chính thức.
* **`common/runmeta.py` (RunRecorder)**: script ghi output trước khi thư mục `out_dir` tồn tại. Đã sửa để `makedirs`
  ngay khi vào context.
* **Bộ đóng gói kernel Kaggle (`kaggle/build_kernel.py`)**:
  * Bỏ bước `pip install -r requirements.lock.txt`, vì Kaggle chạy Python 3.13, khác bản local, nên dễ vỡ.
    Kernel dùng thư viện có sẵn của Kaggle; phiên bản thực tế được ghi trong `run_metadata_*.json` (xem §16).
  * Thêm fallback `extractall` khi giải nén tar base64.
  * Truyền commit qua `RESEARCH_COMMIT`.
* **M3 smoke test**: gặp `KeyError` do index pandas không liên tục sau khi lọc. Đã sửa bằng `reset_index(drop=True)`
  và `np.asarray(y)`. Lỗi này được phát hiện trước lần chạy chính thức.
* **M4 magic v1**: LightGBM báo lỗi "Do not support special JSON characters in feature name". Đã sửa bằng
  `re.sub(r"[^0-9A-Za-z_]", "_", name)` rồi chạy v2 (xem §5); config không đổi.
