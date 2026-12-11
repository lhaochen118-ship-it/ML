# Machine Learning Research Master Plan V1.1 — SRRG

## 01 / Executive summary & audit

Mục tiêu: phát triển một thuật toán học có cơ chế thống kê giải thích được, không ghép module tùy tiện. Ứng viên SRRG (Shared-Resolution Replicated Geometry) học metric từ các gradient cục bộ độc lập, căn chỉnh độ phân giải rồi tính tích chéo. Chỉ claim tính mới sau prior-art audit và kết quả confirmatory.
Repository: https://github.com/lhaochen118-ship-it/ML ; main commit 623241ff8e558a017bfc4336c097a94d9bffa9bb. Cây Git không bị truncate: duy nhất README.md, nội dung “# ML---Theory”. Không có mã, dữ liệu hay benchmark để kế thừa. Không sửa repository.
Trạng thái: đã chạy mechanism pilot 400 seed-regime replicates; chưa chạy benchmark end-to-end. Kết quả âm: alignment không thắng cross không căn chỉnh ở high noise; pooled oracle tốt hơn. SRRG là ứng viên có điều kiện, không phải thuật toán đã xác nhận mới hay paper chắc chắn được accept.
Quyết định phạm vi: supervised regression numeric IID, small/moderate sample, latent low-rank signal; classification, OOD, recursion chỉ là backlog. Tập trung vào lý do học sai geometry, không hứa giải mọi bài toán ML.
Kế hoạch rút gọn: 5 job screening, 2 job phát triển bắt buộc + 1 optional có trigger, 2 job xác nhận. Tổng 9 core / 10 tối đa; 50 CPU-hour core, 53 tối đa (ước lượng một core-hour tương đương, chưa đo wall time, không phải cam kết). Các nhánh chạy theo dependency, không đợi barrier toàn đợt.

## 02 / Prior art & research gap

OPG/MAVE (Xia et al., 2002) học không gian giảm chiều từ gradient cục bộ: đây là nền tảng trực tiếp, không phải đóng góp mới của SRRG. RFM (Radhakrishnan et al., 2024) dùng AGOP lặp để học metric cho kernel. xRFM (ICLR 2026) kết hợp RFM và cây phân vùng để thích nghi cấu trúc cục bộ. Pautrel & Portier (ICML 2026) nghiên cứu tối ưu Riemannian cho SDR, liên hệ MAVE và OPG. Các baseline này phải được đối chiếu về target, estimator và computational budget.
Gap ứng viên: trong local-gradient estimation, outer product có sai lệch covariance; ridge còn đổi target theo Gram từng fold. Cross product bỏ covariance bias nếu hai sai số độc lập và cùng target. Câu hỏi còn mở: có thể dùng shared resolution để sửa khác biệt target đủ tốt mà không làm mất signal, và có thể chọn giữa cross và pooled covariance correction một cách đáng tin cậy không?
Cảnh báo novelty: tích chéo độc lập là kỹ thuật thống kê chuẩn (U-statistics, cross-validation, signal covariance estimation); ridge, OPG và metric KRR cũng đã có. Không claim mỗi kỹ thuật là phát minh. Kiểm tra từ khóa “cross-fitted gradient outer product”, “bias-corrected OPG”, “errors-in-variables SDR”, “crossvalidated covariance”, “active subspaces gradient noise”, “crossnobis”, “regularized sufficient dimension reduction”. So full text, proof, appendix và code; ghi DOI/link, phiên bản, công thức và khác biệt. Khảo sát hiện tại dựa trên nguồn truy cập công khai, chưa đủ để chứng nhận novelty toàn diện.
Các hướng độc lập dự phòng: moment-balanced minimax prediction, residual interaction certificates, spectral residual learning. Chỉ chuyển sang nếu cơ chế SRRG thất bại; không triển khai đồng thời cả backlog.

## 03 / Mathematical specification

Cho D={(x_i,y_i)}, x ∈ R^d, y=f(x)+ε, E[ε|X]=0. Mục tiêu G*=E[∇f(x)∇f(x)^T]. Nếu f(x)=h(U^T x), rank(U)=r và E[∇h∇h^T] positive definite thì range(G*)=range(U). Đây là hệ quả đại số, không cần giả định universal generalization.
Tại anchor a, chọn các nhóm train độc lập R=2, k láng giềng mỗi nhóm bằng khoảng cách standardized Euclidean. Trọng số w_i=exp(-||x_i-a||²/(2h²)), h là median distance trong nhóm, floor 1e-8; normalize tổng w=1. Center X và y theo weighted mean. Gram G_r=X_c^T W X_c; q_r=X_c^T W y_c; slope b_r=G_r^{-1}q_r. Không invert trực tiếp: dùng eigendecomposition/Cholesky solve float64. Nếu Gram singular hoặc cond>1e8, reject anchor (không lặng lẽ thêm ridge khác target); nếu >50% reject, fallback isotropic. Với d lớn chỉ thử PCA rank-32 nếu B3 được kích hoạt.
Định nghĩa H_a = [I + τ/R Σ_r G_r^{-1}]^{-1}. Dùng τ=.03 trong standardized units. Aligned slope z_r=H_a b_r. Unaligned ridge slope t_r=(G_r+τI)^{-1}q_r. Raw matched OPG = R^{-1} Σ z_r z_r^T. Cross C_a = [R(R-1)]^{-1} Σ_{r≠s} z_r z_s^T. Average C=mean_a C_a trên anchor hợp lệ. Pooled slope b_p=(ΣG_r)^{-1}Σq_r (equal normalized fold weight); pooled HC3 covariance V_p dùng sandwich trên stacked design với đúng weights, intercept và leverage; D_a=H_a(b_p b_p^T−V_p)H_a. Oracle dùng true noise variance, chỉ synthetic.
Nếu A2 chọn cross-only: z_r=t_r, bỏ H, ghi rõ target khác giữa folds; không áp dụng theorem shared H. Nếu A2 chọn SRRG: giữ H. Không tự động dùng mixture hay recursion: chỉ backlog. Đối chứng raw aligned, raw ridge và pooled HC3 phải chung anchor/fold/label budget.
PSD projection: eig(C)=Q diag(λ)Q^T; C_+=Q diag(max(λ,0))Q^T. Metric M=(1−η)I+η d C_+/tr(C_+), η=.75 nếu không fallback; trace floor 1e-12. Null guard: tính S=max(λ_max(C),0); so với 95% empirical permutation null (19 permutations, reject if observed larger than all 19; p=(1+#≥)/(20)). Recompute label-dependent components; anchors and X-only preprocessing fixed. Nếu fail, M=I. Calibration này exact dưới label exchangeability và pipeline cố định; không exact dưới heteroskedasticity/group noise hoặc tuning ngoài permutation, nên chỉ dùng như conservative heuristic ở đó. Group-aware permutation khi exchangeability hợp lệ.
KRR: K_ij=exp(−(x_i−x_j)^T M (x_i−x_j)/(2ℓ²)); ℓ median training pair distance trong metric (tối đa 2048 deterministic pairs), alpha regularizer: solve (K+nαI)c=y_centered. Prediction fhat(x)=y_mean+k(x,X)c. Fit trên toàn bộ training labels sau metric; test không được dùng vào metric, preprocess hoặc tune. α∈{.001,.1}, chọn validation theo plan. Regression chỉ dùng RMSE chính; MAE và R² phụ.

## 04 / Theory, proof obligations & limits

Proposition 1 (conditional expectation). Giả sử anchor và designs fixed, f affine trên neighborhoods, errors centered, independent giữa folds; G full rank. E[b_r|X]=g, E[z_r|X]=H_a g. Vì independence, E[C_a|X]=(H_a g)(H_a g)^T. Raw aligned OPG có bias +R^{-1}Σ H_a Cov(b_r|X) H_a. Proof: expand z=Hg+e, terms linear vanish, cross E[e_r e_s^T]=0. Không áp dụng sau PSD clipping, selection hay outcome-dependent neighborhoods.
Proposition 2 (oracle bound, Gaussian case). Với fixed design, iid Gaussian noise known σ², pooled ordinary least squares là sufficient statistic cho common slope (intercept xử lý đúng). Conditional expectation của cross estimator theo pooled sufficient statistic bằng H(b_p b_p^T−Cov(b_p))H trong mô hình full rank, matched weights phù hợp likelihood. Rao–Blackwell giảm expected squared Frobenius risk. Proof: conditional Gaussian mean/covariance hoặc uniqueness của unbiased estimator trong Gaussian location family. Không mở rộng sang unknown heteroskedastic noise. Weighted pooled ridge không mặc nhiên là sufficient.
Proposition 3 (curvature remainder). Nếu gradient Lipschitz L, remainder |r_i|≤L||x_i−a||²/2. Slope bias δ_r=G_r^{-1} X_c^T W r; ||Hδ_r||≤||HG_r^{-1}X_c^T W^{1/2}||·||W^{1/2}r||. Cross expectation có terms Hg·δ^T, δ·Hg^T, δδ^T; alignment không triệt curvature bias. Không có guarantee uniform nếu h lớn hoặc Gram ill-conditioned.
Subspace error: nếu true G* có gap Δ>0, Davis–Kahan cho sinΘ bound theo ||C−G*||op/Δ trong điều kiện perturbation nhỏ. Decompose bias do H (target shift), curvature, sampling; anchors reuse observations nên không giả định iid anchor errors. Chưa chứng minh finite-sample rate; đề xuất dùng independent datasets/seed và group-aware analysis. H thay đổi theo anchor, có thể xoay hoặc giảm signal; luôn đo true G*, không chỉ target H g. Counterexample: H projects out signal direction; estimator không thể khôi phục hướng đó dù unbiased với filtered target.
No-free-lunch: thuật toán cần inductive bias smooth latent low-rank và coverage đủ. Không kỳ vọng thắng tree trên discontinuous/axis-aligned functions. Nếu cross covariance nonzero do shared noise, E[C_a] có thêm symmetric covariance; phải group split. Học geometry không tự động suy ra causality hoặc OOD generalization.

## 05 / Implementation contract

Python 3.11+, NumPy, SciPy, scikit-learn, optional catboost/xRFM; pin versions sau adapter validation. CPU float64 mặc định; GPU không bắt buộc. Không commit data/credentials. Cấu trúc: src/srrg/{geometry.py,local.py,kernel.py,guard.py,estimator.py}; src/baselines/; experiments/{runner.py,generators.py,metrics.py}; tests/; configs/; results/<job>/<run_id>/.
API: SRRGRegressor(config).fit(X,y,groups=None); predict(X); geometry_ (d×d), metric_, diagnostics_ gồm reject_count, eigenvalues, rank, guard_p, chosen_variant, wall_time. fit phải deterministic với seed. Preprocessor fit train only: numeric median imputation, standardize std floor; constant columns removed, restore mapping. Không categorical trong core. Group splitting nếu groups có. Split 50/50 labels bằng RNG; anchors chọn tối đa 48 từ X train bằng deterministic uniform sampling, không dùng y; anchor có thể thuộc fold vì conditioning on X, không dùng label trong selection.
Pseudocode:
fit(train): fit scaler; split folds; select X-only anchors
  for anchor: choose neighbors per fold; center weighted X/y
    solve slopes and Gram; reject singular anchor
    H = solve(I + τ mean(inv(G_r)), I)
    accumulate cross or selected comparator; retain diagnostics
  if invalid coverage: M=I
  else: permutation guard; PSD; normalize trace; build M
  fit KRR on complete train using M; store fitted transforms
predict(test): transform using train scaler; compute kernel; return yhat
Complexity: brute-force neighborhoods O(A n d), local Gram O(A R k d²), solves O(A R d³), kernel construction O(n² d) with transformed coordinates, dense KRR O(n³) time/O(n²) memory. At n>3000 use fixed rank-512 Nyström for all matched KRR methods, landmarks chosen train-only. A=48, k=min(n_fold,max(64,3d)); fail if k<d+2. For Nyström solve ridge in feature space via eigenvalue floor 1e-10; same landmarks for matched methods.
Unit tests: symmetry, PSD, rank, no-label anchor selection, fold disjointness, scaling, permutation determinism, no test fit, exact affine identity, rank deficiency fallback, NaN/constant columns, predictions equal isotropic when eta=0, finite outputs. Persist seed, git SHA, split hash, environment, config, data provenance, timing, all metrics and errors.

## 06 / Pilot thực tế và diễn giải

Script pilot.py đã chạy 4 chế độ × 100 seeds; mỗi seed gồm 48 anchor độc lập với g trong 2 chiều đầu của d=12, n=32 mỗi replicate, τ=.03. X Gaussian với nuisance scale .15 (anisotropic) hoặc 1 (isotropic); noise σ=0/1/2. Đây là thiết kế fixed-X affine cục bộ với neighborhoods độc lập giả lập, thuận lợi hơn dữ liệu thực; không có heldout prediction. Target chính là average (H_a g_a)(H_a g_a)^T. Subspace error = ||P_hat−P_target||F/2. Bảng dưới là mean qua 100 seeds, không phải median hay paired CI. File JSON chứa mean và SD cho cả relative matrix error. Chưa lưu per-seed outputs nên A1 cần tái lập để tính paired CI. Không diễn giải oracle như baseline thực tế có thể truy cập noise thật.

| method | noiseless | isotropic | anisotropic | high_noise |
|---|---|---|---|---|
| raw_split | 0.0134 | 0.0814 | 0.9933 | 0.9989 |
| ridge_split | 0.0041 | 0.0778 | 0.2112 | 0.8126 |
| cross_unaligned | 0.0041 | 0.0782 | 0.1642 | 0.3632 |
| shared_raw | 0.0000 | 0.0793 | 0.2123 | 0.8054 |
| shared_cross | 0.0000 | 0.0796 | 0.1674 | 0.3740 |
| shared_pooled | 0.0000 | 0.0668 | 0.1610 | 0.4353 |
| shared_oracle_debias | 0.0000 | 0.0668 | 0.1471 | 0.3006 |

## 07 / Selective experimental protocol

Nguyên tắc của người dùng: không spam experiments, không dense parameter grids. Mỗi job trả lời một câu hỏi khoa học có quyết định downstream. Tối đa 6 cấu hình candidate/method trong development; không Cartesian product. Default trước, thay một yếu tố: eta=0 hoặc .75; tau=.03 hoặc .3 nếu alignment còn sống; alpha=.001 hoặc .1. Bắt đầu (.03,.75,.001); chạy (.03,.75,.1), (.03,0,.001); chỉ thử (.3,.75,.001) nếu A2 giữ H; tối đa 2 config bổ sung khi có lý do được ghi trước. Không refine quanh winner nếu chênh <2% validation RMSE. Locked stage một pipeline/method. Các baseline khác dùng default + tối đa 5 config định trước, không ép cùng hyperparameter semantics.
Generators: S1 linear f=U[:,0]^T x, Gaussian X, σ=.5. S2 smooth low-rank f=sin(z1)+.5 z2², rotated random orthonormal U, nuisance high-variance noise (cov X eigenvalues signal=1, nuisance=.15²), heteroskedastic σ=.5+.5|z1|. S3 same f, nuisance variances anisotropic và group designs rotated 45°, noise σ=1 independent; labels split group-balanced, metric learned train-only. S4 negative control f=sign(x1)+sign(x2)+.5 x3, isotropic σ=.5. n_train=512,n_val=256,n_test=2048,d=16; U drawn per seed fixed for splits. Standardize on train; true subspace mapped to standardized coordinates. For oscillatory test replace sin(z1) with sin(5z1); group-correlated noise add shared N(0,1) per group. A4 seeds 100..109; B1 seeds 10000..10059; C1 synthetic seeds 20000..20029. A2 seeds 200..229; A3 seeds 300..329, null 300..399. Seed scopes recorded.
Metrics: paired per-seed matrix error, projector error, RMSE ratio, timing, memory. Compare on same split and preprocessing, report failure/OOM. Bootstrap resample tasks for real benchmark (10,000 resamples; no treating folds as independent datasets); paired seeds for synthetic. Report effect sizes and 95% CI; no multiple-testing fishing: primary tests A2 alignment and cross; C1 primary matched-baseline ratio. Other tests exploratory. Gates are engineering thresholds set before new results, not statistical proofs.
CPU budget core 50h estimate; optional B3 +3h. Each job writes gate.json {job_id,status:PASS/FAIL/SKIP,selected_variant,metrics,evidence_paths,reason}; runner launches ready dependencies, no barrier. Failure blocks dependent chain; A2 cross-only can pass with alignment flag=false. A3 and A5 start independently of each other after their listed dependencies. One corrective rerun only for implementation failure or null guard; new research hypothesis requires new version of registry. Do not rescue negative results with more tuning.

## 08 / Job registry & execution gates

Core: A1,A2,A3,A4,A5 → B1,B2 → C1,C2. B3 optional only when profiling warrants. Each job below includes a single decision; all dependencies are AND. A1 and A5 start immediately; A2/A3 start on A1 completion; B1 starts as soon as A2/A3 pass, in parallel with A4. B2 starts once A4/A5 pass; B3 can run independently once A4 passes and trigger is met. C1 starts on B1/B2 pass. C2 audits final claims. No entire-wave barrier. If A2 cross fails, no A4/B1; continue only negative result documentation, not full benchmark.

### A1 — Cơ chế có đúng về toán học và tái lập được không?
- wave: 1
- deps: []
- hyp: H01–H04
- design: Chạy pilot.py đúng 4 chế độ × 100 seeds đã có; unit test WLS, H, cross, oracle; thêm HC3 trên cùng dữ liệu. Không chạy lại pilot nếu hash và môi trường khớp; chỉ tái lập một lần độc lập.
- grid: d=12, n=32 mỗi fold, tau=.03 cố định; không tuning.
- gate: Sai số identity <1e-9; tái lập số liệu; kiểm chứng oracle không thua về MSE ma trận trong mô hình Gaussian đúng. Nếu sai, sửa trước mọi job phụ thuộc.
- hours: 2
- output: a1.json

### A2 — Căn chỉnh H có giá trị riêng hay chỉ là shrinkage?
- wave: 1
- deps: ['A1']
- hyp: H05–H07
- design: 4 chế độ: balanced isotropic; anisotropic; fold covariance xoay 45°; fold covariance xoay 90°. Mỗi chế độ 30 seed mới. So raw ridge, unaligned cross, aligned cross, pooled same H, HC3, oracle. Đo cả target H g và target g thật.
- grid: d=12, n=32/fold, noise=1; scale=.15 cho 3 chế độ cuối; tau=.03; không quét góc.
- gate: H: giảm ≥10% median relative matrix error vs unaligned cross trên cả hai chế độ xoay, không tăng true-projector error >2 điểm %. Cross: giảm ≥15% error vs matched raw trong ≥2/3 chế độ anisotropic và có lợi vs HC3 ít nhất một chế độ. Không đạt H thì bỏ H; không đạt Cross thì dừng hướng SRRG, chỉ giữ pooled baseline.
- hours: 3
- output: a2.json

### A3 — Có tín hiệu giả dưới null hoặc lỗi do curvature không?
- wave: 1
- deps: ['A1']
- hyp: H09–H11,H15
- design: Null, smooth sin, oscillatory sin, group-shared errors. 30 seeds/mỗi regime; null dùng 100 seeds để ước lượng activation. Group noise là negative control. Chỉ kiểm tra hai mức curvature, không sweep.
- grid: n=512,d=16,k=max(64,3d); k2=min(2k,n_fold) chỉ nếu curvature rõ. 19 permutations cho null calibration, 99 chỉ khi confirm.
- gate: Null fallback ≥90/100; không tuyên bố unbiased nếu group dependence hoặc curvature. Nếu không đạt, sửa guard đúng một vòng rồi dừng.
- hours: 3
- output: a3.json

### A4 — Lợi ích cơ chế có chuyển sang dự đoán ngoài mẫu?
- wave: 1
- deps: ['A2', 'A3']
- hyp: H13
- design: 4 generators S1–S4, 10 seeds mỗi generator; train/val/test độc lập. Candidate thắng A2, raw local OPG KRR, isotropic KRR, pooled HC3 KRR; CatBoost và ridge là contextual baselines. Chọn candidate bằng validation, không theo test.
- grid: tau={.03,.3} chỉ nếu giữ H; metric mix eta={0,.75}; KRR alpha={1e-3,1e-1}; bandwidth=median. Tối đa 6 cấu hình theo successive one-factor, không Cartesian.
- gate: ≥5% median RMSE gain vs strongest matched geometry baseline ở S2/S3 gộp; không tăng >2% median ở S1/S4; report mọi seed. Không đạt thì dừng confirm dự đoán.
- hours: 6
- output: a4.json

### A5 — Benchmark có công bằng và đủ khả năng tái lập?
- wave: 1
- deps: []
- hyp: H14
- design: Pin TabArena regression manifest; lọc n_train≤10000, numeric d_eff≤64; sort OpenML task ID, lấy 3 dev và tối đa 10 locked tasks còn lại, tối thiểu 5 locked nếu muốn inference. Nếu thiếu, bổ sung OpenML CTR23 bằng quy tắc tương tự trước khi xem điểm. Baseline adapters và hash splits.
- grid: Không train benchmark ở job này. Mỗi dataset dùng 1 repeat official 3 folds; nếu không có thì 3-fold seeded split.
- gate: Manifest bất biến, không leakage, baseline có phiên bản; nếu thiếu tasks thì hạ claim xuống exploratory, không chọn dataset theo score.
- hours: 2
- output: manifest.json

### B1 — Lợi ích thống kê có lặp lại trên seed mới?
- wave: 2
- deps: ['A2', 'A3']
- hyp: H05–H07,H15
- design: Chỉ candidate thắng A2 và tối đa 3 đối chứng gần nhất (unaligned, raw/HC3, oracle). Lặp đúng 2 regime mục tiêu + 1 negative control, 60 seeds mới/regime; không tuning.
- grid: Freeze A2; seed 10000..10059; không thử biến thể mới.
- gate: Paired 95% CI của improvement >0 ở ít nhất 1 regime preregistered, true target không suy giảm đáng kể; nếu không đạt không claim cơ chế mới.
- hours: 4
- output: b1.json

### B2 — Phương pháp có hữu ích trên dữ liệu thật?
- wave: 2
- deps: ['A4', 'A5']
- hyp: H14
- design: 3 dev tasks × 3 folds; candidate, matched raw/HC3, isotropic KRR, CatBoost, xRFM, MAVE/OPG nếu khả thi; thêm foundation model pinned nếu license/phần cứng phù hợp. Tất cả methods chung split. Chỉ chọn 1 final config trên dev.
- grid: Tối đa 6 validation configs/method, hoặc default công bố + 2 alternatives nếu phù hợp. Equal trial budget; báo time riêng.
- gate: Median normalized RMSE gain ≥3% vs strongest matched geometry baseline, không thua CatBoost/xRFM quá 10% median. Không đạt: dừng locked run; báo kết quả âm.
- hours: 10
- output: b2.json

### B3 — Có thể giảm chi phí mà vẫn giữ lợi ích?
- wave: 2
- deps: ['A4']
- hyp: H16
- design: Chỉ nếu profiler cho thấy geometry chiếm >50% wall time hoặc vượt 4GB ở d=128. So full vs rank-32 design-only PCA trên 2 synthetic regimes, n=1024, d=128 và 256, 5 seeds.
- grid: Rank=32 cố định; không thử 8/16/64 cùng lúc. Không đạt thì giữ full trong phạm vi nhỏ.
- gate: ≥2x speed, RMSE không tăng >2%, không mất signal subspace rõ. Optional; không chặn B2.
- hours: 3
- output: b3.json
- optional: True

### C1 — Claim có đứng vững trên benchmark khóa?
- wave: 3
- deps: ['B1', 'B2']
- hyp: H13,H14
- design: Freeze model, preprocessing, configs; chạy locked real tasks manifest A5, 3 folds/task. Candidate + strongest matched baseline + CatBoost + xRFM + isotropic KRR; thêm foundation baseline nếu khả thi. Chạy S2/S3 locked 30 seeds mỗi regime. Không sửa sau test.
- grid: Một cấu hình/method đã khóa; không retune qua test; per-fold inner fit theo protocol.
- gate: Dataset-level paired bootstrap 95% CI của log RMSE ratio vs matched baseline <0; report wins/ties/losses, CI vs mọi baseline; nếu số task ít thì exploratory. Không claim universal SOTA.
- hours: 16
- output: c1.json

### C2 — Novelty và kết quả có chịu được phản biện?
- wave: 3
- deps: ['C1']
- hyp: H01–H16
- design: Đọc full texts gần nhất; independent rerun 2 tasks chọn trước theo ID; kiểm tra toán, leakage, seed, thời gian, negative cases. Evidence ledger và draft paper.
- grid: Không thêm sweep. Nếu lỗi nghiêm trọng, invalidates affected jobs, ghi revision trước khi rerun.
- gate: Claim gắn với evidence; nếu equivalent prior art hoặc không có lợi thế thì không submit như thuật toán mới.
- hours: 4
- output: claim_ledger.md

## 09 / Research ideas backlog

32 distinct research directions were considered. This is an idea inventory, NOT a job queue. Core mechanisms I01–I03, I08, I25 (guard aspect only), I27–I28 are covered only insofar as registry specifies; no implicit jobs. All others parked. Selection: SRRG has high mechanistic testability but uncertain novelty; cross-only has low novelty but mandatory baseline; feasible pooled correction is a strong alternative. Moment-balanced prediction (I29), residual certificates (I30), conditional residual operator (I31), spectral residual (I32) are independent directions but likely overlap prior art. No artificial numeric novelty scores without evidence. Reopen at most one backlog item only after a specific failure motivates it and a new preregistered job replaces rather than adds to current plan.

- I01 Shared-resolution cross geometry: Align independent local slopes to identical linear resolution before cross products. Test: Unequal Gram matrices; conditional bias and recovery.
- I02 Unaligned cross AGOP: Replace squares by cross-fold products without alignment. Test: Mandatory simplest comparator; if it wins, remove alignment.
- I03 Noise-subtracted pooled OPG: Subtract analytic covariance from pooled slope outer product. Test: Known noise oracle and feasible HC3 variants.
- I04 Adaptive estimator arbitration: Mix cross and covariance-debiased pooled operators using inner validation. Test: Homoskedastic vs heteroskedastic crossover.
- I05 Common estimable intersection: Restrict slopes to a subspace supported by every fold. Test: Near-singular designs and coverage loss.
- I06 Anchor-local confidence: Estimate anchor reliability using design-only condition and curvature proxy. Test: Match effective rank and anchor budget.
- I07 Cross-replica U-statistic: Average all distinct replicate pairs, R=2,3,4. Test: Replication vs smaller fold sizes.
- I08 Directional uncertainty shrinkage: Shrink eigenmodes using heldout directional evidence. Test: Null directions; independent calibration.
- I09 Curvature-aware alignment: Use local quadratic derivatives with matched resolution. Test: Taylor bias vs variance on oscillatory f.
- I10 Multiscale derivative agreement: Compute slope evidence at several radii; select scale via validation. Test: Signal changes with bandwidth.
- I11 Group-aware replication: Split by subject/time/group not rows. Test: Correlated errors and leakage.
- I12 Heteroskedastic GLS: Use pilot variance weights on independent data. Test: Compare HC3, oracle and cross estimator.
- I13 Robust slopes: Huber local regression as sensitivity branch. Test: Loss of exact linear-estimator identity; outlier tests.
- I14 Random projection support: Use label-independent random/PCA basis for d large. Test: Signal lost by compression; compare projection oracle.
- I15 Feature-block SRRG: Estimate geometry in predefined disjoint blocks, then test cross-block terms. Test: Scaling vs missed interactions.
- I16 Sparse operator shrinkage: Soft-threshold symmetric off-diagonals before PSD projection. Test: Sparse vs rotated latent directions.
- I17 Local metric routing: Learn independent geometry per honest feature partition. Test: Compare xRFM and global SRRG.
- I18 Recursive metric update: Recompute neighborhoods with learned metric using honest outer training. Test: Noise amplification vs convergence.
- I19 Independent RFM gradients: Compute cross products of gradients from separately fitted KRRs. Test: Does gain come from gradient estimator or replication?
- I20 Orthogonal contrast witness: Local differences cancel intercept; residualize against lower-order basis. Test: Pairwise differences do not add independent observations.
- I21 Noise injection calibration: Known synthetic perturbations calibrate sensitivity on training folds. Test: Real noise unknown; compare without injection.
- I22 Missingness-aware neighborhoods: Use distance with observed feature masks and mask indicators. Test: MNAR not identified; test MCAR/MAR only first.
- I23 Categorical contrast geometry: Use one-hot block contrasts and group-normalized metric. Test: Unseen category fallback; avoid arbitrary ordinal codes.
- I24 Multioutput operator: Average normalized task-wise cross operators. Test: Task conflicts and scale imbalance.
- I25 Binary probability geometry: Estimate gradients of conditional mean of Bernoulli labels. Test: Compare logloss/Brier and probability clipping.
- I26 Distribution-shift witness: Compare source group geometries and test stable subspaces. Test: Predictive stability not causal identification.
- I27 Low-rank kernel learner: Use SRRG metric with RBF/KRR or Nyström approximation. Test: Equal kernel and tuning budget.
- I28 Selective fallback: If spectrum lacks reproducibility, return isotropic KRR. Test: Null and full-rank cases; no test-label gating.
- I29 Moment-balanced prediction: Minimax linear weights balancing basis mismatch and variance. Test: Independent alternative; known optimal recovery literature.
- I30 Interaction-nullspace certificates: Test candidate interactions against additive span via honest residuals. Test: Independent alternative; compare functional ANOVA/orthogonal ML.
- I31 Conditional residual operator: Learn direction-dependent residual cross-covariance after cross-fit base predictor. Test: Independent alternative; compare boosting/R-learning.
- I32 Spectral graph residual loss: Learn model via selected Laplacian spectral modes of residual. Test: Independent alternative; equivalent to generalized weighted least squares in linear case.
## 10 / Hypotheses ledger

20 hypotheses were identified; only H01–H07, H09–H11, H13–H16 are active as specified by registry. H08,H12,H17–H20 are parked. Original broad hypotheses below are exploratory formulations; operative thresholds in the selective registry supersede older thresholds. Do not launch experiments merely because a hypothesis is listed.

- H01 Conditional alignment: On local affine data and fixed X, each aligned replicate estimates H g in expectation. Test: Analytic identity; numerical error <1e-9.
- H02 Noise bias: Raw aligned OPG contains average slope covariance. Test: Monte Carlo bias tracks covariance; failure invalidates implementation.
- H03 Cross unbiasedness: Independent centered errors remove additive covariance bias before PSD. Test: MC signed bias within 3 standard errors in preselected entries.
- H04 Oracle ceiling: Under Gaussian homoskedastic affine model pooled oracle is Rao-Blackwell improvement. Test: Cross cannot be uniformly better in matrix squared risk.
- H05 Alignment value: Unequal local designs create directional distortion reduced by shared H. Test: At least 10% relative matrix error improvement vs unaligned in targeted unequal-design suite; inspect true g target too.
- H06 Anisotropic noise benefit: Replicated geometry improves recovery over matched raw OPG under directional noise. Test: At least 15% relative median projector-error reduction across ≥3 of 4 preregistered regimes.
- H07 Feasible covariance: Pooled HC3 correction can close cross advantage in simple noise. Test: If HC3 dominates, pivot estimator; do not claim cross benefit.
- H08 Adaptive choice: Validation mixture improves robustness to unknown noise law. Test: Noninferiority within 2% of best fixed method on development tasks; locked confirmatory gains.
- H09 No signal: PSD truncation alone creates spurious positive spectrum under null. Test: Null simulations quantify false activation; target fallback ≥90%.
- H10 Nonlinearity: Curvature creates distinct local pseudo-targets even after alignment. Test: Bandwidth sweep confirms failure when remainder dominates.
- H11 Sample complexity: Higher effective rank and weaker eigengap degrade recovery. Test: Plot error vs n, d and gap; no universal rate claim.
- H12 Replicate count: R=2 or 3 outperforms more partitions at fixed total labels in sparse data. Test: Same n and anchor budget; select by validation.
- H13 Prediction transfer: Better subspace recovery reduces heldout RMSE in multi-index synthetic tasks. Test: ≥5% median improvement vs same KRR raw OPG in target regime; check correlation.
- H14 Real datasets: SRRG improves small-data regression on locked datasets. Test: Paired dataset CI for normalized RMSE ratio vs strongest feasible same-family baseline below 1; compare all strong baselines.
- H15 Robustness: Cross remains useful under independent heteroskedastic errors. Test: Compare HC3, oracle and group-correlated negative control.
- H16 Scalability: Low-rank/block variants preserve most gain with reduced cost. Test: Within 2% RMSE of full method, ≥2x speed at d>=128 if full feasible.
- H17 Local geometry: Honest local metrics help regime-switching multi-index f. Test: Compare global SRRG, local raw OPG, xRFM.
- H18 Recursion: Repeated geometry learning may improve recovery but risks reinforcing noise. Test: Stop at 1/2/3 rounds; track validation, null spectrum.
- H19 Classification: Bernoulli conditional mean gradients can recover predictive directions. Test: Only after regression gate; compare logloss and Brier.
- H20 Distribution shift: Stable replicated geometry may improve covariate shift when conditional mean unchanged. Test: Separate overlap and non-overlap; no causal claim.
## 11 / References & handoff

[1] Xia, Tong, Li & Zhu (2002), An adaptive estimation of dimension reduction space. JRSS B 64, 363–410. https://academic.oup.com/jrsssb/article-abstract/64/3/363/7098518
[2] Radhakrishnan et al., Mechanism of feature learning in deep fully connected networks and kernel machines that recursively learn features. https://arxiv.org/abs/2212.13881
[3] xRFM: Accurate, scalable, and interpretable feature learning models for tabular data, ICLR 2026. https://arxiv.org/abs/2508.10053 ; https://github.com/dmbeaglehole/xRFM
[4] Pautrel & Portier, Riemannian stochastic optimization for sufficient dimension reduction, ICML 2026. https://proceedings.mlr.press/v306/pautrel26a.html
[5] Erickson et al., TabArena: A Living Benchmark for Machine Learning on Tabular Data, NeurIPS 2025. https://arxiv.org/abs/2506.16791 ; https://github.com/autogluon/tabarena
[6] TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models. https://arxiv.org/abs/2511.08667 . Verify current accessible checkpoint at execution; not necessarily latest.
[7] Davis & Kahan (1970), The rotation of eigenvectors by a perturbation. SIAM J. Numerical Analysis 7(1), 1–46. Standard perturbation result; exact assumptions must be checked in theory audit.
Handoff: implement A1/A5 first; use registry as source of truth. Do not claim research completed just because PDF exists. A1 reproduction and source audit before downstream claims. Keep negative findings, log reason for every skipped job. At C2 produce reproducibility bundle, claim ledger, draft paper only if evidence supports. No guaranteed acceptance or universal superiority. If novelty fails, stop SRRG paper claim and produce a targeted pivot plan rather than executing backlog wholesale.

