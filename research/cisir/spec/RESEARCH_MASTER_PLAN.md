# CISIR | Research Master Plan
V2.0 • 11/12/2026 • Research direction 02
## Executive decision
CISIR (Context-Indexed Sparse Interaction Routing) là ứng viên thuật toán supervised regression nhằm phát hiện tương tác bị triệt tiêu khi tổng hợp context, đồng thời chọn hệ biểu diễn thưa riêng cho từng tương tác. Khác hoàn toàn SRRG: không gradient, không toán tử shared resolution, không dựa vào kết quả của nhánh 01. Phạm vi đầu tiên: tabular regression, context quan sát được khi train và inference, không tuyên bố học mọi dạng dữ liệu.
## Bằng chứng hiện có
Pilot CPU thực tế: 5 chế độ × 12 seeds × 4 phương pháp = 240 lượt fit. Trong chế độ mixed, excess MSE trung bình 0.0106 (adaptive) so với 0.0198 (Walsh) và 0.0229 (local). Trong shared, pooled tốt hơn; trong localized, adaptive bằng local. Null vẫn có false selections. Đây là bằng chứng cơ chế trên dữ liệu sinh theo giả định, không phải benchmark thực tế, không phải chứng minh novelty.
## Scientific bet
Các tương tác khác nhau có thể có cấu trúc theo context khác nhau; chọn dictionary cho từng cặp có thể giảm prediction error và số hệ số khi so với một dictionary cố định, nhưng có chi phí multiple testing. Đóng góp tiềm năng phải là trade-off có thể định lượng giữa approximation, complexity và false discoveries, không phải chỉ dùng Walsh hay one-hot.
## Repository audit
https://github.com/lhaochen118-ship-it/ML — main, commit 623241ff8e558a017bfc4336c097a94d9bffa9bb. Tree không bị truncate, duy nhất README.md (nội dung # ML---Theory). Kiểm tra qua GitHub API trong phiên nghiên cứu. Không có mã nguồn để kế thừa tại commit này. Chưa sửa repo; Agent tạo branch research/cisir-v2 từ commit được xác nhận, không sửa branch SRRG.
## Decision status
GO cho screening có chọn lọc; chưa GO cho benchmark khóa. 9 jobs bắt buộc theo điều kiện + không thêm sweep. Đề xuất 30 ideas và 15 hypotheses là backlog, không phải 45 jobs. Không có bảo đảm accept hội nghị; chỉ giữ claim được hỗ trợ.

# 01 | Landscape và novelty audit
Prior art • những đường biên phải đối chiếu
## Research landscape
[1] Thanei, Meinshausen & Shah, xyz (JMLR 2018): chuyển tìm tương tác thành closest-pair search; baseline quan trọng nếu tuyên bố tốc độ. CISIR không tuyên bố subquadratic: bản đầu quét cặp chính xác.
[2] Bach, Hierarchical Kernel Learning: hierarchical kernel selection trên DAG và structured sparsity. Cần so với kernel interaction selection, không nhận công lao phát hiện sparsity hoặc hierarchy.
[3] Agrawal et al., Kernel Interaction Trick (ICML 2019), và [4] SKIM-FA (JMLR 2023): scalable interaction discovery, functional ANOVA, Bayesian/regularized selection. Đối chiếu các hạn chế hierarchy và biểu diễn context.
[5] Bài Interactions and computer experiments (xem DOI): context-specific interaction và local/global interaction. Hiện tượng sign reversal không phải discovery mới.
[6] Interaction screening for high-dimensional heterogeneous data via robust hybrid metrics: phát hiện interaction với dữ liệu heterogeneous. Cần kiểm tra score theo context có tương đương không.
[7] BOLT-SSI: discretization và screening hiệu quả; cần dùng làm mốc khi xem xét dữ liệu categorical hoặc tốc độ.
[8] TensorSketch (2013) và [9] cải tiến 2026: approximation polynomial features; chỉ liên quan backlog scalability, không phải core CISIR.
## Novelty falsification
Prototype về bản chất là lựa chọn mô hình thưa trên union of dictionaries với penalty theo cặp. Có thể tương đương structured best-subset selection / MDL / sparse varying-coefficient regression. Không tự động gọi đây là thuật toán nền tảng mới. Đọc full text, appendix, source code, lập bảng mapping objective/parameterization/search/penalty/guarantee. Nếu một prior art đã có cùng cơ chế và theorem, dừng claim novelty; chỉ pivot nếu tìm được giả thuyết khác biệt có thể bác bỏ.
## Screening candidates (ordinal; judgement, không phải kết quả)
CISIR: ưu tiên vì có cơ chế rõ, pilot mixed tích cực. Sparse Walsh-only: baseline, quá gần polynomial regression. Context-tree interaction search: dễ hiểu nhưng gần model-based recursive partitioning. TensorSketch group search: rủi ro prior art cao, chưa có nhu cầu tốc độ. Conditional local nearest-neighbor: phạm vi rộng, khó cô lập cơ chế. Distributionally robust routing: câu hỏi khác, không chạy cùng project. Chọn CISIR; giữ các hướng khác ở backlog.
## Scope of review
Đã khảo sát các trang công bố/abstract và metadata liên quan; chưa tái lập prior art hoặc kiểm tra toàn văn toàn bộ công trình. Agent J0 bắt buộc hoàn tất kiểm tra các công trình gần nhất trước khi mở rộng. URLs ở trang cuối.

# 02 | First principles và formulation
Từ cancellation đến lựa chọn dictionary theo tương tác
## Formal model
D = {(x_t,c_t,y_t)}; x thuộc R^p; c thuộc {0,...,G−1}, context biết ở inference. Pilot: G=8, p=32, X_j độc lập Rademacher, C cân bằng độc lập X, noise Gaussian mean zero. f*(x,c)=sum_{i<j} x_i x_j a_ij(c). Với dữ liệu thực, thêm additive nuisance m(x,c); residualize trong J3, không áp dụng định lý độc lập một cách máy móc.
## Proposition 1 — cancellation & identifiability (population)
Với X độc lập, mean zero, variance one và độc lập C, E[Y X_i X_j | C=c] = a_ij(c) nếu noise có conditional mean zero và không có main terms gây nhiễu. Proof: tích của hai monomial cặp khác nhau chứa ít nhất một biến xuất hiện đúng một lần, kỳ vọng bằng 0; tích cùng cặp kỳ vọng bằng 1. Do đó pooled moment = E_C a_ij(C), có thể bằng 0 dù E_C a_ij(C)^2 > 0. Cặp có coefficient bằng 0 ở mọi context thì không identifiable như active. Không claim causal interaction.
## Dictionary families
Walsh H: G=2^q, H^T H/G=I; column 0 constant, các cột khác tương ứng parity contrast của bit context có nghĩa. Local L=√G I_G, cũng orthonormal dưới uniform context. Pooled là subset Walsh. Không có ngữ nghĩa bit thì không giả định Walsh ordering tối ưu. Context arbitrary: default chỉ constant+local hoặc basis có cấu trúc xác định trước (graph/wavelet, backlog).
## Proposition 2 — representation trade-off
Với basis B orthonormal theo P(C), a(c)=sum theta_k B_k(c), approximation risk của việc chỉ giữ K là sum_{k ngoài K} theta_k². Proof: Parseval. Hệ Walsh sparse cho sign-structured a, local sparse cho a chỉ active tại vài context; full bases span cùng không gian, không tăng expressivity. Trên độc lập X, prediction excess risk cộng theo các cặp. Có lợi chỉ khi sparse approximation đủ tốt và chi phí search không lấn át; không có universal winner.
## Unbalanced contexts
P(C=g)=pi_g; local phi_g=1[C=g]/sqrt(pi_g); weighted QR của H theo pi (train only, rank/support check). Nếu min cell <30 train samples, merge theo rule không dùng y hoặc fallback pooled; ghi lại vùng không supported. Weighted QR có thể phá tính sparsity, là hypothesis chứ chưa được chứng minh. Unknown context: chỉ dùng pooled component hoặc base predictor; report riêng.

# 03 | Algorithm specification
Prototype chính xác • công thức, pseudocode và complexity
## Screening
P=p(p−1)/2. r=y trong pilot (intercept fit sau); J3 dùng out-of-fold residual. M_ij,g=(1/n)sum_{t:c_t=g} r_t x_ti x_tj. For each pair và basis b, u_ij,b = M_ij B_b (row vector); u ước lượng moment. Score cho k thành phần lớn nhất: gain = sum top-k u² − 2 v [log P + log B + log binom(q_b,k) + k]. v = (MAD của pooled moments / 0.67448975)^2. q_b số basis functions, B số families. k=1..q_b là tối ưu support size bằng sort + cumulative sum, không phải grid hyperparameter. Pilot v chỉ là heuristic null moment variance, không phải ước lượng noise variance có bảo đảm.
## Select / fit / predict
1. Fit preprocessing trên train. Sinh context dictionaries cố định. Tính M theo group bằng X_g^T diag(r_g) X_g / n, bỏ diagonal; prototype dùng explicit pair design để đối chiếu.
2. Tính gain và best k cho từng (pair, family); chọn family có gain lớn nhất; rank pairs. Tie-break theo pair index và family name cố định. Pilot code giữ tối đa 4 pairs, gain >0; đó là cap pilot, không biết true support khi deploy.
3. J2 thay gain >0 bằng calibrated threshold; J3 giới hạn max terms 32 và max pairs 8 (fixed); so sánh budget tương đương. Chỉ train selection trên discovery split, fit coefficients trên train sau khi selection khóa; test không dùng để chọn.
4. Design z_t,ijk=x_ti x_tj B_b(c_t,k). Fit ridge w=(Z^T Z+lambda I)^−1 Z^T y; intercept không phạt, lambda=1 trong pilot theo unnormalized squared loss. J3 dùng standardized columns và lambda/n_train=0.01, cố định cho tất cả sparse methods; nếu cần tuning thì tối đa 2 values 0.001, 0.1 trên development, không cả hai trừ khi gate cho phép. Prediction = base(x,c)+sum w z; pilot chỉ intercept.
## Complexity
Exact M: O(n p²) time, O(G p²) memory nếu lưu hết; chunk pairs giảm memory O(G p b) cho block size b. Dictionary transform naive O(P G²), Walsh fast O(P G log G); sorting O(P G log G). Refit O(n T²+T³), inference O(T) với basis lookup. Không tuyên bố nhanh hơn BLAS exact scan. For p>2048 dừng và profile trước; không mặc định dùng sketch.
## Implementation invariants
No leakage; NaN/infinite check; handle zero variance columns; stable solves via Cholesky/SVD. Float64 screening reference, float32 tối ưu chỉ khi ranking đồng nhất. Dict serialization: context encoder, feature names, means/scales, basis matrices, pair indices, coefficient order, intercept, base estimator, seed, schema version. Unit tests brute force vs group GEMM, permutation equivariance except ties, reproducible predictions, unseen context fallback.

# 04 | Statistical theory và phản chứng
What is proved • what is only a hypothesis
## Proposition 3 — idealized finite-sample screen
Giả sử m independent samples, tất cả atom Z_l=x_i x_j B_b(c,k) thỏa |Y Z_l|≤M almost surely; fixed dictionary, L tổng số atom. Hoeffding + union bound: P(max_l |u_l−theta_l|>t)≤2L exp(−m t²/(2M²)). Chọn t=M sqrt(2 log(2L/delta)/m). Nếu tất cả true nonzero atom magnitude >2t thì threshold t separates zero/nonzero trên event này. Proof trực tiếp; không cần independence giữa atoms. Đây là bound cho raw moments trên ideal model, không phải guarantee cho adaptive penalty, correlated data, residualization, Gaussian unbounded noise hoặc selected basis. Local basis magnitude √G làm bound xấu đi khi nhiều context.
## Counterexamples
A: correlated predictors X2=X1, interaction X1X2 constant, pair identification impossible. B: rare context pi→0, không đủ observation, không thể learn a(c). C: arbitrary context relabeling làm Walsh sparse trở thành dense. D: dense coefficients ở cả hai dictionaries, adaptive selection chịu search penalty mà không có approximation gain. E: strong additive nuisance và covariate shift giữa groups tạo conditional moment không phải interaction. F: context unavailable at inference, deploy không hợp lệ. G: higher-order interactions không xuất hiện trong conditional pair moments nếu context không chứa đúng modifier.
## Calibration gate (planned, not pilot)
J2: split discovery/calibration trước selection, stratify context. Trên calibration, dùng conditional permutation within context khi exchangeability phù hợp (null độc lập X và Y given C), compute max pair-family-k score trên full search; 99 permutations fixed, threshold empirical 95th percentile theo order-statistic convention (p=(1+#T_perm≥T_obs)/100). Với additive nuisance/correlated data không exchangeable, không dùng permutation như formal FWER; cần sample-split confirmation, residual bootstrap/wild bootstrap với assumptions hoặc báo heuristic. Verify null FWER on independent simulated datasets; test max statistic gồm cả basis selection, không calibration chỉ cho pairs đã chọn. Discovery nominates, calibration checks; lock threshold before final test.
## Research target (conjecture)
Derive oracle-style bound risk ≤ C min_{S,b,K}[approximation error + sigma²/n × code complexity] plus selection penalty under restricted design/orthogonality. Không có proof hiện tại. Đối chiếu model selection theory để xác định phần nào mới; không gắn theorem generic với claim novelty. Nếu không có theorem mới, ưu tiên scientific discovery có thực nghiệm độc lập và limitations rõ.

# 05 | Pilot đã chạy
5 regimes • 12 seeds • 4 phương pháp • no sweep
## Protocol
N=1024 train, 2048 independent test; p=32, G=8 balanced; 3 true disjoint pairs fixed (0,1),(2,3),(4,5) với amplitudes 1,.8,.6; noise std=1. Shared: constant; switch: Walsh contrasts; localized: normalized one-hot; mixed: mỗi kiểu một pair; null: no signal. Seeds 0..11, paired across methods. Ridge penalty 1, max 4 pairs. No tuning. Metrics excess MSE wrt known clean signal, observed test MSE, pair recall, false pair count, selected term count. Code và full 240 fit records trong ZIP.
See pilot_results.json for complete numerical table.
## Reading results
Mixed: adaptive 0.0106 vs fixed best Walsh 0.0198, giảm khoảng 46%; terms 5.83 vs 16.17. Shared: pooled tốt nhất. Switch: adaptive chỉ nhỉnh hơn Walsh; localized: adaptive = local. Không chọn kết luận chỉ từ mixed vì generator cố ý dùng dictionaries thuận lợi. Null: adaptive có false pair trung bình 0.50 và % any false selection = 33.3%; chưa đạt tiêu chuẩn calibration. Localized adaptive trung bình 1 false pair. J2 phải xử lý trước expansion. Pilot không có strong baseline CatBoost, xyz, group lasso hay real-world datasets; không được tuyên bố SOTA.
## Reproduce
python pilot.py (numpy, scipy, threadpoolctl). pilot_results.json chứa cả runtime tham khảo của từng fit; không benchmark tốc độ vì design explicit, máy và overhead không chuẩn hóa. No GPU required. Không chạy thêm seed hay grid để săn kết quả thuận lợi; các job tiếp theo kiểm chứng hypothesis khác.

# 06 | Experimental design
Controlled regimes → development → locked confirmation
## Dataset protocol
Synthetic confirmation: p=64, n=512 và 2048 (hai mức xa nhau), G=8, 3 pair types với random pair locations và unseen seeds; context relabeling, correlated blocks (rho=.7), group imbalance (min pi=.03), noise null. Không full factorial: primary balanced mixed tại 2 n; mỗi stress chỉ một n=2048; additive control và dense control. Generator không được chỉ tạo Walsh/one-hot; thêm smooth context (sinusoid across ordered context) và arbitrary random coefficients. Distinct train/calibration/test; log generator seeds. Test 4096, report paired across 12 independent seeds; null 40 independent datasets fixed.
## Real-world candidate datasets (conditional on schema audit)
UCI Bike Sharing (hourly): context season × workingday or hour blocks fixed before y inspection, chronological split; remove casual/registered target leakage; target count. UCI Energy Efficiency: context orientation (observed, categorical, may be proxy), group by building configuration to prevent near-duplicates, heating load, exclude cooling load as alternate target if unavailable. OpenML / UCI Communities and Crime: context region/state only if accessible and valid, avoid leakage, sensitive group usage is descriptive not causal; fallback dataset if schema invalid. Prefer third dataset with meaningful categorical context verified and sufficient support (e.g. UCI Online News Popularity weekday/channel, chronological where available). Do not invent access/results. J0 lock 2 development datasets and ≥1 untouched dataset, choose before results. If no adequate context, no real-world claim.
## Baselines
Primary: same candidate atoms / same train data / fixed Walsh-only, local-only, pooled; group lasso across context coefficients; elastic net on union dictionaries (key equivalence control); adaptive global dictionary chosen validation (not per pair); additive-only ridge/GAM; CatBoost and HistGradientBoosting or XGBoost (same context observed); nearest relevant varying-coefficient model and interaction screening (xyz for binary screen if applicable, SKIM-FA if feasible). Oracle true pairs only diagnostic, not competitive. Match max terms and tuning budget; report both matched-budget and natural sparsity. If unavailable, explain and reduce claim, not substitute weak baseline silently.
## Metrics & uncertainty
Primary synthetic: excess MSE and pair F1; primary real: normalized RMSE vs strongest validation-selected baseline (MAE secondary). Paired seed bootstrap 95% CI; on datasets report per-dataset differences, no treating folds as independent datasets. Report worst context with support threshold, number terms, false selections, wall clock/peak RSS. Pre-register metrics, gates, seeds and held-out splits before execution. No data leakage, no test tuning.

# 07 | Job registry và gates
9 jobs có chọn lọc • không có hyperparameter sweep
## J0 | Novelty and benchmark audit — đợt 1
Dependencies: none. Inspect full papers and code for closest structured varying-coefficient / union-dictionary model; lock dataset manifests, splits, seeds and budget.
Gate: No exact prior equivalence without a distinct testable claim; at least 2 valid dev contexts + 1 held-out candidate for J6. If absent, synthetic-only scope.
Outputs: prior_art.md, datasets.json, preregistration.json • 2 CPU-h estimate.
## J1 | Correctness and replicate pilot — đợt 1
Dependencies: none. Run pilot once; unit tests explicit pair vs grouped GEMM, basis orthogonality and prediction serialization.
Gate: All correctness tests pass; pilot means within 1e-6 of recorded except runtime; inspect numerical deviations.
Outputs: unit_tests.xml, pilot_reproduced.json • 1 CPU-h estimate.
## J2 | Control false discoveries — đợt 1
Dependencies: J1. 40 null datasets, fixed 99 within-context permutations, one supported imbalance stress; compare calibrated and raw; assess power on 12 mixed datasets.
Gate: Null any false ≤4/40 (empirical only, report binomial CI); mixed recall ≥0.80, no more than 0.10 absolute loss vs raw. If fail, one predeclared repair via independent confirmation then rerun new seeds once.
Outputs: calibration.json, power.json • 5 CPU-h estimate.
## J3 | Mechanism against fair dictionary controls — đợt 1
Dependencies: J0, J1, J2. Balanced mixed at n=512,2048, plus shared/localized controls at n=2048; 12 seeds each, union elastic net/global selection/group lasso, matched term budget; nuisance residual branch only if justified.
Gate: At least 10% relative excess MSE improvement vs best fixed-basis control in mixed at one n and paired CI improvement >0; no >10% degradation in shared/localized relative to best comparator. Beat union-dictionary baseline or provide distinct verified complexity/interpretability advantage.
Outputs: mechanism.csv, model_card.md • 6 CPU-h estimate.
## J4 | Falsify with misspecification — đợt 2
Dependencies: J2, J3. One n=2048 each: correlated X, arbitrary context relabeling, imbalanced groups, smooth/dense coefficient control; 12 seeds each; no factorial.
Gate: Report valid scope; no unjustified false-positive explosion (>10 percentage points vs control) in claimed scope; fallback behaves safely. If gain only on generator-matched regime, narrow claim or stop.
Outputs: stress.csv, limitations.md • 6 CPU-h estimate.

# 08 | Parallel execution và ngân sách
Không đợi cả đợt • trigger theo dependencies
## J5 | Predictive value on development data — đợt 2
Dependencies: J0, J3. Two locked dev datasets, outer 3 group/time-aware folds when valid; fixed default or ≤2 separated settings; CatBoost, additive and union sparse baseline.
Gate: Meaningful improvement ≥3% normalized RMSE on at least one dataset vs strongest non-oracle, no >5% degradation on other; paired uncertainty and context support reported; no repeated tuning.
Outputs: development.csv, frozen_config.json • 10 CPU-h estimate.
## J6 | Confirm on untouched benchmark — đợt 3
Dependencies: J4, J5. One or more locked datasets, single frozen configuration; new synthetic seeds 100..111, no test-driven tuning.
Gate: Positive preregistered primary contrast with uncertainty; if fails, report negative result and do not expand claims.
Outputs: locked_results.csv, claim_matrix.md • 8 CPU-h estimate.
## J7 | Theory and prior equivalence check — đợt 3
Dependencies: J3, J4. Prove or refute oracle-style conjecture; examine equivalence with best subset/MDL/varying coefficients; complexity proof.
Gate: All claims supported or removed; no fake theorem. Distinct contribution required to pitch top-tier paper.
Outputs: proofs.md, counterexamples.md, reviewer_matrix.md • 2 CPU-h estimate.
## J8 | Scientific release and paper decision — đợt 3
Dependencies: J6, J7. Independent run manifest audit, compare preregistered gates, summarize positives/negatives; reviewer simulation.
Gate: GO paper only if distinct contribution + strong baselines + independent confirmation. Else stop or propose new pivot with evidence.
Outputs: final_report.md, reproduction.sh, paper_decision.json • 2 CPU-h estimate.
## Scheduling
J0 và J1 song song; J1→J2; J0+J1+J2→J3; J3 kích hoạt J4 và (nếu J0 pass) J5 ngay. J4+J5→J6; J3+J4→J7; J6+J7→J8. Các node failed chặn descendants; không bỏ gate. 42 CPU-h dự kiến (bao gồm planning/theory allowance, không phải đo thực tế), CPU đủ cho prototype; chỉ dùng GPU nếu baseline yêu cầu và có lợi thực tế. Không bắt buộc chạy hết 9 jobs. Hai nghiên cứu SRRG và CISIR chạy trên hai branch, không chia sẻ trạng thái gate; có thể chạy cùng lúc trên compute độc lập.
## Anti-spam contract
Default fixed. Chỉ 2 giá trị cách xa nếu có evidence tuning cần thiết; ≤4 configs/method/dev dataset tổng cộng, không Cartesian grid, không sweep G/p/n/seed đồng thời. Seeds dùng đo uncertainty, không chọn seed đẹp. Không mở thêm job khi gain validation <2% và không có scientific justification; ghi lại lý do. Một repair sau gate fail tối đa, không lặp để p-hack; dùng new seeds. Backlog không phải jobs.

# 09 | Hypothesis registry
15 falsifiable hypotheses • linked to selected jobs
## H1 | Conditional moments identify pairs in independent ideal model
Test: J1/J7. Falsifier: counterexample under assumptions.
## H2 | Sparse basis reduces approximation error at fixed terms
Test: J1/J7. Falsifier: Parseval check fails.
## H3 | Pilot reproducible
Test: J1. Falsifier: means differ >1e-6.
## H4 | Raw gain overselects on null
Test: J2. Falsifier: null any false near nominal.
## H5 | Max statistic reduces false selections
Test: J2. Falsifier: >4/40 any false.
## H6 | Calibration preserves mixed pair recovery
Test: J2. Falsifier: recall <.80 or loss >.10.
## H7 | Per-pair choice helps mixed structures
Test: J3. Falsifier: <10% gain vs fixed.
## H8 | Gain persists against union dictionary selection
Test: J3/J5. Falsifier: union baseline equal or better without cost tradeoff.
## H9 | No large loss in single-family regime
Test: J3. Falsifier: >10% excess MSE degradation.
## H10 | Arbitrary context relabeling threatens Walsh sparsity
Test: J4. Falsifier: no effect across stress.
## H11 | Correlation produces spurious moments
Test: J4. Falsifier: no change in false selections.
## H12 | Support-aware fallback reduces rare-context instability
Test: J4. Falsifier: worse risk or false selections.
## H13 | Predictive gain generalizes to real contexts
Test: J5/J6. Falsifier: locked performance no gain.
## H14 | Distinct contribution remains after prior audit
Test: J0/J7/J8. Falsifier: equivalent mechanism and no novel finding.
## H15 | Oracle-type trade-off can be formalized
Test: J7. Falsifier: counterexample or only generic existing bound.

# 10 | Research idea backlog
30 directions • không kích hoạt tự động
01. [Mechanism] Context reversal vs pooled cancellation.
02. [Mechanism] Shared/local/mixed coefficient support.
03. [Mechanism] Per-pair vs global dictionary.
04. [Mechanism] Exact union-dictionary equivalence control.
05. [Calibration] Max statistic on null.
06. [Calibration] Independent confirmation split.
07. [Calibration] Wild bootstrap under heteroskedasticity.
08. [Calibration] False discovery rate vs familywise risk.
09. [Theory] Population identifiability.
10. [Theory] Finite-sample moment threshold.
11. [Theory] Oracle model selection inequality.
12. [Theory] Lower bound for rare context.
13. [Theory] Context relabeling invariance counterexample.
14. [Robustness] Correlated features and aliasing.
15. [Robustness] Additive nuisance residualization.
16. [Robustness] Group imbalance and support-aware fallback.
17. [Robustness] Dense coefficient negative control.
18. [Robustness] Smooth coefficient misspecification.
19. [Representation] Weighted orthogonal context basis.
20. [Representation] Graph basis for known context topology.
21. [Representation] Wavelet basis for ordered contexts.
22. [Representation] Low-order contrast hierarchy.
23. [Representation] Unknown-context fallback.
24. [Extensions] Continuous context via fixed spline basis.
25. [Extensions] Classification using logistic residual and refit.
26. [Extensions] Higher-order interaction with support limits.
27. [Extensions] Multi-output group sparsity.
28. [Efficiency] Block GEMM memory profiling.
29. [Efficiency] Sparse screening via xyz when suitable.
30. [Efficiency] TensorSketch only if profiler bottleneck.
## Activation rule
Ideas 1–6, 9–11, 13–18 và 28 là câu hỏi đã được ánh xạ một phần vào J1–J7; không tách thành jobs nhỏ. Ideas 7–8, 12, 19–27, 29–30 chỉ kích hoạt khi một kết quả cụ thể chỉ ra vấn đề và có baseline/metric/falsifier mới. Không thực hiện toàn bộ backlog. Prioritize evidence gain, not number of experiments.

# 11 | Agent handoff và references
Files • reproducibility • no fabricated results
## Software architecture proposed (not yet implemented)
research/cisir/ with src/cisir/{context.py,moments.py,selection.py,calibration.py,model.py}; experiments/{synthetic.py,benchmark.py,runner.py}; tests/; configs/; results/{job_id}/{config_hash}/. sklearn-style fit(X,y,context), predict(X,context), get_interactions() returning pair/family/atoms/coefficients. CPU Python NumPy/SciPy/scikit-learn; optional CatBoost. Record package versions, git SHA, seed, wall time, peak RSS, data hash, split manifest, metric JSON and predictions. Never overwrite old runs. No writes to main without request.
## Agent start
Read README_START_HERE.md then this PDF, EXPERIMENT_REGISTRY.json and EXPERIMENT_DEPENDENCY_GRAPH.json. Reproduce pilot in J1; run J0 concurrently. Implement the proposed calibrated model only after J1. Every gate requires explicit PASS/FAIL + evidence file. Never use locked test results for model selection. If failed, record and halt descendants; only permitted repair per J2. No claims of publication or acceptance before independent results.
## References (verified public landing pages / metadata; full-text audit pending)
[1] Thanei, Meinshausen & Shah. The xyz algorithm for fast interaction search in high-dimensional data. JMLR 19 (2018). https://jmlr.csail.mit.edu/papers/v19/16-515.html
[2] Bach. High-Dimensional Non-Linear Variable Selection through Hierarchical Kernel Learning. https://arxiv.org/abs/0909.0844
[3] Agrawal et al. The Kernel Interaction Trick. ICML 2019. https://proceedings.mlr.press/v97/agrawal19a.html
[4] Agrawal & Broderick. The SKIM-FA Kernel. JMLR 2023. https://www.jmlr.org/papers/v24/21-1403.html
[5] Interactions and computer experiments. https://doi.org/10.1111/sjos.12560
[6] Interaction screening for high-dimensional heterogeneous data via robust hybrid metrics. https://doi.org/10.1002/sim.9204
[7] Zhou et al. BOLT-SSI. Statistica Sinica 33 (2023). https://www3.stat.sinica.edu.tw/sstest/j33n4/J33N403/J33N403.html
[8] Pham & Pagh. Fast and Scalable Polynomial Kernels via Explicit Feature Maps (2013). https://www.rasmuspagh.net/papers/tensorsketch.pdf
[9] Sharma et al. Improving TensorSketch Using Complex Random Variables. UAI 2026. https://proceedings.mlr.press/v337/sharma26b.html