# Machine Learning Research Master Plan V3.0 — GCMR

Generated 2026-12-11. Research proposal; not a publication claim.

## 01 / Research brief

GCMR — Graph-Constrained Moment Repair. Hướng nghiên cứu thứ ba, độc lập SRRG và CISIR. Phạm vi: binary probabilistic classification, unsupervised domain adaptation theo batch, đặc biệt coupling shift. Mục tiêu: cải thiện Brier risk so với một mô hình nguồn cố định, dưới các moment nhãn có thể chuyển giao; không khẳng định vượt mọi baseline hay mọi loại shift.

REPOSITORY AUDIT. GitHub lhaochen118-ship-it/ML; main commit 623241ff8e558a017bfc4336c097a94d9bffa9bb; cây chỉ có README.md (# ML---Theory, 13 bytes). Audit main, không khẳng định audit mọi branch. Không sửa remote. Đề xuất branch research/gcmr-v3 từ commit đó; không import SRRG/CISIR.

Kết quả đã có: pilot CPU 4 regimes × 12 seeds × 5 methods = 240 evaluations, không sweep; graph_check xác nhận 2 trường hợp exact support. 8 jobs cốt lõi, 36 CPU-hours ước tính nếu tất cả chạy; chưa đo thời gian cho các job này. Không GPU bắt buộc.

Quyết định nghiên cứu: GO có điều kiện cho screening, chưa GO paper. Source anchor bảo toàn IID, valid coupling shift Brier giảm 13.43%, nhưng Naive Bayes thắng raw Brier khi shift. Label flip gây hại 5/12 lần. Phép chiếu lồi, moment constraints và cycle rank đều có prior art; đóng góp tiềm năng là graph-aware, budgeted witness selection với simultaneous certificates và empirical failure boundaries, chưa được xác minh novelty.

Status legend: VERIFIED = kết quả code hoặc chứng minh trong phạm vi giả định; PROPOSED = thiết kế chưa chạy; HYPOTHESIS = có thể bị bác bỏ; NO-GO = dừng nếu không đạt gate.

## 02 / Prior art & candidate selection

R1 Krijthe & Loog, Projected estimators for robust semi-supervised classification (2017), https://doi.org/10.1007/s10994-017-5626-8 — đã kiểm tra các phần introduction/theory/transduction. Projection không suy giảm quadratic loss đã tồn tại; GCMR không được claim theorem đó mới. Khác biệt ứng viên: transported label moments và support graph dưới domain shift.

R2 Farnia & Tse, A Minimax Approach to Supervised Learning (NeurIPS 2016), https://arxiv.org/abs/1606.02206 — minimax generalized entropy với empirical feature marginal. Max-Brier-entropy là baseline bắt buộc, không phải innovation.

R3 Gong et al., Domain Adaptation with Conditional Transferable Components (ICML 2016), https://pmc.ncbi.nlm.nih.gov/articles/PMC5321138/ — đã kiểm tra phần conditional invariance và trường hợp vi phạm. CIC khai thác invariant class-conditionals và target prior. GCMR giả định joint moments có budget thay vì full conditional feature joint.

R4 Partial identification in statistical matching, https://pmc.ncbi.nlm.nih.gov/articles/PMC5423529/; Gao et al., Bridging Multiple Worlds (AISTATS 2025), https://proceedings.mlr.press/v258/gao25b.html — coupling/partial identification đã tồn tại; không claim flow polytope mới.

R5 LLP-DC, https://arxiv.org/abs/2603.21153; LLP via Belief Propagation, https://proceedings.iclr.cc/paper_files/paper/2024/hash/5a5ef25bfe9ad4f3081dfefe6c092a9c-Abstract-Conference.html; Rethinking LLP via Moment Matching, https://arxiv.org/abs/2610.21262 — rất gần về bag proportions, pseudo-label constraints. Cần đọc toàn văn, đối chiếu exact objective, overlap constraints, cost flow, certificates; mới xác minh abstract/metadata ở lượt này.

Sàng lọc 5 ứng viên: (A) robust covariance fusion: prior art dày, loại; (B) max entropy coupling: baseline R2, loại; (C) source-anchor projection: R1 gần, dùng làm component; (D) graph-constrained moment repair + budget selection: chọn có điều kiện; (E) label acquisition theo graph cuts: backlog vì thay đổi setting. Không đánh đồng đổi tên với novelty. K0 là gate trước mở rộng.

## 03 / Problem formulation

Cho source train Dtr, source calibration Ds độc lập, target batch Xt chưa có nhãn với nt mẫu IID trong môi trường đích. Mô hình b(x) thuộc [0,1] học trên Dtr. Hai partition h1,h2 (ví dụ bin của hai score views) được học hoặc cố định chỉ từ Dtr; mỗi nhóm indicator g thuộc [0,1]. Cấm chọn nhóm bằng nhãn calibration/target sau khi khóa, trừ khi có correction hợp lệ.

Assumption A: với mỗi moment g và lớp c∈{0,1}, |E_t[1{Y=c}g(X)] − E_s[1{Y=c}g(X)]| ≤ d_gc, budget drift định trước. Pilot d=0, source/target class prior cố định. Đây là giả định joint label-group moment, mạnh hơn chỉ giữ P(group|Y) khi prior đổi. Không thể xác nhận toàn bộ A từ Xt.

Đặt μhat_gc = mean_Ds 1{Y=c}g(X). Với M moments trong toàn bộ family, chọn δ=.05; e_s = sqrt(log(4M/δ)/(2ns)), e_t tương tự. Radius r_gc=d_gc+e_s+e_t. Hoeffding + union bound trên 2M biến cho P(all sample moment differences within r) ≥1−δ. Partition family cố định có điều kiện trên Dtr; dùng M toàn family kể cả khi chọn subset sau khi thấy Xt. Không gọi budget học từ source environments là guarantee cho domain mới.

C = {z∈[0,1]^nt : |mean g_i z_i−μhat_g1|≤r_g1, |mean g_i(1−z_i)−μhat_g0|≤r_g0 ∀g}. Tập lồi đóng; có thể rỗng khi dữ liệu/assumption không tương thích. Khi rỗng, trả baseline và cảnh báo. Feasibility không chứng minh assumption đúng.

Mục tiêu transductive: cải thiện realized Brier loss trên batch đã quan sát, không tự động đảm bảo population risk, accuracy, AUROC, log loss hay batch khác. Khi có cluster/time dependence, Hoeffding IID không áp dụng; cần block-specific concentration hoặc bỏ claim confidence.

## 04 / Mathematical core & certificates

Projection p*=argmin_{p∈C} ||p−b||²/nt. Do C convex và closed, (b−p*)·(y−p*)≤0 với mọi y∈C. Khai triển ||b−y||²−||p*−y||²=||b−p*||²+2(b−p*)·(p*−y) ≥ ||b−p*||². Chia nt: certified gain ≥ distance² nếu y∈C.

Mạnh hơn: p* tối ưu min_p max_{y∈C} [R(p,y)−R(b,y)]. Lower bound: adversary y=p* cho mọi p, chênh lệch ≥−||p*−b||²/nt; projection đạt đúng giá trị đó. Vì C gồm nhãn mềm, certificate conservative với nhãn nhị phân. Đây là hệ quả projection, không phải novelty claim.

Numerical certificate cho candidate p bất kỳ: L(p)=min_{z∈C} [mean(b²−p²)+2 mean z(p−b)]. LP. Nếu L>1e−8 (prototype) và solver status valid, accept; nếu không, giữ b. Production dùng dual-feasible lower bound có tolerance bảo thủ; LP primal optimum approximation không tự động là lower bound. Ghi residual, primal/dual gap, tolerance; nếu không xác minh được, fallback. Pilot dùng HiGHS primal objective, verified empirical, chưa rigorous numerical certificate.

Impossibility: nếu y có thể là mọi vector nhãn nhị phân và b∈[0,1]^n, không có p≠b đảm bảo non-degradation trên tất cả y (chọn mỗi y_i làm chênh lệch lớn nhất; hoặc phân phối Bernoulli có mean b). Nếu b∈C, projection trả b. C càng rộng thì certified gain càng nhỏ; all-moments hợp lệ luôn có distance tới b không nhỏ hơn subset.

Với 2 partition, nhóm theo cell e=(a,b), w_e=count_e/nt và q_e=positive mass. 0≤q_e≤w_e. Row/col moments cho A q; negative moments dùng A(w−q). Nếu baseline constant trong cell, QP ∑_e (q_e−w_e b_e)²/w_e; p_e=q_e/w_e; LP certificate ∑ w_e(b_e²−p_e²)+min_q 2∑q_e(p_e−b_e). Không average baseline biến thiên trong cell một cách tùy ý; dùng sample-level QP hoặc water-filling theo cell.

## 05 / Support graph & proposed innovation

Xây graph bipartite: vertices là bins của hai views; edge e tồn tại nếu w_e>0. A unsigned vertex-edge incidence; đổi dấu một partition thành signed incidence B. Với exact margins, Bq=m. Với k connected components trên V active vertices, rank(B)=V−k, nullity=E−V+k. Proof: mỗi component có một row dependence; spanning tree có V_c−1 columns independent bằng leaf elimination. Forest ⇒ unique edge masses khi feasible. Cycle ⇒ nullspace, nhưng chỉ có nhiều nghiệm khi capacity cho phép perturbation; không khẳng định mọi cyclic graph đều ambiguous.

Bridge theorem: edge bridge e tách graph thành cut S, q_e=±sum_{v∈S}m_v từ flow conservation. Nếu moment tolerance |m_v−mhat_v|≤r_v, width của q_e ≤2 min(sum_{v∈S}r_v, sum_{v∉S}r_v) và ≤w_e; với complement cần component balance/consistent signed bounds. General edge sharp interval [min q_e,max q_e] qua 2 LP. Width statistic W=sum_e (upper_e−lower_e)∈[0,1]. Đây là graph/flow facts; novel chỉ nếu cơ chế lựa chọn witness tạo giá trị ML độc lập.

PROPOSED GCMR-G: học tối đa 4 cặp partition từ source train (hai disjoint views; 2 hoặc 4 quantile bins; no target label). Pre-register family và M. Ngân sách một pair (8 vertex groups tối đa); ưu tiên pair có W thấp nhất, tie-break bằng certificate gain, rồi thứ tự cố định. So sánh fixed pair, random pair với seed khóa, max-certificate-only, và all-moments ceiling. Nếu graph-aware không thêm lợi ích, không gán novelty cho graph. Chỉ dùng exact LP width cho screening nhỏ; bridge/cycle surrogate là hướng scaling sau gate.

Không tối ưu đồng thời 4 hyperparameters. δ=.05 cố định; d=0 cho valid shift, một budget domain-informed duy nhất cho natural shift. Candidate partitions là 4 scientific witnesses tối đa, không phải hàng trăm grid combinations. Mọi selection dùng Xt và b, không dùng y_t; simultaneous guarantee áp dụng family đã khóa.

VERIFIED graph_check.py: tree 5 edges rank 5, nullity 0, max mass width 0; cycle 6 edges rank 5, nullity 1, mỗi mass width 1/6. Đây là deterministic sanity check, chưa xác nhận GCMR-G hiệu quả.

## 06 / Implementation contract

API: fit_source(Xtr,ytr) -> anchor, frozen_partitions; calibrate(Xs,ys) -> moments, confidence spec; repair(Xt,b,moments,partitions) -> p, certificate, feasible flag, width stats, diagnostics. evaluate(p,yt) là module riêng; không import trong fit/repair. Pipeline train/calibrate/adapt/evaluate. Store hash split và partition; empty cell dropped; unseen categories mapped frozen OTHER; zero mass no division.

Pseudocode: (1) fit b và partition family on Dtr; (2) estimate positive & negative joint moments on Ds, simultaneous bands; (3) assign Xt to groups; build A,w, bounds; (4) solve feasibility LP; if infeasible return b; (5) compute W for candidate pair; choose pair per locked rule; (6) solve convex QP; (7) compute conservative dual certificate; accept iff positive; else baseline; (8) log all diagnostics. No target labels until evaluate.

Software layout: src/gcmr/{moments.py,graph.py,projection.py,certificate.py,selection.py,api.py}; experiments/{synthetic.py,controlled.py,natural.py,locked.py}; tests/{test_projection.py,test_graph.py,test_no_leakage.py}; configs/{frozen.json}; artifacts/{job_id,seed}/ metrics.json, predictions.npz, solver.json, stdout.log. Keep exact commands and git SHA.

Scaling: building sample-level sparse A costs O(nM) worst case, two partitions O(n); cell graph O(E+V) storage and bridge DFS; E≤min(n,K1K2). QP sparse convex, complexity solver-dependent; generic dense QP not claimed linear. Cell LP W costs up to 2E solves; K2 measures overhead. Sample-level p within cell: fixed q requires p_i=clip(b_i+λ_e,0,1) with λ_e found by monotone bisection; minimize separable convex costs over q via flow-compatible solver only after validation. Compare LP/QP versus sample-level reference.

Tests: independent split assertion, deterministic replay, graph rank, infeasible LP, negative certificate fallback, b in C fixed point, cell aggregation equality for constant b, degenerate label-flip impossibility, solver status, bounds positivity, dual gap. Pin environment versions; run python pilot.py and python graph_check.py.

## 07 / Pilot: reproducible evidence

Data generator: 4×4 discrete views, binary balanced Y. Positive class row/column marginal [.10,.15,.25,.50], negative reversed. Class conditional joint = 0.15 independent product + 0.85 random transportation coupling with exact marginals. Source & target couplings independently drawn except IID. Mild shift mixes 10% flipped target label law; label-flip swaps classes. 12 seeds 3400–3411, independent multinomial counts ntrain=ncal=ntarget=12000. Source anchor Laplace-smoothed cell posterior. Confidence M=16, δ=.05, r≈0.03453 (actual metadata CSV). No hyperparameter sweep.

Five methods: source, Naive Bayes, one-view projection, max-Brier-entropy projection of .5, GCMR all two-view moments. Pilot tests GCMR core only, not graph-aware candidate selection. All evaluate realized Brier; same target draws paired. Source data and calibration are independent.

| Method | IID | Coupling | Mild | Label flip |
|---|---|---|---|---|
| Source | 0.08252 | 0.20503 | 0.24263 | 0.58067 |
| Naive Bayes | 0.15014 | 0.14555 | 0.19082 | 0.58973 |
| Max Brier entropy | 0.16067 | 0.15447 | 0.18400 | 0.44183 |
| One-view | 0.08252 | 0.18997 | 0.22449 | 0.56926 |
| GCMR | 0.08252 | 0.17751 | 0.21789 | 0.57446 |

Valid coupling shift: mean gain .027528 (13.43% relative), mean certificate .009578, changed 11/12, all 12 feasible, zero degradation; one-view gain .015069. IID: 12/12 unchanged; source outperforms NB and max entropy. Mild shift: realized labels feasible 12/12 despite assumption violation (bands wide); no guarantee implied beyond empirical feasibility. Label flip: 0/12 feasible, 5/12 degraded, yet all solver feasible; crucial failure mode. NB and entropy better under valid shift. One-view solver/fallback failure in one coupling and one flip run. No target-label leakage in fitting; inspect pilot.py.

Graph-check 2 deterministic instances passed. Synthetic only; no empirical validation of actual real-world moment stability. Need locked strong baseline comparison and graph-only ablation before publication.

## 08 / Hypothesis ledger

H01 | Projection certificate và minimax regret identity đúng khi nhãn thuộc C. | K1/K7 | proved; check numerical

H02 | Confidence bands phủ realized moments đồng thời khi A đúng. | K3 | proved under IID; test finite sample

H03 | Forest exact margins nhận diện toàn bộ edge masses; bridge identified. | K1/K2 | proved; sanity check passed

H04 | Cycle interior cho ambiguity; cut bounds mô tả độ nhạy. | K1/K2 | proved under stated conditions

H05 | Graph budget selection giảm width so với fixed/random pairs. | K2/K4 | unverified

H06 | Graph-aware selection tạo lợi ích ngoài max-certificate-only. | K2/K4 | unverified; decisive novelty gate

H07 | Bridge surrogate xấp xỉ LP width hữu ích khi graph lớn. | K2/K7 | unverified; backlog unless needed

H08 | Valid coupling shift cho positive Brier gain với useful certificate. | K3/K4/K6 | pilot supported; not real-data validated

H09 | IID không suy giảm, phần lớn b nằm trong C. | K3 | pilot supported; conditional only

H10 | Label flip có thể không phát hiện từ unlabeled X. | K3/K5 | pilot supported; impossibility

H11 | Budget drift rộng giảm gain, sai budget có thể gây harm. | K3/K5 | monotonicity proved; empirical boundary pending

H12 | Graph-budgeted transferred moments không tương đương LLP/safe SSL. | K0/K7 | unverified

H13 | Controlled real-world shift hỗ trợ gain trên nhiều anchors. | K4/K6 | unverified

H14 | Natural shift có source-supported budget hữu ích. | K5/K6 | unverified; conditional scope

H15 | Đóng góp graph selection đủ sâu cho publication-level method. | K0/K7 | unverified; no-go if equivalence

## 09 / Research ideas 01–15

I01 | Bridge witnesses — Giảm uncertainty bằng cut sum; test exact LP equality. | H03 | core

I02 | Cycle ambiguity — Đo width theo cycle rank; capacity binding là phản chứng. | H04 | core

I03 | Budgeted pair selection — Chọn min width rồi certificate; compare random/fixed. | H05 | core

I04 | Certificate-only selection — Tách lợi ích của graph khỏi projection distance. | H06 | core

I05 | All-moments ceiling — Xác minh subset không thể vượt full hợp lệ về certificate. | H06 | core

I06 | Source-only partitions — Kiểm tra group stability khi bins được khóa. | H12 | core

I07 | Two-level binning — 2 vs 4 bins, trade-off signal và confidence. | H05 | core

I08 | Negative moments — Thêm class-0 constraints; ablation với positives-only nếu cần. | H02 | backlog

I09 | Prior-only repair — Chứng minh gain không chỉ do global prior. | H08 | core

I10 | Single-view repair — Đối chứng giá trị của joint graph. | H06 | core

I11 | Max entropy comparator — Phân biệt objective absolute risk vs regret. | H12 | core

I12 | Naive Bayes comparator — Đánh giá conditional independence baseline. | H08 | core

I13 | Small sample limits — n=1000 vs 12000, xem confidence conservatism. | H02 | core

I14 | Label flip — Counterexample invisible violation. | H10 | core

I15 | Budget misspecification — So sánh declared và actual shift; không tuning target. | H11 | core

## 10 / Research ideas 16–30

I16 | Source environment audit — Kiểm tra stability trên source domains held-out. | H14 | core

I17 | Controlled real-data transport — Giữ moments, đổi coupling trên dữ liệu thật. | H13 | core

I18 | Locked natural shift — Định budget trước khi reveal label. | H14 | core

I19 | Dual certificate — Xác minh LP dual lower bound bảo thủ. | H01 | core

I20 | Sparse solver — So sánh exact reference với graph implementation. | H07 | backlog

I21 | Bridge surrogate — Giảm số LP width; không claim exact ngoài bridge. | H07 | backlog

I22 | Cycle basis solver — Tối ưu trên nullspace exact, điều kiện box constraints. | H07 | backlog

I23 | Empirical Bernstein — Band hẹp hơn cho rare group, derive simultaneous validity. | H02 | backlog

I24 | Multiclass extension — Simplex + multiclass moments; complexity và guarantee. | H15 | backlog

I25 | Prior shift extension — Estimate prior bằng identifiable class conditional mixture. | H11 | backlog

I26 | Adaptive label acquisition — Chọn target labels có expected cut information cao. | H15 | backlog

I27 | Group-dependent budgets — Domain expert bounds theo từng witness, robustness trade-off. | H11 | backlog

I28 | Temporal batches — Block concentration hoặc confidence sequence; không giả IID. | H14 | backlog

I29 | Smooth deployment — Distill batch repair; kiểm tra out-of-batch risk riêng. | H15 | backlog

I30 | Bregman extension — Proof cho log loss clipping và KL orientation; không reuse Brier guarantee. | H15 | backlog

## 11 / Experiment jobs 0–3

K0 · Đợt 1 · 2 CPU-h · Dependencies: none
Question: GCMR có trùng prior art? Có benchmark đủ điều kiện?
Design: Đọc toàn văn Krijthe & Loog, Farnia & Tse, LLP-DC, CIC, LLP moment matching; lập bảng tương đương; tìm benchmark có group ổn định. Khóa dữ liệu, splits, code commit.
Gate: Bằng chứng rõ về khoảng trống graph-budgeted transported moments; ít nhất một benchmark có metadata nguồn/đích. Nếu tương đương hoàn toàn, dừng claim thuật toán và pivot.
Outputs: prior_art_matrix.md, benchmark_manifest.json

K1 · Đợt 1 · 2 CPU-h · Dependencies: none
Question: Các chứng nhận, graph rank và pilot có tái lập chính xác?
Design: Chạy pilot.py, graph_check.py; kiểm thử LP dual, zero support, bất khả thi, nghiệm biên, kiểm tra 100 bài toán nhỏ ngẫu nhiên (unit tests, không tuning).
Gate: Không vi phạm chứng nhận khi nhãn khả thi (sai số 1e-7); rank/bridge đúng; replay sai số 1e-5; xác nhận solver hoặc fallback.
Outputs: unit_tests.json, replay.csv

K2 · Đợt 1 · 4 CPU-h · Dependencies: K1
Question: Đồ thị có tạo ra lợi ích riêng dưới cùng ngân sách moment?
Design: 3 cấu trúc support: tree, one-cycle, dense. 4 partition pairs cố định từ source train; chọn 1 pair theo mass-width rồi certificate, so với pair cố định, random đã khóa, max-certificate-only và all-moments (ceiling). 8 seeds, cùng family-wise confidence bands.
Gate: Tree/cycle lý thuyết đúng; graph-aware selection cải thiện median certificate ít nhất 0.005 hoặc giảm ≥20% ambiguity width cùng certificate so với fixed/random; không thua max-certificate-only trên cả hai tiêu chí. Nếu không, bỏ graph selection, đánh giá lại novelty.
Outputs: graph_budget_results.csv, witness_ablation.json

K3 · Đợt 1 · 5 CPU-h · Dependencies: K0, K1
Question: Chứng nhận hữu ích khi mẫu ít và baseline mạnh? Vi phạm assumption gây hại bao nhiêu?
Design: 2 mức n=1000,12000; 3 chế độ IID, valid coupling shift, violation không nhận diện được; 12 seeds; source smoothed joint, NB, source CatBoost, prior-only repair, one-view, Brier max-entropy và reference projection. CatBoost dùng mặc định + một cấu hình regularized nếu đã đăng ký.
Gate: Trong valid shift: median certificate ≥0.002 ở ít nhất một mức n; không vi phạm khi nhãn khả thi; IID median degradation ≤0.001. Báo cáo invalid shift riêng; không hứa phát hiện label flip. Nếu không hữu ích, dừng mở rộng.
Outputs: finite_sample.csv, assumption_failure.csv

## 12 / Experiment jobs 4–7

K4 · Đợt 2 · 7 CPU-h · Dependencies: K2, K3
Question: Kết quả có chuyển sang dữ liệu thật với coupling shift kiểm soát được?
Design: Hai dữ liệu UCI Adult và Bank Marketing; chỉ dùng nhãn đích khi tạo benchmark/evaluate. Tạo shift bằng tái lấy mẫu cell theo nhãn bằng flow giữ nguyên marginal mass của hai partition scores; nguồn/đích tách người. 3 môi trường khóa, 5 seeds, cùng baseline, không tuning đích.
Gate: Cùng source anchor: Brier giảm ≥2% tương đối ở ít nhất 2/3 môi trường valid trên mỗi dataset hoặc certificate hữu ích với CI paired >0; không degradation có điều kiện. Nếu không, dừng claim hiệu quả thực tế.
Outputs: controlled_real.csv, shift_integrity.json

K5 · Đợt 2 · 6 CPU-h · Dependencies: K0, K2, K3
Question: Giả định chuyển giao có hợp lý ở shift tự nhiên?
Design: Một benchmark tự nhiên: WILDS CivilComments (nhóm metadata, text scores từ hai encoder cố định) hoặc dữ liệu sensor có domain/time và hai views; chọn trong K0, không chọn theo target performance. Dùng source domains để định budget drift; target labels chỉ dùng sau khóa. 3 split/môi trường, 5 seeds.
Gate: Nếu moment drift vượt budget, ghi invalid và không claim guarantee. Chỉ giữ benchmark nếu audit nguồn hỗ trợ giả định và có cải thiện có điều kiện; nếu không, giới hạn claim sang controlled shift.
Outputs: natural_shift_audit.csv, locked_protocol.md

K6 · Đợt 3 · 6 CPU-h · Dependencies: K4
Question: Kết quả có lặp lại trên seed/dataset khóa không?
Design: Một dataset độc lập chọn trong K0 (UCI Default of Credit Card Clients; kiểm tra cell mass trước khi khóa). 10 seeds khóa mới; thêm locked replay trên hai datasets. Paired bootstrap theo seed/môi trường, 95% CI; không mở lại tuning.
Gate: Giữ claim chỉ khi paired CI dương cho improvement chính và không certificate violation khi khả thi; báo cáo rõ risk trên invalid shift. Không ép K5 pass để giữ kết quả controlled.
Outputs: locked_results.csv, confidence_intervals.json

K7 · Đợt 3 · 4 CPU-h · Dependencies: K0, K2, K3
Question: Có đóng góp lý thuyết/novelty độc lập hay chỉ là ứng dụng projection?
Design: Chứng minh cut uncertainty, impossibility và certificate dưới selection; đối chiếu exact equivalence với LLP, safe SSL và DRO; thử counterexample all-moments dominates subset. Tổng hợp báo cáo cuối sau K4/K5/K6 ở trạng thái terminal (pass/fail/skip).
Gate: Reviewer-grade contribution matrix; nếu graph-budgeted rule không khác prior art hoặc không tạo lợi ích riêng, no-go paper method, báo cáo negative/discovery. Không claim acceptance.
Outputs: theory_notes.md, final_claim_ledger.md

## 13 / Execution, budget & decision rules

K0 và K1 chạy ngay song song. K2 bắt đầu sau K1 PASS; K3 bắt đầu sau K0+K1 PASS. K4 và K5 chạy ngay sau K2+K3 PASS (K5 cũng cần K0). K6 bắt đầu sau K4 PASS, không đợi K5. K7 theory bắt đầu sau K0+K2+K3 PASS, final synthesis chờ K4/K5/K6 terminal. Khi dependency fail, đánh dấu BLOCKED, xuất negative decision note; không chạy job phụ thuộc để cứu kết quả.

8 jobs cốt lõi, tổng tối đa dự kiến 36 CPU-hours (không phải measured time; chỉ là ngân sách lập kế hoạch). K1 và K0 là correctness/novelty, không phải sweep. Mỗi job trả lời một câu hỏi. Pilot 240 evaluations chỉ vì 4 scenarios × 12 paired seeds × 5 comparators, không tuning. Unit tests không tính như benchmark experiments.

Anti-spam: default trước; tối đa 4 configs/method/development dataset, không Cartesian; chỉ mở thêm một giá trị cách xa nếu có scientific hypothesis và gate evidence. Seeds là replication, không tuning. Không thay threshold sau khi xem test. Không tự chạy 30 ideas; backlog chỉ mở khi có hypothesis mới và phê duyệt phạm vi. Không rerun nhiều lần để cherry-pick.

Evaluation: realized Brier, paired gain, certificate, width W, change/feasible/fallback rates, degradation fraction, runtime/memory. Target labels chỉ reveal sau khóa fit; paired bootstrap theo seed hoặc environment, không coi từng row IID nếu batch dependent. Report effect size và 95% CI, mọi results incl negative. Accuracy/AUROC secondary, không guarantee.

Claim decision: nếu K0/K7 thấy equivalent prior art hoặc K2 thất bại, no-go thuật toán graph-aware; giữ reproducible negative finding. Nếu K3 fail, dừng K4–K6. Nếu K5 fail, controlled shift claim only. Nếu K6 fail, không viết generalization claim. Không tuyên bố hội nghị sẽ accept. Chỉ chọn publication claim sau đủ bằng chứng.

## 14 / Coding Agent handoff

Bắt đầu từ README_START_HERE.md. Đọc RESEARCH_MASTER_PLAN.md và PDF, EXPERIMENT_REGISTRY.json, EXPERIMENT_DEPENDENCY_GRAPH.json, pilot.py, graph_check.py và raw CSV/JSON. Kiểm tra SHA256SUMS. Cài numpy, scipy, pandas theo requirements; chạy hai scripts với OPENBLAS_NUM_THREADS=1. Tạo branch riêng research/gcmr-v3 từ main audit commit; không chạm branch SRRG hoặc CISIR.

Giữ modules train/calibrate/adapt/evaluate độc lập. Tất cả jobs phải có manifest: id, status, seed, git SHA, data checksum, config checksum, exact command, output path, wall time, CPU-hours, git diff, gate outcome. K0 phải lưu link và claim-level prior art comparison. K1 phải tái lập raw summary trước khi thay phương pháp.

Agent không được xem labels đích để chọn moment, partition, budget, model, hyperparameters, solver threshold hoặc checkpoint. Audit labels sau freeze chỉ dùng evaluate. Nếu dataset tự nhiên không đáp ứng assumptions, báo cáo invalid shift thay vì điều chỉnh budget theo target labels. Định nghĩa guarantee rõ phạm vi transductive.

Final deliverables: code tested; job logs; locked result tables; proofs with assumptions; positive/negative ledger; novelty verdict; next-action plan. Nếu thiếu nguồn dữ liệu hoặc prior art không truy cập được, ghi blocker và dừng claim tương ứng. Không tạo số liệu hoặc chạy hàng loạt thí nghiệm ngoài registry.

Independent execution: GCMR không phụ thuộc kết quả SRRG/CISIR. Ba hướng có thể chạy song song; không merge code hay metrics giữa branches. Khi kết thúc, tổng hợp so sánh theo research value, không so raw Brier với metric của hai hướng khác.
