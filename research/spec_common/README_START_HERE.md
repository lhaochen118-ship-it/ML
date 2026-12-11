# ML — Three Independent Research Directions

Repository: https://github.com/lhaochen118-ship-it/ML

Phiên bản điều phối: V3.1 Combined | 2026-12-11

Đọc file này, rồi đọc `PROMPT_FOR_ALL_AGENTS.md`, `MASTER_EXECUTION_PLAN.json` và README/registry từng hướng. Registry gốc vẫn quyết định mọi tiêu chí khoa học; master chỉ đổi cách nhóm đợt và điều phối. Các PDF gốc còn ghi 3 wave vì được giữ nguyên.

## Quy tắc điều phối
- Mỗi hướng có đúng 2 đợt điều phối. Đợt 1 = screening gốc; Đợt 2 = development + confirmation gốc. Không thay đổi gate, baseline, số seeds, budget hoặc tiêu chí khoa học gốc.
- Không có hàng rào đồng bộ toàn đợt: bất kỳ job nào có mọi dependencies PASS thì đủ điều kiện chạy ngay, kể cả khi các job khác của Đợt 1 chưa xong.
- Không chạy job khi dependency FAIL/BLOCKED; ghi negative results. Chỉ cho phép sửa hoặc pivot đã được registry gốc quy định; nếu pivot làm đổi giả thuyết, ghi phiên bản và kiểm chứng lại gate liên quan.
- Không spam experiments/hyperparameters. Không Cartesian grid, không tự động triển khai backlog. Giữ giới hạn cấu hình gốc của từng hướng; ưu tiên mặc định và giá trị thưa có động cơ khoa học.
- Không tune trên test khóa hay target labels. GCMR tuyệt đối không dùng target labels để chọn phương pháp/tham số. Giữ pilot gốc, chạy lại trong thư mục kết quả mới.
- Ba branch riêng; không có dependencies liên hướng. Không hợp nhất thuật toán hay ghi đè kết quả. Không thay đổi main.
- Trạng thái job: PENDING, RUNNING, PASS, FAIL, BLOCKED, SKIPPED. Lưu gate evidence, config, seed, commit, runtime, metrics và lý do quyết định. Nếu thiếu tài nguyên hoặc dữ liệu ghi BLOCKED, không giả kết quả.
- B3 chỉ chạy khi profiler xác nhận bottleneck. K7 có thể bắt đầu lý thuyết sớm nhưng chỉ tổng hợp cuối khi K4/K5/K6 đã terminal. Khi job bị chặn, vẫn lập báo cáo kết thúc âm riêng, không đánh dấu PASS giả.

## Kế hoạch từng hướng

### SRRG — `research/srrg-v1`
Học hình học tín hiệu từ các ước lượng độc lập.

Thư mục: `01_SRRG_V1.1/` — bắt đầu A1, A5.

**Đợt 1**

| Job | Giai đoạn | Mục tiêu | Gate phụ thuộc (AND) |
|---|---|---|---|
| A1 | screening | Tái lập pilot, kiểm tra toán học | Chạy ngay |
| A2 | screening | Kiểm chứng lợi ích của căn chỉnh H và cross | A1 |
| A3 | screening | Kiểm tra tín hiệu giả, curvature | A1 |
| A4 | screening | Kiểm chứng dự đoán ngoài mẫu | A2, A3 |
| A5 | screening | Khóa benchmark và baseline | Chạy ngay |

**Đợt 2**

| Job | Giai đoạn | Mục tiêu | Gate phụ thuộc (AND) |
|---|---|---|---|
| B1 | development | Xác nhận cơ chế trên seed mới | A2, A3 |
| B2 | development | Benchmark thực tế | A4, A5 |
| B3 | development | Tối ưu chi phí (tùy chọn) | A4 + profiler |
| C1 | confirmation | Benchmark khóa | B1, B2 |
| C2 | confirmation | Phản biện novelty và kết quả | C1 |

Gate định lượng: xem `EXPERIMENT_REGISTRY.json` trong thư mục tương ứng hoặc `MASTER_EXECUTION_PLAN.json`.

### CISIR — `research/cisir-v2`
Học tương tác thưa phụ thuộc vào context.

Thư mục: `02_CISIR_V2.0/` — bắt đầu J0, J1.

**Đợt 1**

| Job | Giai đoạn | Mục tiêu | Gate phụ thuộc (AND) |
|---|---|---|---|
| J0 | screening | Audit novelty và benchmark | Chạy ngay |
| J1 | screening | Tái lập pilot, correctness | Chạy ngay |
| J2 | screening | Kiểm soát phát hiện sai | J1 |
| J3 | screening | So sánh cơ chế với dictionary controls | J0, J1, J2 |

**Đợt 2**

| Job | Giai đoạn | Mục tiêu | Gate phụ thuộc (AND) |
|---|---|---|---|
| J4 | development | Stress test và phản chứng | J2, J3 |
| J5 | development | Benchmark development thực tế | J0, J3 |
| J6 | confirmation | Kiểm chứng benchmark khóa | J4, J5 |
| J7 | confirmation | Lý thuyết và prior equivalence | J3, J4 |
| J8 | confirmation | Tổng hợp, quyết định paper | J6, J7 |

Gate định lượng: xem `EXPERIMENT_REGISTRY.json` trong thư mục tương ứng hoặc `MASTER_EXECUTION_PLAN.json`.

### GCMR — `research/gcmr-v3`
Hiệu chỉnh moment khi phân phối dịch chuyển.

Thư mục: `03_GCMR_V3.0/` — bắt đầu K0, K1.

**Đợt 1**

| Job | Giai đoạn | Mục tiêu | Gate phụ thuộc (AND) |
|---|---|---|---|
| K0 | screening | Audit novelty và benchmark | Chạy ngay |
| K1 | screening | Tái lập pilot, kiểm tra certificate | Chạy ngay |
| K2 | screening | Kiểm chứng graph-aware selection | K1 |
| K3 | screening | Robustness và strong baselines | K0, K1 |

**Đợt 2**

| Job | Giai đoạn | Mục tiêu | Gate phụ thuộc (AND) |
|---|---|---|---|
| K4 | development | Controlled shift trên dữ liệu thật | K2, K3 |
| K5 | development | Natural shift | K0, K2, K3 |
| K6 | confirmation | Xác nhận trên dữ liệu khóa | K4 |
| K7 | confirmation | Lý thuyết, novelty và tổng hợp | K0, K2, K3 |

Gate định lượng: xem `EXPERIMENT_REGISTRY.json` trong thư mục tương ứng hoặc `MASTER_EXECUTION_PLAN.json`.

## Tính toàn vẹn
All 32 files extracted byte-for-byte from original archives. GCMR internal SHA256SUMS verified. CISIR standalone PDF differs in binary bytes from archive PDF, but extracted text is identical; archive copy chosen to preserve package integrity.

Tổng: 26 jobs cốt lõi + 1 tùy chọn. Không có job nghiên cứu mới được chạy trong lần gộp này.
