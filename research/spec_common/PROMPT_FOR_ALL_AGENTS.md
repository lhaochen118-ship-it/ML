# Prompt điều phối 3 hướng nghiên cứu

Giải nén gói này, kiểm tra SHA256SUMS, đọc README_START_HERE.md và MASTER_EXECUTION_PLAN.json. Đọc toàn bộ tài liệu gốc của từng hướng. Repository: https://github.com/lhaochen118-ship-it/ML.

Tạo hoặc tiếp tục ba branch riêng: research/srrg-v1, research/cisir-v2, research/gcmr-v3. Kiểm tra branch hiện có trước khi tạo; không ghi đè công việc đang có. Phân công ba Agent hoặc ba worktree độc lập. Khởi động A1/A5, J0/J1, K0/K1 song song trong giới hạn tài nguyên.

- Mỗi hướng có đúng 2 đợt điều phối. Đợt 1 = screening gốc; Đợt 2 = development + confirmation gốc. Không thay đổi gate, baseline, số seeds, budget hoặc tiêu chí khoa học gốc.
- Không có hàng rào đồng bộ toàn đợt: bất kỳ job nào có mọi dependencies PASS thì đủ điều kiện chạy ngay, kể cả khi các job khác của Đợt 1 chưa xong.
- Không chạy job khi dependency FAIL/BLOCKED; ghi negative results. Chỉ cho phép sửa hoặc pivot đã được registry gốc quy định; nếu pivot làm đổi giả thuyết, ghi phiên bản và kiểm chứng lại gate liên quan.
- Không spam experiments/hyperparameters. Không Cartesian grid, không tự động triển khai backlog. Giữ giới hạn cấu hình gốc của từng hướng; ưu tiên mặc định và giá trị thưa có động cơ khoa học.
- Không tune trên test khóa hay target labels. GCMR tuyệt đối không dùng target labels để chọn phương pháp/tham số. Giữ pilot gốc, chạy lại trong thư mục kết quả mới.
- Ba branch riêng; không có dependencies liên hướng. Không hợp nhất thuật toán hay ghi đè kết quả. Không thay đổi main.
- Trạng thái job: PENDING, RUNNING, PASS, FAIL, BLOCKED, SKIPPED. Lưu gate evidence, config, seed, commit, runtime, metrics và lý do quyết định. Nếu thiếu tài nguyên hoặc dữ liệu ghi BLOCKED, không giả kết quả.
- B3 chỉ chạy khi profiler xác nhận bottleneck. K7 có thể bắt đầu lý thuyết sớm nhưng chỉ tổng hợp cuối khi K4/K5/K6 đã terminal. Khi job bị chặn, vẫn lập báo cáo kết thúc âm riêng, không đánh dấu PASS giả.

Thực hiện các jobs theo source_spec và registry gốc, không chỉ lập kế hoạch. Báo cáo riêng cho từng hướng: job đã chạy, gate PASS/FAIL, jobs đủ điều kiện tiếp theo, negative results và quyết định GO/NO-GO. Cuối cùng lập báo cáo so sánh ba hướng dựa trên bằng chứng, không so sánh trực tiếp metric khác loại. Không tuyên bố novelty hoặc acceptance khi chưa có bằng chứng.
