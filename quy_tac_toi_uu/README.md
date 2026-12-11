# Quy tắc tối ưu (bắt buộc, áp dụng TRƯỚC mỗi lần chạy)

> Do chủ dự án đặt ra ngày 10/12/2026. Áp dụng cho mọi agent và mọi khung chat.
> Cách làm cụ thể cho từng quy tắc: [`CHECKLIST.md`](CHECKLIST.md).
> Quy tắc vận hành GPU/CPU/tài khoản: [`../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`](../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md).

| # | Quy tắc | Khi nào |
|---|---|---|
| T1 | **Giảm 50% số token Claude Agent dùng mà không giảm chất lượng nghiên cứu.** Luôn nghĩ phương án trước khi làm. | Trước mỗi lần chạy, mỗi phiên làm việc |
| T2 | **Code phải tối ưu nhất có thể.** Kiểm tra kỹ trước khi chạy, không để sót chỗ nào chưa tối ưu. | Trước mỗi lần chạy code |
| T3 | **Code phải chính xác tuyệt đối,** không có lỗi nào. | Trước mỗi lần chạy code |
| T4 | **Tối ưu triệt để số giờ chạy CPU và GPU.** Nghĩ mọi phương án để giảm tối đa thời gian chạy mà vẫn giữ gần như nguyên vẹn độ chính xác và chất lượng nghiên cứu. | Trước mỗi lần đẩy commit session (Kaggle) |
| T5 | **Lưu mọi dataset và kết quả tái sử dụng được thành Kaggle dataset public** trên `acc66`, nếu tài khoản này bận thì dùng `yuan1103`. Tài khoản khác chỉ việc import về. | Ngay khi có dữ liệu hoặc kết quả dùng lại được |
| T6 | **Tận dụng hết slot miễn phí: mỗi tài khoản 2 phiên GPU và 5 phiên CPU cùng lúc** (40 tài khoản = 80 GPU + 200 CPU). Đẩy hết tác vụ lên CPU Kaggle. Chỉ tác vụ bắt buộc chạy trên CPU của Claude mới để lại cho CPU Claude. | Khi lập lịch |
| T7 | **Lấp đầy phiên CPU và GPU của một tài khoản trước,** hết chỗ mới chuyển sang tài khoản mới. | Khi gán tài khoản |
| T8 | **Thời gian của chủ dự án là quan trọng nhất, phải tối thiểu hoá.** Không bắt chủ dự án chờ: không kiểm tra định kỳ dày đặc (chỉ kích hoạt khi có job trả về), không hỏi điều tự quyết được, báo cáo ngắn. | Luôn luôn |
| T9 | **Chạy song song CPU Kaggle và GPU Kaggle.** Job nào CPU Kaggle chạy được thì đẩy lên CPU Kaggle cùng lúc với GPU; chỉ job không chạy được ở Kaggle mới dùng CPU local. | Khi lập lịch |
| T10 | **Không chờ hết đợt trước.** Khi một hoặc vài job đợt N đã đạt điều kiện (gate) thì đẩy ngay mọi job đợt N+1 tương ứng với chúng, không đợi các job còn lại của đợt N. | Ngay khi một job đạt gate |

Ghi chú khi áp dụng:
- **T1 và T4 không được đổi lấy chất lượng.** Nếu một cách tiết kiệm làm đổi kết luận khoa học thì không dùng. Ví dụ về những thứ không được làm: giảm seed dưới mức protocol yêu cầu, bỏ baseline, chọn biến thể trên tập test.
- **T3 không có nghĩa là bỏ qua bước kiểm thử để chạy nhanh hơn.** Mọi job phải qua test và smoke test trước khi lên Kaggle (xem CHECKLIST §T3).
- Nếu phát hiện cách làm mới tốt hơn, ghi vào [`../experience_good/`](../experience_good/README.md). Nếu mắc lỗi, ghi vào [`../experience_faults/`](../experience_faults/README.md).
