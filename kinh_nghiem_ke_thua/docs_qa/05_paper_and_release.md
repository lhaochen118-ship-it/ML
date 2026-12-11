# 05 — Hoàn thiện công trình: Paper NeurIPS, repo mã nguồn mở, tích hợp thực tế, tự phản biện

---

## 1. Paper: xây từ "claim" ngược về "bằng chứng"

### 1.1 Paper skeleton viết từ G2 (không đợi đến cuối)

Ngay khi chọn đề tài, viết một trang **claim sheet**:

```
Claim C1 (insight):   <hiện tượng/định lý>      — Bằng chứng: Fig.X, Thm.Y — Trạng thái: [chưa/đang/xong]
Claim C2 (method):    <phương pháp> đạt <lợi ích> trong <điều kiện> — Bằng chứng: Tab.1, Tab.2
Claim C3 (practical): <tốc độ/bộ nhớ/năng lượng> trên <phần cứng> — Bằng chứng: Tab.3
Non-claim:            <những gì KHÔNG claim> — giới hạn rõ ràng
```

Mọi thí nghiệm ở P3–P4 phải gắn với một ô "Bằng chứng". Thí nghiệm không gắn với claim nào → xem lại có cần chạy không.

### 1.2 Cấu trúc paper (giới hạn trang chính theo CFP năm đó, NeurIPS gần đây là 9 trang + references + appendix + checklist)

| Phần | Độ dài | Nội dung bắt buộc |
|---|---|---|
| Title | — | Nói insight hoặc kết quả, không chỉ tên phương pháp |
| Abstract | ~200 từ | Vấn đề → vì sao các phương pháp hiện có thất bại (nguyên nhân gốc) → insight → phương pháp → kết quả định lượng có điều kiện |
| 1. Introduction | 1–1.25 trang | Figure 1 kể toàn bộ câu chuyện; danh sách đóng góp có thể kiểm chứng |
| 2. Background & related work | 0.75 trang | Định vị chính xác so với 3–5 paper gần nhất; phần dài để ở appendix |
| 3. Phân tích / insight | 1.5–2 trang | Hiện tượng, đo lường, cơ chế, lý thuyết (định lý + phác thảo chứng minh, chứng minh đầy đủ ở appendix) |
| 4. Phương pháp | 1.5 trang | Suy ra từ §3; thuật toán (pseudo-code); độ phức tạp; tương thích phần cứng |
| 5. Thí nghiệm | 2.5–3 trang | Thiết lập, main results, ablation, efficiency trên phần cứng thật, scaling |
| 6. Giới hạn & thảo luận | 0.3 trang | Failure cases thật, phạm vi áp dụng |
| Appendix | không giới hạn | Chứng minh, siêu tham số đầy đủ, kết quả theo từng tác vụ, độ nhạy, chi phí tính toán, kết quả âm |
| NeurIPS checklist | bắt buộc | Trả lời trung thực từng mục (claims, limitations, theory assumptions, reproducibility, compute, licenses, broader impact) |

### 1.3 Hình ảnh và bảng
- **Figure 1** (trước tiên): một hình đủ để người đọc hiểu đóng góp trong 10 giây (ví dụ: biểu đồ Pareto accuracy–chi phí, hoặc minh hoạ cơ chế).
- Mỗi bảng chính có cột bits/weight hiệu dụng và (nếu claim tốc độ) cột latency.
- Biểu đồ Pareto (accuracy vs bits hoặc vs Joule) thay cho bảng khi có thể — reviewer quantization rất quen với nó.
- Mọi hình được sinh bằng script từ `results/*.parquet`.

### 1.4 Lịch viết
| Tuần trước hạn | Việc |
|---|---|
| −8 | Claim sheet ổn định; Figure 1 bản nháp; outline từng đoạn |
| −6 | Bản nháp §3–§4 đầy đủ; related work đầy đủ |
| −4 | Bản nháp toàn bộ; vòng reviewer giả lập #1 |
| −3 | Chạy thí nghiệm lấp lỗ hổng do reviewer chỉ ra |
| −2 | Vòng reviewer giả lập #2; người ngoài dự án đọc |
| −1 | Đóng băng thí nghiệm; chỉ sửa văn; checklist; ẩn danh hoá; kiểm tra định dạng |
| −0 | Nộp abstract (thường sớm hơn hạn full paper ~1 tuần), nộp paper, upload supplementary (code ẩn danh) |

## 2. Repository mã nguồn mở

### 2.1 Tiêu chuẩn
- **Cài trong 1 lệnh** (`pip install -e .`), chạy demo trong 5 phút trên 1 GPU với model nhỏ.
- **Một lệnh cho mỗi bảng** trong paper (`scripts/reproduce_table1.sh`), kèm thời gian và tài nguyên dự kiến.
- **API tối giản**:
  ```python
  from qlab import quantize
  qmodel = quantize(model, method="<ours>", format="nvfp4", calib="on-policy", n_calib=256)
  qmodel.save_pretrained("out/", export="compressed-tensors")   # tải trực tiếp bởi vLLM
  ```
- **Xuất ra định dạng phổ biến**: `compressed-tensors` (vLLM / llm-compressor), GGUF (llama.cpp) nếu áp dụng được, ONNX/QNN qua AIMET cho on-device.
- **Model cards** trên Hugging Face cho các checkpoint đã lượng tử hoá (kèm bảng đánh giá).
- Test (CI) cho format và cho tính bất biến; license rõ ràng (Apache-2.0/MIT); tôn trọng license của model gốc.
- Tài liệu: README có hình, bảng kết quả, hướng dẫn mở rộng sang model/format mới.

### 2.2 Tích hợp vào hệ thống thực tế
Ưu tiên tích hợp như một **plugin/recipe** vào hệ sinh thái sẵn có thay vì framework riêng:
- `llm-compressor` (modifier mới) → phục vụ bằng vLLM không cần kernel mới nếu đầu ra là định dạng chuẩn;
- `torchao` / `ModelOpt` cho định dạng FP4/FP8;
- `llama.cpp` (imatrix / quant type) cho CPU/edge;
- AIMET / Qualcomm AI Hub cho NPU on-device.

**Nguyên tắc thiết kế quan trọng**: phương pháp nào cho ra **trọng số trên lưới chuẩn** (INT4/MXFP4/NVFP4 + scale chuẩn) thì được triển khai ngay trên mọi kernel có sẵn; đây là lợi thế áp dụng rất lớn và nên được ưu tiên trong thiết kế phương pháp.

## 3. Quy trình tự phản biện (reviewer giả lập)

Chạy mỗi 2 tuần từ P3 và 2 lần trước hạn nộp. Một agent (hoặc người) đóng **5 vai reviewer**, mỗi vai viết review theo mẫu NeurIPS (summary, strengths, weaknesses, questions, score 1–10, confidence):

| Vai | Thường hỏi |
|---|---|
| R1 – Chuyên gia quantization LLM | "Đã so với QuaRot/SpinQuant/FlatQuant/QTIP chưa? Bits/weight hiệu dụng là bao nhiêu? Llama-3 có khó hơn Llama-2 không?" |
| R2 – Người làm hệ thống | "Có kernel thật không? Overhead rotation/codebook online? Batch lớn thì sao? Chỉ fake-quant à?" |
| R3 – Nhà lý thuyết | "Giả định của định lý có đúng với model thật không? Cận có chặt không? Đại lượng lý thuyết có tương quan với accuracy không?" |
| R4 – Người hoài nghi về đánh giá | "Perplexity không đủ. Reasoning dài? Ngữ cảnh dài? Nhiễu seed? Calibration lệch miền?" |
| R5 – Người đánh giá tính mới | "Khác gì với [paper X 2025]? Đây có phải là A + B?" |

Đầu ra: bảng **weakness → hành động → trạng thái**. Không nộp khi còn weakness mức "fatal" chưa xử lý.

Checklist "lỗi chết người" thường gặp trong paper quantization:
- [ ] So sánh ở bits/weight khác nhau (quên tính scale/codebook/phần giữ FP16).
- [ ] Baseline dùng calibration/siêu tham số yếu hơn.
- [ ] Chỉ báo cáo PPL WikiText-2 + vài tác vụ zero-shot dễ.
- [ ] Claim tốc độ chỉ bằng fake-quant hoặc chỉ batch 1.
- [ ] Không có model reasoning / ngữ cảnh dài trong thời đại test-time compute.
- [ ] Không thử Qwen hoặc model mới (dễ "khó" hơn Llama-2).
- [ ] Không có seed / khoảng tin cậy.
- [ ] Lý thuyết với giả định (Gaussian i.i.d., Hessian đường chéo) không được kiểm chứng.
- [ ] Thiếu so sánh với QAT/distillation khi phương pháp dùng nhiều tính toán.

## 4. Chuẩn bị rebuttal ngay khi nộp

- Danh sách 10 câu hỏi reviewer có khả năng hỏi nhất (từ vòng tự phản biện) và **thí nghiệm đã chạy sẵn** cho 5 câu đầu.
- Ngân sách 300–500 GPU-giờ dự phòng cho giai đoạn rebuttal.
- Chuẩn bị kết quả trên model mới phát hành sau khi nộp (reviewer hay hỏi).

## 5. Sau hội nghị: tác động thực tế
- Gửi PR tích hợp vào llm-compressor / vLLM / llama.cpp / torchao.
- Phát hành checkpoint đã lượng tử hoá cho các model phổ biến.
- Blog kỹ thuật + bảng benchmark tái lập; theo dõi issue và trả lời trong 1 tuần.
