> **Áp dụng cho repo ML (11/12/2026, chủ dự án) — ưu tiên cao nhất, thay phần mâu thuẫn bên dưới:**
> 1. **Đẩy hết công việc lên CPU Kaggle**, chạy song song tối đa (5 CPU/tài khoản × 9 tài khoản = 45 phiên). Container chỉ điều phối + test.
> 2. **Mọi tài khoản dùng GPU RTX PRO 6000** cho job cần GPU (không T4, không L4; mục 3 "T4-only" bên dưới không áp dụng cho ML).
> 3. Gặp lỗi môi trường, tài khoản chưa accept luật / chưa xác minh điện thoại, cần thêm tài khoản → **báo chủ dự án ngay**; phần khác chạy tiếp.
> 4. Tài khoản dùng chung với dự án Quantization-AI: launcher đếm cả phiên của dự án khác (sync, QL-A59), không bao giờ huỷ kernel không phải của mình.
> 5. Launcher: `ops/kq.py` (thay `experiments/qlab/orchestrate.py`, `qlab/ops/start_orch.sh` của QA). Token qua `ML_ACC`.

# Quy tắc vận hành Kaggle: GPU, CPU, tài khoản

> **Bắt buộc.** Cập nhật 10/12/2026 (lần 2, 16:35 UTC) theo yêu cầu của chủ dự án: RTX chờ quá **35 phút** thì huỷ, kiểm tra code (có lỗi thì sửa triệt để) rồi mới đẩy lại; 5 lần không được thì fallback L4 ×4. Thay thế quy tắc "15 phút" và quy tắc cũ "RTX ×3 → L4 ×3 → T4, huỷ sau 10 phút".
> **Cập nhật lần 3 (10/12/2026 16:40 UTC): KHÔNG dùng L4.** Mọi tài khoản (kể cả tài khoản còn ít quota) đều chạy được RTX. Hết 5 lần RTX → kiểm tra code → vòng RTX mới; vòng L4 bên dưới chỉ còn để tham khảo (bật lại bằng `QLAB_USE_L4=1` khi chủ dự án cho phép).
> Bộ điều phối `experiments/qlab/orchestrate.py` đã cài đặt quy tắc này và có test riêng (`experiments/qlab/test_orchestrate_policy.py`).
> Quy tắc tiết kiệm token và giờ máy nằm ở [`../quy_tac_toi_uu/`](../quy_tac_toi_uu/README.md).

> **Cập nhật lần 4 (11/12/2026, chủ dự án) — QUY TẮC HIỆN HÀNH, thay mục 1 bên dưới khi mâu thuẫn:**
> 1. Job nằm hàng đợi RTX PRO 6000 quá **35 phút** → huỷ (chỉ khi chắc chắn QUEUED).
> 2. **Kiểm tra TOÀN BỘ code** của job (compile, metadata, test release, log lần trước). Có lỗi → **sửa triệt để** (cả script anh em, QL-A41), release lại cho test xanh.
> 3. Đẩy lại. Lặp vòng 1→3.
> 4. **Sau 5 lần trên một tài khoản vẫn không chạy được → đẩy job sang tài khoản KHÁC** (orchestrator: `avoid_acc`, sự kiện `MOVE-ACC`; chỉ quay lại tài khoản đã tránh khi mọi tài khoản đều đã bị tránh). Không dùng L4.
> 5. **Hết một phiên (kernel COMPLETE/ERROR, slot trống) → đẩy job mới vào ngay** (≤ 1 vòng POLL = 30 s). Không bao giờ chờ cả đợt xong mới đẩy; plan đợt sau phải sẵn trước khi đợt hiện tại cạn (xem QL-A57).

## 1. Vòng lặp xin GPU (mọi job GPU, trừ job chạy được trên T4 ×2, xem mục 3)

```
VÒNG RTX  (RTX PRO 6000, machine_shape NvidiaRtxPro6000 + competition_sources ["generalist-gaming-agent"])
  đẩy job → sau 35 phút vẫn QUEUED → huỷ (kernels delete) → KIỂM TRA CODE (mục 2; có lỗi → NEEDS_FIX,
  sửa triệt để, release lại) → đẩy lại
  lặp tối đa 5 lần
  hết 5 lần mà chưa chạy được → kiểm tra code lần nữa → fallback VÒNG L4 ×4
VÒNG L4   (L4 ×4, machine_shape NvidiaL4 + competition_sources ["gemma-4-developer-agent"])
  đẩy job → sau 15 phút vẫn QUEUED → huỷ → đẩy lại
  lặp tối đa 5 lần
  hết 5 lần → quay lại VÒNG RTX
```

- **Một lần "không được"** là một trong hai trường hợp: kernel vẫn ở trạng thái QUEUED sau 35 phút (RTX) / 15 phút (L4), hoặc guard GPU trong kernel in `NO_GPU`, nghĩa là Kaggle cấp máy không có GPU.
- **Không tính là một lần thử:**
  - lỗi "Maximum batch GPU session count": tài khoản nghỉ 5 phút, job chuyển sang tài khoản khác;
  - lỗi "must accept this competition's rules": loại cặp (tài khoản, tầng) vĩnh viễn;
  - lỗi hết quota tuần.
- **Không tự rơi xuống T4.** Job lớn cứ lặp giữa RTX và L4. T4 chỉ dành cho job được đánh dấu chạy được trên T4 (mục 3).
- **Job ghim tầng:**
  - `rtx_only` (ví dụ model 8B): từ 10/12 lần 2 **cũng fallback sang L4 ×4** sau 5 lần RTX (quy tắc chủ dự án). L4 24 GB/GPU làm đổi ctx của Fisher, nhưng mọi biến thể trong cùng job dùng chung Fisher nên so sánh trong job vẫn hợp lệ. Số liệu tái lập chéo phần cứng (E00) phải ghi phần cứng.
  - `l4_only`: chỉ lặp vòng L4.
- **Chỉ huỷ khi chắc chắn trạng thái là QUEUED.** Không bao giờ huỷ job đã RUNNING hoặc job có trạng thái chưa rõ, ví dụ khi bị rate-limit (QL-B10).
- **Lưu ý (QL-A30):** khi hàng đợi RTX nghẽn, từng đo được 10–32 phút từ lúc đẩy tới output đầu tiên. Huỷ ở phút 15 làm mất vị trí trong hàng. Chủ dự án đã chọn ngưỡng 35 phút cho RTX (`QLAB_QUEUE_TIMEOUT_RTX` = 2100) và giữ 15 phút cho L4 (`QLAB_QUEUE_TIMEOUT`).
- **Không có tài khoản nào chạy được L4** (thiếu luật cuộc thi hoặc thiếu quota cho job): job quay lại vòng RTX ngay (`L4-INFEASIBLE`), không nằm chờ.

## 2. Kiểm tra code sau 5 lần RTX thất bại

**Phần tự động** (hàm `code_check` trong orchestrator). Nếu sai, job chuyển sang `NEEDS_FIX` và không đẩy nữa:
- file release (`qlab.py`, `jobs.py`) biên dịch được;
- `job.py` dựng cho tầng RTX và L4 là Python hợp lệ;
- metadata đúng: `machine_shape` chính xác (không dùng `NvidiaL4X4`, QL-A17), `competition_sources` đúng grant của tầng (QL-A18), `enable_internet: false` (kernel có grant mà bật internet bị lỗi 400, QL-A20), `enable_gpu: true`.

**Phần agent làm bằng tay** khi thấy sự kiện `CODECHECK` trong `events.log`:
1. Đọc log của các lần thử, nếu có. Traceback xuất hiện sau `GPU_OK` là lỗi code, không phải lỗi hạ tầng.
2. Kiểm tra tài sản offline: model và dữ liệu đã có trong dataset hoặc kernel tài sản chưa (QL-A21, QL-A24, file `.gz` bị Kaggle tự giải nén).
3. Kiểm tra quy tắc tài khoản (`account_rules.json`), quyền dự cuộc thi (`userHasEntered`, QL-A19) và quota GPU còn lại.
4. So với một cấu hình đã chạy được gần nhất (ledger hoặc job DONE). Tìm cấu hình chạy được trước, rồi mới giả thuyết về nền tảng (QL-A17, QL-A18).
5. Sửa xong thì ra release mới (`release.py`). Orchestrator tự đưa job `NEEDS_FIX` lỗi CODE về hàng đợi khi release đổi.

## 3. T4 ×2 và hai tài khoản chỉ có T4

- **Chỉ có 2 tài khoản `acc67` và `acc60` là chỉ có T4 ×2.** Không đẩy job RTX/L4 lên hai tài khoản này.
- Job chạy được trên T4 ×2 và không cần GPU lớn thì **ưu tiên giao cho hai tài khoản này trước**, để các tài khoản có RTX/L4 rảnh cho job lớn. Trong `plan.json`, đánh dấu job đó `t4_ok: true`. Orchestrator sẽ đẩy nó lên T4 của tài khoản T4-only nếu còn slot, nếu không thì cho vào vòng RTX/L4 như bình thường.
- **Tiêu chí `t4_ok`** (phải thoả cả 4):
  - mỗi GPU ≤ 16 GB VRAM, có tính cả đỉnh của pha tốn bộ nhớ nhất (QL-A2, QL-A10, QL-A11);
  - chạy đúng ở fp16, vì T4 không có bf16. Model từ 4B trở lên có tiền sử tràn số fp16 (QL-A22, QL-A26), nên mặc định không `t4_ok`;
  - ước lượng thời gian dưới 12 giờ, đã tính pha đắt nhất nhân số worker (QL-A20);
  - không cần so sánh cùng dtype với ô đã chạy trên RTX/L4 (QL-A28).
- Job cần internet (model chưa có trong tài sản offline) chỉ chạy được trên T4, nên cũng đi vào các tài khoản T4-only trước.
- Danh sách tài khoản T4-only nằm trong `$QLAB_WORK/account_rules.json` (`{"t4_only": ["acc67", "acc60"], "no_l4": [...]}`), file này để **ngoài repo** (QL-A31). Thiếu file thì orchestrator dừng.

## 4. Slot mỗi tài khoản và thứ tự lấp đầy

- **Mỗi tài khoản chạy cùng lúc tối đa 2 phiên GPU và 5 phiên CPU.** 40 tài khoản cho tổng 80 phiên GPU và 200 phiên CPU. Nguồn này miễn phí, phải tận dụng hết.
- **Lấp đầy một tài khoản trước, hết slot mới sang tài khoản tiếp theo**, theo thứ tự trong file tài khoản. Orchestrator mặc định `QLAB_MAX_GPU_PER_ACC=2`, `QLAB_MAX_CPU_PER_ACC=5`.
- Trước khi giao job GPU lớn, kiểm tra quota tuần (30 h, `kaggle quota`). RTX/L4 cũng trừ quota tuần.

## 5. CPU: đẩy hết lên Kaggle

- Mọi tác vụ tốn CPU (encode, PTQ trên CPU, đánh giá, tính GT, phân tích nặng) chạy trên **phiên CPU Kaggle**: 4 vCPU, 32 GB RAM, có internet.
- CPU của container Claude chỉ dùng cho việc bắt buộc phải chạy ở đó: điều phối, git, test nhanh, gộp và phân tích kết quả nhỏ (dưới vài phút), dựng kernel. Job dài hơn 10 phút không chạy cục bộ, vì container có thể khởi động lại (QL-B13).
- Trong mỗi phiên CPU Kaggle, song song theo công thức làn × ipar = 4 vCPU (HMM). Chạy smoke test từng cái một (QL-B5).

## 6. Dữ liệu và kết quả dùng chung

- Mọi dataset và kết quả có thể tái sử dụng (vector đã encode, GT, token đã tokenize, model offline, wheel, kết quả trung gian) phải lưu thành **Kaggle dataset public trên `acc66`**. Nếu tài khoản này bận thì lưu sang **`yuan1103`**. Các tài khoản khác chỉ việc gắn dataset vào (`dataset_sources`), không tải hay tính lại.
- Model có giấy phép hạn chế (Llama, Qwen2.5…) không đăng public được: giữ trong kernel tài sản private của từng tài khoản (QL-A21).
- Danh sách dataset hiện có: ghi ở `experiments/qlab_docs/HANDOFF.md`.

## 7. Các quy tắc cũ vẫn giữ nguyên

- **Guard GPU là bước đầu tiên của mọi kernel GPU.** Gặp `NO_GPU` thì đẩy lại. Trên T4, tài khoản nào gặp 2 lần thì cấm dùng GPU ở tài khoản đó.
- **Phân loại lỗi:**
  - hạ tầng (kẹt hàng đợi, NO_GPU, bị huỷ từ ngoài): đẩy lại;
  - CODE (traceback): dừng, chờ sửa;
  - OOM: dừng, chờ người xem.
  Không để orchestrator tự đẩy lại y nguyên một lỗi xác định (QL-A20, QL-A27).
- **Gọi API Kaggle cách nhau ít nhất 1.5 s.** Gặp rate-limit thì không gọi endpoint status trong 15 phút (QL-B10).
- **Ngưỡng treo khi RUNNING** = median thời gian đo được của cùng họ job trên cùng tầng × 2 (QL-A25).
- **Token Kaggle không bao giờ ghi ra file, repo hay memory.** Chỉ truyền qua biến môi trường cho từng lệnh.
- **Repo này đang public:** không commit token. Tên tài khoản trong log hoặc kết quả tải về thì ẩn danh thành `accNN` (QL-A31).
- **Vòng lặp nền chết khi turn của Claude kết thúc.** Dùng lịch đánh thức (`send_later`) để theo dõi, không `sleep` hay poll trong turn.
