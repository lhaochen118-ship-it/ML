# ops/ — launcher Kaggle cho 3 hướng ML

`kq.py` kế thừa `research/ops/kq.py` (QA V17.5/V17.6) và chính sách của `experiments/qlab/orchestrate.py` (QA). Mỗi chính sách có ID kinh nghiệm trong docstring đầu file. Bản gốc để tham chiếu: `../kinh_nghiem_ke_thua/reference_code_qa/`.

| Lệnh | Việc |
|---|---|
| `python3 ops/test_kq.py` | 6 kịch bản với Kaggle giả lập (`mock_kaggle.py`): chuỗi dependency PASS/FAIL→SKIPPED, 429, ẩn danh, probe tài khoản chưa chứng minh, lấp đầy 5 CPU/tài khoản trước, huỷ QUEUED quá hạn + đổi tài khoản, CODE_FAIL không đẩy lại mù + tự re-arm khi code đổi, slot đầy không tính lần thử, plan đợt 2 thêm giữa chừng được nhận ngay, metadata RTX/CPU đúng |
| `ML_ACC="t1 … t9" python3 ops/kq.py loop` | Vòng chính (POLL 30 s). Chạy bằng `run_in_background`; một instance (flock) |
| `… kq.py once` / `status` / `sync` / `users` | Một vòng / in trạng thái / đồng bộ slot với Kaggle / kiểm token |

## Hợp đồng job
Mỗi job trong `research/<hướng>/plan_w*.json`: `id`, `track`, `job`, `wave`, `kind` (`cpu`|`gpu`), `entry`, `code_dirs`, `cfg`, `deps`, `est_min`, `pip`, `prio`, `results_dir`. Kernel = bootstrap nhỏ + bundle base64 (`research/shared` + `code_dirs` + output nhỏ của deps). Job gọi `jobio.run(main)`; thành công khi tải về có `out/meta.json` (ghi cuối) + `out/gate.json` (PASS/FAIL/BLOCKED).

## Trạng thái
`TODO → PUSHED → QUEUED → RUNNING → PASS | FAIL | BLOCKED` (gate) · `SKIPPED` (dep FAIL/BLOCKED) · `CODE_FAIL` (traceback; tự re-arm khi bundle đổi) · `INFRA_FAIL` (3 lần không có output).
State đầy đủ ở `$ML_WORK/state.json` (ngoài repo, có tên thật); bản ẩn danh `ops/state_anon.json` được commit cùng kết quả.

## Sự kiện cần người/agent xem (`$ML_WORK/events.log`)
`CODE_FAIL`, `BUILD_FAIL`, `OWNER_ACTION` (tài khoản phải accept luật / thiếu quyền → báo chủ dự án ngay), `QUEUE_CANCEL`, `MOVE-ACC`, `GIT_BLOCKED` (diff có tên tài khoản), `PLAN_BAD`, `INFRA_FAIL`.
