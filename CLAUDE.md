# CLAUDE.md — đọc trước khi làm bất cứ việc gì trong repo ML

Repo nghiên cứu ML hướng NeurIPS: **ba hướng độc lập** SRRG, CISIR, GCMR (gói `ML_Three_Independent_Research_Directions_V3.1.zip`, giải nén ở `research/*/spec/`). Repo **public**. Tiếng Việt là ngôn ngữ làm việc. Toàn bộ kinh nghiệm vận hành của dự án Quantization-AI (và HMM-Develop) đã được chuyển sang đây (§4).

## 1. Quy tắc bắt buộc (luôn áp dụng)
- **Thời gian của chủ dự án là quý nhất** (T8–T10, [`quy_tac_toi_uu/README.md`](quy_tac_toi_uu/README.md)): tự quyết, không hỏi điều tự quyết được, không bắt chủ dự án chờ, báo cáo ngắn.
- **Mọi tính toán chạy trên CPU Kaggle, song song** (chủ dự án 11/12/2026). Container Claude chỉ để điều phối, git, unit test, smoke test ≤ 2 phút (chạy từng cái một, QL-B5).
- **Job cần GPU: chỉ RTX PRO 6000, trên mọi tài khoản** (chủ dự án 11/12/2026; không T4, không L4). Vòng RTX: [`quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`](quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md) (cập nhật lần 4 + phần ML ở đầu file).
- **Mỗi tài khoản 2 GPU + 5 CPU cùng lúc; lấp đầy một tài khoản rồi mới sang tài khoản sau** (T6/T7). Hết một phiên → đẩy job mới ngay.
- **Không có hàng rào đợt:** job nào mọi dependency có gate PASS thì chạy ngay; job đợt 2 tương ứng đẩy ngay khi job đợt 1 của nó PASS (T10). Dependency FAIL/BLOCKED → job con SKIPPED, ghi kết quả âm.
- **Gặp lỗi môi trường, tài khoản chưa accept luật/chưa xác minh, thiếu tài khoản/quota → báo chủ dự án NGAY** (chủ dự án 11/12/2026), các phần khác vẫn chạy tiếp.
- **Token Kaggle không bao giờ ghi vào file, repo hay memory.** Chỉ qua biến môi trường `ML_ACC` của từng lệnh. Tên tài khoản trong repo luôn ẩn danh `kNN` (QL-A31, QL-A55).
- **Khoa học:** registry của từng hướng là nguồn sự thật (gate, seed, baseline, budget). Không grid Cartesian, không chạy backlog, không tune trên test/nhãn đích, không claim novelty/SOTA khi chưa có bằng chứng. Mọi kết quả âm được giữ.
- **Không lặp lỗi cũ:** trước mỗi thao tác vận hành, `grep -rn "<chủ đề>" experience_faults/` và làm theo quy tắc (chủ dự án 10/12/2026).
- Hỏi chủ dự án trước khi đổi hướng nghiên cứu, mở PR hoặc xoá dữ liệu.

## 2. Bản đồ repo
| Đường dẫn | Nội dung |
|---|---|
| `research/spec_common/` | README, prompt và `MASTER_EXECUTION_PLAN.json` gốc của gói V3.1 (2 đợt/hướng) |
| `research/<srrg\|cisir\|gcmr>/spec/` | Tài liệu gốc từng hướng (master plan, registry, dependency graph, pilot). **Không sửa** |
| `research/<hướng>/code/` | Code job + `test_<hướng>.py`; `IMPLEMENTATION_NOTES.md` ghi mọi cách hiểu registry |
| `research/<hướng>/plan_w1.json`, `plan_w2.json` | Danh sách job cho launcher (id `<hướng>-<JOB>`, deps, est_min) |
| `research/<hướng>/results/<id>/` | Kết quả tải về: `out/gate.json`, `out/meta.json`, dữ liệu thô, `kaggle.log` |
| `research/shared/jobio.py` | Hợp đồng job chung: gate.json/meta.json, heartbeat, `pmap` song song tiến trình |
| `ops/kq.py` | Launcher Kaggle (chi tiết [`ops/README.md`](ops/README.md)); `ops/test_kq.py` test với Kaggle giả lập |
| `ops/state_anon.json` | Trạng thái job (ẩn danh) để khôi phục khi container mất |
| `reports/` | Báo cáo tiến độ, gate, GO/NO-GO từng hướng |
| `experience_faults/`, `experience_good/` | Lỗi đã mắc / cách làm hay (kế thừa QA + HMM, thêm mục ML-*) |
| `quy_tac_van_hanh/`, `quy_tac_toi_uu/` | Quy tắc vận hành Kaggle, quy tắc tối ưu T1–T10 + checklist |
| `kinh_nghiem_ke_thua/` | Tư liệu gốc kế thừa: HMM-Develop, docs QA, code điều phối QA để tham chiếu |
| `templates/` | Mẫu thẻ giả thuyết, thẻ thực nghiệm, decision log, checklist reviewer |

## 3. Chạy
```
python3 ops/test_kq.py                         # KQ TESTS OK  (bắt buộc sau mỗi sửa launcher, QL-A15)
python3 research/<hướng>/code/test_<hướng>.py  # <HƯỚNG> TESTS OK (bắt buộc trước khi đẩy job)
ML_ACC="<token1> ... <token9>" python3 ops/kq.py loop     # chạy nền (run_in_background), tự đẩy, tải, commit
ML_ACC="..." python3 ops/kq.py status
```
Launcher chỉ sống khi phiên chat còn lượt (QL-A57): mỗi lượt việc đầu tiên là kiểm `pgrep -f "ops/kq.py loop"`, chết thì bật lại (state ở `$ML_WORK`, mặc định scratchpad, còn nguyên).

## 4. Kinh nghiệm kế thừa — tra cứu nhanh
| Cần | Mở |
|---|---|
| Lỗi đã mắc (không lặp lại) | `experience_faults/` (chỉ mục README; grep theo ID `QL-A49`, `QR-A01`, `HMM-OPS-13`, `ML-*`) |
| Cách làm hay đã chứng minh | `experience_good/` |
| Quy tắc vận hành GPU/CPU/tài khoản | `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` |
| Checklist trước khi chạy | `quy_tac_toi_uu/CHECKLIST.md` |
| Kinh nghiệm HMM-Develop đầy đủ | `kinh_nghiem_ke_thua/hmm_experience/01_KINH_NGHIEM_VAN_HANH.md`, `02_KINH_NGHIEM_PHUONG_PHAP.md` |
| Sổ tay agent, protocol thực nghiệm, viết paper | `kinh_nghiem_ke_thua/docs_qa/` |
| Code điều phối gốc (vòng RTX↔L4, guard GPU, release) | `kinh_nghiem_ke_thua/reference_code_qa/` |

## 5. Tự cập nhật kinh nghiệm (bắt buộc)
Gặp lỗi mới / cách hay mới / finding mới → ghi ngay vào đúng file theo định dạng README của thư mục, ID `ML-<yyyymmdd>-<n>`. Chủ đề: `code`, `GPU`, `CPU`, `accounts`, `threads`, `kaggle_platform`, `data`, `research_method`, `process`. Mỗi sự thật ghi một chỗ, chỗ khác trỏ bằng ID.
