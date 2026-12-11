# kinh_nghiem_ke_thua/ — tư liệu gốc kế thừa từ Quantization-AI (chuyển 11/12/2026)

Nguồn: repo `Quantization-AI-`, các nhánh `17` (bản đầy đủ nhất của experience/quy tắc), `claude/adoring-knuth-kq9at3` (V17.5/V17.6: QR-A01..A04, QR-G01..G02, launcher `kq.py`), `claude/focused-sagan-wln53f`, `gpu-tier-quant`, `main` (`hmm_experience/`). Đã so diff từng nhánh và lấy hợp của mọi mục.

| Đã chuyển | Ở đâu trong repo ML |
|---|---|
| `experience_faults/`, `experience_good/` (≈ 300 KB, mọi mục QL-*, QR-*, HMMREF-*, HMM-*, VQ-*, CQ-*, NEW-*) | `../experience_faults/`, `../experience_good/` (giữ nguyên ID, thêm mục ML-*) |
| `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` (cập nhật lần 1–4) | `../quy_tac_van_hanh/` + đầu file phần áp dụng cho ML |
| `quy_tac_toi_uu/README.md`, `CHECKLIST.md` (T1–T10) | `../quy_tac_toi_uu/` |
| `CLAUDE.md` của QA | `CLAUDE_QA_goc.md` (đã ẩn danh); bản ML: `../CLAUDE.md` |
| `hmm_experience/` (kinh nghiệm vận hành + phương pháp HMM-Develop, script tự động hoá) | `hmm_experience/` |
| `docs/04_experimental_protocol.md`, `05_paper_and_release.md`, `06_agent_operating_manual.md`, `qlab_docs/LESSONS_LEARNED.md` (bảng chuyển ID) | `docs_qa/` |
| Code điều phối: `orchestrate.py` (vòng RTX↔L4, MOVE-ACC, code_check, HOLD-SIBLING, TIER-COOL), `test_orchestrate_policy.py`, `release.py`, `build_jobs.py`, `assets_kernel.py`, `reshard_kernel.py`, `ops/start_orch.sh`, `ops/*.anon.json`, `research/ops/kq.py`, `research/shared/lmio.py` | `reference_code_qa/` (tham chiếu; launcher đang dùng là `../ops/kq.py`) |
| `templates/` (thẻ giả thuyết, thực nghiệm, decision log, reviewer checklist, paper note) | `../templates/` |

Không chuyển (đặc thù quantization, không giúp ba hướng ML): code thư viện `qlab.py/jobs.py/speed.py/tier_slim.py`, kết quả thô, positive/negative findings về quantization. Bài học phương pháp rút ra từ chúng đã nằm trong `experience_*/experiences_research_method.md`.

Đối chiếu chính sách → code ML (`../ops/kq.py`): QL-A49/HMM-OPS-32 (gap 1.6 s, 429 nghỉ 90 s) · QL-A57 (từ chối 0 tài khoản, state trên đĩa, auto-commit) · QL-A59 (sync slot với Kaggle, tính cả phiên dự án khác) · QR-A01 (tài khoản chưa chứng minh chỉ 1 job, huỷ CPU QUEUED quá hạn, đổi tài khoản) · QR-A04/quy tắc lần 4 (RTX 35 phút, 5 lần → MOVE-ACC) · HMM-OPS-02/04/09/11/13/14/39/47, QL-A20/HMM-GAP-1 (không đẩy lại mù), QL-A31/A55 (ẩn danh + chặn commit lộ tên) · HMM-OPS-62/63, HMM-GAP-13 (`research/shared/jobio.py`: heartbeat, oom_score_adj, pool tiến trình, 1 luồng BLAS/worker).
