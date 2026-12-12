# Báo cáo đợt 2 GCMR — 12/12/2026 (02:13–02:25 UTC, CPU Kaggle)

| Job | Kết quả | Ý nghĩa |
|---|---|---|
| K7-theory | PASS | Mọi kiểm tra số khớp với ghi chú chứng minh (`results/gcmr-K7-theory/out/theory_notes.md`) |
| K4 (dịch chuyển có kiểm soát, dữ liệu thật Adult/Bank) | **FAIL** | Cần giảm Brier ≥ 2% ở ≥ 2/3 môi trường trên mỗi dataset. Thực tế chỉ 1 môi trường/dataset có lợi (Adult anti-shift −9.8%, Bank −1.9%); 2 môi trường còn lại GCMR = 0 cải thiện, certificate trung vị = 0. Không làm hại (không suy giảm có điều kiện) |
| K5 (dịch chuyển tự nhiên, CivilComments/WILDS) | **FAIL** | Kiểm toán nguồn không ủng hộ giả định A; không có cải thiện có điều kiện (CI dưới không > 0). Không vi phạm chứng nhận |
| K6 (kiểm chứng khoá) | SKIPPED | dep K4 FAIL |
| K7-final | **FAIL = NO-GO** | Không đề xuất GCMR như phương pháp paper; sổ claim âm/khám phá: `results/gcmr-K7-final/out/final_claim_ledger.md` |

Kết luận GCMR: chứng nhận an toàn đúng về lý thuyết và không bao giờ bị vi phạm, nhưng lợi ích thực tế quá nhỏ/hiếm trên dữ liệu thật → NO-GO. Gate không bị sửa sau khi xem kết quả.

## Tổng kết 3 hướng (V3.1)
| Hướng | Dừng ở | Quyết định |
|---|---|---|
| SRRG | A2 (không thắng pooled HC3) | NO-GO |
| CISIR | J3 (union elastic net thắng) | NO-GO |
| GCMR | K4/K5 (lợi ích thực tế không đủ) | NO-GO phương pháp; giữ kết quả lý thuyết + kết quả âm |
