# Báo cáo đợt 1 (screening) — SRRG · CISIR · GCMR — 11/12/2026

Mọi job chạy trên CPU Kaggle qua `ops/kq.py`; số liệu gốc ở `research/<hướng>/results/<id>/out/` (gate.json, meta.json, dữ liệu thô, log). Gate theo đúng registry; mọi cách hiểu registry được ghi trước khi chạy trong `research/<hướng>/IMPLEMENTATION_NOTES.md`. Không đổi gate sau khi xem kết quả.

Thời gian: job đầu đẩy 17:12 UTC, job cuối xong 17:21 UTC (≈ 10 phút wall-clock cho 13 job; job dài nhất K3 206 s, A5 117 s). Mỗi job con được đẩy ngay khi dependency PASS.

## SRRG — NO-GO (dừng ở A2, theo registry)
| Job | Gate | Bằng chứng chính |
|---|---|---|
| A1 | PASS | Cài đặt khớp pilot, identity error ~1e-13, oracle không thua (Rao-Blackwell) |
| A2 | **FAIL** | H: giảm 13.0% (rot45) / 7.4% (rot90) so với unaligned cross nhưng sai số projector thật tăng 2.3 / 6.7 điểm % (> 2) → bỏ H. Cross: giảm ≥ 50% so với raw ở 3/3 regime dị hướng nhưng **không thắng pooled HC3 ở regime nào** (vd anisotropic 0.304 vs 0.250) → registry: dừng hướng SRRG, chỉ giữ pooled baseline |
| A3 | PASS | Guard null fallback ≥ 90%; có bias do curvature / group dependence → không được claim unbiased |
| A4 | SKIPPED | dep A2 FAIL |
| A5 | PASS | Manifest: 3 dev + 10 locked task (TabArena suite + CTR23 bổ sung), md5 khớp |
| B1, B2, B3, C1, C2 | SKIPPED | dep A2 FAIL / A4 SKIPPED |

## CISIR — NO-GO (dừng ở J3, theo registry)
| Job | Gate | Bằng chứng chính |
|---|---|---|
| J0 | PASS | Không thấy tương đương chính xác trong các công trình đã đọc (mọi thành phần đều có tiền lệ; xem `code/prior_art.md`, giới hạn truy cập ghi rõ); 4 dataset UCI tải và khoá split |
| J1 | PASS | 9/9 kiểm tra đúng đắn, pilot tái lập lệch 0.0 |
| J2 | PASS | Hiệu chỉnh hoán vị kiểm soát phát hiện sai trên null, recall mixed đạt |
| J3 | **FAIL** | Mixed n=2048: cải thiện 25.7% so với fixed basis tốt nhất (CI > 0) nhưng n=512 chỉ 0.3%; **union elastic net (refit) thắng CISIR** (n=512: CI chênh lệch [-0.30, -0.11]), không có lợi thế độ phức tạp → tiêu chí union không đạt |
| J4–J8 | SKIPPED | dep J3 FAIL |

## GCMR — GO sang đợt 2 (K0–K3 PASS)
| Job | Gate | Bằng chứng chính |
|---|---|---|
| K0 | PASS | Không thấy tương đương đầy đủ trong 5 công trình đọc toàn văn; khoảng trống còn lại (chọn witness theo ngân sách đồ thị + transported moments + chứng nhận LP) là **bằng chứng yếu**, K7 phải đọc thêm LLP chồng bag / partial identification. 5 benchmark khoá hash |
| K1 | PASS | Không vi phạm chứng nhận khi nhãn khả thi (tol 1e-7), đồ thị đúng, pilot replay ≤ 1e-5 trong môi trường pin (scipy mới lệch 2/240 dòng SLSQP, ML-20261211-2) |
| K2 | PASS (sát) | Thu hẹp độ rộng 32% vs fixed, 30% vs random; certificate ~1e-3. Không thua max-cert-only **chỉ nhờ dung sai 0.0005 đăng ký trước** (0.00071 vs 0.00088) |
| K3 | PASS | Valid shift: median certificate 0.0039 ở n=12000 (0 ở n=1000); không vi phạm (216 kiểm tra); IID không suy giảm. **Lưu ý:** naive Bayes có Brier tốt hơn hẳn (≈ 0.133 vs 0.172) |

Đợt 2 GCMR (K4 controlled shift, K5 natural shift, K6 locked, K7 lý thuyết + tổng hợp) đang được viết code; launcher sẽ đẩy ngay khi plan sẵn sàng. Không claim novelty/acceptance.

## Vận hành (bài học mới)
- ML-20261211-1: 5/9 tài khoản kẹt hàng đợi CPU > 15 phút (QR-A01 lặp lại) → launcher tự cách ly và chuyển job.
- ML-20261211-3: bundle bỏ sót file không đuôi → K1 CODE_FAIL 1 lần, sửa trong 2 phút, tự re-arm.
