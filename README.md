# ML — Theory: ba hướng nghiên cứu độc lập (SRRG · CISIR · GCMR)

Đọc [`CLAUDE.md`](CLAUDE.md) trước. Gói gốc: `ML_Three_Independent_Research_Directions_V3.1.zip` (giữ nguyên; bản giải nén ở `research/*/spec/`, SHA256 đã kiểm).

| Hướng | Thư mục | Đợt 1 (screening) | Đợt 2 (development + confirmation) |
|---|---|---|---|
| SRRG — học hình học tín hiệu từ các ước lượng độc lập | `research/srrg/` | A1, A2, A3, A4, A5 | B1, B2, B3 (tuỳ chọn), C1, C2 |
| CISIR — tương tác thưa phụ thuộc context | `research/cisir/` | J0, J1, J2, J3 | J4, J5, J6, J7, J8 |
| GCMR — hiệu chỉnh moment khi phân phối dịch chuyển | `research/gcmr/` | K0, K1, K2, K3 | K4, K5, K6, K7 |

Thực thi: mọi job chạy trên CPU Kaggle qua launcher [`ops/kq.py`](ops/README.md); job con chạy ngay khi mọi dependency PASS (không chờ hết đợt). Trạng thái: `ops/state_anon.json`; báo cáo: `reports/`.

Kinh nghiệm vận hành kế thừa từ Quantization-AI + HMM-Develop: `experience_faults/`, `experience_good/`, `quy_tac_van_hanh/`, `quy_tac_toi_uu/`, `kinh_nghiem_ke_thua/`.

Ghi chú branch: gói V3.1 đề xuất ba branch `research/{srrg-v1,cisir-v2,gcmr-v3}`; phiên này chỉ được phép đẩy lên `claude/affectionate-heisenberg-dz4158`, nên ba hướng được tách bằng ba thư mục độc lập (không dùng chung code thuật toán, không phụ thuộc liên hướng; chỉ dùng chung hạ tầng `research/shared/jobio.py` và `ops/`).
