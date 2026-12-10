# Nhập môn nghiên cứu Machine Learning (hướng tới NeurIPS)

> Tài liệu tóm tắt cho người mới bắt đầu: nghiên cứu ML là gì, đang có những hướng nào, cần học gì, và cần máy móc ra sao.
> Cập nhật: 12/2026. Các con số (tỉ lệ nhận bài, giá phần cứng…) thay đổi theo từng năm, hãy coi là ước lượng.

---

## Mục lục

1. [Nghiên cứu ML khác gì "làm ML"?](#1-nghiên-cứu-ml-khác-gì-làm-ml)
2. [NeurIPS là gì?](#2-neurips-là-gì)
3. [Các hướng nghiên cứu chính](#3-các-hướng-nghiên-cứu-chính)
4. [Kiến thức cần có](#4-kiến-thức-cần-có)
5. [Phần cứng: cần máy gì, CPU hay GPU?](#5-phần-cứng-cần-máy-gì-cpu-hay-gpu)
6. [Quy trình làm một bài báo](#6-quy-trình-làm-một-bài-báo)
7. [Lộ trình học gợi ý](#7-lộ-trình-học-gợi-ý)
8. [Tài liệu tham khảo](#8-tài-liệu-tham-khảo)
9. [Thuật ngữ nhanh](#9-thuật-ngữ-nhanh)

---

## 1. Nghiên cứu ML khác gì "làm ML"?

| | Kỹ sư ML (ứng dụng) | Nhà nghiên cứu ML |
|---|---|---|
| Câu hỏi | "Dùng mô hình nào để giải bài toán của công ty?" | "Có cách nào **tốt hơn mọi cách đã biết** không? Tại sao nó hoạt động?" |
| Sản phẩm | Hệ thống chạy được | Bài báo khoa học (paper) + code |
| Tiêu chí thành công | Chạy ổn, rẻ, nhanh | **Mới (novel)**, đúng, có ý nghĩa, được hội đồng chấp nhận |

Một bài nghiên cứu thường đóng góp theo một trong các kiểu sau:

- **Phương pháp mới**: thuật toán / kiến trúc mô hình tốt hơn.
- **Lý thuyết**: chứng minh vì sao một phương pháp hoạt động (hoặc không).
- **Phân tích thực nghiệm**: thí nghiệm cẩn thận khám phá một hiện tượng (ví dụ "mô hình học được gì bên trong?").
- **Dữ liệu / benchmark**: bộ dữ liệu hoặc bộ đánh giá mới giúp cả cộng đồng.

---

## 2. NeurIPS là gì?

**NeurIPS** (Conference on Neural Information Processing Systems) là một trong những hội nghị ML uy tín nhất thế giới, cùng nhóm "top" với **ICML** và **ICLR**.

- **Thời gian**: hạn nộp bài thường khoảng **tháng 5**, hội nghị diễn ra vào **tháng 12** hằng năm.
- **Hình thức**: nộp bài trên OpenReview, **phản biện ẩn danh hai chiều** (double-blind: người chấm không biết tác giả và ngược lại).
- **Độ dài**: khoảng **9 trang** nội dung chính (chưa tính tài liệu tham khảo và phụ lục).
- **Tỉ lệ nhận bài**: khoảng **25%** (mỗi năm vài chục nghìn bài nộp).
- **Các track**: Main track (bài chính) và **Datasets & Benchmarks** (bộ dữ liệu, bộ đánh giá). Ngoài ra có các **workshop** — dễ được nhận hơn, rất phù hợp cho bài đầu tay.
- Có **checklist bắt buộc** về tính tái lập (reproducibility), giới hạn của nghiên cứu, tác động xã hội.

> 💡 Mẹo cho người mới: hãy nhắm **workshop của NeurIPS/ICML/ICLR** trước, rồi mới tới main track. Đọc kỹ "Call for Papers" của năm đó vì quy định thay đổi hằng năm.

---

## 3. Các hướng nghiên cứu chính

Dưới đây là các nhóm chủ đề lớn thường gặp tại NeurIPS những năm gần đây. Cột "Tài nguyên GPU" cho biết hướng đó tốn máy đến mức nào — rất quan trọng nếu bạn tự làm với ngân sách nhỏ.

| Hướng | Nói đơn giản là gì? | Tài nguyên GPU |
|---|---|---|
| **Mô hình ngôn ngữ lớn (LLM) & Foundation models** | Huấn luyện, cải tiến các mô hình kiểu ChatGPT/Claude | 🔴 Rất cao (pretrain); 🟡 Vừa (fine-tune nhỏ) |
| **Suy luận (reasoning) & RL cho LLM** | Dạy mô hình "suy nghĩ từng bước", học tăng cường từ phần thưởng (RLHF, RL với đáp án kiểm chứng được) | 🟡–🔴 |
| **Alignment & An toàn AI** | Làm sao để AI làm đúng điều con người muốn, không gây hại | 🟢–🟡 |
| **Interpretability (Giải thích mô hình)** | "Mở hộp đen" xem bên trong mạng nơ-ron học được gì | 🟢–🟡 (làm được trên mô hình nhỏ) |
| **Mô hình sinh (Generative models)** | Diffusion, Flow Matching — sinh ảnh, video, âm thanh | 🟡–🔴 |
| **Đa phương thức (Multimodal)** | Mô hình hiểu cả ảnh + chữ + âm thanh (VLM) | 🟡–🔴 |
| **AI Agents** | Mô hình tự lên kế hoạch, dùng công cụ, thao tác máy tính | 🟡 (thường dùng API) |
| **Efficient ML (ML hiệu quả)** | Nén mô hình (quantization, pruning), MoE, attention nhanh, chạy trên thiết bị yếu | 🟡 |
| **Lý thuyết học sâu & Tối ưu** | Chứng minh toán học: vì sao mạng nơ-ron học được, hội tụ, tổng quát hoá | 🟢 Gần như chỉ cần giấy bút + laptop |
| **Học tăng cường (Reinforcement Learning)** | Tác tử học qua thử–sai (game, robot) | 🟡 (nhiều CPU cho mô phỏng) |
| **Học trên đồ thị (Graph Neural Networks)** | Dữ liệu dạng mạng lưới: phân tử, mạng xã hội | 🟢–🟡 |
| **AI cho khoa học (AI4Science)** | Dự đoán cấu trúc protein, vật liệu, thời tiết, giải PDE | 🟡–🔴 |
| **ML đáng tin cậy (Trustworthy ML)** | Công bằng (fairness), quyền riêng tư (differential privacy), bền vững trước tấn công (robustness) | 🟢–🟡 |
| **Học liên kết (Federated Learning)** | Huấn luyện trên dữ liệu phân tán mà không gom dữ liệu về một chỗ | 🟢–🟡 |
| **Phương pháp xác suất & Bayes** | Đo độ bất định, suy diễn Bayes, quá trình Gauss | 🟢 |
| **Suy luận nhân quả (Causal inference)** | Phân biệt "tương quan" với "nhân quả" | 🟢 |
| **Datasets & Benchmarks** | Xây bộ dữ liệu / bộ đánh giá mới | 🟢–🟡 (tốn công nhiều hơn tốn máy) |

🟢 thấp (laptop / Colab là đủ) · 🟡 vừa (1–8 GPU) · 🔴 rất cao (hàng trăm–nghìn GPU, chủ yếu công ty lớn)

### Chọn hướng thế nào khi mới bắt đầu?

- **Ít GPU** → chọn hướng 🟢: lý thuyết, interpretability trên mô hình nhỏ, phương pháp xác suất, nhân quả, benchmark, efficient ML.
- **Đừng cạnh tranh trực tiếp với Big Tech** về quy mô (ví dụ "pretrain LLM to hơn"). Hãy cạnh tranh bằng **ý tưởng**, **phân tích sâu**, hoặc **góc nhìn mới**.
- Chọn hướng bạn **thật sự tò mò** — một bài báo mất 3–12 tháng.

---

## 4. Kiến thức cần có

Hình dung như một ngôi nhà: **Toán** là móng, **Lập trình** là tường, **Kiến thức ML** là mái, **Kỹ năng nghiên cứu** là nội thất.

### 4.1. Toán học (nền móng — quan trọng nhất)

| Môn | Cần biết những gì | Dùng để làm gì trong ML |
|---|---|---|
| **Đại số tuyến tính** | Vector, ma trận, nhân ma trận, trị riêng/vector riêng, SVD, chuẩn (norm) | Mọi dữ liệu & mô hình đều là ma trận. Attention trong Transformer = nhân ma trận |
| **Giải tích (Calculus)** | Đạo hàm, đạo hàm riêng, gradient, quy tắc chuỗi (chain rule), Jacobian, Hessian | **Backpropagation** chính là quy tắc chuỗi |
| **Xác suất** | Biến ngẫu nhiên, phân phối (Gauss, Bernoulli…), kỳ vọng, phương sai, xác suất có điều kiện, **định lý Bayes** | Mô hình hoá sự không chắc chắn; mô hình sinh, LLM đều là mô hình xác suất |
| **Thống kê** | Ước lượng hợp lý cực đại (MLE), MAP, kiểm định giả thuyết, khoảng tin cậy, bias–variance | Đánh giá kết quả có **thật sự** tốt hơn hay chỉ do may mắn |
| **Tối ưu hoá** | Gradient descent, SGD, Adam, hàm lồi (convex), điều kiện hội tụ, Lagrange | Huấn luyện mô hình = giải bài toán tối ưu |
| **Lý thuyết thông tin** | Entropy, cross-entropy, KL divergence, mutual information | Hàm loss phổ biến nhất (cross-entropy) đến từ đây |
| *(Nâng cao)* Lý thuyết học thống kê | PAC learning, VC dimension, Rademacher complexity, generalization bound | Bắt buộc nếu làm hướng **lý thuyết** |
| *(Nâng cao)* Giải tích hàm, phương trình vi phân, quá trình ngẫu nhiên | SDE, ODE | Cần cho **diffusion / flow matching** |

> 💡 Không cần học hết rồi mới bắt đầu. Học đủ đại số tuyến tính + giải tích + xác suất cơ bản, sau đó **vừa làm vừa học** phần còn thiếu.

### 4.2. Lập trình & công cụ

| Kỹ năng | Mức độ cần | Ghi chú |
|---|---|---|
| **Python** | ⭐⭐⭐ Bắt buộc | Ngôn ngữ chính của ML |
| **NumPy, Pandas, Matplotlib** | ⭐⭐⭐ Bắt buộc | Xử lý số liệu, vẽ biểu đồ |
| **PyTorch** | ⭐⭐⭐ Bắt buộc | Framework phổ biến nhất trong nghiên cứu |
| **JAX** | ⭐ Tuỳ chọn | Phổ biến ở Google/DeepMind |
| **Hugging Face** (transformers, datasets) | ⭐⭐ Rất nên | Tải mô hình/dữ liệu có sẵn |
| **Git, Linux, command line** | ⭐⭐⭐ Bắt buộc | Làm việc với server GPU |
| **Quản lý thí nghiệm** (Weights & Biases, TensorBoard) | ⭐⭐ Rất nên | Ghi lại hàng trăm lần chạy |
| **LaTeX** (Overleaf) | ⭐⭐⭐ Bắt buộc | NeurIPS yêu cầu template LaTeX |
| **C++** | ⭐ Tuỳ hướng | Chỉ cần nếu làm **ML systems / efficient ML** |
| **CUDA / Triton** (lập trình GPU) | ⭐ Tuỳ hướng | Viết kernel tăng tốc (kiểu FlashAttention). Rất có giá trị nhưng **không bắt buộc** cho người mới |
| **Huấn luyện phân tán** (DDP, FSDP, DeepSpeed) | ⭐ Tuỳ hướng | Khi dùng nhiều GPU |

**Về câu hỏi "có cần tối ưu C++ không?"** → Với đa số hướng nghiên cứu: **không**. Hơn 90% nhà nghiên cứu chỉ viết Python/PyTorch; phần tính toán nặng đã được thư viện (viết bằng C++/CUDA) lo. C++/CUDA chỉ trở thành kỹ năng chính khi bạn làm về **hiệu năng hệ thống** (ví dụ: làm cho mô hình chạy nhanh gấp 2 lần).

### 4.3. Kiến thức Machine Learning

Theo thứ tự nên học:

1. **ML cổ điển**: hồi quy tuyến tính/logistic, SVM, cây quyết định, k-means, PCA, overfitting, cross-validation.
2. **Deep learning cơ bản**: perceptron nhiều lớp (MLP), backpropagation, hàm kích hoạt, regularization (dropout, weight decay), batch norm / layer norm.
3. **Kiến trúc**: CNN (ảnh), RNN/LSTM (chuỗi), **Transformer & Attention** (quan trọng nhất hiện nay).
4. **Mô hình sinh**: VAE, GAN, Diffusion, mô hình ngôn ngữ tự hồi quy.
5. **Học tăng cường**: MDP, Q-learning, policy gradient, PPO.
6. **Chuyên sâu theo hướng đã chọn** (đọc paper).

### 4.4. Kỹ năng nghiên cứu (hay bị bỏ qua nhưng rất quan trọng)

- **Đọc paper**: đọc 3 lượt — (1) tiêu đề, abstract, hình; (2) phương pháp & kết quả; (3) chi tiết, toán, phụ lục.
- **Tìm khoảng trống (research gap)**: "Phương pháp này còn hạn chế gì? Giả định nào có thể bỏ?"
- **Thiết kế thí nghiệm**: có **baseline** mạnh, **ablation study** (bỏ từng thành phần để xem cái nào thật sự có tác dụng), chạy **nhiều seed** và báo cáo độ lệch chuẩn.
- **Viết khoa học**: rõ ràng, súc tích, hình minh hoạ tốt. Một ý tưởng hay viết tệ vẫn bị từ chối.
- **Trung thực khoa học**: không "chọn lọc" kết quả đẹp, báo cáo cả hạn chế.
- **Tiếng Anh học thuật**: đọc và viết.

---

## 5. Phần cứng: cần máy gì, CPU hay GPU?

### 5.1. Trả lời nhanh câu hỏi "bao nhiêu % CPU, bao nhiêu % GPU?"

Không có tỉ lệ cố định, nhưng có thể hình dung như sau:

| Góc nhìn | CPU | GPU |
|---|---|---|
| **Khối lượng tính toán khi huấn luyện deep learning** | ~5–10% (đọc dữ liệu, tiền xử lý, điều phối) | **~90–95%** (nhân ma trận, forward/backward) |
| **Ngân sách mua máy (máy tự build cho deep learning)** | ~10–15% | **~50–70%** (phần còn lại: RAM, ổ cứng, nguồn, tản nhiệt) |
| **Hướng lý thuyết / xác suất / nhân quả** | Gần như 100% (laptop thường là đủ) | Ít hoặc không cần |
| **Học tăng cường có mô phỏng** | Cao (nhiều nhân CPU chạy môi trường song song) | Trung bình |

**Tại sao GPU quan trọng vậy?** CPU có vài đến vài chục nhân "thông minh", còn GPU có **hàng nghìn nhân đơn giản** chạy song song — cực hợp với phép nhân ma trận khổng lồ trong mạng nơ-ron. Cùng một việc huấn luyện, GPU thường nhanh hơn CPU **hàng chục đến hàng trăm lần**.

**Thông số quan trọng nhất của GPU là VRAM (bộ nhớ GPU)**, không phải tốc độ. Thiếu VRAM thì mô hình **không chạy được**, còn chậm thì chỉ là chờ lâu hơn.

### 5.2. Quy tắc ước lượng VRAM (rất hữu ích)

Với mô hình có **N tỉ tham số (billion parameters)**:

| Việc cần làm | VRAM cần (xấp xỉ) | Ví dụ: mô hình 7B |
|---|---|---|
| Chạy suy luận (inference), 16-bit | ~2 × N GB | ~14 GB |
| Chạy suy luận, lượng tử hoá 4-bit | ~0,5–0,7 × N GB | ~4–5 GB |
| Fine-tune toàn bộ (full fine-tuning) với Adam | ~16 × N GB **+ activation** | > 110 GB (cần nhiều GPU) |
| Fine-tune bằng **LoRA / QLoRA** | ~0,7–2 × N GB | ~6–16 GB (1 GPU gaming là đủ) |

> Vì sao full fine-tuning tốn ~16 byte/tham số? Phải lưu: trọng số, gradient, và 2 biến trạng thái của Adam — nhiều thứ ở dạng 32-bit.

### 5.3. Các mức cấu hình

| Mức | Dành cho | GPU | CPU | RAM | Ổ cứng |
|---|---|---|---|---|---|
| **0. Miễn phí / gần miễn phí** | Học, thử nghiệm nhỏ | Google Colab, Kaggle Notebooks (GPU miễn phí có giới hạn giờ) | Laptop bất kỳ | 8–16 GB | — |
| **1. Cá nhân nhập môn** | Học deep learning, paper nhỏ, hướng 🟢 | NVIDIA RTX 3060 12GB / 4060 Ti 16GB | 6–8 nhân | 32 GB | SSD NVMe 1 TB |
| **2. Cá nhân nghiêm túc** | Paper workshop/hội nghị ở hướng 🟢–🟡, fine-tune LLM nhỏ | RTX 4090 24GB / RTX 5090 32GB (1–2 card) | 12–16 nhân | 64–128 GB | NVMe 2–4 TB |
| **3. Phòng lab** | Phần lớn paper NeurIPS hướng 🟡 | 4–8 × A100 / H100 (80GB) | 32–64+ nhân (server) | 256 GB – 1 TB+ | NVMe nhiều TB + lưu trữ mạng |
| **4. Quy mô công nghiệp** | Pretrain LLM / foundation model | Hàng trăm – hàng nghìn H100 / B200 | Cụm server | — | — |

**Quy tắc phối hợp linh kiện:**

- **Chọn NVIDIA** (vì hệ sinh thái CUDA). AMD/Apple Silicon dùng được nhưng dễ gặp lỗi tương thích hơn.
- **CPU**: khoảng **4–8 nhân cho mỗi GPU** để kịp nạp dữ liệu; không cần CPU đắt nhất.
- **RAM**: tối thiểu **gấp đôi tổng VRAM**.
- **Ổ cứng**: SSD NVMe — đọc dữ liệu chậm sẽ khiến GPU "ngồi chờ".
- **Nguồn & tản nhiệt**: GPU cao cấp tiêu thụ 300–600W mỗi card.

### 5.4. Lời khuyên thực tế

- **Đừng mua máy đắt ngay.** Bắt đầu với Colab/Kaggle, khi đã biết chính xác mình cần gì thì hãy đầu tư.
- **Thuê GPU đám mây theo giờ** (Lambda, RunPod, Vast.ai, AWS, GCP…) thường rẻ hơn mua máy nếu chỉ cần chạy theo đợt.
- **Xin tài nguyên**: nhiều trường đại học, lab và chương trình hỗ trợ nghiên cứu (cloud credits cho học thuật) cấp GPU miễn phí.
- Trước khi chạy lớn, **luôn thử trên dữ liệu/mô hình nhỏ** để bắt lỗi — tiết kiệm rất nhiều tiền và thời gian.
- Có thể kiểm tra mức sử dụng GPU bằng lệnh:

```bash
nvidia-smi
```

  Nếu "GPU-Util" thường xuyên thấp (< 70%) khi huấn luyện → nút thắt đang ở CPU/ổ cứng (khâu nạp dữ liệu), không phải GPU.

---

## 6. Quy trình làm một bài báo

```
Đọc paper ─► Tìm câu hỏi ─► Thí nghiệm nhỏ ─► Mở rộng & so sánh ─► Viết ─► Nộp ─► Phản biện (rebuttal) ─► Kết quả
 (tuần 1-4)    (tuần 3-6)     (tháng 2-3)        (tháng 3-5)        (2-4 tuần)
```

1. **Tìm hiểu lĩnh vực**: đọc 20–50 paper gần nhất của hướng đã chọn (dùng Google Scholar, arXiv, OpenReview, Semantic Scholar).
2. **Đặt câu hỏi nghiên cứu** cụ thể, kiểm chứng được.
3. **Tái hiện (reproduce) một baseline** — cách tốt nhất để hiểu sâu và có sẵn code.
4. **Thử ý tưởng ở quy mô nhỏ**, thất bại nhanh, sửa nhanh.
5. **Thí nghiệm đầy đủ**: so sánh với baseline mạnh, ablation, nhiều seed.
6. **Viết bài** theo template NeurIPS: Abstract → Introduction → Related Work → Method → Experiments → Conclusion (+ Limitations).
7. **Nộp & phản biện**: sau khi nhận nhận xét của reviewer, có giai đoạn **rebuttal** để trả lời và bổ sung thí nghiệm.
8. **Bị từ chối là bình thường** — sửa theo góp ý và nộp hội nghị tiếp theo (ICLR, ICML, AAAI…).

> 💡 Nên có **người hướng dẫn (advisor/mentor)**. Nghiên cứu một mình rất khó; một người đi trước có thể tiết kiệm cho bạn hàng tháng trời.

---

## 7. Lộ trình học gợi ý

| Giai đoạn | Thời gian (ước lượng) | Nội dung | Kết quả mong đợi |
|---|---|---|---|
| **1. Nền tảng** | 2–4 tháng | Python, NumPy; Đại số tuyến tính, Giải tích, Xác suất cơ bản | Hiểu và tự tính gradient đơn giản |
| **2. ML cơ bản** | 2–3 tháng | ML cổ điển (CS229 hoặc tương đương), scikit-learn | Tự cài đặt hồi quy logistic từ đầu |
| **3. Deep learning** | 3–4 tháng | PyTorch, CNN, Transformer, tự huấn luyện mô hình nhỏ | Tự viết một GPT mini từ đầu |
| **4. Chuyên sâu** | 3–6 tháng | Chọn 1 hướng, đọc paper, tái hiện 1–2 paper | Một repo tái hiện kết quả paper |
| **5. Nghiên cứu** | 6–12 tháng | Làm dự án riêng với mentor | Bài workshop → bài hội nghị |

Tổng cộng thường mất **1,5–3 năm** từ con số 0 đến bài báo hội nghị đầu tiên — điều này hoàn toàn bình thường.

---

## 8. Tài liệu tham khảo

**Toán cho ML**
- *Mathematics for Machine Learning* — Deisenroth, Faisal, Ong (miễn phí online)
- 3Blue1Brown — series "Essence of Linear Algebra" và "Essence of Calculus" (YouTube, trực quan, rất dễ hiểu)
- *Convex Optimization* — Boyd & Vandenberghe (nâng cao)

**Machine Learning & Deep Learning**
- *Dive into Deep Learning* (d2l.ai) — có code, miễn phí, có bản tiếng Việt một phần
- Andrej Karpathy — "Neural Networks: Zero to Hero" (YouTube): tự xây GPT từ đầu
- Stanford CS229 (ML), CS231n (Computer Vision), CS224n (NLP)
- *Deep Learning* — Goodfellow, Bengio, Courville
- *Deep Learning: Foundations and Concepts* — Bishop & Bishop
- *Probabilistic Machine Learning* (2 tập) — Kevin Murphy (miễn phí online)

**Học tăng cường**
- *Reinforcement Learning: An Introduction* — Sutton & Barto (miễn phí online)
- OpenAI Spinning Up

**Theo dõi nghiên cứu**
- arXiv (cs.LG, cs.CL, cs.CV, stat.ML)
- OpenReview — đọc cả bài và **nhận xét của reviewer** (học được rất nhiều về cách bài được đánh giá)
- Papers with Code / Hugging Face Papers

---

## 9. Thuật ngữ nhanh

| Thuật ngữ | Giải thích ngắn |
|---|---|
| **Parameter (tham số)** | Các con số mô hình học được. "7B" = 7 tỉ tham số |
| **Gradient** | Hướng cần chỉnh tham số để giảm lỗi |
| **Backpropagation** | Thuật toán tính gradient cho mạng nơ-ron |
| **Loss function** | Hàm đo mô hình sai bao nhiêu |
| **Epoch** | Một lượt mô hình học qua toàn bộ dữ liệu |
| **Overfitting** | Học thuộc dữ liệu huấn luyện, làm kém trên dữ liệu mới |
| **Baseline** | Phương pháp sẵn có để so sánh |
| **Ablation study** | Bỏ từng phần của phương pháp để xem phần nào có tác dụng |
| **Benchmark** | Bộ dữ liệu/bài kiểm tra chuẩn để so sánh các phương pháp |
| **Fine-tuning** | Huấn luyện thêm một mô hình có sẵn cho nhiệm vụ cụ thể |
| **LoRA** | Cách fine-tune chỉ một phần nhỏ tham số, tiết kiệm VRAM |
| **Quantization** | Lưu tham số bằng ít bit hơn (8-bit, 4-bit) để nhẹ hơn |
| **VRAM** | Bộ nhớ của GPU — thường là giới hạn lớn nhất |
| **Seed** | Hạt giống ngẫu nhiên; chạy nhiều seed để chắc kết quả không do may mắn |
| **Rebuttal** | Giai đoạn tác giả phản hồi nhận xét của người phản biện |
| **Camera-ready** | Bản cuối cùng của bài sau khi được nhận |

---

*Tóm lại:* **Toán vững + Python/PyTorch thành thạo + đọc paper đều đặn + một hướng phù hợp với tài nguyên bạn có.** GPU quan trọng, nhưng **ý tưởng tốt và thí nghiệm cẩn thận** mới là thứ quyết định bài được nhận.
