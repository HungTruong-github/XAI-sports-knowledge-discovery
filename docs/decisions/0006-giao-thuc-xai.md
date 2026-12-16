# 0006 — Giao thức thực nghiệm và đánh giá chất lượng XAI

- **Trạng thái:** Đã chốt (nhóm, 2026-11-02; giảng viên có thể xem lại)
- **Ngày tạo:** 2026-11-02
- **Chặn:** Bước 7 và Bước 8
- **Cấu hình liên quan:** `configs/xai.yaml`, `configs/hybrid_centrality.yaml`

---

## Chi tiết các quyết định thực nghiệm XAI

### 1. Phạm vi pha bóng và phân tích độ nhạy (D3)
- Phân tích chính thức sử dụng toàn bộ các play pattern trong bóng đá (bao gồm open-play, tình huống cố định, phản công...).
- Khảo sát open-play thuần túy được thực hiện dưới dạng phân tích độ nhạy (sensitivity analysis) thông qua lọc hậu kiểm trên trường `graph.play_pattern` (loại bỏ From Corner, From Free Kick, From Throw In, From Kick Off, Penalty).
- *Lý do:* Tránh việc phải dựng lại dữ liệu và huấn luyện lại mô hình, duy trì tính nhất quán xuyên suốt pipeline.

### 2. Mục tiêu giải thích (D5)
- Mục tiêu giải thích luôn được cố định là **lớp 1 (có cú sút)** cho mọi đồ thị trên cả GNNExplainer và PGExplainer (`explanation_type="phenomenon"`, `target_class=1`).
- Mọi độ đo Fidelity (Fidelity+, Fidelity-) đều được tính trên xác suất dự đoán của lớp 1.
- *Lý do:* Câu hỏi nghiên cứu của Hybrid Centrality là "cầu thủ đóng góp như thế nào cho khả năng tạo ra cú sút của pha bóng", không phải giải thích tại sao pha bóng thất bại.

### 3. Ngưỡng cắt Subgraph quan trọng (D6)
- **Chính:** Quy tắc tỉ lệ $k = \max(1, \text{round}(0,3 \times E))$.
- **Phụ:** Quét toàn bộ $k$ từ $1$ đến $E - 1$ để vẽ đường cong phân bố Sparsity–Fidelity toàn diện.

### 4. Quy mô và phương pháp lấy mẫu (D7)
- **Validation Dev (XAI Development):** 200 đồ thị trên tập Validation (100 dương, 100 âm, $E \ge 4$) dùng để xác nhận MPNN dẫn đầu Validation (`auc_pr = 0,5828 ± 0,0031`), chọn checkpoint đại diện theo Validation (`seed = 456`, `val_auc_pr = 0,5866`, không rò rỉ Test) và kiểm định độ nhạy siêu tham số PGExplainer trước khi khóa cấu hình.
- **Thực nghiệm chính thức:** Cấu hình `configs/xai.yaml` đặt trần `n_samples: 1500` (750 dương, 750 âm); tuy nhiên tập Test độc lập (57 trận, 3.860 đồ thị thỏa $E \ge 4$) chỉ có **611 đồ thị dương** thỏa ngưỡng, nên mẫu cân bằng $1:1$ chuẩn thức gồm **1.222 đồ thị** (611 dương, 611 âm), phân tầng theo 57 trận đấu và 3 nhóm kích thước (4 cạnh, 5–6 cạnh, $\ge 7$ cạnh). Toàn bộ 6 phương pháp XAI được chạy lặp lại trên **cả 5 checkpoint MPNN chính thức** (`models/paper_mpnn_5seed/{42,123,456,789,1024}/best_model.pt`), đồng bộ với artifact đại diện `official_test` (`seed = 456`).
- *Lý do:* Bảo đảm cân bằng lớp nghiêm ngặt khi đo Fidelity/Sparsity trên toàn bộ tập Test, phản ánh độ bất định giữa 5 lần huấn luyện MPNN độc lập, và khả thi trên CPU.

### 5. Huấn luyện PGExplainer (D8)
- Huấn luyện trên 500 đồ thị tập Train (có từ 4 cạnh trở lên), lấy mẫu phân tầng theo nhãn và kích thước (`lr = 0,003`, `epochs = 30`, `target = 1`) riêng cho từng MPNN checkpoint; đối chứng thêm biến thể `lr = 0,001, epochs = 50` trên Validation (200 đồ thị) để xác nhận hiện tượng bão hòa mask (`zero_mask_fraction`).

### 6. Đánh giá tính ổn định (Stability) & Bền vững đa nhiễu (Robustness, D9)
- **Stability & Benchmark (`tab_gate`, `tab_stability`):** Stability nhiễu đầu vào trong `xai_comparison.csv` đo trên 100 đồ thị (3 lần lặp, $\sigma = 0,01$, không khóa seed explainer) để minh họa biến thiên khởi tạo của GNNExplainer (`0.3450`); phần Benchmark hiệu năng, Determinism Tiers 1–3, Cross-seed 5 MPNN checkpoints và kiểm định Adebayo Parameter Randomization chạy đồng bộ trên **toàn bộ 1.222 đồ thị Test**.
- **Multi-Perturbation Robustness (Bước 8 mở rộng):** Đánh giá toàn bộ 5 phương pháp phi ngẫu nhiên qua **5 chế độ nhiễu** (`node_gaussian_noise`, `pass_coord_perturbation` có tính lại `length` và `sin/cos`, `edge_attr_gaussian_noise`, `edge_removal`, `structure_rewiring`) đồng bộ trên **toàn bộ 1.222 đồ thị Test** (3 lần lặp ở checkpoint đại diện `seed = 456` và 2 lần lặp trên từng checkpoint trong **cả 5 MPNN checkpoints**, lưu tại `results/paper/xai_perturbation_reliability.csv`).
- **Tập mẫu chuẩn & Checkpoint:** Danh sách đồ thị chuẩn khóa checksum tại `results/metadata/official/canonical_xai_samples.json` (`1.222` EPL Test, `1.200` La Liga đồng nhất trên mọi phép thử).

### 7. Chính sách đối với ROAR (D10)
- Thiết lập `roar: false` trong cấu hình và tài liệu hóa dưới dạng hạn chế nghiên cứu do yêu cầu huấn luyện lại hàng trăm lần vượt quá giới hạn tài nguyên tính toán.

### 8. Giao thức Cross-fitting nội bộ Set A và đánh giá mù Set B cho Bước 9 (D11, D15)
- Thay vì cross-fitting 5-fold gộp toàn bộ 380 trận, quy trình chuẩn tách riêng **Set A (190 trận)** và **Set B (190 trận)** trong `data/splits/hybrid_AB_split.json`:
  - **Set A:** Chia 5-fold cross-fitting nội bộ theo trận (`data/splits/set_a_crossfit_5fold.json`, `seed=42`, mỗi fold ~152 train / 38 out-of-fold test, đều tách biệt hoàn toàn với Set B).
  - **Set B:** Giải thích bằng mô hình `full_set_a` huấn luyện 100% trên Set A (kèm val nội bộ 15% trong Set A); `PGExplainer` huấn luyện trên tối đa 500 đồ thị huấn luyện ($E \ge 4$).
- Mỗi trận giải thích tối đa **30 đồ thị** đầu tiên thỏa $E \ge 4$ (`5.700` đồ thị mỗi nửa, đồng nhất trên cả 6 explainer trong `results/paper/leakage_audit_report.json`).

### 9. Cổng chất lượng XAI (D17)
- Một explainer được công nhận có giá trị thông tin nếu chênh lệch $(\text{Fidelity}^+ - \text{Fidelity}^-)$ so với RandomExplainer có khoảng tin cậy 95% bootstrap theo trận nằm hoàn toàn trên 0.
- Nếu không có mô hình nào vượt qua cổng, Hybrid Centrality vẫn được tính toán và công bố kèm nhãn "kết quả thăm dò".
