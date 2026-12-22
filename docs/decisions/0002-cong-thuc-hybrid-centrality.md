# 0002 — Công thức Hybrid Centrality

- **Trạng thái:** Đã chốt chính thức (đồng bộ Bước 9–10 trên nhánh `paper-test`)
- **Ngày tạo:** 2026-09-04 (Cập nhật đồng bộ Set A/B sạch rò rỉ với `gnn_explainer`: 2026-12-16)
- **Chặn:** Bước 9 (đóng góp nghiên cứu chính)
- **Cấu hình liên quan:** `configs/hybrid_centrality.yaml`

---

## Bối cảnh

Hybrid Centrality là **đóng góp chính** của đề tài. Mục tiêu là kết hợp cấu trúc liên kết mạng truyền thống với trọng số đóng góp chiến thuật do mô hình XAI trích xuất, hỗ trợ đánh giá vai trò cầu thủ trong quá trình phối hợp.

---

## Công thức và Thiết kế Phương pháp luận (D12 đến D17)

### 1. Dạng công thức kết hợp (D14)
$$\text{HybridCentrality}(v) = \alpha \cdot \text{Centrality}_{\text{norm}}(v) + (1 - \alpha) \cdot \text{XAIImportance}_{\text{norm}}(v)$$

- **Chuẩn hóa (D14):** Sử dụng Percentile Rank trên tập cầu thủ đủ điều kiện thi đấu (loại thủ môn do đặc thù vị trí không tham gia chuỗi chuyền bóng thông thường). Thử nghiệm z-score làm phân tích độ nhạy.
- **Hệ số $\alpha$ (D16):** Dò lưới $\alpha \in [0.0, 1.0]$ với bước nhảy 0.05 trên tập A. Tiêu chí chọn $\alpha$: tối đa hóa hệ số tương quan hạng Spearman giữa Hybrid Centrality và chỉ số đe dọa kỳ vọng ($xT$) trên 90 phút, đi kèm ràng buộc độ tin cậy chia đôi (split-half reliability) tối thiểu bằng $0.7 \times \text{max\_reliability}$ trên lưới (đã kiểm chứng bổ sung qua 50 lần chia đôi ngẫu nhiên cân bằng trên Set A). Với nguồn XAI chính thức đã đồng bộ (`gnn_explainer`, `configs/hybrid_centrality.yaml`), giá trị tối ưu đạt $\alpha^* = 0.75$ (được chọn ở 50/50 lần chia đôi ngẫu nhiên, độ lệch chuẩn 0.0).

### 2. Thành phần 1: Centrality truyền thống (D13)
- Tính toán trên mạng chuyền bóng của toàn đội theo từng trận đấu (bao gồm mọi đường chuyền thành công, trọng số cạnh bằng số lần chuyền bóng, khoảng cách = $1 / \text{trọng số}$).
- Chỉ số chính: **Betweenness Centrality**.
- Chỉ số phân tích độ nhạy và đối chứng: **PageRank**, **Eigenvector**, **Closeness**, **In-Degree**, **Out-Degree** và các **Simple Hybrid** (kết hợp Betweenness với số lượng Progressive Passes/90 hoặc Final-Third Passes/90).
- Tổng hợp theo mùa giải bằng trung bình có trọng số theo số phút thi đấu, chỉ tính các trận cầu thủ thi đấu tối thiểu 30 phút.

### 3. Thành phần 2: Điểm quan trọng từ XAI (D12)
- Điểm XAI của mỗi cầu thủ được tính bằng trung bình importance của các cạnh liên thuộc (cả chuyền đi và nhận bóng) trong mỗi lần tham gia pha bóng được giải thích.
- Áp dụng co về trung bình toàn cục (empirical Bayes shrinkage) với tham số $m = 20$ lần tham gia:
  $$\text{XAIImportance}_{\text{shrunk}}(v) = \frac{n_v \cdot \bar{I}_v + m \cdot \bar{I}_{\text{global}}}{n_v + m}$$
- Ngưỡng lọc cỡ mẫu tối thiểu: $n_v \ge 30$ pha bóng được giải thích.
- Bổ sung biến thể triệt tiêu loại bỏ cạnh cuối cùng (last-edge ablation) để kiểm tra tính độc lập với đường chuyền dọn cỗ.

### 4. Thiết kế thực nghiệm và Giao thức hai tầng A/B (D15)
- **Tách biệt với phân chia dự đoán RQ1/RQ2:** Ngoài phân chia chính `Train/Val/Test` (`266 / 57 / 57` trận, `70/15/15`) dùng cho huấn luyện và đánh giá dự đoán (RQ1) + XAI cục bộ (RQ2), bài toán đánh giá cầu thủ cả mùa (RQ3) sử dụng giao thức hai nửa trận đấu rời nhau (`data/splits/hybrid_AB_split.json`):
  - **Tập A (190 trận):** Phân tầng theo 5 nhóm quantile tỉ lệ cú sút ở cấp trận (`seed=42`); bao phủ đủ **20/20 câu lạc bộ** (mỗi CLB xuất hiện từ `12` đến `25` trận; giao với `Train/Val/Test` tương ứng `118 / 36 / 36` trận). Dùng **duy nhất** cho huấn luyện 5-fold cross-fitting nội bộ (`data/splits/set_a_crossfit_5fold.json`), mô hình `full_set_a`, huấn luyện PGExplainer, ước lượng mô hình $xT$, đóng băng $\mu_{\text{global}}$, tìm $\alpha^*$, và khớp hồi quy OLS.
  - **Tập B (190 trận độc lập):** Bao phủ đủ **20/20 câu lạc bộ** (`13` đến `26` trận/CLB; giao với `Train/Val/Test` tương ứng `148 / 21 / 21` trận). Hoàn toàn không tham gia bất kỳ bước chọn $\alpha$, chọn phương pháp hay khớp tham số nào; chỉ dùng để đánh giá mù out-of-sample (Spearman $\rho$, $\Delta R^2_{\text{OOS}}$).
- **Giới hạn mức cầu thủ:** Do chia ở cấp trận trong cùng một mùa giải, `90,76%` cầu thủ đủ điều kiện ở Tập B (`285/314`) cũng xuất hiện ở Tập A; do đó giao thức này là **out-of-sample ở cấp trận đấu (match-disjoint)**, không phải out-of-sample hoàn toàn theo cá nhân cầu thủ. Toàn bộ bằng chứng kiểm toán cho cả 6/6 explainer sạch lưu tại `results/paper/leakage_audit_report.json`.

### 5. Cổng chất lượng giải thích (D17)
- Một thuật toán XAI chỉ được coi là đạt yêu cầu nguồn (`VALIDATED`) cho Hybrid Centrality nếu chênh lệch $(\text{Fidelity}^+ - \text{Fidelity}^-)$ so với explainer ngẫu nhiên (RandomExplainer) qua 5 checkpoint MPNN chính thức đạt Gate D17 (`results/paper/xai_gate_d17_extended.csv`) và không bị suy biến mặt nạ toàn cục.
- Cấu hình chính thức của Bước 9 sử dụng **`gnn_explainer`** (đạt Gate D17 `5/5`, `Delta Fidelity diff = +0.1468`, `zero_mask_fraction = 0.0`). Trạng thái D17 được `scripts/11_run_hybrid_experiment.py` đọc động trực tiếp từ bảng Gate D17, đồng thời gắn cờ phân biệt `VALIDATED` (`gnn_explainer`, `edge_gradient`, `last_edge`), `VALIDATED_D17_DEGENERATE_COLLAPSED` (`pg_explainer` suy biến 59.62% trên EPL Test và 100% trên Set B), và `EXPLORATORY_FAILED_D17` (`progressive_pass`).
- Kết quả ngoài mẫu trên Set B cho thấy `gnn_explainer` ($\alpha^* = 0.75$) đạt $\Delta R^2_{\text{OOS}} = +0.0083$ (95% cluster CI $[-0.0550, 0.0503]$, không có ý nghĩa thống kê), trong khi `Simple Hybrid (Betweenness + ProgressivePasses/90)` đạt $\Delta R^2_{\text{OOS}} = +0.3517$ (95% cluster CI $[0.2873, 0.4464]$). Phát hiện âm tính trung thực này khẳng định độ tin cậy của giao thức và chỉ ra rằng giải thích GNN chưa vượt qua các biến đếm chiến thuật đơn giản ở mức cầu thủ.
