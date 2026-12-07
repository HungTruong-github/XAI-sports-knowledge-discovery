# BÁO CÁO TÁI LẬP GIAI ĐOẠN 3: THỰC THI VÀ KIỂM TOÁN PIPELINE GIẢI THÍCH (XAI) VÀ CROSS-FITTING

**Dự án:** XAI Football — Graph Neural Networks & Explainable AI on Passing Networks  
**Nhánh:** `feature/08-xai-completion`  
**Ngày hoàn thành:** 2026-11-02  
- **Mục tiêu:** Thực thi kiểm toán thực nghiệm giải thích đồ thị trên mô hình MPNN backbone chính thức, đối sánh các phương pháp giải thích và thẩm định Cổng chất lượng Gate D17 theo Quyết định D17, đồng thời thực hiện giao thức Cross-Fitting 5-fold nội bộ Set A + mô hình `full_set_a` để trích xuất điểm quan trọng cầu thủ sạch rò rỉ giữa Set A (190 trận) và Set B (190 trận).

---

## 1. Thiết kế thực nghiệm và Đối sánh 4 Phương pháp XAI

Thực nghiệm được thực hiện trên tập Test độc lập (57 trận, 3.860 đồ thị hợp lệ có $\ge 4$ cạnh theo Quyết định D2):
- Phương thức lấy mẫu: Stratified Sampling theo Quyết định D7 trên toàn bộ 57 trận test. Trong 3.860 đồ thị hợp lệ có đúng 611 đồ thị dương (có cú sút) và 3.249 đồ thị âm; do đó kích thước mẫu cân bằng tối đa chính thức là **1.222 đồ thị** (611 dương, 611 âm, seed = 42).
- Các thuật toán giải thích:
  1. `gnn_explainer`: Tối ưu hóa mặt nạ cạnh theo cơ chế tối đa thông tin tương hỗ (phenomenon mode, target class = 1).
  2. `pg_explainer`: Mạng tham số hóa MLP học phân phối mặt nạ cạnh có trọng số, tối ưu hóa trên tập huấn luyện (target class = 1).
  3. `random`: Baseline mặt nạ ngẫu nhiên đồng đều (Uniform[0, 1]).
  4. `last_edge`: Heuristic bóng đá gán trọng số 1.0 cho đường chuyền cuối cùng (chuỗi bóng dẫn tới dứt điểm) và 0.0 cho các đường chuyền trước.
  5. Baseline phi đồ thị: SHAP TreeExplainer trên mô hình Random Forest tabular.

---

## 2. Kết quả đối sánh chi tiết và Đánh giá Cổng kiểm soát Gate D17

Nguồn dữ liệu: `results/tables/official/xai_comparison.csv` và `results/tables/official/xai_comparison_manifest.json`  
Trạng thái xác thực: **`OFFICIAL_VERIFIED`** (1.222 đồ thị trên 57 trận test)

| Thuật toán | Số đồ thị | Fidelity+ (mean ± std) | Fidelity- (mean ± std) | $\Delta\text{Fidelity}$ | Sparsity | Stability | Deletion AUC | Insertion AUC | Trạng thái Gate D17 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gnn_explainer` | 1,222 | 0.0492 ± 0.1563 | -0.1116 ± 0.2296 | +0.1608 | 0.6939 | 0.2851 | 0.4041 | 0.4901 | **PASS** (CI hoàn toàn > 0) |
| `pg_explainer` | 1,222 | -0.0125 ± 0.1266 | -0.0493 ± 0.2429 | +0.0368 | 0.6939 | **0.9872** | 0.4892 | 0.4009 | **FAIL** (CI vắt qua 0) |
| `random` | 1,222 | 0.0000 ± 0.1518 | -0.0496 ± 0.2219 | +0.0496 | 0.6939 | — | 0.4451 | 0.4447 | Baseline |
| `last_edge` | 1,222 | **0.1237 ± 0.2329** | **-0.1542 ± 0.1407** | **+0.2779** | 0.6939 | — | **0.4054** | **0.4800** | **PASS** (CI hoàn toàn > 0) |

### Kiểm định thống kê Paired Clustered Bootstrap theo `match_id` cho Gate D17:
- **Phương pháp kiểm định:** Lấy mẫu lại 1.000 lần có hoàn lại theo cụm trận đấu (`cluster_by: match_id`, 57 cụm trận). Trên từng đồ thị được lấy mẫu, tính trực tiếp hiệu số theo cặp:
  $$\Delta_i = (\Delta\text{Fid}_{i, \text{expl}} - \Delta\text{Fid}_{i, \text{rand}})$$
- **Tiêu chí Gate D17:** Khoảng tin cậy 95% cụm của $\text{Mean}(\Delta_i)$ phải nằm hoàn toàn phía trên 0.
- **Kết quả kiểm định:**
  - `gnn_explainer`: Paired Mean = **$+0.1111$**, 95% Cluster CI = **$[+0.0939, +0.1286]$** $\rightarrow$ **PASS**.
  - `pg_explainer`: Paired Mean = **$-0.0128$**, 95% Cluster CI = **$[-0.0306, +0.0049]$** $\rightarrow$ **FAIL**.
  - `last_edge`: Paired Mean = **$+0.2282$**, 95% Cluster CI = **$[+0.2077, +0.2502]$** $\rightarrow$ **PASS**.
- **Kết luận Cổng Gate D17:** **ĐẠT (PASS)**. Cả `last_edge` và `gnn_explainer` đều vượt qua Random Baseline có ý nghĩa thống kê ở mức tin cậy 95% khi xét cụm trận đấu.

### Phân tích ý nghĩa khoa học (RQ2):
1. **Sức mạnh vượt trội của cấu trúc pha bóng cuối (`last_edge`):** Đạt mức tăng $\Delta\text{Fidelity}$ lên tới $+0.2282$ so với ngẫu nhiên. Điều này tái khẳng định trong mạng chuyền bóng, hành động then chốt đưa bóng vào khu vực dứt điểm chi phối dự đoán của mô hình.
2. **Hiệu năng của GNNExplainer trên mẫu lớn:** Khi mở rộng lên quy mô toàn bộ 1.222 đồ thị, GNNExplainer thể hiện năng lực tối ưu mặt nạ cạnh vượt trội rõ rệt so với Random Baseline ($+0.1111$ chênh lệch $\Delta\text{Fid}$, CI $[0.0939, 0.1286]$ hoàn toàn tách rời 0).
3. **Độ ổn định (Stability):** PGExplainer tiếp tục thể hiện tính ổn định gần như tuyệt đối (**0.9872** so với 0.2851 của GNNExplainer), do mạng nơ-ron tham số hóa học được biểu diễn trọng số chung thay vì tối ưu hóa lặp lại dễ rơi vào cực tiểu cục bộ khác nhau của GNNExplainer.

---

## 3. Huấn luyện và Giải thích Out-of-Fold bằng Giao thức Set A / Set B Sạch Rò Rỉ (D11, D15)

Để phục vụ bài toán xây dựng chỉ số Hybrid Centrality (RQ3) mà không vi phạm rò rỉ dữ liệu giữa tập chọn $\alpha^*$ (Set A) và tập đánh giá độc lập (Set B), toàn bộ quá trình huấn luyện MPNN phụ trợ và XAI tuân thủ giao thức **Match-Disjoint Set A / Set B**:
- **Set A (190 trận):** Chia 5-fold cross-fitting nội bộ (`data/splits/set_a_crossfit_5fold.json`); mỗi fold huấn luyện MPNN (kèm val nội bộ 15% theo trận) chỉ trên 129 trận train + 23 trận val của fold đó và giải thích out-of-fold trên 38 trận còn lại trong Set A.
- **Set B (190 trận):** Huấn luyện mô hình `full_set_a` (162 trận train + 28 trận val nội bộ trong Set A) và PGExplainer chỉ trên đồ thị Set A, sau đó giải thích trên 190 trận Set B.
- Toàn bộ quy trình được kiểm toán qua SHA-256 trong `results/paper/leakage_audit_report.json` (`GATE 0 STATUS: PASS` cho cả 6/6 explainer: `pg_explainer`, `gnn_explainer`, `edge_gradient`, `progressive_pass`, `last_edge`, `random`).

### Kết quả huấn luyện Checkpoints `models/crossfit_set_a/`:

| Checkpoint | Trận Train | Trận Val nội bộ | Trận Test OOF | Val AUC-PR | Test AUC-PR | Phạm vi Test |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fold_1` | 129 | 23 | 38 | 0.6126 | 0.5718 | Nội bộ Set A |
| `fold_2` | 129 | 23 | 38 | 0.6221 | 0.5809 | Nội bộ Set A |
| `fold_3` | 129 | 23 | 38 | 0.5537 | 0.5531 | Nội bộ Set A |
| `fold_4` | 129 | 23 | 38 | 0.5502 | 0.5624 | Nội bộ Set A |
| `fold_5` | 129 | 23 | 38 | 0.5775 | 0.5766 | Nội bộ Set A |
| `full_set_a` | 162 | 28 | 190 | 0.5874 | 0.5817 | Đánh giá mù Set B |

### Kết quả giải thích tách biệt Set A / Set B:
- Số đồ thị được giải thích ở mỗi nửa: **5.700 đồ thị** trong Set A (190 trận × tối đa 30 đồ thị/trận thỏa $E \ge 4$) và **5.700 đồ thị** trong Set B, đồng nhất tuyệt đối trên cả 6 explainer (`identical_graph_set_across_explainers_set_a = true`, `set_b = true`).
- Các cột điểm cầu thủ theo Quyết định D12: `player_id`, `mean_importance`, `total_importance`, `mean_importance_no_last`, `total_importance_no_last`.

---

## 4. Danh mục Artifacts đã lưu

1. **Bảng đối sánh XAI và Manifest chính thức:**
   - `results/tables/official/xai_comparison.csv`
   - `results/tables/official/xai_comparison_manifest.json`
2. **Dữ liệu thực nghiệm XAI chính thức (1.222 đồ thị trên 57 trận test):**
   - `results/xai/official/mpnn/official_test/xai_run_manifest.json`
   - `results/xai/official/mpnn/official_test/sample_manifest.csv`
   - `results/xai/official/mpnn/official_test/xai_metrics_by_graph.csv`
   - `results/xai/official/mpnn/official_test/xai_metrics_summary.csv`
   - `results/xai/official/mpnn/official_test/sparsity_fidelity_curves.csv`
   - `results/xai/official/mpnn/official_test/shap_feature_importance.csv`
3. **Mô hình Cross-Fitting Checkpoints Set A (`models/crossfit_set_a/`):**
   - `models/crossfit_set_a/crossfit_train_manifest.json`
   - `models/crossfit_set_a/fold_{1..5}/best_model.pt` và `models/crossfit_set_a/full_set_a/best_model.pt`
4. **Dữ liệu giải thích sạch rò rỉ tách biệt Set A / Set B (cho cả 6 explainers):**
   - `results/xai/paper_clean/<explainer>/set_a/player_importance_set_a.parquet` (5.700 đồ thị, 190 trận Set A)
   - `results/xai/paper_clean/<explainer>/set_b/player_importance_set_b.parquet` (5.700 đồ thị, 190 trận Set B)
   - `results/paper/leakage_audit_report.json` (`GATE 0 STATUS: PASS`)

---

## 5. Lệnh tái lập (Reproducibility Commands)

```bash
# 1. Chạy thực nghiệm XAI chính thức 1.222 đồ thị (test split) với các explainers và SHAP baseline
python scripts/08_explain.py --config configs/data.yaml --model-name mpnn --explainer all --sample-mode official --output-dir results/xai/official/mpnn/official_test

# 2. Đánh giá Cổng kiểm soát Gate D17 với Paired Clustered Bootstrap và xuất bảng đối sánh chính thức
python scripts/09_evaluate_xai.py --xai-dir results/xai/official/mpnn/official_test

# 3. Huấn luyện 5-fold nội bộ Set A + mô hình full_set_a
python scripts/06d_crossfit_train.py --split-file data/splits/set_a_crossfit_5fold.json --full-split-file data/splits/hybrid_AB_split.json --output-dir models/crossfit_set_a --fold all --epochs 40

# 4. Trích xuất XAI tách biệt Set A (OOF 5-fold) và Set B (từ full_set_a)
python scripts/10_crossfit_explain.py --split-file data/splits/set_a_crossfit_5fold.json --model-dir models/crossfit_set_a --explainer gnn_explainer --output-dir results/xai/paper_clean/gnn_explainer/set_a --output-player-file player_importance_set_a.parquet
python scripts/10_crossfit_explain.py --split-file data/splits/hybrid_AB_split.json --model-dir models/crossfit_set_a --fold-name full_set_a --target-matches-file data/splits/hybrid_AB_split.json --target-split-key set_b --explainer gnn_explainer --output-dir results/xai/paper_clean/gnn_explainer/set_b --output-player-file player_importance_set_b.parquet

# 5. Kiểm toán Gate 0 toàn vẹn rò rỉ dữ liệu trên cả 6/6 explainers
python scripts/audit_phase0_leakage.py
```
