# BÁO CÁO TÁI LẬP GIAI ĐOẠN 3: THỰC THI VÀ KIỂM TOÁN PIPELINE GIẢI THÍCH (XAI) VÀ CROSS-FITTING

**Dự án:** XAI Football — Graph Neural Networks & Explainable AI on Passing Networks  
**Nhánh:** `paper-test`  
- **Mục tiêu:** Khóa giao thức Bước 7–8 (Validation Dev trên `seed 456`, đánh giá chính thức **6 phương pháp XAI × 5 checkpoint MPNN** trên 1.222 đồ thị EPL Test, kiểm định Adebayo và Robustness 5 chế độ nhiễu, đồng bộ `official_test` + `xai_comparison.csv`), đồng thời duy trì giao thức Cross-Fitting Set A/B cho Bước 9.

---

## 1. Thiết kế thực nghiệm: Validation Dev & Đối sánh 6 Phương pháp XAI (5 MPNN Checkpoints)

1. **Xác nhận mô hình & Validation Dev (`scripts/17_xai_reliability_and_benchmark.py --modules V`, `results/paper/xai_dev_validation.csv`):**
   - Dựa hoàn toàn trên kết quả Validation (không chạm tập Test), MPNN dẫn đầu nhóm GNN (`auc_pr = 0.5828 ± 0.0031`), với checkpoint đại diện là `models/paper_mpnn_5seed/456/best_model.pt` (`val_auc_pr = 0.5866`).
   - Trên **200 đồ thị Validation** (100 dương, 100 âm, $E \ge 4$), `PGExplainer` (`lr=0.003, epochs=30`, fit trên 500 đồ thị Train phân tầng) đạt Gate D17 $+0.2516$ (`0.6000` mask suy biến về 0) nhỉnh hơn cấu hình độ nhạy `lr=0.001, epochs=50` ($+0.2389$, `0.5550` mask suy biến) trước khi khóa cấu hình cho Test.
2. **Đánh giá chính thức trên Test (`--modules M5`, `results/paper/xai_gate_d17_extended.csv` & `xai_5seed_by_checkpoint.csv`):**
   - Tập mẫu Test chuẩn hóa: **1.222 đồ thị** cân bằng lớp 1:1 (611 dương, 611 âm, phủ 57/57 trận Test, $E \ge 4$, seed = 42).
   - Chạy đồng bộ cả **6 thuật toán** trên toàn bộ **5 checkpoint MPNN chính thức** (`models/paper_mpnn_5seed/{42,123,456,789,1024}/best_model.pt`):
     1. `gnn_explainer`: Tối ưu mặt nạ cạnh theo đồ thị (`phenomenon`, `target=1`, 50 epochs, `lr=0.02`).
     2. `pg_explainer`: MLP tham số hóa huấn luyện riêng cho từng checkpoint trên 500 đồ thị Train phân tầng (`epochs=30`, `lr=0.003`, `target=1`).
     3. `edge_gradient`: Baseline phụ thuộc mô hình tất định (chuẩn $L_2$ gradient logit theo `edge_attr`).
     4. `progressive_pass`: Heuristic bóng đá (`end_x - start_x`, không phụ thuộc mô hình).
     5. `last_edge`: Heuristic bóng đá gán trọng số 1.0 cho đường chuyền cuối (không phụ thuộc mô hình).
     6. `random`: Baseline ngẫu nhiên đồng đều (trung bình 5 lần chạy).
   - Bộ artifact tham chiếu `official_test` (`results/xai/official/mpnn/official_test/` + `results/tables/official/xai_comparison.csv`) được xuất trực tiếp từ checkpoint chọn theo Validation (`seed = 456`, SHA-256 `69a16fb9...`) cùng `shap_feature_importance.csv` (SHAP trên Random Forest).

---

## 2. Kết quả đối sánh chi tiết 5-Seed, Gate D17, Adebayo & Robustness (Bước 8)

Nguồn dữ liệu: `results/paper/xai_gate_d17_extended.csv` (5 checkpoints × 1.222 đồ thị), `results/paper/xai_parameter_randomization.csv` (1.222 đồ thị × 5 checkpoints), `results/paper/xai_perturbation_reliability.csv` (1.222 đồ thị × 5 checkpoints), và `results/tables/official/xai_comparison.csv` (`OFFICIAL_VERIFIED`, `official_test` `seed = 456`).

| Thuật toán | Fid+ (5-seed Mean ± SD) | Fid− (5-seed Mean ± SD) | $\Delta\text{Fid}$ | Zero-Mask Frac | Cross-seed Cos / Jaccard | Gate D17 vs Random [95% CI trung bình] | Kết luận D17 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `last_edge` | **0.1859 ± 0.0304** | -0.0774 ± 0.0193 | **+0.2633** | 0.0000 | 1.0000 / 1.0000 | **+0.2337** `[+0.2032, +0.2629]` | **PASS** (5/5) |
| `edge_gradient` | 0.1435 ± 0.0364 | **-0.0968 ± 0.0335** | +0.2403 | 0.0000 | 0.8720 / 0.6519 | **+0.2106** `[+0.1828, +0.2380]` | **PASS** (5/5) |
| `pg_explainer` | 0.1592 ± 0.0236 | -0.0671 ± 0.0195 | +0.2264 | **0.5962** | 0.8156 / 0.9206 | **+0.1967** `[+0.1677, +0.2270]` | **PASS** (5/5, *suy biến 59,6%*) |
| `gnn_explainer` | 0.0772 ± 0.0150 | -0.0992 ± 0.0709 | +0.1764 | 0.0000 | 0.8730 / 0.6528 | **+0.1468** `[+0.1236, +0.1697]` | **PASS** (5/5) |
| `progressive_pass` | 0.0014 ± 0.0297 | -0.0081 ± 0.0490 | +0.0095 | 0.0000 | 1.0000 / 1.0000 | -0.0201 `[-0.0439, +0.0042]` | **FAIL** (0/5) |
| `random` | 0.0154 ± 0.0133 | -0.0142 ± 0.0606 | +0.0296 | 0.0000 | 1.0000 / 1.0000 | 0.0000 (Tham chiếu) | **REF** |

### Kiểm định Độ tin cậy Mở rộng (Adebayo & Multi-Perturbation Robustness trên đủ 1.222 đồ thị):
1. **Adebayo Parameter Randomization (1.222 đồ thị × 5 checkpoints):** Khi ngẫu nhiên hóa hoàn toàn trọng số MPNN, `edge_gradient` có độ sụt $\Delta\text{Fid}$ phụ thuộc mô hình lớn nhất (`0.2401 ± 0.0440`) và tương quan thứ hạng mask giữa mô hình đã train và mô hình ngẫu nhiên giảm về **0.1175** (`Jaccard = 0.2791`). Ngược lại, `gnn_explainer` vẫn giữ `cosine = 0.8300 ± 0.0066` (`Jaccard = 0.6608`, Spearman `0.7489`) dù $\Delta\text{Fid}$ giảm `0.1782`, còn độ ổn định nhiễu đầu vào unseeded ở cấp thực thể là **0.3450** (`official_test`, 100 đồ thị).
2. **Suy biến mặt nạ của `PGExplainer` qua 5 seed:** `PGExplainer` đạt Gate D17 5/5 seed nhưng trung bình **59,62% ± 8,86%** mặt nạ suy biến về 0 ($\max w_e \le 10^{-8}$, dao động `44,93%` ở seed `1024` đến `68,82%` ở seed `789`), làm thổi phồng độ ổn định thành `1.0000` dù độ lớn cạnh gần bằng 0.
3. **Multi-Perturbation Robustness (`xai_perturbation_reliability.csv`, 5 chế độ nhiễu):** Trên toàn bộ **1.222 đồ thị × 2 lần lặp qua cả 5 MPNN checkpoints** (và 1.222 đồ thị × 3 lần lặp ở `seed 456`), `gnn_explainer` và `edge_gradient` khá mượt với nhiễu đặc trưng (`cosine >= 0.9678`) nhưng nhạy mạnh với nhiễu cấu trúc: `edge_removal` kéo Jaccard của `gnn_explainer` xuống `0.5398 ± 0.0076`, còn `structure_rewiring` kéo Jaccard của `edge_gradient` xuống `0.4903 ± 0.0280` trong khi `progressive_pass` bất biến `1.0000` dù xác suất dự đoán dịch chuyển `0.1409` (`seed 456`).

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
2. **Dữ liệu thực nghiệm XAI chính thức (5 MPNN Checkpoints & `official_test` `seed = 456`, 1.222 đồ thị / 57 trận test):**
   - `results/paper/xai_dev_validation.csv` (Validation Dev trên 200 đồ thị, không rò rỉ Test)
   - `results/paper/xai_5seed_by_checkpoint.csv` (30 dòng: 5 checkpoints × 6 explainers)
   - `results/paper/xai_gate_d17_extended.csv` & `results/paper/xai_5seed_summary.csv` (tổng hợp 5-seed + Gate D17 + cross-seed mask similarity + Adebayo)
   - `results/paper/xai_parameter_randomization.csv` (Adebayo 5 checkpoints × 1.222 đồ thị)
   - `results/paper/xai_perturbation_reliability.csv` & `results/paper/xai_perturbation_by_seed.csv` (Robustness 5 chế độ nhiễu × 1.222 đồ thị)
   - `results/xai/official/mpnn/official_test/{xai_run_manifest.json,sample_manifest.csv,xai_metrics_by_graph.csv,xai_metrics_summary.csv,sparsity_fidelity_curves.csv,shap_feature_importance.csv}`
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
# 1. Chạy Validation Dev, 5-seed Official XAI, Multi-Perturbation Robustness và làm mới official_test
python scripts/17_xai_reliability_and_benchmark.py --modules V M5 P --workers 8

# 2. Kiểm định Provenance & Gate D17 xuất bảng xai_comparison.csv cho official_test (seed 456)
python scripts/09_evaluate_xai.py --config configs/data.yaml --run-id official_test

# 2b. (Tùy chọn) Chạy lại nhanh đơn checkpoint trên official_test bằng CLI Bước 7
python scripts/08_explain.py --config configs/data.yaml --model-name mpnn --checkpoint models/paper_mpnn_5seed/456/best_model.pt --explainer all --sample-mode official --output-dir results/xai/official/mpnn/official_test

# 3. Huấn luyện 5-fold nội bộ Set A + mô hình full_set_a
python scripts/06d_crossfit_train.py --split-file data/splits/set_a_crossfit_5fold.json --full-split-file data/splits/hybrid_AB_split.json --output-dir models/crossfit_set_a --fold all --epochs 40

# 4. Trích xuất XAI tách biệt Set A (OOF 5-fold) và Set B (từ full_set_a)
python scripts/10_crossfit_explain.py --split-file data/splits/set_a_crossfit_5fold.json --model-dir models/crossfit_set_a --explainer gnn_explainer --output-dir results/xai/paper_clean/gnn_explainer/set_a --output-player-file player_importance_set_a.parquet
python scripts/10_crossfit_explain.py --split-file data/splits/hybrid_AB_split.json --model-dir models/crossfit_set_a --fold-name full_set_a --target-matches-file data/splits/hybrid_AB_split.json --target-split-key set_b --explainer gnn_explainer --output-dir results/xai/paper_clean/gnn_explainer/set_b --output-player-file player_importance_set_b.parquet

# 5. Kiểm toán Gate 0 toàn vẹn rò rỉ dữ liệu trên cả 6/6 explainers
python scripts/audit_phase0_leakage.py
```
