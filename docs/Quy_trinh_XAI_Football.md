# Quy trình thực hiện đề tài "Mạng chuyền bóng và phân tích chiến thuật bằng GNN kết hợp XAI"

## 0. Sơ đồ tổng thể pipeline

```
[1] Thu thập dữ liệu (StatsBomb Open Data)
        │
[2] Tiền xử lý & gán nhãn (possession → label sút/bàn thắng)
        │
[3] Xây dựng đồ thị chuyền bóng (possession graph)
        │
[4] Chia tập train/val/test (theo trận, tránh leakage)
        │
[5] Huấn luyện mô hình GNN (Bài toán 1 – Dự đoán)
        │
[6] Đánh giá mô hình dự đoán (metrics + baseline 3 tầng)
        │
[7] Áp dụng XAI trên mô hình đã huấn luyện (Bài toán 2 – Giải thích)
        │
[8] Đánh giá chất lượng XAI (Fidelity, Sparsity, Stability...)
        │
[9] Tính chỉ số Hybrid Centrality (centrality truyền thống + XAI-importance)
        │
[10] Kiểm chứng Hybrid Centrality & trực quan hóa
        │
[11] Tổng hợp kết quả, viết báo cáo/paper
```

Pipeline gồm hai nhánh chính chạy nối tiếp: **nhánh dự đoán** (bước 1–6) tạo ra mô hình GNN đáng tin cậy, và **nhánh giải thích** (bước 7–10) khai thác mô hình đó để tạo ra sản phẩm nghiên cứu chính là chỉ số Hybrid Centrality.

---

## 1. Thu thập dữ liệu (Data Collection)

### 1.1. Nguồn dữ liệu
- **StatsBomb Open Data** — nguồn dữ liệu mở sự kiện chi tiết của StatsBomb (`https://github.com/statsbomb/open-data`), truy xuất qua `statsbombpy==1.22.0`.
- **Tập dữ liệu chính thức (chốt theo [Quyết định 0004](decisions/0004-main-dataset-premier-league-2015-16.md)):**
  - **Tập phát triển chính (Source Domain):** Ngoại hạng Anh (Premier League) mùa giải 2015/2016 (`competition_id: 2`, `season_id: 27`), gồm **380 trận đấu** (760 tệp JSON, 1.313.773 sự kiện thô), **45.365** pha kiểm soát bóng sạch và **45.047** đồ thị PyG sau cắt hậu-sút.
  - **Tập kiểm thử chéo giải (External Target Domain):** La Liga mùa giải 2015/2016 (`competition_id: 11`, `season_id: 27`), gồm **380 trận đấu** (760 tệp JSON, 1.295.354 sự kiện thô), **46.720** pha kiểm soát bóng sạch và **46.480** đồ thị PyG.
- Chi tiết kiến trúc dữ liệu xem [`docs/Nguon_du_lieu_XAI_Football.md`](Nguon_du_lieu_XAI_Football.md).

### 1.2. Công cụ lấy dữ liệu và kiểm soát phiên bản
- Dùng `scripts/00_audit_data.py` kiểm kê danh sách trận đấu và `scripts/01_download_data.py` (gọi module `src/xai_football/data/collect.py`, hỗ trợ `--workers` và retry/backoff) để tải 3 thành phần: `matches`, `events` và `lineups`.
- Mọi tệp JSON gốc được lưu nguyên bản theo cấu trúc `data/raw/{competition_id}/{season_id}/{match_id}.json` và `{match_id}.lineups.json`.

### 1.3. Kiểm soát toàn vẹn và Checksum Manifest
- Sau khi tải, pipeline xuất `results/tables/<run_name>/dataset_inventory.csv`, `collection_report.csv` và manifest mã băm SHA-256 thống nhất tại `results/metadata/official/data_provenance_manifest.json` (khóa `statsbombpy_version`, snapshot timestamps, SHA-256 toàn bộ 760 tệp JSON thô mỗi giải, các tệp `.parquet` trung gian, `graphs.pt` và `splits/*.csv`).
- Toàn bộ chuỗi mã băm được liên kết trực tiếp vào manifest huấn luyện/đánh giá (`experiment_manifest.json`, `run_manifest.json`, `pipeline_audit.json`).

---

## 2. Tiền xử lý dữ liệu và Gán nhãn (Preprocessing & Labeling)

### 2.1. Chuẩn hóa và trích xuất possession sequences
- Chuẩn hóa JSON thô thành bảng phẳng `data/interim/<run_name>/events.parquet` (`src/xai_football/data/canonicalize.py`), giữ toàn bộ sự kiện để suy ra vai trò cầu thủ và thống kê tham chiếu.
- Dùng trường `possession` có sẵn trong StatsBomb để nhóm chuỗi sự kiện (`src/xai_football/data/possession.py`), chỉ giữ các đường chuyền **thành công** (`pass.outcome` rỗng hoặc `'Complete'`) và cú sút (`Shot`) của chính đội kiểm soát bóng (`team.id == possession_team.id`). Các hành động không cấu thành cạnh chuyền như `Carry`, `Dribble`, đường chuyền lỗi và sự kiện của đối phương không đưa vào cạnh đồ thị.

### 2.2. Làm sạch dữ liệu
- Chỉ giữ hai hiệp đấu chính (`period` 1 và 2; loại hiệp phụ/luân lưu).
- Loại bỏ sự kiện thiếu tọa độ hoặc thiếu `recipient_id` (`impute_coordinates: false`, không suy diễn tọa độ để tránh đưa nhiễu vào đồ thị).
- Loại bỏ possession có ít hơn **2 đường chuyền thành công** (`min_passes_per_possession: 2`), đảm bảo mỗi đồ thị có tối thiểu cấu trúc quan hệ đa cạnh/đa nút.

### 2.3. Gán nhãn (Labeling — Đã chốt theo Quyết định 0001)
- **Quy tắc chính thức:** Phân loại nhị phân cấp độ đồ thị (`mode: "possession_level"`, `target: "shot"`): nhãn `1` nếu possession chứa ít nhất một cú sút của đội kiểm soát bóng (`has_shot = 1`); `0` nếu ngược lại.
- **Chống rò rỉ hậu-sút (`truncate_at_first_shot: true`):** Ở Bước 3, mọi đường chuyền xảy ra tại hoặc sau cú sút đầu tiên bị cắt bỏ; possession còn $< 2$ đường chuyền trước cú sút đầu bị loại.
- **Kết quả thực nghiệm và cơ sở lựa chọn (`shot` vs `goal`):** Trên EPL 2015/16, `has_shot` cho tỉ lệ lớp dương **14,26%** (`6.471/45.365` sau Bước 2) và **13,66%** (`6.153/45.047` đồ thị sau cắt hậu-sút Bước 3), cân đối hơn hẳn `goal` (**1,45%**, `654` đồ thị) hay `shot_xg >= 0.15` (**2,39%**). Chi tiết phân tích tác động xem [`docs/decisions/0001-quy-tac-gan-nhan.md`](decisions/0001-quy-tac-gan-nhan.md).

### 2.4. Kiểm định hướng sân và đầu ra Bước 2
- StatsBomb Open Data đã chuẩn hóa sẵn tọa độ sân `120 × 80` theo hướng tấn công về khung thành `x = 120` (`force_flip_misoriented: false`). Hàm `attack_direction_diagnostic()` kiểm chứng tọa độ nhận bóng trung bình của nhóm có sút luôn tiến gần khung thành hơn rõ rệt so với nhóm không sút.
- Đầu ra Bước 2 được ghi xuống `data/interim/<run_name>/{events,possessions,possession_events}.parquet` kèm 16 phép kiểm tra `sanity_checks.csv` và bảng tác động `preprocessing_impact_summary.csv`.

---

## 3. Xây dựng đồ thị chuyền bóng (Graph Construction)

### 3.1. Định nghĩa đỉnh (node) — 8 đặc trưng
- Mỗi đỉnh là một cầu thủ **tham gia possession đó** (chuyền hoặc nhận ít nhất 1 đường chuyền thành công; không đưa `player_id` vào đặc trưng số).
- 8 chiều đặc trưng (`configs/graph.yaml`, `feature_names.json`):
  1. Vai trò chiến thuật one-hot 4 chiều: `is_gk`, `is_df`, `is_mf`, `is_fw` (chế độ chính thức dùng `match_dominant_role` cho phân tích hồi cứu; độ nhạy `starting_roles` đổi 2.110/220.591 nút = `0,96%` và không đổi AUC-PR đáng kể, $p_{\text{Holm}} = 0,299$).
  2. Tọa độ trung bình các lần chạm bóng đã kẹp về sân chuẩn $120 \times 80$ và chuẩn hóa $[0, 1]$: `mean_x_norm`, `mean_y_norm`.
  3. Mức độ tham gia: `passes_made_norm`, `passes_received_norm`.

### 3.2. Định nghĩa cạnh (edge) — 12 đặc trưng (`keep_multi_edge`)
- Mỗi cạnh có hướng biểu diễn một đường chuyền thành công từ người chuyền → người nhận, sắp theo thứ tự thời gian; giữ **đa cạnh có hướng** (`keep_multi_edge: true`, tùy chọn `coalesce_weighted` gộp đa cạnh cùng cặp $(u, v)$ giúp giảm 6,37% số cạnh từ 255.882 xuống 239.594 nhưng không cải thiện hiệu năng).
- 12 chiều đặc trưng cạnh: tọa độ đầu/cuối chuẩn hóa (`start_x_norm`, `start_y_norm`, `end_x_norm`, `end_y_norm`), độ dài (`length_norm`), hướng góc (`angle_sin`, `angle_cos`), độ cao chuyền one-hot (`height_ground`, `height_low`, `height_high`), tiến trình thời gian (`pass_order_norm`, `elapsed_minutes_norm`).

### 3.3. Cắt hậu-sút, kiểm tra toàn vẹn & kết quả kiểm chứng cấu trúc đồ thị
- Mọi đường chuyền sau cú sút đầu tiên đều bị cắt (`truncate_at_first_shot: true`), sau đó giữ các đồ thị còn $\ge 2$ cạnh: tập EPL chính thức thu được **45.047 đồ thị** (`6.153` dương = `13,66%`), `graph_checks.csv` đạt **9/9 PASS**, và `results/tables/official/graph_size_distribution.csv` được xuất trực tiếp từ `graph_index.parquet` sau cắt (trong đó **25.828/45.047 = 57,34%** có $\ge 4$ cạnh; trên tập Test là `3.860/6.646`).
- **Kiểm chứng cấu trúc đồ thị & độ nhạy (`scripts/06e_graph_ablation.py`, 5 seeds, paired cluster bootstrap 10.000 lần trên 57 trận Test):**
  - **Cấu trúc đồ thị vs túi đặc trưng:** `mpnn_full` đạt Test AUC-PR **0,5991 ± 0,0069**; vô hiệu hóa 12 edge features (`mpnn_no_edge_attr`) giảm còn **0,5311** ($\Delta = -0,0681$, $p_{\text{Holm}} = 0,0042$), bỏ message passing (`mpnn_no_message_passing`) còn **0,5240** ($\Delta = -0,0751$, $p_{\text{Holm}} = 0,0042$), và xáo trộn cặp nối `edge_index` (`mpnn_shuffled_edges`) còn **0,5629** ($\Delta = -0,0362$, $p_{\text{Holm}} = 0,0042$). `gatv2_with_edge_attr` đạt **0,3956** ($p_{\text{Holm}} = 0,0042$), còn `mpnn_coalesce_weighted` đạt **0,5969** ($p_{\text{Holm}} = 0,5631$, không khác biệt có ý nghĩa).
  - **Độ nhạy xây dựng đồ thị:** `starting_roles` (**0,6047**), `min_edges_ge_3` (`5.007` đồ thị Test, **0,6059**), `min_edges_ge_4` (`3.860` đồ thị Test, **0,6047**), và `open_play_only` (`3.090` đồ thị Test, **0,6001**) đều cho hiệu năng ổn định.
- Đầu ra chính thức: `data/processed/<run_name>/{graphs.pt,graph_index.parquet,feature_names.json}`, `results/tables/<run_name>/{graph_checks,graph_build_report,graph_size_distribution,graph_ablation_comparison,graph_ablation_significance,graph_sensitivity_comparison}.csv`, và `results/metadata/<run_name>/graph_ablation_manifest.json`.

---

## 4. Chia tập dữ liệu (Data Splitting — Hai giao thức chuẩn hóa theo trận đấu)

- **Nguyên tắc bất biến (chia theo trận đấu):** Mọi phân chia bắt buộc thực hiện theo `match_id`, tuyệt đối không chia ngẫu nhiên theo possession — vì các possession trong cùng trận chia sẻ đội hình, đối thủ và chiến thuật.
- **Giao thức 1 — Dự đoán (RQ1) & Giải thích cục bộ (RQ2) (`scripts/05_make_splits.py`, `configs/split.yaml`):**
  - Chia phân tầng theo tỉ lệ `positive_label_rate` ở cấp trận (`seed=42`): **Train 266 trận (70%) / Val 57 trận (15%) / Test 57 trận (15%)**, tương ứng `31.644 / 6.757 / 6.646` đồ thị (EPL 2015/16).
  - Tập Test (`6.646` đồ thị, trong đó `3.860` đồ thị thỏa $E \ge 4$) giữ nguyên vẹn chỉ dùng cho đánh giá cuối cùng.
- **Giao thức 2 — Đánh giá cấp cầu thủ Hybrid Centrality (RQ3) (`scripts/make_advanced_splits.py`):**
  - Chia 380 trận thành hai nửa rời nhau theo trận (`seed=42`, phân tầng quantile theo tỉ lệ sút): **Set A (190 trận)** và **Set B (190 trận)** (`data/splits/hybrid_AB_split.json`). Cả 20 câu lạc bộ xuất hiện trong hai nửa (Set A: `12..25` trận/CLB; Set B: `13..26` trận/CLB; giao chéo với `Train/Val/Test` lần lượt là `118/36/36` và `148/21/21` — xem `results/tables/official/split_protocols_overview.csv`).
  - **Tách biệt huấn luyện và tham số:** Tập Set A được chia tiếp 5-fold cross-fitting nội bộ (`data/splits/set_a_crossfit_5fold.json`) + mô hình `full_set_a` (`models/crossfit_set_a/`). Toàn bộ quá trình huấn luyện PGExplainer, ước lượng $xT$, đóng băng $\mu_{\text{global}}$, tìm $\alpha^*$ và khớp OLS đều chỉ dùng **Set A**. Tập Set B hoàn toàn độc lập để đánh giá mù out-of-sample ở cấp trận (`results/paper/leakage_audit_report.json` xác nhận `6/6` explainers `PASS`). Do cùng một mùa giải, `90,76%` cầu thủ đủ điều kiện ở Set B (`285/314`) cũng thi đấu ở Set A — nên giao thức là *out-of-sample theo trận đấu*, không phải theo danh tính cầu thủ.

---

## 5. Huấn luyện mô hình dự đoán (Bài toán 1 — `scripts/06_train.py`, `06_train_baselines.py`, `06f_training_audit_and_calibration.py`)

### 5.1. Kiến trúc GNN (Tầng 2)
- **MPNN** (backbone đề xuất: 3 lớp, truyền thông điệp điều kiện hóa theo 12 đặc trưng cạnh `edge_attr`, hidden dim `64`, dropout `0.3`, `mean` pooling, head 2 lớp `[64 -> 32 -> 1]`).
- **GCN, GraphSAGE, GATv2** (backbone đối sánh: 2 lớp, cùng hidden dim `64`, dropout `0.3`, `mean` pooling, không dùng `edge_attr`; bổ sung ablation `gatv2_with_edge_attr` trong `06e_graph_ablation.py` đạt AUC-PR `0.3956` để cô lập vai trò kiến trúc MPNN).

### 5.2. Baseline phi đồ thị (Tầng 3a — `configs/model/baseline_tabular.yaml`)
- **Logistic Regression** (`class_weight="balanced"`, `max_iter=1000`, `LBFGS`), **Random Forest** (`500` cây, `class_weight="balanced"`), và **ANN/MLP** (`[64, 32]`, `StandardScaler` fit trên Train) huấn luyện trên 10 đặc trưng thống kê passing-path (`n_passes`, `n_players_involved`, `sequence_length`, `mean_pass_distance`, `mean_pass_angle`, `duration`, `start_x/y`, `final_x/y`).
- **Kiểm định công bằng giao thức huấn luyện (`06f_training_audit_and_calibration.py`):** Bản sklearn chính thức (`MLPClassifier` dùng early stop nội bộ 10% theo accuracy, loss unweighted) được đối chứng với PyTorch MLP `[64, 32]` khớp hoàn toàn giao thức `configs/train.yaml` (`AdamW lr=1e-3`, `batch_size=64`, `ReduceLROnPlateau`, dừng sớm theo `val_auc_pr` trên 57 trận Validation, cả unweighted BCE lẫn `weighted_bce` `pos_weight ≈ 6.31`). Kết quả qua 5 seed đều tương đương về xếp hạng AUC-PR ($0.6151$ / $0.6155$ so với $0.6117$, $p_{\text{Holm}} = 1.000$; xem `results/tables/official/training_fairness_audit.csv`).

### 5.3. Cấu hình huấn luyện & lựa chọn checkpoint (`configs/train.yaml`)
- **5 seed cố định trên cùng chia tập `266/57/57`:** `[42, 123, 456, 789, 1024]`.
- **Hàm mất mát & tối ưu:** `BCEWithLogitsLoss(pos_weight = n_neg / n_pos ≈ 6.31)` tính duy nhất trên tập Train, `AdamW(lr=0.001, weight_decay=0.0001)`, batch `64`, tối đa `200` epoch (thực nghiệm ablation `06e_graph_ablation.py` chạy tối đa `50` epoch cho kết quả `0.5991 ± 0.0069` vs `0.5945 ± 0.0139`), `ReduceLROnPlateau(patience=10, factor=0.5)` và `EarlyStopping(patience=20)` theo `val_auc_pr`.

---

## 6. Đánh giá mô hình dự đoán & Calibration hậu kiểm (Evaluation — `scripts/07_evaluate.py`, `06f_training_audit_and_calibration.py`)

- **Bộ độ đo:** **AUC-PR** (chỉ số chính dưới mất cân bằng lớp 13,66%), **AUC-ROC**, **Precision / Recall / F1** (ngưỡng tối ưu F1 chọn duy nhất trên Validation), **Brier Score**, **ECE / MCE**, và phân rã Murphy (`Brier = REL - RES + UNC`).
- **Kiểm định thống kê có cụm trận:** Paired cluster bootstrap theo `match_id` ($10.000$ vòng lấy mẫu lại 57 trận Test, trung bình hóa qua 5 seed trong mỗi mẫu) kèm hiệu chỉnh đa kiểm định **Holm–Bonferroni** (`results/tables/official/significance_tests.csv`). MPNN (`0.5945 ± 0.0139`) dẫn đầu nhóm GNN có ý nghĩa ($p_{\text{Holm}} = 0.0042$ so với GraphSAGE `0.5159`, GATv2 `0.4600`, GCN `0.4526`), trong khi chênh lệch với Random Forest (`0.6198`) và ANN (`0.6117`) sau hiệu chỉnh Holm chưa đạt mức $\alpha = 0.05$ ($p_{\text{Holm}} = 0.0588$ và $0.0528$).
- **Calibration hậu kiểm (fit trên Validation → đánh giá trên Test):** `weighted_bce` làm sai lệch độ tin cậy thô (Brier `0.1264–0.1688` ở GNN; PyTorch MLP tăng từ `0.0783` lên `0.1385`, ECE `0.0113 → 0.1966`), và **Temperature Scaling** không khắc phục được phần lệch intercept $\approx \log(\text{pos\_weight})$. **Platt Scaling** fit trên logits Validation đưa toàn bộ xác suất về thang hiệu chuẩn thực (PyTorch weighted MLP: Brier `0.1385 → 0.0780`, ECE `0.0092`; 4 GNN chính thức: Brier `0.1264–0.1688 → 0.0814–0.0950`, ECE `0.0108–0.0193`; 3 biến thể `mpnn_{max,attn,lastedge}`: Brier `0.1256–0.1424 → 0.0795–0.0815`, ECE `0.0089–0.0100`) mà giữ nguyên 100% AUC-PR (`results/tables/official/calibration_comparison.csv`).
- Chọn mô hình tốt nhất trên Validation (`MPNN`) để chuyển sang Bước 7 (Readout & XAI) mà không dùng tập Test trong quá trình chọn kiến trúc.

---

## 7. Áp dụng XAI (Bài toán 2 – Explainability, `scripts/08_explain.py`, `17_xai_reliability_and_benchmark.py`)

### 7.1. Chọn mô hình XAI & Phân tầng Validation / Test
- Chọn **MPNN** làm kiến trúc GNN giải thích dựa hoàn toàn trên kết quả **Validation** (`auc_pr = 0,5828 ± 0,0031`, `auc_roc = 0,8767 ± 0,0056`, `brier = 0,1199 ± 0,0069`, dẫn đầu nhóm GNN; trong 5 checkpoint `models/paper_mpnn_5seed/{42,123,456,789,1024}/best_model.pt` đã đồng bộ sang `experiments/official/mpnn/`, `seed = 456` đạt `val_auc_pr = 0,5866` làm checkpoint tham chiếu `official_test`). Không dùng kết quả Test để chọn mô hình.
- **Validation Dev (`--modules V`):** Kiểm định và khóa cấu hình explainer trên 200 đồ thị Validation (`PGExplainer` fit thuần trên 500 đồ thị Train phân tầng) trước khi đánh giá Test.
- **Official Test (`--modules M5`):** Giải thích đồng bộ 1.222 đồ thị Test EPL (611 dương, 611 âm, $E \ge 4$, phủ trọn 57 trận Test) trên **toàn bộ 5 checkpoint MPNN chính thức**.

### 7.2. Sáu phương pháp giải thích đồng bộ (`configs/xai.yaml`)
- **Học được / Gradient:**
  1. **GNNExplainer**: tối ưu mặt nạ cạnh mềm theo từng possession (`phenomenon`, `target=1`, 50 epochs, `lr=0,02`).
  2. **PGExplainer**: mạng MLP tham số hóa sinh mặt nạ cạnh, huấn luyện 30 epochs trên 500 đồ thị Train phân tầng (`lr=0,003`) cho từng checkpoint MPNN.
  3. **Edge-Gradient**: baseline tất định phụ thuộc mô hình dựa trên chuẩn $L_2$ của gradient logit theo `edge_attr`.
- **Heuristic & Baseline đối chứng:**
  4. **Progressive-Pass**: heuristic bóng đá dựa trên độ tiến bóng dọc sân (`end_x - start_x`).
  5. **Last-Edge**: heuristic gán trọng số 1,0 cho đường chuyền cuối cùng.
  6. **Random Baseline**: mặt nạ ngẫu nhiên phân bố đều (trung bình 5 lần chạy) làm mốc chuẩn cho Gate D17.
- Baseline phi đồ thị bổ trợ: **SHAP TreeExplainer** từ `models.joblib` Random Forest (`seed = 456`) đánh giá trên đúng 1.222 đồ thị Test (`shap_feature_importance.csv`).

### 7.3. Đầu ra & Trực quan hóa
- Mỗi possession xuất subgraph top-$k$ (`k = max(1, round(0,3 * E))`), đường cong `sparsity_fidelity_curves.csv`, bảng gán điểm cầu thủ, và `xai_run_manifest.json` khóa SHA-256 checkpoint & commit Git.

---

## 8. Đánh giá chất lượng & Độ tin cậy XAI (`scripts/09_evaluate_xai.py`, `17_xai_reliability_and_benchmark.py`)

- **Faithfulness & Cổng Gate D17:** Đo `Fidelity+`, `Fidelity−`, `ΔFidelity`, `Sparsity`, `Deletion AUC`, `Insertion AUC`; kiểm định vượt chuẩn **Gate D17** bằng Paired Clustered Bootstrap 1.000 lần theo `match_id` đối chứng với `Random`.
- **Kiểm soát suy biến mask:** Theo dõi tường minh `zero_mask_fraction` ($\max w_e \le 10^{-8}$) và `mean_max_mask` để phát hiện hiện tượng bão hòa mặt nạ của `PGExplainer`.
- **Adebayo Parameter Randomization:** So sánh mask và `ΔFidelity` giữa mô hình đã huấn luyện và mô hình khởi tạo ngẫu nhiên trọng số đồng bộ trên **toàn bộ 1.222 đồ thị × 5 checkpoints**.
- **Stability & Cross-seed Consistency:** Độ ổn định qua seed explainer (`tier1_determinism`), seed huấn luyện PG (`tier2`), Benchmark chi phí CPU, và độ đồng nhất mask qua 5 MPNN checkpoints đồng bộ trên **đủ 1.222 đồ thị Test**.
- **Multi-Perturbation Robustness (`--modules P`):** Đánh giá 5 chế độ nhiễu (`node_gaussian_noise`, `pass_coord_perturbation`, `edge_attr_gaussian_noise`, `edge_removal`, `structure_rewiring`) đồng bộ trên **đủ 1.222 đồ thị** (3 lần lặp ở checkpoint `seed = 456` và 2 lần lặp qua cả 5 MPNN checkpoints).
- **Chuyển giao XAI ngoài giải (La Liga RQ2, `scripts/14_evaluate_cross_league_laliga.py`):** Chạy đủ 6 explainers (`PGExplainer` fit thuần trên 500 đồ thị Train EPL, zero leakage) + Adebayo + Robustness 5 nhiễu qua **5 MPNN checkpoints trên đồng bộ 1.200 đồ thị La Liga 2015/16**.

---

## 9. Tính chỉ số Hybrid Centrality

### 9.1. Thành phần 1 — Centrality truyền thống
- Tính trên đồ thị chuyền bóng tổng hợp (aggregate passing network) của mỗi cầu thủ theo trận hoặc theo mùa giải:
  - Degree centrality (in/out).
  - Betweenness centrality.
  - Closeness centrality.
  - Eigenvector centrality.

### 9.2. Thành phần 2 — XAI-importance score
- Với mỗi cầu thủ, tổng hợp điểm importance mà XAI gán cho các đường chuyền tham gia qua **tất cả các possession được giải thích** (nguồn chính thức theo `configs/hybrid_centrality.yaml` là `gnn_explainer` đạt Gate D17 5/5 MPNN seeds) và áp dụng co rút Empirical Bayes ($m = 20$) về $\mu_{\text{global}}$ đóng băng từ Set A, lọc tối thiểu $\ge 30$ possession và $\ge 90$ phút thi đấu, loại thủ môn (Quyết định D12, D14).

### 9.3. Công thức kết hợp (Quyết định 0002 — đã chốt)
- Chuẩn hóa bằng **Percentile Rank** trên đoạn $[0, 1]$ cho từng thành phần (trên tập cầu thủ đủ điều kiện của từng nửa mùa giải) để tránh ngoại lai và lệch phân phối.
- Kết hợp tuyến tính: `HybridCentrality(α) = α × Rank(Betweenness) + (1 − α) × Rank(XAIImportance)`. Hệ số tối ưu **$\alpha^* = 0,75$** (đồng thuận `50/50` lần chia đôi ngẫu nhiên) được xác định duy nhất trên **Set A (`190` trận)** theo mục tiêu Spearman $\rho(xT/90)$ kèm ràng buộc split-half reliability ($\ge 70\%$), sau đó giữ cố định hoàn toàn khi đánh giá ngoài mẫu trên **Set B (`190` trận)**.

### 9.4. Kiểm chứng Hybrid Centrality
- So sánh **Hybrid Centrality** với **Betweenness thuần**, **PageRank**, **Eigenvector**, **Closeness**, **In/Out-Degree**, và **Simple Hybrid** (Betweenness + Progressive/Final-Third Passes/90).
- Đối chiếu định lượng với các thước đo bóng đá từ sự kiện gốc StatsBomb (`xT/90`, `xA/90`, `Key Passes/90`, `Assists/90`), hồi quy OOS $\Delta R^2$ kèm KTC bootstrap theo cầu thủ và cụm `20` đội bóng, phân tầng theo vị trí (`DF/MF/FW`), và kiểm soát thiên lệch vị trí dọc sân `mean_x` (`xai_spatial_bias_audit.csv`).
- Kết quả thực nghiệm sạch rò rỉ ghi nhận trung thực rằng các explainer học sâu (`GNNExplainer +0,0083`, `Edge-gradient +0,0018`, `PGExplainer -0,1227`) chưa tạo ra mức tăng $\Delta R^2_{\text{OOS}}$ có ý nghĩa thống kê so với Betweenness, đồng thời loại bỏ hoàn toàn kết quả thăm dò rò rỉ cũ (`+0,0786`).

---

## 10. Trực quan hóa & Kết quả đầu ra

- **Bảng xếp hạng cầu thủ** theo Hybrid Centrality (`hybrid_centrality_top_players.csv`, `creative_contribution_top_players.csv`).
- **Passing network & Biểu đồ phân tích** (`results/figures/official/*.png`, `*.svg` và `paper/figures/*.pdf`, `*.png`).
- **Overlay subgraph quan trọng** lên sơ đồ sân bóng $120 \times 80$ (`10_case_study_pitch_plots.png`).
- **Bảng đối sánh hiệu năng** giữa 4 GNN và 3 baseline phi đồ thị (`model_comparison.csv`, `significance_tests.csv`, `graph_ablation_comparison.csv`, `calibration_comparison.csv`).
- **Bảng đối sánh chất lượng XAI** cho toàn bộ 6 explainers qua 5 MPNN checkpoints (`xai_gate_d17_extended.csv`, `xai_perturbation_reliability.csv`, `hybrid_by_explainer_comparison.csv`) và chuyển giao La Liga (`results/cross_league/official_5seed/script14/`).
- Tổng hợp toàn bộ thành báo cáo khóa luận (`docs/thesis/ket_qua_va_thao_luan.md`), bản tổng kết (`docs/Tong_ket_Pipeline_XAI_Football.docx`) và bài báo (`paper/main.tex`).

---

## 11. Đề xuất công cụ & thư viện

| Giai đoạn | Công cụ đề xuất |
|---|---|
| Thu thập dữ liệu | `statsbombpy`, `requests` |
| Xử lý dữ liệu | `pandas`, `numpy` |
| Xây dựng đồ thị | `networkx` (đồ thị centrality truyền thống), `torch_geometric` hoặc `dgl` (đồ thị cho GNN) |
| Huấn luyện GNN | `PyTorch` + `PyTorch Geometric` (hoặc `DGL`) |
| XAI | `torch_geometric.explain` (đã tích hợp GNNExplainer, PGExplainer) |
| Centrality truyền thống | `networkx` |
| Trực quan hóa | `matplotlib`, `mplsoccer` (vẽ sân bóng đá), `plotly` (dashboard tương tác nếu cần) |
| Quản lý thực nghiệm | `mlflow` hoặc ghi log thủ công bằng CSV/JSON có versioning |

---

## 12. Rủi ro & lưu ý khi triển khai

- **Định nghĩa nhãn (2.3)** là quyết định ảnh hưởng dây chuyền đến toàn bộ pipeline — cần chốt sớm và nhất quán, không thay đổi giữa chừng sau khi đã huấn luyện mô hình.
- **Leakage giữa train/test** dễ xảy ra nếu chia theo possession thay vì theo trận — luôn kiểm tra lại danh sách `match_id` trước khi huấn luyện.
- **Mất cân bằng lớp** cần được xử lý nhất quán ở cả bước huấn luyện (loss weighting) lẫn bước đánh giá (ưu tiên AUC-PR, F1 hơn Accuracy).
- **Overfitting của XAI lên nhiễu dữ liệu**: cần luôn kiểm tra Stability (mục 8) trước khi tin tưởng subgraph quan trọng, tránh diễn giải quá mức (over-interpretation) những gì có thể chỉ là nhiễu.
- **Hệ số α trong Hybrid Centrality (9.3)** không nên chọn tùy ý — cần trình bày rõ cách xác định (dò tham số + tiêu chí lựa chọn) để hội đồng không đặt câu hỏi về tính "thủ công, thiếu căn cứ" của công thức.
