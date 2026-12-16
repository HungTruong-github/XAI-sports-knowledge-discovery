# KẾ HOẠCH TOÀN DIỆN HOÀN THIỆN NGHIÊN CỨU VÀ VIẾT PAPER — XAI FOOTBALL

- **Trạng thái:** Bản chuẩn thống nhất, đã đồng bộ trực tiếp với mã nguồn repository và bản thảo `paper/main.tex`
- **Mục tiêu:** Hoàn thiện dự án *XAI Sports Knowledge Discovery* thành bản thảo bài báo khoa học đạt chuẩn nộp tạp chí/hội nghị quốc tế (peer-reviewed).
- **Nguyên tắc cốt lõi:** Không chạy thêm mô hình chỉ để tăng số lượng; mọi thí nghiệm bổ sung đều phải trả lời một câu hỏi nghiên cứu cụ thể, kiểm soát chặt chẽ rò rỉ dữ liệu (data leakage), có baseline công bằng, có bằng chứng số liệu lưu vết (manifest + SHA-256) và được báo cáo trung thực bất kể kết quả thuận hay nghịch.

---

## 0. Kiểm toán Hiện trạng & Phạm vi Thực tế trong Repository

Dự án đã xây dựng hoàn chỉnh pipeline 12 bước (kèm 20 checkpoints xuyên giải đấu và ứng dụng web trình diễn). Tuy nhiên, để đáp ứng tiêu chuẩn phản biện đồng cấp quốc tế, cần đối chiếu rõ giữa **tài sản đã sẵn sàng** và **các lỗ hổng thực tế vừa được phát hiện trong mã nguồn**.

### 0.1. Những tài sản thực nghiệm ĐÃ CÓ SẴN và đạt chuẩn paper
1. **Dữ liệu và Đồ thị Possession (`configs/data.yaml`, `configs/graph.yaml`):**
   - StatsBomb Open Data Premier League 2015/16 (`competition_id: 2`, `season_id: 27`, 380 trận): **45.365 possessions** thô sau Bước 2 (`possessions.parquet`) $\rightarrow$ **45.047 đồ thị hợp lệ** sau Bước 3 (`graphs.pt`, loại possession có $< 2$ đường chuyền), chia theo trận `266 / 57 / 57` (`data/splits/`).
   - Mỗi đồ thị gồm **8 node features** và **12 edge features** (`data/processed/official/feature_names.json`).
   - StatsBomb Open Data La Liga 2015/16 (`competition_id: 11`, `season_id: 27`, 380 trận): **46.480 đồ thị** (`configs/data_cross_league_laliga.yaml`).
2. **Hiệu năng 4 GNN $\times$ 5 seeds & Kiểm định cặp (`results/tables/official/model_comparison.csv`, `significance_tests.csv`):**
   - Test AUC-PR (6.646 đồ thị / 57 trận test): Random Forest (`0.6198`), ANN (`0.6117`), **MPNN (`0.5945 ± 0.0139`)**, GraphSAGE (`0.5159`), GATv2 (`0.4600`), GCN (`0.4526`), Logistic Regression (`0.3378`).
   - Kiểm định Holm-Bonferroni (`significance_tests.csv`): Chênh lệch AUC-PR giữa MPNN với RF (`-0.0254`, CI `[-0.0468, -0.0039]`, $p_{\text{Holm}} = 0.0588$) và ANN (`-0.0172`, CI `[-0.0317, -0.0035]`, $p_{\text{Holm}} = 0.0528$) không đạt ngưỡng ý nghĩa $\alpha = 0.05$ sau hiệu chỉnh đa kiểm định.
3. **Thí nghiệm Fairness & Feature Ablation cho Tabular Baselines (`scripts/06c_baseline_feature_ablation.py`):**
   - Kết quả tại `results/tables/official/baseline_feature_ablation.csv`, `rf_permutation_importance.csv`, `final_x_by_label.csv` đã giải trình nguyên nhân RF/ANN đạt điểm cao: gần như toàn bộ lợi thế đến từ cặp tọa độ kết thúc `final_x, final_y` (tỷ lệ rơi vào vòng cấm ở nhãn 1 là **44,62%** so với **4,63%** ở nhãn 0).
   - Khi chỉ giữ `final_x, final_y` (2 đặc trưng), ANN đạt `0.6228` AUC-PR. Khi bỏ `final_x, final_y` (`B_no_final_xy`), AUC-PR của RF tụt từ `0.6198` xuống **`0.2678`** và ANN xuống **`0.2713`**, thấp hơn mọi GNN.
4. **Thí nghiệm Readout Pooling (`scripts/evaluate_readouts.py`, `results/tables/official/readout_comparison.csv`):**
   - Đã chạy 5 seeds cho `mean`, `max`, `attention`, `mean_lastedge`. Biến thể `mpnn_lastedge` đạt Test AUC-ROC `0.8852` (ngang RF `0.8855`) và AUC-PR `0.6464` trên đồ thị 4–5 cạnh.
5. **Kiểm thử ngoài Cross-League RQ1 trên toàn bộ 20 checkpoints (`scripts/16_evaluate_cross_league_all_seeds.py`):**
   - Đã tự kiểm chứng SHA-256 20/20 checkpoint trên test EPL và suy luận zero-shot trên toàn bộ 380 trận La Liga (`results/cross_league/official_5seed/`), phát hiện hiệu năng cả 4 GNN được bảo toàn sang La Liga (không suy giảm có ý nghĩa thống kê).

### 0.2. Trạng thái hiện tại của các hạng mục kỹ thuật (Cập nhật ngày 07/12/2026 trên nhánh `paper-test`)
1. **Vá rò rỉ Set A/B & Cross-Fitting (`[ĐÃ HOÀN TẤT]`):**
   - Đã xóa bỏ hoàn toàn tệp 380 trận cũ `data/splits/crossfit_5fold.json`; chuẩn hóa song song Protocol 1 (`266/57/57`) và Protocol 2 (`hybrid_AB_split.json` 190/190 + `set_a_crossfit_5fold.json`, `split_protocols_{overview,checks}.csv` PASS 4/4, 20/20 CLB xuất hiện ở cả hai nửa).
   - `apply_xai_shrinkage()`, `06d_crossfit_train.py`, `10_crossfit_explain.py` và `11_run_hybrid_experiment.py` khóa hoàn toàn trên Set A và đóng băng sang Set B; `scripts/audit_phase0_leakage.py` xác nhận `GATE 0 STATUS: PASS` cho **cả 6/6 explainers** (`pg_explainer`, `gnn_explainer`, `edge_gradient`, `progressive_pass`, `last_edge`, `random`) tại `results/paper/leakage_audit_report.json`.
2. **Độ tin cậy XAI & Đối chứng `HC-GNNE` vs `HC-PGE` (`[ĐÃ HOÀN TẤT ở Phase 0/1]`):**
   - Kết quả benchmark, determinism, ranking stability 5 seeds, phân tầng $n_{\text{poss}}$, spatial bias audit, Adebayo sanity check và đối chứng đủ 6 explainers đã khóa tại `results/paper/` và `paper/main.tex`.
3. **Hybrid Centrality vs Centrality khác, 50 Split-Halves, Cluster CI & Simple Baselines (`[ĐÃ HOÀN TẤT — Bước 9 hợp nhất]`):**
   - `src/xai_football/centrality/calculator.py` và `scripts/11_run_hybrid_experiment.py` đã bổ sung `PageRank`, `Eigenvector`, `Closeness`, `In/Out-Degree`, `Progressive Passes/90`, `Final-Third Passes/90`, `Simple Hybrid`, 50 lần chia đôi ngẫu nhiên Set A, `20`-team cluster bootstrap CI, độ nhạy 2D $(\alpha, m)$ và phân tầng vị trí `DF/MF/FW`, đồng bộ `source_explainer: "gnn_explainer"` ($\alpha^* = 0.75$) sang `results/tables/official/`.
4. **Graph Structure Ablation & Độ nhạy cấu trúc đồ thị trên MPNN (`[ĐÃ HOÀN TẤT — Phase 3 / Bước 3]`):**
   - Đã triển khai và chạy xong `scripts/06e_graph_ablation.py` (5 seeds, 10 biến thể cấu trúc & độ nhạy, paired cluster bootstrap 10.000 lần trên 57 trận Test) với các bảng kết quả chính thức tại `results/tables/official/graph_ablation_{comparison,significance}.csv` và `graph_sensitivity_comparison.csv`.
5. **Cross-League RQ1 + RQ2 + RQ3 Đồng bộ Đủ 6 Explainers (`[ĐÃ HOÀN TẤT — Bước 10 hợp nhất]`):**
   - `official_5seed` (RQ1: 20 checkpoint) và RQ2 (6 explainers × 5 checkpoints × 1.200 đồ thị) + RQ3 (đủ 6 explainers trên 11.400 đồ thị La Liga, khóa $(\alpha^*, \mu_{\text{global}})$ từ EPL Set A, kiểm định Half A/B 190/190 và đa Centrality/Simple Hybrid) đã hoàn tất và đồng bộ tại `results/cross_league/`.

---

# PHẦN I — XÁC ĐỊNH CÂU CHUYỆN KHOA HỌC

## 1. Mục tiêu và Bộ Câu hỏi Nghiên cứu (Research Questions)

**Tiêu đề định hướng đề xuất:**  
> *From Possession Graphs to Player Contribution: Evaluating the Faithfulness and Utility of Graph Neural Network Explanations in Football*

**Câu hỏi nghiên cứu bao trùm:**  
> *Can explainable graph learning provide reliable and complementary information for evaluating player contributions in football passing networks?*

Câu chuyện khoa học liên kết 4 câu hỏi nghiên cứu thành một chuỗi logic chặt chẽ:

### RQ1 — Graph Representation and Predictive Value
> *Does possession-graph representation capture useful relational information beyond conventional tabular features?*

- **Mục tiêu:**
  - Đối chiếu hiệu năng dự đoán của GNN (MPNN, GraphSAGE, GATv2, GCN) với Tabular Baselines (Random Forest, ANN, Logistic Regression).
  - Xác minh tính công bằng của đầu vào (đặc biệt giải trình vai trò `final_x, final_y` từ `06c_baseline_feature_ablation.py`).
  - Cô lập đóng góp thực sự của node features, 12 edge features, readout pooling và message passing thông qua Graph Structure Ablation.
  - Không tuyên bố GNN thắng mô hình bảng nếu số liệu không hỗ trợ.

### RQ2 — Reliability of Explanations (Micro vs. Macro)
> *How faithful, stable, and computationally scalable are graph explainers on football possession graphs, and does micro-level faithfulness translate to macro-level player ranking reliability?*

- **Mục tiêu:**
  - Đánh giá fidelity ($\text{Fidelity}^+, \text{Fidelity}^-, \Delta\text{Fidelity}$) so với `Random`, `Last-edge` và các baseline heuristic mạnh hơn (Gate D17).
  - Phân biệt rõ *Input-perturbation Stability*, *Inference Determinism*, *Explainer Training-Seed Stability* và *Cross-GNN Stability*.
  - Kiểm tra **Player-level Ranking Stability** khi tổng hợp qua nhiều pha bóng (Spearman $\rho$, Kendall $\tau$, RBO, ICC).
  - Kiểm chứng giả thuyết *"nhiễu vi mô triệt tiêu ở cấp vĩ mô"* (phân tầng $n_{\text{poss}}$ và kiểm tra Spatial Bias).
  - Benchmark thời gian (cả training + inference) và Peak RAM trên cùng phần cứng.
  - Phân biệt rạch ròi giữa *Model Faithfulness* và *Tactical Truthfulness*.

### RQ3 — Incremental and Tactical Value of Player Contribution
> *Does explanation-derived information add reliable and distinct value to traditional passing-network centrality for player evaluation?*

- **Mục tiêu:**
  - So sánh trực tiếp `HC-GNNE`, `HC-PGE`, `HC-LastEdge`, `HC-Random` trên cùng dữ liệu sạch rò rỉ.
  - Chứng minh giá trị gia tăng (Incremental Validity) ngoài Betweenness và ngoài các độ đo mạng khác (`Degree`, `Closeness`, `Eigenvector`, `PageRank`) cũng như **Simple Hybrid Baselines** (`Betweenness + Progressive Passes/90`).
  - Kiểm tra tính trùng lặp (Partial Correlation, VIF) và độ nhạy đa chiều ($\alpha, m, \text{min\_minutes}$).
  - Xác thực giá trị chiến thuật bằng chỉ số/nhãn độc lập không suy ra từ `xT/xA/Key Passes`.

### RQ4 — Zero-Shot Cross-League Generalization
> *To what extent do predictive performance, explanation faithfulness, and Hybrid Centrality utility generalize from the English Premier League to La Liga without target-domain fine-tuning?*

- **Mục tiêu:**
  - Tổng hợp kết quả `scripts/16` (4 GNN $\times$ 5 seeds trên 380 trận La Liga) với chuẩn RQ2 (1.200 đồ thị La Liga) và RQ3 đồng nhất thuật toán XAI đóng băng từ EPL.

---

## 2. Giả thuyết Nghiên cứu (Pre-Registered Hypotheses)

Các giả thuyết cần được khóa trong protocol trước khi chạy thực nghiệm xác nhận (không sửa giả thuyết sau khi xem kết quả):

- **H1:** Dù mô hình bảng có tọa độ điểm cuối (`final_x, final_y`) đạt AUC-PR ngang bằng MPNN, thông tin cấu trúc cạnh và truyền tin trong possession graph vẫn đóng góp năng lực phân biệt độc lập (khi phá cấu trúc cạnh hoặc bỏ `final_x/y`, hiệu năng bị suy giảm có ý nghĩa).
- **H2:** Tồn tại sự đánh đổi (trade-off) rõ rệt giữa *Micro-level Faithfulness* (Gate D17) và *Stability / Scalability* giữa GNNExplainer và PGExplainer, dẫn đến sự khác biệt đo được về độ ổn định xếp hạng và hiệu lực ở cấp cầu thủ.
- **H3:** Thông tin quy gán từ XAI bổ sung phương sai giải thích có ý nghĩa ngoài mẫu ($\Delta R^2_{\text{OOS}} > 0$) vượt trên mạng chuyền bóng truyền thống và các biến đếm đường chuyền đơn giản.
- **H4:** Bảng xếp hạng Hybrid Centrality duy trì tính bền vững (Rank Stability $\rho > 0.85$) trước biến động siêu tham số hợp lý ($\alpha, m, \text{min\_minutes}$).
- **H5:** Các mô hình GNN và khung giải thích đóng băng từ EPL duy trì phần lớn hiệu năng dự đoán và cấu trúc giải thích khi chuyển sang La Liga 2015/16 mà không tinh chỉnh lại trên giải đích.

---

## 3. Đóng góp Kỳ vọng & Ranh giới Tuyên bố

Bài báo giữ **3 đóng góp tập trung, có bằng chứng định lượng bảo vệ**:

1. **Biểu diễn đồ thị & Kiểm toán công bằng (RQ1):** Phân tích thực nghiệm có kiểm soát giải thích vì sao mô hình bảng có thể ngang bằng GNN nhờ đặc trưng cuối pha bóng, đồng thời định lượng phần thông tin quan hệ mà chỉ biểu diễn đồ thị mới nắm bắt được.
2. **Đánh giá độ tin cậy XAI đa cấp độ (RQ2):** Đề xuất quy trình thẩm định XAI từ cấp pha bóng (Gate D17, Parameter Randomization, 3-tier Determinism/Stability, Runtime) lên đến cấp tổng hợp cầu thủ (Player Ranking Stability, $n_{\text{poss}}$ Stratification, Spatial Bias Audit).
3. **Chỉ số Hybrid Centrality & Kiểm định giá trị độc lập (RQ3–RQ4):** Đề xuất khung kết hợp mạng chuyền bóng và điểm XAI kèm Bayesian shrinkage, kiểm chứng Incremental Validity ngoài mẫu trước các độ đo mạng/simple baselines và đánh giá chuyển giao zero-shot sang La Liga.

**Những tuyên bố CẤM viết (trừ khi thực nghiệm mới chứng minh ngược lại):**
- Không viết GNN dự đoán vượt trội hơn RF/ANN.
- Không viết Gate D17 chứng minh lời giải thích *"đúng về mặt chiến thuật bóng đá"* (nó chỉ đo *model faithfulness*).
- Không viết Hybrid Centrality đo *"năng lực cầu thủ toàn diện"* nếu thiếu kiểm chứng độc lập ngoài bộ biến tấn công `xT/xA/KP`.
- Không dùng cụm từ *"leak-free across players"* (chỉ ghi *"strict match-disjoint out-of-sample protocol"*).
- Không viết phương pháp *"tổng quát hóa cho mọi giải đấu bóng đá chuyên nghiệp"* khi chỉ thử mùa 2015/16 ở EPL và La Liga.

---

# PHẦN II — LITERATURE REVIEW VÀ RESEARCH GAP

## 4. Quy trình Systematic Literature Review Tái lập được

Thực hiện tìm kiếm có hệ thống trước khi chốt phần Related Work:

- **Cơ sở dữ liệu:** Google Scholar, Scopus / Web of Science, IEEE Xplore, ACM Digital Library, ScienceDirect, SpringerLink, và arXiv (bắt buộc phân tách rõ bài preprint chưa bình duyệt với bài đã xuất bản peer-reviewed).
- **Cụm từ khóa truy vấn:**
  - `"football" OR "soccer" AND "passing network" AND ("centrality" OR "player evaluation")`
  - `"possession graph" AND "graph neural network" AND ("football" OR "soccer")`
  - `"explainable AI" OR "GNNExplainer" OR "PGExplainer" AND ("sports" OR "football")`
  - `"graph explainability" AND ("faithfulness" OR "stability" OR "fidelity")`
  - `"expected threat" AND "passing network" AND "cross-league"`
- **Quy trình 7 bước:**
  1. Lưu lại ngày tìm kiếm, chuỗi truy vấn, bộ lọc năm/lĩnh vực.
  2. Loại bản trùng lặp (deduplication).
  3. Sàng lọc tiêu đề và abstract theo tiêu chí inclusion/exclusion.
  4. Đọc toàn văn các công trình trực tiếp (ví dụ: *TacticAI*, *Decroos/VAEP*, *Karun Singh/xT*, *Buldú/Passing Networks*, *Pappalardo/PlayeRank*, *Ying et al./GNNExplainer*, *Luo et al./PGExplainer*, *Adebayo et al./Sanity Checks*).
  5. Trích xuất thông tin vào bảng *Literature Matrix* 16 cột (Citation/DOI, Peer-reviewed status, Giải đấu/Mùa, Nguồn dữ liệu, Đơn vị phân tích, Cách dựng đồ thị, Node/Edge features, Model, XAI method, Faithfulness metric, Player evaluation, Baselines, Validation split, Kết quả, Hạn chế, Điểm khác biệt).
  6. Snowballing (truy ngược danh mục tham khảo và bài trích dẫn các công trình trụ cột).
  7. Cập nhật tìm kiếm một lần cuối trước khi submit.
- **Đầu ra lưu tại `docs/research/`:** `literature_matrix.csv` + Bảng đối chiếu trực tiếp 5–10 công trình gần nhất cho Section 2 của paper.

---

# PHẦN III — KIỂM TOÁN DỮ LIỆU, RÒ RỈ VÀ KHẢ NĂNG TÁI LẬP

## 5. Data Audit & Data Dictionary

Xác minh đồng nhất toàn bộ số liệu mô tả dữ liệu từ các artifact gốc trước khi đưa vào Section 3 của paper:

- **Truy xuất nhất quán con số:**
  - Giải thích rõ sự khác biệt giữa `45.365` possessions (`data/interim/official/possessions.parquet`) và `45.047` đồ thị (`data/processed/official/graphs.pt`) do bộ lọc `min_passes_per_possession: 2` (`configs/data.yaml`) và cắt tại cú sút đầu (`truncate_at_first_shot: true`).
  - Xác minh tương ứng cho La Liga (`46.480` đồ thị, 380 trận) và tập Test EPL (`6.646` đồ thị trên 57 trận; `1.222` đồ thị $\ge 4$ cạnh cho Gate D17).
- **Lập Data Dictionary (`docs/research/data_dictionary.csv`):**
  - Liệt kê đầy đủ **8 node features** (`role_GK`, `role_DF`, `role_MF`, `role_FW`, `mean_x`, `mean_y`, `n_passes_made`, `n_passes_received`), **12 edge features** (`start_x`, `start_y`, `end_x`, `end_y`, `length`, `angle_sin`, `angle_cos`, `height_ground`, `height_low`, `height_high`, `order_in_possession`, `elapsed_minutes`) và **10 tabular features** (`configs/model/baseline_tabular.yaml`), ghi rõ thời điểm quan sát để chứng minh không chứa thông tin sau cú sút.

## 6. Leakage Audit & Vá Rò rỉ Cấp Set A/B (Giai đoạn 0 — Bắt buộc làm trước)

Kiểm toán rò rỉ trên đủ 10 điểm kiểm soát: *Possession*, *Match*, *Player*, *Team*, *Season*, *Explainer Training*, *Hyperparameter Tuning*, *Alpha Selection*, *Shrinkage/Normalization*, *Threshold Selection*.

### Công việc sửa code cụ thể để vá lỗ hổng hiện tại:
1. **Sửa `src/xai_football/centrality/calculator.py`:**
   - Thêm tham số `global_mean_override: float | None = None` vào `apply_xai_shrinkage()` để Set B dùng đúng $\mu_{\text{global}}$ tính từ Set A.
2. **Sửa `scripts/06d_crossfit_train.py`:**
   - Thêm `--output-dir` để huấn luyện tách biệt 5-fold MPNN **chỉ trên 190 trận Set A** (`data/splits/set_a_crossfit_5fold.json` $\rightarrow$ `models/crossfit_set_a/fold_{1..5}/`) và huấn luyện 1 model MPNN trên **100% Set A** (`models/crossfit_set_a/full_set_a/`, dùng val nội bộ 15% trong Set A).
3. **Sửa `scripts/10_crossfit_explain.py`:**
   - Sửa dòng 141: thay vì lấy cứng `[:100]` đồ thị đầu, lấy mẫu phân tầng đúng `train_samples: 500` theo `configs/xai.yaml` (Quyết định D8) bằng `stratified_sample()` chỉ từ `train_matches` của fold/Set A.
   - Bổ sung tham số `--seed` và sharding (`--shard-idx`, `--num-shards`) để chạy được cả `gnn_explainer` trên quy mô Set A/B.
4. **Chạy tạo bộ XAI sạch rò rỉ (`Exp 0.1`):**
   - **Set A (190 trận):** Giải thích OOF nội bộ 5 folds của Set A $\rightarrow$ `results/xai/paper_clean/<explainer>/player_importance_set_a.parquet`.
   - **Set B (190 trận):** Nạp model `full_set_a` + explainer train 100% trên Set A, truyền `--target-matches-file data/splits/hybrid_AB_split.json --target-split-key set_b` $\rightarrow$ `results/xai/paper_clean/<explainer>/player_importance_set_b.parquet`.
   - **Kiểm tra overlap cầu thủ:** Xuất báo cáo tỷ lệ cầu thủ xuất hiện ở cả Set A và Set B (`results/paper/leakage_audit_report.json`), xác nhận `train_matches ∩ set_b_matches = ∅` cho cả GNN lẫn PGExplainer.

## 7. Reproducibility Audit & Single Source of Truth

- Mọi lần chạy thực nghiệm cho bài báo phải lưu kết quả tập trung tại `results/paper/` kèm manifest chuẩn (`git_commit`, `dataset_sha256`, `checkpoint_sha256`, `seed`, `hardware`, `runtime_sec`, `command`).
- Tạo một script tổng hợp duy nhất (`scripts/19_build_paper_artifacts.py`) đọc trực tiếp từ file `.csv`/`.json` gốc để sinh toàn bộ các bảng LaTeX/CSV và biểu đồ cho paper, loại bỏ hoàn toàn việc chép tay số liệu sang nhiều file Markdown.
- Bảo đảm tuân thủ giấy phép **StatsBomb Open Data**: không đưa dữ liệu thô vào gói tái lập, chỉ cung cấp scripts tải hợp pháp từ nguồn chính thức, danh sách `match_id`, cấu hình và checksum.

---

# PHẦN IV — THÍ NGHIỆM RQ1: GNN VÀ TABULAR BASELINES

## 8. Kiểm tra Tính công bằng (Fairness) — Tổng hợp phần đã làm

- Bảng đối chiếu đầu vào thực tế giữa 7 mô hình (RF, ANN, LR, MPNN, GraphSAGE, GATv2, GCN):
  - Đã thống nhất cùng target (`has_shot`), cùng horizon (trước cú sút đầu), cùng match split `266 / 57 / 57`, cùng 5 seeds `[42, 123, 456, 789, 1024]`, chọn threshold trên Validation, đánh giá bootstrap cụm trận đấu (10.000 lần).
  - Sử dụng kết quả đã có từ `scripts/06c_baseline_feature_ablation.py` để làm rõ vai trò `final_x, final_y` và cơ chế loãng tín hiệu của Mean Pooling trên GNN.
  - Ghi nhận minh bạch sự bất đối xứng: GCN, GraphSAGE, GATv2 hiện tại không tiếp nhận 12 chiều `edge_attr`, nên cần kiểm chứng thêm ở Mục 9 để tách biệt đóng góp của *Edge Features* với *Message Passing*.

## 9. Graph Structure Ablation Trực tiếp trên MPNN (Cần làm bổ sung)

Tạo mới **`scripts/06e_graph_ablation.py`** chạy đầy đủ 5 seeds trên cùng split `266 / 57 / 57` cho 5 cấu hình:

1. **Full MPNN (`mpnn`):** Đã có (`0.5996 ± 0.0042` AUC-PR).
2. **`mpnn_no_edge_attr`:** Đặt `edge_attr = 0` trong cả train/val/test $\rightarrow$ cô lập đóng góp thuần của 12 edge features.
3. **`mpnn_shuffled_edges`:** Giữ nguyên tập đỉnh, node features và bộ phân phối edge features, nhưng **hoán vị ngẫu nhiên danh sách cặp nối `(u, v)` trong `edge_index`** của từng đồ thị $\rightarrow$ phá vỡ cấu trúc topo liên kết cầu thủ (ai chuyền cho ai) nhưng bảo toàn số đỉnh, số cạnh và phân phối đặc trưng biên.
4. **`mpnn_no_message_passing`:** Bỏ các lớp `MPNNConv`, chỉ dùng MLP trên từng node + Global Mean Pooling $\rightarrow$ kiểm tra vai trò thực sự của việc truyền thông điệp nhiều hop.
5. **`gatv2_with_edge_attr`:** Bật `edge_dim=12` trong `GATv2Conv` (`src/xai_football/modeling/gnn/gat.py`) để đối sánh công bằng với MPNN khi cả hai cùng dùng 12 edge features.
6. **Tabular + Graph Topology (`rf_plus_graphtopo`, `ann_plus_graphtopo`):** Bổ sung các biến cấu trúc tính được trước thời điểm dự đoán (graph density, max degree, clustering coefficient, reciprocity) vào bộ 10 đặc trưng của RF/ANN để kiểm tra giá trị bổ sung của cấu trúc đồ thị.

## 10. Phân tích Thống kê RQ1

- Báo cáo đầy đủ: `Mean ± SD` qua 5 seeds, `95% Clustered Bootstrap CI` theo `match_id` (6.646 đồ thị trong 57 trận test), Paired difference, Effect size và $p$-value đã hiệu chỉnh Holm-Bonferroni.
- **Lưu ý diễn đạt thống kê:** Khi $p_{\text{Holm}} = 0.2728$ giữa MPNN và RF/ANN, diễn đạt chuẩn xác là *"no statistically significant difference was observed at $\alpha = 0.05$"*; hoặc bổ sung kiểm định tương đương **TOST (Two One-Sided Tests)** với biên $\Delta_{\text{eq}} = \pm 0.03$ AUC-PR nếu muốn khẳng định tương đương hiệu năng.

---

# PHẦN V — THÍ NGHIỆM RQ2: ĐỘ TIN CẬY XAI (VI MÔ VS VĨ MÔ)

## 11. Giải quyết Triệt để Mâu thuẫn Gate D17 và PGExplainer

- **Xác minh Gate D17 trên code (`src/xai_football/xai/metrics.py` & `scripts/09_evaluate_xai.py`):**
  - Kiểm định Paired Clustered Bootstrap theo `match_id` (57 cụm trận, 1.222 đồ thị Test) đã chạy đúng về mặt kỹ thuật (`last_edge`: `+0.2282`, PASS; `gnn_explainer`: `+0.1111`, PASS; `pg_explainer`: `-0.0128`, FAIL).
- **Quy tắc minh bạch cho Paper:**
  - Gate D17 là thước đo thẩm định **Model Faithfulness** cho RQ2 và là bộ lọc chuẩn cho RQ3.
  - Vì `pg_explainer` FAIL Gate D17, không được trình bày `HC-PGE` như chỉ số đã được xác thực về faithfulness. Giữ `HC-PGE` ở vai trò **biến thể thăm dò / đối chứng nghịch lý vi mô vs vĩ mô** và đặt cạnh phiên bản đạt chuẩn Gate D17 (`HC-GNNE`).

## 12. Chạy Song song Hybrid Centrality với Toàn bộ Explainers (Trên Set A/B Sạch)

Sử dụng bộ giải thích sạch rò rỉ từ Giai đoạn 0 (`scripts/10_crossfit_explain.py` $\rightarrow$ `scripts/11_run_hybrid_experiment.py`), tạo và đối sánh cùng lúc **4 phiên bản** trên cùng 190 trận Set B:

1. **`HC-GNNExplainer` (`HC-GNNE`):** Biến thể sử dụng explainer đã **PASS Gate D17**.
2. **`HC-PGExplainer` (`HC-PGE`):** Biến thể sử dụng explainer **FAIL Gate D17** nhưng có ổn định đồ thị cao (ghi nhãn rõ *exploratory*).
3. **`HC-LastEdge`:** Baseline heuristic chỉ chấm đường chuyền cuối (PASS D17).
4. **`HC-Random`:** Negative control (gán mặt nạ ngẫu nhiên) để chứng minh tín hiệu thu được không phải do hiệu ứng phép toán trộn $\alpha$ hay shrinkage tạo ra.

## 13. Mở rộng Kiểm định XAI ở Cấp Đồ thị (Gate D17 Extended)

Cập nhật `src/xai_football/xai/explainers.py`, `scripts/08_explain.py`, `scripts/09_evaluate_xai.py` và bổ sung vào script mới **`scripts/17_xai_reliability_and_benchmark.py`**:

- **Bổ sung 2 Stronger Baselines vào bảng Gate D17** (bên cạnh `Random` và `Last-edge`):
  1. `ProgressivePassExplainer`: Chọn các cạnh có độ tịnh tiến $\Delta x = \text{end\_x} - \text{start\_x}$ lớn nhất.
  2. `EdgeGradientExplainer`: Đo độ nhạy gradient $\|\nabla_{\text{edge\_attr}} P(y=1|G)\|_2$ trên từng cạnh.
- **Model Parameter Randomization Sanity Check (Adebayo et al., 2018):**
  - Khởi tạo ngẫu nhiên lại toàn bộ trọng số mô hình MPNN (`randomized_mpnn`) và chạy lại `GNNExplainer`, `PGExplainer` trên 200 đồ thị Test $\rightarrow$ đo tương quan Spearman/Cosine giữa edge mask gốc và edge mask ngẫu nhiên, cùng mức sụt giảm $\Delta\text{Fidelity}$. Xác minh explainer thực sự giải thích tri thức học được của GNN chứ không học thuộc đặc trưng vị trí cạnh.

## 14. Thí nghiệm Đánh giá XAI ở Cấp Cầu thủ (Trọng tâm Kết nối RQ2–RQ3)

Bổ sung vào **`scripts/17_xai_reliability_and_benchmark.py`** gồm 2 thí nghiệm quyết định:

1. **Đo 3 Tầng Determinism/Stability & Player-Level Ranking Stability:**
   - *Tầng 1 (Inference Determinism):* Cùng GNN checkpoint + cùng PGE/GNNE đã chạy, lặp lại 5 lần trên 100 đồ thị $\rightarrow$ đo Jaccard top-k và Cosine mask (kiểm tra xem có đạt `1.0000` không).
   - *Tầng 2 (Explainer Training-Seed Stability):* Cùng 1 GNN checkpoint, train lại PGExplainer với **5 random seeds** (`42, 123, 456, 789, 1024`).
   - *Tầng 3 (Cross-GNN Checkpoint Stability):* Chạy trên **5 seed checkpoints MPNN chính thức** (`experiments/official/mpnn/`).
   - *Tầng 4 (Player-Level Ranking Stability — Giải quyết lỗ hổng logic về Stability `0.2851` vs `0.9872`):* Chạy lặp `GNNExplainer` và `PGExplainer` với **5 random seeds độc lập** trên toàn bộ tập cầu thủ Set B, tính lại điểm cầu thủ có shrinkage ($m=20$) cho mỗi seed. Đo độ nhất quán xếp hạng giữa 10 cặp seed bằng:
     - **Spearman's $\rho$**, **Kendall's $\tau$**, **Top-10 / Top-20 / Top-50 Overlap**, **Rank-Biased Overlap (RBO, $p=0.9$)**, và **Intraclass Correlation Coefficient — ICC(2,1)**.
2. **Kiểm chứng Giả thuyết "Nhiễu Vi mô Tự Triệt tiêu ở Vĩ mô" & Thiên lệch Không gian:**
   - Phân tầng cầu thủ Set B thành 4 nhóm theo số pha bóng tham gia ($n_{\text{poss}}$): `[30–50]`, `[51–100]`, `[101–200]`, `[>200]`. Đo *split-half reliability* (trận chẵn/lẻ) và tương quan tham chiếu cho cả `PGE` và `GNNE` ở từng bậc, đối chiếu giữa $m=20$ và $m=0$ (không shrinkage).
   - **Kiểm tra Spatial Bias:** Tính tương quan giữa `Pure XAI` với tọa độ trung bình trên sân của cầu thủ (`player_mean_x`). Hồi quy kiểm soát `player_mean_x` để xem phần dư (residual XAI) có còn giữ tương quan ý nghĩa với `xA/90` và `Key Passes/90` không — loại trừ giả thuyết PGE chỉ đang hoạt động như bộ đo tọa độ sân.

## 15. Benchmark Hiệu năng Tính toán Công bằng

Tích hợp vào **`scripts/17_xai_reliability_and_benchmark.py`**:
- Chạy trên cùng một tập **500 đồ thị phân tầng** ($\ge 4$ cạnh), ghi rõ thông số phần cứng (CPU, RAM, PyTorch version).
- Đo bằng `time.perf_counter()` và `tracemalloc` + `psutil`:
  - **PGExplainer:** Tách riêng *Training time* (trên 100 và 500 đồ thị × 30 epochs) và *Pure inference time / graph* (`explain_graph`, không tính fidelity metrics).
  - **GNNExplainer:** Đo *Optimization time / graph* (50 epochs).
  - Báo cáo Mean/Median/P95 ms/graph, Throughput (graphs/sec), Peak RAM (MB), và phép ngoại suy có công thức rõ ràng cho 11.400 đồ thị mùa giải.

---

# PHẦN VI — THÍ NGHIỆM RQ3 & RQ4: HYBRID CENTRALITY VÀ CHUYỂN GIAO

## 16. Định nghĩa Khái niệm (Construct Definition)

Xác định rành mạch phạm vi lý thuyết trước khi kiểm định:
- **Construct chính của Hybrid Centrality ($\alpha \in [0, 1]$):** Đo lường **Network-Embedded Threat Enabling** — sự giao thoa giữa *vai trò cầu nối cấu trúc trong mạng chuyền bóng* (Betweenness Centrality) và *mức độ đóng góp dự báo cơ hội dứt điểm do GNN quy gán* (XAI Importance).
- **Phạm vi không đo:** Không thay thế các chỉ số phòng ngự không bóng (pressing, tắc bóng, cản phá), di chuyển không bóng kéo người, hay dứt điểm thuần túy của tiền đạo cắm.

## 17–20. Thí nghiệm Kiểm định Trùng lặp, Incremental Validity, Baselines & Sensitivity

Cập nhật `src/xai_football/centrality/calculator.py` (thêm `nx.pagerank`) và tạo/mở rộng **`scripts/18_hybrid_independent_validation.py`** chạy trên Set A (train/tune) và Set B (evaluate độc lập):

1. **Ma trận Tương quan & Partial Correlation (Mục 17):**
   - Ma trận Spearman/Pearson giữa `Betweenness`, `XAI`, `HC`, `xT/90`, `xA/90`, `Key Passes/90`, `Assists/90`, `Progressive Passes/90`.
   - Tính **Partial Correlation** $\rho(HC, xT/90 \mid \text{Betweenness})$, $\rho(XAI, xT/90 \mid \text{Betweenness})$ và kiểm tra đa cộng tuyến **VIF**.
2. **Incremental Validity mở rộng (Mục 18):**
   - So sánh 5 mô hình OLS (fit trên Set A, đánh giá Out-of-Sample trên Set B, báo cáo OOS $R^2$, Adjusted $R^2$, RMSE, MAE và 95% Bootstrap CI của $\Delta R^2$):
     - *Model A:* $y \sim \text{Betweenness}$
     - *Model B:* $y \sim \text{XAI}$
     - *Model C:* $y \sim \text{Betweenness} + \text{XAI}$ (tách 2 biến riêng để kiểm chứng thông tin từ XAI độc lập với công thức trộn $\alpha$)
     - *Model D:* $y \sim \text{HC}(\alpha^*)$
     - *Model E:* $y \sim \text{Betweenness} + \text{Progressive\_Passes/90}$ (Simple Hybrid Baseline)
   - Kiểm chứng thêm trên biến mục tiêu độc lập (không phải `xt_per_90` dùng để chọn $\alpha^*$).
3. **Baselines cho Hybrid (Mục 19):**
   - So sánh với các centrality **đã tính sẵn trong `calculator.py`** (`degree_in`, `degree_out`, `closeness`, `eigenvector`) + `pagerank`, cùng với:
     - `Equal-weight Hybrid` ($\alpha = 0.50$).
     - **Simple Hybrid Baselines (SHB):** `alpha * Rank(Betweenness) + (1 - alpha) * Rank(Progressive_Passes/90)` và `Rank(Final_Third_Passes/90)` (tìm $\alpha$ trên Set A theo đúng quy trình như HC để so sánh công bằng).
4. **Sensitivity 2D & Robustness (Mục 20):**
   - Lưới 2D: $\alpha \in [0.10, 0.90]$ (bước `0.10`), $m \in \{0, 5, 10, 20, 40, 80\}$, ngưỡng phút `{90, 450, 900}`, chuẩn hóa `percentile_rank` vs `z-score`, và thay đổi XAI nguồn (`GNNE` vs `PGE`). Báo cáo độ ổn định xếp hạng ($\rho, \tau$, Top-20 overlap).

## 21. Kiểm định Giá trị Chiến thuật Độc lập (Tactical Validation)

Ưu tiên triển khai theo **Hướng B + Hướng C** (tận dụng tối đa dữ liệu thực tế có sẵn và nguồn khách quan, bổ sung **Hướng A** nếu tiếp cận được chuyên gia bóng đá):

- **Hướng B — Independent Tactical Metrics & External Benchmarks:**
  - Trích xuất từ StatsBomb (`events.parquet` & raw JSON) các chỉ số **không dùng để dựng đồ thị hay tạo nhãn cú sút**: `progressive_passes_per_90`, `final_third_passes_per_90`, `deep_progressions_per_90`, `ball_recoveries_per_90`, `pressures_per_90`.
  - Đối chiếu bảng xếp hạng Top 20/30 cầu thủ toàn mùa (hoặc Set B) với **bình chọn độc lập bên ngoài không liên quan tới mô hình**: danh sách *PFA Premier League Team of the Year 2015/16* (và danh sách đề cử cầu thủ xuất sắc nhất mùa giải PFA), tính Recall@20 và Precision@20 so với `Betweenness` thuần và `Creative Score`.
- **Hướng C — Case Studies có Quy tắc Chọn Không Thiên vị (2×2 Quadrant):**
  - Phân nhóm cầu thủ Set B theo 4 góc phần tư (`High/Low xT` $\times$ `High/Low HC`), đặc biệt trích xuất top cầu thủ thuộc nhóm **High HC / Low Key-Pass** và **High Creative / Low HC** theo đúng quy tắc thứ hạng (không cherry-pick) và đối chiếu trực tiếp với diễn biến pha bóng thực tế.
- **Hướng A (Tùy chọn nếu có điều kiện):** Nếu mời được $\ge 2$ HLV/chuyên viên phân tích bóng đá đánh giá mù các tình huống/cầu thủ (ẩn điểm HC, đo Cohen's $\kappa$ hoặc Fleiss' $\kappa$), bổ sung như bằng chứng tăng cường; nếu chưa có điều kiện, giữ ở mức Limitation rõ ràng trong Section 8.

## 22. Đồng bộ Cross-League Evaluation (EPL $\rightarrow$ La Liga 2015/16 — RQ4)

- Giữ nguyên bộ kết quả chuẩn **20 checkpoints** RQ1 từ `scripts/16_evaluate_cross_league_all_seeds.py` (`results/cross_league/official_5seed/`).
- **Sửa `scripts/14_evaluate_cross_league_laliga.py`:**
  - **RQ2 La Liga:** Mở rộng mẫu từ 150 lên **1.200 đồ thị phân tầng** trên La Liga (tương xứng mẫu EPL) để kiểm định Gate D17 ngoài miền.
  - **RQ3 La Liga:** Thay hàm `extract_player_xai_scores_fast()` (đang dùng `Last-edge`) bằng đúng mô hình **PGExplainer và GNNExplainer đóng băng hoàn toàn từ EPL Set A** (không train/fine-tune lại trên La Liga; dùng $\alpha^*$ và $\mu_{\text{global}}$ đóng băng từ EPL), kiểm định tương quan ngoài miền và phân tích Domain Shift (sự khác biệt kích thước đồ thị, mật độ chuyền bóng, tỷ lệ dương giữa EPL và La Liga).
- Đồng bộ lại toàn bộ tài liệu `docs/research/CROSS_LEAGUE_EVALUATION.md` loại bỏ hoàn toàn các phân tích cũ dựa trên số liệu RQ1 không tái lập được và RQ3 dùng `Last-edge`.

---

# PHẦN VII — KẾ HOẠCH THỐNG KÊ & MA TRẬN BẰNG CHỨNG

## 23–24. Statistical Analysis Plan & Ma trận Ánh xạ Tuyên bố (Claims-to-Evidence)

- **Đơn vị lấy mẫu lại (Clustering Unit):** Mọi kiểm định trên đồ thị (RQ1, RQ2) bắt buộc dùng **Paired Clustered Bootstrap theo `match_id`** (không xem 6.646 đồ thị hay 1.222 đồ thị là quan sát độc lập). Mọi kiểm định cấp cầu thủ (RQ3) dùng bootstrap theo cặp trên quần thể cầu thủ Set B (sau khi lọc `minutes >= 90`, `n_poss >= 30`, loại thủ môn trước khi tính percentile).
- **Chuẩn báo cáo:** Mọi kết quả đều trình bày đủ *Point Estimate + 95% CI + Effect Size + Số mẫu độc lập thực tế ($N_{\text{matches}}$ hoặc $N_{\text{players}}$) + Hiệu chỉnh đa kiểm định (Holm-Bonferroni)*.

### Ma trận Ràng buộc Tuyên bố Khoa học (Claims-to-Evidence)

| Nhận định dự kiến trong Paper | Điều kiện số liệu bắt buộc để khẳng định | File bằng chứng (`results/paper/`) | Kịch bản viết thay thế nếu số liệu KHÔNG ủng hộ |
| :--- | :--- | :--- | :--- |
| MPNN ngang bằng RF/ANN và sự chênh lệch nằm ở tọa độ `final_x/y`. | $p_{\text{Holm}} > 0.05$; RF bỏ `final_x/y` tụt xuống `< 0.30`. | `model_comparison.csv`, `baseline_feature_ablation.csv` | Số liệu đã xác nhận; dùng diễn đạt thận trọng (chưa có bằng chứng khác biệt / TOST). |
| Cấu trúc liên kết đồ thị đóng góp thực sự cho MPNN. | `MPNN Full` > `MPNN Shuffled Edges` & `No MP` (95% CI > 0). | `mpnn_graph_ablation.csv` | Nếu `Shuffled` ngang `Full`, thừa nhận MPNN chủ yếu học tập hợp cạnh (bag-of-edges) chứ chưa tận dụng mạnh topo. |
| GNNE pass D17 nhưng có khác biệt stability cấp cầu thủ so với PGE. | D17 CI > 0; Benchmark Time/RAM; Player Ranking $\rho, \tau$, RBO. | `xai_gate_d17_extended.csv`, `player_level_ranking_stability.csv` | Nếu GNNE có Ranking Stability cao ($\rho > 0.85$), dùng luôn `HC-GNNE` làm mô hình chính và bỏ giả thuyết GNNE không ổn định cấp cầu thủ. |
| Nhiễu vi mô của PGE tự triệt tiêu ở cấp vĩ mô khi tăng $n_{\text{poss}}$. | Split-half & tương quan tăng đơn điệu theo $n_{\text{poss}}$; residual XAI sau khi khử `player_mean_x` vẫn có ý nghĩa. | `micro_macro_stratification.csv` | Nếu tín hiệu biến mất sau khi khử `player_mean_x`, báo cáo trung thực PGE chủ yếu đang nắm bắt thiên lệch không gian sân bóng. |
| Hybrid Centrality có giá trị gia tăng độc lập trên đơn vị thống kê đơn giản. | OOS $\Delta R^2 > 0$ (CI > 0); vượt `PageRank`, `Eigenvector`, và `Betw + ProgPass/90`. | `hybrid_incremental_validity_extended.csv`, `hybrid_vs_all_centralities_and_shb.csv` | Nếu `Betw + ProgPass/90` ngang `HC`, định vị đóng góp của XAI ở khả năng giải thích truy vết từng pha bóng chứ không phải chỉ số tổng hợp cao hơn. |

---

# PHẦN VIII — CẤU TRÚC BÀI BÁO & QUY MÔ BẢNG/HÌNH HỢP LÝ

## 25. Cấu trúc Bài báo (Chuẩn Journal / Full Paper)

1. **Title & Abstract:** Chốt cuối cùng sau khi khóa toàn bộ số liệu tại `results/paper/`.
2. **1. Introduction:** Bối cảnh $\rightarrow$ Hạn chế của event aggregates & passing networks thuần $\rightarrow$ Khoảng trống từ Literature Review $\rightarrow$ Câu hỏi RQ1–RQ4 $\rightarrow$ Tóm tắt 3 đóng góp.
3. **2. Related Work:** Passing networks & Player valuation; Graph learning in football; Graph XAI & Reliability; Research Gap & Comparison Table (5–10 bài gần nhất).
4. **3. Data and Possession Graph Formulation:** StatsBomb Open Data EPL & La Liga (2015/16), giấy phép dữ liệu, quy tắc cắt cú sút đầu (`45.365` $\rightarrow$ `45.047`), 8 node + 12 edge features, Match-level splitting & Leak-free Set A/B protocol.
5. **4. Methodology:** Tabular & GNN backbones; GNNExplainer/PGExplainer & Sanity checks; Công thức Hybrid Centrality, Bayesian shrinkage ($m=20$), Percentile pre-filtering và Statistical Analysis Plan.
6. **5. Experimental Results:**
   - 5.1. RQ1: Predictive Performance, Feature Ablation & Graph Structure Ablation.
   - 5.2. RQ2: Gate D17, Parameter Randomization, Runtime Benchmark & Player-Level Ranking Stability (Micro vs. Macro).
   - 5.3. RQ3: `HC-GNNE` vs `HC-PGE` vs Simple Hybrid Baselines, Incremental Validity, Sensitivity & Independent Tactical Validation.
   - 5.4. RQ4: Zero-Shot Cross-League Transfer (EPL $\rightarrow$ La Liga 2015/16).
7. **6. Discussion:** Lý giải vì sao RF/ANN ngang GNN; Nghịch lý Micro-Fidelity vs Macro-Utility; Ý nghĩa thực tiễn khi lựa chọn mô hình XAI trong Sports Analytics; Khi nào không nên dùng GNN/HC.
8. **7. Limitations & Threats to Validity:** Phạm vi một mùa 2015/16, thiếu dữ liệu tracking không bóng, tính chất match-disjoint (overlap cầu thủ A/B), chi phí tính toán ROAR (chưa chạy), giới hạn của expert evaluation.
9. **8. Conclusion & Future Work:** Trả lời trực tiếp từng RQ và hướng mở rộng đa mùa giải / spatio-temporal tracking.

## 26. Quy mô Bảng và Hình Chuẩn (Tránh quá tải trang)

Tinh gọn thành **6 Hình chính + 7 Bảng chính** trong thân bài (các bảng chi tiết còn lại đưa vào *Supplementary Material / Appendix*):

- **Main Figures (6 hình):**
  - *Figure 1:* Sơ đồ tổng thể Pipeline từ Possession Graph $\rightarrow$ MPNN $\rightarrow$ XAI (Micro/Macro) $\rightarrow$ Match-Disjoint A/B Hybrid Centrality.
  - *Figure 2:* Hiệu năng GNN vs Tabular (Feature Ablation `final_x/y` + Graph Structure Ablation).
  - *Figure 3:* So sánh Gate D17, Sparsity–Fidelity curves, Runtime/Stability Trade-off & Phân tầng $n_{\text{poss}}$ (Micro vs. Macro).
  - *Figure 4:* Đường cong tối ưu $\alpha$ trên Set A, Incremental Validity ($\Delta R^2_{\text{OOS}}$) & So sánh `HC-GNNE` / `HC-PGE` / Baselines.
  - *Figure 5:* Biểu đồ phân tách 4 nhóm cầu thủ (2×2 Quadrant) & Case study trực quan trên sân bóng 2D (Possession XAI + Vai trò cầu thủ).
  - *Figure 6:* Kết quả Zero-Shot Transfer EPL $\rightarrow$ La Liga (PR/ROC curves 20 checkpoints & Domain Shift).
- **Main Tables (7 bảng):**
  - *Table 1:* Tóm tắt đối chiếu với 5–10 công trình liên quan gần nhất (Literature Positioning).
  - *Table 2:* Hiệu năng dự đoán 4 GNN + 3 Tabular (5 seeds) & MPNN Graph Structure Ablation (RQ1).
  - *Table 3:* Đối sánh chất lượng XAI, Gate D17, Stronger Baselines & Parameter Randomization Sanity Check (RQ2).
  - *Table 4:* Benchmark chi phí tính toán (Train + Inference + Peak RAM) & 3-Tier Determinism / Player-Level Ranking Stability (RQ2).
  - *Table 5:* So sánh `HC-GNNE`, `HC-PGE`, `HC-LastEdge`, `Betweenness`, `PageRank`, `Eigenvector` & `Simple Hybrid Baselines` trên Set B sạch (RQ3).
  - *Table 6:* Incremental Validity ngoài mẫu (OOS $R^2$, Adj $R^2$, RMSE, MAE, Partial Correlation, VIF) & Independent Tactical Validation / PFA (RQ3).
  - *Table 7:* Tổng hợp kết quả Zero-Shot Cross-League Transfer EPL $\rightarrow$ La Liga ở cả RQ1, RQ2 và RQ3 (RQ4).
- **Supplementary Tables:** Dataset Inventory & Data Dictionary; Full Hyperparameter & Config Tables; Sensitivity 2D $(\alpha, m, \text{minutes})$; Top-25 Players EPL & La Liga.

---

# PHẦN IX — CHỌN NƠI GỬI BÀI VÀ CHUẨN BỊ NỘP BÀI

## 27. Chọn Journal / Conference

Không chọn tạp chí chỉ dựa vào nhãn Q1/Q2; kiểm tra trực tiếp trên **Scopus Sources**, **Web of Science Master Journal List** và trang publisher:
- Kiểm tra Aims & Scope xem có nhận các bài *Graph Learning + XAI + Sports Analytics* hay không.
- Đánh giá mức APC / mô hình Open Access vs Subscription, thời gian review công bố, chính sách yêu cầu công khai code/artifact.
- **Lập shortlist mục tiêu (gợi ý hướng tìm hiểu):**
  - *Journal (Q1/Q2 chuyên ngành Machine Learning ứng dụng / Sports Analytics):* Ví dụ nhóm *Data Mining and Knowledge Discovery*, *Machine Learning (Springer)*, *International Journal of Sports Science & Coaching / Journal of Quantitative Analysis in Sports*, *Knowledge-Based Systems*, hoặc *Expert Systems with Applications*.
  - *Conference (nếu muốn phản hồi nhanh):* ECML-PKDD Workshop on Machine Learning and Data Mining for Sports Analytics (MLSA), MIT Sloan Sports Analytics Conference, hoặc StatsBomb Conference.

## 28. Bộ Hồ sơ Nộp bài (Submission Package)

- Manuscript theo đúng LaTeX/Word template của nơi gửi + Cover Letter + Highlights / Graphical Abstract (nếu yêu cầu).
- **Data Availability Statement:** Dẫn đường dẫn hợp pháp tới kho StatsBomb Open Data trên GitHub + xác nhận không tái phân phối dữ liệu thô trái điều khoản cấp phép.
- **Code Availability Statement:** Link repository công khai chứa script tái lập và tệp hash môi trường/split.
- **Author Contributions (CRediT), Conflict of Interest, Funding, và Ethics Statement** (nếu có bước Expert Evaluation).

## 29. Ma trận Chuẩn bị Phản biện (14 Câu hỏi Reviewer Trọng yếu)

Chuẩn bị sẵn câu trả lời kèm mã bảng/hình hỗ trợ cho từng câu hỏi:
1. *Vì sao dùng GNN khi RF/ANN có AUC-PR cao hơn?* (Dùng Table 2 + `06c` Feature Ablation + `06e` Graph Ablation).
2. *Tabular và GNN có nhận thông tin đầu vào công bằng không?* (Bảng Data Dictionary + giải trình `final_x/y` vs Mean Pooling).
3. *Graph ablation có chứng minh message passing thực sự có ích không?* (Kết quả `MPNN Shuffled Edges` & `No MP`).
4. *Vì sao nghiên cứu PGExplainer khi nó FAIL Gate D17?* (Đặt cạnh `HC-GNNE` đã PASS D17, giải trình thiết kế kiểm chứng nghịch lý vi mô vs vĩ mô).
5. *Fidelity khi xóa cạnh đồ thị nhỏ có gây đứt gãy / OOD không?* (Giải trình cơ chế giữ nguyên node feature trong `metrics.py` + kết quả Parameter Randomization Sanity Check).
6. *Stability của XAI đã được kiểm tra ở cả cấp cầu thủ chưa?* (Dùng Table 4 với Spearman $\rho$, Kendall $\tau$, RBO, ICC của 5 seeds).
7. *Hybrid Centrality có chỉ là phép trộn trọng số tầm thường không?* (Dùng Table 5 & Table 6: so sánh với `Betweenness + Progressive Passes/90` và Equal-weight $\alpha=0.5$).
8. *Kiểm chứng bằng xT/xA/Key Passes có bị lập luận vòng tròn (circular validation) không?* (Giải trình No-Last-Edge ablation + đối chiếu Independent Tactical Metrics & PFA Team of the Year).
9. *Alpha ($\alpha^*$) và Shrinkage ($\mu_{\text{global}}$) có thực sự hoàn toàn ngoài Set B không?* (Dùng `leakage_audit_report.json` chứng minh toàn bộ tham số khóa trên Set A).
10. *Có rò rỉ cấp cầu thủ giữa Set A và Set B không?* (Thừa nhận trung thực là *match-disjoint split*, công bố tỷ lệ overlap cầu thủ và kiểm tra trên tập cầu thủ ít xuất hiện/mới).
11. *Cross-league EPL $\rightarrow$ La Liga có thực sự zero-shot ở cả RQ1, RQ2, RQ3 không?* (Bằng chứng SHA-256 checkpoint EPL trong `scripts/16` và `scripts/14` đã sửa dùng PGE/GNNE đóng băng).
12. *Kết quả có tái lập được từ artifact gốc không?* (Script `19_build_paper_artifacts.py` + `results/paper/` manifest).
13. *Tính mới so với TacticAI, VAEP và các bài Passing Network XAI gần đây nằm ở đâu?* (Dùng Table 1 Literature Matrix).
14. *Một mùa giải 2015/16 có đủ đại diện không?* (Giới hạn phạm vi tuyên bố rõ ràng ở Section 7 Limitations).

---

# PHẦN X — LỘ TRÌNH TRIỂN KHAI & CỔNG NGHIỆM THU (ACTIONABLE PHASES)

> **Lưu ý:** Vì 80% hạ tầng mã nguồn và dữ liệu thô/đồ thị đã có sẵn trong repository, các bước kỹ thuật được tối ưu thành lộ trình **6 Phase gọn nhẹ** gắn trực tiếp tới từng tệp lệnh:

- **Phase 0 — Vá Rò rỉ Set A/B & Freeze Protocol (Critical):**
  - [x] Sửa `apply_xai_shrinkage()` (truyền $\mu_{\text{global}}$ từ Set A sang Set B), `06d_crossfit_train.py` (mặc định `data/splits/set_a_crossfit_5fold.json` & `models/crossfit_set_a/`), `10_crossfit_explain.py` (`train_samples=500`, sharding), xóa `crossfit_5fold.json`.
  - [x] Kiểm toán `audit_phase0_leakage.py` cho **cả 6/6 explainers** (`pg_explainer`, `gnn_explainer`, `edge_gradient`, `progressive_pass`, `last_edge`, `random`) + kiểm tra song song 2 giao thức chia trận (`split_protocols_{overview,checks}.csv`), xuất `leakage_audit_report.json` (`PASS`).
  - **Gate 0:** Xác nhận `train_matches ∩ set_b_matches = ∅` bằng mã SHA-256 (`PASS`).

- **Phase 1 — RQ2: XAI Reliability, `HC-GNNE` vs `HC-PGE` & Benchmark (Critical):**
  - [x] Chạy `scripts/11_run_hybrid_experiment.py` tạo bảng đối chứng trực tiếp cho cả 6 explainers trên Set B sạch.
  - [x] Tạo và chạy `scripts/17_xai_reliability_and_benchmark.py`: Benchmark Time/RAM, 3-tier Determinism, Player-Level Ranking Stability (5 seeds: $\rho, \tau$, RBO, ICC), Phân tầng $n_{\text{poss}}$ & Spatial Bias check, Adebayo Parameter Randomization, Stronger Baselines cho Gate D17.
  - **Gate 1:** Đã hoàn tất và phản ánh đầy đủ trong `paper/main.tex`.

- **Phase 2 — RQ3: Incremental Validity, Simple Baselines & Tactical Validation (`[ĐÃ HOÀN TẤT trong Bước 9]`):**
  - [x] Bổ sung `PageRank` trong `calculator.py` và nâng cấp `scripts/11_run_hybrid_experiment.py` đối sánh `HC` (`gnn_explainer`) với `Degree`, `Closeness`, `Eigenvector`, `PageRank` và **Simple Hybrid Baselines** (`Betweenness + Progressive Passes/90`, `Final-Third Passes/90`).
  - [x] Bổ sung 50 random split-halves (`mode_freq = 1.0`), team-cluster bootstrap CI (20 đội), Sensitivity 2D $(\alpha, m)$ và phân tầng vị trí (`DF/MF/FW`).
  - **Gate 2:** Phát hiện trung thực rằng `Simple Hybrid (Betweenness + ProgressivePasses/90)` đạt $\Delta R^2_{\text{OOS}} = +0.3517$ vượt trội `GNNExplainer` (`+0.0083`, NS).

- **Phase 3 — RQ1 & RQ4: Graph Structure Ablation & Đồng bộ Cross-League (`[ĐÃ HOÀN TẤT]`):**
  - [x] Tạo và chạy `scripts/06e_graph_ablation.py` (`mpnn_full`, `gatv2_with_edge_attr`, `mpnn_coalesce_weighted`, `mpnn_no_edge_attr`, `mpnn_shuffled_edges`, `mpnn_no_message_passing`, `starting_roles`, `min_edges_ge_3`, `min_edges_ge_4`, `open_play_only`, 5 seeds, paired cluster bootstrap 10.000 lần).
  - [x] Nâng cấp và chạy xong `scripts/14_evaluate_cross_league_laliga.py`: đánh giá **đủ 6 explainers** (`gnn_explainer`, `pg_explainer` fit từ 500 EPL Train, `edge_gradient`, `progressive_pass`, `last_edge`, `random`) trên **11.400 đồ thị La Liga**, nâng RQ2 La Liga lên 1.200 đồ thị, đồng bộ `docs/research/CROSS_LEAGUE_EVALUATION.md`.
  - **Gate 3:** Đã chứng minh MPNN khai thác thực sự cả cấu trúc cạnh lẫn đặc trưng cạnh ($p_{\text{Holm}} = 0,0042$); phần RQ2/RQ3 La Liga chưa chạy được ghi rõ là giới hạn ở Mục 7 của `paper/main.tex`.

- **Phase 4 — Systematic Literature Review & Single Source of Truth (High):**
  - [ ] Hoàn thiện `docs/research/literature_matrix.csv` và bảng đối chiếu 5–10 công trình gần nhất.
  - [ ] Tạo `scripts/19_build_paper_artifacts.py` xuất tự động toàn bộ 7 Main Tables & 6 Main Figures vào `results/paper/`.

- **Phase 5 — Viết Bản thảo, Internal Review & Submit:**
  - [ ] Viết theo trình tự ngược để không lệch số: *Methods & Setup (3–4)* $\rightarrow$ *Results (5)* $\rightarrow$ *Related Work (2)* $\rightarrow$ *Discussion & Limitations (6–7)* $\rightarrow$ *Introduction (1)* $\rightarrow$ *Abstract & Title*.
  - [ ] Kiểm tra 3 vòng (Kỹ thuật/Code – Thống kê – Ngôn ngữ học thuật), kiểm tra StatsBomb license, chọn Journal/Conference mục tiêu, chuẩn bị gói Rebuttal và nộp bài.

---

# PHẦN XI — ƯỚC LƯỢNG THỜI GIAN THỰC TẾ (DỰA TRÊN CODE HIỆN CÓ)

Vì 80% code nền và dữ liệu đã hoàn chỉnh trong repository, thời gian triển khai thực tế của một người làm chính ước tính khoảng **6–10 tuần** (thay vì 14–25 tuần nếu xây từ đầu):

| Giai đoạn | Công việc chính | Ước lượng thực tế |
| :--- | :--- | :--- |
| **Phase 0 + Phase 1** | Vá rò rỉ Set A/B, chạy `HC-GNNE` vs `HC-PGE`, Benchmark & Player Ranking Stability | **1,5 – 2,5 tuần** |
| **Phase 2** | Centrality baselines, Simple Hybrid Baselines, OLS mở rộng & Independent Tactical Validation | **1 – 1,5 tuần** |
| **Phase 3** | Graph Structure Ablation (5 seeds) & Đồng bộ Cross-League La Liga | **1 – 1,5 tuần** |
| **Phase 4** | Systematic Literature Review (`literature_matrix.csv`) & Script sinh bảng/hình chuẩn paper | **1,5 – 2 tuần** |
| **Phase 5** | Viết bản thảo hoàn chỉnh, kiểm định nội bộ, đối soát StatsBomb license & chuẩn bị nộp | **2 – 3 tuần** |

*(Ghi chú: Nếu bổ sung thêm thí nghiệm mời chuyên gia bóng đá chấm mù 2 người hoặc tải thêm giải đấu thứ 3 ngoài La Liga, cộng thêm 2–4 tuần dự phòng).*

---

# PHẦN XII — QUY TẮC RA QUYẾT ĐỊNH & CHECKLIST TRƯỚC KHI NỘP

## 30. Quy tắc Chốt Hướng Viết hoặc Xoay trục (Pivot Rules)

- **Tiếp tục viết theo khung đề xuất đầy đủ khi:** Set A/B sạch leakage; có đủ so sánh `HC-GNNE` vs `HC-PGE`; có bảng Graph Ablation; ít nhất một trong hai hướng chứng minh được giá trị gia tăng của thông tin đồ thị/XAI trên baseline đơn giản.
- **Kích hoạt kịch bản Pivot (Thu hẹp tuyên bố nhưng vẫn giá trị) khi:**
  - Nếu `MPNN Shuffled Edges` không thua `MPNN Full` $\rightarrow$ định vị đóng góp tập trung vào vai trò của *12 edge features* trong biểu diễn chuỗi chuyền bóng.
  - Nếu `HC` không thắng `Betweenness + Progressive Passes/90` hoặc không có giá trị sau khi khử spatial bias $\rightarrow$ xoay trục bài báo thành **nghiên cứu chuẩn mực đánh giá độ tin cậy và giới hạn của Graph XAI trong Football Analytics** (*A Critical Evaluation of Graph XAI Faithfulness and Player-Level Reliability in Football*), biến phát hiện âm tính thành đóng góp cảnh báo phương pháp luận rất có giá trị học thuật.

## 31. Checklist Nghiệm thu Cuối cùng Trước Khi Gửi Bài

- [x] Title & Abstract chỉ chứa các kết quả đã khóa tại `results/paper/`.
- [ ] Research gap được chứng minh bằng `literature_matrix.csv`, không phóng đại *"first study"*.
- [x] Số liệu `45.365` possessions / `45.047` đồ thị EPL (`graph_size_distribution.csv` đồng bộ sau cắt) và `46.480` đồ thị La Liga nhất quán mọi nơi.
- [x] Xác nhận qua SHA-256: Set A 5-fold tách rời hoàn toàn Set B ở cả GNN, 6/6 explainers (`leakage_audit_report.json`) và $\mu_{\text{global}}$.
- [x] Có đủ Feature Ablation (`06c`) và MPNN Graph Structure Ablation & Sensitivity (`06e`).
- [x] Mâu thuẫn D17–PGExplainer đã được giải quyết minh bạch bằng đối chứng `HC-GNNE` vs `HC-PGE`.
- [x] Có đủ Benchmark Time/RAM (gồm Train PGE), 3-tier Determinism và Player Ranking Stability ($\rho, \tau$, RBO, ICC).
- [x] Có kiểm chứng Micro-to-Macro ($n_{\text{poss}}$ stratification + Spatial Bias check) và Adebayo Parameter Randomization.
- [x] Hybrid Centrality được đối chiếu công bằng với `PageRank`, `Eigenvector`, `Closeness`, `Degree` và `Betweenness + Progressive Passes/90` / `Final-Third Passes/90`.
- [x] Đã trích xuất biến chiến thuật độc lập (`Progressive Passes/90`, `Final-Third Passes/90`) từ StatsBomb events và giữ nguyên ghi chú chưa có đánh giá chuyên gia độc lập.
- [x] Mọi bootstrap đều cluster theo `match_id`, báo cáo đầy đủ CI 95% (kèm team-cluster bootstrap cho Bước 9–10) và Holm-Bonferroni (`significance_tests.csv`, `graph_ablation_significance.csv`).
- [x] Cross-league RQ1 (20 ckpt), RQ2 (6×5×1.200g) và RQ3 (6 explainers × 11.400g + Half A/B) đồng nhất dùng model/explainer và $(\alpha^*, \mu_{\text{global}})$ đóng băng từ EPL.
- [x] Toàn bộ bảng & hình trong bản thảo sinh tự động (`paper/make_tables.py`, `make_figures.py`, kiểm chứng bởi `paper/check_manuscript.py`), tuân thủ StatsBomb Open Data License.
