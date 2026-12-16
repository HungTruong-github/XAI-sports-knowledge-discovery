# Lộ Trình Chỉnh Sửa Toàn Diện & Thực Nghiệm Chứng Minh Cho Bài Báo Khoa Học (Paper Revision & Experimental Roadmap)

**Mục tiêu tài liệu:** Chuyển hóa dự án *XAI-Football* từ mức Khóa luận tốt nghiệp thành **bài báo khoa học đạt chuẩn phản biện đồng cấp (Peer-Reviewed Journal / Conference)**, bảo đảm **mọi nhận định, lập luận và đóng góp khoa học đều có số liệu thực nghiệm định lượng, kiểm định thống kê và mã nguồn tái lập đi kèm**.

**Ngày lập kế hoạch:** 2026-11-27 *(Đã đồng bộ hoàn chỉnh 20 checkpoint `.pt`, 5 bundle `models.joblib` và bộ mẫu chuẩn 1.222 EPL / 1.200 La Liga trên nhánh `paper-test`: 2026-12-16)*  
**Trạng thái hiện tại:** Đã hoàn tất **Giai đoạn 0** (vá rò rỉ Set A/B, xóa `crossfit_5fold.json`, kiểm toán `PASS` cho cả 6/6 explainers), **Giai đoạn 1** (đồng bộ 1.222 đồ thị Test cho Benchmark, Determinism, Gate D17, Adebayo và Multi-Perturbation), **Exp 3.1** (`scripts/06e_graph_ablation.py`, 50 checkpoints, 10.000 bootstrap), và **Cross-League RQ1/RQ2** (`1.200` La Liga × 5 checkpoints). Các phân tích RQ3 mở rộng chưa chạy (`Exp 2.1–2.4` và Set A/B trên La Liga) được ghi rõ là việc chưa thực hiện trong `paper/main.tex`.
**Tiêu đề định hướng cho bài báo:**  
> *From Possession Graphs to Player Contribution: Evaluating the Faithfulness and Utility of Graph Neural Network Explanations in Football*

---

## 1. ĐỊNH VỊ KHOA HỌC & BỘ CÂU HỎI NGHIÊN CỨU (PAPER FRAMING)

Thay vì trình bày 3 thí nghiệm rời rạc hoặc cố tuyên bố *"GNN thắng mô hình bảng"*, bài báo được cấu trúc theo **mạch truyện khoa học thống nhất** xoay quanh mối liên hệ từ cấp pha bóng (vi mô) đến cấp cầu thủ cả mùa giải (vĩ mô):

- **RQ1 (Graph Representation Value):** Mô hình GNN có thực sự khai thác được thông tin cấu trúc quan hệ chuyền bóng và đặc trưng cạnh vượt lên trên các thống kê tổng hợp dạng bảng không, ngay cả khi hiệu năng phân loại tổng thể tương đương các mô hình bảng mạnh nhất?
- **RQ2 (XAI Reliability — Micro vs. Macro):** Các thuật toán giải thích GNN (*GNNExplainer*, *PGExplainer*) đạt mức độ nào về **tính trung thực với mô hình (Faithfulness)**, **tính tất định & độ ổn định ở cả cấp đồ thị lẫn cấp bảng xếp hạng cầu thủ (Graph vs. Player-level Stability)**, và **khả năng mở rộng tính toán (Scalability)**?
- **RQ3 (Downstream Player Contribution & Incremental Validity):** Việc tích hợp điểm quan trọng XAI từ GNN vào độ đo trung tâm mạng truyền thống (*Hybrid Centrality*) có tạo ra **giá trị gia tăng độc lập (Incremental Validity)** và phản ánh khía cạnh đóng góp chiến thuật mới so với các độ đo mạng khác và các biến đếm đơn giản hay không? Ảnh hưởng của việc chọn explainer đạt hay trượt Gate D17 lên chỉ số cầu thủ là gì?
- **RQ4 (Cross-League Generalization):** Khi đóng băng toàn bộ trọng số mô hình và siêu tham số từ giải Ngoại hạng Anh (EPL 2015/16), năng lực dự đoán, chất lượng XAI và giá trị xếp hạng cầu thủ có được bảo toàn khi chuyển sang La Liga 2015/16 (Zero-shot External Validation) hay không?

---

## 2. KIỂM TOÁN HIỆN TRẠNG MÃ NGUỒN (PRE-EXPERIMENT AUDIT)

Đối chiếu trực tiếp từ mã nguồn và các tệp kết quả đang lưu trong repository để phân biệt rõ phần **đã hoàn thiện** và các **lỗ hổng bắt buộc phải sửa**:

### 2.1. Những tài sản thực nghiệm ĐÃ CÓ SẴN và đạt chuẩn paper
1. **Hiệu năng 4 GNN × 5 seeds & Kiểm định cặp Holm-Bonferroni (`results/tables/official/`):**
   - `model_comparison.csv`, `significance_tests.csv`: MPNN (`0.5945 ± 0.0139` AUC-PR) chưa tách biệt có ý nghĩa sau hiệu chỉnh Holm với Random Forest (`0.6198`, $p_{\text{Holm}} = 0.0588$) và ANN (`0.6117`, $p_{\text{Holm}} = 0.0528$), vượt trội rõ rệt GraphSAGE (`0.5159`), GATv2 (`0.4600`), GCN (`0.4526`).
2. **Thí nghiệm Fairness & Feature Ablation cho Tabular Baselines (`scripts/06c_baseline_feature_ablation.py`):**
   - `baseline_feature_ablation.csv`, `rf_permutation_importance.csv`, `final_x_by_label.csv`: Đã chứng minh gần như toàn bộ lợi thế của RF/ANN đến từ cặp tọa độ kết thúc `final_x, final_y` (44,62% nhãn dương rơi vào vòng cấm vs 4,63% nhãn âm). Khi loại bỏ `final_x, final_y`, AUC-PR của RF sụt từ `0.6198` xuống `0.2678` và ANN xuống `0.2713`, thấp hơn mọi mô hình GNN.
3. **Thí nghiệm Readout Pooling (`scripts/evaluate_readouts.py`):**
   - `readout_comparison.csv`: Đã đánh giá `mean`, `max`, `attention`, `mean_lastedge` trên 5 seeds và phân tầng theo độ dài pha bóng / open-play.
4. **Kiểm thử Cross-League RQ1 trên toàn bộ 20 checkpoints (`scripts/16_evaluate_cross_league_all_seeds.py`):**
   - `results/cross_league/official_5seed/`: Tự kiểm chứng SHA-256 20/20 checkpoint trên EPL, đánh giá 380 trận La Liga với Clustered Bootstrap 95% CI, phát hiện không có mô hình nào suy giảm có ý nghĩa thống kê.

### 2.2. Các LỖ HỔNG KỸ THUẬT trong kế hoạch ban đầu & Trạng thái cập nhật
1. **Lỗ hổng Rò rỉ Set A/B (`[ĐÃ XỬ LÝ HOÀN TẤT]`):**
   - Đã xóa tệp 380 trận cũ `data/splits/crossfit_5fold.json`, chuẩn hóa song song Protocol 1 (`266/57/57`) và Protocol 2 (`hybrid_AB_split.json` 190/190 + `set_a_crossfit_5fold.json`), kiểm toán bằng `split_protocols_{overview,checks}.csv` (4/4 PASS, 20/20 CLB xuất hiện ở cả hai nửa).
   - `scripts/06d_crossfit_train.py`, `10_crossfit_explain.py`, `11_run_hybrid_experiment.py` và `apply_xai_shrinkage()` đã khóa hoàn toàn trên Set A (đóng băng $\mu_{\text{global}}$, $\alpha^*$, OLS sang Set B); `scripts/audit_phase0_leakage.py` đạt `GATE 0 STATUS: PASS` cho **cả 6/6 explainers** (`pg_explainer`, `gnn_explainer`, `edge_gradient`, `progressive_pass`, `last_edge`, `random`) trong `results/paper/leakage_audit_report.json`.
2. **Thiếu đối chứng giữa `HC-PGE`, `HC-GNNE` và `HC-LastEdge` (`[ĐÃ XỬ LÝ ở Phase 0/1]`):**
   - Đã chạy đầy đủ trong `results/paper/phase0_hybrid_explainer_comparison.csv` và `paper/main.tex`.
3. **Thiếu bảng so sánh với các Centrality đã tính sẵn & Simple Baseline (`[Chưa chạy — Exp 2.1–2.4]`):**
   - Hàm `compute_match_traditional_centrality()` trong `calculator.py` có các centrality truyền thống, nhưng phần đối chiếu `PageRank` và simple hybrid (`Betweenness + Progressive Passes/90`) thuộc `Exp 2.1–2.4` vẫn chưa triển khai trong `paper/`.
4. **Cơ chế XAI & Stability (`[ĐÃ XỬ LÝ ở Phase 1]`):**
   - Đã hoàn tất benchmark tài nguyên, determinism, player-level ranking stability (5 seeds), phân tầng $n_{\text{poss}}$, kiểm tra spatial bias, sanity check ngẫu nhiên hóa tham số và stronger baselines (`results/paper/xai_gate_d17_extended.csv`, `xai_benchmark_and_determinism.csv`, `player_level_ranking_stability.csv`, `micro_macro_stratification.csv`).
5. **Graph Structure Ablation & Sensitivity trực tiếp trên MPNN (`[ĐÃ XỬ LÝ HOÀN TẤT — Exp 3.1]`):**
   - Đã triển khai và chạy `scripts/06e_graph_ablation.py` (5 seeds, 10 biến thể cấu trúc & độ nhạy, paired cluster bootstrap 10.000 lần trên 57 trận Test) tại `results/tables/official/graph_ablation_{comparison,significance}.csv` và `graph_sensitivity_comparison.csv`.
6. **Bất nhất Cross-League RQ3 (`scripts/14_evaluate_cross_league_laliga.py`) (`[Chưa chạy — Exp 3.2]`):**
   - Bản thảo `paper/main.tex` đã báo cáo trung thực giới hạn RQ2/RQ3 trên La Liga và không đưa tuyên bố vượt quá dữ liệu kiểm chứng.

---

## 3. LỘ TRÌNH THỰC NGHIỆM CHI TIẾT (4 GIAI ĐOẠN)

> **Nguyên tắc thực thi:** Mọi script mới đều phải cố định `seed`, ghi rõ phần cứng (CPU/GPU), xuất kết quả dạng `.csv` + `_manifest.json` (kèm SHA-256 input & git commit) vào `results/paper/`.

---

### GIAI ĐOẠN 0 `[ĐÃ HOÀN THÀNH]`: Vá Lỗ Hổng Rò Rỉ Set A/B & Chuẩn Hóa Cross-Fitting

**Giải quyết Vấn đề:** #8 (Cross-Fitting và Leakage)

#### Việc cần chỉnh sửa trong code:
1. **`src/xai_football/centrality/calculator.py` & `scripts/11_run_hybrid_experiment.py`:**
   - Cập nhật `apply_xai_shrinkage(..., global_mean_override: float | None = None)` để khi xử lý Set B sẽ **bắt buộc nhận $\mu_{\text{global}}$ từ Set A** (không dùng thống kê phân phối của Set B). Đồng thời trả về thêm `n_possessions` và giữ thống kê giao nhau giữa tập cầu thủ Set A và Set B.
2. **`scripts/06d_crossfit_train.py`:**
   - Hỗ trợ tham số `--output-dir` (mặc định `models/crossfit`) để lưu riêng checkpoints của **Set A 5-fold** tại `models/crossfit_set_a/fold_{1..5}/best_model.pt` và huấn luyện thêm 1 mô hình trên **100% tập Set A** tại `models/crossfit_set_a/full_set_a/best_model.pt` (tách 15% val nội bộ trong Set A để early stopping).
3. **`scripts/10_crossfit_explain.py`:**
   - Sửa dòng 141: thay vì cắt cứng `[:100]`, lấy mẫu phân tầng đúng `train_samples` (500 đồ thị theo `configs/xai.yaml` Quyết định D8) bằng hàm `stratified_sample()` chỉ từ tập trận huấn luyện tương ứng.
   - Cho phép truyền `--seed` để phục vụ chạy lặp nhiều seed ở Giai đoạn 1.
   - Đảm bảo không ghi đè file cũ mà xuất theo cấu trúc `results/xai/paper_clean/<explainer>/`.

#### Thực nghiệm cần chạy:
- **Exp 0.1 — Clean Set A & Set B Extraction:**
  - Huấn luyện 5 folds **chỉ trong 190 trận Set A** (`data/splits/set_a_crossfit_5fold.json`) $\to$ giải thích OOF cho Set A (`player_importance_set_a.parquet`).
  - Huấn luyện 1 model MPNN + PGExplainer **chỉ trên 190 trận Set A** $\to$ suy luận giải thích cho toàn bộ 190 trận Set B (`--target-matches-file data/splits/hybrid_AB_split.json --target-split-key set_b`) $\to$ `player_importance_set_b.parquet`.
  - Kiểm toán bổ sung: Thống kê chính xác số lượng và tỷ lệ cầu thủ xuất hiện ở cả hai nửa Set A/Set B (xác nhận rõ trong paper đây là *strict match-disjoint split*, phân tích thêm tập con cầu thủ chỉ xuất hiện ở Set B nếu đủ cỡ mẫu).

- **Đầu ra & Minh chứng cho Paper:**
  - `results/paper/leakage_audit_report.json`: Xác nhận `train_matches ∩ set_b_matches = ∅` cho cả GNN lẫn PGExplainer; ghi nhận $\mu_{\text{global}}$ đóng băng từ Set A; so sánh kết quả `HC-PGE` trước và sau khi vá rò rỉ để chứng minh tính trung thực.

---

### GIAI ĐOẠN 1 `[ĐÃ HOÀN THÀNH ở Phase 1]`: Giải Quyết Mâu Thuẫn Gate D17 & Kiểm Chứng Độ Tin Cậy XAI

**Giải quyết Vấn đề:** #1 (Mâu thuẫn D17 & PGE), #2 (Ranking Stability GNNE), #3 (Giả thuyết triệt tiêu nhiễu), #4 (Benchmark tốc độ/RAM), #5 (Determinism PGE), #6 (Validity của D17).

#### Thay đổi code & Script cần tạo mới:
1. **Mở rộng `scripts/10_crossfit_explain.py` hỗ trợ sharding (`--shard-idx`, `--num-shards`) và chạy cho 4 explainers:**
   - Do GNNExplainer chạy trên ~11.400 đồ thị (30–40 đồ thị/trận × 380 trận) tốn thời gian hơn PGExplainer, bổ sung cơ chế sharding theo `match_id` + hợp nhất để chạy `gnn_explainer`, `pg_explainer`, `last_edge`, `random` trên **cùng một tập đồ thị sạch của Set A và Set B** (ví dụ: toàn bộ đồ thị $\ge 4$ cạnh, tối đa 30 đồ thị/trận, cố định danh sách `graph_id` giữa cả 4 explainers).
2. **Tạo script mới `scripts/17_xai_reliability_and_benchmark.py` `[CẦN TẠO MỚI]`** gồm 5 module thực nghiệm:
   - **Module A — Benchmark Tài nguyên & Thời gian Công bằng (Vấn đề 4):**
     - Chọn tập chuẩn 500 đồ thị (250 pos, 250 neg từ tập Test, $\ge 4$ cạnh) trên phần cứng cố định (ghi rõ tên CPU / RAM / PyTorch version / thiết bị `cpu` hoặc `cuda`).
     - Đo bằng `time.perf_counter()` và `tracemalloc` + `psutil.Process().memory_info().rss`:
       - Thời gian **train PGExplainer** trên 100 và 500 đồ thị (30 epochs).
       - Thời gian **inference thuần** (`explain_graph` không kèm tính metrics) trung bình/đồ thị (ms), trung vị, phân vị 95%, và tổng thời gian chạy 500 đồ thị cho `gnn_explainer` và `pg_explainer`.
       - Peak RAM của cả hai phương pháp.
       - Ngoại suy tường minh có công thức cho quy mô toàn mùa (11.400 đồ thị) dựa trên số liệu đo thực tế.
   - **Module B — Kiểm định Tính tất định & Độ ổn định đa tầng (Vấn đề 2 & 5):**
     - *Tầng 1 — Inference Determinism (PGE & GNNE):* Chạy lại 5 lần trên cùng 100 đồ thị với **cùng GNN checkpoint & cùng explainer đã train** $\to$ đo Jaccard top-k cạnh và Cosine similarity của edge mask.
     - *Tầng 2 — Explainer Training-Seed Stability (PGE):* Giữ nguyên 1 GNN checkpoint, train lại PGExplainer với **5 random seeds** (`42, 123, 456, 789, 1024`) $\to$ đo độ tương đồng edge mask giữa 10 cặp seed.
     - *Tầng 3 — Cross-GNN Checkpoint Stability (PGE & GNNE):* Chạy trên **5 checkpoints MPNN chính thức** (`experiments/official/mpnn/{42,123,456,789,1024}`) $\to$ đo độ ổn định mask theo seed của mô hình nền.
     - *Tầng 4 — Player-Level Ranking Stability (Trọng tâm Vấn đề 2):* Chạy `GNNExplainer` và `PGExplainer` qua **5 random seeds độc lập** trên tập mẫu lớn đại diện cấp cầu thủ (tối thiểu 190 trận Set B với $\ge 30$ đồ thị/trận, hoặc toàn bộ Set B), tổng hợp ra điểm cầu thủ có shrinkage ($m=20$) cho từng seed. Tính ma trận tương đồng giữa $\binom{5}{2} = 10$ cặp seed bằng **Spearman's $\rho$, Kendall's $\tau$, Top-10/20/50 Overlap, Rank-Biased Overlap (RBO, $p=0.9$), và Intraclass Correlation Coefficient (ICC(2,1))**.
   - **Module C — Kiểm chứng Giả thuyết "Nhiễu Vi mô Tự Triệt Tiêu" & Thiên lệch Không gian (Vấn đề 3):**
     - Phân tầng cầu thủ Set B theo 4 nhóm cỡ mẫu $n_{\text{poss}}$: `[30–50]`, `[51–100]`, `[101–200]`, `[>200]`.
     - Trên từng nhóm: tính độ tin cậy chia đôi (*split-half reliability* giữa trận chẵn/lẻ) và tương quan với chỉ số tham chiếu (`xA/90`, `Key Passes/90`, `xT/90`) cho cả `PGE` và `GNNE`, so sánh khi bật vs tắt Bayesian shrinkage ($m=20$ vs $m=0$).
     - Kiểm tra **Positional/Spatial Bias**: Tính tương quan giữa `Pure XAI` (của PGE và GNNE) với *tọa độ trung bình trên sân của cầu thủ* (`player_mean_x`, `final_third_touches_per_90`). Thử hồi quy `Pure XAI ~ player_mean_x + ...` để đo phần biến thiên giải thích còn lại (residual XAI) có còn tương quan với `Key Passes/90` và `xA/90` không — chứng minh XAI không chỉ đang đo lường *"cầu thủ đứng gần khung thành"*.
   - **Module D — Kiểm định Tính hợp lệ của Gate D17 (Vấn đề 6):**
     - **Model Parameter Randomization Sanity Check (Adebayo et al., 2018):** Xáo trộn/khởi tạo ngẫu nhiên toàn bộ trọng số của MPNN (`randomized_mpnn`), chạy lại `GNNExplainer`, `PGExplainer`, `Last-edge` trên 200 đồ thị $\to$ đo mức sụt giảm $\Delta\text{Fidelity}$ và tương quan Spearman/Cosine giữa edge mask của *Trained MPNN* và *Randomized MPNN*. (Nếu mask của PGE không thay đổi đáng kể khi MPNN bị phá ngẫu nhiên $\to$ bằng chứng PGE phụ thuộc thiên lệch cấu trúc hơn là mô hình GNN!).
     - **Stronger Baselines trong Gate D17 (`src/xai_football/xai/explainers.py` & `scripts/08_explain.py` / `09_evaluate_xai.py`):** Cài thêm 2 baseline có ý nghĩa bóng đá hơn `Random`:
       1. `ProgressivePassExplainer`: Gán trọng số tỷ lệ thuận với độ tiến triển bóng về cầu môn $\Delta x = \text{end\_x} - \text{start\_x}$ (hoặc tiến sát mục tiêu khung thành).
       2. `EdgeGradientExplainer`: Lấy chuẩn $L_2$ của gradient xác suất dự đoán lớp 1 theo `edge_attr` ($||\nabla_{\text{edge\_attr}} P(y=1|G)||_2$).
       Đưa cả 2 baseline này vào kiểm định Gate D17 (Paired Clustered Bootstrap trên 1.222 đồ thị Test).

#### Thực nghiệm cần chạy ở Giai đoạn 1:
- **Exp 1.1:** Chạy `scripts/10_crossfit_explain.py` trên Set A & Set B sạch cho cả `gnn_explainer`, `pg_explainer`, `last_edge`, `random` $\to$ chạy `scripts/11_run_hybrid_experiment.py` tạo bảng so sánh **`HC-PGE` vs `HC-GNNE` vs `HC-LastEdge` vs `HC-Random`**.
- **Exp 1.2 – 1.5:** Chạy `scripts/17_xai_reliability_and_benchmark.py` và chạy lại `08_explain.py` + `09_evaluate_xai.py` có thêm `progressive_pass` và `edge_gradient`.

#### Đầu ra & Tiêu chí đưa vào Paper:
- **Bảng mới 1 (`results/paper/xai_gate_d17_extended.csv`):** Fidelity+, Fidelity-, $\Delta\text{Fidelity}$, Stability, Paired CI vs Random, kèm kết quả Parameter Randomization Sanity Check và đối sánh với `ProgressivePass` / `EdgeGradient`.
- **Bảng mới 2 (`results/paper/xai_benchmark_and_determinism.csv`):** Bảng benchmark thời gian/RAM (Train vs Inference) + 3 tầng Determinism/Stability.
- **Bảng mới 3 (`results/paper/player_level_ranking_stability.csv`):** Spearman $\rho$, Kendall $\tau$, RBO, ICC giữa các seed ở cấp bảng xếp hạng cầu thủ (GNNE vs PGE).
- **Bảng mới 4 (`results/paper/micro_macro_stratification.csv`):** Phân tầng $n_{\text{poss}}$ và Spatial Bias check.
- **Bảng mới 5 (`results/paper/hybrid_by_explainer_comparison.csv`):** Hiệu năng `HC-PGE` vs `HC-GNNE` vs `HC-LastEdge` vs `HC-Random` trên cùng tập Set B sạch rò rỉ.
- **Tiêu chí đọc kết quả (Trung thực 2 chiều):**
  - *Nếu `HC-GNNE` vừa PASS D17 vừa có Ranking Stability cao ($\rho > 0.90$) và đạt hiệu năng ngang hoặc hơn `HC-PGE`:* Chọn `HC-GNNE` làm phiên bản chuẩn xác nhận (Verified HC), giữ `HC-PGE` làm biến thể mở rộng nhanh (*Scalable/Exploratory HC*) và giải thích rõ thời gian tính toán.
  - *Nếu `HC-GNNE` bị tụt Ranking Stability hoặc thua `HC-PGE` ở cấp cầu thủ dù PASS D17:* Đây là **phát hiện khoa học cực kỳ giá trị** chứng minh trực tiếp sự tách rời giữa *Micro-level Fidelity* và *Macro-level Player Utility* — nhưng chỉ được kết luận cơ chế nếu Module C (Exp 1.3) chứng minh được rõ tín hiệu đó đến từ *triệt tiêu nhiễu theo $n_{\text{poss}}$* chứ không phải chỉ là *spatial bias*.

---

### GIAI ĐOẠN 2 (CRITICAL): Chứng Minh Giá Trị Chiến Thuật Độc Lập Của Hybrid Centrality

**Giải quyết Vấn đề:** #7 (Chứng minh khái niệm đóng góp cầu thủ mới, tránh lập luận vòng tròn).

#### Thay đổi code cần thực hiện:
1. **`src/xai_football/centrality/calculator.py`:**
   - Bổ sung tính `pagerank = nx.pagerank(G, weight="weight")` trong `compute_match_traditional_centrality()` (bên cạnh `betweenness`, `degree_in`, `degree_out`, `closeness`, `eigenvector` đã có sẵn).
2. **`src/xai_football/reference/player_stats.py` (hoặc module mới `tactical_metrics.py`):**
   - Trích xuất từ `data/interim/official/events.parquet` và `data/raw/2/27/*.json` các thống kê chuyền bóng **độc lập với nhãn cú sút và thuật toán GNN/Betweenness**:
     - `progressive_passes_per_90`: Đường chuyền thành công đưa bóng tiến gần khung thành đối phương ít nhất 25% quãng đường (theo chuẩn Wyscout/StatsBomb) hoặc $\ge 10\text{m}$ theo trục $x$ ở 2/3 sân đối phương.
     - `final_third_passes_per_90`: Đường chuyền đưa bóng từ ngoài vào trong vùng 1/3 cuối sân ($x \ge 80\text{m}$).
     - `deep_progressions_per_90`: Tổng chuyền bóng + đi bóng (`Carry`) vào khu vực gần vòng cấm ($x \ge 96\text{m}$).
     - `ball_recoveries_per_90` và `pressures_per_90`: Các chỉ số đóng góp chuyển trạng thái & phòng ngự không liên quan trực tiếp đến key pass.
3. **`scripts/11_run_hybrid_experiment.py` (hoặc `scripts/18_hybrid_independent_validation.py` `[CẦN TẠO MỚI]`):**
   - **Thí nghiệm 2.1 — Đối sánh toàn diện Centrality & Simple Hybrid Baselines:**
     - So sánh `HC` (tối ưu trên Set A, đánh giá trên Set B) với:
       1. Các centrality thuần túy: `Betweenness`, `Degree In`, `Degree Out`, `Closeness`, `Eigenvector`, `PageRank`.
       2. Các biến thể kết hợp từng centrality trên với XAI (ví dụ `PageRank + XAI`, `Eigenvector + XAI`).
       3. **Simple Hybrid Baselines (Quan trọng nhất để phản biện reviewer):**
          - `SHB_1 = alpha * Rank(Betweenness) + (1 - alpha) * Rank(Progressive_Passes/90)`
          - `SHB_2 = alpha * Rank(Betweenness) + (1 - alpha) * Rank(Final_Third_Passes/90)`
          - `SHB_3 = 0.5 * Rank(Betweenness) + 0.5 * Rank(XAI)` (Equal-weight $\alpha=0.5$ để kiểm tra độ nhạy tối ưu $\alpha$).
          - `SHB_4 = alpha * Rank(Betweenness) + (1 - alpha) * Rank(Key_Passes/90)` (Mốc tham chiếu trần trực tiếp).
   - **Thí nghiệm 2.2 — Redundancy, Partial Correlation & Incremental Validity mở rộng:**
     - Tính ma trận tương quan đầy đủ (Spearman & Pearson) giữa `Betweenness`, `XAI`, `HC`, `xT/90`, `xA/90`, `KP/90`, `Progressive_Passes/90`, `Final_Third_Passes/90`.
     - Tính **Partial Correlation** $\rho(HC, xT/90 \mid \text{Betweenness})$, $\rho(XAI, xT/90 \mid \text{Betweenness})$, và $\rho(HC, \text{Final\_Third\_Passes/90} \mid \text{Betweenness})$.
     - Kiểm tra đa cộng tuyến (**VIF**) và mở rộng kiểm định hồi quy ngoài mẫu trên Set B (fit trên Set A, eval trên Set B) cho cả 4 mô hình:
       - Mô hình 1: $y \sim \text{Betweenness}$
       - Mô hình 2: $y \sim \text{Betweenness} + \text{XAI}$
       - Mô hình 3: $y \sim HC$ (đơn biến sau khi khóa $\alpha^*$)
       - Mô hình 4: $y \sim \text{Betweenness} + \text{Progressive\_Passes/90}$ (đối thủ thực dụng!)
       - Đo **OOS $R^2$, Adjusted $R^2$, RMSE, MAE**, và **95% Bootstrap CI của $\Delta R^2$** giữa Mô hình 2 và Mô hình 4 (trả lời: *Liệu GNN-XAI có giải thích được phần biến thiên mà ngay cả Progressive Passes cũng bỏ sót không?*).
   - **Thí nghiệm 2.3 — Đánh giá Chiến thuật Độc lập (External Validation) & Phân tích Phân kỳ 4 Nhóm (2×2 Quadrant):**
     - Phân chia cầu thủ Set B thành 4 nhóm (High/Low $xT$ vs High/Low $HC$), đặc biệt kiểm tra định lượng nhóm **Low Key-Pass / High HC** và **High Creative / Low HC** đối chiếu trên các chỉ số `deep_progressions/90`, `final_third_passes/90`, `ball_recoveries/90`.
     - Đối chiếu bảng xếp hạng Top 20/30 cầu thủ toàn mùa (hoặc Set B) với **bình chọn độc lập bên ngoài không dùng dữ liệu StatsBomb**: danh sách *PFA Premier League Team of the Year 2015/16* (và danh sách đề cử PFA Player of the Year), đánh giá tỷ lệ thu hồi (*Recall@20*, *Precision@20* cho các tiền vệ được vinh danh) so với Betweenness thuần và Creative Score thuần.
   - **Thí nghiệm 2.4 — Sensitivity 2D theo $(\alpha, m, \text{min\_minutes})$:**
     - Quét $\alpha \in [0.1, 0.9]$ và $m \in \{0, 5, 10, 20, 40, 80\}$ trên Set A/B để chứng minh thứ hạng Top cầu thủ ổn định (Spearman $\rho$ giữa các cấu hình lân cận), không bị chọn tham số "ăn may".

#### Đầu ra cho Paper:
- `results/paper/hybrid_vs_all_centralities_and_shb.csv`
- `results/paper/hybrid_incremental_validity_extended.csv` (OOS $R^2$, Adj $R^2$, RMSE, MAE, VIF, Partial Correlation)
- `results/paper/hybrid_independent_tactical_validation.csv` (đối chiếu với Progressive Passes, Deep Progressions, Ball Recoveries, PFA Team of the Year 2015/16)
- `results/paper/hybrid_2d_sensitivity.csv`

---

### GIAI ĐOẠN 3: Graph Ablation cho GNN (RQ1 `[ĐÃ HOÀN THÀNH]`) & Đồng Bộ Cross-League (RQ4 `[Chưa chạy Exp 3.2]`)

**Giải quyết Vấn đề:** #1 (Bổ sung cho phần GNN vs RF), #10 (Cross-League đồng nhất).

#### Thay đổi code & Script đã hoàn tất cho Exp 3.1:
1. **`scripts/06e_graph_ablation.py` `[ĐÃ TẠO VÀ CHẠY HOÀN TẤT]`** — Thực hiện **Graph Structure Ablation & Construction Sensitivity trên MPNN** (và `gatv2_with_edge_attr`):
   - Huấn luyện theo đúng chuẩn `configs/train.yaml` (split 266/57/57, 5 seeds `[42, 123, 456, 789, 1024]`, 50 epochs kèm early stopping, paired match-cluster bootstrap 10.000 lần):
     - Structural ablation: `mpnn_full` (**0,5991 ± 0,0069**), `mpnn_coalesce_weighted` (**0,5969**, $p_{\text{Holm}} = 0,5631$), `mpnn_shuffled_edges` (**0,5629**, $p_{\text{Holm}} = 0,0042$), `mpnn_no_edge_attr` (**0,5311**, $p_{\text{Holm}} = 0,0042$), `mpnn_no_message_passing` (**0,5240**, $p_{\text{Holm}} = 0,0042$), `gatv2_with_edge_attr` (**0,3956**, $p_{\text{Holm}} = 0,0042$).
     - Construction sensitivity: `starting_roles` (**0,6047**, $0,96\%$ nút đổi, $p_{\text{Holm}} = 0,2994$), `min_edges_ge_3` (**0,6059**), `min_edges_ge_4` (**0,6047**), `open_play_only` (**0,6001**).
   - Kết quả chính thức lưu tại `results/tables/official/graph_ablation_{comparison,significance}.csv`, `graph_sensitivity_comparison.csv` và `results/metadata/official/graph_ablation_manifest.json`.
2. **Sửa `scripts/14_evaluate_cross_league_laliga.py` (Giải quyết Vấn đề 10):**
   - Bỏ việc dùng heuristic `Last-edge` (`extract_player_xai_scores_fast`) để chấm RQ3 trên La Liga. Thay bằng:
     - Dùng đúng mô hình **MPNN + PGExplainer (đóng băng hoàn toàn từ EPL Set A / Official)** và **GNNExplainer (đóng băng cấu hình)** để giải thích đồ thị La Liga (không train/fit lại bất kỳ tham số nào trên La Liga!).
     - Nâng mẫu đánh giá RQ2 (Gate D17 trên La Liga) từ 150 lên **1.200 đồ thị phân tầng** (tương xứng 1.222 đồ thị bên EPL).
     - Xuất bổ sung bảng kiểm tra **Transfer Stability thứ hạng cầu thủ** (nếu áp dụng kiểm định giả lập trên hai nửa mùa La Liga: Set A La Liga vs Set B La Liga dùng $\alpha^* = 0.70$ đóng băng từ EPL, tính $xT$ đóng băng hoặc tính nội bộ có kiểm soát, và đối chiếu với các ngôi sao La Liga 2015/16).
   - Cập nhật làm sạch toàn bộ báo cáo [CROSS_LEAGUE_EVALUATION.md](file:///d:/Project/XAI-sports-knowledge-discovery/docs/research/CROSS_LEAGUE_EVALUATION.md) khớp 100% với số liệu `official_5seed` (của `scripts/16`) và kết quả RQ2/RQ3 mới.
   - *(Tùy chọn mở rộng P2 — không bắt buộc cho bài báo đầu tiên nếu giữ phạm vi EPL $\to$ La Liga):* Nếu muốn tăng sức nặng tổng quát hóa, dữ liệu StatsBomb Open Data 2015/16 còn có Bundesliga, Serie A, Ligue 1; có thể tải thêm 1 giải bằng cơ chế của `scripts/13` và chạy qua `scripts/16` (1 lệnh chạy suy luận, không cần huấn luyện lại). Nếu giữ 2 giải, **hạ giọng tuyên bố trong bài báo** thành *"Cross-league external validation from English Premier League to Spanish La Liga"*.

#### Đầu ra cho Paper:
- `results/paper/mpnn_graph_ablation.csv` (so sánh 5 seeds MPNN Full vs No-Edge vs Shuffled-Edges vs No-MP vs GATv2-Edge vs RF+GraphTopo).
- `results/cross_league/paper_clean/` (RQ1 20 checkpoints + RQ2 1.200 đồ thị + RQ3 La Liga dùng đúng PGE/GNNE đóng băng từ EPL).

---

## 4. MA TRẬN ÁNH XẠ TUYÊN BỐ KHOA HỌC & BẰNG CHỨNG (CLAIMS-TO-EVIDENCE MATRIX)

Mọi nhận định viết trong bài báo **chỉ được phép xuất hiện khi có đúng bảng số liệu tương ứng chứng minh**, theo nguyên tắc sau:

| Tuyến bố / Nhận định dự kiến trong Paper | Số liệu bắt buộc phải kiểm chứng | Tệp bằng chứng | Cách viết nếu kết quả KHÔNG như kỳ vọng |
| :--- | :--- | :--- | :--- |
| **"MPNN tương đương RF/ANN nhưng thua chỉ vì readout loãng đặc trưng `final_x/y`."** | $p_{\text{Holm}} > 0.05$; RF không có `final_x/y` rớt xuống `< 0.30` (thấp hơn GNN). | `significance_tests.csv`, `baseline_feature_ablation.csv` *(Đã có)* | Không cần đổi, số liệu đã xác nhận 100%. |
| **"Cấu trúc đồ thị và truyền tin quan hệ thực sự mang lại tín hiệu học được cho MPNN."** | `MPNN Full` > `MPNN Shuffled Edges` và > `MPNN No MP` với 95% CI không chứa 0. | `mpnn_graph_ablation.csv` *(Exp 3.1)* | Nếu `MPNN Shuffled` ngang `MPNN Full`, phải thừa nhận trung thực MPNN chủ yếu học phân phối tập hợp cạnh (bag-of-edges) chứ chưa tận dụng mạnh topo kết nối! |
| **"GNNExplainer đạt độ trung thực vi mô (Gate D17) nhưng ổn định/tốc độ..."** | Paired Clustered CI > 0 (D17); bảng Benchmark Time/RAM; Ranking Stability ($\rho, \tau$, RBO) giữa 5 seeds. | `xai_gate_d17_extended.csv`, `xai_benchmark_and_determinism.csv`, `player_level_ranking_stability.csv` | Nếu `GNNE` có Ranking Stability ở cấp cầu thủ vẫn cao ($\rho > 0.85$), bỏ lập luận *"GNNE không ổn định ở cấp cầu thủ"* và dùng kết quả thực tế! |
| **"PGExplainer giải thích yếu ở cấp từng đồ thị nhưng vẫn tạo tín hiệu hữu ích ở cấp cầu thủ nhờ tổng hợp/độ ổn định."** | So sánh trực tiếp `HC-GNNE` vs `HC-PGE`; kiểm tra $\rho, R^2$ tăng theo $n_{\text{poss}}$; kiểm tra spatial bias residual vẫn có ý nghĩa. | `micro_macro_stratification.csv`, `hybrid_vs_all_centralities_and_shb.csv` | Nếu tín hiệu `HC-PGE` biến mất sau khi kiểm soát `player_mean_x` hoặc thua hẳn `HC-GNNE`, báo cáo trung thực `HC-GNNE` là giải pháp chuẩn và phân tích nguyên nhân thất bại của PGE. |
| **"Hybrid Centrality bổ sung giá trị gia tăng độc lập vượt trên Centrality và biến đếm đơn thuần."** | OOS $\Delta R^2 > 0$ (CI > 0); vượt cả `PageRank`, `Eigenvector`, và `Betweenness + Progressive Passes/90`; kiểm soát Partial Correlation. | `hybrid_incremental_validity_extended.csv`, `hybrid_independent_tactical_validation.csv` | Nếu `Betweenness + Progressive Passes/90` đạt $\Delta R^2$ ngang `HC`, định vị `HC` là khung mô hình hóa không cần tự thiết kế luật thủ công và có khả năng truy vết ngược từng pha bóng qua XAI. |
| **"Quy trình đánh giá sạch rò rỉ dữ liệu ở cấp trận đấu."** | SHA-256 chứng minh Set A 5-fold tách rời Set B 100%, `mu_global` đóng băng từ Set A, nêu rõ overlap cầu thủ. | `leakage_audit_report.json` *(Exp 0.1)* | Tuyệt đối không dùng cụm từ *"leak-free across players"*; chỉ ghi *"strict match-disjoint out-of-sample protocol"*. |
| **"Phương pháp tổng quát hóa tốt sang La Liga 2015/16."** | 20 checkpoints RQ1 + 1.200 đồ thị RQ2 + RQ3 dùng đúng PGE/GNNE đóng băng sang La Liga. | `results/cross_league/official_5seed/` & `paper_clean/` | Không dùng cụm *"generalizes across all professional football"*; viết chính xác *"zero-shot cross-league transfer from EPL to La Liga (2015/16)"*. |

---

## 5. DÀN BÀI CHUẨN BÀI BÁO & DANH MỤC BẢNG/HÌNH (PAPER BLUEPRINT)

1. **Abstract & Section 1 (Introduction):**
   - Vấn đề hố ngăn cách giữa *Phân tích pha bóng bằng mạng nơ-ron đồ thị* và *Đánh giá cầu thủ cả mùa giải*.
   - Khẳng định 3 đóng góp cốt lõi (theo cấu trúc tiêu đề mới: Representation Audit, XAI Micro-vs-Macro Reliability, và Hybrid Centrality Utility).
2. **Section 2 (Related Work):**
   - Graph Neural Networks in Sports Analytics (nhấn mạnh TacticAI, Passing Networks).
   - Post-hoc Graph Explainability & Faithfulness-Stability Trade-off (GNNExplainer, PGExplainer, Sanity checks).
   - Player Valuation & Network Centrality Metrics ($xT$, Betweenness, Passing Networks).
3. **Section 3 (Data & Possession Graph Formulation):**
   - StatsBomb Open Data EPL 2015/16 (380 trận, 45.047 đồ thị hợp lệ) + La Liga 2015/16 (380 trận, 46.480 đồ thị).
   - Mô tả chi tiết 8 node features, 12 edge features, quy tắc cắt trước cú sút đầu (`truncate_at_first_shot`) và Match-level Splitting.
   - **Figure 1:** Sơ đồ tổng thể pipeline (Possession Graph $\to$ MPNN $\to$ Micro/Macro XAI $\to$ Hybrid Centrality & Out-of-Sample A/B Evaluation).
4. **Section 4 (Methodology):**
   - Kiến trúc MPNN & Baselines (GCN, GATv2, GraphSAGE, RF, ANN, LR).
   - Bộ kiểm định XAI: Fidelity+, Fidelity-, Sparsity, Clustered Bootstrap Gate D17, 3-tier Determinism/Stability, Parameter Randomization Sanity Check.
   - Công thức Hybrid Centrality, Bayesian Shrinkage ($m=20$), Percentile Rank Pre-filtering, và Giao thức Match-Disjoint A/B Separation (Set A tối ưu $\alpha^*$ với ràng buộc Split-half reliability $\to$ Set B kiểm định độc lập).
5. **Section 5 (Experimental Results):**
   - **5.1. RQ1 — Predictive Performance & Graph Ablation:**
     - *Table 1:* So sánh 4 GNN + 3 Tabular Baselines (5 seeds, Test AUC-PR/ROC/Brier) + Feature Ablation (`06c`).
     - *Table 2:* MPNN Graph Structure Ablation (`Full`, `No-Edge`, `Shuffled-Edges`, `No-MP`, `GATv2-Edge`) & Readout comparison (`Exp 3.1`).
     - *Figure 2:* Biểu đồ sụt giảm hiệu năng khi loại `final_x/y` và phá cấu trúc cạnh đồ thị.
   - **5.2. RQ2 — XAI Faithfulness, Stability & Scalability (Micro vs. Macro):**
     - *Table 3:* Kết quả Gate D17 mở rộng (GNNExplainer, PGExplainer, Last-edge, Random, ProgressivePass, EdgeGradient) + Parameter Randomization Sanity Check.
     - *Table 4:* Benchmark chi phí tính toán (Train time, Inference ms/graph, Peak RAM) + 3-tier Determinism + **Player-Level Ranking Stability** ($\rho, \tau$, RBO, ICC).
     - *Figure 3:* Đường cong Sparsity–Fidelity + Đồ thị chứng minh giả thuyết phân tầng theo $n_{\text{poss}}$ & kiểm tra Spatial Bias (`Exp 1.3`).
   - **5.3. RQ3 — Hybrid Centrality (`HC-GNNE` vs `HC-PGE`) & Incremental Validity:**
     - *Table 5:* So sánh trực tiếp `HC-PGE`, `HC-GNNE`, `HC-LastEdge`, `Betweenness`, `Degree`, `Closeness`, `Eigenvector`, `PageRank`, và `Simple Hybrid Baselines (Betw + ProgPass/90)` trên Set B.
     - *Table 6:* Kiểm định Out-of-Sample OLS $\Delta R^2$, Adjusted $R^2$, RMSE, MAE, Partial Correlation & VIF.
     - *Table 7:* Đối chiếu độc lập (Deep Progressions, Ball Recoveries, PFA Team of the Year) & Top cầu thủ phân nhóm 2×2.
     - *Figure 4:* Đường cong tối ưu $\alpha$ trên Set A + Scatter phân tách 2 vai trò chiến thuật (*Network Distribution* vs *Direct Chance Creation*).
   - **5.4. RQ4 — Zero-Shot Cross-League Transfer (EPL $\to$ La Liga 2015/16):**
     - *Table 8:* Kết quả 20 checkpoints RQ1 (`official_5seed`) + RQ2 Gate D17 (1.200 đồ thị La Liga) + RQ3 La Liga (chạy đúng PGE/GNNE đóng băng từ EPL).
     - *Figure 5:* So sánh chuyển giao PR/ROC Curves & Top cầu thủ La Liga.
6. **Section 6 (Discussion, Limitations & Conclusion):**
   - Biện luận sâu về phát hiện **"Nghịch lý Vi mô vs Vĩ mô trong XAI đồ thị"**.
   - Giới hạn trung thực: phạm vi 1 mùa giải 2015/16, proxy metrics ($xT/xA$), tính chất match-disjoint (cầu thủ vẫn xuất hiện ở 2 nửa mùa), không chạy ROAR toàn phần, chưa có đánh giá mù trực tiếp từ chuyên gia bóng đá (trừ đối chiếu PFA/thống kê độc lập).

---

## 6. CHECKLIST THỨ TỰ THỰC HIỆN THỰC TẾ (ACTIONABLE CHECKLIST)

| Thứ tự | Công việc cần code / chạy | Mức độ | Trạng thái |
| :---: | :--- | :---: | :---: |
| **1** | **Exp 0.1:** Sửa `apply_xai_shrinkage` & `train_samples=500`; chạy Cross-fitting sạch Set A/B bằng `set_a_crossfit_5fold.json` + kiểm toán 6/6 explainers (`leakage_audit_report.json`) | **Critical** | `[x] Đã hoàn thành` |
| **2** | **Exp 1.1:** Chạy `scripts/11` xuất bảng so sánh `HC-PGE` vs `HC-GNNE` vs `HC-LastEdge` trên Set B sạch | **Critical** | `[x] Đã hoàn thành` |
| **3** | **Exp 1.2–1.5:** Tạo và chạy `scripts/17_xai_reliability_and_benchmark.py` (Benchmark Time/RAM, 3-tier Determinism, Player Ranking Stability $\rho/\tau$/RBO, Phân tầng $n_{\text{poss}}$ & Spatial Bias, Weight Randomization, Stronger Baselines) | **Critical** | `[x] Đã hoàn thành` |
| **4** | **Exp 2.1–2.4:** Nâng cấp `calculator.py` (thêm PageRank) + `scripts/11` / `scripts/18` (so sánh Degree/Closeness/Eigenvector/PageRank & `Betw + ProgPass/90`, Partial Corr, VIF, OLS Adj-$R^2$/RMSE, PFA & 2D Sensitivity) | **Critical** | `[ ] Chưa viết` |
| **5** | **Exp 3.1:** Tạo và chạy `scripts/06e_graph_ablation.py` (`mpnn_full`, `gatv2_with_edge_attr`, `mpnn_coalesce_weighted`, `mpnn_no_edge_attr`, `mpnn_shuffled_edges`, `mpnn_no_message_passing`, `starting_roles`, `min_edges_ge_3/4`, `open_play_only`, 5 seeds, 10k bootstrap) | **High** | `[x] Đã hoàn thành` |
| **6** | **Exp 3.2:** Chạy đồng bộ RQ1 20 checkpoints + RQ2 6 explainers × 5 MPNN checkpoints × 1.200 đồ thị La Liga (Fidelity/Adebayo/Multi-Perturbation), đồng bộ `results/cross_league/` & `CROSS_LEAGUE_EVALUATION.md` (RQ3 Set A/B La Liga ghi rõ phạm vi chưa chạy) | **Medium–High** | `[x] Đã đồng bộ RQ1 & RQ2 1.200g` |
| **7** | Tổng hợp toàn bộ bảng/hình vào `results/paper/` & `paper/main.tex` (`0 error(s)`, `check_manuscript.py` PASS) | **Final** | `[x] Đã đồng bộ số liệu hiện có` |
