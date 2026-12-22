# scripts/ — Điểm vào điều phối pipeline

Mỗi script là một **bước trong pipeline nghiên cứu**, chạy được độc lập từ dòng lệnh và nhận cấu hình từ `configs/`. Script chỉ làm nhiệm vụ điều phối và xác thực provenance; toàn bộ logic nghiệp vụ cốt lõi nằm trong package `src/xai_football/`.

Các tiện ích tài liệu và công cụ chuyển đổi định dạng (ví dụ `md2docx.py`) được tổ chức riêng tại `tools/`.

## 1. Danh mục các script trong pipeline (Bước 0 đến 11)

Đánh số theo đúng thứ tự các bước trong quy trình nghiên cứu:

| Script | Bước | Nhiệm vụ chính | Đầu vào | Đầu ra chính |
|---|---|---|---|---|
| `00_audit_data.py` | 0 | Kiểm tra kho dữ liệu thô và tạo inventory | `data/raw/` | `results/tables/dataset_inventory.csv` |
| `00_generate_environment_metadata.py` | 0 | Thu thập metadata môi trường, phiên bản và mã băm cấu hình | Môi trường hệ thống | `results/metadata/official/environment.json` |
| `01_download_data.py` | 1 | Tải sự kiện, đội hình từ [StatsBomb Open Data](https://github.com/statsbomb/open-data) (hỗ trợ `--workers`, `--config`) và sinh manifest SHA-256 | StatsBomb Open Data | `data/raw/{2,11}/27/*.json`, `data_provenance_manifest.json` |
| `02_descriptive_stats.py` | 2 | Thống kê mô tả dữ liệu possession đã làm sạch | `data/interim/` | `results/tables/<run>/descriptive_stats.csv` |
| `03_preprocess.py` | 2 | Trích possession, làm sạch, gán nhãn, xuất bảng thống kê | `data/raw/` | `data/interim/official/events.parquet`, `possessions.parquet` |
| `04_build_graphs.py` | 3 | Dựng possession graph PyG (8D node, 12D edge) và phân bố kích thước đồ thị | `data/interim/` | `data/processed/official/graphs.pt`, `graph_size_distribution.csv` |
| `05_make_splits.py` | 4 | Chia train/val/test phân tầng theo TRẬN ĐẤU (chống rò rỉ) | `data/interim/official/` | `data/splits/*_matches.csv`, `split_protocols_overview.csv` |
| `make_advanced_splits.py` | 4 | Tạo phân chia A/B 190/190 trận và 5-fold cross-fitting nội bộ Set A cho RQ3 | `data/interim/official/` | `data/splits/hybrid_AB_split.json`, `set_a_crossfit_5fold.json` |
| `06_train.py` | 5 | Huấn luyện GNN multi-seed (GCN, MPNN, GATv2, GraphSAGE qua 5 seeds) | `graphs.pt`, `configs/model/*.yaml` | `experiments/official/<model>/<seed>/best_model.pt`, `models/official/<model>_best.pt`, `models/paper_mpnn_5seed/<seed>/best_model.pt` |
| `06_train_baselines.py` | 5 | Huấn luyện baseline phi đồ thị (LR, RF, ANN) | `graphs.pt`, `configs/model/baseline_tabular.yaml` | `results/tables/official/baseline_comparison.csv` |
| `06c_baseline_feature_ablation.py` | 5 | Nghiên cứu triệt tiêu đặc trưng (ablation) cho tabular baselines | `graphs.pt` | `results/tables/official/baseline_feature_ablation.csv` |
| `06d_crossfit_train.py` | 5/9 | Huấn luyện MPNN 5-fold cross-fitting nội bộ Set A + `full_set_a` | `set_a_crossfit_5fold.json` | `models/crossfit_set_a/fold_*/best_model.pt` |
| `06e_graph_ablation.py` | 3/5 | Graph structural ablation (no-edge-attr, shuffled-edges, no-MP, coalesce, GATv2-edge) & độ nhạy dựng đồ thị | `graphs.pt`, `splits/` | `results/tables/official/graph_{ablation,sensitivity}_comparison.csv` |
| `06f_training_audit_and_calibration.py` | 5/6 | Kiểm định công bằng giao thức ANN (sklearn vs PyTorch `AdamW`/`weighted_bce`/`val_auc_pr`) và hiệu chỉnh hậu kiểm calibration (ECE, Brier decomposition, Temperature/Platt scaling fit trên Val) | `graphs.pt`, `splits/`, `experiments/official/mpnn_*`, `models/official/` | `results/tables/official/{training_fairness_audit,training_fairness_significance,calibration_comparison}.csv` |
| `07_evaluate.py` | 6 | Tổng hợp đối sánh mô hình, kiểm định bootstrap theo trận | Checkpoints & Predictions | `results/tables/official/model_comparison.csv`, `significance_tests.csv` |
| `evaluate_readouts.py` | 7 | Khảo sát 4 biến thể Readout Pooling MPNN (`mean`, `max`, `attention`, `mean_lastedge`) | `graphs.pt`, `configs/model/mpnn_*.yaml` | `results/tables/official/readout_comparison.csv` |
| `08_explain.py` | 7 | Giải thích mô hình bằng 6 phương pháp (GNNExplainer, PGExplainer, Edge-Gradient, Progressive-Pass, Last-Edge, Random) | Checkpoint MPNN, `graphs.pt` | `results/xai/official/mpnn/official_test/` |
| `09_evaluate_xai.py` | 8 | Kiểm định provenance & Gate D17 cho run XAI (`official_test`) | Thư mục XAI output | `results/tables/official/xai_comparison.csv` |
| `17_xai_reliability_and_benchmark.py` | 7/8/9 | Khảo sát XAI trên Validation (`V`), đánh giá XAI chính thức 5 MPNN checkpoints (`M5`), Robustness 5 chế độ nhiễu (`P`), Adebayo, Benchmark & Độ ổn định cầu thủ (`A`, `B`, `C`) | Checkpoints MPNN 5 seeds, `graphs.pt`, `xai.yaml` | `results/paper/{xai_dev_validation,xai_5seed_summary,xai_gate_d17_extended,xai_perturbation_reliability,xai_parameter_randomization}.csv` |
| `18_statistical_significance_suite.py` | 1–10 | Tổng hợp bộ kiểm định ý nghĩa thống kê, KTC bootstrap cụm & hiệu chỉnh Holm–Bonferroni qua 14 nhóm phân tích | `experiments/`, `results/`, `cross_league/` | Các tệp `*significance*.csv`, `*_ci.csv`, `micro_macro_stratification*.csv` |
| `10_crossfit_explain.py` | 9 | Trích xuất giải thích OOF nội bộ Set A và chuyển giao độc lập sang Set B | `models/crossfit_set_a/` | `results/xai/paper_clean/<explainer>/` |
| `11_run_hybrid_experiment.py` | 9 | Thực nghiệm chính thức Hybrid Centrality A/B (50 split-halves, team-cluster CI, PageRank/Simple Hybrid, 2D sensitivity, position stratification) | `results/xai/paper_clean/`, events, lineups | `results/paper/phase0_clean/<explainer>/`, `results/tables/official/hybrid_centrality_*.csv` |
| `12_generate_all_figures.py` | 10 | Tự động sinh 7 bộ biểu đồ chính thức (PNG 300 DPI + SVG vector) | Các bảng kết quả official | `results/figures/official/*.png`, `*.svg` |
| `14_evaluate_cross_league_laliga.py` | 10 | RQ1 (4 GNN), RQ2 (6 explainers × 5 MPNN checkpoints + Adebayo + Robustness 5 nhiễu trên La Liga), RQ3 (6 explainers × 11.400 đồ thị La Liga, Half A/B, đa Centrality) | `models/paper_mpnn_5seed/`, đồ thị EPL train & La Liga | `results/cross_league/official_5seed/script14/*.csv` (đồng bộ lên `results/cross_league/`) |
| `15_plot_cross_league.py` | 10 | Vẽ hình kết quả xuyên giải đấu (20 checkpoint RQ1 + xếp hạng La Liga RQ3) | `results/cross_league/*.csv` | `results/figures/12_*.png`, `13_*.png` |
| `16_evaluate_cross_league_all_seeds.py` | 10 | Kiểm thử ngoài chính thức: 4 GNN × 5 seed, tự kiểm chứng 20 checkpoint trên test EPL, ngưỡng từ validation EPL, KTC bootstrap theo trận | `experiments/official/`, đồ thị EPL + La Liga | `results/cross_league/official_5seed/` |
| `run_pipeline_0_6.py` | Runner | Thực thi chuỗi tự động từ Bước 0 đến Bước 6 | Toàn bộ pipeline | Các artifacts bước 0–6 |
| `audit_pipeline.py` | Audit | Kiểm toán độc lập toàn diện cho toàn bộ Bước 0–10 (thay thế hoàn toàn kiểm toán 0–6 cũ) | Toàn bộ artifacts | `results/metadata/official/pipeline_audit.json` |
| `generate_evidence_manifest.py` | Audit | Tổng hợp danh mục bằng chứng tái lập cho Bước 0–10 | Toàn bộ artifacts | `results/reproducibility/evidence_manifest.json` |

## 2. Thứ tự thực thi pipeline chuẩn mực

1. **Chuẩn bị và tiền xử lý (Bước 0–4):**
   ```bash
   python scripts/00_generate_environment_metadata.py
   python scripts/01_download_data.py --config configs/data.yaml --workers 4
   python scripts/00_audit_data.py --config configs/data.yaml
   python scripts/03_preprocess.py --config configs/data.yaml
   python scripts/04_build_graphs.py --config configs/data.yaml
   python scripts/05_make_splits.py --config configs/data.yaml
   python scripts/make_advanced_splits.py
   ```

2. **Huấn luyện và đối sánh mô hình (Bước 5–7):**
   ```bash
   python scripts/06_train.py
   python scripts/06_train_baselines.py
   python scripts/06c_baseline_feature_ablation.py
   python scripts/06e_graph_ablation.py
   python scripts/06f_training_audit_and_calibration.py
   python scripts/07_evaluate.py
   python scripts/evaluate_readouts.py
   ```

3. **Giải thích XAI, Kiểm định Validation & Độ tin cậy 5-seed (Bước 7–8):**
   ```bash
   python scripts/08_explain.py --model-config configs/model/mpnn.yaml --checkpoint models/paper_mpnn_5seed/456/best_model.pt --explainer all --split test
   python scripts/09_evaluate_xai.py --config configs/data.yaml --run-id official_test
   python scripts/17_xai_reliability_and_benchmark.py --modules V M5 P --workers 8
   ```

4. **Cross-Fitting Set A/B & Thực nghiệm Hybrid Centrality (Bước 9):**
   ```bash
   python scripts/06d_crossfit_train.py --fold all --full-split-file data/splits/hybrid_AB_split.json
   python scripts/10_crossfit_explain.py --split-file data/splits/set_a_crossfit_5fold.json --model-dir models/crossfit_set_a
   python scripts/11_run_hybrid_experiment.py --explainers pg_explainer edge_gradient progressive_pass last_edge random gnn_explainer
   python scripts/audit_phase0_leakage.py
   ```

5. **Kiểm thử Chuyển miền La Liga, Trực quan hóa & Kiểm toán Toàn diện (Bước 10):**
   ```bash
   python scripts/16_evaluate_cross_league_all_seeds.py
   python scripts/14_evaluate_cross_league_laliga.py --workers 10 --output-dir results/cross_league/official_5seed/script14
   python scripts/18_statistical_significance_suite.py
   python scripts/12_generate_all_figures.py
   python scripts/15_plot_cross_league.py
   python scripts/generate_evidence_manifest.py
   python scripts/audit_pipeline.py --strict
   ```

## 3. Nguyên tắc quản lý thực nghiệm & Chống lấy nhầm số liệu

1. **Yêu cầu chỉ định run rõ ràng**:
   - `scripts/09_evaluate_xai.py` **không tự động chọn run mới nhất** theo thứ tự tên thư mục. Bắt buộc truyền `--run-id <ID>` hoặc `--xai-dir <DIR>`. Nếu thiếu, script sẽ dừng và in danh sách các run khả dụng kèm trạng thái.
2. **Bảo vệ bảng official**:
   - Run `pilot`, `smoke-test`, `partial` hoặc `historical` tuyệt đối không được tự động ghi đè lên các bảng canonical trong `results/tables/official/`.
   - Trong `scripts/07_evaluate.py`, khi chạy với `--allow-partial`, kết quả được lưu riêng vào `partial_model_comparison.csv` để bảo vệ bảng chính thức.
   - Trong `scripts/09_evaluate_xai.py`, chỉ những run được kiểm định đầy đủ mới được xuất thành `results/tables/official/xai_comparison.csv` (`OFFICIAL_VERIFIED`); run lịch sử hoặc thử nghiệm nhỏ nếu kiểm tra bằng `--allow-historical` sẽ luôn bị tách riêng ra `xai_comparison_historical_<run_id>.csv`.
3. **Ghi file an toàn (Atomic Write)**:
   - Toàn bộ kết quả bảng biểu và manifest đều sử dụng ghi file nguyên tử (`save_atomic_csv`, `save_atomic_json`) để loại bỏ hoàn toàn nguy cơ sinh file dở dang khi gặp sự cố giữa chừng.
