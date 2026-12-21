# XAI-sports-knowledge-discovery

**Hệ thống trí tuệ nhân tạo có thể giải thích (XAI) trong bài toán đánh giá và khám phá tri thức thể thao**

Hướng nghiên cứu cụ thể: *Mạng chuyền bóng và phân tích chiến thuật bóng đá bằng Graph Neural Network (GNN) kết hợp XAI.*

Repository: `https://github.com/HungTruong-github/XAI-sports-knowledge-discovery`  
Branch hiện tại: `paper-test`

---

## 1. Bài toán nghiên cứu

Đề tài gồm **hai bài toán con nối tiếp nhau**, bám sát mục tiêu nghiên cứu và toàn bộ các quyết định phương pháp luận đã chốt tại `docs/decisions/`:

1. **Bài toán 1 — Dự đoán (Prediction)**: Biểu diễn một chuỗi kiểm soát bóng (possession) thành đồ thị chuyền bóng có hướng không gian - thời gian (spatio-temporal passing graph). Đỉnh biểu diễn cầu thủ, cạnh biểu diễn đường chuyền. Mô hình GNN dự đoán xác suất possession đó dẫn đến cơ hội dứt điểm (shot). Đây là bài toán phân loại nhị phân ở **mức đồ thị (graph-level binary classification)**.
2. **Bài toán 2 — Giải thích (Explanation & Knowledge Discovery)**: Trên mô hình GNN có hiệu năng dự đoán tốt nhất, áp dụng phương pháp XAI cho đồ thị để:
   - (a) Trích xuất giải thích cục bộ (subgraph explanation) chỉ ra các đường chuyền then chốt.
   - (b) Tổng hợp trọng số giải thích qua các possession thành chỉ số **Hybrid Centrality** nhằm xếp hạng vai trò chiến thuật của từng cầu thủ và so sánh đối chiếu với các mô hình bóng đá truyền thống (xT, xA).

> [!IMPORTANT]
> Bài toán 2 phụ thuộc hoàn toàn vào Bài toán 1: Mô hình GNN dự đoán phải đạt chất lượng tốt, học đúng biểu diễn cấu trúc mạng chuyền bóng và không bị rò rỉ dữ liệu thì kết quả giải thích XAI mới có giá trị thực tiễn.

---

## 2. Cấu trúc Repository

```
.
├── configs/              # Toàn bộ cấu hình thực nghiệm định dạng YAML
│   ├── data.yaml             Bước 1-2: thu thập, tiền xử lý, gán nhãn
│   ├── graph.yaml            Bước 3:   định nghĩa đồ thị possession
│   ├── split.yaml            Bước 4:   chia train/val/test theo trận
│   ├── train.yaml            Bước 5:   cấu hình huấn luyện dùng chung
│   ├── xai.yaml              Bước 7-8: cấu hình 6 explainers, lấy mẫu D7 và kiểm định đa nhiễu D9
│   ├── hybrid_centrality.yaml Bước 9:  công thức Hybrid Centrality
│   └── model/                Kiến trúc từng backbone GNN và baselines
│
├── data/                 # Dữ liệu (KHÔNG commit, trừ splits/)
│   ├── raw/                  Dữ liệu JSON thô StatsBomb
│   ├── interim/              Possessions và sự kiện đã làm sạch (.parquet)
│   ├── processed/            Đồ thị PyG đã đóng gói (.pt) và index
│   └── splits/               Danh sách match_id và tóm tắt phân chia ← CÓ commit
│
├── src/xai_football/     # Package cốt lõi (pip install -e .)
│   ├── data/                 Bước 1-2, 4 (thu thập, làm sạch, split)
│   ├── graphs/               Bước 3 (dựng đồ thị PyG, trích xuất feature)
│   ├── modeling/             Bước 5 (GNN backbones + baseline feature extractor)
│   ├── training/             Bước 5 (trainer, loss, multi-seed aggregation, atomic I/O)
│   ├── evaluation/           Bước 6 (metrics, threshold, significance tests)
│   ├── xai/                  Bước 7-8 (6 explainers, SHAP, metrics, Gate D17, 5-perturbation reliability)
│   ├── centrality/           Bước 9-10 (giao diện Hybrid Centrality)
│   └── utils/                logging, paths, seed, serialization, provenance
│
├── scripts/              # Entry points chạy từng bước pipeline từ CLI
├── tools/                # Tiện ích bổ trợ tài liệu (md2docx.py)
├── notebooks/            # 7 Jupyter Notebooks phân tích, kiểm toán & tái lập
├── tests/                # 20 unit & regression test suites
├── experiments/          # Log thô & bộ checkpoint theo seed (official/ có commit; debug/pilot bị gitignore)
├── models/               # Trọng số chính thức & crossfit (có commit ~14,4 MB để tái lập 100%; debug/pilot bị gitignore)
├── results/              # Bảng số liệu, metadata và biểu đồ phục vụ báo cáo
│   ├── figures/official/     Biểu đồ định dạng PNG + SVG
│   ├── metadata/             Metadata & manifest official (`pipeline_audit.json`, `environment.json`)
│   ├── tables/official/      Bảng kết quả đối sánh và kiểm tra chất lượng
│   └── xai/                  Artifact và mask giải thích XAI
└── docs/                 # Tài liệu quy trình, báo cáo tái lập và Decision Records
```

---

## 3. Quy trình Pipeline & Trạng thái triển khai

```
[0] Kiểm toán môi trường & Tính tái lập          ──> notebooks/00
[1] Thu thập dữ liệu (StatsBomb Open Data)        ──> scripts/00, 01 ──> notebooks/01
[2] Tiền xử lý & gán nhãn                         ──> scripts/03     ──> notebooks/02
[3] Xây dựng đồ thị possession                     ──> scripts/04     ──> notebooks/03
[4] Phân chia train/val/test theo TRẬN ĐẤU         ──> scripts/05     ──> notebooks/04
[5] Huấn luyện mô hình GNN & Baselines (Bài toán 1)  ──> scripts/06_train.py, 06_train_baselines.py, 06c, 06d, 06e, 06f ──> notebooks/05
[6] Đánh giá mô hình, Calibration & Baseline 3 tầng ──> scripts/07_evaluate.py, 06f ──> notebooks/06
[7] Khảo sát Readout Pooling MPNN (Quyết định D4) ──> scripts/evaluate_readouts.py
[8] Áp dụng & Đánh giá XAI (Val Dev, 5-seed Test, Gate D17, Robustness) ──> scripts/08, 09, 17 (--modules V M5 P)
[9] Cross-Fitting & Tính Hybrid Centrality                              ──> scripts/06d, 10, 11
[10] Kiểm chứng chuyên môn & Trực quan hóa Khóa luận ──> scripts/12, docs/thesis/
[11] Kiểm thử ngoài EPL -> La Liga 2015/16 (380 trận) ──> scripts/01_download_data.py, 03, 04, 16 (14, 15: RQ2, RQ3, hình)
```

### Trạng thái chi tiết từng bước (Pipeline đã hoàn thiện và khóa nguồn gốc dữ liệu)

> Báo cáo kiểm toán tái lập đầy đủ Bước 0–10: [`docs/reproducibility/PIPELINE_COMPLETION_AUDIT.md`](docs/reproducibility/PIPELINE_COMPLETION_AUDIT.md)

| Bước | Tên bước | Trạng thái | Nguồn sự thật & Ghi chú |
|---|---|---|---|
| **0** | Environment Audit | **Đã hoàn thành** | `results/metadata/official/environment.json`, `requirements.lock.txt`, `notebooks/00` |
| **1** | Thu thập dữ liệu | **Đã hoàn thành** | Đủ 380/380 trận Premier League 2015/16 (`data/raw/2/27/`) và 380/380 trận La Liga 2015/16 (`data/raw/11/27/`); manifest SHA-256 tại `results/metadata/official/data_provenance_manifest.json` (`statsbombpy==1.22.0`) |
| **2** | Tiền xử lý & Gán nhãn | **Đã hoàn thành** | 45.365 clean possessions, 261.205 đường chuyền. Nhãn `has_shot` chốt theo Quyết định 0001: 14,26% (6.471/45.365) trước cắt, **13,66%** (6.153/45.047) trên tập đồ thị sau cắt hậu-sút (`preprocessing_impact_summary.csv`) |
| **3** | Xây dựng đồ thị | **Đã hoàn thành** | 45.047 đồ thị PyG (8D nút, 12D cạnh; trung vị 4 nút / 4 cạnh; $E_{\min}=2$; `25.828/45.047 = 57,34%` có $\ge 4$ cạnh), cắt trước cú sút đầu tiên (`truncate_at_first_shot: true`), `graph_size_distribution.csv` sinh từ hậu-cắt, 9/9 PASS; kiểm chứng cấu trúc & độ nhạy `06e_graph_ablation.py` (5 seeds, 10k bootstrap: `mpnn_full = 0.5991` > `shuffled_edges = 0.5629`, `no_edge_attr = 0.5311`, `no_message_passing = 0.5240`, $p_{\text{Holm}} = 0.0042$; `coalesce_weighted` `-6.37%` & `starting_roles` `0.96%` không đổi hiệu năng) |
| **4** | Phân chia tập dữ liệu | **Đã hoàn thành** | Giao thức hai tầng theo TRẬN ĐẤU: (1) RQ1/RQ2 `266 / 57 / 57` (`Train/Val/Test`), và (2) RQ3 `Set A / Set B` (`190 / 190` + `set_a_crossfit_5fold.json`), `split_protocols_overview.csv`, `leakage_audit_report.json` (6/6 explainers PASS) |
| **5** | Huấn luyện GNN & Baselines | **Đã hoàn thành** | 4 GNN × 5 seed (`266/57/57`, 200 epochs, `weighted_bce`) + 3 baseline × 5 seed (`LR`, `RF`, `ANN`). Toàn bộ 20 `.pt` & 5 `models.joblib` đồng bộ tại `experiments/official/` và `models/`. MPNN tốt nhất: Val `0.5828 ± 0.0031`, Test AUC-PR `0.5945 ± 0.0139`. Kiểm định công bằng `06f`: PyTorch MLP `[64, 32]` khớp giao thức cho `0.6155` vs sklearn `0.6117` ($p_{\text{Holm}} = 1.000$) |
| **6** | Đánh giá, Calibration & Thống kê | **Đã hoàn thành** | RF `0.6198`, ANN `0.6117`, MPNN `0.5945` (paired cluster bootstrap 10k vòng, $p_{\text{Holm}}=0.0588$ vs RF; $0.0528$ vs ANN; F1 phân ngưỡng $p_{\text{Holm}} \ge 0.1720$). Hiệu chỉnh calibration `06f` (`ECE`, Brier decomposition, Platt scaling fit trên Val, $p_{\text{Holm}} = 0.003$): giảm Brier xuống `0.078–0.095` mà giữ nguyên AUC-PR. Đủ **14 nhóm kiểm định ý nghĩa thống kê & KTC 95% Holm–Bonferroni** xuyên suốt Bước 1–10 (`scripts/18_statistical_significance_suite.py`). Xem `results/tables/official/{model_comparison,significance_tests,significance_tests_threshold,calibration_comparison,calibration_significance}.csv` |
| **7** | Đối sánh Readout Pooling | **Đã hoàn thành** | Huấn luyện 5 seeds cho `max`, `attention`, `mean_lastedge`. Biến thể `mean_lastedge` đạt Val AUC-PR 0.5921 (+0.0093 so với mean 0.5828 < ngưỡng 0.0100 của D4) -> Giữ `mpnn` mean pooling làm backbone. Xem `PHASE_1_REPORT.md` |
| **8** | Giải thích & Độ tin cậy XAI | **Đã hoàn thành** | Validation Dev (`xai_dev_validation.csv`, 200 đồ thị trên checkpoint chọn theo Val `seed 456`) và Đánh giá chính thức **6 explainers × 5 MPNN checkpoints** đồng bộ trên **1.222 đồ thị Test EPL** (57 trận) cho Fidelity/Gate D17, Adebayo, Benchmark/Determinism & Robustness 5 chế độ nhiễu (`xai_gate_d17_extended.csv`, `xai_parameter_randomization.csv`, `xai_benchmark_and_determinism.csv`, `xai_perturbation_reliability.csv`). Gate D17 5/5 PASS cho `last_edge` (`+0.2337`), `edge_gradient` (`+0.2106`), `pg_explainer` (`+0.1967`, **59,62% mặt nạ suy biến về 0**), `gnn_explainer` (`+0.1468`, Adebayo cosine `0.8300`), còn `progressive_pass` FAIL (`-0.0201`). Khớp đồng bộ `official_test` (`OFFICIAL_VERIFIED`) & `shap_feature_importance.csv`. Xem `PHASE_3_REPORT.md` |
| **9** | Cross-Fitting & Tính Hybrid Centrality | **Đã hoàn thành** | Giao thức A/B sạch rò rỉ (`190/190` trận, `5.700/5.700` đồ thị, `GATE 0 PASS`), đồng bộ nguồn chính thức **`gnn_explainer`** (`Gate D17 5/5 PASS`, $\alpha^* = 0.75$ đạt `50/50` split-halves), co rút $m=20$, đối chứng cả **6/6 explainers** + `PageRank` + `Simple Hybrid` + `DF/MF/FW` & team-cluster CI (`gnn_explainer` $\Delta R^2_{\text{OOS}} = +0.0083$, cluster CI `[-0.0550, +0.0503]` với mọi `p_holm >= 0.6516` trên đủ 4 đầu ra; kiểm định Steiger Z thiên lệch `mean_x` $p_{\text{Holm}} = 0.018$; `Simple Hybrid Betw+ProgPass = +0.3517`). Xem `PHASE_4_REPORT.md` |
| **10**| Kiểm chứng ngoài La Liga & Tái lập | **Đã hoàn thành** | RQ1: `20/20` checkpoint 4 GNN × 5 seed trên `46.480` đồ thị La Liga (`MPNN 0.5901`, `transfer_significance` $p_{\text{Holm}} = 1.000$). RQ2: `6` explainers × `5` MPNN × `1.200` đồ thị (`PGExplainer` fit thuần từ 500 EPL Train, suy biến 58,4%; đối chứng hai giải `0/36` khác biệt sau Holm $p \ge 0.096$). RQ3: đồng bộ **6/6 explainers trên 11.400 đồ thị La Liga** (`394` cầu thủ; Half A/B OOS `379` với 4 đầu ra Holm & kiểm định thiên lệch `mean_x` La Liga $p_{\text{Holm}} = 0.024$), tái khẳng định `GNNExplainer` $\Delta R^2 = +0.0050$ (cluster CI `[-0.0076, +0.0162]`) và `Last-Edge` `+0.0784`. Xuất biểu đồ chính thức & `audit_pipeline.py` Bước 0–10 (`55 PASS, 0 FAIL, 148 artifacts, 248 pytest`). Xem [`docs/research/CROSS_LEAGUE_EVALUATION.md`](docs/research/CROSS_LEAGUE_EVALUATION.md) & `PHASE_5_REPORT.md` |

---

## 4. Trạng thái các Quyết định Nghiên cứu (Research Decisions)

Tất cả các quyết định nghiên cứu được hoàn thiện và chuẩn hóa đầy đủ tại `docs/decisions/`:

- **[Decision 0001: Quy tắc gán nhãn](docs/decisions/0001-quy-tac-gan-nhan.md)**: `Đã chốt (Finalized)`. Chọn bài toán phân loại nhị phân mức possession với mục tiêu cú sút (`has_shot`), tỷ lệ dương 14,26% trước cắt hậu-sút và 13,66% trên 45.047 đồ thị chính thức sau cắt.
- **[Decision 0002: Công thức Hybrid Centrality](docs/decisions/0002-cong-thuc-hybrid-centrality.md)**: `Đã chốt (Finalized)`. Chốt công thức kết hợp tuyến tính với chuẩn hóa Percentile Rank, nguồn XAI chính thức `gnn_explainer` và tham số $\alpha^* = 0.75$ (`configs/hybrid_centrality.yaml`).
- **[Decision 0003: Đơn vị đồ thị và Ngưỡng độ dài](docs/decisions/0003-don-vi-do-thi-cho-xai.md)**: `Đã chốt (Finalized)`. Đồ thị possession cắt trước cú sút đầu tiên, ngưỡng lọc tối thiểu $\ge 4$ cạnh cho XAI.
- **[Decision 0004: Chọn Premier League 2015/2016](docs/decisions/0004-main-dataset-premier-league-2015-16.md)**: `Đã chấp thuận (Accepted)`. 380 trận đấu hoàn chỉnh.
- **[Decision 0005: Readout Pooling cho MPNN](docs/decisions/0005-readout-mpnn.md)**: `Đã chốt (Finalized)`. Duy trì MPNN Mean Pooling nguyên bản theo quy tắc D4 (margin +0.0093 < 0.0100).
- **[Decision 0006: Giao thức thực nghiệm XAI](docs/decisions/0006-giao-thuc-xai.md)**: `Đã chốt (Finalized)`. Chốt giao thức Cross-Fitting 5-fold, Cổng Gate D17 và phân chia Set A / Set B (190 / 190 trận).

---

## 5. Hướng dẫn cài đặt và Tái lập Thực nghiệm

### 5.1. Thiết lập môi trường

```bash
# Tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\activate          # Trên Windows
# source .venv/bin/activate     # Trên Linux / macOS

# Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# Cài đặt package xai_football ở chế độ editable
pip install -e .
```

### 5.2. Chạy pipeline bằng Scripts

```bash
# Bước 1: Kiểm toán dữ liệu thô
python scripts/00_audit_data.py

# Bước 2: Tiền xử lý và gán nhãn
python scripts/03_preprocess.py --config configs/data.yaml

# Bước 3: Xây dựng đồ thị possession
python scripts/04_build_graphs.py --config configs/data.yaml

# Bước 4: Chia tập dữ liệu theo trận (266/57/57 và giao thức Set A/B cho RQ3)
python scripts/05_make_splits.py --config configs/data.yaml
python scripts/make_advanced_splits.py

# Bước 5: Huấn luyện mô hình
# (a) Smoke test kiểm tra nhanh (1 epoch, subset nhỏ, thư mục cách ly official_smoke):
python scripts/06_train.py --model-config configs/model/mpnn.yaml --smoke-test

# (b) Huấn luyện single-seed (debug / kiểm tra nhanh):
python scripts/06_train.py --model-config configs/model/mpnn.yaml --seed 42

# (c) Huấn luyện multi-seed đầy đủ (5 seeds theo cấu hình configs/train.yaml):
python scripts/06_train.py --model-config configs/model/mpnn.yaml --seeds 42,123,456,789,1024

# (d) Huấn luyện baseline phi đồ thị (Logistic Regression, Random Forest, ANN):
python scripts/06_train_baselines.py --config configs/data.yaml

# Bước 6: Đánh giá mô hình và đối sánh (tự động phân luồng: partial -> partial_model_comparison.csv)
python scripts/07_evaluate.py --config configs/data.yaml

# Bước 7-8: Chạy giải thích 6 phương pháp trên checkpoint chọn theo Validation (seed 456) và kiểm định độ tin cậy 5-seed
python scripts/08_explain.py --model-config configs/model/mpnn.yaml --checkpoint models/paper_mpnn_5seed/456/best_model.pt --explainer all --split test
python scripts/09_evaluate_xai.py --config configs/data.yaml --run-id official_test
python scripts/17_xai_reliability_and_benchmark.py --modules V M5 P --workers 8
```

### 5.3. Khảo sát bằng Jupyter Notebooks

**11 notebook chính thức** được lưu trữ trong `notebooks/`, tuân thủ chuẩn `nbformat` v4:
- `notebooks/00_environment_and_reproducibility.ipynb`
- `notebooks/01_data_audit_and_collection.ipynb`
- `notebooks/02_preprocessing_and_labels.ipynb`
- `notebooks/03_graph_construction.ipynb`
- `notebooks/04_match_level_split.ipynb`
- `notebooks/05_model_training.ipynb`
- `notebooks/06_model_evaluation.ipynb`
- `notebooks/07_readout_pooling_comparison.ipynb`
- `notebooks/08_xai_explanation_and_gate_d17.ipynb`
- `notebooks/09_crossfit_hybrid_centrality.ipynb`
- `notebooks/10_oos_validation_and_case_studies.ipynb`

### 5.4. Kiểm toán độc lập toàn diện Bước 0–10 (Pipeline 0–10)

Toàn bộ Pipeline Bước 0–10 đã được rà soát, đồng bộ và kiểm toán độc lập bằng công cụ tự động:

```bash
# Sinh manifest bằng chứng thống nhất Bước 0–10
python scripts/generate_evidence_manifest.py

# Chạy kiểm toán độc lập toàn diện (yêu cầu strict exit code)
python scripts/audit_pipeline.py --strict

# Kiểm toán ở chế độ portable (dành cho reviewer checkout clone mới từ GitHub)
python scripts/audit_pipeline.py --mode portable

# Kiểm tra bộ test tích hợp và unit tests
pytest -ra tests/
```

- Báo cáo chi tiết: [`docs/reproducibility/PIPELINE_COMPLETION_AUDIT.md`](docs/reproducibility/PIPELINE_COMPLETION_AUDIT.md)
- Báo cáo máy đọc được: [`results/metadata/official/pipeline_audit.json`](results/metadata/official/pipeline_audit.json)
- Bằng chứng dự đoán nén: [`results/reproducibility/official_test_predictions_compact.csv.gz`](results/reproducibility/official_test_predictions_compact.csv.gz)
- Danh mục bằng chứng: [`results/reproducibility/evidence_manifest.json`](results/reproducibility/evidence_manifest.json)

Toàn bộ biểu đồ định dạng PNG (300 DPI) và SVG được tự động kết xuất vào `results/figures/official/`.

### 5.5. Kiểm thử ngoài trên La Liga 2015/16

Mô hình huấn luyện trên Premier League được giữ nguyên (không huấn luyện lại, không chọn lại ngưỡng)
và chạy trên toàn bộ 380 trận La Liga 2015/16.

```bash
# Dữ liệu La Liga: tải, tiền xử lý, dựng đồ thị (cùng mã nguồn và cấu hình với Premier League)
python scripts/01_download_data.py --config configs/data_cross_league_laliga.yaml --workers 4
python scripts/03_preprocess.py --config configs/data_cross_league_laliga.yaml
python scripts/04_build_graphs.py --config configs/data_cross_league_laliga.yaml

# Kiểm thử 4 GNN x 5 seed (RQ1) & Đánh giá 6 explainers x 5 MPNN checkpoints + RQ3 (6 explainers × 11.400 đồ thị) trên La Liga
python scripts/16_evaluate_cross_league_all_seeds.py
python scripts/14_evaluate_cross_league_laliga.py --force-rq1 --force-xai --force-rq3 --workers 10 --output-dir results/cross_league/official_5seed/script14
python scripts/15_plot_cross_league.py
```

- Kết quả và cách kiểm chứng: [`results/cross_league/official_5seed/README.md`](results/cross_league/official_5seed/README.md) và [`docs/research/CROSS_LEAGUE_EVALUATION.md`](docs/research/CROSS_LEAGUE_EVALUATION.md) (đã đồng bộ hoàn toàn giữa `results/cross_league/` và `results/cross_league/official_5seed/script14/`).

---

## 6. Kiểm thử và CI

Dự án tích hợp kiểm thử tự động với Pytest, Ruff và Black:

```bash
# Kiểm tra code style và import
ruff check .

# Kiểm tra định dạng code
black --check .

# Chạy toàn bộ unit tests
pytest -ra tests/
```

Workflow GitHub Actions được thiết lập tại `.github/workflows/ci.yml`.
