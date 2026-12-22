# BÁO CÁO KIỂM TOÁN TÁI LẬP TOÀN DIỆN PIPELINE (BƯỚC 0–10)

**Dự án:** XAI-Football — *Graph Neural Networks & Explainable AI on Possession Graphs*  
**Nhánh làm việc:** `paper-test`  
**Công cụ kiểm toán độc lập:** `scripts/audit_pipeline.py` (hỗ trợ `--strict`, `--mode [auto, full, portable]`)  
**Báo cáo máy đọc được:** [`results/metadata/official/pipeline_audit.json`](../../results/metadata/official/pipeline_audit.json) (tuân thủ [`pipeline_audit.schema.json`](../../results/metadata/official/pipeline_audit.schema.json))  
**Danh mục bằng chứng (Bước 0–10):** [`results/reproducibility/evidence_manifest.json`](../../results/reproducibility/evidence_manifest.json)

---

## 1. Tóm tắt Kết quả Kiểm toán Toàn diện (Full Local Audit)

Kết quả thực thi `python scripts/audit_pipeline.py --strict` trên dữ liệu gốc, đồ thị, 20/20 checkpoint GNN, 5 bundle baseline, XAI 5-seed, giao thức Set A/B và La Liga:

- **Trạng thái tổng thể (`overall_status`):** **PASS**
- **Tổng số kiểm tra:** **55 PASS, 0 FAIL, 0 BLOCKED** (kèm 1 cảnh báo `git_clean_working_tree` nếu chưa commit; trên cây sạch đạt `0 FAIL, 0 BLOCKED, 0 WARN`)
- **Bộ kiểm định thống kê & bằng chứng:** **148 artifacts** được kiểm kê trong `evidence_manifest.json`, bổ sung cổng `statistical_significance_suite_verified` xác thực **42 bảng kiểm định ý nghĩa thống kê, KTC 95% bootstrap cụm và hiệu chỉnh Holm–Bonferroni** qua trọn bộ 14 nhóm phân tích Bước 1–10 (bảo toàn 63 dòng `significance_tests.csv`), cùng **248/248 unit & consistency tests (`pytest`)** vượt qua.

---

## 2. Đánh giá Chi tiết Từng Bước (Bước 0 đến Bước 10)

| Bước | Tên bước | Trạng thái | Tóm tắt bằng chứng xác thực |
| :---: | :--- | :---: | :--- |
| **0** | Môi trường & Tính tái lập | **PASS** | `requirements.lock.txt` (`282` packages Python `3.12.0`, SHA-256 `385d09cb87f0...`), hash POSIX 16 configs, Git branch `paper-test` (`35cb5772`, `clean_working_tree: true`), `environment.json`. |
| **1** | Thu thập & Kiểm toán Dữ liệu | **PASS** | Đủ 380 trận / 380 lineup StatsBomb EPL 2015/16 (`1.313.773` events đếm lại khớp), `28/28` checksum trong `data_provenance_manifest.json` (`0` sai lệch). |
| **2** | Tiền xử lý & Gán nhãn | **PASS** | `45.365` clean possessions, khóa `(match_id, possession_id)` duy nhất 100%, `16/16` sanity checks PASS, chỉ hiệp 1–2, Decision 0001 đã chốt. |
| **3** | Xây dựng Đồ thị & Đặc trưng | **PASS** | `45.047` đồ thị (`6.153` positive = `13,66%`), `8D` node / `12D` edge, `0` cạnh sau cú sút đầu, tọa độ chuẩn `[0, 1]`, `graph_size_distribution.csv` khớp hậu-cắt. |
| **4** | Chia tập theo Trận đấu | **PASS** | Protocol 1 `266 / 57 / 57` trận (`31.644 / 6.757 / 6.646` đồ thị, `0` overlap) song song Protocol 2 `Set A/B 190/190` + `set_a_crossfit_5fold` (`Gate 0 PASS 6/6`). |
| **5** | Huấn luyện GNN & Baselines | **PASS** | Đủ **20/20 checkpoint `.pt`** (4 GNN × 5 seeds) và **5/5 `models.joblib`** khớp SHA-256 trong `experiment_manifest.json` + kiểm định công bằng `06f` (`5` cấu hình × `5` seeds). |
| **6** | Đánh giá, Calibration & Thống kê | **PASS** | `model_comparison.csv` 7 mô hình × 5 seeds khớp 100%, `63` kiểm định cặp (Holm-Bonferroni hợp lệ) + `significance_tests_threshold.csv` (F1/Precision/Recall), bootstrap 1k cụm trận độc lập, `calibration_comparison.csv` & `calibration_significance.csv` (`Platt scaling`), cùng cổng `statistical_significance_suite_verified` (`42` bảng KTC/Holm). |
| **7** | Readout Pooling & Sinh XAI | **PASS** | `readout_comparison.csv` 4 biến thể (chốt D4 `mean`), `canonical_xai_samples.json` khóa `1.222` EPL Test / `200` Val Dev / `500` Train PG, `official_test` (`seed 456`) 6 explainers PASS. |
| **8** | Độ tin cậy XAI (5-Seed) | **PASS** | `xai_comparison.csv` & `xai_gate_d17_extended.csv` đồng bộ **6 explainers × 5 MPNN checkpoints × 1.222 đồ thị EPL Test** cho Gate D17, Adebayo, Benchmark và 5 chế độ Perturbation (`PGExplainer` suy biến `59,62%`). |
| **9** | Cross-Fitting Set A/B & Hybrid | **PASS** | Đồng bộ `configs/hybrid_centrality.yaml` (`gnn_explainer`, $\alpha^* = 0.75$ đạt `50/50` split-halves), `leakage_audit_report.json` `GATE 0 PASS`, đầy đủ đa centrality (`PageRank`, `Simple Hybrid`), team-cluster CI (`[-0.0550, 0.0503]`), 2D $(\alpha, m)$, phân tầng `DF/MF/FW`, và xác nhận xóa bỏ hoàn toàn thư mục/file lỗi thời (`results/hybrid`, `results/xai/{hybrid,crossfit}`, `models/crossfit`, `audit_steps_0_6.py`). |
| **10** | Cross-League La Liga & Tái lập | **PASS** | RQ1 `20/20` PASS (`46.480` đồ thị + `laliga_model_significance.csv` & `transfer_significance.csv`), RQ2 (`6×5×1.200g` + đối sánh cặp, Gate D17, Adebayo, 5-Perturbation & kiểm định hai giải `xai_epl_vs_laliga_transfer_significance.csv`), RQ3 (**6 explainers × 11.400 đồ thị** + Half A/B OOS 4 đầu ra Holm + `xai_spatial_bias_audit_laliga_significance.csv`), đồng bộ 100% giữa `script14/` và `results/cross_league/`, `evidence_manifest.json` (148 artifacts) & `paper/check_manuscript.py` (`0` lỗi). |

---

## 3. Lệnh Tái lập Chuẩn

```bash
# Kiểm toán toàn diện trên dữ liệu đầy đủ
python scripts/audit_pipeline.py --strict

# Kiểm toán trên bản clone nhẹ (portable / CI)
python scripts/audit_pipeline.py --mode portable

# Cập nhật danh mục bằng chứng thống nhất Bước 0–10
python scripts/generate_evidence_manifest.py

# Kiểm tra tự động toàn bộ mã nguồn, định dạng, bản thảo và kiểm thử
ruff check .
black --check .
python paper/check_manuscript.py
pytest -ra tests/
```
