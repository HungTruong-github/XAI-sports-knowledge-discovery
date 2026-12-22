# results/ — Kết quả thực nghiệm, Bảng số liệu & Xuất xứ (Provenance)

Thư mục `results/` lưu trữ toàn bộ bảng số liệu, biểu đồ trực quan hóa và siêu dữ liệu xuất xứ (provenance metadata) phục vụ cho báo cáo khóa luận và công bố khoa học. Khác với dữ liệu thô (`data/raw/`) và các log thử nghiệm `pilot/` hoặc `official_debug/`, toàn bộ bảng kết quả, hình ảnh và manifest tại đây được theo dõi bằng Git để bảo đảm tính minh bạch và khả năng tái lập.

---

## 1. Cấu trúc thư mục hiện hành

```text
results/
├── figures/
│   ├── official/                 # Biểu đồ chính thức (PNG 300 DPI + SVG vector)
│   └── 12_*, 13_*                # Biểu đồ chuyển miền La Liga
├── metadata/official/            # Provenance trung tâm: environment.json, pipeline_audit.json, experiment_manifest.json, data_provenance_manifest.json
├── tables/
│   ├── official/                 # Bảng kết quả EPL chính thức (model_comparison.csv, significance_tests.csv, calibration_comparison.csv, graph_ablation_*, hybrid_centrality_*)
│   └── cross_league_laliga/      # Bảng tóm tắt pipeline dữ liệu và đồ thị La Liga 2015/16
├── paper/                        # Bảng Phase 0/1 chính thức cho Gate D17, 5-seed XAI, Adebayo, Perturbation, Ranking Stability & Spatial Bias Audit
├── cross_league/
│   ├── official_5seed/script14/  # Kết quả chuyển giao RQ1 (20 checkpoints), RQ2 (6 explainers × 5 MPNN × 1.200g) & RQ3 (6 explainers × 11.400g + Half A/B)
│   └── *.csv, *.json             # Bản đồng bộ phục vụ scripts/15_plot_cross_league.py
├── xai/
│   ├── official/mpnn/official_test/ # Giải thích XAI chính thức trên MPNN seed 456 (1.222 đồ thị Test EPL)
│   └── paper_clean/              # Giải thích sạch rò rỉ Set A/B cho đủ 6/6 explainers
└── reproducibility/              # Số liệu từng seed (all_models_*_all_seeds.csv), predictions nén & evidence_manifest.json (148 artifacts)
```

---

## 2. Cơ chế Xuất xứ & Chống nhầm lẫn số liệu (Provenance Integrity)

1. **Không tự động chọn run theo thứ tự bảng chữ cái:**
   - `scripts/09_evaluate_xai.py` yêu cầu truyền rõ `--run-id` hoặc `--xai-dir` (run chính thức hiện hành là `official_test`).
2. **Cách ly các lần chạy thử nghiệm (`pilot`, `smoke`, `partial`):**
   - Các lần chạy `--smoke-test`, `--allow-partial` hoặc cấu hình `configs/data_pilot.yaml` không bao giờ ghi đè lên `results/tables/official/model_comparison.csv` hay `xai_comparison.csv`.
3. **Khóa mã băm SHA-256 thống nhất Bước 0–10:**
   - Toàn bộ bảng kết quả và manifest được đối chiếu tự động bởi `scripts/audit_pipeline.py --strict` (`55` hạng mục kiểm toán PASS) và liệt kê đủ `148` artifact tại `results/reproducibility/evidence_manifest.json`.
4. **Ghi file an toàn nguyên tử (`save_atomic_csv`, `save_atomic_json`):**
   - Toàn bộ script xuất dữ liệu qua tệp tạm rồi thay thế nguyên tử bằng `os.replace`, tránh hỏng bảng khi gián đoạn.

---

## 3. Danh mục các nhóm kết quả chính thức

| Thành phần | Nguồn / Giao thức | Quy mô mẫu & Seeds | Giá trị chính thức tiêu biểu |
|---|---|---|---|
| `tables/official/model_comparison.csv` | `266/57/57` EPL 2015/16 | 7 mô hình × 5 seeds (`42,123,456,789,1024`), `6.646` đồ thị Test | RF `0.6198`, ANN `0.6117`, MPNN **`0.5945 ± 0.0139`** |
| `tables/official/significance_tests.csv` | Paired match-cluster bootstrap (`10.000` vòng) | 21 cặp × 3 độ đo (Holm–Bonferroni) | MPNN dẫn đầu nhóm GNN ($p_{\text{Holm}} < 0.01$); khác biệt vs RF/ANN có $p_{\text{Holm}} \ge 0.0528$ |
| `tables/official/graph_ablation_comparison.csv` | `scripts/06e_graph_ablation.py` (50 epochs) | 6 biến thể cấu trúc × 5 seeds | `mpnn_full` `0.5991` > `shuffled_edges` `0.5629` > `no_edge_attr` `0.5311` > `no_mp` `0.5240` ($p_{\text{Holm}} = 0.021$) |
| `paper/xai_gate_d17_extended.csv` | `scripts/17_xai_reliability_and_benchmark.py` | 6 explainers × 5 MPNN checkpoints × `1.222` đồ thị Test | 4/5 phương pháp PASS Gate D17 5/5 (`gnn_explainer` `+0.1468`, `pg_explainer` `+0.1967` nhưng suy biến `59.62%`); `progressive_pass` FAIL (`-0.0201`) |
| `tables/official/hybrid_centrality_comparison.csv` & `paper/hybrid_by_explainer_comparison.csv` | Giao thức Set A/B `190/190` sạch rò rỉ | `5.700/5.700` đồ thị, `N = 314` Set B (`gnn_explainer`, $\alpha^* = 0.75$) | `GNNExplainer` $\Delta R^2_{\text{OOS}} = +0.0083$ (`[-0.0417, +0.0438]`, NS); đối chứng lịch sử rò rỉ `+0.0786` đã bác bỏ |
| `cross_league/official_5seed/script14/` | Zero-shot EPL → La Liga 2015/16 (`380` trận, `46.480` đồ thị) | 20 checkpoints RQ1; 6 explainers × 5 MPNN × `1.200g` RQ2; `11.400g` + Half A/B RQ3 | MPNN `0.5901`; thứ tự Gate D17 & kết luận âm tính cấp cầu thủ tái lập hoàn toàn |
