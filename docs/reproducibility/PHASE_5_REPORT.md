# BÁO CÁO TÁI LẬP GIAI ĐOẠN 5: TRỰC QUAN HÓA, TÀI LIỆU VÀ KIỂM TOÁN TOÀN BỘ PIPELINE (BƯỚC 0–10)

**Dự án:** XAI Football — Graph Neural Networks & Explainable AI on Passing Networks  
**Nhánh:** `paper-test`  
**Mục tiêu:** Đồng bộ hóa toàn bộ hệ thống trực quan hóa (`results/figures/official/` & `paper/figures/`), nội dung Khóa luận (`docs/thesis/ket_qua_va_thao_luan.md`), tài liệu (`README.md`, `docs/`) và kiểm toán tái lập thống nhất Bước 0–10 (`scripts/audit_pipeline.py` & `results/reproducibility/evidence_manifest.json`).

---

## 1. Danh mục Biểu đồ Chính thức (`results/figures/official/`)

Toàn bộ các bộ biểu đồ chuẩn hóa kép (PNG 300 DPI + SVG vector) được sinh tự động bằng `scripts/12_generate_all_figures.py` từ dữ liệu sạch trong `results/tables/official/`, `results/paper/` và `results/cross_league/`:

1. `07_readout_comparison.png` / `.svg`: Đối sánh Validation AUC-PR và Test AUC-PR qua 5 seeds của 4 biến thể Readout Pooling MPNN (`mean`, `max`, `attention`, `mean_lastedge`).
2. `08_xai_fidelity_comparison.png` / `.svg`: Đối sánh Fidelity+, Fidelity- và Gate D17 giữa đầy đủ 6 thuật toán giải thích (`gnn_explainer`, `pg_explainer`, `edge_gradient`, `progressive_pass`, `last_edge`, `random`) trên `official_test` (MPNN seed 456, 1.222 đồ thị).
3. `08_xai_sparsity_fidelity_curves.png` / `.svg`: Đường cong quan hệ Sparsity–Fidelity trên 1.222 đồ thị Test.
4. `09_hybrid_alpha_optimization.png` / `.svg`: Đường cong quét tham số $\alpha \in [0.0, 1.0]$ trên Set A cho nguồn chính thức `gnn_explainer` với cực trị đồng thuận $\alpha^* = 0.75$ (50/50 repeated split-halves).
5. `09_hybrid_vs_centrality_scatter.png` / `.svg`: Biểu đồ phân tán trên 314 cầu thủ ngoài khung gỗ tập Set B giữa Betweenness Centrality và Hybrid Centrality ($\alpha^* = 0.75$, `gnn_explainer`), tô màu theo $xT/90$.
6. `10_top_players_ranking_shift.png` / `.svg`: Biểu đồ Dumbbell thể hiện chuyển dịch thứ bậc Percentile Rank của Top 12 cầu thủ Set B (`gnn_explainer`).
7. `10_case_study_pitch_plots.png` / `.svg`: Trực quan hóa sân bóng $120 \times 80$ với trọng số cạnh XAI.
8. `results/figures/12_cross_league_performance_degradation.png` / `.svg` & `13_cross_league_laliga_top_players.png` / `.svg`: Sinh bởi `scripts/15_plot_cross_league.py` cho đối sánh 20 checkpoint (4 GNN × 5 seeds) và Xếp hạng La Liga RQ3.

---

## 2. Đồng bộ hóa Tài liệu, Bài báo và Khóa luận

- `docs/thesis/ket_qua_va_thao_luan.md`: Thống nhất trọn vẹn số liệu RQ1 (`20` checkpoint + `06f` calibration), RQ2 (`6 explainers × 5 seeds × 1.222g`, kể cả hiện tượng suy biến mặt nạ `59.62%` của PGExplainer) và RQ3 sạch rò rỉ (`gnn_explainer` $\alpha^* = 0.75$, $\Delta R^2_{\text{OOS}} = +0.0083$, đa centrality PageRank & Simple Hybrid).
- `paper/`: `make_tables.py`, `make_figures.py` và `check_manuscript.py` duy trì `0 error(s)` và không có sai lệch số liệu với `results/`.
- `docs/reproducibility/PIPELINE_COMPLETION_AUDIT.md`: Tài liệu kiểm toán hợp nhất Bước 0–10 thay thế cho bản cũ Bước 0–6.

---

## 3. Lệnh tái lập và kiểm toán hợp nhất Bước 0–10

```bash
python scripts/12_generate_all_figures.py
python scripts/15_plot_cross_league.py
python scripts/generate_evidence_manifest.py
python scripts/audit_pipeline.py --strict
```
