# paper/ — Bản thảo bài báo

Bản thảo tiếng Anh, viết lại từ ba tài liệu trong `docs/research/` và **chỉ dùng số liệu đã commit** trong `results/`.

**Tiêu đề:** *From Possession Graphs to Player Contribution: A Critical Evaluation of the Faithfulness, Stability and Downstream Utility of Graph Neural Network Explanations in Football*

## Cấu trúc

| Tệp | Vai trò |
|---|---|
| `main.tex` | Thân bài (article, natbib). Không có bảng số nào gõ tay. |
| `references.bib` | 53 tài liệu tham khảo, tất cả đều được trích trong bài. |
| `make_tables.py` | Sinh `tables/*.tex` trực tiếp từ CSV/JSON trong `results/` (23 bảng). |
| `make_figures.py` | Sinh `figures/fig1…fig6` (PDF + PNG 300 dpi) từ CSV trong `results/`. |
| `check_manuscript.py` | Kiểm tra tĩnh: ngoặc, môi trường, `\ref`/`\label`, khóa trích dẫn, tệp `\input`/hình, và đối chiếu mọi con số trong thân bài với `results/`. |

## Dựng lại

```bash
python paper/make_tables.py
python paper/make_figures.py
python paper/check_manuscript.py      # phải in "0 error(s)" và "none" ở hai dòng số liệu
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Máy dùng để viết **không có LaTeX**, nên bản thảo **chưa được biên dịch thử**; chỉ mới qua `check_manuscript.py`. Cách nhanh nhất để có PDF: tải cả thư mục `paper/` lên Overleaf (compiler: pdfLaTeX).

## Việc tác giả cần làm trước khi nộp

1. Điền các chỗ `\todo{...}` còn lại thuộc thông tin cá nhân/tổ chức trong `main.tex`: đồng tác giả (nếu có), đơn vị công tác (khoa/trường/thành phố), DOI lưu trữ (nếu phát hành Zenodo), tuyên bố CRediT, tài trợ, xung đột lợi ích và lời cảm ơn (đã điền sẵn tác giả liên hệ `Hung Truong`, email và URL kho mã GitHub; đã cập nhật đầy đủ danh sách tác giả cho `wang2024tacticai` và `amara2022graphframex` trong `references.bib`, đối chiếu nội dung Bảng 1, và đồng bộ Phụ lục `tab_hybrid_baselines`, `tab_position_strat`, `tab_sensitivity_2d` cùng Mục Hạn chế / `H4`–`H5`).
2. Biên dịch thử trên Overleaf hoặc môi trường cài TeX Live (`pdflatex main && bibtex main && pdflatex main && pdflatex main`) và kiểm tra dàn trang các bảng dùng `\resizebox`.
3. Chuyển sang template của tạp chí/hội nghị đích khi nộp.

## Thống nhất số liệu với khóa luận và tài liệu trong repo

Bản thảo `paper/` sử dụng **cùng một bộ số liệu Phase 0/1 chính thức** (`results/paper/`, `results/tables/official/`, `results/cross_league/official_5seed/`) với [`docs/thesis/ket_qua_va_thao_luan.md`](../docs/thesis/ket_qua_va_thao_luan.md), [`README.md`](../README.md) và [`docs/research/CROSS_LEAGUE_EVALUATION.md`](../docs/research/CROSS_LEAGUE_EVALUATION.md):

- Kết quả Hybrid Centrality dựa trên PGExplainer (ΔR² = +0,079) **không còn** sau khi vá rò rỉ Set A/B (ΔR² = −0,123). Cả bài báo lẫn khóa luận đều trình bày dòng đối chứng lịch sử này bên cạnh kết quả sạch để làm bằng chứng về rò rỉ dữ liệu.
- Hai explainer học được (GNNExplainer, Edge-gradient) không tăng R² ngoài mẫu so với betweenness; chỉ hai heuristic không dùng mô hình (Progressive-pass, Last-edge) có tăng.
- Mọi điểm XAI cấp cầu thủ tương quan mạnh với vị trí trung bình trên sân; sau khi khử vị trí, tương quan với KP/90 và xA/90 về xấp xỉ 0.
- PGExplainer "qua" cổng fidelity trên cả 5 checkpoints MPNN (`+0,197`), nhưng trung bình 60% mặt nạ bão hòa về 0 (100% trên Set B).
- Bảng dữ liệu dùng số trực tiếp từ báo cáo pipeline (`results/tables/{official,cross_league_laliga}/data_pipeline_summary.csv`, `graph_build_report.csv`, `preprocessing_impact_summary.csv` — 6.153 đồ thị dương EPL = 13,66%; 5.670 đồ thị dương La Liga = 12,20%), khớp SHA-256 trong `results/metadata/official/data_provenance_manifest.json`.

- Báo cáo chia dữ liệu song song hai giao thức (`266/57/57` cho RQ1/RQ2 và `Set A/B 190/190` + `set_a_crossfit_5fold` cho RQ3) cùng kiểm toán rò rỉ đủ 6 explainer nằm trong `results/tables/official/split_protocols_*.csv` và `results/paper/leakage_audit_report.json`.
- Thí nghiệm graph structure ablation và sensitivity (`scripts/06e_graph_ablation.py`, 5 seeds, paired cluster bootstrap 10.000 lần) đã hoàn tất và được đưa vào Mục 5.1 (`tab_graph_ablation`) cùng Phụ lục (`tab_graph_sensitivity`). Độ tin cậy XAI đa nhiễu (5 chế độ perturbation) và chuyển giao zero-shot đủ 6 phương pháp × 5 checkpoints trên La Liga (`tab_robustness`, `tab_transfer_xai`) cũng như kiểm định RQ3 mở rộng trên cả EPL (PageRank, Simple Hybrid, 50/50 split-halves, team-cluster CI) và La Liga (6 explainers × 11.400 đồ thị + Half A/B 190/190) đã hoàn tất và đồng bộ số liệu với `results/`.
