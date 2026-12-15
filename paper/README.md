# paper/ — Bản thảo bài báo

Bản thảo tiếng Anh, viết lại từ ba tài liệu trong `docs/research/` và **chỉ dùng số liệu đã commit** trong `results/`.

**Tiêu đề:** *From Possession Graphs to Player Contribution: A Critical Evaluation of the Faithfulness, Stability and Downstream Utility of Graph Neural Network Explanations in Football*

## Cấu trúc

| Tệp | Vai trò |
|---|---|
| `main.tex` | Thân bài (article, natbib). Không có bảng số nào gõ tay. |
| `references.bib` | 53 tài liệu tham khảo, tất cả đều được trích trong bài. |
| `make_tables.py` | Sinh `tables/*.tex` trực tiếp từ CSV/JSON trong `results/` (20 bảng). |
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

1. Điền 9 chỗ `\todo{...}` trong `main.tex`: tên tác giả, đơn vị, email, URL/DOI kho mã, CRediT, tài trợ, xung đột lợi ích, lời cảm ơn.
2. Biên dịch và sửa lỗi dàn trang nếu có (bảng rộng đang dùng `\resizebox`).
3. Chuyển sang template của tạp chí/hội nghị đích.
4. Đối chiếu lại danh mục tham khảo với trang nhà xuất bản. Hai mục đang rút gọn tác giả bằng `and others` (`wang2024tacticai`, `amara2022graphframex`) cần điền đủ.
5. Cột mô tả các công trình liên quan trong Bảng 1 được viết từ hiểu biết chung về các bài đó; cần đọc lại bản gốc để xác nhận từng ô.

## Khác biệt so với tài liệu cũ trong repo

Bản thảo theo số liệu Phase 0/1 (`results/paper/`), nên **kết luận khác** với `docs/thesis/ket_qua_va_thao_luan.md`, `README.md` và `docs/research/CROSS_LEAGUE_EVALUATION.md`:

- Kết quả Hybrid Centrality dựa trên PGExplainer (ΔR² = +0,079) **không còn** sau khi vá rò rỉ Set A/B (ΔR² = −0,123). Bài báo trình bày cả hai và coi đây là một phát hiện.
- Hai explainer học được (GNNExplainer, Edge-gradient) không tăng R² ngoài mẫu so với betweenness; chỉ hai heuristic không dùng mô hình (Progressive-pass, Last-edge) có tăng.
- Mọi điểm XAI cấp cầu thủ tương quan mạnh với vị trí trung bình trên sân; sau khi khử vị trí, tương quan với KP/90 và xA/90 về xấp xỉ 0.
- PGExplainer "qua" cổng fidelity trên cả 5 checkpoints MPNN (`+0,197`), nhưng trung bình 60% mặt nạ bão hòa về 0 (100% trên Set B).
- Bảng dữ liệu dùng số trực tiếp từ báo cáo pipeline (`results/tables/{official,cross_league_laliga}/data_pipeline_summary.csv`, `graph_build_report.csv`, `preprocessing_impact_summary.csv` — 6.153 đồ thị dương EPL = 13,66%; 5.670 đồ thị dương La Liga = 12,20%), khớp SHA-256 trong `results/metadata/official/data_provenance_manifest.json`.

- Báo cáo chia dữ liệu song song hai giao thức (`266/57/57` cho RQ1/RQ2 và `Set A/B 190/190` + `set_a_crossfit_5fold` cho RQ3) cùng kiểm toán rò rỉ đủ 6 explainer nằm trong `results/tables/official/split_protocols_*.csv` và `results/paper/leakage_audit_report.json`.
- Thí nghiệm graph structure ablation và sensitivity (`scripts/06e_graph_ablation.py`, 5 seeds, paired cluster bootstrap 10.000 lần) đã hoàn tất và được đưa vào Mục 5.1 (`tab_graph_ablation`) cùng Phụ lục (`tab_graph_sensitivity`). Độ tin cậy XAI đa nhiễu (5 chế độ perturbation) và chuyển giao zero-shot đủ 6 phương pháp × 5 checkpoints trên La Liga cũng đã hoàn tất (`tab_robustness`, `tab_transfer_xai`). Các phân tích RQ3 mở rộng chưa chạy (so sánh với PageRank/simple hybrid, kiểm chứng chiến thuật độc lập, giao thức Set A/B trên La Liga) được ghi rõ ở Mục 7 của bài và **không** có tuyên bố nào dựa trên chúng.
