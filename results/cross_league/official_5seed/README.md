# Kiểm thử ngoài EPL → La Liga 2015/16 với 4 GNN × 5 seed

Sinh bởi `scripts/16_evaluate_cross_league_all_seeds.py`. Mô hình huấn luyện trên Premier League
2015/16 (run `official`), **không** huấn luyện / tinh chỉnh / chọn lại ngưỡng trên La Liga; cả 380
trận La Liga là dữ liệu test.

| Tệp | Nội dung |
|---|---|
| `source_verification.csv` | 20 checkpoint chạy lại trên test EPL, so với dự đoán và chỉ số đã lưu (20/20 PASS) |
| `per_seed_metrics.csv` | Chỉ số từng seed trên test EPL và trên La Liga |
| `model_transfer_summary.csv` | Trung bình 5 seed, KTC 95% (bootstrap theo trận, 1000 lần), hiệu số La Liga − EPL |
| `per_team_metrics.csv` | AUC-PR / AUC-ROC theo từng đội La Liga |
| `curves.json` | Đường PR, ROC, hiệu chỉnh (xác suất trung bình 5 seed) |
| `predictions_laliga.parquet` | Xác suất của 20 mô hình cho 46.480 pha kiểm soát bóng |
| `manifest.json` | Giao thức, SHA-256 từng checkpoint, SHA-256 tệp đồ thị, commit git |
| `script14/` | Chạy lại `scripts/14_evaluate_cross_league_laliga.py` với `models/official/` đã kiểm chứng |

## Kết quả (trung bình 5 seed)

| Mô hình | AUC-PR test EPL | AUC-PR La Liga [KTC 95%] | Hiệu số [KTC 95%] | AUC-ROC EPL → La Liga |
|---|---|---|---|---|
| MPNN | 0.5996 | 0.5913 [0.5793, 0.6038] | −0.0082 [−0.0427, +0.0281] | 0.8756 → 0.8834 |
| GraphSAGE | 0.5159 | 0.5230 [0.5098, 0.5376] | +0.0071 [−0.0295, +0.0465] | 0.8503 → 0.8658 |
| GATv2 | 0.4620 | 0.4800 [0.4673, 0.4933] | +0.0179 [−0.0196, +0.0578] | 0.8408 → 0.8566 |
| GCN | 0.4526 | 0.4625 [0.4491, 0.4767] | +0.0099 [−0.0285, +0.0500] | 0.8310 → 0.8491 |

Không mô hình nào có hiệu số AUC-PR khác 0 có ý nghĩa thống kê.

## Khác với `results/cross_league/model_transfer_metrics.csv`

Bảng cũ ở thư mục cha ghi GCN / GATv2 / GraphSAGE sụt 25–36% AUC-PR trên La Liga. Con số đó
không tái lập được với checkpoint chính thức: cả script này lẫn `script14/model_transfer_metrics.csv`
(chính script 14, chạy với `models/official/` có SHA-256 trùng `results/metadata/official/experiment_manifest.json`)
đều cho GCN 0.461, GATv2 0.483, GraphSAGE 0.524. Manifest của bảng cũ không ghi SHA checkpoint nên
chưa xác định được nó đã dùng tệp trọng số nào. Bảng cũ và các kết luận dựa trên nó trong
`docs/research/CROSS_LEAGUE_EVALUATION.md` chưa được sửa.
