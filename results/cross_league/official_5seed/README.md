# Kiểm thử ngoài EPL → La Liga 2015/16 với 4 GNN × 5 seed

Sinh bởi `scripts/16_evaluate_cross_league_all_seeds.py`. Mô hình huấn luyện trên Premier League
2015/16 (run `official`), **không** huấn luyện / tinh chỉnh / chọn lại ngưỡng trên La Liga; cả 380
trận La Liga là dữ liệu test.

| Tệp | Nội dung |
|---|---|
| `source_verification.csv` | 20 checkpoint chạy lại trên test EPL, so với dự đoán và chỉ số đã lưu (20/20 PASS) |
| `per_seed_metrics.csv` | Chỉ số từng seed trên test EPL và trên La Liga |
| `model_transfer_summary.csv` | Trung bình 5 seed, KTC 95% (bootstrap theo trận, 2000 lần trong `laliga_model_metric_ci.csv`), hiệu số La Liga − EPL |
| `per_team_metrics.csv` | AUC-PR / AUC-ROC theo từng đội La Liga |
| `curves.json` | Đường PR, ROC, hiệu chỉnh (xác suất trung bình 5 seed) |
| `predictions_laliga.parquet` | Xác suất của 20 mô hình cho 46.480 pha kiểm soát bóng |
| `manifest.json` | Giao thức, SHA-256 từng checkpoint, SHA-256 tệp đồ thị, commit git |
| `script14/` | Chạy lại `scripts/14_evaluate_cross_league_laliga.py` với `models/official/` đã kiểm chứng |

## Kết quả (trung bình 5 seed)

| Mô hình | AUC-PR test EPL | AUC-PR La Liga [KTC 95%] | Hiệu số [KTC 95%] | AUC-ROC EPL → La Liga |
|---|---|---|---|---|
| MPNN | 0.5945 | 0.5901 [0.5778, 0.6023] | −0.0044 [−0.0410, +0.0315] | 0.8725 → 0.8819 |
| GraphSAGE | 0.5159 | 0.5230 [0.5094, 0.5378] | +0.0071 [−0.0307, +0.0461] | 0.8503 → 0.8658 |
| GATv2 | 0.4600 | 0.4795 [0.4666, 0.4933] | +0.0195 [−0.0197, +0.0596] | 0.8395 → 0.8557 |
| GCN | 0.4526 | 0.4625 [0.4489, 0.4767] | +0.0099 [−0.0288, +0.0496] | 0.8310 → 0.8491 |

Không mô hình nào có hiệu số AUC-PR khác 0 có ý nghĩa thống kê.

## Đồng bộ với thư mục `results/cross_league/`

Toàn bộ kết quả RQ1 (`model_transfer_metrics.csv`) và RQ2 (`xai_transfer_*` trên đủ **1.200 đồ thị La Liga × 5 MPNN checkpoints** cho cả 6 explainers, Adebayo và Multi-Perturbation Robustness) sinh từ `script14/` với `models/official/` và `models/paper_mpnn_5seed/` đã được đồng bộ 100% lên thư mục cha `results/cross_league/`. Bảng cũ trước đây (từng ghi sai lệch ở GCN/GATv2/GraphSAGE) đã được thay thế hoàn toàn.
