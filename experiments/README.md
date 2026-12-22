# experiments/ — Đầu ra thô của các lần chạy

Nơi chứa log, metric theo epoch, dự đoán theo tập và checkpoint từng seed của **từng lần chạy thực nghiệm**. Thư mục chính thức `experiments/official/` (bao gồm đủ 20 checkpoint `.pt` của 4 GNN × 5 seeds, các biến thể readout/ablation/calibration và 5 file `baselines/*/models.joblib` nén XZ < 26 MB/file) **được commit lên git** nhằm bảo đảm tái lập 100% trên máy khác; các lần chạy thử `official_debug/` và `pilot/` vẫn được `.gitignore` bỏ qua.

## Phân biệt ba thư mục dễ nhầm

| Thư mục | Chứa gì | Commit? |
|---|---|---|
| `experiments/official/` | Log, prediction parquets, manifest, 20 `.pt` seeds & 5 `models.joblib` chính thức | **Có** (trừ `official_debug/`, `pilot/`) |
| `models/` | Trọng số checkpoint đại diện & `paper_mpnn_5seed/`, `crossfit_set_a/` | **Có** (trừ `official_debug/`, `pilot/`) |
| `results/` | Bảng và hình **cuối cùng** đưa vào bài báo/khóa luận | **Có** |

## Cấu trúc thực tế của `experiments/official/`

```text
experiments/official/
├── {mpnn,gcn,gatv2,graphsage,mpnn_attn,mpnn_lastedge,mpnn_max}/
│   ├── aggregate_summary.json
│   └── {42,123,456,789,1024}/
│       ├── best_model.pt
│       ├── config_snapshot.yaml
│       ├── run_manifest.json
│       ├── training_history.csv
│       ├── validation_metrics.csv
│       ├── test_metrics.csv
│       └── {val,test}_predictions.parquet
├── baselines/{42,123,456,789,1024}/
│   ├── models.joblib
│   └── {validation,test}_metrics.csv
└── graph_ablation/<variant>/
    └── seed_{42..1024}_{metrics.json,test_predictions.parquet}
```

Nếu dùng `mlflow`, thư mục `mlruns/` cũng đã được `.gitignore` bỏ qua.

## Nguyên tắc

- Mỗi lần chạy phải ghi lại **seed** và **bản chụp cấu hình** — không có hai
  thứ này thì kết quả không tái lập được.
- Theo kế hoạch đã báo cáo với giảng viên, mỗi cấu hình chạy `n_runs = 5` lần
  để báo cáo trung bình và độ lệch chuẩn.
- Chỉ đánh giá trên **tập test một lần duy nhất**, sau khi đã chốt xong model
  và siêu tham số trên tập validation (Bước 6).
