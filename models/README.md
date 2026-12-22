# models/ — Model đã huấn luyện

Nơi lưu **trọng số model đã huấn luyện** (file `.pt`).
Các thư mục checkpoint chính thức (`models/official/`, `models/paper_mpnn_5seed/`, `models/crossfit_set_a/`) **được commit lên git** để mọi máy khác tái lập chính xác 100% số liệu (tổng dung lượng ~10,3 MB); mọi thư mục chạy thử nghiệm (`official_debug/`, `pilot/`) bị `.gitignore` bỏ qua.

> **Phân biệt với `src/xai_football/modeling/`:**
> - `src/xai_football/modeling/` = **mã nguồn định nghĩa kiến trúc** (có commit)
> - `models/` (thư mục này) = **trọng số checkpoint đã huấn luyện** (`official/`, `paper_mpnn_5seed/`, `crossfit_set_a/` có commit)

## Cấu trúc thực tế đã chuẩn hóa & commit

```text
models/
├── official/                 # Trọng số đại diện theo Validation cho từng kiến trúc
│   ├── mpnn_best.pt          # (Seed 456, Val AUC-PR = 0.5866)
│   ├── gcn_best.pt
│   ├── gatv2_best.pt
│   ├── graphsage_best.pt
│   └── mpnn_{max,attn,lastedge}_best.pt
├── paper_mpnn_5seed/         # Trọn bộ 5 seeds MPNN chính thức cho đánh giá XAI 5-seed
│   └── {42,123,456,789,1024}/
│       ├── best_model.pt
│       ├── config_snapshot.yaml
│       └── run_manifest.json
└── crossfit_set_a/           # Checkpoints MPNN sạch rò rỉ phục vụ Bước 9 (RQ3)
    ├── crossfit_train_manifest.json
    ├── fold_{1..5}/best_model.pt
    └── full_set_a/best_model.pt
```

Mỗi checkpoint chính thức đều đi kèm bản chụp cấu hình (`config_snapshot.yaml`) và chữ ký SHA-256 trong `run_manifest.json` / `experiment_manifest.json`.

## Model chính thức

Model GNN được chọn để đưa sang bước XAI dựa trên **tập Validation** (không dùng tập Test): **MPNN** dẫn đầu nhóm GNN qua 5 seeds (Val AUC-PR `0.5828 ± 0.0031`), với **seed 456** đạt đỉnh Validation (`0.5866`) làm checkpoint đại diện và đủ 5 checkpoint (`paper_mpnn_5seed/{42..1024}/best_model.pt`) cho đánh giá XAI 5-seed.
