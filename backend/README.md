# backend/ — API của ứng dụng trình diễn (FastAPI)

Ứng dụng cho thấy mô hình **đã huấn luyện trên Premier League 2015/16** dự đoán thế nào trên
**toàn bộ 380 trận La Liga 2015/16**. Backend không huấn luyện gì: nó chỉ nạp 20 checkpoint
(`experiments/official/<model>/<seed>/best_model.pt`), đọc kết quả kiểm thử và gọi `xai_football`
để suy luận / giải thích.

## Chuẩn bị (một lần)

Cần có sẵn (không nằm trong git): `experiments/official/`, `data/raw/11/27/`,
`data/interim/cross_league_laliga/`, `data/processed/cross_league_laliga/`, `data/external/laliga_matches.json`.

```bash
pip install -r requirements.txt -r backend/requirements.txt
python scripts/16_evaluate_cross_league_all_seeds.py   # kiểm thử 4 GNN x 5 seed, ~20 phút CPU
python backend/build_app_data.py                        # dữ liệu cho web + tự kiểm, ~3 phút
cd frontend && npm install && npm run build && cd ..
```

## Chạy

```bash
python backend/run.py        # http://127.0.0.1:8000  (API + giao diện đã build)
python -m pytest backend/tests tests/test_cross_league_all_seeds.py -q
```

Khi phát triển giao diện: chạy thêm `npm run dev` trong `frontend/` (cổng 5173, tự chuyển `/api` sang cổng 8000).

## Endpoint

| Endpoint | Nội dung |
|---|---|
| `GET /api/overview` | Bảng EPL test so với La Liga (trung bình 5 seed, KTC 95%), giao thức, kết quả kiểm chứng |
| `GET /api/models` | Đường PR/ROC, hiệu chỉnh, chỉ số theo đội, SHA-256 của 20 checkpoint |
| `GET /api/matches`, `/api/matches/{id}` | Danh sách trận; từng pha kiểm soát bóng kèm xác suất của mô hình |
| `GET /api/possessions/{match}/{pos}` | Đồ thị chuyền bóng, nhãn thật, xác suất của cả 20 mô hình |
| `GET /api/possessions/{match}/{pos}/explain` | Giải thích: `method=occlusion` (bỏ từng đường chuyền) hoặc `gnn_explainer` |
| `GET /api/players`, `/api/centrality` | Ảnh hưởng của cầu thủ theo mô hình; bảng Hybrid Centrality |
| `GET /api/teams/{id}/network?match_id=` | Mạng chuyền bóng của một đội trong một trận |

Mô hình mặc định của giao diện: MPNN seed 789 (seed có AUC-PR validation Premier League cao nhất).
