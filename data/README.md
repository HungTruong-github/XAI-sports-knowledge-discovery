# data/ — Dữ liệu

**Toàn bộ nội dung dữ liệu KHÔNG được commit lên git** (xem `.gitignore`).
Chỉ cấu trúc thư mục, file README và `data/splits/` được commit.

Dữ liệu chảy một chiều: `raw → interim → processed`. Không bao giờ sửa trực
tiếp `raw/` — mọi biến đổi phải đi qua code trong `src/xai_football/data/`
để đảm bảo tái lập được (reproducibility).

## Các thư mục

### `raw/`
Dữ liệu thô tải từ **StatsBomb Open Data** ([https://github.com/statsbomb/open-data](https://github.com/statsbomb/open-data)), **giữ nguyên không chỉnh sửa**:

- Premier League 2015/16 (`competition_id=2`, `season_id=27`, 380 trận / 760 tệp JSON, `~1,28 GB`): [https://github.com/statsbomb/open-data/tree/master/data/matches/2](https://github.com/statsbomb/open-data/tree/master/data/matches/2)
- La Liga 2015/16 (`competition_id=11`, `season_id=27`, 380 trận / 760 tệp JSON, `~1,26 GB`): [https://github.com/statsbomb/open-data/tree/master/data/matches/11](https://github.com/statsbomb/open-data/tree/master/data/matches/11)
- Sự kiện & đội hình gốc: [data/events](https://github.com/statsbomb/open-data/tree/master/data/events) · [data/lineups](https://github.com/statsbomb/open-data/tree/master/data/lineups)

```
raw/{competition_id}/{season_id}/{match_id}.json
raw/{competition_id}/{season_id}/{match_id}.lineups.json
```

**Lệnh tải tự động về đúng cấu trúc thư mục:**

```bash
python scripts/01_download_data.py --config configs/data.yaml --workers 4
python scripts/01_download_data.py --config configs/data_cross_league_laliga.yaml --workers 4
python scripts/01_download_data.py --config configs/data.yaml --provenance-only   # kiểm tra SHA-256
```

Lưu nguyên JSON gốc để truy vết lại và không phải gọi lại API nhiều lần
(Bước 1.4). Kèm theo log số trận, số event mỗi trận, tỉ lệ trận bị loại —
phục vụ phần mô tả dataset trong khóa luận.

### `interim/`
Dữ liệu trung gian đã qua tiền xử lý: possession sequence đã làm sạch, đã
chuẩn hóa tọa độ, đã gán nhãn (đầu ra Bước 2).

### `processed/`
Đồ thị possession đã đóng gói sẵn cho mô hình — danh sách đối tượng
`torch_geometric.data.Data` lưu dạng `.pt`, tách theo giải/mùa (Bước 3.4).
Có file này thì không phải dựng lại đồ thị mỗi lần huấn luyện.

### `splits/`  ← **CÓ commit lên git**
Danh sách `match_id` thuộc từng tập train/val/test, kèm seed.

Đây là **điều kiện bắt buộc để tái lập kết quả** và để đối sánh công bằng
giữa các backbone ở Tầng 2 (Bước 4). File nhỏ, dạng JSON, nên được commit.

### `external/`
Dữ liệu tham chiếu từ nguồn ngoài dùng để kiểm chứng Hybrid Centrality ở
Bước 9.4: key passes, assists, xA, xT...

## Lưu ý về nguồn dữ liệu và Provenance

- StatsBomb Open Data (`statsbombpy==1.22.0`) có điều khoản sử dụng riêng — cần trích dẫn đúng StatsBomb trong khóa luận và bài báo.
- Toàn bộ mã băm SHA-256 của dữ liệu thô (`raw/{competition_id}/{season_id}/*.json`), dữ liệu trung gian (`interim/`), đồ thị (`processed/`) và danh sách chia tập (`splits/`) được lưu và đối soát tự động tại `results/metadata/official/data_provenance_manifest.json`.
