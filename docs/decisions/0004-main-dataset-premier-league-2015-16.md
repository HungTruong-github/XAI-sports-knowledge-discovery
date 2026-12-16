# 0004 — Bộ dữ liệu chính thức và dữ liệu kiểm thử chéo giải (StatsBomb Open Data)

- **Trạng thái:** Đã chốt chính thức
- **Phạm vi tác động:** Toàn bộ pipeline từ thu thập dữ liệu, tiền xử lý, dựng đồ thị, huấn luyện đến đánh giá XAI và kiểm thử chéo giải.

---

## 1. Phạm vi dữ liệu chính thức

Dự án sử dụng dữ liệu sự kiện bóng đá công khai từ **StatsBomb Open Data** (`https://github.com/statsbomb/open-data`), truy xuất qua thư viện `statsbombpy` (phiên bản khóa `1.22.0` trong `requirements.lock.txt`):

1. **Tập phát triển chính (Source Domain — `configs/data.yaml`, `run_name: "official"`):**
   - **Giải đấu / Mùa giải:** Premier League 2015/2016 (`competition_id: 2`, `season_id: 27`).
   - **Quy mô:** Toàn bộ **380 trận đấu** (20 câu lạc bộ, đủ 38 vòng đấu từ `2015-08-08` đến `2016-05-17`), **760 tệp JSON** (`380` tệp sự kiện + `380` tệp đội hình), **1.313.773 sự kiện thô**.

2. **Tập kiểm thử ngoại suy chéo giải (External Target Domain — `configs/data_cross_league_laliga.yaml`, `run_name: "cross_league_laliga"`):**
   - **Giải đấu / Mùa giải:** La Liga 2015/2016 (`competition_id: 11`, `season_id: 27`).
   - **Quy mô:** Toàn bộ **380 trận đấu** (20 câu lạc bộ, từ `2015-08-21` đến `2016-05-15`), **760 tệp JSON**, **1.295.354 sự kiện thô**.

---

## 2. Căn cứ lựa chọn và xác minh nguồn gốc (Provenance)

- **Tính đầy đủ cả mùa giải (Full Season Coverage):** Cả hai giải đấu đều cung cấp đầy đủ 380/380 trận đấu với trường `possession`, tọa độ sân chuẩn `120 × 80` đã chuẩn hóa hướng tấn công, định danh cầu thủ chuyền/nhận (`player_id`, `recipient_id`), vị trí thi đấu (`position`, lineups), kết quả đường chuyền (`pass.outcome`) và thông tin cú sút (`shot.outcome`, `statsbomb_xg`).
- **Xác minh toàn vẹn & tính tái lập:** Toàn bộ chữ ký SHA-256 của `1.520` tệp JSON thô, các tệp trung gian `.parquet`, tập đồ thị `graphs.pt`, danh sách chia tập `data/splits/` và các bảng tổng hợp được khóa trong [`results/metadata/official/data_provenance_manifest.json`](../../results/metadata/official/data_provenance_manifest.json) và liên kết trực tiếp vào các manifest huấn luyện/đánh giá (`experiment_manifest.json`, `pipeline_audit.json`).

---

## 3. Giới hạn phạm vi dữ liệu đã ghi nhận

1. **Phạm vi một mùa giải lịch sử (`2015/2016`):** Tập phát triển chỉ bao phủ mùa giải Ngoại hạng Anh 2015/16 (và đối chiếu ngoài mẫu trên La Liga 2015/16); mô hình phản ánh đặc trưng chiến thuật của giai đoạn này.
2. **Sự phụ thuộc trong cùng trận đấu (Non-i.i.d. possessions):** `45.365` possessions sạch đến từ `380` trận đấu không phải các quan sát độc lập hoàn toàn do dùng chung đội hình, đối thủ và bối cảnh trận đấu. Mọi bước chia `Train/Val/Test`, cross-fitting và kiểm định thống kê bootstrap đều nhóm chặt chẽ ở cấp độ `match_id`.
3. **Giới hạn dữ liệu sự kiện on-ball:** Không có tọa độ theo dõi liên tục (tracking) của cầu thủ không chạm bóng.
