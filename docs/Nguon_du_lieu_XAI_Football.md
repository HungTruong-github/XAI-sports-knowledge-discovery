# Đặc tả Nguồn dữ liệu chính thức — XAI-Football

**Tài liệu quy chuẩn cho Bước 1 (Thu thập dữ liệu) và kiểm soát nguồn gốc (Data Provenance)**  
Tham chiếu quyết định: [`docs/decisions/0004-main-dataset-premier-league-2015-16.md`](decisions/0004-main-dataset-premier-league-2015-16.md)

---

## 1. Nguồn dữ liệu và phiên bản

Toàn bộ dữ liệu của đề tài được thu thập từ **StatsBomb Open Data** (`https://github.com/statsbomb/open-data`) thông qua thư viện Python `statsbombpy` phiên bản **`1.22.0`** (được khóa trong `requirements.lock.txt` và ghi nhận tự động trong `results/metadata/official/environment.json`).

Các script phụ trách Bước 1:
- `scripts/00_audit_data.py` — đối chiếu kho dữ liệu thực tế với `expected_matches` và xuất `dataset_inventory.csv`.
- `scripts/01_download_data.py` — tải sự kiện và đội hình theo cấu hình YAML (hỗ trợ đa luồng `--workers` kèm retry/backoff), xuất `collection_report.csv` và tự động cập nhật manifest mã băm `results/metadata/official/data_provenance_manifest.json`.
- Module lõi: `src/xai_football/data/collect.py`.

---

## 2. Quy mô hai bộ dữ liệu chính thức

| Tiêu chí | Premier League 2015/16 (`official`) | La Liga 2015/16 (`cross_league_laliga`) |
|---|---|---|
| Vai trò trong nghiên cứu | Tập phát triển chính (Train/Val/Test + Cross-fitting + XAI) | Tập kiểm thử ngoại suy chéo giải (External Zero-Shot Test) |
| Config | `configs/data.yaml` | `configs/data_cross_league_laliga.yaml` |
| `competition_id` / `season_id` | `2` / `27` | `11` / `27` |
| Khoảng thời gian thi đấu | `2015-08-08` đến `2016-05-17` | `2015-08-21` đến `2016-05-15` |
| Số trận đấu (`expected_matches = 380`) | **380** (20 đội) | **380** (20 đội) |
| Số tệp JSON thô (`*.json` + `*.lineups.json`) | **760** (`data/raw/2/27/`) | **760** (`data/raw/11/27/`) |
| Tổng sự kiện thô (`events_total`) | **1.313.773** (`3.457,3` / trận) | **1.295.354** (`3.408,8` / trận) |
| Possessions thô trong feed | **71.884** (`8.947` có cú sút) | **75.511** (`8.392` có cú sút) |
| Clean possessions (Bước 2) | **45.365** (`6.471` có cú sút = `14,26%`) | **46.720** (`5.910` có cú sút = `12,65%`) |
| Đường chuyền thành công (Bước 2) | **261.205** | **253.935** |
| Đồ thị PyG hợp lệ (Bước 3, sau cắt hậu-sút) | **45.047** (`6.153` dương = `13,66%`) | **46.480** (`5.670` dương = `12,20%`) |

Ngoài ra, dự án cung cấp cấu hình chạy thử nhanh 5 trận (`configs/data_pilot.yaml`, `run_name: "pilot"`) phục vụ smoke test pipeline, hoàn toàn tách biệt khỏi thư mục và bảng kết quả `official`.

---

## 3. Cấu trúc lưu trữ dữ liệu thô và trung gian

### 3.1. Dữ liệu thô (`data/raw/`)
- Sự kiện trận đấu: `data/raw/{competition_id}/{season_id}/{match_id}.json` (danh sách JSON event gốc theo thứ tự `index`).
- Đội hình & vị trí cầu thủ: `data/raw/{competition_id}/{season_id}/{match_id}.lineups.json` (dùng để ánh xạ vai trò `GK / DF / MF / FW` ở Bước 3).
- Toàn bộ `data/raw/`, `data/interim/` và `data/processed/graphs.pt` được `.gitignore` để giữ repository nhẹ; trên máy thực nghiệm đã tải đủ và xác thực từng tệp bằng SHA-256.

### 3.2. Dữ liệu trung gian (`data/interim/<run_name>/`)
1. `events.parquet`: Bảng sự kiện phẳng (canonical events) giữ lại toàn bộ loại sự kiện của trận đấu (`match_id`, `event_id`, `event_index`, `period`, `possession_id`, `possession_team_id`, `team_id`, `player_id`, `position_name`, `event_type`, `play_pattern`, `x`, `y`, thông tin `pass_*` và `shot_*`).
2. `possessions.parquet`: Bảng tóm tắt các possession sạch với khóa duy nhất `(match_id, possession_id)`, gồm số đường chuyền (`n_passes`), số cầu thủ (`n_players`), `has_shot`, `has_goal`, `shot_second`, `first_shot_index`, `n_shots`.
3. `possession_events.parquet`: Chi tiết các đường chuyền thành công của đội kiểm soát bóng dùng làm cạnh đồ thị.
4. `player_reference_stats.parquet`: Thống kê tham chiếu cấp cầu thủ (`key_passes`, `assists`, `xA`, số phút thi đấu từ lineups/events).

---

## 4. Cơ chế kiểm soát nguồn gốc và checksum (Data Provenance)

Để bảo đảm dữ liệu dùng để xuất bảng/bài báo khớp 100% với dữ liệu huấn luyện và đánh giá mô hình:

1. **Manifest nguồn gốc trung tâm (`results/metadata/official/data_provenance_manifest.json`):**
   - Ghi nhận phiên bản `statsbombpy`, cửa sổ thời gian snapshot (`earliest_mtime`, `latest_mtime`) của các tệp JSON thô, mã băm SHA-256 cho từng tệp trong `1.520` tệp JSON (`raw_files`), mã băm gộp cây thô (`raw_tree_sha256`), cùng SHA-256 của các tệp `.parquet`, `graphs.pt`, `graph_index.parquet`, `feature_names.json`, `data/splits/*.csv` và các bảng báo cáo Bước 1–2.
2. **Liên kết xuyên suốt vào Manifest mô hình và kiểm toán:**
   - `scripts/06_train.py`, `scripts/06_train_baselines.py`, `scripts/07_evaluate.py` và `scripts/08_explain.py` nhúng trường `dataset_provenance` (gồm `graphs_pt_sha256`, `possessions_parquet_sha256`, `raw_tree_sha256`, `provenance_manifest_sha256`) vào `run_manifest.json`, `experiment_manifest.json` và `xai_run_manifest.json`.
   - `scripts/audit_steps_0_6.py` chạy `verify_data_provenance_manifest()` ở Bước 1 để đối chiếu trực tiếp toàn bộ mã băm trên đĩa với manifest chính thức và đưa `data_provenance_manifest.json` vào `dataset_fingerprint` của `pipeline_audit.json`.

---

## 5. Quy tắc và giới hạn dữ liệu đã khóa

- **Không trộn dữ liệu phát triển và kiểm thử chéo giải:** La Liga 2015/16 được giữ tách biệt hoàn toàn để kiểm thử ngoại suy zero-shot.
- **Đơn vị độc lập là trận đấu:** Các possession trong cùng một trận chia sẻ đội hình, đối thủ và thế trận nên không độc lập hoàn toàn; mọi phép chia tập (`Train/Val/Test`, `Set A/Set B`, `5-fold`) và `cluster bootstrap` đều thực hiện theo `match_id`.
- **Phạm vi dữ liệu một mùa giải:** Kết quả phản ánh mùa giải 2015/16 và đặc thù sự kiện chạm bóng (không có dữ liệu tracking 25fps không bóng).
- **Lệnh xác minh nhanh Bước 1:**
  ```bash
  python scripts/00_audit_data.py --config configs/data.yaml
  python scripts/01_download_data.py --config configs/data.yaml --provenance-only
  ```
