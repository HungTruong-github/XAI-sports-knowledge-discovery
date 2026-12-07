# 0001 — Quy tắc gán nhãn possession

- **Trạng thái:** Đã chốt chính thức
- **Phạm vi:** Toàn bộ pipeline từ Bước 2 (tiền xử lý, gán nhãn) đến Bước 3–11 (dựng đồ thị, huấn luyện, đánh giá và XAI)
- **Cấu hình liên quan:** `configs/data.yaml` → `labeling` (`mode: "possession_level"`, `target: "shot"`, `shot_window_seconds: null`), `configs/graph.yaml` (`truncate_at_first_shot: true`)

---

## 1. Bối cảnh và định nghĩa chính thức (D1)

Bài toán 1 phân loại nhị phân ở cấp độ **possession graph**: dự đoán một pha kiểm soát bóng có dẫn đến cú sút của chính đội kiểm soát bóng hay không.

- **Định nghĩa nhãn dương (`has_shot = 1`)**: Pha kiểm soát bóng chứa ít nhất một sự kiện `Shot` của đội kiểm soát bóng (`team.id == possession_team.id`). Sự kiện của đối phương mang cùng mã `possession` được loại trừ khỏi tập đường chuyền và cú sút (`n_opponent_passes_excluded`, `n_opponent_shots_excluded`).
- **Chống rò rỉ hậu-sút (`truncate_at_first_shot: true`)**: Ở Bước 3, mọi đường chuyền xảy ra tại hoặc sau `event_index` của cú sút đầu tiên đều bị cắt bỏ. Các pha bóng sau khi cắt còn ít hơn 2 đường chuyền thành công bị loại khỏi tập đồ thị.

---

## 2. Cơ sở khoa học của lựa chọn nhãn `shot` và so sánh các phương án thay thế

Lựa chọn mục tiêu **`shot` (`has_shot`)** ở cấp **possession** thay cho `goal` hoặc ngưỡng `shot_xg` cao được chứng minh trên hai phương diện lý thuyết và định lượng (`results/tables/official/label_comparison.csv` và `results/tables/official/preprocessing_impact_summary.csv`):

1. **Phân biệt bài toán tạo cơ hội (`shot`) và bài toán chuyển hóa bàn thắng (`goal`):**
   - Trong bóng đá, mạng lưới chuyền bóng phản ánh trực tiếp khả năng **tổ chức và đưa bóng vào vùng đe dọa khung thành** (chance creation).
   - Chuyển một cú sút thành bàn thắng chịu chi phối mạnh bởi các yếu tố ngoài cấu trúc chuyền bóng như kỹ năng dứt điểm cá nhân, áp lực cản phá tức thời và phản xạ của thủ môn. Do đó, nhãn `shot` phù hợp hơn với mục tiêu phát hiện tri thức chiến thuật từ cấu trúc chuyền bóng, đồng thời tránh quy kết sai nguyên nhân chiến thuật lên đường chuyền kiến tạo khi một cú sút chất lượng không thành bàn (hoặc ngược lại).

2. **Độ thưa lớp dương và tính ổn định huấn luyện/kiểm định:**
   - Trên tập dữ liệu chuẩn hóa **Premier League 2015/16 (45.047 đồ thị sau cắt hậu-sút)**:
     - **`shot` (`has_shot`)**: **6.153 đồ thị dương (13,66%)** — mật độ lớp dương cân đối để GNN và phép kiểm định bootstrap theo cụm trận đạt độ tin cậy cao.
     - **`goal` (`has_goal`)**: chỉ có **654 đồ thị dương (1,45%)** — thưa hơn gần **9,4 lần** so với `shot`.
     - **Ngưỡng xG cao**: `max shot_xg >= 0.15` chỉ còn **1.077 đồ thị (2,39%)**; `max shot_xg >= 0.20` chỉ còn **775 đồ thị (1,72%)**.
   - Với `pass_level` (gán nhãn từng đường chuyền trong cửa sổ N giây), sự phụ thuộc mạnh vào lựa chọn cửa sổ (5s: 3,30%; 10s: 6,25%; 15s: 8,65%) làm phá vỡ cấu trúc đồ thị toàn pha và trùng lặp mục tiêu của các mô hình xT sẵn có.

3. **Ảnh hưởng của quy tắc lọc và cắt chuỗi (`8.947 -> 6.471 -> 6.153` trên EPL 2015/16):**
   - Trong **1.313.773 sự kiện thô** (`71.884` raw possessions, gồm **8.947** pha có cú sút): bộ lọc Bước 2 (giữ 2 hiệp chính, đủ tọa độ và $\ge 2$ đường chuyền thành công của đội kiểm soát bóng, loại `276.949` sự kiện dẫn bóng `Carry`, `13.721` sự kiện rê bóng `Dribble` và các đường chuyền lỗi) giữ lại **45.365 possessions sạch** (`261.205` đường chuyền), với **6.471** pha có sút (**14,26%**) và **662** pha có bàn thắng (**1,46%**).
   - Bộ lọc cắt trước cú sút đầu tiên ở Bước 3 loại bỏ **5.100 đường chuyền hậu-sút** và loại tiếp **318** pha bóng còn $< 2$ đường chuyền trước cú sút đầu (chủ yếu tình huống cố định và phản công 1 chạm: **129** `From Corner`, **98** `From Free Kick`, **40** `Regular Play`, **25** `From Throw In`, **22** `From Counter`, **3** `From Goal Kick`, **1** `Other`; làm hụt **8** pha có bàn thắng), cho ra đúng **45.047 đồ thị** (`6.153` dương = **13,66%**, `654` bàn thắng = **1,45%**).

---

## 3. Bằng chứng định lượng đầy đủ (Premier League 2015/16 & La Liga 2015/16)

Nguồn bảng: `results/tables/official/label_comparison.csv` và `results/tables/official/preprocessing_impact_summary.csv`.

| Phương án | Mục tiêu | Cửa sổ | Đơn vị | Tổng mẫu | Mẫu dương | Tỉ lệ dương |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chính thức (`possession_level`, sau cắt Bước 3)** | **`shot`** | — | **Đồ thị PyG** | **45.047** | **6.153** | **13,66%** |
| Đối chiếu (`possession_level`, sau cắt Bước 3) | `shot_xg >= 0.15` | — | Đồ thị PyG | 45.047 | 1.077 | 2,39% |
| Đối chiếu (`possession_level`, sau cắt Bước 3) | `shot_xg >= 0.20` | — | Đồ thị PyG | 45.047 | 775 | 1,72% |
| Đối chiếu (`possession_level`, sau cắt Bước 3) | `goal` | — | Đồ thị PyG | 45.047 | 654 | 1,45% |
| Trước cắt hậu-sút (Bước 2, `possessions.parquet`) | `shot` | — | Clean possession | 45.365 | 6.471 | 14,26% |
| Trước cắt hậu-sút (Bước 2, `possessions.parquet`) | `goal` | — | Clean possession | 45.365 | 662 | 1,46% |
| Đối chiếu (`pass_level`, Bước 2) | `shot` | 5s / 10s / 15s | Đường chuyền | 261.205 | 8.627 / 16.321 / 22.594 | 3,30% / 6,25% / 8,65% |
| Đối chiếu (`pass_level`, Bước 2) | `goal` | 5s / 10s / 15s | Đường chuyền | 261.205 | 960 / 1.775 / 2.432 | 0,37% / 0,68% / 0,93% |

Trên tập kiểm thử ngoại suy chéo giải **La Liga 2015/16**, cùng quy tắc cho **46.720** clean possessions (`5.910` shot = 12,65%; `702` goal = 1,50%) và **46.480** đồ thị sau cắt (`5.670` shot = **12,20%**; `694` goal = **1,49%**).

---

## 4. Giới hạn đã ghi nhận của quy tắc gán nhãn

1. **Nhãn `shot` không phân biệt chất lượng cú sút hay kết quả bàn thắng:** Một cú sút xa xG thấp được gán cùng nhãn `1` với cơ hội cận thành (xG trung bình trên các cú sút thuộc đồ thị EPL giữ lại là **0,0962**, so với **0,2571** ở các pha thành bàn). Việc đánh giá tri thức chiến thuật từ XAI phải xem xét giới hạn này (xem phân tích nhạy cảm với vị trí cuối của đường chuyền trong `paper/main.tex`).
2. **Loại trừ pha bóng $< 2$ đường chuyền và hành động cá nhân không chuyền bóng:** Các pha bóng cố định trực tiếp, sút ngay sau 1 đường chuyền hoặc solo dẫn bóng (`Carry`/`Dribble`) không nằm trong phạm vi mạng lưới chuyền bóng của bài toán.
