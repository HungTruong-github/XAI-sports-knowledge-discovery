# Báo cáo Xây dựng Đồ thị Possession (Bước 3)

- **Tổng số đồ thị PyG đã đóng gói**: 45.047 (tỉ lệ nhãn dương 13,66% = 6.153 đồ thị; 25.828 đồ thị / 57,34% đạt $E \ge 4$)
- **Kết quả Kiểm tra Cấu trúc Đồ thị**: 9/9 integrity checks passed
- **Kích thước đặc trưng (đọc thực tế từ feature_names.json)**:
  - Đỉnh (Node features): 8 chiều (role_GK..FW, mean_x, mean_y, n_passes_made, n_passes_received).
  - Cạnh (Edge features): 12 chiều (start_x, start_y, end_x, end_y, length, angle_sin, angle_cos, heights, order, elapsed).
- **Xử lý biên tọa độ**: 1 điểm phạt góc ngoài sân ($x=120.9$) được kẹp về biên sân an toàn (`coords_clipped`).
- **Trạng thái Decision 0003**: `Approved / Finalized`.
