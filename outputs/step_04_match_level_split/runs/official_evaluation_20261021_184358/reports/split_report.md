# Báo cáo Phân chia Tập Dữ liệu theo Trận đấu (Bước 4)

- **Chiến lược phân chia**: Phân tầng theo TRẬN ĐẤU (Match-level stratified split) với hai giao thức song song:
  1. **Giao thức RQ1/RQ2 (`05_make_splits.py`):** Train 266 trận (31.644 đồ thị, pos 13,68%) / Validation 57 trận (6.757 đồ thị, pos 13,42%) / Test 57 trận (6.646 đồ thị, pos 13,81%).
  2. **Giao thức RQ3 (`make_advanced_splits.py`):** Set A 190 trận (giao với Train/Val/Test: 118/36/36; 5-fold cross-fitting nội bộ `set_a_crossfit_5fold.json`) và Set B 190 trận độc lập (giao với Train/Val/Test: 148/21/21).
- **Kiểm định tính bất giao (Disjoint Verification)**: 0 overlap between Train (266), Val (57), Test (57) | Total = 380; `Set A ∩ Set B = 0` và cả 20/20 CLB xuất hiện ở hai nửa (`split_protocols_overview.csv`).
- **Tỉ lệ nhãn dương sau cắt (cấp đồ thị)**: Duy trì ổn định quanh 13,66% (`13,42%` đến `13,81%`, chênh lệch $\le 0,39\%$).
