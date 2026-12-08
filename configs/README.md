# configs/ — Cấu hình thực nghiệm

Mọi tham số nằm ở đây, **không hard-code trong mã nguồn**. Nhờ vậy có thể đổi
cấu hình mà không sửa code, và mỗi lần chạy đều lưu lại được bản chụp cấu hình
để tái lập kết quả.

## Các file

| File | Bước | Nội dung |
|---|---|---|
| `data.yaml` | 1-2 | Nguồn dữ liệu EPL 2015/16, làm sạch, **quy tắc gán nhãn chính thức** |
| `data_cross_league_laliga.yaml` | 1-2, 11 | Nguồn dữ liệu kiểm thử chéo giải La Liga 2015/16 |
| `data_pilot.yaml` | 1-2 | Cấu hình smoke test 5 trận (development) |
| `graph.yaml` | 3 | Định nghĩa node/edge và đặc trưng của đồ thị possession |
| `split.yaml` | 4 | Chia train/val/test theo trận, tỉ lệ, seed |
| `train.yaml` | 5 | Optimizer, loss, early stopping — **dùng chung cho mọi GNN backbone** (đã đối chiếu công bằng với PyTorch MLP trong `scripts/06f_training_audit_and_calibration.py`) |
| `model/*.yaml` | 5 | Kiến trúc từng backbone và baseline (`baseline_tabular.yaml` lưu ý khác biệt sklearn `MLPClassifier` vs giao thức `train.yaml`) |
| `xai.yaml` | 7-8 | Cấu hình explainer và bộ độ đo XAI |
| `hybrid_centrality.yaml` | 9 | Thành phần, chuẩn hóa, hệ số alpha, cách kiểm chứng |

## Nguyên tắc quan trọng

**Mọi backbone ở Tầng 2 phải dùng chung `train.yaml` và `split.yaml`.**
Đây là điều kiện để việc đối sánh cô lập đúng biến số kiến trúc — đúng như
nhóm đã cam kết với giảng viên ở mục 1.3 Tầng 2. Nếu mỗi backbone dùng một
cấu hình huấn luyện khác nhau thì không thể kết luận chênh lệch hiệu năng
đến từ kiến trúc.

## Trạng thái các Quyết định Nghiên cứu (Decision Records)

Toàn bộ các quyết định nghiên cứu then chốt đã được chốt và phản ánh đầy đủ trong cấu hình (xem `docs/decisions/`):

- `data.yaml → labeling`: Đã chốt theo [Quyết định 0001](../docs/decisions/0001-quy-tac-gan-nhan.md) (bài toán phân loại nhị phân cấp possession, nhãn cú sút `has_shot`: 14,26% trước cắt hậu-sút và **13,66%** trên 45.047 đồ thị sau cắt).
- `graph.yaml`: Định nghĩa đồ thị có hướng (8 đặc trưng nút, 12 đặc trưng cạnh, `multi_edge_strategy: "keep_multi_edge"` và hỗ trợ `"coalesce_weighted"` cho phân tích độ nhạy, `truncate_at_first_shot: true`). Xem [Quyết định 0003](../docs/decisions/0003-don-vi-do-thi-cho-xai.md).
- `split.yaml & make_advanced_splits.py`: Giao thức chia trận `266/57/57` cho RQ1/RQ2 và giao thức tách nửa rời nhau `Set A (190)` / `Set B (190)` kèm `set_a_crossfit_5fold.json` cho RQ3.
- `hybrid_centrality.yaml → combination`: Đã chốt theo [Quyết định 0002](../docs/decisions/0002-cong-thuc-hybrid-centrality.md) (chuẩn hóa Percentile Rank, tìm $\alpha^*$ trên Set A có ràng buộc độ tin cậy chia đôi và đánh giá độc lập trên Set B).
- `configs/model/mpnn.yaml`: Duy trì MPNN Mean Pooling nguyên bản làm backbone chính thức theo [Quyết định 0005](../docs/decisions/0005-readout-mpnn.md) (quy tắc D4).
- `configs/xai.yaml`: Chốt cấu hình XAI, Gate D17 và giao thức Set A/B theo [Quyết định 0006](../docs/decisions/0006-giao-thuc-xai.md).

## Cấu hình cục bộ

Nếu cần ghi đè tham số trên máy riêng (đường dẫn dữ liệu, số worker...),
tạo `configs/local.yaml` — file này đã được `.gitignore` bỏ qua.
