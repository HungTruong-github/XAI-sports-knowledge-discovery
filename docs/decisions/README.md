# Nhật ký quyết định nghiên cứu (Decision Records)

Thư mục này ghi lại **các quyết định nghiên cứu quan trọng** cùng lý do lựa chọn.

## Vì sao cần thư mục này

Cả `docs/XAI-Football_Project_Content.md` (mục 10, 18, 21) lẫn
`docs/Quy_trinh_XAI_Football.md` (mục 12) đều nhấn mạnh: có những quyết định
**phải chốt trước khi code** và **phải trình bày rõ căn cứ** trong khóa luận,
nếu không hội đồng sẽ đặt câu hỏi về tính "thủ công, thiếu căn cứ".

Ghi lại tại đây để:

1. Không thay đổi giữa chừng sau khi đã huấn luyện mô hình.
2. Có sẵn nội dung viết vào chương Phương pháp của khóa luận.
3. Trả lời được câu hỏi "vì sao chọn cách này" khi bảo vệ.

## Quy ước

- Mỗi quyết định = một file `NNNN-ten-quyet-dinh.md`, đánh số tăng dần.
- Trạng thái: `Chưa quyết định` → `Đã chốt` → (nếu cần) `Đã thay thế bởi NNNN`.
- Khi đã chốt: cập nhật giá trị tương ứng trong `configs/` và ghi ngày chốt.

## Danh sách

| # | Quyết định | Trạng thái | Chặn bước nào |
|---|---|---|---|
| [0001](0001-quy-tac-gan-nhan.md) | Quy tắc gán nhãn possession (D1) | Đã chốt (2026-11-02) | Bước 3 trở đi |
| [0002](0002-cong-thuc-hybrid-centrality.md) | Công thức Hybrid Centrality & Giao thức Set A/B (D12–D17) | Đã chốt (2026-11-02; đồng bộ Gate 0) | Bước 4 (RQ3), Bước 9 |
| [0003](0003-don-vi-do-thi-cho-xai.md) | Đơn vị đồ thị và ngưỡng lọc độ dài possession cho XAI (D2) | Đã chốt (2026-11-02; đồng bộ hậu-cắt) | Bước 3, 7, 8 |
| [0004](0004-main-dataset-premier-league-2015-16.md) | Main dataset — Premier League 2015/16 | Đã chốt (Accepted) | Bước 1 trở đi |
| [0005](0005-readout-mpnn.md) | Lựa chọn cơ chế Readout cho mô hình MPNN (D4) | Đã chốt (2026-11-02) | Bước 5, 7 |
| [0006](0006-giao-thuc-xai.md) | Giao thức thực nghiệm, đánh giá XAI & Set A cross-fitting (D3, D5–D11, D17) | Đã chốt (2026-11-02; đồng bộ Gate 0) | Bước 4 (RQ3), 7, 8 |
