# models/ — Model đã huấn luyện

Nơi lưu **trọng số model đã huấn luyện** (file `.pt`).
Các thư mục checkpoint chính thức (`models/official/`, `models/paper_mpnn_5seed/`, `models/crossfit_set_a/`, `models/crossfit/`) **được commit lên git** để mọi máy khác tái lập chính xác 100% số liệu (tổng dung lượng ~14,4 MB); chỉ các thư mục `official_debug/` và `pilot/` được bỏ qua theo `.gitignore`.

> **Phân biệt với `src/xai_football/modeling/`:**
> - `src/xai_football/modeling/` = **mã nguồn định nghĩa kiến trúc** (có commit)
> - `models/` (thư mục này) = **trọng số checkpoint đã huấn luyện** (`official`, `paper_mpnn_5seed`, `crossfit_set_a`, `crossfit` có commit)

## Quy ước đặt tên

```
models/{backbone}/{run_id}/best.pt
models/{backbone}/{run_id}/config_snapshot.yaml
```

Mỗi checkpoint phải đi kèm bản chụp cấu hình đã dùng để huấn luyện, nếu không
sẽ không biết model được tạo ra từ siêu tham số nào.

## Model chính thức

Model được chọn để đưa sang bước XAI phải là model tốt nhất trên **tập
validation**, không phải tập test (Bước 6). Ghi rõ model nào được chọn và
vì sao tại đây khi đã chốt.
