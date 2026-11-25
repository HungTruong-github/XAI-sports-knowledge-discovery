# frontend/ — Giao diện trình diễn (React + Vite + TypeScript)

Giao diện tiếng Việt cho ứng dụng "mô hình học từ Ngoại hạng Anh, dự đoán trên La Liga".

| Trang | Nội dung |
|---|---|
| Tổng quan | Câu hỏi nghiên cứu, quy trình 3 bước, so sánh Ngoại hạng Anh (test) với La Liga |
| Mô hình | 4 kiến trúc x 5 seed, đường PR/ROC, hiệu chỉnh, kết quả theo từng đội |
| Trận đấu | 380 trận; dòng thời gian xác suất của từng pha kiểm soát bóng |
| Pha bóng | Sân bóng với chuỗi chuyền, dự đoán của 20 mô hình, giải thích từng đường chuyền |
| Cầu thủ | Ảnh hưởng của cầu thủ lên dự đoán; Hybrid Centrality |
| Mạng chuyền bóng | Mạng chuyền của một đội trong một trận |
| Phương pháp & kiểm chứng | Giao thức, các phép kiểm tra, giới hạn, SHA-256 của mô hình |

```bash
npm install
npm run dev      # phát triển, cần backend ở cổng 8000
npm run build    # sinh frontend/dist, được backend phục vụ tại "/"
```

Biểu đồ và sân bóng vẽ bằng SVG thuần, không dùng thư viện biểu đồ. Có giao diện sáng và tối.
