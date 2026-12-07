# docs/ — Tài liệu nghiên cứu XAI-Football

## Tài liệu quy chuẩn chính thức

| File | Nội dung |
|---|---|
| [`Nguon_du_lieu_XAI_Football.md`](Nguon_du_lieu_XAI_Football.md) | Đặc tả nguồn dữ liệu chính thức (StatsBomb Open Data EPL + La Liga 2015/16, `statsbombpy==1.22.0`), schema raw/interim và manifest SHA-256 (`data_provenance_manifest.json`) |
| [`Quy_trinh_XAI_Football.md`](Quy_trinh_XAI_Football.md) | Quy trình triển khai chi tiết 11 bước từ thu thập dữ liệu đến đánh giá, XAI và báo cáo |
| [`XAI-Football_Project_Content.md`](XAI-Football_Project_Content.md) | Bối cảnh đề tài, kiến trúc hệ thống, thuật ngữ và phạm vi khoa học |
| [`Tong_ket_Pipeline_XAI_Football.docx`](Tong_ket_Pipeline_XAI_Football.docx) | Bản tổng hợp đầy đủ pipeline và kết quả nghiên cứu (sinh từ `tools/build_pipeline_summary_docx.py`) |

## Các thư mục con

### `decisions/`
Nhật ký toàn bộ **6/6 quyết định nghiên cứu đã chốt chính thức** (`0001` đến `0006`) — xem [`decisions/README.md`](decisions/README.md).
- [`0001-quy-tac-gan-nhan.md`](decisions/0001-quy-tac-gan-nhan.md): Gán nhãn nhị phân cấp possession (`has_shot`), cơ sở khoa học so với `goal`/`xG`, và tác động lọc/cắt chuỗi.
- [`0003-don-vi-do-thi-cho-xai.md`](decisions/0003-don-vi-do-thi-cho-xai.md): Đơn vị đồ thị ($\ge 2$ đường chuyền huấn luyện GNN, $E \ge 4$ đánh giá XAI).
- [`0004-main-dataset-premier-league-2015-16.md`](decisions/0004-main-dataset-premier-league-2015-16.md): Bộ dữ liệu chính thức EPL 2015/16 và tập kiểm thử ngoài La Liga 2015/16.

### `reproducibility/`
Báo cáo kiểm toán độc lập Pipeline 0–6 ([`PIPELINE_0_6_COMPLETION_AUDIT.md`](reproducibility/PIPELINE_0_6_COMPLETION_AUDIT.md)) cùng 5 báo cáo tái lập từng giai đoạn (`PHASE_1_REPORT.md` đến `PHASE_5_REPORT.md`).

### `research/`
Tài liệu định hướng thực nghiệm và hoàn thiện bản thảo bài báo (`paper/`):
- [`CROSS_LEAGUE_EVALUATION.md`](research/CROSS_LEAGUE_EVALUATION.md)
- [`Ke_hoach_hoan_thien_paper_XAI_Football.md`](research/Ke_hoach_hoan_thien_paper_XAI_Football.md)
- [`PAPER_EXPERIMENTAL_ROADMAP.md`](research/PAPER_EXPERIMENTAL_ROADMAP.md)

### `thesis/`
Bản thảo nội dung khóa luận ([`ket_qua_va_thao_luan.md`](thesis/ket_qua_va_thao_luan.md)).
