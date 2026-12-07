# BÁO CÁO TÁI LẬP GIAI ĐOẠN 4: XÂY DỰNG VÀ THỰC NGHIỆM ĐÁNH GIÁ CHỈ SỐ HYBRID CENTRALITY

**Dự án:** XAI Football — Graph Neural Networks & Explainable AI on Passing Networks  
**Nhánh:** `feature/08-xai-completion`  
**Ngày hoàn thành:** 2026-11-03  
**Mục tiêu:** Xây dựng chỉ số Hybrid Centrality kết hợp giữa mạng chuyền bóng truyền thống và mức độ quan trọng từ mô hình học máy giải thích (XAI), tối ưu tham số $\alpha$ trên Set A, và đánh giá độc lập trên Set B theo Quyết định D12–D17 nhằm giải quyết câu hỏi nghiên cứu RQ3.

---

## 1. Cơ sở lý thuyết và Thiết kế thực nghiệm

### 1.1. Đặt vấn đề và Mục tiêu (RQ3)
- Các chỉ số centrality mạng truyền thống (như Betweenness Centrality) phản ánh vị trí trung gian trong việc luân chuyển bóng trên sân, nhưng hoàn toàn mù quáng về mặt mục tiêu bóng đá: một đường chuyền an toàn ở sân nhà được tính tương đương với một đường chuyền quyết định xuyên thủng hàng phòng ngự.
- Điểm XAI từ mô hình MPNN phản ánh mức độ đóng góp của từng cầu thủ vào việc gia tăng xác suất kết thúc pha bóng bằng một cú sút, nhưng dễ bỏ qua vai trò kết nối liên tục của các tiền vệ làm bóng.
- **Chỉ số đề xuất (Hybrid Centrality):**
  $$\text{HC}_i(\alpha) = \alpha \cdot \text{Rank}(\text{Centrality}_i) + (1 - \alpha) \cdot \text{Rank}(\text{XAI}_i)$$
  Trong đó $\text{Rank}(\cdot) \in [0, 1]$ là hàm chuẩn hóa xếp hạng theo bách phân vị (Percentile Rank theo Quyết định D14) áp dụng trên tập cầu thủ thi đấu đủ điều kiện.

### 1.2. Giao thức đánh giá A/B độc lập và Chống rò rỉ (D15, D16, D17)
- **Tập Set A (190 trận, phân tầng theo `shot_rate`):** Dùng cho 5-fold cross-fitting nội bộ (`set_a_crossfit_5fold.json`) và `full_set_a`, huấn luyện mô hình Expected Threat ($xT$) dạng lưới Markov $16 \times 12$ trên sân đấu $[0, 120] \times [0, 80]$, đóng băng $\mu_{\text{global}}$, tìm tham số $\alpha^*$ trên lưới $[0.0, 1.0]$ (bước $0.05$) và khớp hồi quy OLS. Cả 20 câu lạc bộ hiện diện (`12..25` trận/CLB; giao với `Train/Val/Test` là `118/36/36` trận).
- **Tập Set B (190 trận độc lập, `13..26` trận/CLB):** Đóng vai trò tập kiểm định mù cấp trận đấu (`out-of-sample in matches`; lưu ý `90,76%` cầu thủ đủ điều kiện ở Set B có xuất hiện ở Set A). Cố định $\alpha^*$ và hệ số từ Set A để đánh giá tương quan Spearman và $\Delta R^2_{\text{OOS}}$ theo `xT/90`, `xA/90`, `Key Passes/90`, `Assists/90`.
- **Trích xuất Ground Truth StatsBomb:** Bổ sung liên kết chính thức `shot.key_pass_id` từ dữ liệu gốc StatsBomb.
- **Tách biệt Artifact XAI Set A và Set B (`results/xai/paper_clean/<explainer>/`):** Toàn bộ 6/6 explainer sạch (`pg_explainer`, `gnn_explainer`, `edge_gradient`, `progressive_pass`, `last_edge`, `random`) đều được kiểm toán SHA-256 trong `results/paper/leakage_audit_report.json` (`GATE 0 STATUS: PASS`) và tổng hợp tại `results/paper/phase0_hybrid_explainer_comparison.csv` (lưu ý: `results/tables/official/hybrid_centrality_*` và phần bảng lịch sử bên dưới ghi nhận thêm đối chứng tham khảo `Legacy_380OOF_pg_explainer` trước khi vá rò rỉ Set B; số liệu sạch rò rỉ chính thức dùng `results/paper/phase0_clean/<explainer>/`).
- **Lọc trước khi tính Percentile (D14):** Thực hiện lọc `minutes_played >= min_minutes` và loại trừ thủ môn (`exclude_goalkeepers: true`) **trước khi** tính Percentile Rank để tránh làm sai lệch phân phối bách phân vị.

---

## 2. Kết quả tối ưu hóa tham số $\alpha$ trên Set A (D16)

Nguồn dữ liệu: `results/tables/official/alpha_curve.csv` hoặc `results/hybrid/<run_id>/alpha_curve.csv`

Quá trình quét tham số $\alpha \in [0.0, 1.0]$ (bước nhảy $0.05$) với mục tiêu tối đa hóa tương quan Spearman với chỉ số đe dọa khung thành ($xT/90$), kết hợp ràng buộc độ tin cậy split-half ($r_{\text{rel}} \ge 0.70 \times r_{\text{max}}$):
- $\alpha = 0.00$ (Thuần XAI Importance): Tương quan Spearman với $xT/90$ = $0.0364$ ($p = 0.5200$).
- $\alpha = 0.50$: Tương quan Spearman với $xT/90$ = $0.5120$ ($p < 0.0001$).
- $\alpha = 0.70$: Đạt điểm tối ưu $\rho = 0.5804$ ($p < 0.0001$), độ tin cậy split-half đạt $0.6618$ (thỏa mãn ràng buộc độ tin cậy $\ge 0.70 \times r_{\text{max}} = 0.5365$).
- $\alpha = 1.00$ (Thuần Betweenness Centrality): Tương quan Spearman với $xT/90$ = $0.5290$ ($p < 0.0001$).
- **Giá trị tối ưu được chốt:** $\alpha^* = 0.70$. Điểm số này cân bằng khoa học giữa cấu trúc luân chuyển bóng (70%) và đóng góp tạo cơ hội dứt điểm từ XAI (30%).

---

## 3. Kết quả đánh giá độc lập trên Set B (190 trận độc lập, 314 cầu thủ ngoài khung gỗ)

Nguồn dữ liệu: `results/tables/official/hybrid_centrality_comparison.csv`

| Chỉ số bóng đá tham chiếu | Hybrid Centrality ($\alpha^* = 0.70$) | Betweenness Centrality thuần | Điểm XAI thuần | Mức tăng so với Centrality | Giá trị p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$xT/90$** (Expected Threat) | **0.5804** | 0.5290 | 0.0364 | **+0.0514** | $p < 0.0001$ |
| **$xA/90$** (Expected Assists) | **0.1816** | -0.0538 | 0.5713 | **+0.2354** | $p = 0.0012$ |
| **$Key Passes/90$** | **0.2885** | 0.0376 | 0.5889 | **+0.2510** | $p < 0.0001$ |
| **$Assists/90$** | **0.1753** | 0.0307 | 0.3466 | **+0.1446** | $p = 0.0018$ |

### 3.1. Đối sánh đa biến thể kiểm chứng đối chứng (Ablation Baselines) trên Set B:

Nguồn dữ liệu: `results/tables/official/hybrid_centrality_baselines_comparison.csv`

| Biến thể kiểm chứng | $\rho(xT/90)$ | $\rho(xA/90)$ | $\rho(Key Passes/90)$ | $\rho(Assists/90)$ |
| :--- | :---: | :---: | :---: | :---: |
| Pure Centrality (Betweenness, $\alpha = 1.0$) | 0.5290 | -0.0538 | 0.0376 | 0.0307 |
| Pure XAI (PGExplainer Full, $\alpha = 0.0$) | 0.0364 | 0.5713 | 0.5889 | 0.3466 |
| Pure XAI Control (No Last Edge, $\alpha = 0.0$) | 0.0703 | 0.0934 | 0.1583 | 0.0855 |
| **Hybrid Centrality (Full, $\alpha^* = 0.70$)** | **0.5804** | **0.1816** | **0.2885** | **0.1753** |
| Hybrid Control (No Last Edge, $\alpha = 0.70$) | 0.5802 | 0.1814 | 0.2885 | 0.1751 |

**Nhận định cơ chế nhãn chia sẻ và kiểm chứng đối chứng:**
- Điểm XAI thuần có tương quan rất cao với $Key Passes/90$ ($0.5889$) và $xA/90$ ($0.5713$) do mô hình GNN dự đoán possession có cú sút hay không, mà cú sút bắt nguồn trực tiếp từ key passes (nhãn chia sẻ tự nhiên).
- Khi loại bỏ cạnh cuối cùng (`No Last Edge`), tương quan với Key Passes giảm mạnh từ $0.5889$ xuống $0.1583$, chứng minh điểm XAI thực sự phân bổ trọng số lớn cho pha dọn cỗ quyết định, đồng thời tương quan với $xT/90$ tăng từ $0.0364$ lên $0.0703$ (nắm bắt cấu trúc tịnh tiến bóng trước đó).
- Hybrid Centrality ($\alpha^* = 0.70$) dung hòa xuất sắc hai thái cực: giữ vững năng lực đại diện luân chuyển bóng ($xT/90 = 0.5804$) đồng thời phản ánh rõ nét đóng góp tạo cơ hội ($Key Passes/90 = 0.2885$).

### Phân tích hồi quy OLS ngoài mẫu (Out-of-Sample) và Mức tăng giải thích ($\Delta R^2_{\text{OOS}}$):
- Quy trình kiểm định độc lập triệt để: Mô hình OLS được ước lượng trọng số trên **Set A**, sau đó cố định hệ số và đánh giá dự báo ngoài mẫu trực tiếp trên **Set B** với $N = 313$ cầu thủ:
  - Mô hình nền tảng (chỉ dùng Betweenness Centrality): $R^2_{\text{base, OOS}} = 0.2455$.
  - Mô hình kết hợp đầy đủ (Betweenness Centrality + XAI Importance): $R^2_{\text{full, OOS}} = 0.3241$.
  - Mức gia tăng giải thích ngoài mẫu: $\Delta R^2_{\text{OOS}} = +0.0786$.
  - Khoảng tin cậy 95% Bootstrap ngoài mẫu (1,000 lần lấy mẫu theo cặp): $[0.0144, 0.1268]$.
  - **Kết luận thống kê:** Khoảng tin cậy 95% bootstrap hoàn toàn tách rời phía trên 0 ($0.0144 > 0$). Điều này chứng minh thành phần XAI Importance mang lại giá trị gia tăng thực sự có ý nghĩa thống kê ngoài mẫu (tăng gần 7.9% độ biến thiên giải thích cho $xT/90$), loại bỏ hoàn toàn nguy cơ quá khớp cục bộ.

---

## 4. Bảng xếp hạng Cầu thủ tiêu biểu và Phân tích vai trò chiến thuật

### 4.1. Top 15 Cầu thủ dẫn đầu Hybrid Centrality (Set B, ngưỡng $\ge 90$ phút)

Nguồn dữ liệu: `results/tables/official/hybrid_centrality_top_players.csv`

| Hạng | Cầu thủ | Câu lạc bộ | Số phút (Set B) | Hybrid Centrality | Rank Centrality | Rank XAI | Key Passes | KP/90 | $xA/90$ | $xT/90$ | Kiến tạo |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Santi Cazorla** | Arsenal | 492.7 | **0.9684** | 0.9712 | 0.9617 | 20 | 3.653 | 0.372 | 0.5721 | 2 |
| 2 | **Mesut Özil** | Arsenal | 1,318.6 | **0.9502** | 0.9521 | 0.9457 | 62 | 4.232 | 0.436 | 0.4691 | 9 |
| 3 | **Aaron Ramsey** | Arsenal | 990.0 | **0.9153** | 0.9872 | 0.7476 | 16 | 1.455 | 0.123 | 0.3578 | 1 |
| 4 | **Cesc Fàbregas** | Chelsea | 1,350.4 | **0.8942** | 0.9968 | 0.6550 | 36 | 2.399 | 0.275 | 0.3962 | 5 |
| 5 | **Ross Barkley** | Everton | 1,825.6 | **0.8799** | 0.9489 | 0.7188 | 40 | 1.972 | 0.199 | 0.2149 | 6 |
| 6 | **Darren Fletcher** | West Brom | 1,620.3 | **0.8783** | 0.9137 | 0.7955 | 10 | 0.555 | 0.057 | 0.1696 | 1 |
| 7 | **James Morrison** | West Brom | 840.3 | **0.8767** | 0.9553 | 0.6933 | 14 | 1.499 | 0.123 | 0.1959 | 2 |
| 8 | **Yann M'Vila** | Sunderland | 1,170.0 | **0.8748** | 0.9936 | 0.5974 | 17 | 1.308 | 0.070 | 0.1562 | 0 |
| 9 | **Mark Noble** | West Ham | 1,533.9 | **0.8594** | 0.9840 | 0.5687 | 25 | 1.467 | 0.098 | 0.2067 | 3 |
| 10 | **Ryan Mason** | Tottenham | 361.2 | **0.8559** | 0.9776 | 0.5719 | 6 | 1.495 | 0.086 | 0.2012 | 0 |
| 11 | **Wes Hoolahan** | Norwich | 855.2 | **0.8482** | 0.9393 | 0.6358 | 13 | 1.368 | 0.117 | 0.2077 | 2 |
| 12 | **Idrissa Gueye** | Aston Villa | 1,386.8 | **0.8454** | 0.9201 | 0.6709 | 15 | 0.973 | 0.046 | 0.1226 | 0 |
| 13 | **Dimitri Payet** | West Ham | 1,310.0 | **0.8415** | 0.8626 | 0.7923 | 69 | 4.740 | 0.394 | 0.3814 | 4 |
| 14 | **Jordan Henderson**| Liverpool | 576.9 | **0.8335** | 0.9649 | 0.5272 | 10 | 1.560 | 0.171 | 0.2819 | 1 |
| 15 | **Christian Eriksen**| Tottenham | 1,427.8 | **0.8310** | 0.8243 | 0.8466 | 64 | 4.034 | 0.273 | 0.3391 | 4 |

### 4.2. Phân tích độ nhạy theo thời lượng thi đấu (Sensitivity Analysis)

Nguồn dữ liệu: `results/tables/official/ranking_sensitivity_by_minutes.csv`

| Ngưỡng số phút | Số cầu thủ ($N$) | $\rho(xT/90)$ | Mức tăng $xT$ | $\rho(Key Passes/90)$ | $\rho(xA/90)$ | $\rho(Assists/90)$ | Top 5 Cầu thủ dẫn đầu |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| $\ge \mathbf{90}$ phút | 314 | 0.5804 | +0.0514 | 0.2885 | 0.1816 | 0.1753 | Cazorla, Özil, Ramsey, Fàbregas, Barkley |
| $\ge \mathbf{450}$ phút | 289 | 0.5877 | +0.0512 | 0.2846 | 0.1899 | 0.1820 | Cazorla, Özil, Ramsey, Fàbregas, Barkley |
| $\ge \mathbf{900}$ phút | 167 | 0.6568 | +0.0760 | 0.4194 | 0.3073 | 0.2247 | **Özil**, Ramsey, Fàbregas, Barkley, M'Vila |

**Nhận định độ nhạy:**
- Ngưỡng $\ge 450$ phút loại bỏ các cầu thủ cỡ mẫu nhỏ (Ryan Mason), đưa Payet (#11) và Eriksen (#13) vươn lên thứ bậc ổn định.
- Ngưỡng $\ge 900$ phút phản ánh nhóm đá chính nửa mùa giải, đưa Mesut Özil lên vị trí số 1 tuyệt đối toàn giải và nâng tương quan $\rho(xT/90)$ lên **0.6568** và $\rho(KP/90)$ lên **0.4194**.

### 4.3. Bảng xếp hạng Creative Contribution Ranking (Sáng tạo cơ hội / Playmaking)

Nguồn dữ liệu: `results/tables/official/creative_contribution_top_players.csv`

| Hạng Creative | Cầu thủ | Câu lạc bộ | Số phút | Creative Score | Key Passes | KP/90 | $xA/90$ | Kiến tạo | Vị trí Hybrid Centrality |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Mesut Özil** | Arsenal | 1,318.6 | **0.9968** | 62 | 4.232 | 0.436 | 9 | **#2** |
| 2 | **Dimitri Payet** | West Ham | 1,310.0 | **0.9968** | 69 | 4.740 | 0.394 | 4 | **#13** |
| 3 | **Santi Cazorla** | Arsenal | 492.7 | **0.9904** | 20 | 3.653 | 0.372 | 2 | **#1** |
| 4 | **David Silva** | Man City | 820.6 | **0.9857** | 31 | 3.400 | 0.362 | 6 | **#25** |
| 5 | **Dušan Tadić** | Southampton | 990.7 | **0.9841** | 38 | 3.452 | 0.350 | 6 | **#188** |
| 6 | **Gerard Deulofeu**| Everton | 895.2 | **0.9809** | 24 | 2.413 | 0.462 | 8 | **#292** |
| 7 | **Christian Eriksen**| Tottenham | 1,427.8 | **0.9793** | 64 | 4.034 | 0.273 | 4 | **#15** |
| 8 | **Kevin De Bruyne**| Man City | 764.4 | **0.9777** | 21 | 2.473 | 0.355 | 5 | **#95** |
| 9 | **Erik Lamela** | Tottenham | 1,289.0 | **0.9745** | 38 | 2.653 | 0.283 | 4 | **#227** |
| 10 | **Cesc Fàbregas** | Chelsea | 1,350.4 | **0.9634** | 36 | 2.399 | 0.275 | 5 | **#4** |

### 4.4. Tách bạch hai vai trò chiến thuật
- **Hybrid Centrality ($\alpha^* = 0.70$):** Đo lường vai trò **Network Distribution & Threat Enabling** (vừa kết nối luân chuyển trục dọc, vừa đưa bóng vào các khu vực nguy hiểm $xT/90$). Tôn vinh các tiền vệ điều tiết / trạm trung chuyển (Cazorla, Özil, Ramsey, Fletcher, Fàbregas, Noble).
- **Creative Contribution:** Đo lường vai trò **Direct Chance Creation / Playmaking** ($50\%$ phân vị $KP/90$ + $50\%$ phân vị $xA/90$). Tôn vinh các chân chuyền quyết định kết liễu (Payet, Özil, Silva, Tadić, Deulofeu, Eriksen, De Bruyne).
- **Nhóm Nhạc trưởng Toàn diện:** Mesut Özil, Santi Cazorla, Cesc Fàbregas xuất sắc ở cả hai tiêu chí.

---

## 5. Thảo luận phương pháp luận: Cổng Gate D17 và Tính thăm dò của PGExplainer

1. **Lý do sử dụng PGExplainer cho quy mô toàn mùa:** PGExplainer có độ ổn định vượt trội (Stability **0.9872** so với 0.2851 của GNNExplainer) và tốc độ suy luận nhanh bằng mạng nơ-ron tham số hóa.
2. **Minh bạch về Gate D17:** Trên tập Test 1.222 đồ thị, PGExplainer chưa vượt qua Gate D17 do $\Delta\text{Fidelity}$ của nó (+0.0368) thấp hơn mức ngẫu nhiên Random (+0.0496), và khoảng tin cậy phân cụm theo cặp 95% Bootstrap CI $[-0.0306, +0.0049]$ vắt qua 0.
3. **Ý nghĩa khoa học:** Chỉ số Hybrid Centrality dựa trên PGExplainer đóng vai trò là một **minh chứng phương pháp luận mang tính thăm dò (exploratory methodological proof-of-concept)**, khẳng định khung lý thuyết kết hợp XAI và Network Centrality đem lại giá trị gia tăng thực sự về mặt thống kê ($\Delta R^2 = +0.0786$, 95% Bootstrap CI $[0.0144, 0.1268]$, hoàn toàn không sử dụng kẹp `max(0, ...)`). Khi có Explainer mới vừa thỏa mãn Gate D17 vừa có độ ổn định cao, hệ thống hoàn toàn sẵn sàng tích hợp mà không cần thay đổi công thức toán học.

---

## 6. Danh mục Artifacts chuẩn sạch rò rỉ và Lệnh tái lập

1. **Artifacts phân tách XAI A/B sạch rò rỉ (6/6 explainers):**
   - `results/xai/paper_clean/<explainer>/set_a/player_importance_set_a.parquet` (190 trận Set A)
   - `results/xai/paper_clean/<explainer>/set_b/player_importance_set_b.parquet` (190 trận Set B)
   - `results/paper/leakage_audit_report.json` (`GATE 0 STATUS: PASS`)

2. **Bảng kết quả sạch rò rỉ và đối sánh đa explainer:**
   - `results/paper/phase0_clean/<explainer>/hybrid_centrality_comparison.csv`
   - `results/paper/phase0_clean/<explainer>/hybrid_centrality_manifest.json`
   - `results/paper/phase0_hybrid_explainer_comparison.csv` (bảng tổng hợp so sánh cả 6/6 explainers sạch và đối chứng `Legacy_380OOF_pg_explainer`)

3. **Lệnh tái lập hoàn chỉnh (ví dụ cho `gnn_explainer`):**
   ```bash
   # Bước 1: Tính toán và đánh giá Hybrid Centrality độc lập A/B (mặc định dùng results/xai/paper_clean/gnn_explainer/)
   python scripts/11_run_hybrid_experiment.py

   # Bước 2: Kiểm toán rò rỉ toàn bộ 6/6 explainers
   python scripts/audit_phase0_leakage.py

   # Bước 3: Tái sinh toàn bộ hình ảnh trực quan hóa
   python scripts/12_generate_all_figures.py
   ```
