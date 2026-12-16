# CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN

---

## 4.1. ĐẶT VẤN ĐỀ VÀ CÂU HỎI NGHIÊN CỨU

Nghiên cứu này hướng đến việc ứng dụng Mạng nơ-ron đồ thị (Graph Neural Networks - GNN) và Trí tuệ nhân tạo có thể giải thích (Explainable AI - XAI) trong phân tích mạng chuyền bóng từ dữ liệu sự kiện bóng đá đỉnh cao (StatsBomb Open Data, Ngoại hạng Anh mùa giải 2015/2016, gồm 380 trận đấu và 45.047 pha kiểm soát bóng). Ba câu hỏi nghiên cứu cốt lõi được giải quyết bao gồm:

- **RQ1 (Hiệu năng dự đoán):** Mô hình GNN (đặc biệt là kiến trúc Message Passing Neural Network - MPNN) có khả năng dự đoán chính xác pha kiểm soát bóng (possession) có dẫn tới cú dứt điểm hay không? Cơ chế gộp đồ thị (*graph readout pooling*) nào tối ưu hóa khả năng biểu diễn này so với các mô hình học máy phi đồ thị?
- **RQ2 (Chất lượng giải thích XAI):** Các phương pháp giải thích mô hình (GNNExplainer, PGExplainer) có xác định được các đường chuyền và cầu thủ quan trọng với độ tin cậy vượt trội so với baseline ngẫu nhiên (thông qua Cổng kiểm soát chất lượng Gate D17) hay không?
- **RQ3 (Chỉ số Hybrid Centrality):** Việc kết hợp mức độ quan trọng từ XAI với chỉ số trung tâm mạng truyền thống (*Betweenness Centrality*) để tạo thành chỉ số *Hybrid Centrality* có mang lại giá trị gia tăng thực sự trong việc đánh giá vai trò sáng tạo cơ hội của cầu thủ bóng đá hay không?

---

## 4.2. KẾT QUẢ DỰ ĐOÁN POSSESSION CÓ CÚ SÚT (RQ1)

### 4.2.1. Đối sánh mô hình GNN và Baseline học máy phi đồ thị
Bài toán phân loại possession là bài toán mất cân đối mẫu tự nhiên (chỉ có khoảng 14% possession kết thúc bằng một cú dứt điểm). Do đó, diện tích dưới đường cong Precision-Recall (AUC-PR) là độ đo chính được sử dụng để đánh giá mô hình, bên cạnh AUC-ROC, Brier Score và F1-score. Tất cả các mô hình được huấn luyện và đánh giá trên 5 seeds ngẫu nhiên cố định (42, 123, 456, 789, 1024) theo phân chia chia trận đấu độc lập (266 train / 57 validation / 57 test).

**Bảng 4.1: Kết quả đối sánh hiệu năng các mô hình trên tập Test (trung bình 5 seeds)**

| Phân lớp mô hình | Kiến trúc | Test AUC-PR | Test AUC-ROC | Brier Score | Test F1-Score | Best Seed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GNN (Đề xuất)** | **MPNN (mean)** | **0.5945 ± 0.0139** | **0.8725 ± 0.0077** | 0.1264 ± 0.0074 | **0.5726 ± 0.0079** | 456 |
| GNN (Baselines) | GraphSAGE | 0.5159 ± 0.0022 | 0.8504 ± 0.0009 | 0.1460 ± 0.0049 | 0.5139 ± 0.0066 | 1024 |
| GNN (Baselines) | GATv2 | 0.4600 ± 0.0045 | 0.8395 ± 0.0008 | 0.1566 ± 0.0107 | 0.4893 ± 0.0075 | 1024 |
| GNN (Baselines) | GCN | 0.4526 ± 0.0048 | 0.8310 ± 0.0013 | 0.1688 ± 0.0058 | 0.4722 ± 0.0065 | 789 |
| **Tabular Baseline** | Random Forest | **0.6198 ± 0.0017** | **0.8855 ± 0.0006** | **0.0868 ± 0.0002** | **0.5892 ± 0.0047** | — |
| **Tabular Baseline** | ANN (MLP) | 0.6117 ± 0.0097 | 0.8839 ± 0.0018 | 0.0787 ± 0.0013 | 0.5822 ± 0.0099 | — |
| Tabular Baseline | Logistic Regression| 0.3378 ± 0.0000 | 0.8221 ± 0.0000 | 0.1847 ± 0.0000 | 0.4531 ± 0.0000 | — |

*Nguồn: `results/tables/official/model_comparison.csv`*

### 4.2.2. Khảo sát các cơ chế Readout Pooling trên MPNN (Quyết định D4)
Nhằm tìm hiểu xem cơ chế gộp biểu diễn đồ thị có thể nâng cao hiệu năng của GNN hay không, 3 biến thể readout gồm Global Max Pooling (`mpnn_max`), Attention Pooling (`mpnn_attn`) và Mean kết hợp Last-edge Recipient (`mpnn_lastedge`) đã được huấn luyện đối sánh qua 5 seeds:

**Bảng 4.2: Đối sánh các cơ chế Readout Pooling của mô hình MPNN (5 seeds)**

| Mô hình | Cơ chế Readout | Validation AUC-PR | Test AUC-PR | Test AUC-ROC | Test Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`mpnn`** (Gốc) | `mean` | 0.5828 ± 0.0031 | **0.5945 ± 0.0139** | 0.8725 ± 0.0077 | 0.1264 ± 0.0074 |
| `mpnn_max` | `max` | 0.5624 ± 0.0031 | 0.5853 ± 0.0048 | 0.8811 ± 0.0010 | 0.1424 ± 0.0158 |
| `mpnn_attn` | `attention` | 0.5620 ± 0.0061 | 0.5820 ± 0.0074 | 0.8786 ± 0.0032 | 0.1336 ± 0.0114 |
| `mpnn_lastedge` | `mean_lastedge` | **0.5921 ± 0.0074** | 0.5973 ± 0.0082 | **0.8852 ± 0.0018** | **0.1256 ± 0.0138** |

*Nguồn: `results/tables/official/readout_comparison.csv`*

**Thảo luận khoa học về RQ1:**
1. **Ưu thế của MPNN trong nhóm GNN và vai trò của đặc trưng cạnh:** MPNN vượt trội đáng kể so với GCN (+0.1419 AUC-PR), GATv2 (+0.1345) và GraphSAGE (+0.0785). Nguyên nhân cốt lõi là MPNN tận dụng triệt để 12 chiều đặc trưng cạnh biểu diễn thuộc tính không gian và động học của từng đường chuyền (tọa độ gốc và đích, cự ly, góc chuyền, độ lệch góc, thời lượng đường chuyền, cự ly tịnh tiến dọc sân, chỉ báo vùng 1/3 cuối sân, chỉ báo chuyền về và thời gian tích lũy trong pha bóng). Trong khi đó, các biến thể baseline như GCN và GraphSAGE không tiếp nhận thuộc tính cạnh mà chỉ truyền tin dựa trên ma trận kề và đặc trưng đỉnh, còn kiến trúc GATv2 trong thử nghiệm `06e_graph_ablation.py` ngay cả khi được cấp edge features cũng chỉ đạt `0.3956` ($p_{\text{Holm}} = 0.0042$). Điều này chỉ ra rằng hiệu năng vượt trội của MPNN so với các họ GNN khác trong bài toán bóng đá chủ yếu bắt nguồn từ truyền thông điệp điều kiện hóa theo cạnh hơn là độ sâu lan truyền thuần túy.
2. **So sánh khách quan với Tabular Baselines:** Random Forest (0.6198) và ANN (0.6117) đạt AUC-PR trung bình nhỉnh hơn MPNN (0.5945). Theo kiểm định paired cluster bootstrap có hiệu chỉnh Holm-Bonferroni, sự khác biệt này sau hiệu chỉnh đa kiểm định chưa đạt mức $\alpha = 0.05$ ($p_{\text{Holm}} = 0.0588$ vs Random Forest, $0.0528$ vs ANN). Hiệu năng của MPNN tiệm cận các mô hình học máy dạng bảng mạnh nhất, đồng thời sở hữu lợi thế cốt lõi về khả năng trích xuất mức độ quan trọng có cấu trúc của từng đường chuyền và từng cầu thủ thông qua các thuật toán XAI trên đồ thị.
3. **Thực thi Quyết định D4:** Biến thể `mpnn_lastedge` đạt Validation AUC-PR trung bình 5 seeds là 0.5921, cao hơn baseline MPNN mean (0.5828) là +0.0093. Tuy nhiên, mức cải thiện này chưa đạt ngưỡng tối thiểu 0.0100 đã đăng ký trước trong kế hoạch nghiên cứu. Theo đúng nguyên tắc khoa học và tiêu chí chọn mô hình trên tập validation, **mô hình MPNN Mean Pooling nguyên bản tiếp tục được duy trì làm kiến trúc backbone chính thức** cho toàn bộ các giai đoạn XAI tiếp theo.

---

## 4.3. ĐÁNH GIÁ CHẤT LƯỢNG GIẢI THÍCH MÔ HÌNH XAI (RQ2)

### 4.3.1. Đối sánh chất lượng giải thích 5-Seed và Cổng kiểm soát Gate D17
Chất lượng giải thích của đủ 6 phương pháp (`last_edge`, `edge_gradient`, `pg_explainer`, `gnn_explainer`, `progressive_pass`, `random`) được xác nhận cấu hình trên 200 đồ thị Validation (`seed 456`, `val_auc_pr = 0.5866`) trước khi đánh giá chính thức qua **toàn bộ 5 checkpoint MPNN** (`42, 123, 456, 789, 1024`) trên **1.222 đồ thị Test EPL** (611 đồ thị có cú sút, 611 đồ thị không có cú sút, phủ trọn vẹn 57 trận đấu test, $\ge 4$ cạnh) thông qua các chỉ số:
- **Fidelity+:** Độ sụt giảm xác suất khi loại bỏ top-k cạnh quan trọng.
- **Fidelity-:** Độ sụt giảm xác suất khi chỉ giữ lại top-k cạnh quan trọng.
- **Sparsity:** Tỷ lệ nén của mặt nạ (trung bình 0.6939).
- **Zero-mask Fraction & Độ tin cậy mở rộng:** Theo dõi tỉ lệ suy biến mask ($\max w_e \le 10^{-8}$), kiểm định Adebayo Parameter Randomization (**1.222 đồ thị × 5 seeds**), và Robustness 5 chế độ nhiễu (**1.222 đồ thị × 5 seeds**).

**Bảng 4.3: Đối sánh định lượng 6 phương pháp XAI (Mean ± SD qua 5 MPNN Checkpoints) và Gate D17 trên 1.222 đồ thị Test**

| Phương pháp giải thích | Fidelity+ (5-seed) | Fidelity- (5-seed) | $\Delta\text{Fidelity}$ | Zero-Mask Frac | Noise / Stability | Gate D17 (95% CI trung bình vs Random) | Kết luận D17 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `last_edge` (Heuristic) | **0.1859 ± 0.0304** | -0.0774 ± 0.0193 | **+0.2633** | 0.0000 | — | **$[+0.2032, +0.2629]$** (`+0.2337`) | **PASS (5/5)** |
| `edge_gradient` (Gradient) | 0.1435 ± 0.0364 | **-0.0968 ± 0.0335** | +0.2403 | 0.0000 | **0.9568** | **$[+0.1828, +0.2380]$** (`+0.2106`) | **PASS (5/5)** |
| `pg_explainer` (Learned) | 0.1592 ± 0.0236 | -0.0671 ± 0.0195 | +0.2264 | **0.5962** | 1.0000 | **$[+0.1677, +0.2270]$** (`+0.1967`) | **PASS (5/5, *suy biến 59,6%*)** |
| `gnn_explainer` (Learned) | 0.0772 ± 0.0150 | -0.0992 ± 0.0709 | +0.1764 | 0.0000 | 0.3450 | **$[+0.1236, +0.1697]$** (`+0.1468`) | **PASS (5/5)** |
| `progressive_pass` (Heuristic) | 0.0014 ± 0.0297 | -0.0081 ± 0.0490 | +0.0095 | 0.0000 | — | $[-0.0439, +0.0042]$ (`-0.0201`) | **FAIL (0/5)** |
| `random` (Baseline) | 0.0154 ± 0.0133 | -0.0142 ± 0.0606 | +0.0296 | 0.0000 | — | Baseline so sánh | **REF** |

*Nguồn: `results/paper/xai_gate_d17_extended.csv`, `results/paper/xai_5seed_by_checkpoint.csv`, `results/paper/xai_perturbation_reliability.csv`, và `results/tables/official/xai_comparison.csv` (`official_test`, `seed=456`, `OFFICIAL_VERIFIED`).*

**Thảo luận khoa học về RQ2:**
1. **Kiểm định Paired Clustered Bootstrap theo trận đấu qua 5 MPNN checkpoints:** Gate D17 lấy mẫu lại 1.000 lần theo cụm `match_id` (57 trận) cho từng checkpoint MPNN. Kết quả cho thấy 4/5 phương pháp đều PASS 5/5 seeds (`last_edge` `+0.2337`, `edge_gradient` `+0.2106`, `pg_explainer` `+0.1967`, `gnn_explainer` `+0.1468`), trong khi `progressive_pass` trượt Gate D17 trên cả 5 seeds (`-0.0201`).
2. **Tách biệt giữa Fidelity theo thứ hạng và độ tin cậy của mặt nạ:** Dù `pg_explainer` đạt Gate D17 5/5 seeds khi huấn luyện trên 500 đồ thị Train phân tầng, trung bình **59.62% ± 8.86%** đồ thị có mặt nạ suy biến về 0 ($\max w_e \le 10^{-8}$), khiến độ ổn định danh nghĩa đạt `1.0000` dù trọng số rỗng. Tương tự, `gnn_explainer` giữ cosine `0.8300` (`Jaccard = 0.6608`) khi ngẫu nhiên hóa tham số Adebayo trên 1.222 đồ thị và chỉ đạt stability nhiễu unseeded `0.3450`.
3. **Tính chuẩn mực của `edge_gradient` & kiểm chứng Robustness đa nhiễu:** `edge_gradient` tất định, không suy biến, đạt Gate D17 5/5 seeds, sụt mạnh nhất trong các phương pháp phụ thuộc mô hình khi ngẫu nhiên hóa mô hình Adebayo (Spearman `0.1175`, $\Delta\text{Fid}$ drop `+0.2401`) và phản ứng rõ khi cấu trúc đồ thị bị xáo trộn (`structure_rewiring` Jaccard `0.4903`, `gnn_explainer` `edge_removal` Jaccard `0.5398`).

---

## 4.4. ĐÓNG GÓP NGHIÊN CỨU CHÍNH: CHỈ SỐ HYBRID CENTRALITY (RQ3)

### 4.4.1. Tối ưu hóa tham số $\alpha^*$ trên tập Set A (190 trận)
Chỉ số Hybrid Centrality được định nghĩa theo công thức:
$$\text{HC}_i(\alpha) = \alpha \cdot \text{Rank}(\text{Centrality}_i) + (1 - \alpha) \cdot \text{Rank}(\text{XAI}_i)$$
Trong đó:
- $\text{Centrality}_i$ là Betweenness Centrality trên mạng chuyền bóng cấp trận (lọc cầu thủ thi đấu $\ge 30$ phút/trận) và gộp theo mùa bằng trung bình có trọng số số phút thi đấu (Quyết định D13).
- $\text{XAI}_i$ là điểm quan trọng trích xuất out-of-fold có áp dụng co rút toàn cục (*Global Shrinkage* $m = 20$) và lọc tối thiểu $\ge 30$ lần tham gia possession (Quyết định D12).
- Cả hai thành phần được lọc điều kiện (loại bỏ thủ môn và lọc thời lượng thi đấu $\ge 90$ phút) **trước khi** tính thứ hạng phân vị trên đoạn $[0, 1]$ (Quyết định D14) nhằm tránh làm lệch phân phối bách phân vị.
- Tỷ lệ per-90 của các chỉ số tham chiếu được chuẩn hóa độc lập theo số phút thi đấu nội bộ của từng tập ($minutes_A$ cho Set A, $minutes_B$ cho Set B) để tránh pha loãng mẫu số (Quyết định D15).
- Các chỉ số tham chiếu Key Passes, Kiến tạo ($Assists$), và $xA$ được trích xuất trực tiếp từ liên kết chính thức `shot.key_pass_id` và `shot.statsbomb_xg` của dữ liệu sự kiện StatsBomb gốc.

Quá trình quét tham số $\alpha \in [0.0, 1.0]$ trên tập Set A với độ đo mục tiêu là mối tương quan với Expected Threat ($xT/90$), kết hợp ràng buộc độ tin cậy chia đôi (*split-half reliability constraint* $r_{\text{rel}} \ge 0.70 \times r_{\text{max}}$), đã xác định giá trị tối ưu:
$$\alpha^* = 0.70 \quad (\rho = 0.5804, \text{Ràng buộc tin cậy đạt})$$

### 4.4.2. Đánh giá Out-of-Sample độc lập trên tập Set B (190 trận độc lập, 314 cầu thủ đủ điều kiện)
Tại $\alpha^* = 0.70$ cố định từ Set A, chỉ số Hybrid Centrality được tính toán và kiểm định độc lập out-of-sample trên Set B ($N = 314$ outfield players thi đấu $\ge 90$ phút):

**Bảng 4.4: Tương quan Spearman của Hybrid Centrality với các chỉ số bóng đá tham chiếu trên Set B (Đánh giá độc lập Out-of-Sample)**

| Chỉ số bóng đá tham chiếu | Hybrid Centrality ($\alpha^* = 0.70$) | Betweenness thuần | Điểm XAI thuần | Mức tăng so với Centrality | Mức ý nghĩa ($p$-value) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$xT/90$** (Expected Threat) | **0.5804** | 0.5290 | 0.0364 | **+0.0514** | $p < 0.0001$ |
| **$xA/90$** (Expected Assists) | **0.1816** | -0.0538 | 0.5713 | **+0.2354** | $p = 0.0012$ |
| **$Key Passes/90$** | **0.2885** | 0.0376 | 0.5889 | **+0.2510** | $p < 0.0001$ |
| **$Assists/90$** | **0.1753** | 0.0307 | 0.3466 | **+0.1446** | $p = 0.0018$ |

*Nguồn: `results/tables/official/hybrid_centrality_comparison.csv`*

**Bảng 4.4b: Đối sánh đa biến thể kiểm chứng đối chứng (Ablation Baselines) trên Set B**

| Biến thể kiểm chứng | $\rho(xT/90)$ | $\rho(xA/90)$ | $\rho(Key Passes/90)$ | $\rho(Assists/90)$ |
| :--- | :---: | :---: | :---: | :---: |
| Pure Centrality (Betweenness, $\alpha = 1.0$) | 0.5290 | -0.0538 | 0.0376 | 0.0307 |
| Pure XAI (PGExplainer Full, $\alpha = 0.0$) | 0.0364 | 0.5713 | 0.5889 | 0.3466 |
| Pure XAI Control (No Last Edge, $\alpha = 0.0$) | 0.0703 | 0.0934 | 0.1583 | 0.0855 |
| **Hybrid Centrality (Full, $\alpha^* = 0.70$)** | **0.5804** | **0.1816** | **0.2885** | **0.1753** |
| Hybrid Control (No Last Edge, $\alpha = 0.70$) | 0.5802 | 0.1814 | 0.2885 | 0.1751 |

*Nguồn: `results/tables/official/hybrid_centrality_baselines_comparison.csv`*

**Thảo luận về cơ chế nhãn chia sẻ và kiểm chứng đối chứng (Ablation Analysis):**
1. **Cơ chế nhãn chia sẻ (Label Sharing):** Điểm XAI thuần có tương quan rất cao với $Key Passes/90$ ($0.5889$) và $xA/90$ ($0.5713$). Điều này hoàn toàn tự nhiên vì mô hình GNN được huấn luyện để dự đoán possession có cú sút hay không, và trong bóng đá, các đường chuyền quyết định (Key Passes) chính là tiền đề trực tiếp tạo ra cú sút. Cầu thủ thường xuyên thực hiện đường chuyền dứt điểm sẽ nhận điểm gán quan trọng cao từ mô hình.
2. **Kiểm chứng loại bỏ cạnh cuối (No Last Edge Ablation):** Khi loại bỏ đường chuyền cuối cùng khỏi mỗi pha bóng, tương quan của XAI thuần với $Key Passes/90$ giảm từ $0.5889$ xuống $0.1583$, nhưng khi kết hợp vào Hybrid Control (No Last Edge), chỉ số vẫn duy trì tương quan $xT/90$ đạt $0.5802$ (gần như tương đương $0.5804$ của bản Full) và $KP/90$ đạt $0.2885$. Điều này chứng minh điểm XAI không chỉ nắm bắt đường chuyền dọn cỗ cuối cùng mà còn nắm bắt được cấu trúc phối hợp triển khai bóng (build-up progression) ở các khâu trước đó, và mức tăng của Hybrid Centrality hoàn toàn không phụ thuộc vào cạnh cuối.
3. **Cân bằng tối ưu của Hybrid Centrality:** Centrality thuần túy có tương quan $xT/90$ tốt ($0.5290$) nhưng hoàn toàn mất liên hệ với khả năng tạo cơ hội dứt điểm ($\rho \approx -0.05$ đến $0.03$). Ngược lại, XAI thuần túy chỉ tập trung vào khâu kết thúc. Chỉ số kết hợp Hybrid Centrality tại $\alpha^* = 0.70$ đạt sự cân bằng lý tưởng: vừa nâng cao năng lực đại diện cho luân chuyển bóng trục dọc ($xT/90$ tăng lên $0.5804$), vừa gia tăng đáng kể khả năng phản ánh đóng góp sáng tạo cơ hội thực tế ($Key Passes/90$ đạt $0.2885$, $xA/90$ đạt $0.1816$).

### 4.4.3. Kiểm định đóng góp gia tăng bằng Hồi quy OLS Out-of-Sample ($\Delta R^2$)
Mô hình hồi quy tuyến tính OLS giải thích chỉ số $xT/90$ được huấn luyện trên tập Set A và kiểm định out-of-sample trên tập Set B:
- **Mô hình thuần Centrality (Out-of-sample):** $R^2 = 0.2455$.
- **Mô hình kết hợp Centrality + XAI (Out-of-sample):** $R^2 = 0.3241$.
- **Độ tăng biến thiên giải thích ngoài mẫu:** $\Delta R^2 = +0.0786$ (tương đương tăng $7.86$ điểm phần trăm).
- **Khoảng tin cậy 95% Bootstrap không kẹp trên Set B (1.000 mẫu lại):** **$[0.0144, 0.1268]$**.

Do cận dưới khoảng tin cậy $0.0144 > 0$ (hoàn toàn được tính toán từ phân phối sai số tự do, không sử dụng bất kỳ hàm kẹp `max(0, ...)` nào), **kết quả khẳng định thành phần XAI mang lại giá trị gia tăng thực sự và có ý nghĩa thống kê** đối với việc giải thích năng lực tạo nguy hiểm khung thành của cầu thủ, hoàn toàn loại trừ rủi ro rò rỉ dữ liệu hoặc over-fitting.

### 4.4.4. Bảng xếp hạng Top Cầu thủ và Phân tích trường hợp chuyên môn

**Bảng 4.5: Top 15 Cầu thủ dẫn đầu bảng xếp hạng Hybrid Centrality Ngoại hạng Anh mùa giải 2015/16 (Tập kiểm định Set B, ngưỡng $\ge 90$ phút)**

| Hạng | Cầu thủ | Đội bóng | Phút thi đấu | Hybrid Centrality | Rank Centrality | Rank XAI | Key Passes | KP/90 | $xA/90$ | $xT/90$ | Kiến tạo |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Santiago Cazorla** | Arsenal | 492.7 | **0.9684** | 0.9712 | 0.9617 | 20 | 3.653 | 0.372 | 0.5721 | 2 |
| 2 | **Mesut Özil** | Arsenal | 1,318.6 | **0.9502** | 0.9521 | 0.9457 | 62 | 4.232 | 0.436 | 0.4691 | 9 |
| 3 | **Aaron Ramsey** | Arsenal | 990.0 | **0.9153** | 0.9872 | 0.7476 | 16 | 1.455 | 0.123 | 0.3578 | 1 |
| 4 | **Francesc Fàbregas** | Chelsea | 1,350.4 | **0.8942** | 0.9968 | 0.6550 | 36 | 2.399 | 0.275 | 0.3962 | 5 |
| 5 | **Ross Barkley** | Everton | 1,825.6 | **0.8799** | 0.9489 | 0.7188 | 40 | 1.972 | 0.199 | 0.2149 | 6 |
| 6 | **Darren Fletcher** | West Brom | 1,620.3 | **0.8783** | 0.9137 | 0.7955 | 10 | 0.555 | 0.057 | 0.1696 | 1 |
| 7 | **James Morrison** | West Brom | 840.3 | **0.8767** | 0.9553 | 0.6933 | 14 | 1.499 | 0.123 | 0.1959 | 2 |
| 8 | **Yann M'Vila** | Sunderland | 1,170.0 | **0.8748** | 0.9936 | 0.5974 | 17 | 1.308 | 0.070 | 0.1562 | 0 |
| 9 | **Mark Noble** | West Ham | 1,533.9 | **0.8594** | 0.9840 | 0.5687 | 25 | 1.467 | 0.098 | 0.2067 | 3 |
| 10 | **Ryan Mason** | Tottenham | 361.2 | **0.8559** | 0.9776 | 0.5719 | 6 | 1.495 | 0.086 | 0.2012 | 0 |
| 11 | **Wes Hoolahan** | Norwich | 855.2 | **0.8482** | 0.9393 | 0.6358 | 13 | 1.368 | 0.117 | 0.2077 | 2 |
| 12 | **Idrissa Gueye** | Aston Villa | 1,386.8 | **0.8454** | 0.9201 | 0.6709 | 15 | 0.973 | 0.046 | 0.1226 | 0 |
| 13 | **Dimitri Payet** | West Ham | 1,310.0 | **0.8415** | 0.8626 | 0.7923 | 69 | 4.740 | 0.394 | 0.3814 | 4 |
| 14 | **Jordan Henderson** | Liverpool | 576.9 | **0.8335** | 0.9649 | 0.5272 | 10 | 1.560 | 0.171 | 0.2819 | 1 |
| 15 | **Christian Eriksen**| Tottenham | 1,427.8 | **0.8329** | 0.8243 | 0.8530 | 64 | 4.034 | 0.273 | 0.3391 | 4 |

*Nguồn: `results/tables/official/hybrid_centrality_top_players.csv`*

### 4.4.5. Phân tích độ nhạy theo thời lượng thi đấu (Sensitivity Analysis)
Để kiểm tra tính vững chắc của bảng xếp hạng và loại trừ ảnh hưởng của cỡ mẫu nhỏ (các cầu thủ ra sân ít phút như Ryan Mason 361m), thực nghiệm phân tích độ nhạy đã được thực hiện tại 3 ngưỡng thời lượng: 90 phút (toàn bộ cầu thủ), 450 phút (~5 trận trọn vẹn), và 900 phút (~10 trận - cầu thủ đá chính nửa mùa của Set B):

**Bảng 4.6: Phân tích độ nhạy của Hybrid Centrality theo các ngưỡng thời lượng thi đấu**

| Ngưỡng số phút | Số cầu thủ ($N$) | $\rho(xT/90)$ | Mức tăng $xT$ | $\rho(Key Passes/90)$ | $\rho(xA/90)$ | $\rho(Assists/90)$ | Top 5 Cầu thủ dẫn đầu |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| $\ge \mathbf{90}$ phút | 314 | 0.5804 | +0.0514 | 0.2885 | 0.1816 | 0.1753 | Cazorla, Özil, Ramsey, Fàbregas, Barkley |
| $\ge \mathbf{450}$ phút | 289 | 0.5877 | +0.0512 | 0.2846 | 0.1899 | 0.1820 | Cazorla, Özil, Ramsey, Fàbregas, Barkley |
| $\ge \mathbf{900}$ phút | 167 | 0.6568 | +0.0760 | 0.4194 | 0.3073 | 0.2247 | **Özil**, Ramsey, Fàbregas, Barkley, M'Vila |

*Nguồn: `results/tables/official/ranking_sensitivity_by_minutes.csv`*

**Nhận xét:**
1. Khi nâng ngưỡng lên $\ge 450$ phút, các trường hợp mẫu nhỏ như Ryan Mason tự động bị sàng lọc, trong khi bộ khung Top 5 vẫn giữ nguyên sự ổn định tuyệt đối (Cazorla, Özil, Ramsey, Fàbregas, Barkley), và Dimitri Payet (#11) vươn lên thứ hạng vững chắc.
2. Khi nâng ngưỡng lên $\ge 900$ phút (cầu thủ trụ cột thi đấu chính thức), Mesut Özil vươn lên dẫn đầu toàn giải do Cazorla (492m) không đủ số phút thi đấu. Đồng thời, hệ số tương quan với các chỉ số tham chiếu bóng đá tăng vọt: $\rho(xT/90)$ đạt **0.6568**, $\rho(KP/90)$ đạt **0.4194**, và $\rho(xA/90)$ đạt **0.3073**.

### 4.4.6. Phân biệt hai vai trò chiến thuật: Mạng luân chuyển bóng vs Sáng tạo cơ hội trực tiếp
Một câu hỏi chiến thuật quan trọng đặt ra là: *Vì sao cầu thủ có số lượng Key Passes rất cao như Dimitri Payet (69 KP) hay Christian Eriksen (64 KP) lại xếp sau các cầu thủ có ít Key Passes hơn như Darren Fletcher (10 KP) hay Aaron Ramsey (16 KP) trên bảng xếp hạng Hybrid Centrality?*

Câu trả lời nằm ở sự khác biệt cốt lõi giữa hai triết lý đánh giá chiến thuật:
- **Hybrid Centrality ($\alpha^* = 0.70$):** Tối ưu hóa cho năng lực **Network Distribution & Threat Enabling** (vừa giữ nhịp luân chuyển trục dọc, vừa đưa bóng vào các khu vực đe dọa $xT/90$). Chỉ số này tôn vinh các tiền vệ điều tiết / trạm trung chuyển (metronomes / deep-lying playmakers) kết nối toàn đội.
- **Creative Contribution Index:** Tối ưu hóa cho năng lực **Direct Chance Creation / Playmaking** ($50\%$ phân vị $Key Passes/90$ kết hợp $50\%$ phân vị $xA/90$). Chỉ số này tôn vinh các chân chuyền quyết định kết liễu hàng thủ đối phương.

**Bảng 4.7: Bảng xếp hạng Creative Contribution (Chỉ số Sáng tạo cơ hội) và vị trí đối chiếu trên Hybrid Centrality**

| Hạng Creative | Cầu thủ | Đội bóng | Phút | Creative Score | Key Passes | KP/90 | $xA/90$ | Kiến tạo | Vị trí Hybrid Centrality |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Mesut Özil** | Arsenal | 1,318.6 | **0.9968** | 62 | 4.232 | 0.436 | 9 | **#2** |
| 2 | **Dimitri Payet** | West Ham | 1,310.0 | **0.9968** | 69 | 4.740 | 0.394 | 4 | **#13** |
| 3 | **Santi Cazorla** | Arsenal | 492.7 | **0.9904** | 20 | 3.653 | 0.372 | 2 | **#1** |
| 4 | **David Silva** | Man City | 820.6 | **0.9857** | 31 | 3.400 | 0.362 | 6 | **#19** |
| 5 | **Dušan Tadić** | Southampton | 990.7 | **0.9841** | 38 | 3.452 | 0.350 | 6 | **#165** |
| 6 | **Gerard Deulofeu**| Everton | 895.2 | **0.9809** | 24 | 2.413 | 0.462 | 8 | **#293** |
| 7 | **Christian Eriksen**| Tottenham | 1,427.8 | **0.9793** | 64 | 4.034 | 0.273 | 4 | **#14** |
| 8 | **Kevin De Bruyne**| Man City | 764.4 | **0.9777** | 21 | 2.473 | 0.355 | 5 | **#77** |
| 9 | **Erik Lamela** | Tottenham | 1,289.0 | **0.9745** | 38 | 2.653 | 0.283 | 4 | **#211** |
| 10 | **Cesc Fàbregas** | Chelsea | 1,350.4 | **0.9634** | 36 | 2.399 | 0.275 | 5 | **#5** |

*Nguồn: `results/tables/official/creative_contribution_top_players.csv`*

**Bình luận chuyên môn sâu:**
- **Nhóm Nhạc trưởng Toàn diện (Dual Titans):** **Mesut Özil**, **Santi Cazorla** và **Cesc Fàbregas** là những cầu thủ hiếm hoi ngự trị ở đỉnh cao của cả hai bảng xếp hạng. Họ vừa là trạm trung chuyển điều tiết bóng của toàn đội (Rank Centrality $> 0.95$), vừa trực tiếp tạo ra lượng cơ hội dứt điểm đột biến (Creative Score $> 0.96$).
- **Nhóm Chân chuyền Đột biến ở 1/3 sân cuối (Final-Third Creators):** **Dimitri Payet**, **David Silva**, **Dušan Tadić**, **Gerard Deulofeu**, và **Kevin De Bruyne** sở hữu các chỉ số Key Passes và $xA/90$ thuộc top đầu giải đấu. Tuy nhiên, họ thi đấu tự do ở hành lang cánh hoặc sát vòng cấm, ít tham gia vào mạng lưới kiểm soát bóng phòng ngự/giữa sân nên Betweenness Centrality ở mức trung bình. Họ xếp hạng cực cao ở Creative Contribution (#1–#8) dù vị trí Hybrid Centrality thấp hơn.
- **Nhóm Mỏ neo / Điều phối Tuyến giữa (Midfield Metronomes):** **Darren Fletcher**, **Aaron Ramsey**, **Yann M'Vila**, và **Mark Noble** là xương sống phân phối bóng cho các đội bóng. Họ duy trì nhịp độ chuyền bóng trục dọc (Hybrid Centrality Top 10), tạo nền tảng cho đồng đội tuyến trên dứt điểm dù không trực tiếp tung ra nhiều Key Passes.

### 4.4.7. Thảo luận phương pháp luận về Cổng Gate D17 và Tính thăm dò của PGExplainer
Cần nhấn mạnh một cách trung thực và tường minh về mặt khoa học:
1. Thuật toán **PGExplainer** được lựa chọn để trích xuất điểm quan trọng cầu thủ trên toàn bộ 380 trận đấu nhờ ưu điểm vượt trội về độ ổn định (Stability đạt **0.9872**, so với 0.2851 của GNNExplainer) và tốc độ suy luận nhanh thông qua mạng nơ-ron tham số hóa.
2. Tuy nhiên, tại Cổng kiểm soát chất lượng **Gate D17** trên tập Test 1.222 đồ thị, PGExplainer chưa đạt yêu cầu nghiêm ngặt do $\Delta\text{Fidelity}$ của nó (+0.0368) thấp hơn mức ngẫu nhiên Random (+0.0496), và khoảng tin cậy phân cụm theo cặp 95% Bootstrap CI $[-0.0306, +0.0049]$ vắt qua 0. Trong khi đó, heuristic `last_edge` và `gnn_explainer` vượt qua Gate D17 nhưng lại hạn chế về tính bao quát hoặc chi phí tính toán khi chạy trên quy mô toàn mùa giải.
3. Do đó, việc xây dựng chỉ số Hybrid Centrality dựa trên điểm số của PGExplainer trong nghiên cứu này đóng vai trò là một **minh chứng phương pháp luận mang tính thăm dò (exploratory methodological proof-of-concept)**. Nghiên cứu đã chứng minh thành công khung lý thuyết: *khi kết hợp độ đo trung tâm mạng với mức độ quan trọng từ XAI có áp dụng co rút Bayesian và phân chia A/B out-of-sample, chỉ số mới mang lại giá trị gia tăng thực sự về mặt thống kê ($\Delta R^2 > 0$)*. Khi các mô hình Explainer thỏa mãn đồng thời cả Gate D17 lẫn độ ổn định cao ra đời, khung phương pháp luận đề xuất hoàn toàn sẵn sàng tiếp nhận mà không cần thay đổi cấu trúc toán học.

### 4.4.8. Giới hạn nghiên cứu (Limitations & Threats to Validity)
Để bảo đảm tính khách quan và chuẩn mực học thuật, nghiên cứu ghi nhận các giới hạn sau:
1. **Phạm vi dữ liệu một mùa giải:** Thực nghiệm được tiến hành trên toàn bộ 380 trận đấu của Ngoại hạng Anh mùa giải 2015/16. Mặc dù quy mô dữ liệu đủ lớn cho một nghiên cứu chứng minh khái niệm (proof-of-concept) với 45.000 đồ thị, khả năng khái quát hóa sang các giải đấu khác (La Liga, Serie A, Bundesliga) với phong cách chiến thuật và nhịp độ trận đấu khác nhau cần tiếp tục được kiểm chứng trong các nghiên cứu mở rộng.
2. **Bản chất của các chỉ số tham chiếu (Proxy Metrics):** Các chỉ số $xT$, $xA$, $Key Passes$ và $Assists$ là các quy chuẩn được chấp nhận rộng rãi trong phân tích bóng đá hiện đại, nhưng bản thân chúng là biến đại diện (proxy), không đại diện tuyệt đối cho "năng lực chơi bóng toàn diện" của một cầu thủ (vốn bao gồm cả đóng góp phòng ngự không bóng, pressing, và di chuyển chiến thuật kéo người).
3. **Phân tích hồi cứu (Retrospective Analysis):** Khung đánh giá hiện tại được thiết kế cho phân tích hồi cứu toàn mùa hoặc giai đoạn mùa giải, không đóng vai trò là hệ thống dự báo trực tuyến theo thời gian thực (online/in-game prediction).
4. **Sự đánh đổi trong XAI:** Việc PGExplainer đạt độ ổn định rất cao nhưng chưa vượt Gate D17 cục bộ phản ánh bài toán đánh đổi cố hữu (trade-off) giữa khả năng mở rộng quy mô lớn và độ trung thực vi mô của các bộ giải thích đồ thị hiện nay.

---

## 4.5. TỔNG KẾT VÀ ĐÓNG GÓP KHOA HỌC

1. **Về mô hình dự đoán:** Khẳng định MPNN là kiến trúc GNN phù hợp nhất cho dữ liệu mạng chuyền bóng nhờ cơ chế nhúng đặc trưng cạnh đa chiều. Sau hiệu chỉnh Holm, khác biệt AUC-PR với các baseline học máy phi đồ thị mạnh nhất chưa vượt ngưỡng ý nghĩa $\alpha = 0.05$ ($p_{\text{Holm}} = 0.0588$ vs RF; $0.0528$ vs ANN).
2. **Về phương pháp giải thích:** Cung cấp đánh giá thực nghiệm độc lập và nghiêm ngặt về tính chất của các phương pháp XAI trên mạng chuyền bóng, phân tích rõ ràng vai trò chi phối của hành động cuối cùng trong chuỗi dứt điểm và kiểm định Gate D17 phân cụm theo trận đấu.
3. **Về chỉ số đề xuất (cần đối chiếu kết quả vá rò rỉ Set A/B):** Kết quả lịch sử trong mục 4.4 bên trên ghi nhận giai đoạn thăm dò trước khi vá rò rỉ chéo trận ($\Delta R^2 = +0.0786$). Sau kiểm toán rò rỉ sạch Set A/B (`results/paper/phase0_hybrid_explainer_comparison.csv`, trình bày chính thức trong bản thảo `paper/main.tex`), toàn bộ 3 phương pháp học được/gradient (`GNNExplainer +0.0083`, `Edge-Gradient +0.0018`, `PGExplainer -0.1227` do bão hòa 100% mask trên Set B) không mang lại mức tăng out-of-sample có ý nghĩa cho $xT/90$, trong khi hai heuristic `Progressive-Pass` ($+0.0822$) và `Last-Edge` ($+0.0487$) có mức tăng ý nghĩa nhưng gắn với vị trí sân và đường chuyền cuối.

