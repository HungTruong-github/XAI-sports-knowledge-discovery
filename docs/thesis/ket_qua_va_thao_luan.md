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
- **F1 phân ngưỡng & Hiệu chỉnh xác suất:** Trên kiểm định cụm 57 trận, F1-score của MPNN (`0.5726`) không khác biệt có ý nghĩa thống kê so với Random Forest (`0.5892`, $p_{\text{Holm}} = 0.1720$) hay ANN (`0.5822`, $p_{\text{Holm}} = 0.4560$). Platt scaling cải thiện có ý nghĩa cả Brier lẫn ECE cho tất cả mô hình có trọng số lớp và tree/linear ($p_{\text{Holm}} = 0.0030$).
- **Thực thi Quyết định D4:** Biến thể `mpnn_lastedge` đạt Validation AUC-PR trung bình 5 seeds là 0.5921, cao hơn baseline MPNN mean (0.5828) là +0.0093 ($p_{\text{Holm}} = 0.3518$ ở Val và $0.6867$ ở Test, không có ý nghĩa thống kê và dưới ngưỡng +0.0100). Theo đúng nguyên tắc khoa học, **mô hình MPNN Mean Pooling nguyên bản tiếp tục được duy trì làm kiến trúc backbone chính thức**.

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
1. **Kiểm định Paired Clustered Bootstrap theo trận đấu qua 5 MPNN checkpoints:** Gate D17 lấy mẫu lại 1.000 lần theo cụm `match_id` (57 trận) cho từng checkpoint MPNN và 15 cặp so sánh sau hiệu chỉnh Holm (`xai_epl_pairwise_significance.csv`). Kết quả cho thấy 4/5 phương pháp đều PASS 5/5 seeds ($p_{\text{Holm}} = 0.015$: `last_edge` `+0.2337`, `edge_gradient` `+0.2106`, `pg_explainer` `+0.1967`, `gnn_explainer` `+0.1468`), trong khi `progressive_pass` trượt Gate D17 trên cả 5 seeds (`-0.0201`, $p_{\text{Holm}} = 0.079$).
2. **Tách biệt giữa Fidelity theo thứ hạng và độ tin cậy của mặt nạ:** Dù `pg_explainer` đạt Gate D17 5/5 seeds khi huấn luyện trên 500 đồ thị Train phân tầng, trung bình **59.62% ± 8.86%** đồ thị có mặt nạ suy biến về 0 ($\max w_e \le 10^{-8}$), khiến độ ổn định danh nghĩa đạt `1.0000` dù trọng số rỗng. Tương tự, `gnn_explainer` giữ cosine `0.8300` (`Jaccard = 0.6608`) khi ngẫu nhiên hóa tham số Adebayo trên 1.222 đồ thị và nhạy hạt giống tối ưu.
3. **Tính chuẩn mực của `edge_gradient` & kiểm chứng Robustness đa nhiễu:** `edge_gradient` tất định, không suy biến, đạt Gate D17 5/5 seeds, sụt mạnh nhất có ý nghĩa trong phép kiểm định Adebayo ($p_{\text{Holm}} = 0.010$ trước `gnn_explainer` và `pg_explainer`; Spearman `0.1175`, $\Delta\text{Fid}$ drop `+0.2401`) và phản ứng rõ khi cấu trúc đồ thị bị xáo trộn (`structure_rewiring` Jaccard `0.4903`, còn `gnn_explainer` nhạy `edge_removal` Jaccard `0.5398`; mọi kiểm định cặp $p_{\text{Holm}} = 0.0133$).

---

## 4.4. ĐÓNG GÓP NGHIÊN CỨU CHÍNH: CHỈ SỐ HYBRID CENTRALITY SẠCH RÒ RỈ (RQ3)

### 4.4.1. Thiết kế giao thức A/B và Tối ưu hóa tham số $\alpha^*$ trên tập Set A (190 trận)
Chỉ số Hybrid Centrality được định nghĩa theo công thức:
$$\text{HC}_i(\alpha) = \alpha \cdot \text{Rank}(\text{Centrality}_i) + (1 - \alpha) \cdot \text{Rank}(\text{XAI}_i)$$
Trong đó:
- $\text{Centrality}_i$ là Betweenness Centrality trên mạng chuyền bóng cấp trận theo từng đội (lọc cầu thủ thi đấu $\ge 30$ phút/trận) và gộp theo nửa mùa bằng trung bình có trọng số số phút thi đấu (Quyết định D13).
- $\text{XAI}_i$ là điểm quan trọng trích xuất sạch rò rỉ từ nguồn XAI chính thức **`gnn_explainer`** (đạt Gate D17 `5/5` MPNN seeds, `zero_mask_fraction = 0.0`, `configs/hybrid_centrality.yaml`), áp dụng co rút toàn cục (*Global Shrinkage* $m = 20$ với $\mu_{\text{global}} = 0.450609$ đóng băng từ Set A) và lọc tối thiểu $\ge 30$ lần tham gia possession (Quyết định D12).
- Cả hai thành phần được lọc điều kiện (loại bỏ thủ môn và lọc thời lượng thi đấu $\ge 90$ phút) **trước khi** tính thứ hạng phân vị trên đoạn $[0, 1]$ (Quyết định D14), đồng thời chuẩn hóa tỷ lệ per-90 độc lập theo số phút thi đấu nội bộ của từng tập ($minutes_A$ cho Set A, $minutes_B$ cho Set B) để tránh rò rỉ (Quyết định D15).
- Các chỉ số tham chiếu Key Passes, Kiến tạo ($Assists$), và $xA$ được trích xuất trực tiếp từ liên kết chính thức `shot.key_pass_id` và `shot.statsbomb_xg` của dữ liệu sự kiện StatsBomb gốc.

Quá trình quét tham số $\alpha \in [0.0, 1.0]$ trên tập Set A (190 trận, 318 cầu thủ) theo mục tiêu Spearman $\rho(xT/90)$ kèm ràng buộc tin cậy split-half ($\ge 0.70 \times r_{\max}$) đã chốt:
$$\alpha^* = 0.75 \quad (\text{tỉ lệ đồng thuận 50/50 lần chia đôi ngẫu nhiên} = 100\%, \sigma = 0.0)$$

### 4.4.2. Đánh giá Out-of-Sample độc lập trên tập Set B (190 trận, 314 cầu thủ)
Tại $\alpha^* = 0.75$ cố định từ Set A, chỉ số Hybrid Centrality với nguồn chính thức `gnn_explainer` được kiểm định độc lập trên Set B ($N = 314$ cầu thủ ngoài khung gỗ, độ trùng lắp cầu thủ với Set A là $285/314 = 90.76\%$):

**Bảng 4.4: Tương quan Spearman của Hybrid Centrality (`gnn_explainer`, $\alpha^* = 0.75$) với các thước đo bóng đá trên Set B**

| Chỉ số bóng đá tham chiếu | Hybrid Centrality ($\alpha^* = 0.75$) | Betweenness thuần | Điểm XAI thuần | Mức tăng so với Centrality | Mức ý nghĩa ($p$-value Hybrid) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$xT/90$** (Expected Threat) | **0.5166** | 0.5288 | -0.0569 | -0.0122 | $p < 0.0001$ |
| **$xA/90$** (Expected Assists) | **0.0389** | -0.0537 | **0.3280** | +0.0926 | $p = 0.4919$ |
| **$Key Passes/90$** | **0.1504** | 0.0380 | **0.3728** | **+0.1125** | $p = 0.0076$ |
| **$Assists/90$** | **0.0910** | 0.0307 | **0.2073** | +0.0604 | $p = 0.1074$ |

*Nguồn: `results/tables/official/hybrid_centrality_comparison.csv`*

**Bảng 4.4b: Đối sánh toàn diện 6 Explainer sạch rò rỉ Set A/B và Đa độ đo Centrality / Simple Hybrid trên Set B**

| Phương pháp / Baseline đối chứng | Gate D17 / Tầng | $\alpha^*$ (Set A) | $\rho(xT/90)$ | $\rho(KP/90)$ | $\Delta R^2_{\text{OOS}}$ ($xT/90$) | 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (`gnn_explainer`, chính thức)** | **PASS (`VALIDATED`)** | 0.75 | 0.5166 | 0.1504 | **+0.0083** | `[-0.0417, +0.0438]` |
| Hybrid (`pg_explainer`) | PASS *(suy biến 100% Set B)* | 0.70 | 0.4145 | -0.0286 | -0.1227 | `[-0.1732, -0.0790]` |
| Hybrid (`edge_gradient`) | PASS (`VALIDATED`) | 0.75 | 0.5216 | 0.1976 | +0.0018 | `[-0.0392, +0.0374]` |
| Hybrid (`progressive_pass`) | **FAIL (`EXPLORATORY`)** | 0.65 | 0.5809 | 0.3134 | +0.0822 | `[+0.0383, +0.1255]` |
| Hybrid (`last_edge`) | PASS (`VALIDATED`) | 0.70 | 0.5707 | 0.2820 | +0.0487 | `[+0.0088, +0.0890]` |
| Hybrid (`random`) | `REF` | 1.00 | 0.5288 | 0.0380 | -0.0002 | `[-0.0006, +0.0003]` |
| Pure Centrality (**PageRank**) | Baseline | — | **0.6452** | **0.5472** | — | — |
| Tactical (**Progressive Passes/90**) | Baseline | — | **0.8239** | 0.1887 | — | — |
| **Simple Hybrid (`Betw + ProgPass/90`)** | Baseline | 0.00 | **0.8239** | 0.1887 | **+0.3517** | *team-cluster: `[0.2873, 0.4464]`* |
| **Simple Hybrid (`Betw + FinalThird/90`)** | Baseline | 0.30 | **0.8474** | **0.5986** | — | — |

*Nguồn: `results/paper/hybrid_by_explainer_comparison.csv`, `results/tables/official/hybrid_centrality_baselines_comparison.csv`, `results/tables/official/hybrid_centrality_manifest.json`.*

**Thảo luận về kết quả thực chứng RQ3:**
1. **Không thổi phồng vai trò của điểm XAI học được:** Khi cô lập chặt chẽ rò rỉ Set A/B, **cả 3 explainer dựa trên mô hình GNN** (`GNNExplainer +0.0083`, `Edge-Gradient +0.0018`, `PGExplainer -0.1227`) đều **không mang lại mức tăng $\Delta R^2_{\text{OOS}}$ có ý nghĩa thống kê** cho $xT/90$ lẫn 3 chỉ số sáng tạo còn lại sau hiệu chỉnh Holm trên cả 4 đầu ra (`hybrid_oos_all_metrics.csv`, mọi `cluster_boot_p_holm >= 0.6516`; với cả khoảng tin cậy 95% theo cầu thủ `[-0.0417, +0.0438]` lẫn cluster bootstrap 20 câu lạc bộ `[-0.0550, +0.0503]` đều chứa 0). Điểm XAI giúp Hybrid nhích tương quan với `Key Passes/90` (từ `0.0380` lên `0.1504`), nhưng kiểm định suy giảm thiên lệch vị trí (`xai_spatial_bias_significance.csv`) chứng minh nguyên nhân chủ yếu đến từ tọa độ dọc sân `mean_x` (sụt 71,87%–78,76%, Steiger $Z = 12.08\text{–}12.44$, $p_{\text{Holm}} = 0.018$) và phân tầng vị trí (`FW` sụt $-0.1665$ so với Betweenness, $p_{\text{Holm}} = 0.0057$).
2. **Giá trị đối chứng của PageRank & Simple Hybrid:** Các độ đo mạng có trọng số/hướng như **PageRank** (`xt=0.6452, KP=0.5472`) và **Simple Hybrid** kết hợp Betweenness với biến đếm chiến thuật đơn giản (`Progressive Passes/90` đạt $\Delta R^2_{\text{OOS}} = +0.3517$) vượt trội rõ rệt Hybrid XAI trong dự đoán giá trị cầu thủ cả mùa. Kết quả âm tính trung thực này định vị đúng giá trị thực của GNN-XAI ở cấp độ vi mô (giải thích từng pha bóng) thay vì thay thế thống kê hành động cấp cầu thủ.

### 4.4.3. Bảng xếp hạng Top Cầu thủ & Độ nhạy Đa chiều (`gnn_explainer`)

**Bảng 4.5: Top 15 Cầu thủ dẫn đầu Hybrid Centrality sạch rò rỉ (`gnn_explainer`, $\alpha^* = 0.75$, Set B $\ge 90$ phút)**

| Hạng | Cầu thủ | Đội bóng | Phút thi đấu | Hybrid Centrality | Rank Centrality | Rank XAI | $xT/90$ | $xA/90$ | KP/90 | Kiến tạo |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Francesc Fàbregas i Soler** | Chelsea | 1,350.4 | **0.9449** | 0.9968 | 0.7891 | 0.3962 | 0.275 | 2.399 | 5 |
| 2 | **Yann Gérard M'Vila** | Sunderland | 1,170.0 | **0.9329** | 0.9936 | 0.7508 | 0.1562 | 0.070 | 1.308 | 0 |
| 3 | **Ross Barkley** | Everton | 1,825.6 | **0.9241** | 0.9489 | 0.8498 | 0.2149 | 0.199 | 1.972 | 6 |
| 4 | **N'Golo Kanté** | Leicester City | 1,473.6 | **0.9137** | 0.9297 | 0.8658 | 0.1283 | 0.059 | 0.733 | 2 |
| 5 | **Jordan Brian Henderson** | Liverpool | 576.9 | **0.9058** | 0.9649 | 0.7284 | 0.2819 | 0.171 | 1.560 | 1 |
| 6 | **Santiago Cazorla González** | Arsenal | 492.7 | **0.9018** | 0.9712 | 0.6933 | 0.5721 | 0.372 | 3.653 | 2 |
| 7 | **Mark Noble** | West Ham United | 1,533.9 | **0.9010** | 0.9840 | 0.6518 | 0.2067 | 0.098 | 1.467 | 3 |
| 8 | **Mesut Özil** | Arsenal | 1,318.6 | **0.8994** | 0.9521 | 0.7412 | 0.4691 | 0.436 | 4.232 | 9 |
| 9 | **Darren Fletcher** | West Brom | 1,620.3 | **0.8922** | 0.9137 | 0.8275 | 0.1696 | 0.057 | 0.555 | 1 |
| 10 | **Simon Francis** | AFC Bournemouth | 1,620.0 | **0.8906** | 0.9808 | 0.6198 | 0.2162 | 0.090 | 1.056 | 2 |
| 11 | **Danny Drinkwater** | Leicester City | 1,429.4 | **0.8866** | 1.0000 | 0.5463 | 0.2509 | 0.137 | 1.196 | 2 |
| 12 | **Aaron Ramsey** | Arsenal | 990.0 | **0.8858** | 0.9872 | 0.5815 | 0.3578 | 0.123 | 1.455 | 1 |
| 13 | **James Morrison** | West Brom | 840.3 | **0.8826** | 0.9553 | 0.6645 | 0.1959 | 0.123 | 1.499 | 2 |
| 14 | **Wes Hoolahan** | Norwich City | 855.2 | **0.8818** | 0.9393 | 0.7093 | 0.2077 | 0.117 | 1.368 | 2 |
| 15 | **Gareth Barry** | Everton | 1,576.1 | **0.8818** | 0.8946 | 0.8435 | 0.2367 | 0.061 | 0.685 | 0 |

*Nguồn: `results/tables/official/hybrid_centrality_top_players.csv`*

**Bảng 4.6: Độ nhạy thời lượng thi đấu, lưới 2D ($\alpha, m$) & phân tầng vị trí**

| Phân tích độ nhạy | Nhóm / Ngưỡng | $N$ | $\rho(xT/90)$ | Chênh lệch vs Cent | $\rho(KP/90)$ | Ghi chú chính |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Thời lượng ($\alpha^*=0.75$) | $\ge 90$ phút | 314 | 0.5166 | -0.0122 | 0.1504 | Top 5: Fàbregas, M'Vila, Barkley, Kanté, Henderson |
| Thời lượng ($\alpha^*=0.75$) | $\ge 450$ phút | 289 | 0.5316 | -0.0043 | 0.1388 | Top 5 ổn định 100% |
| Thời lượng ($\alpha^*=0.75$) | $\ge 900$ phút | 167 | 0.5798 | +0.0006 | 0.2835 | Mesut Özil vươn vào Top 5 thay Henderson |
| Vị trí thi đấu (`DF`) | Hậu vệ | 131 | 0.5623 | +0.0008 | 0.3565 | Cải thiện nhẹ tương quan KP/90 |
| Vị trí thi đấu (`MF`) | Tiền vệ | 106 | 0.4704 | +0.0213 | 0.2499 | Nhóm hưởng lợi rõ nhất (+0.0213 $xT/90$) |
| Vị trí thi đấu (`FW`) | Tiền đạo | 77 | 0.3214 | -0.1665 | 0.2519 | Thiên lệch XAI cao (`0.7032`) làm lệch thứ hạng |

*Nguồn: `results/tables/official/{ranking_sensitivity_by_minutes,sensitivity_2d_alpha_m,position_stratification}.csv`.*

### 4.4.4. Phân biệt hai vai trò chiến thuật & Giới hạn Nghiên cứu
- **Hybrid Centrality ($\alpha^* = 0.75$, `gnn_explainer`):** Nhấn mạnh vai trò **Network Distribution** qua trọng số 75% cho Betweenness Centrality (Fàbregas, M'Vila, Kanté, Drinkwater, Noble).
- **Creative Contribution Index:** Đo lường **Direct Chance Creation / Playmaking** ($50\%$ phân vị $KP/90 + 50\%$ phân vị $xA/90$) với Top 5 gồm Dimitri Payet (`0.9968`, 69 KP), Mesut Özil (`0.9968`, 62 KP), Santi Cazorla (`0.9904`), David Silva (`0.9857`) và Dušan Tadić (`0.9841`) (`results/tables/official/creative_contribution_top_players.csv`).
- **Hạn chế phương pháp luận đã ghi nhận tường minh:** (1) Phạm vi một mùa giải EPL chính (kèm kiểm định ngoài zero-shot trên 380 trận La Liga ở Bước 10); (2) Chưa có đánh giá định tính độc lập của chuyên gia phân tích chiến thuật bóng đá; (3) Kết quả OLS không đạt ý nghĩa thống kê với 3 explainer học sâu; (4) `PGExplainer` đạt Gate D17 danh nghĩa nhưng suy biến mặt nạ toàn phần về 0 trên `59.62%` đồ thị Test và `100%` trên Set B.

---

## 4.5. TỔNG KẾT VÀ ĐÓNG GÓP KHOA HỌC

1. **Về mô hình dự đoán (RQ1):** MPNN dẫn đầu nhóm GNN (`0.5945 ± 0.0139` AUC-PR trên EPL; `0.5901` zero-shot trên La Liga) nhờ truyền thông điệp điều kiện hóa theo cạnh 12D, nhưng chưa vượt được hai mô hình phi đồ thị mạnh nhất (`Random Forest 0.6198`, `ANN 0.6117`; $p_{\text{Holm}} \ge 0.0528$).
2. **Về phương pháp giải thích (RQ2):** Thiết lập tiêu chuẩn kiểm định Gate D17 trên 5 MPNN checkpoints (`1.222` đồ thị EPL Test & `1.200` đồ thị La Liga), phanh phui sự khác biệt giữa Fidelity theo thứ hạng và độ tin cậy thực sự của mặt nạ (`PGExplainer` suy biến 59.6%/58.4%; `GNNExplainer` giữ cosine `0.83` dưới nhiễu tham số Adebayo).
3. **Về chỉ số Hybrid Centrality (RQ3):** Thiết lập thành công giao thức Set A/B sạch rò rỉ với `gnn_explainer` ($\alpha^* = 0.75$), bác bỏ kết quả thăm dò rò rỉ cũ ($\Delta R^2 = +0.0786$), và chỉ ra một cách trung thực rằng **XAI học sâu chưa chứng minh được giá trị gia tăng $\Delta R^2_{\text{OOS}}$ vượt qua Betweenness** (khác với các độ đo mạng có hướng như PageRank hoặc Simple Hybrid dùng biến đếm chuyền tịnh tiến).

