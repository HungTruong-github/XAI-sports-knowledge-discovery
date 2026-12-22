# Báo Cáo Thực Nghiệm Mở Rộng: Đánh Giá Khả Năng Tổng Quát Hóa Xuyên Giải Đấu (Cross-League Zero-Shot Evaluation)

> **Bản chuẩn hóa chính thức (20 checkpoints, 4 GNN × 5 seeds):** Tài liệu sử dụng bộ kết quả kiểm chứng nguồn 20/20 từ [`results/cross_league/official_5seed/README.md`](../../results/cross_league/official_5seed/README.md) (sinh bởi `scripts/16_evaluate_cross_league_all_seeds.py`). Bảng RQ1 cũ không tái lập được đã được loại bỏ khỏi báo cáo này.

**Domain Huấn luyện (Source Domain):** Premier League 2015/2016 (`competition_id: 2`, `season_id: 27`) — 380 trận đấu  
**Domain Đánh giá Ngoại suy (Target Domain):** La Liga 2015/2016 (`competition_id: 11`, `season_id: 27`) — 380 trận đấu  
**Giao thức Thực nghiệm (Protocol):** **Strict Zero-shot External Domain Transfer** (Khóa toàn bộ trọng số mô hình GNN, siêu tham số giải thích XAI, ngưỡng $\alpha^*$ và trung bình co rút $\mu_{\text{global}}$ từ EPL Set A; giải La Liga được giữ kín hoàn toàn khỏi quá trình huấn luyện và tinh chỉnh).

---

## 1. Động Lực Khoa Học & Thiết Kế Nghiên Cứu

Trong phân tích dữ liệu bóng đá và học máy trên đồ thị (Graph Machine Learning), nguy cơ lớn nhất của các mô hình GNN là **overfitting vào văn hóa thi đấu và cấu trúc mạng lưới cục bộ của một giải đấu cụ thể**. Mỗi giải đấu có phong cách chiến thuật (tactical meta) riêng biệt:
- **Premier League (EPL):** Trực diện, tốc độ chuyển trạng thái cao, tần suất tranh chấp và chuyền dài lớn.
- **La Liga:** Kiểm soát bóng tuần hoàn theo vị trí (juego de posición), mật độ đường chuyền ngắn cao, cự ly đội hình hẹp hơn.

Thay vì gộp dữ liệu hai giải để huấn luyện chung (vốn chỉ làm tăng dung lượng mẫu nhưng triệt tiêu khả năng kiểm định ngoại suy), nghiên cứu này thiết lập một **thực nghiệm chuyển giao không mẫu (zero-shot transfer)**:
1. **Toàn bộ pipeline phát triển trên EPL 2015/16:** Huấn luyện 4 kiến trúc GNN (MPNN, GCN, GATv2, GraphSAGE) với 5 seeds, tối ưu hóa bộ giải thích XAI (`gnn_explainer` / Gate D17), và đóng băng tham số Hybrid Centrality theo từng explainer ($\alpha^* = 0.75, \mu_{\text{global}} = 0.450609$ cho `gnn_explainer`; Shrinkage $m = 20$).
2. **Khóa cứng toàn bộ tham số (Freezing):** Không huấn luyện lại bất kỳ trọng số nào, không tinh chỉnh ngưỡng hay siêu tham số.
3. **Đánh giá trên toàn bộ 380 trận La Liga 2015/16 (46.480 đồ thị possession):** Kiểm tra tính tổng quát hóa qua ba câu hỏi nghiên cứu (RQ1, RQ2, RQ3).

---

## 2. Dữ Liệu Thực Nghiệm La Liga 2015/2016

Toàn bộ dữ liệu được tải từ **StatsBomb Open Data** qua `scripts/01_download_data.py` (`configs/data.yaml` cho EPL và `configs/data_cross_league_laliga.yaml --workers 4` cho La Liga), đồng bộ checksum vào `results/metadata/official/data_provenance_manifest.json` và tiền xử lý qua `scripts/03_preprocess.py`, `scripts/04_build_graphs.py`:

| Tiêu chí | Premier League 2015/16 (Source) | La Liga 2015/16 (Target) | Ghi chú so sánh |
| :--- | :---: | :---: | :--- |
| **Số trận đấu hợp lệ** | 380 | 380 | Toàn bộ mùa giải chính thức |
| **Tổng số sự kiện thô** | 1.313.773 | 1.295.354 | Tương đương về quy mô sự kiện |
| **Số chuỗi sở hữu bóng sạch (Step 2)** | 45.365 | 46.720 | La Liga có nhiều possession ngắn hơn |
| **Số lượng đồ thị sau cắt hậu-sút (Step 3)** | 45.047 | 46.480 | Đồ thị có $\ge 2$ đường chuyền hợp lệ |
| **Số đồ thị có cú sút ($y = 1$)** | 6.153 (13.66%) | 5.670 (12.20%) | Tỉ lệ nhãn dương ổn định giữa 2 giải |
| **Tổng số nút (Nodes) / Cạnh (Edges)** | 220.591 / 255.882 | 223.863 / 250.401 | Cấu trúc đồ thị quy mô tương đồng |
| **Số cầu thủ / Số đội bóng** | 525 / 20 | 538 / 20 | Đầy đủ 20 câu lạc bộ mỗi giải |
| **Ground Truth Tham chiếu** | Lineups + Events | Lineups + Events | Trích trực tiếp minutes, xT, xA, key passes |

---

## 3. RQ1 — Khả Năng Tổng Quát Hóa Của Mô Hình Dự Đoán (Model Transferability)

Kết quả kiểm định Zero-shot trên toàn bộ **46.480 đồ thị La Liga 2015/16 (380 trận)** qua **toàn bộ 20 checkpoint chính thức (4 GNN × 5 seeds)** từ `scripts/16_evaluate_cross_league_all_seeds.py` (`results/cross_league/official_5seed/model_transfer_summary.csv`), kèm 1.000 lần bootstrap theo cụm trận:

| Mô hình GNN Backbone | Số seed | EPL Test AUC-PR | La Liga Zero-shot AUC-PR [KTC 95%] | Hiệu số $\Delta$ AUC-PR [KTC 95%] | EPL Test AUC-ROC | La Liga Zero-shot AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MPNN (Edge-conditioned)** | 5 | **0.5945** | **0.5901** `[0.5784, 0.6023]` | `-0.0044 [-0.0394, +0.0322]` | **0.8725** | **0.8819 (+0.0094)** |
| **GraphSAGE** | 5 | 0.5159 | 0.5230 `[0.5098, 0.5376]` | `+0.0071 [-0.0295, +0.0465]` | 0.8503 | 0.8658 (+0.0155) |
| **GATv2** | 5 | 0.4600 | 0.4795 `[0.4668, 0.4933]` | `+0.0195 [-0.0201, +0.0595]` | 0.8395 | 0.8557 (+0.0162) |
| **GCN** | 5 | 0.4526 | 0.4625 `[0.4491, 0.4767]` | `+0.0099 [-0.0285, +0.0500]` | 0.8310 | 0.8491 (+0.0181) |

![Cross-League Model Transfer](file:///d:/Project/XAI-sports-knowledge-discovery/results/figures/official/fig6_cross_league.png)

### Phân tích thực nghiệm (20 checkpoints đã xác thực SHA-256 & 20/20 EPL Source Verification):
1. **Không có sụp đổ xuyên giải đấu ở các GNN:** Không mô hình nào trong cả 4 kiến trúc có hiệu số AUC-PR giữa La Liga và tập Test EPL có ý nghĩa thống kê sau Holm–Bonferroni (`transfer_significance.csv`, đều $p_{\text{Holm}} = 1.000$), trong khi cả 6 cặp so sánh 4-GNN trên La Liga đều đạt ý nghĩa ($p_{\text{Holm}} = 0.006$, `laliga_model_significance.csv`).
2. **Bảo toàn tuyệt đối thứ tự kiến trúc:** Xếp hạng hiệu năng giữ nguyên hoàn toàn trên La Liga (`MPNN 0.5901 > GraphSAGE 0.5230 > GATv2 0.4795 > GCN 0.4625`), phản ánh độ bền của các quy luật hình học chuyền bóng (vị trí, hướng, độ dài đường chuyền) dưới chuẩn hóa sân $120 \times 80$. Tỉ lệ dương nền ở La Liga thấp hơn EPL (`12,20%` so với `13,81%` trên Test EPL), nên việc MPNN duy trì `0.5901` tương ứng mức lift tăng từ `4,30×` lên `4,84×`.
3. **Diễn giải Brier & AUC-ROC:** AUC-ROC của cả 4 GNN trên La Liga giữ ổn định hoặc nhỉnh nhẹ (`0.8491–0.8819`); Brier thô phản ánh ảnh hưởng từ `weighted_bce` của giai đoạn huấn luyện EPL và tỷ lệ nền thấp hơn ở La Liga.

---

## 4. RQ2 — Khả Năng Chuyển Giao Lời Giải Thích XAI & Độ Tin Cậy Trên La Liga (6 Phương Pháp × 5 Checkpoints)

Kiểm định **Strict Zero-shot Transfer** cho toàn bộ **6 phương pháp giải thích** qua **toàn bộ 5 checkpoint MPNN chính thức của EPL** (`42, 123, 456, 789, 1024`) đồng bộ trên **toàn bộ 1.200 đồ thị La Liga** phân tầng cân bằng lớp (600 dương, 600 âm, $\ge 4$ cạnh; lưu tại `canonical_laliga_1200.csv`, `PGExplainer` huấn luyện thuần trên **500 đồ thị EPL Train**, không chạm dữ liệu La Liga):

| Phương pháp Giải thích | Checkpoints | Fid+ (5-seed Mean) | Fid− (5-seed Mean) | $\Delta\text{Fid}$ | Zero-Mask Frac | Cross-seed Jaccard | Gate D17 vs Random [95% CI] | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Last-Edge Heuristic** | 5 / 1.200g | **0.1964 ± 0.0315** | -0.0787 ± 0.0282 | **+0.2750** | 0.0000 | 1.0000 | **+0.2539** `[+0.2256, +0.2823]` | **PASS (5/5)** |
| **Edge-Gradient** | 5 / 1.200g | 0.1585 ± 0.0384 | **-0.0975 ± 0.0401** | +0.2561 | 0.0000 | 0.6788 | **+0.2350** `[+0.2082, +0.2631]` | **PASS (5/5)** |
| **PGExplainer** | 5 / 1.200g | 0.1696 ± 0.0278 | -0.0708 ± 0.0297 | +0.2404 | **0.5843** | 0.9250 | **+0.2193** `[+0.1918, +0.2468]` | **PASS (5/5, suy biến 58,4%)** |
| **GNNExplainer** | 5 / 1.200g | 0.0845 ± 0.0161 | -0.0844 ± 0.0733 | +0.1689 | 0.0000 | 0.6774 | **+0.1478** `[+0.1190, +0.1756]` | **PASS (5/5)** |
| **Progressive-Pass** | 5 / 1.200g | 0.0088 ± 0.0262 | 0.0059 ± 0.0539 | +0.0029 | 0.0000 | 1.0000 | -0.0182 `[-0.0434, +0.0078]` | **FAIL (0/5)** |
| **Random Baseline** | 5 / 1.200g | 0.0186 ± 0.0156 | -0.0025 ± 0.0664 | +0.0211 | 0.0000 | 1.0000 | REF | **REF** |

*Nguồn: `results/cross_league/official_5seed/script14/{xai_transfer_metrics,xai_transfer_by_checkpoint,xai_transfer_adebayo,xai_transfer_reliability}.csv` (đồng bộ sang `results/cross_league/`) và `xai_transfer_manifest.json`.*

### Nhận định Khoa học & Kiểm định Độ tin cậy Xuyên giải đấu (Adebayo & 5-Perturbation):
1. **Tái lập hoàn toàn quy luật Gate D17 từ EPL sang La Liga:** Thứ tự hiệu năng giữ nguyên tuyệt đối ($p_{\text{Holm}} = 0.015$ khi đối chiếu Random cho bốn phương pháp dẫn đầu; `Progressive-pass` FAIL $p_{\text{Holm}} = 0.1379$) và kiểm định hai mẫu độc lập EPL vs La Liga (`xai_epl_vs_laliga_transfer_significance.csv`) cho thấy **0/36** so sánh chuyển miền có khác biệt ý nghĩa sau Holm ($p_{\text{Holm}} \ge 0.096$).
2. **Tái lập hiện tượng suy biến mặt nạ & phụ thuộc seed ngoài giải:** `PGExplainer` chuyển giao zero-shot bị suy biến về 0 ở **58,43%** đồ thị La Liga (tương đồng mức 59,62% trên EPL). Trên kiểm định Adebayo **1.200 đồ thị × 5 checkpoints** (`xai_transfer_adebayo.csv`), `edge_gradient` giảm mạnh Spearman về `0.1024` (`Jaccard 0.2848`, `ΔFid drop = +0.2560`), trong khi `gnn_explainer` vẫn giữ nguyên cosine `0.8288` (`Jaccard 0.6612`, Spearman `0.7341`).
3. **Robustness đa nhiễu trên La Liga (`xai_transfer_reliability.csv`, đồng bộ 1.200 đồ thị × 5 seeds & 1.200 đồ thị × `seed 456`):** Dưới nhiễu tọa độ và đặc trưng nhỏ, các explainer phụ thuộc mô hình duy trì cosine `>= 0.9566`. Khi xóa cạnh (`edge_removal`), Jaccard của `gnn_explainer` giảm còn `0.5507` (`cosine 0.8054`); khi xáo trộn kết nối (`structure_rewiring`), Jaccard của `edge_gradient` giảm mạnh còn `0.5280` (`cosine 0.7433`), còn `progressive_pass` giữ nguyên `1.0000` dù xác suất dự đoán dịch chuyển `0.1262`.

---

## 5. RQ3 — Đánh Giá Chỉ Số Hybrid Centrality Đồng Bộ 6 Explainers Trên La Liga

Sử dụng giao thức đồng bộ hoàn toàn với Bước 9 EPL: chọn tất định tối đa **30 đồ thị/trận** có $\ge 4$ cạnh trên toàn bộ **380 trận La Liga (`11.400` đồ thị)**, khóa nghiêm ngặt tham số $\alpha^*$ và $\mu_{\text{global}}$ đóng băng từ EPL Set A, Empirical Bayes Shrinkage $m = 20.0$, tối thiểu $N_{\min} = 30$ possessions, loại thủ môn và lọc $\ge 90$ phút (**394 cầu thủ đủ điều kiện**, và kiểm định độc lập Half A/B 190/190 trận với **379 cầu thủ** ở Half B).

### 5.1. Đối sánh 6 Explainers trên La Liga (`hybrid_centrality_by_explainer.csv`)

| Phương pháp XAI | $\alpha^*$ (EPL Set A) | $\mu_{\text{global}}$ (EPL) | $N$ | $\rho_{\text{HC}}(xT/90)$ | $\rho_{\text{HC}}(KP/90)$ | Chênh lệch $xT/90$ vs Betw | Full $\Delta R^2_{xT}$ [Team CI 95%] | Split A$\rightarrow$B OOS $\Delta R^2_{xT}$ [CI 95%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gnn_explainer` (Chính thức)** | 0.75 | 0.450609 | 394 | 0.4868 | -0.0330 | -0.0126 | +0.0050 `[-0.0076, +0.0162]` | +0.0077 `[-0.0004, +0.0163]` |
| `pg_explainer` (500 EPL Train) | 0.70 | 0.020701 | 394 | 0.5848 | 0.2001 | +0.0854 | +0.1117 `[+0.0437, +0.1662]` | +0.0875 `[+0.0381, +0.1325]` |
| `edge_gradient` | 0.75 | 0.326937 | 394 | 0.5506 | 0.0907 | +0.0512 | +0.0579 `[+0.0220, +0.0996]` | +0.0375 `[+0.0067, +0.0677]` |
| `progressive_pass` (Heuristic) | 0.65 | 0.492087 | 394 | 0.6321 | 0.2414 | +0.1327 | +0.1385 `[+0.0994, +0.1748]` | +0.1027 `[+0.0606, +0.1420]` |
| `last_edge` (Heuristic) | 0.70 | 0.175032 | 394 | 0.5875 | 0.1700 | +0.0882 | +0.0784 `[+0.0347, +0.1320]` | +0.0585 `[+0.0265, +0.0899]` |
| `random` | 1.00 | 0.496740 | 394 | 0.4994 | -0.1117 | 0.0000 | +0.0018 `[-0.0048, +0.0074]` | +0.0021 `[-0.0024, +0.0066]` |

### 5.2. Tách bạch Giá trị Chuyển giao: `GNNExplainer` vs `Last-Edge` & Đa Centrality Baselines

Nguồn dữ liệu: `results/cross_league/{hybrid_centrality_gnn_explainer_metrics,hybrid_centrality_metrics,hybrid_centrality_baselines_comparison}.csv`

1. **Chuyển giao với Learned `GNNExplainer` (`hybrid_centrality_gnn_explainer_metrics.csv`, $\alpha^*=0.75$):**
   - Khớp nhất quán với phát hiện sạch rò rỉ tại EPL: `Hybrid GNNExplainer` đạt $\rho(xT/90) = 0.4868$ (so với Betweenness `0.4994`, chênh `-0.0126`), $\Delta R^2_{\text{full}} = +0.0050$ (`95% team-cluster CI [-0.0076, +0.0162]`) và Split A$\rightarrow$B OOS $\Delta R^2 = +0.0077$ (sau hiệu chỉnh Holm 4 đầu ra trong `laliga_hybrid_oos_all_metrics.csv`: `cluster_boot_p_holm = 0.078`, `player_boot_p_holm = 0.1318`, chỉ còn `key_passes_per_90 +0.0489` đạt `p_holm = 0.040`). Đặc biệt, kiểm định thiên lệch không gian trực tiếp trên 394 cầu thủ La Liga (`xai_spatial_bias_audit_laliga_significance.csv`) xác nhận tương quan `GNNExplainer` sụp đổ `100.6%–123.5%` sau khi loại trừ tuyến tính `mean_x` (Steiger $Z = 14.01\text{–}14.49$, `player_boot_p_holm = 0.024`).
2. **Chuyển giao với `Last-Edge` & `Edge-Gradient`:**
   - Khi dùng `Last-Edge` ($\alpha^* = 0.70$, `11.400` đồ thị, `n = 394`): $\rho(xT/90) = \mathbf{0.5875}$ (tăng `+0.0882` vs Betweenness `0.4994`), $\rho(xA/90) = 0.1058$, $\rho(KP/90) = 0.1700$, `Full Delta R^2(xT) = +0.0784` (`team CI [0.0347, 0.1320]`), `Split A->B OOS = +0.0585`.
   - `PGExplainer` chuyển giao zero-shot (`500` đồ thị EPL Train) dù suy biến 58.43% về 0 nhưng ở các pha còn lại vẫn dồn trọng số vào đường chuyền tạo cơ hội ($\rho_{\text{XAI}}(KP/90) = 0.7265$, $\Delta R^2_{\text{OOS}} = +0.0875$).
3. **Đa độ đo Centrality & Simple Hybrid Baselines trên La Liga (`hybrid_centrality_baselines_comparison.csv`):**
   - `Pure Centrality`: **PageRank** (`xt=0.5963`, `xA=0.4086`, `KP=0.4863`), **Eigenvector** (`xt=0.6074`, `KP=0.4163`), **Closeness** (`xt=0.5699`), **Degree In** (`xt=0.6494`).
   - `Tactical Counts & Simple Hybrid`: **Progressive Passes/90** (`xt=0.7968`), **Final-Third Passes/90** (`xt=0.7872`, `KP=0.7276`), **Simple Hybrid (Betw + ProgressivePasses/90)** (`xt=0.6233`), **Simple Hybrid (Betw + FinalThirdPasses/90)** (`xt=0.7066`).

---

### 5.3. Top 15 Cầu thủ La Liga 2015/2016 (`results/cross_league/hybrid_centrality_top_players.csv`, `n = 394`)

| Hạng | Cầu thủ (Player Name) | Đội bóng (Club) | Số phút | Hybrid Centrality | Centrality Rank | XAI Rank | $xT/90$ | $xA/90$ | Key Passes/90 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Anaitz Arbilla Zabala** | Espanyol | 630.0 | **0.8885** | 0.9771 | 0.6819 | 0.2511 | 0.066 | 1.000 |
| **2** | **Éver Banega** | Sevilla | 1733.4 | **0.8751** | 0.9949 | 0.5954 | 0.4010 | 0.230 | 2.077 |
| **3** | **Koke (Jorge Resurrección)** | Atlético Madrid | 2974.5 | **0.8509** | 0.9975 | 0.5089 | 0.3188 | 0.279 | 2.360 |
| **4** | **Juan Carlos Valerón Santana** | Las Palmas | 377.8 | **0.8433** | 0.9440 | 0.6081 | 0.2337 | 0.029 | 1.429 |
| **5** | **David Zurutuza Veillet** | Real Sociedad | 1133.1 | **0.8394** | 0.8982 | 0.7023 | 0.1682 | 0.104 | 1.033 |
| **6** | **Lionel Messi** | FC Barcelona | 2727.6 | **0.8303** | 0.8448 | 0.7964 | 0.4137 | 0.380 | 2.442 |
| **7** | **Răzvan Dincă Raț** | Rayo Vallecano | 734.6 | **0.8277** | 0.9109 | 0.6336 | 0.3092 | 0.145 | 1.593 |
| **8** | **Óscar de Marcos Arana** | Athletic Club | 2885.4 | **0.8232** | 0.8422 | 0.7786 | 0.1740 | 0.050 | 0.593 |
| **9** | **Cristiano Piccini** | Real Betis | 1418.2 | **0.8214** | 0.9084 | 0.6183 | 0.1981 | 0.112 | 0.825 |
| **10** | **Filipe Luís Kasmirski** | Atlético Madrid | 2884.7 | **0.8160** | 0.9618 | 0.4758 | 0.2512 | 0.065 | 0.905 |
| **11** | **Francisco Portillo Soler** | Real Betis | 968.4 | **0.8079** | 0.9796 | 0.4071 | 0.1924 | 0.117 | 1.487 |
| **12** | **Martín Montoya Torralbo** | Real Betis | 1166.0 | **0.8066** | 0.9669 | 0.4326 | 0.1659 | 0.075 | 0.309 |
| **13** | **Pablo Fornals Malla** | Málaga | 1292.9 | **0.8051** | 0.9517 | 0.4631 | 0.1287 | 0.043 | 0.975 |
| **14** | **José Alberto Cañas** | Espanyol | 690.4 | **0.8023** | 0.9008 | 0.5725 | 0.1366 | 0.020 | 0.391 |
| **15** | **Daniel Ceballos Fernández** | Real Betis | 2174.2 | **0.7977** | 0.9237 | 0.5038 | 0.2235 | 0.090 | 0.952 |

![Top La Liga Players by Hybrid Centrality](file:///d:/Project/XAI-sports-knowledge-discovery/results/figures/13_cross_league_laliga_top_players.svg)

---

## 6. Tổng Kết Đóng Góp Khoa Học & Tính Sẵn Sàng Công Bố

1. **Chứng minh Giả thuyết Tổng quát hóa Ngoài miền (Cross-Domain Generalization):**
   - Thực nghiệm trên 760 trận đấu đỉnh cao (380 EPL + 380 La Liga) xác nhận cả năng lực dự đoán (RQ1: 20/20 checkpoint) lẫn toàn bộ quy luật giải thích cục bộ (RQ2: Gate D17, Adebayo, 5-Perturbation qua 6 explainers × 5 checkpoints × 1.200 đồ thị) đều bảo toàn sang La Liga.
2. **Đánh giá Trung thực RQ3 Xuyên Giải Đấu:**
   - Khi đồng bộ đủ cả **6 explainers trên 11.400 đồ thị La Liga** và kiểm định Half A/B 190/190, kết quả tái khẳng định đúng thông điệp khoa học ở EPL: **`GNNExplainer` không mang lại $\Delta R^2_{xT}$ có ý nghĩa ngoài Betweenness** (`+0.0050` full, `+0.0077` OOS), trong khi các baseline trực tiếp (`PageRank`, `Progressive Passes/90`, `Final-Third Passes/90`) giữ mối liên hệ mạnh hơn với đe dọa tấn công.
3. **Mã nguồn, Dữ liệu và Tạo phẩm (Artifacts) Hoàn chỉnh:**
   - Script thực thi chuẩn hóa: `scripts/01_download_data.py`, `scripts/03_preprocess.py`, `scripts/04_build_graphs.py`, `scripts/14_evaluate_cross_league_laliga.py`, `scripts/15_plot_cross_league.py`, `scripts/16_evaluate_cross_league_all_seeds.py`.
   - Toàn bộ kết quả bảng biểu đồng bộ tại `results/cross_league/` và `results/cross_league/official_5seed/script14/`: `model_transfer_summary.csv`, `xai_transfer_metrics.csv`, `hybrid_centrality_by_explainer.csv`, `hybrid_centrality_gnn_explainer_metrics.csv`, `hybrid_centrality_metrics.csv`, `hybrid_centrality_baselines_comparison.csv`, `hybrid_centrality_top_players.csv`, `cross_league_manifest.json`.
   - Bộ hình ảnh trực quan: `results/figures/12_cross_league_performance_degradation.svg`, `results/figures/13_cross_league_laliga_top_players.svg`.
   - Unit tests độc lập: `tests/test_cross_league.py`, `tests/test_cross_league_all_seeds.py`, `tests/test_pipeline_audit.py`.

