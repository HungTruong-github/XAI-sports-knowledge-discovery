# BÁO CÁO TÁI LẬP GIAI ĐOẠN 4: CROSS-FITTING SET A/B VÀ ĐÁNH GIÁ CHỈ SỐ HYBRID CENTRALITY (BƯỚC 9)

**Dự án:** XAI Football — Graph Neural Networks & Explainable AI on Passing Networks  
**Nhánh:** `paper-test`  
**Cấu hình chuẩn:** `configs/hybrid_centrality.yaml` (`source_explainer: "gnn_explainer"`, `alpha: 0.75`, `pagerank: true`)  
**Mục tiêu:** Đánh giá công bằng và sạch rò rỉ chỉ số Hybrid Centrality theo giao thức A/B tách biệt ở cấp trận đấu (`190 / 190` trận, Quyết định D12–D17), đồng bộ toàn bộ 6 explainer với cổng chất lượng Gate D17 động, kiểm định 50 lần chia đôi ngẫu nhiên, team-cluster bootstrap CI, đa độ đo centrality, đối chứng Simple Hybrid và phân tích độ nhạy đa chiều nhằm giải quyết RQ3.

---

## 1. Cơ sở lý thuyết và Giao thức Sạch Rò rỉ Set A / Set B

### 1.1. Công thức kết hợp (D14)
$$\text{HybridCentrality}(v) = \alpha \cdot \text{Rank}(\text{Centrality}_v) + (1 - \alpha) \cdot \text{Rank}(\text{XAIImportance}_v)$$
Trong đó:
- $\text{Centrality}_v$: **Betweenness Centrality** trên mạng chuyền bóng có hướng theo từng đội/từng trận (chỉ tính cầu thủ thi đấu $\ge 30$ phút/trận), gộp cả nửa mùa giải có trọng số theo số phút thi đấu (Quyết định D13). Bổ sung đối sánh với **PageRank**, **Eigenvector**, **Closeness**, **In-Degree**, **Out-Degree** và **Simple Hybrid** (Betweenness + Progressive/Final-Third Passes/90).
- $\text{XAIImportance}_v$: Điểm trung bình edge importance trên các cạnh liên thuộc trong pha bóng, áp dụng co rút Empirical Bayes $m = 20.0$ và lọc tối thiểu $n_v \ge 30$ pha bóng (Quyết định D12).
- **Khóa tham số chống rò rỉ (D15):** Toàn bộ quá trình huấn luyện mô hình 5-fold nội bộ (`set_a_crossfit_5fold.json`), `full_set_a`, huấn luyện `PGExplainer`, ước lượng lưới $xT$ ($16 \times 12$), đóng băng trung bình toàn cục ($\mu_{\text{global}} = 0.450609$ cho `gnn_explainer`), tối ưu hóa $\alpha^*$ và khớp hồi quy OLS chỉ thực hiện trên **Set A (190 trận)**. Giá trị các đại lượng này được giữ nguyên khi đánh giá mù out-of-sample trên **Set B (190 trận, `match_overlap = 0`)**. Lọc $\ge 90$ phút và loại thủ môn luôn được thực hiện *trước khi* tính Percentile Rank (D14).

### 1.2. Kiến trúc đồng bộ nguồn XAI và Cổng Gate D17 động (D17)
- Nguồn chính thức duy nhất của Bước 9 được đồng bộ thống nhất tại `configs/hybrid_centrality.yaml`, `scripts/11_run_hybrid_experiment.py`, `results/tables/official/` và `results/paper/phase0_clean/gnn_explainer/` đều là **`gnn_explainer`** (đạt **Gate D17 PASS 5/5 MPNN seeds**, `Delta Fidelity diff = +0.1468`, `zero_mask_fraction = 0.0`).
- Các artifacts cũ lỗi thời mang tính rò rỉ 380-match (`results/hybrid/`, `results/xai/hybrid/`, `results/xai/crossfit/`, `models/crossfit/`) đã được loại bỏ khỏi repository; chỉ duy trì một dòng tham chiếu lịch sử có chú thích `Legacy_380OOF_pg_explainer` trong bảng đối sánh kiểm toán `results/paper/phase0_hybrid_explainer_comparison.csv` và `hybrid_by_explainer_comparison.csv` để phục vụ bản thảo bài báo.
- `scripts/11_run_hybrid_experiment.py` đọc động trạng thái Gate D17 từ `results/paper/xai_gate_d17_extended.csv` và gắn tầng kiểm định tường minh cho từng explainer: `VALIDATED` (`gnn_explainer`, `edge_gradient`, `last_edge`), `VALIDATED_D17_DEGENERATE_COLLAPSED` (`pg_explainer`), `EXPLORATORY_FAILED_D17` (`progressive_pass`), `REFERENCE_BASELINE` (`random`).

---

## 2. Tối ưu hóa $\alpha^*$ và Kiểm định Độ ổn định 50 lần Chia đôi trên Set A (D16)

Nguồn dữ liệu: `results/tables/official/alpha_curve.csv` và `results/tables/official/hybrid_centrality_manifest.json`

Với `gnn_explainer` trên **Set A (190 trận, 318 cầu thủ đủ điều kiện)**:
- Quét $\alpha \in [0.00, 1.00]$ với bước nhảy `0.05` theo hàm mục tiêu Spearman $\rho(xT/90)$ kèm ràng buộc split-half reliability $\ge 0.70 \times r_{\max}$ cho kết quả tối ưu **$\alpha^* = 0.75$**.
- **Kiểm định 50 lần chia đôi cân bằng ngẫu nhiên (Repeated Balanced Split-Half):** `alpha* = 0.75` được chọn trong **50/50 lần thử (`mode_freq = 1.0`, `alpha_star_std = 0.0`)**, chứng minh tham số $\alpha^*$ không phụ thuộc vào cách chia luân phiên cố định theo ID trận đấu. Độ tương quan chia đôi trung bình tại $\alpha = 0.75$ đạt `0.6168 ± 0.0317`.

---

## 3. Kết quả Đánh giá Độc lập Out-of-Sample trên Set B (190 trận, 314 cầu thủ)

Nguồn dữ liệu: `results/tables/official/hybrid_centrality_comparison.csv` và `hybrid_centrality_manifest.json` (`overlap = 285/314 = 90.76%` cầu thủ từng xuất hiện ở Set A)

| Chỉ số tham chiếu | Hybrid Centrality ($\alpha^* = 0.75$, `GNNExplainer`) | Betweenness thuần | Điểm XAI thuần | Chênh lệch vs Betweenness | $p$-value (Hybrid) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$xT/90$** (Expected Threat) | **0.5166** | 0.5288 | -0.0569 | -0.0122 | $p < 0.0001$ |
| **$xA/90$** (Expected Assists) | **0.0389** | -0.0537 | **0.3280** | +0.0926 | $p = 0.4919$ |
| **$Key Passes/90$** | **0.1504** | 0.0380 | **0.3728** | **+0.1125** | $p = 0.0076$ |
| **$Assists/90$** | **0.0910** | 0.0307 | **0.2073** | +0.0604 | $p = 0.1074$ |

### 3.1. Đối sánh Toàn bộ 6 Explainer (Sạch Rò rỉ Set A/B) & Kết quả Hồi quy OLS Out-of-Sample ($\Delta R^2_{\text{OOS}}$)

Nguồn dữ liệu: `results/paper/hybrid_by_explainer_comparison.csv` và `results/paper/leakage_audit_report.json` (`GATE 0 STATUS: PASS`, `5.700 / 5.700` đồ thị khớp SHA trên cả 6 explainer)

| Phương pháp XAI | Tầng D17 (5 seeds MPNN) | $\alpha^*$ (Set A) | $\rho_{\text{HC}}(xT/90)$ | $\rho_{\text{HC}}(KP/90)$ | $\Delta R^2_{\text{OOS}}$ ($xT/90$) | 95% Player Bootstrap CI | Ý nghĩa thống kê |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gnn_explainer` (Chính thức)** | **PASS (`VALIDATED`)** | 0.75 | 0.5166 | 0.1504 | **+0.0083** | `[-0.0417, +0.0438]` | Không (`team cluster CI: [-0.0550, +0.0503]`) |
| `pg_explainer` | PASS *(suy biến 100% Set B)* | 0.70 | 0.4145 | -0.0286 | **-0.1227** | `[-0.1732, -0.0790]` | Không (suy biến) |
| `edge_gradient` | PASS (`VALIDATED`) | 0.75 | 0.5216 | 0.1976 | **+0.0018** | `[-0.0392, +0.0374]` | Không |
| `progressive_pass` | **FAIL (`EXPLORATORY`)** | 0.65 | 0.5809 | 0.3134 | **+0.0822** | `[+0.0383, +0.1255]` | Có (heuristic) |
| `last_edge` | PASS (`VALIDATED`) | 0.70 | 0.5707 | 0.2820 | **+0.0487** | `[+0.0088, +0.0890]` | Có (heuristic) |
| `random` | `REF` | 1.00 | 0.5288 | 0.0380 | **-0.0002** | `[-0.0006, +0.0003]` | Không |
| *Đối chứng lịch sử (Rò rỉ 380-OOF)* | *Historical PGExplainer* | *0.70* | *0.5804* | *0.2885* | *+0.0786* | *`[+0.0144, +0.1268]`* | *Loại do rò rỉ cross-fit* |

> **Phát hiện khoa học cốt lõi:** Sau khi bịt kín hoàn toàn rò rỉ dữ liệu giữa Set A và Set B, **cả 3 explainer dựa trên mô hình học sâu** (`GNNExplainer`, `Edge-Gradient`, `PGExplainer`) đều **không tạo ra giá trị gia tăng $\Delta R^2_{\text{OOS}}$ có ý nghĩa thống kê** cho $xT/90$ ngoài mẫu (với cả 95% player bootstrap CI và team-cluster bootstrap CI trên 20 đội đều chứa 0). Trái lại, hai quy tắc heuristic thuần túy (`Progressive-Pass`, `Last-Edge`) đạt mức tăng đáng kể, cho thấy điểm XAI cấp cầu thủ chủ yếu phản ánh cấu trúc vị trí và đường chuyền cuối thay vì tín hiệu học sâu độc lập mới.

### 3.2. Đối sánh với Đa độ đo Centrality và Simple Hybrid Baselines

Nguồn dữ liệu: `results/tables/official/hybrid_centrality_baselines_comparison.csv` và `hybrid_centrality_manifest.json`

| Mô hình / Baseline so sánh | $\rho(xT/90)$ | $\rho(xA/90)$ | $\rho(KP/90)$ | $\rho(Assists/90)$ |
| :--- | :---: | :---: | :---: | :---: |
| Pure Centrality (`Betweenness`, $\alpha = 1.0$) | 0.5288 | -0.0537 | 0.0380 | 0.0307 |
| **Hybrid Centrality (`GNNExplainer`, $\alpha^* = 0.75$)** | **0.5166** | **0.0389** | **0.1504** | **0.0910** |
| Hybrid Control (`No Last Edge`, $\alpha = 0.75$) | 0.4972 | -0.0788 | 0.0259 | -0.0059 |
| Pure Centrality (**PageRank**) | **0.6452** | **0.4222** | **0.5472** | **0.3103** |
| Pure Centrality (**Eigenvector**) | 0.6386 | 0.3864 | 0.4995 | 0.2678 |
| Pure Centrality (**Closeness**) | 0.5852 | 0.2940 | 0.3371 | 0.2831 |
| Pure Centrality (**Degree In / Out**) | 0.6679 / 0.6441 | 0.3041 / -0.0620 | 0.3806 / 0.0157 | 0.2872 / 0.0569 |
| Tactical Count (**Progressive Passes/90**) | **0.8239** | 0.1030 | 0.1887 | 0.1506 |
| Tactical Count (**Final-Third Passes/90**) | **0.7788** | **0.6147** | **0.6930** | **0.4607** |
| **Simple Hybrid (`Betweenness + ProgressivePasses/90`, $\alpha=0.00$)** | **0.8239** | 0.1030 | 0.1887 | 0.1506 |
| **Simple Hybrid (`Betweenness + FinalThirdPasses/90`, $\alpha=0.30$)** | **0.8474** | **0.4965** | **0.5986** | **0.3943** |

Hồi quy OLS ngoài mẫu cho **Simple Hybrid (`Betweenness + ProgressivePasses/90`)** đạt $R^2_{\text{full}} = 0.5972$ ($\Delta R^2_{\text{OOS}} = \mathbf{+0.3517}$, 95% team-cluster CI $[0.2873, 0.4464]$), vượt xa hoàn toàn Hybrid dựa trên GNN XAI.

---

## 4. Phân tích Độ nhạy Đa chiều & Phân tầng theo Vị trí (Position Stratification)

### 4.1. Độ nhạy 2D ($\alpha \times m$), Thời lượng thi đấu & Top 10 Cầu thủ Set B (`gnn_explainer`)
- **Theo ngưỡng phút (`ranking_sensitivity_by_minutes.csv`):**
  - $\ge 90$ phút ($N = 314$): $\rho(xT/90) = 0.5166$, Top 5: *Francesc Fàbregas i Soler, Yann Gérard M'Vila, Ross Barkley, N'Golo Kanté, Jordan Brian Henderson*.
  - $\ge 450$ phút ($N = 289$): $\rho(xT/90) = 0.5316$, Top 5 không đổi.
  - $\ge 900$ phút ($N = 167$): $\rho(xT/90) = 0.5798$, $\rho(KP/90) = 0.2835$, Top 5: *Fàbregas, M'Vila, Barkley, Kanté, Mesut Özil*.
- **Độ nhạy lưới 2D ($\alpha \in \{0.3, 0.5, 0.7, 0.75, 0.9\} \times m \in \{0, 10, 20, 40\}$, `sensitivity_2d_alpha_m.csv`):** Giá trị $m \in [10, 40]$ ổn định hoàn toàn (chênh lệch $\rho(xT/90) < 0.005$ tại $\alpha = 0.75$: `0.5148` tại $m=0$, `0.5166` tại $m=20$, `0.5191` tại $m=40$).
- **Phân tầng theo vị trí (`position_stratification.csv`):**
  - **Hậu vệ (`DF`, $n = 131$):** `hc_xt90 = 0.5623` vs `cent_xt90 = 0.5614` (`+0.0008`), `hc_kp90 = 0.3565`.
  - **Tiền vệ (`MF`, $n = 106$):** `hc_xt90 = 0.4704` vs `cent_xt90 = 0.4491` (`+0.0213`), `hc_kp90 = 0.2499`.
  - **Tiền đạo (`FW`, $n = 77$):** `hc_xt90 = 0.3214` vs `cent_xt90 = 0.4879` (`-0.1665`), do điểm XAI thô ưu tiên các pha gần vòng cấm (`mean_rank_xai = 0.7032`) còn Betweenness thiên về tiền vệ giữa sân (`mean_rank_centrality = 0.6157`).

---

## 5. Lệnh tái lập Bước 9

> **Ghi chú tái lập trên clone mới:** Toàn bộ 12 tệp điểm XAI đầu vào (`results/xai/paper_clean/<explainer>/set_{a,b}/player_importance_set_{a,b}.parquet`, tổng ~`6,8 MB`) đã được lưu trực tiếp trong repository để reviewer có đầy đủ đầu vào XAI cấp cầu thủ; khi chạy lại từ đầu `11_run_hybrid_experiment.py`, cần sinh trước `data/interim/official/events.parquet` và `data/raw/2/27/` từ Bước 1–2 (`01_download_data.py`, `03_preprocess.py`).

```bash
# Chạy toàn bộ 6 explainers trên cùng bối cảnh Set A / Set B và đồng bộ bản chuẩn gnn_explainer sang official/
python scripts/11_run_hybrid_experiment.py --explainers pg_explainer edge_gradient progressive_pass last_edge random gnn_explainer

# Kiểm toán chống rò rỉ Set A/B và tổng hợp bảng đối sánh đa explainer
python scripts/audit_phase0_leakage.py

# Sinh lại toàn bộ biểu đồ chính thức
python scripts/12_generate_all_figures.py
```
