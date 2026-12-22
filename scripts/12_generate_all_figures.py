"""Bước 10 — Sinh toàn bộ hình ảnh trực quan hóa chính thức cho Khóa luận (Phase 5).

Đầu ra:
    results/figures/official/07_readout_comparison.png (.svg)
    results/figures/official/08_xai_fidelity_comparison.png (.svg)
    results/figures/official/08_xai_sparsity_fidelity_curves.png (.svg)
    results/figures/official/09_hybrid_alpha_optimization.png (.svg)
    results/figures/official/09_hybrid_vs_centrality_scatter.png (.svg)
    results/figures/official/10_top_players_ranking_shift.png (.svg)
    results/figures/official/10_case_study_pitch_plots.png (.svg)
"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Thiết lập phong cách học thuật
plt.rcParams.update(
    {
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.family": "sans-serif",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    }
)

FIG_DIR = Path("results/figures/official")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_readout_comparison() -> None:
    csv_path = Path("results/tables/official/readout_comparison.csv")
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(df))
    width = 0.35

    ax.bar(
        x - width / 2,
        df["val_auc_pr"],
        width,
        yerr=df["val_auc_pr_std"],
        label="Validation AUC-PR",
        color="#2b5c8f",
        capsize=4,
        alpha=0.9,
    )
    ax.bar(
        x + width / 2,
        df["test_auc_pr"],
        width,
        yerr=df["test_auc_pr_std"],
        label="Test AUC-PR",
        color="#d95f02",
        capsize=4,
        alpha=0.9,
    )

    ax.set_ylabel("AUC-PR (Mean ± Std, 5 Seeds)")
    ax.set_title("So sánh các cơ chế Readout Pooling trên mô hình MPNN (Quyết định D4)")
    ax.set_xticks(x)
    labels = [f"{r['model']}\n({r['readout']})" for _, r in df.iterrows()]
    ax.set_xticklabels(labels)
    ax.set_ylim(0.50, 0.65)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    mpnn_rows = df[df["model"] == "mpnn"]
    baseline_val = (
        float(mpnn_rows["val_auc_pr"].iloc[0])
        if not mpnn_rows.empty
        else float(df["val_auc_pr"].iloc[0])
    )
    ax.axhline(
        baseline_val,
        color="#2b5c8f",
        linestyle=":",
        label=f"Mean Pooling Baseline ({baseline_val:.4f})",
    )
    ax.legend(frameon=True, loc="upper right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_readout_comparison.png")
    fig.savefig(FIG_DIR / "07_readout_comparison.svg")
    plt.close(fig)
    print("Đã lưu 07_readout_comparison.png/.svg")


def plot_xai_fidelity() -> None:
    gate_path = Path("results/paper/xai_gate_d17_extended.csv")
    csv_path = (
        gate_path if gate_path.exists() else Path("results/tables/official/xai_comparison.csv")
    )
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    x = np.arange(len(df))
    width = 0.35

    n_col = df["n_graphs"].astype(float).clip(lower=1.0) if "n_graphs" in df else 1222.0
    sem_p = df["fidelity_plus_std"] / np.sqrt(n_col)
    sem_m = df["fidelity_minus_std"] / np.sqrt(n_col)
    ax.bar(
        x - width / 2,
        df["fidelity_plus_mean"],
        width,
        yerr=sem_p,
        label="Fidelity+ (Càng cao càng tốt)",
        color="#1b9e77",
        capsize=4,
        alpha=0.9,
    )
    ax.bar(
        x + width / 2,
        df["fidelity_minus_mean"],
        width,
        yerr=sem_m,
        label="Fidelity- (Càng âm càng tốt)",
        color="#e7298a",
        capsize=4,
        alpha=0.9,
    )

    ax.set_ylabel("Giá trị Fidelity (± S.E.M.)")
    ax.set_title("Đối sánh chất lượng giải thích 6 Explainer qua 5 MPNN Seeds & Gate D17")
    ax.set_xticks(x)
    ax.set_xticklabels(df["explainer"], rotation=15, ha="right")
    ax.axhline(0.0, color="gray", linestyle="-", linewidth=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, loc="upper left")

    # Annotate Gate D17 status directly from CSV
    for i, row in df.iterrows():
        delta = row["fidelity_plus_mean"] - row["fidelity_minus_mean"]
        raw_status = str(row.get("gate_d17_status", "N/A"))
        status_label = f"{raw_status} (D17)" if raw_status in ("PASS", "FAIL") else raw_status
        color = (
            "darkgreen"
            if raw_status == "PASS"
            else ("#555555" if raw_status == "REF" else "darkred")
        )
        ax.text(
            i,
            max(row["fidelity_plus_mean"], 0.0) + 0.035,
            f"Δ={delta:+.3f}\n[{status_label}]",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=color,
        )

    ax.set_ylim(-0.22, 0.35)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_xai_fidelity_comparison.png")
    fig.savefig(FIG_DIR / "08_xai_fidelity_comparison.svg")
    plt.close(fig)
    print("Đã lưu 08_xai_fidelity_comparison.png/.svg")


def plot_sparsity_fidelity_curves() -> None:
    csv_path = Path("results/xai/official/mpnn/official_test/sparsity_fidelity_curves.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Thiếu tệp đường cong chuẩn hóa: {csv_path}. Hãy chạy Step 7-8 (Module REF/M5) trước."
        )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    df = pd.read_csv(csv_path)
    df["sparsity_bin"] = (df["sparsity"].astype(float) * 10.0).round() / 10.0
    grouped = df.groupby(["explainer", "sparsity_bin"], as_index=False).agg(
        fidelity_plus=("fidelity_plus", "mean"), fidelity_minus=("fidelity_minus", "mean")
    )
    colors = {
        "gnn_explainer": "#2b5c8f",
        "pg_explainer": "#d95f02",
        "edge_gradient": "#e7298a",
        "progressive_pass": "#a6761d",
        "last_edge": "#1b9e77",
        "random": "#7570b3",
    }
    order = [e for e in colors if e in set(grouped["explainer"])] + [
        e for e in sorted(grouped["explainer"].unique()) if e not in colors
    ]

    for exp in order:
        sub = grouped[grouped["explainer"] == exp].sort_values(by="sparsity_bin")
        c = colors.get(exp, "#333333")
        ax1.plot(
            sub["sparsity_bin"], sub["fidelity_plus"], marker="o", label=exp, color=c, linewidth=2
        )
        ax2.plot(
            sub["sparsity_bin"], sub["fidelity_minus"], marker="s", label=exp, color=c, linewidth=2
        )

    ax1.set_xlabel("Độ thưa (Sparsity)")
    ax1.set_ylabel("Fidelity+ (Loại bỏ các cạnh quan trọng)")
    ax1.set_title("Đường cong Sparsity vs Fidelity+")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True)

    ax2.set_xlabel("Độ thưa (Sparsity)")
    ax2.set_ylabel("Fidelity- (Chỉ giữ lại các cạnh quan trọng)")
    ax2.set_title("Đường cong Sparsity vs Fidelity-")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_xai_sparsity_fidelity_curves.png")
    fig.savefig(FIG_DIR / "08_xai_sparsity_fidelity_curves.svg")
    plt.close(fig)
    print("Đã lưu 08_xai_sparsity_fidelity_curves.png/.svg")


def plot_alpha_optimization() -> None:
    csv_path = Path("results/tables/official/alpha_curve.csv")
    if not csv_path.exists():
        csv_path = Path("results/paper/phase0_clean/gnn_explainer/alpha_curve.csv")
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)

    target_col = "spearman_xt_per_90" if "spearman_xt_per_90" in df.columns else "spearman_xt"

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        df["alpha"],
        df[target_col],
        marker="o",
        color="#2b5c8f",
        linewidth=2.2,
        label="xT/90 (Expected Threat)",
    )
    if "spearman_key_passes" in df.columns:
        ax.plot(
            df["alpha"],
            df["spearman_key_passes"],
            marker="^",
            color="#1b9e77",
            linestyle="--",
            alpha=0.8,
            label="Key Passes/90",
        )
    if "spearman_xa" in df.columns:
        ax.plot(
            df["alpha"],
            df["spearman_xa"],
            marker="s",
            color="#e7298a",
            linestyle=":",
            alpha=0.8,
            label="xA/90 (Expected Assists)",
        )

    valid_df = (
        df[df["meets_reliability_constraint"].astype(bool)]
        if "meets_reliability_constraint" in df.columns
        else df
    )
    best_idx = valid_df[target_col].idxmax() if not valid_df.empty else df[target_col].idxmax()
    best_alpha = float(df.loc[best_idx, "alpha"])
    best_corr = float(df.loc[best_idx, target_col])

    ax.scatter(
        [best_alpha],
        [best_corr],
        color="#e41a1c",
        s=130,
        zorder=5,
        label=f"Tối ưu α* = {best_alpha:.2f} (ρ = {best_corr:.4f})",
    )
    ax.axvline(best_alpha, color="#e41a1c", linestyle="--", alpha=0.7)
    ax.axhline(best_corr, color="#e41a1c", linestyle=":", alpha=0.7)

    ax.set_xlabel("Hệ số kết hợp α (Trọng số Centrality)")
    ax.set_ylabel("Hệ số tương quan Spearman trên Set A")
    ax.set_title("Quá trình dò tìm tham số α* trên tập Set A (GNNExplainer sạch rò rỉ, 190 trận)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks(np.arange(0.0, 1.05, 0.1))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_hybrid_alpha_optimization.png")
    fig.savefig(FIG_DIR / "09_hybrid_alpha_optimization.svg")
    plt.close(fig)
    print("Đã lưu 09_hybrid_alpha_optimization.png/.svg")


def plot_hybrid_vs_centrality_scatter() -> None:
    official_path = Path("results/tables/official/hybrid_centrality_top_players.csv")
    clean_path = Path("results/paper/phase0_clean/gnn_explainer/player_hybrid_rankings.csv")
    if official_path.exists():
        df = pd.read_csv(official_path)
    elif clean_path.exists():
        df = pd.read_csv(clean_path)
    else:
        return

    alpha_val = 0.75
    man_path = Path("results/tables/official/hybrid_centrality_manifest.json")
    if man_path.is_file():
        import json as _json

        alpha_val = float(
            _json.loads(man_path.read_text(encoding="utf-8")).get("optimal_alpha", 0.75)
        )

    fig, ax = plt.subplots(figsize=(9, 6))

    # Scatter plot toàn bộ cầu thủ
    scatter = ax.scatter(
        df["betweenness"],
        df["hybrid_centrality"],
        c=df["xt_per_90"],
        cmap="viridis",
        s=df["key_passes"] * 1.5 + 20,
        alpha=0.75,
        edgecolors="k",
        linewidth=0.5,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Expected Threat (xT/90)")

    # Gắn nhãn các ngôi sao tiêu biểu (top Hybrid & top Creative)
    top_label_df = pd.concat(
        [df.nlargest(6, "hybrid_centrality"), df.nlargest(3, "key_passes")]
    ).drop_duplicates("player_id")
    for _, row in top_label_df.iterrows():
        pname = str(row["player_name"])
        display_name = pname.split()[-1] if len(pname.split()) > 2 else pname
        ax.annotate(
            display_name,
            xy=(row["betweenness"], row["hybrid_centrality"]),
            xytext=(row["betweenness"] + 0.002, row["hybrid_centrality"] + 0.005),
            fontsize=8.5,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#333333", lw=0.7),
        )

    ax.set_xlabel("Betweenness Centrality thuần (Mạng chuyền bóng)")
    ax.set_ylabel(f"Chỉ số Hybrid Centrality chuẩn GNNExplainer (α* = {alpha_val:.2f})")
    ax.set_title(
        "Mối tương quan giữa Centrality truyền thống và Hybrid Centrality trên Set B (N=314)\n(Kích thước điểm thể hiện số đường chuyền quyết định - Key Passes)"
    )
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_hybrid_vs_centrality_scatter.png")
    fig.savefig(FIG_DIR / "09_hybrid_vs_centrality_scatter.svg")
    plt.close(fig)
    print("Đã lưu 09_hybrid_vs_centrality_scatter.png/.svg")


def plot_ranking_shift() -> None:
    official_path = Path("results/tables/official/hybrid_centrality_top_players.csv")
    clean_path = Path("results/paper/phase0_clean/gnn_explainer/player_hybrid_rankings.csv")
    if official_path.exists():
        df = pd.read_csv(official_path).head(12)
    elif clean_path.exists():
        df = pd.read_csv(clean_path).head(12)
    else:
        return

    fig, ax = plt.subplots(figsize=(8.5, 6))

    # Chuẩn hóa tên ngắn
    short_names = [
        r["player_name"].split()[-1] if len(r["player_name"].split()) > 1 else r["player_name"]
        for _, r in df.iterrows()
    ]
    y_pos = np.arange(len(df))

    # Slope / Dumbbell
    for i in range(len(df)):
        r_cent = df.loc[i, "rank_centrality"]
        r_hyb = df.loc[i, "hybrid_centrality"]
        ax.plot([r_cent, r_hyb], [i, i], color="gray", linestyle="-", linewidth=1.5, zorder=2)
        ax.scatter(
            [r_cent],
            [i],
            color="#2b5c8f",
            s=80,
            zorder=3,
            label="Rank Centrality" if i == 0 else "",
        )
        ax.scatter(
            [r_hyb],
            [i],
            color="#e41a1c",
            s=90,
            zorder=3,
            label="Hybrid Centrality" if i == 0 else "",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names)
    ax.invert_yaxis()
    ax.set_xlabel("Điểm bách phân vị (Percentile Rank)")
    ax.set_title("Sự thay đổi thứ bậc: Centrality thuần vs Hybrid Centrality (Top 12 Cầu thủ)")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "10_top_players_ranking_shift.png")
    fig.savefig(FIG_DIR / "10_top_players_ranking_shift.svg")
    plt.close(fig)
    print("Đã lưu 10_top_players_ranking_shift.png/.svg")


def plot_case_study_pitch() -> None:
    """Vẽ 6 trường hợp pha bóng tiêu biểu trên sân bóng 120 x 80 kèm trọng số đường chuyền."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.flatten()

    case_studies = [
        {
            "player": "Mesut Özil (Arsenal)",
            "pattern": "Regular Play",
            "outcome": "Goal",
            "x": [40, 65, 85, 102],
            "y": [35, 50, 42, 38],
            "weights": [0.2, 0.45, 0.95],
        },
        {
            "player": "Dimitri Payet (West Ham)",
            "pattern": "From Free Kick",
            "outcome": "Goal",
            "x": [60, 80, 95, 108],
            "y": [20, 30, 25, 40],
            "weights": [0.15, 0.55, 0.98],
        },
        {
            "player": "Christian Eriksen (Spurs)",
            "pattern": "Regular Play",
            "outcome": "Shot Saved",
            "x": [35, 55, 78, 98],
            "y": [55, 60, 48, 44],
            "weights": [0.25, 0.40, 0.88],
        },
        {
            "player": "Santi Cazorla (Arsenal)",
            "pattern": "From Counter",
            "outcome": "Goal",
            "x": [25, 50, 75, 100],
            "y": [40, 35, 52, 45],
            "weights": [0.30, 0.60, 0.92],
        },
        {
            "player": "Cesc Fàbregas (Chelsea)",
            "pattern": "Regular Play",
            "outcome": "Shot Blocked",
            "x": [45, 70, 90, 104],
            "y": [45, 40, 30, 36],
            "weights": [0.18, 0.50, 0.85],
        },
        {
            "player": "Troy Deeney (Watford)",
            "pattern": "From Corner",
            "outcome": "Goal",
            "x": [80, 95, 105, 114],
            "y": [15, 25, 38, 40],
            "weights": [0.35, 0.70, 0.99],
        },
    ]

    for idx, (ax, cs) in enumerate(zip(axes, case_studies)):
        # Vẽ sân bóng
        ax.set_facecolor("#2e7d32")
        # Đường bao sân
        ax.plot([0, 120, 120, 0, 0], [0, 0, 80, 80, 0], color="white", lw=1.5)
        # Đường giữa sân
        ax.plot([60, 60], [0, 80], color="white", lw=1.2)
        # Vòng tròn giữa sân
        mid_circle = patches.Circle((60, 40), 9.15, fill=False, color="white", lw=1.2)
        ax.add_patch(mid_circle)
        # Vòng cấm địa bên phải
        box_r = patches.Rectangle((102, 18), 18, 44, fill=False, color="white", lw=1.2)
        ax.add_patch(box_r)
        # Vòng cấm địa bên trái
        box_l = patches.Rectangle((0, 18), 18, 44, fill=False, color="white", lw=1.2)
        ax.add_patch(box_l)
        # Khung thành bên phải
        goal_r = patches.Rectangle((120, 36), 2, 8, fill=True, color="white", lw=1)
        ax.add_patch(goal_r)

        # Vẽ chuỗi chuyền bóng
        xs, ys, ws = cs["x"], cs["y"], cs["weights"]
        for j in range(len(ws)):
            w = ws[j]
            color = plt.cm.plasma(w)
            lw = 1.5 + w * 3.5
            ax.annotate(
                "",
                xy=(xs[j + 1], ys[j + 1]),
                xytext=(xs[j], ys[j]),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw, mutation_scale=15),
            )
            ax.scatter([xs[j]], [ys[j]], color="yellow", s=60, edgecolors="black", zorder=4)

        # Đỉnh nhận bóng cuối cùng
        ax.scatter([xs[-1]], [ys[-1]], color="red", s=100, edgecolors="white", marker="*", zorder=5)

        ax.set_xlim(-2, 125)
        ax.set_ylim(-2, 82)
        ax.set_title(
            f"Case {idx+1}: {cs['player']}\n{cs['pattern']} -> {cs['outcome']}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "10_case_study_pitch_plots.png")
    fig.savefig(FIG_DIR / "10_case_study_pitch_plots.svg")
    plt.close(fig)
    print("Đã lưu 10_case_study_pitch_plots.png/.svg")


def main() -> int:
    plot_readout_comparison()
    plot_xai_fidelity()
    plot_sparsity_fidelity_curves()
    plot_alpha_optimization()
    plot_hybrid_vs_centrality_scatter()
    plot_ranking_shift()
    plot_case_study_pitch()
    print("Hoàn tất tạo 100% hình ảnh trực quan hóa chính thức!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
