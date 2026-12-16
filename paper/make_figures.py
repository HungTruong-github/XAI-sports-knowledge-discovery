"""Build every data figure of the manuscript directly from the committed result tables.

No number is typed by hand: each panel reads a CSV under ``results/`` and the
script fails loudly if a file or a column is missing. Run from the repository root:

    python paper/make_figures.py

Outputs (vector PDF + 300-dpi PNG) are written to ``paper/figures/``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Colour encodes the *family* of a method (three slots that stay separable under
# colour-vision deficiency); identity is always carried by a text label as well.
C_LEARNED = "#257de0"  # blue  : learned / model-dependent
C_HEUR = "#f47230"  # orange: model-free heuristic or tabular model
C_CTRL = "#7a7a7a"  # grey  : control / reference
INK = "#191919"
INK2 = "#666666"
GRID = "#e4e4e4"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 8.5,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)

EXPLAINER_LABEL = {
    "gnn_explainer": "GNNExplainer",
    "pg_explainer": "PGExplainer",
    "edge_gradient": "Edge-gradient",
    "progressive_pass": "Progressive-pass",
    "last_edge": "Last-edge",
    "random": "Random",
}
EXPLAINER_COLOR = {
    "gnn_explainer": C_LEARNED,
    "pg_explainer": C_LEARNED,
    "edge_gradient": C_LEARNED,
    "progressive_pass": C_HEUR,
    "last_edge": C_HEUR,
    "random": C_CTRL,
}


def read(rel: str) -> pd.DataFrame:
    path = RES / rel
    if not path.exists():
        raise FileNotFoundError(f"Required result table is missing: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote paper/figures/{name}.pdf|png")


def soften(ax: plt.Axes, axis: str = "x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)


# --------------------------------------------------------------------------- #
# Figure 2 — RQ1: predictive performance and the end-location shortcut
# --------------------------------------------------------------------------- #
def fig_rq1() -> None:
    ci = read("tables/official/model_metric_ci.csv")
    ci = ci[ci["metric"] == "auc_pr"].copy()
    names = {
        "Random Forest": ("Random Forest", C_HEUR),
        "ANN (MLP)": ("ANN (MLP)", C_HEUR),
        "MPNN (đề xuất)": ("MPNN", C_LEARNED),
        "GraphSAGE (baseline)": ("GraphSAGE", C_LEARNED),
        "GATv2 (baseline)": ("GATv2", C_LEARNED),
        "GCN (đề xuất)": ("GCN", C_LEARNED),
        "Logistic Regression": ("Logistic regression", C_HEUR),
    }
    ci = ci[ci["model"].isin(names)].sort_values("value")
    abl = read("tables/official/baseline_feature_ablation.csv")
    mpnn_ap = float(ci.loc[ci["model"] == "MPNN (đề xuất)", "value"].iloc[0])
    split = read("tables/official/graph_split_summary.csv")
    prevalence = float(split.loc[split["split"] == "test", "positive_rate"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.15]}
    )

    for i, (_, r) in enumerate(ci.iterrows()):
        label, col = names[r["model"]]
        ax1.plot(
            [r["ci95_low"], r["ci95_high"]],
            [i, i],
            color=col,
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
        )
        ax1.plot(
            r["value"],
            i,
            "o",
            color=col,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=4,
        )
        ax1.text(
            r["ci95_high"] + 0.012, i, f"{r['value']:.3f}", va="center", fontsize=7.5, color=INK
        )
    ax1.set_yticks(range(len(ci)))
    ax1.set_yticklabels([names[m][0] for m in ci["model"]])
    ax1.axvline(prevalence, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2)
    ax1.text(
        prevalence + 0.01, 3.5, f"prevalence\n{prevalence:.3f}", fontsize=7, color=INK2, va="center"
    )
    ax1.set_xlim(0.1, 0.74)
    ax1.set_ylim(-0.9, len(ci) - 0.5)
    ax1.set_xlabel("Test AUC-PR (5-seed mean, 95% match-clustered CI)")
    ax1.set_title("(a) Seven predictors, 57 held-out matches")
    soften(ax1, "x")
    ax1.plot([], [], "o", color=C_LEARNED, label="graph neural network")
    ax1.plot([], [], "o", color=C_HEUR, label="tabular model")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.1, 1.0), handletextpad=0.2, borderaxespad=0.1)

    sets = [
        ("A_full_10", "all 10\nfeatures"),
        ("D_only_final_xy", "end location\nonly"),
        ("B_no_final_xy", "no end\nlocation"),
        ("C_no_start_final_xy", "no start or\nend location"),
    ]
    models = [
        ("random_forest", "Random Forest", C_HEUR, "o"),
        ("ann", "ANN (MLP)", C_HEUR, "s"),
        ("logistic_regression", "Logistic regression", C_CTRL, "^"),
    ]
    offs = {"random_forest": -0.2, "ann": 0.0, "logistic_regression": 0.2}
    for key, label, col, mk in models:
        sub = abl[abl["model"] == key].set_index("feature_set")
        xs = [i + offs[key] for i in range(len(sets))]
        ys = [float(sub.loc[s, "auc_pr_mean"]) for s, _ in sets]
        es = [float(sub.loc[s, "auc_pr_std"]) for s, _ in sets]
        ax2.errorbar(
            xs,
            ys,
            yerr=es,
            fmt=mk,
            color=col,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            elinewidth=1.2,
            capsize=0,
            label=label,
            zorder=3,
        )
    ax2.axhline(mpnn_ap, color=C_LEARNED, linewidth=1.4, zorder=2)
    ax2.text(
        len(sets) - 0.5, mpnn_ap - 0.03, f"MPNN {mpnn_ap:.3f}", color=INK, fontsize=7.5, ha="right"
    )
    ax2.set_xticks(range(len(sets)))
    ax2.set_xticklabels([lab for _, lab in sets], fontsize=7.5)
    ax2.set_ylim(0.1, 0.7)
    ax2.set_xlim(-0.5, len(sets) - 0.45)
    ax2.set_ylabel("Test AUC-PR (mean ± SD, 5 seeds)")
    ax2.set_title("(b) Tabular feature ablation")
    soften(ax2, "y")
    ax2.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.1)

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_rq1_prediction")


# --------------------------------------------------------------------------- #
# Figure 3 — RQ2: fidelity gate and where explanation variance comes from
# --------------------------------------------------------------------------- #
def fig_rq2() -> None:
    gate = read("paper/xai_gate_d17_extended.csv")
    gate_idx = gate.set_index("explainer")
    gate = gate[gate["explainer"] != "random"].sort_values("gate_d17_delta_fid_diff")
    det = read("paper/xai_benchmark_and_determinism.csv").set_index(["section", "explainer"])
    rnd = read("paper/xai_parameter_randomization.csv").set_index("explainer")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.15, 1]}
    )

    for i, (_, r) in enumerate(gate.iterrows()):
        col = EXPLAINER_COLOR[r["explainer"]]
        collapsed = float(r["zero_mask_fraction"]) > 0.5
        ax1.plot(
            [r["gate_d17_ci_lo"], r["gate_d17_ci_hi"]],
            [i, i],
            color=col,
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
        )
        ax1.plot(
            r["gate_d17_delta_fid_diff"],
            i,
            "o",
            color="white" if collapsed else col,
            markersize=5.5,
            markeredgecolor=col if collapsed else "white",
            markeredgewidth=1.3 if collapsed else 0.8,
            zorder=4,
        )
        note = f"{r['gate_d17_delta_fid_diff']:+.3f}"
        if collapsed:
            note += f" ({100 * float(r['zero_mask_fraction']):.0f}% saturated)"
        ax1.text(r["gate_d17_ci_hi"] + 0.008, i, note, va="center", fontsize=7.5)
    ax1.axvline(0, color=INK2, linewidth=0.8, zorder=2)
    ax1.set_yticks(range(len(gate)))
    ax1.set_yticklabels([EXPLAINER_LABEL[e] for e in gate["explainer"]])
    ax1.set_xlim(-0.07, 0.5)
    ax1.set_ylim(-0.6, len(gate) - 0.4)
    ax1.set_xlabel("5-seed $\\Delta$Fidelity gain over Random (avg. 95% CI)")
    ax1.set_title("(a) Fidelity gate, 1,222 test graphs (5 seeds)")
    soften(ax1, "x")

    rows = [
        (
            "GNNExplainer\nsame model, new explainer seed",
            det.loc[("tier1_determinism", "gnn_explainer_unseeded"), "jaccard_topk_mean"],
            C_LEARNED,
        ),
        (
            "GNNExplainer\nnew model seed, same explainer seed",
            gate_idx.loc["gnn_explainer", "cross_seed_mask_jaccard"],
            C_LEARNED,
        ),
        (
            "GNNExplainer\nrandomised model, same explainer seed",
            rnd.loc["gnn_explainer", "mask_jaccard_topk"],
            C_LEARNED,
        ),
        (
            "Edge-gradient\nnew model seed",
            gate_idx.loc["edge_gradient", "cross_seed_mask_jaccard"],
            C_LEARNED,
        ),
        (
            "Edge-gradient\nrandomised model",
            rnd.loc["edge_gradient", "mask_jaccard_topk"],
            C_LEARNED,
        ),
    ]
    rows = rows[::-1]
    for i, (lab, val, col) in enumerate(rows):
        val = float(val)
        ax2.barh(i, val, height=0.5, color=col, zorder=3)
        ax2.text(val + 0.015, i, f"{val:.2f}", va="center", fontsize=7.5)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r[0] for r in rows], fontsize=7.3)
    ax2.set_xlim(0, 1.0)
    ax2.set_xlabel("Top-$k$ edge overlap (Jaccard)")
    ax2.set_title("(b) What changes an explanation?")
    soften(ax2, "x")

    fig.tight_layout(w_pad=3.0)
    save(fig, "fig3_rq2_fidelity_stability")


# --------------------------------------------------------------------------- #
# Figure 4 — RQ3: incremental validity and the spatial audit
# --------------------------------------------------------------------------- #
def fig_rq3() -> None:
    hyb = read("paper/hybrid_by_explainer_comparison.csv")
    spa = read("paper/xai_spatial_bias_audit.csv")
    spa = spa[spa["shrinkage_mode"] == "shrunk_m20"].set_index("explainer")

    order = [
        "Clean_progressive_pass",
        "Clean_last_edge",
        "Clean_gnn_explainer",
        "Clean_edge_gradient",
        "Clean_random",
        "Clean_pg_explainer",
        "Legacy_380OOF_pg_explainer",
    ]
    labels = {
        "Clean_progressive_pass": "Progressive-pass",
        "Clean_last_edge": "Last-edge",
        "Clean_gnn_explainer": "GNNExplainer",
        "Clean_edge_gradient": "Edge-gradient",
        "Clean_random": "Random",
        "Clean_pg_explainer": "PGExplainer",
        "Legacy_380OOF_pg_explainer": "PGExplainer, pre-audit\n(match leakage)",
    }
    hyb = hyb.set_index("variant").loc[order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.12, 1]}
    )

    n = len(order)
    for j, v in enumerate(order):
        y = n - 1 - j
        r = hyb.loc[v]
        lo, hi = ast.literal_eval(r["oos_delta_r2_ci95"])
        legacy = v.startswith("Legacy")
        col = C_CTRL if (v == "Clean_random" or legacy) else EXPLAINER_COLOR[r["explainer"]]
        ax1.plot(
            [lo, hi],
            [y, y],
            color=col,
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
            linestyle=(0, (1.2, 1.6)) if legacy else "-",
        )
        ax1.plot(
            r["oos_delta_r2"],
            y,
            "o",
            color="white" if legacy else col,
            markersize=5.5,
            markeredgecolor=col if legacy else "white",
            markeredgewidth=1.3 if legacy else 0.8,
            zorder=4,
        )
        ax1.text(0.148, y, f"{r['oos_delta_r2']:+.3f}", va="center", ha="left", fontsize=7.5)
    ax1.axvline(0, color=INK2, linewidth=0.8, zorder=2)
    ax1.axhline(0.5, color=GRID, linewidth=0.8)
    ax1.set_yticks(range(n))
    ax1.set_yticklabels([labels[v] for v in order][::-1], fontsize=7.6)
    ax1.set_xlim(-0.19, 0.19)
    ax1.set_ylim(-0.6, n - 0.4)
    ax1.set_xlabel(
        "Out-of-sample $\\Delta R^2$ for xT/90 over betweenness\n(fit on Set A, 95% bootstrap CI on Set B)"
    )
    ax1.set_title("(a) Does the explanation score add information?")
    soften(ax1, "x")

    expl = ["progressive_pass", "last_edge", "edge_gradient", "gnn_explainer"]
    for j, e in enumerate(expl):
        y = len(expl) - 1 - j
        raw = float(spa.loc[e, "raw_spearman_key_passes_per_90"])
        res = float(spa.loc[e, "residual_spearman_key_passes_per_90"])
        col = EXPLAINER_COLOR[e]
        ax2.plot([res, raw], [y, y], color=GRID, linewidth=2.2, zorder=2)
        ax2.plot(
            raw,
            y,
            "o",
            color=col,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=4,
        )
        ax2.plot(
            res,
            y,
            "o",
            color="white",
            markersize=6,
            markeredgecolor=col,
            markeredgewidth=1.3,
            zorder=4,
        )
        ax2.text(raw + 0.03, y, f"{raw:.2f}", va="center", fontsize=7.5)
        ax2.text(res - 0.03, y, f"{res:.2f}", va="center", ha="right", fontsize=7.5)
    ax2.axvline(0, color=INK2, linewidth=0.8, zorder=1)
    ax2.set_yticks(range(len(expl)))
    ax2.set_yticklabels([EXPLAINER_LABEL[e] for e in expl][::-1])
    ax2.set_xlim(-0.32, 0.72)
    ax2.set_ylim(-1.5, len(expl) - 0.35)
    ax2.set_xlabel("Spearman $\\rho$ of player score with key passes/90")
    ax2.set_title("(b) After removing mean pitch position")
    ax2.plot([], [], "o", color=INK2, markeredgecolor="white", label="raw score")
    ax2.plot(
        [],
        [],
        "o",
        color="white",
        markeredgecolor=INK2,
        markeredgewidth=1.3,
        label="position-residualised",
    )
    ax2.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.0, ncol=1)
    soften(ax2, "x")

    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_rq3_incremental_spatial")


# --------------------------------------------------------------------------- #
# Figure 5 — RQ2/RQ3: does aggregation over possessions cancel explanation noise?
# --------------------------------------------------------------------------- #
def fig_reliability() -> None:
    strat = read("paper/micro_macro_stratification.csv")
    strat = strat[strat["shrinkage_mode"] == "shrunk_m20"]
    bins = ["10-29", "30-50", "51-100", "101-200"]
    series = [
        ("last_edge", "o", "-"),
        ("progressive_pass", "s", "-"),
        ("edge_gradient", "^", "-"),
        ("gnn_explainer", "D", "-"),
    ]

    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for e, mk, ls in series:
        sub = strat[strat["explainer"] == e].set_index("n_poss_bin").loc[bins]
        ys = sub["split_half_spearman"].astype(float).tolist()
        col = EXPLAINER_COLOR[e]
        ax.plot(
            range(len(bins)),
            ys,
            ls,
            color=col,
            linewidth=1.6,
            marker=mk,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
    ends = {
        e: float(
            strat[(strat["explainer"] == e) & (strat["n_poss_bin"] == bins[-1])][
                "split_half_spearman"
            ].iloc[0]
        )
        for e, _, _ in series
    }
    for e, y in ends.items():
        ax.text(len(bins) - 1 + 0.1, y, f"{EXPLAINER_LABEL[e]} {y:.2f}", va="center", fontsize=7.6)
    counts = (
        strat[strat["explainer"] == "last_edge"]
        .set_index("n_poss_bin")
        .loc[bins, "n_split_half_pairs"]
        .astype(int)
        .tolist()
    )
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{b}\n(n = {c})" for b, c in zip(bins, counts)])
    ax.set_xlim(-0.25, len(bins) - 1 + 1.25)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Explained possessions per player in Set B (players with both halves)")
    ax.set_ylabel("Split-half Spearman $\\rho$\n(odd vs even matches)")
    soften(ax, "y")
    fig.tight_layout()
    save(fig, "fig5_split_half_reliability")


# --------------------------------------------------------------------------- #
# Figure 6 — RQ4: zero-shot transfer of the predictors
# --------------------------------------------------------------------------- #
def fig_transfer() -> None:
    tr = read("cross_league/official_5seed/model_transfer_summary.csv").set_index("model")
    order = ["mpnn", "graphsage", "gatv2", "gcn"]
    names = {"mpnn": "MPNN", "graphsage": "GraphSAGE", "gatv2": "GATv2", "gcn": "GCN"}

    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    for j, m in enumerate(order):
        y = len(order) - 1 - j
        r = tr.loc[m]
        ax.plot(
            [r["epl_test_auc_pr_ci_lo"], r["epl_test_auc_pr_ci_hi"]],
            [y + 0.14] * 2,
            color=C_CTRL,
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
        )
        ax.plot(
            r["epl_test_auc_pr_mean"],
            y + 0.14,
            "o",
            color=C_CTRL,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=4,
        )
        ax.plot(
            [r["laliga_auc_pr_ci_lo"], r["laliga_auc_pr_ci_hi"]],
            [y - 0.14] * 2,
            color=C_LEARNED,
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
        )
        ax.plot(
            r["laliga_auc_pr_mean"],
            y - 0.14,
            "s",
            color=C_LEARNED,
            markersize=5.2,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=4,
        )
        ax.text(
            0.668, y, f"$\\Delta$ = {r['delta_auc_pr']:+.3f}", va="center", fontsize=7.6, ha="left"
        )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[m] for m in order][::-1])
    ax.set_xlim(0.38, 0.75)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("AUC-PR (5-seed mean, 95% match-clustered CI)")
    ax.plot([], [], "o", color=C_CTRL, label="Premier League test (57 matches)")
    ax.plot([], [], "s", color=C_LEARNED, label="La Liga, zero-shot (380 matches)")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=2, handletextpad=0.2, columnspacing=1.2
    )
    soften(ax, "x")
    fig.tight_layout()
    save(fig, "fig6_cross_league")


# --------------------------------------------------------------------------- #
# Figure 1 — study design (schematic, no data)
# --------------------------------------------------------------------------- #
def fig_design() -> None:
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def box(x, y, w, h, title, body, edge=INK2):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.2,rounding_size=0.9",
                linewidth=0.9,
                edgecolor=edge,
                facecolor="#ffffff",
                zorder=2,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 1.7,
            title,
            ha="center",
            va="top",
            fontsize=6.0,
            fontweight="bold",
            zorder=3,
        )
        ax.text(
            x + w / 2,
            y + h - 5.6,
            body,
            ha="center",
            va="top",
            fontsize=5.1,
            color=INK,
            linespacing=1.45,
            zorder=3,
        )

    def arrow(x0, y0, x1, y1):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": INK2,
                "linewidth": 0.9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=1,
        )

    top, h, w, gap = 28.5, 18, 17.2, 3.3
    xs = [0.4 + i * (w + gap) for i in range(5)]
    box(
        xs[0],
        top,
        w,
        h,
        "Event data",
        "StatsBomb Open Data\nPremier League 2015/16\n380 matches\n(La Liga 2015/16 kept\nas external test)",
    )
    box(
        xs[1],
        top,
        w,
        h,
        "Possession graphs",
        "node = player (8 features)\nedge = pass (12 features)\ncut at the first shot\nlabel: shot / no shot",
    )
    box(
        xs[2],
        top,
        w,
        h,
        "Predictors (RQ1)",
        "MPNN, GraphSAGE,\nGATv2, GCN\nvs. Random Forest,\nANN, logistic regression",
        edge=C_LEARNED,
    )
    box(
        xs[3],
        top,
        w,
        h,
        "Edge explanations",
        "GNNExplainer\nPGExplainer\nedge-gradient\nlast-edge heuristic\nprogressive-pass heuristic\nrandom control",
        edge=C_LEARNED,
    )
    box(
        xs[4],
        top,
        w,
        h,
        "Graph audit (RQ2)",
        "fidelity gate\nseed and model stability\nparameter randomisation\ncomputational cost",
        edge=C_LEARNED,
    )
    for i in range(4):
        arrow(xs[i] + w + 0.35, top + h / 2, xs[i + 1] - 0.35, top + h / 2)

    bot, hb, wb = 1.5, 17, 24.5
    xb = [21.0, 21.0 + wb + 3.0, 21.0 + 2 * (wb + 3.0)]
    box(
        xb[0],
        bot,
        wb,
        hb,
        "Set A: fit and tune",
        "190 matches; 5-fold cross-fitted\nMPNN and explanations;\nshrinkage mean, mixing weight,\nxT grid, regression fit",
        edge=C_HEUR,
    )
    box(
        xb[1],
        bot,
        wb,
        hb,
        "Set B: evaluate",
        "190 matches; model and explainer\ntrained on Set A only;\nplayer score = shrunken mean\nedge importance; hybrid score",
        edge=C_HEUR,
    )
    box(
        xb[2],
        bot,
        100 - xb[2] - 0.4,
        hb,
        "Player-level audit (RQ3)",
        "out-of-sample added $R^{2}$\nranking stability across seeds\nsplit-half reliability\npitch-position residualisation",
        edge=C_HEUR,
    )
    arrow(xb[0] + wb + 0.35, bot + hb / 2, xb[1] - 0.35, bot + hb / 2)
    arrow(xb[1] + wb + 0.35, bot + hb / 2, xb[2] - 0.35, bot + hb / 2)
    arrow(xs[3] + w / 2, top - 0.4, xb[1] + wb / 2 + 2, bot + hb + 0.5)
    ax.text(
        xs[3] + w / 2 + 1.5,
        23.6,
        "aggregate edge masks\nto players",
        fontsize=5.5,
        color=INK2,
        ha="left",
        va="center",
    )
    ax.text(
        0.4,
        bot + hb - 1.5,
        "Match-disjoint\nA/B protocol",
        fontsize=6.0,
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.4,
        bot + hb - 7.6,
        "No Set B match is seen\nby any model, explainer\nor tuned constant.",
        fontsize=5.5,
        va="top",
        linespacing=1.4,
    )
    save(fig, "fig1_study_design")


if __name__ == "__main__":
    fig_design()
    fig_rq1()
    fig_rq2()
    fig_rq3()
    fig_reliability()
    fig_transfer()
