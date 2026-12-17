"""Generate every numeric LaTeX table of the manuscript from the committed result files.

The manuscript never contains a hand-typed results table: ``main.tex`` only
``\\input``s the fragments written here, so tables cannot drift from the artefacts
under ``results/``. Run from the repository root:

    python paper/make_tables.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

EXPL = {
    "gnn_explainer": "GNNExplainer",
    "pg_explainer": "PGExplainer",
    "edge_gradient": "Edge-gradient",
    "progressive_pass": "Progressive-pass",
    "last_edge": "Last-edge",
    "random": "Random",
}
EXPL_KIND = {
    "gnn_explainer": "learned",
    "pg_explainer": "learned",
    "edge_gradient": "gradient",
    "progressive_pass": "heuristic",
    "last_edge": "heuristic",
    "random": "control",
}


def read(rel: str) -> pd.DataFrame:
    path = RES / rel
    if not path.exists():
        raise FileNotFoundError(f"Required result table is missing: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def num(x: float, d: int = 3, sign: bool = False) -> str:
    """Format a number for LaTeX math mode with a typographic minus sign."""
    x = float(x)
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if float(s) == 0.0 and s.startswith(("-", "+")) and not sign:
        s = s[1:]
    return f"${s}$"


def ci(lo: float, hi: float, d: int = 3) -> str:
    return f"$[{float(lo):.{d}f},\\,{float(hi):.{d}f}]$"


def thousands(x: float) -> str:
    return f"{int(round(float(x))):,}".replace(",", "{,}")


def pct(x: float, d: int = 1) -> str:
    return f"{100 * float(x):.{d}f}\\%"


def write(name: str, lines: list[str]) -> None:
    with open(OUT / f"{name}.tex", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote paper/tables/{name}.tex")


# --------------------------------------------------------------------------- #
def tab_data() -> None:
    cols = {}
    for key, folder in [("epl", "official"), ("lal", "cross_league_laliga")]:
        pipe = read(f"tables/{folder}/data_pipeline_summary.csv").iloc[0]
        build = read(f"tables/{folder}/graph_build_report.csv").iloc[0]
        clean = read(f"tables/{folder}/cleaning_report.csv").iloc[0]
        cols[key] = (pipe, build, clean)

    def row(label: str, fn) -> str:
        return f"{label} & {fn(*cols['epl'])} & {fn(*cols['lal'])} \\\\"

    lines = [
        "\\begin{tabular}{lrr}",
        "\\toprule",
        " & Premier League 2015/16 & La Liga 2015/16 \\\\",
        " & (development) & (external test) \\\\",
        "\\midrule",
        row("Matches", lambda p, b, c: thousands(p["n_matches"])),
        row("Events", lambda p, b, c: thousands(p["n_events"])),
        row("Possessions in the raw feed", lambda p, b, c: thousands(c["possessions_input"])),
        row(
            "Possessions with $\\geq 2$ completed passes",
            lambda p, b, c: thousands(c["possessions_output"]),
        ),
        row(
            "\\quad of which contain a shot",
            lambda p, b, c: f"{thousands(p['shot_positive_count'])} ({pct(p['shot_positive_rate'], 2)})",
        ),
        row("Completed passes", lambda p, b, c: thousands(p["n_successful_passes"])),
        row(
            "Passes removed by truncation at the first shot",
            lambda p, b, c: thousands(b["passes_removed_by_truncation"]),
        ),
        row("Possession graphs", lambda p, b, c: thousands(b["graphs_output"])),
        row(
            "\\quad positive graphs (shot)",
            lambda p, b, c: f"{thousands(b['positive_graphs'])} ({pct(b['positive_rate'], 2)})",
        ),
        row(
            "Nodes / edges in total",
            lambda p, b, c: f"{thousands(b['nodes_total'])} / {thousands(b['edges_total'])}",
        ),
        row(
            "Players / teams",
            lambda p, b, c: f"{thousands(p['n_unique_players'])} / {thousands(p['n_unique_teams'])}",
        ),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    write("tab_data", lines)

    sp = read("tables/official/graph_split_summary.csv")
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Partition & Matches & Graphs & Positive graphs & Positive rate \\\\",
        "\\midrule",
    ]
    for _, r in sp.iterrows():
        lines.append(
            f"{str(r['split']).capitalize()} & {thousands(r['n_matches'])} & {thousands(r['n_graphs'])} & "
            f"{thousands(r['n_positive'])} & {pct(r['positive_rate'], 2)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_split", lines)


# --------------------------------------------------------------------------- #
def tab_models() -> None:
    mc = read("tables/official/model_comparison.csv").set_index("model")
    cis = read("tables/official/model_metric_ci.csv")
    sig = read("tables/official/significance_tests.csv")
    order = [
        ("Random Forest", "Random Forest", "10 path features"),
        ("ANN (MLP)", "ANN (MLP)", "10 path features"),
        ("Logistic Regression", "Logistic regression", "10 path features"),
        ("MPNN (đề xuất)", "MPNN", "nodes + edges + 12 edge attributes"),
        ("GraphSAGE (baseline)", "GraphSAGE", "nodes + edges"),
        ("GATv2 (baseline)", "GATv2", "nodes + edges"),
        ("GCN (đề xuất)", "GCN", "nodes + edges"),
    ]
    ref = "MPNN (đề xuất)"

    def vs_mpnn(model: str, metric: str) -> tuple[str, str]:
        if model == ref:
            return "---", "---"
        s = sig[sig["metric"] == metric]
        a = s[(s["model_a"] == ref) & (s["model_b"] == model)]
        if len(a):
            r = a.iloc[0]
            d, lo, hi = r["diff_a_minus_b"], r["ci95_low"], r["ci95_high"]
        else:
            r = s[(s["model_a"] == model) & (s["model_b"] == ref)].iloc[0]
            d, lo, hi = -r["diff_a_minus_b"], -r["ci95_high"], -r["ci95_low"]
        p = float(r["p_value_holm"])
        p_txt = "$<0.01$" if p < 0.01 else f"${p:.3f}$"
        return f"{num(d, 3, sign=True)} {ci(lo, hi)}", p_txt

    lines = [
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Model & Input & AUC-PR & 95\\% CI & AUC-ROC & Brier & MPNN $-$ model, AUC-PR & $p_{\\mathrm{Holm}}$ \\\\",
        "\\midrule",
    ]
    for i, (key, label, inp) in enumerate(order):
        if i == 3:
            lines.append("\\midrule")
        r = mc.loc[key]
        c = cis[(cis["model"] == key) & (cis["metric"] == "auc_pr")].iloc[0]
        d_txt, p_txt = vs_mpnn(key, "auc_pr")
        lines.append(
            f"{label} & {inp} & ${r['auc_pr']:.3f} \\pm {r['auc_pr_std']:.3f}$ & {ci(c['ci95_low'], c['ci95_high'])} & "
            f"${r['auc_roc']:.3f} \\pm {r['auc_roc_std']:.3f}$ & ${r['brier_score']:.3f} \\pm {r['brier_score_std']:.3f}$ & "
            f"{d_txt} & {p_txt} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_models", lines)


# --------------------------------------------------------------------------- #
def tab_ablation() -> None:
    ab = read("tables/official/baseline_feature_ablation.csv")
    pi = read("tables/official/rf_permutation_importance.csv")
    sets = [
        ("A_full_10", "All ten features"),
        ("D_only_final_xy", "End location only (\\texttt{final\\_x}, \\texttt{final\\_y})"),
        ("B_no_final_xy", "Without end location"),
        ("C_no_start_final_xy", "Without start and end location"),
    ]
    models = [
        ("random_forest", "Random Forest"),
        ("ann", "ANN (MLP)"),
        ("logistic_regression", "Logistic regression"),
    ]
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Feature set & \\# features & " + " & ".join(m for _, m in models) + " \\\\",
        "\\midrule",
    ]
    for key, label in sets:
        sub = ab[ab["feature_set"] == key].set_index("model")
        cells = [
            f"${sub.loc[m, 'auc_pr_mean']:.3f} \\pm {sub.loc[m, 'auc_pr_std']:.3f}$"
            for m, _ in models
        ]
        lines.append(f"{label} & {int(sub['n_features'].iloc[0])} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_ablation", lines)

    lines = [
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Feature & AUC-PR drop when permuted & Gini importance \\\\",
        "\\midrule",
    ]
    for _, r in pi.iterrows():
        feat = str(r["feature"]).replace("_", "\\_")
        lines.append(
            f"\\texttt{{{feat}}} & ${r['auc_pr_drop_mean']:.3f} \\pm {r['auc_pr_drop_std']:.3f}$ & ${r['gini_importance']:.3f}$ \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_permutation", lines)

    rd = read("tables/official/readout_comparison.csv")
    names = {
        "mean": "Mean (selected)",
        "max": "Max",
        "attention": "Attention",
        "mean_lastedge": "Mean $\\Vert$ last-receiver",
    }
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Readout & Validation AUC-PR & Test AUC-PR & Test AUC-ROC & Test Brier \\\\",
        "\\midrule",
    ]
    for _, r in rd.iterrows():
        lines.append(
            f"{names[r['readout']]} & ${r['val_auc_pr']:.3f} \\pm {r['val_auc_pr_std']:.3f}$ & "
            f"${r['test_auc_pr']:.3f} \\pm {r['test_auc_pr_std']:.3f}$ & ${r['test_auc_roc']:.3f} \\pm {r['test_auc_roc_std']:.3f}$ & "
            f"${r['test_brier']:.3f} \\pm {r['test_brier_std']:.3f}$ \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_readout", lines)


def tab_calibration() -> None:
    cal = read("tables/official/calibration_comparison.csv").set_index("model")
    order = [
        ("random_forest", "Random Forest", "balanced"),
        ("logistic_regression", "Logistic regression", "balanced"),
        ("ann_sklearn_official", "ANN (sklearn official)", "unweighted"),
        ("ann_pytorch_matched_unweighted", "ANN (PyTorch matched)", "unweighted"),
        ("ann_pytorch_matched_weighted", "ANN (PyTorch matched)", "weighted BCE"),
        ("mpnn", "MPNN (mean, official)", "weighted BCE"),
        ("graphsage", "GraphSAGE (official)", "weighted BCE"),
        ("gatv2", "GATv2 (official)", "weighted BCE"),
        ("gcn", "GCN (official)", "weighted BCE"),
        ("mpnn_max", "MPNN max readout", "weighted BCE"),
        ("mpnn_attn", "MPNN attention readout", "weighted BCE"),
        ("mpnn_lastedge", "MPNN last-receiver", "weighted BCE"),
    ]
    lines = [
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Model & Weighting & AUC-PR & Brier (raw) & ECE (raw) & Brier (Platt) & ECE (Platt) \\\\",
        "\\midrule",
    ]
    for i, (key, label, wt) in enumerate(order):
        if i in (5, 9):
            lines.append("\\midrule")
        r = cal.loc[key]
        lines.append(
            f"{label} & {wt} & ${r['auc_pr_mean']:.3f}$ & "
            f"${r['brier_raw_mean']:.3f} \\pm {r['brier_raw_std']:.3f}$ & ${r['ece_raw_mean']:.3f}$ & "
            f"${r['brier_platt_mean']:.3f} \\pm {r['brier_platt_std']:.3f}$ & ${r['ece_platt_mean']:.3f}$ \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_calibration", lines)


# --------------------------------------------------------------------------- #
def tab_gate() -> None:
    g = read("paper/xai_gate_d17_extended.csv").set_index("explainer")

    lines = [
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Explainer & Type & Fid$^{+}$ & Fid$^{-}$ & $\\Delta$Fid & Gain over Random & 95\\% CI & Saturated & Noise \\\\",
        " & & (5 seeds) & (5 seeds) & (5 seeds) & (5-seed mean) & (avg.\\ cluster) & masks & Jaccard \\\\",
        "\\midrule",
    ]
    for e in [
        "last_edge",
        "edge_gradient",
        "pg_explainer",
        "gnn_explainer",
        "progressive_pass",
        "random",
    ]:
        r = g.loc[e]
        stab = "---" if pd.isna(r["stability_mean"]) else f"${r['stability_mean']:.2f}$"
        gain = "reference" if e == "random" else num(r["gate_d17_delta_fid_diff"], 3, sign=True)
        cint = "---" if e == "random" else ci(r["gate_d17_ci_lo"], r["gate_d17_ci_hi"])
        lines.append(
            f"{EXPL[e]} & {EXPL_KIND[e]} & {num(r['fidelity_plus_mean'])} & {num(r['fidelity_minus_mean'])} & "
            f"{num(r['delta_fidelity_mean'])} & {gain} & {cint} & {pct(r['zero_mask_fraction'], 0)} & {stab} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_gate", lines)


# --------------------------------------------------------------------------- #
def tab_robustness() -> None:
    p = read("paper/xai_perturbation_reliability.csv")
    s5 = p[p["scope"].str.startswith("5seed_")].set_index(["explainer", "perturbation_mode"])
    sr = p[p["scope"].str.startswith("ref_seed")].set_index(["explainer", "perturbation_mode"])
    modes = [
        ("node_gaussian_noise", "Node noise"),
        ("pass_coord_perturbation", "Coord noise"),
        ("edge_attr_gaussian_noise", "Edge noise"),
        ("edge_removal", "Edge drop"),
        ("structure_rewiring", "Rewiring"),
    ]
    order = [
        ("gnn_explainer", "GNNExplainer (5 seeds)"),
        ("pg_explainer", "PGExplainer$^{\\dagger}$ (5 seeds)"),
        ("edge_gradient", "Edge-gradient (5 seeds)"),
        ("progressive_pass", "Progressive-pass (ref)"),
        ("last_edge", "Last-edge (ref)"),
    ]
    lines = [
        "\\begin{tabular}{l" + "c" * len(modes) + "}",
        "\\toprule",
        "Explainer & " + " & ".join(lbl for _, lbl in modes) + " \\\\",
        "\\midrule",
    ]
    for expl, label in order:
        src = s5 if expl in ("gnn_explainer", "pg_explainer", "edge_gradient") else sr
        cells = []
        for mode, _ in modes:
            r = src.loc[(expl, mode)]
            cells.append(f"${r['cosine_sim_mean']:.2f}$ / ${r['jaccard_topk_mean']:.2f}$")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_robustness", lines)


# --------------------------------------------------------------------------- #
def tab_stability() -> None:
    d = read("paper/xai_benchmark_and_determinism.csv").set_index(["section", "explainer"])
    g = read("paper/xai_gate_d17_extended.csv").set_index("explainer")
    rnd = read("paper/xai_parameter_randomization.csv").set_index("explainer")

    def trio(sec: str, key: str) -> str:
        if (sec, key) not in d.index:
            return "---"
        r = d.loc[(sec, key)]
        return f"${r['cosine_sim_mean']:.2f}$ / ${r['jaccard_topk_mean']:.2f}$ / ${r['spearman_mean']:.2f}$"

    def mtrio(key: str) -> str:
        if key not in g.index:
            return "---"
        r = g.loc[key]
        return f"${r['cross_seed_mask_cosine']:.2f}$ / ${r['cross_seed_mask_jaccard']:.2f}$ / ${r['cross_seed_mask_spearman']:.2f}$"

    def rtrio(key: str) -> str:
        if key not in rnd.index:
            return "---"
        r = rnd.loc[key]
        return f"${r['mask_cosine_sim']:.2f}$ / ${r['mask_jaccard_topk']:.2f}$ / ${r['mask_spearman_sim']:.2f}$"

    rows = [
        (
            "GNNExplainer",
            trio("tier1_determinism", "gnn_explainer_unseeded"),
            mtrio("gnn_explainer"),
            rtrio("gnn_explainer"),
            "gnn_explainer",
        ),
        (
            "PGExplainer$^{\\dagger}$",
            trio("tier2_train_seed", "pg_explainer"),
            mtrio("pg_explainer"),
            rtrio("pg_explainer"),
            "pg_explainer",
        ),
        (
            "Edge-gradient",
            "deterministic",
            mtrio("edge_gradient"),
            rtrio("edge_gradient"),
            "edge_gradient",
        ),
        ("Progressive-pass", "deterministic", "model-free", "model-free", "progressive_pass"),
        ("Last-edge", "deterministic", "model-free", "model-free", "last_edge"),
    ]
    lines = [
        "\\begin{tabular}{lcccrr}",
        "\\toprule",
        " & \\multicolumn{3}{c}{Mask similarity: cosine / top-$k$ Jaccard / Spearman} & \\multicolumn{2}{c}{Cost (one CPU thread)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
        "Explainer & New explainer seed & New model seed & Randomised model & ms per graph & 11{,}400 graphs \\\\",
        "\\midrule",
    ]
    for label, a, b, c, key in rows:
        r = d.loc[("benchmark", key)]
        total = float(r["extrap_11400_sec"])
        extra = ""
        if key == "pg_explainer":
            total += float(d.loc[("benchmark", "pg_explainer_train_500"), "train_time_sec"])
            extra = "$^{\\ddagger}$"
        lines.append(
            f"{label} & {a} & {b} & {c} & ${float(r['mean_ms_per_graph']):.1f}$ & ${total / 60:.1f}$ min{extra} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_stability", lines)


# --------------------------------------------------------------------------- #
def tab_hybrid() -> None:
    h = read("paper/hybrid_by_explainer_comparison.csv").set_index("variant")
    base = read("paper/phase0_clean/gnn_explainer/hybrid_centrality_baselines_comparison.csv").iloc[
        0
    ]
    r2_base = float(h["oos_r2_base"].iloc[0])

    lines = [
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Spearman $\\rho$ of the hybrid score with} & Pure score & \\multicolumn{3}{c}{Out-of-sample regression of xT/90} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){7-9}",
        "Explanation source & $\\alpha^{*}$ & xT/90 & KP/90 & xA/90 & $\\rho$ with KP/90 & $R^{2}$ & $\\Delta R^{2}$ & 95\\% CI \\\\",
        "\\midrule",
        f"None (betweenness only) & --- & {num(base['xt_per_90'])} & {num(base['key_passes_per_90'])} & {num(base['xA_per_90'])} & --- & {num(r2_base)} & --- & --- \\\\",
        "\\midrule",
    ]
    order = [
        "Clean_progressive_pass",
        "Clean_last_edge",
        "Clean_gnn_explainer",
        "Clean_edge_gradient",
        "Clean_pg_explainer",
        "Clean_random",
    ]
    for v in order:
        r = h.loc[v]
        lo, hi = ast.literal_eval(r["oos_delta_r2_ci95"])
        name = EXPL[r["explainer"]]
        if r["explainer"] == "pg_explainer":
            name += "$^{\\dagger}$"
        d = 4 if r["explainer"] == "random" else 3
        lines.append(
            f"{name} & ${float(r['optimal_alpha_set_a']):.2f}$ & {num(r['hc_spearman_xt90'])} & {num(r['hc_spearman_kp90'])} & "
            f"{num(r['hc_spearman_xa90'])} & {num(r['pure_xai_spearman_kp90'])} & {num(r['oos_r2_full'])} & "
            f"{num(r['oos_delta_r2'], d, sign=True)} & {ci(lo, hi, d)} \\\\"
        )
    r = h.loc["Legacy_380OOF_pg_explainer"]
    lo, hi = ast.literal_eval(r["oos_delta_r2_ci95"])
    lines += [
        "\\midrule",
        "\\multicolumn{9}{l}{\\emph{Before the leakage audit (explanations cross-fitted over all 380 matches)}} \\\\",
        f"PGExplainer & ${float(r['optimal_alpha_set_a']):.2f}$ & {num(r['hc_spearman_xt90'])} & {num(r['hc_spearman_kp90'])} & "
        f"{num(r['hc_spearman_xa90'])} & {num(r['pure_xai_spearman_kp90'])} & {num(r['oos_r2_full'])} & "
        f"{num(r['oos_delta_r2'], 3, sign=True)} & {ci(lo, hi)} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    write("tab_hybrid", lines)


# --------------------------------------------------------------------------- #
def tab_spatial() -> None:
    s = read("paper/xai_spatial_bias_audit.csv")
    s = s[s["shrinkage_mode"] == "shrunk_m20"].set_index("explainer")
    st = read("paper/micro_macro_stratification.csv")
    st = st[
        (st["shrinkage_mode"] == "shrunk_m20") & (st["n_poss_bin"] == ">100_combined")
    ].set_index("explainer")

    def pair(r: pd.Series, tgt: str) -> str:
        return f"{num(r[f'raw_spearman_{tgt}'], 2)} $\\rightarrow$ {num(r[f'residual_spearman_{tgt}'], 2)}"

    lines = [
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Score vs.\\ mean $x$} & \\multicolumn{3}{c}{$\\rho$ with reference: raw $\\rightarrow$ position-residualised} & \\multicolumn{2}{c}{Split-half ($>100$ poss.)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}",
        "Explanation source & $\\rho$ & $R^{2}$ & KP/90 & xA/90 & xT/90 & $\\rho$ & S--B \\\\",
        "\\midrule",
    ]
    for e in ["progressive_pass", "last_edge", "edge_gradient", "gnn_explainer"]:
        r = s.loc[e]
        t = st.loc[e]
        lines.append(
            f"{EXPL[e]} & {num(r['spearman_xai_vs_spatial'], 2)} & {num(r['r2_explained_by_spatial'], 2)} & "
            f"{pair(r, 'key_passes_per_90')} & {pair(r, 'xA_per_90')} & {pair(r, 'xt_per_90')} & "
            f"{num(t['split_half_spearman'], 2)} & {num(t['spearman_brown_rel'], 2)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_spatial", lines)

    full = read("paper/micro_macro_stratification.csv")
    full = full[full["shrinkage_mode"] == "shrunk_m20"]
    bins = ["10-29", "30-50", "51-100", "101-200", ">200"]
    heads = ["10--29", "30--50", "51--100", "101--200", "$>200$"]
    ref = full[full["explainer"] == "last_edge"].set_index("n_poss_bin")
    lines = [
        "\\begin{tabular}{l" + "c" * len(bins) + "}",
        "\\toprule",
        "Explained possessions per player & " + " & ".join(heads) + " \\\\",
        "Players with both halves & "
        + " & ".join(str(int(ref.loc[b, "n_split_half_pairs"])) for b in bins)
        + " \\\\",
        "\\midrule",
    ]
    for e in ["last_edge", "progressive_pass", "edge_gradient", "gnn_explainer"]:
        sub = full[full["explainer"] == e].set_index("n_poss_bin")
        lines.append(
            f"{EXPL[e]} & "
            + " & ".join(num(sub.loc[b, "split_half_spearman"], 2) for b in bins)
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_stratification", lines)


# --------------------------------------------------------------------------- #
def tab_tier4() -> None:
    t = read("paper/player_level_ranking_stability.csv")
    t = t[t["explainer"] == "gnn_explainer"].set_index("score_variant")
    names = [
        ("Pure_XAI_unshrunk_m0", "Explanation score, no shrinkage"),
        ("Pure_XAI_shrunk_m20", "Explanation score, $m=20$"),
        ("HC_alpha070_m20", "Hybrid score, $\\alpha=0.70$, $m=20$"),
    ]
    lines = [
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Player score & Spearman $\\rho$ & Kendall $\\tau$ & ICC(2,1) & RBO$_{0.9}$ & Top-10 & Top-20 & Top-50 \\\\",
        "\\midrule",
    ]
    for key, label in names:
        r = t.loc[key]
        lines.append(
            f"{label} & ${r['spearman_rho_mean']:.3f}$ & ${r['kendall_tau_mean']:.3f}$ & ${r['icc_2_1']:.3f}$ & "
            f"${r['rbo_p0.9_mean']:.2f}$ & ${r['top_10_overlap_mean']:.2f}$ & ${r['top_20_overlap_mean']:.2f}$ & ${r['top_50_overlap_mean']:.2f}$ \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_tier4", lines)


# --------------------------------------------------------------------------- #
def tab_transfer() -> None:
    t = read("cross_league/official_5seed/model_transfer_summary.csv").set_index("model")
    names = {"mpnn": "MPNN", "graphsage": "GraphSAGE", "gatv2": "GATv2", "gcn": "GCN"}
    lines = [
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{AUC-PR} & \\multicolumn{2}{c}{AUC-ROC} & Brier \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}",
        "Model & Premier League test & La Liga & $\\Delta$ [95\\% CI] & La Liga & $\\Delta$ [95\\% CI] & $\\Delta$ [95\\% CI] \\\\",
        "\\midrule",
    ]
    for m in ["mpnn", "graphsage", "gatv2", "gcn"]:
        r = t.loc[m]
        lines.append(
            f"{names[m]} & {num(r['epl_test_auc_pr_mean'])} & {num(r['laliga_auc_pr_mean'])} {ci(r['laliga_auc_pr_ci_lo'], r['laliga_auc_pr_ci_hi'])} & "
            f"{num(r['delta_auc_pr'], 3, sign=True)} {ci(r['delta_auc_pr_ci_lo'], r['delta_auc_pr_ci_hi'])} & "
            f"{num(r['laliga_auc_roc_mean'])} & {num(r['delta_auc_roc'], 3, sign=True)} {ci(r['delta_auc_roc_ci_lo'], r['delta_auc_roc_ci_hi'])} & "
            f"{num(r['delta_brier_score'], 3, sign=True)} {ci(r['delta_brier_score_ci_lo'], r['delta_brier_score_ci_hi'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_transfer", lines)


# --------------------------------------------------------------------------- #
def tab_transfer_xai() -> None:
    x = read("cross_league/official_5seed/script14/xai_transfer_metrics.csv").set_index("explainer")
    adb = read("cross_league/official_5seed/script14/xai_transfer_adebayo.csv").set_index(
        "explainer"
    )
    lines = [
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Explainer & Type & Fid$^{+}$ & Fid$^{-}$ & $\\Delta$Fid & Gain over Random & 95\\% CI & Saturated & Randomised \\\\",
        " & & (5 seeds) & (5 seeds) & (5 seeds) & (5-seed mean) & (avg.\\ cluster) & masks & Jaccard \\\\",
        "\\midrule",
    ]
    for e in [
        "last_edge",
        "edge_gradient",
        "pg_explainer",
        "gnn_explainer",
        "progressive_pass",
        "random",
    ]:
        r = x.loc[e]
        gain = (
            "reference" if e == "random" else num(float(r["gate_d17_delta_fid_diff"]), 3, sign=True)
        )
        if e == "random":
            cint = "---"
            rj = "---"
        else:
            lo, hi = ast.literal_eval(str(r["gate_d17_ci_95"]))
            cint = ci(lo, hi)
            rj = "---" if e not in adb.index else f"${float(adb.loc[e, 'mask_jaccard_topk']):.2f}$"
        lines.append(
            f"{EXPL[e]} & {EXPL_KIND[e]} & {num(r['fidelity_plus_mean'])} & {num(r['fidelity_minus_mean'])} & "
            f"{num(r['delta_fidelity_mean'])} & {gain} & {cint} & {pct(r['zero_mask_fraction'], 0)} & {rj} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_transfer_xai", lines)


# --------------------------------------------------------------------------- #
def tab_alpha_top5() -> None:
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Set A, at $\\alpha^{*}$ unless stated} \\\\",
        "\\cmidrule(lr){3-5}",
        "Explanation source & $\\alpha^{*}$ & $\\rho$ with xT/90 & Split-half $\\rho$ & Split-half $\\rho$ at $\\alpha=0$ \\\\",
        "\\midrule",
    ]
    top_lines = [
        "\\begin{tabular}{lp{0.74\\linewidth}}",
        "\\toprule",
        "Explanation source & Five highest-ranked players in Set B ($\\geq 90$ minutes) \\\\",
        "\\midrule",
    ]
    for e in [
        "progressive_pass",
        "last_edge",
        "gnn_explainer",
        "edge_gradient",
        "pg_explainer",
        "random",
    ]:
        curve = read(f"paper/phase0_clean/{e}/alpha_curve.csv")
        man = json.loads(
            (RES / f"paper/phase0_clean/{e}/hybrid_centrality_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        a = float(man["optimal_alpha"])
        at = curve[(curve["alpha"] - a).abs() < 1e-9].iloc[0]
        a0 = curve[curve["alpha"].abs() < 1e-9].iloc[0]
        label = EXPL[e] + ("$^{\\dagger}$" if e == "pg_explainer" else "")
        lines.append(
            f"{label} & ${a:.2f}$ & {num(at['spearman_xt_per_90'])} & {num(at['split_half_reliability'])} & {num(a0['split_half_reliability'])} \\\\"
        )
        sens = read(f"paper/phase0_clean/{e}/ranking_sensitivity_by_minutes.csv")
        names = str(sens[sens["min_minutes"] == 90]["top_5_hybrid_players"].iloc[0]).replace(
            "''", "'"
        )
        top_lines.append(f"{label} & {names} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    top_lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_alpha", lines)
    write("tab_top5", top_lines)


# --------------------------------------------------------------------------- #
def tab_graph_ablation() -> None:
    ab = read("tables/official/graph_ablation_comparison.csv").set_index("variant")
    sig = read("tables/official/graph_ablation_significance.csv")
    sig_pr = sig[sig["metric"] == "auc_pr"]
    labels = [
        ("mpnn_full", "Full MPNN (12 edge features, reference)"),
        ("mpnn_coalesce_weighted", "Coalesced parallel edges (13 features)"),
        ("mpnn_shuffled_edges", "Shuffled edge connectivity"),
        ("mpnn_no_edge_attr", "Zeroed edge attributes"),
        ("mpnn_no_message_passing", "No message passing (node MLP)"),
        ("gatv2_with_edge_attr", "GATv2 with 12 edge features"),
    ]
    lines = [
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Variant & AUC-PR & AUC-ROC & Brier & $\\Delta$ vs.\\ full & 95\\% CI & Holm $p$ \\\\",
        "\\midrule",
    ]
    for key, label in labels:
        r = ab.loc[key]
        pr_cell = f"${r['auc_pr_mean']:.3f} \\pm {r['auc_pr_std']:.3f}$"
        roc_cell = f"${r['auc_roc_mean']:.3f} \\pm {r['auc_roc_std']:.3f}$"
        brier_cell = f"${r['brier_score_mean']:.3f} \\pm {r['brier_score_std']:.3f}$"
        if key == "mpnn_full":
            diff_cell, ci_cell, p_cell = "reference", "---", "---"
        else:
            row = sig_pr[(sig_pr["model_a"] == "mpnn_full") & (sig_pr["model_b"] == key)].iloc[0]
            delta = -float(row["diff_a_minus_b"])
            lo = -float(row["ci95_high"])
            hi = -float(row["ci95_low"])
            diff_cell = num(delta, 3, sign=True)
            ci_cell = ci(lo, hi)
            p_cell = f"${float(row['p_value_holm']):.3f}$"
        lines.append(
            f"{label} & {pr_cell} & {roc_cell} & {brier_cell} & {diff_cell} & {ci_cell} & {p_cell} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_graph_ablation", lines)

    sens = read("tables/official/graph_sensitivity_comparison.csv").set_index("variant")
    sens_labels = [
        ("mpnn_full", "Reference (dominant role, $\\ge 2$ passes, all patterns)", "Yes"),
        ("starting_roles", "Starting line-up role ($0.96\\%$ nodes changed)", "Yes"),
        ("min_edges_ge_3", "Possessions with $\\ge 3$ passes", "Yes"),
        ("min_edges_ge_4", "Possessions with $\\ge 4$ passes (D17 subset)", "Yes"),
        ("open_play_only", "Regular open play only", "Yes"),
        ("mpnn_full_slice_ge3", "Reference MPNN evaluated on $\\ge 3$ passes", "No"),
        ("mpnn_full_slice_ge4", "Reference MPNN evaluated on $\\ge 4$ passes", "No"),
        ("mpnn_full_slice_open_play", "Reference MPNN evaluated on regular open play", "No"),
    ]
    slines = [
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Construction choice & Retrained & Test graphs & AUC-PR & AUC-ROC & Brier \\\\",
        "\\midrule",
    ]
    for idx, (key, label, retrained) in enumerate(sens_labels):
        if idx == 5:
            slines.append("\\midrule")
        r = sens.loc[key]
        slines.append(
            f"{label} & {retrained} & ${int(r['n_test_graphs']):,}$ & "
            f"${r['auc_pr_mean']:.3f} \\pm {r['auc_pr_std']:.3f}$ & "
            f"${r['auc_roc_mean']:.3f} \\pm {r['auc_roc_std']:.3f}$ & "
            f"${r['brier_score_mean']:.3f} \\pm {r['brier_score_std']:.3f}$ \\\\"
        )
    slines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_graph_sensitivity", slines)


# --------------------------------------------------------------------------- #
def tab_hybrid_extended() -> None:
    base = read("tables/official/hybrid_centrality_baselines_comparison.csv")
    base_labels = {
        "Pure Centrality (Betweenness, alpha=1.0)": "Pure Betweenness ($\\alpha = 1.0$)",
        "Pure XAI (Full, alpha=0.0)": "Pure GNNExplainer ($\\alpha = 0.0$)",
        "Pure XAI Control (No Last Edge, alpha=0.0)": "Pure GNNExplainer (no last edge)",
        "Hybrid Centrality (Full, alpha=0.75)": "Hybrid Betweenness + GNNExplainer ($\\alpha = 0.75$)",
        "Hybrid Control (No Last Edge, alpha=0.75)": "Hybrid (no last edge, $\\alpha = 0.75$)",
        "Hybrid Centrality (Equal-weight, alpha=0.50)": "Hybrid Betweenness + GNNExplainer ($\\alpha = 0.50$)",
        "Pure Centrality (PageRank)": "Pure PageRank",
        "Pure Centrality (Eigenvector)": "Pure Eigenvector",
        "Pure Centrality (Closeness)": "Pure Closeness",
        "Pure Centrality (Degree Out)": "Pure Out-Degree",
        "Pure Centrality (Degree In)": "Pure In-Degree",
        "Tactical Count (Progressive Passes/90)": "Progressive Passes / 90",
        "Tactical Count (Final-Third Passes/90)": "Final-Third Passes / 90",
        "Simple Hybrid (Betweenness + ProgressivePasses/90, alpha=0.00)": "Simple Hybrid: Betweenness + Prog.\\ Passes ($\\alpha = 0.00$)",
        "Simple Hybrid (Betweenness + FinalThirdPasses/90, alpha=0.30)": "Simple Hybrid: Betweenness + Final-3rd Passes ($\\alpha = 0.30$)",
    }
    blines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Indicator (Set B, $N = 314$) & $\\rho$ xT/90 & $\\rho$ xA/90 & $\\rho$ KP/90 & $\\rho$ Assists/90 \\\\",
        "\\midrule",
    ]
    for _, r in base.iterrows():
        label = base_labels.get(str(r["variant"]), str(r["variant"]))
        blines.append(
            f"{label} & {num(r['xt_per_90'])} & {num(r['xA_per_90'])} & "
            f"{num(r['key_passes_per_90'])} & {num(r['assists_per_90'])} \\\\"
        )
    blines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_hybrid_baselines", blines)

    pos = read("tables/official/position_stratification.csv")
    plines = [
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Position & $N$ & Mean $r(B)$ & Mean $r(X)$ & $\\rho_{\\mathrm{HC}}$ xT/90 & $\\rho_{B}$ xT/90 & $\\Delta\\rho$ xT/90 & $\\rho_{\\mathrm{HC}}$ KP/90 \\\\",
        "\\midrule",
    ]
    for _, r in pos.iterrows():
        plines.append(
            f"{r['position_group']} & {int(r['n_players'])} & {num(r['mean_rank_centrality'])} & "
            f"{num(r['mean_rank_xai'])} & {num(r['hc_spearman_xt90'])} & {num(r['cent_spearman_xt90'])} & "
            f"{num(r['gain_xt90'], 3, sign=True)} & {num(r['hc_spearman_kp90'])} \\\\"
        )
    plines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_position_strat", plines)

    sens2d = read("tables/official/sensitivity_2d_alpha_m.csv")
    slines = [
        "\\begin{tabular}{cccccc}",
        "\\toprule",
        "$\\alpha$ & $m$ & $\\rho$ xT/90 & $\\Delta\\rho$ vs.\\ Betweenness & $\\rho$ xA/90 & $\\rho$ KP/90 \\\\",
        "\\midrule",
    ]
    for _, r in sens2d.iterrows():
        slines.append(
            f"${float(r['alpha']):.2f}$ & ${int(round(float(r['shrinkage_m'])))}$ & "
            f"{num(r['spearman_xt90'])} & {num(r['gain_xt90'], 3, sign=True)} & "
            f"{num(r['spearman_xa90'])} & {num(r['spearman_kp90'])} \\\\"
        )
    slines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_sensitivity_2d", slines)


if __name__ == "__main__":
    tab_data()
    tab_models()
    tab_ablation()
    tab_calibration()
    tab_graph_ablation()
    tab_gate()
    tab_robustness()
    tab_stability()
    tab_hybrid()
    tab_spatial()
    tab_tier4()
    tab_transfer()
    tab_transfer_xai()
    tab_alpha_top5()
    tab_hybrid_extended()
