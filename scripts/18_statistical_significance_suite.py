"""Bộ kiểm định ý nghĩa thống kê toàn diện cho Dự án XAI-Football (Bước 1–10).

Sinh tự động các bảng KTC 95% (bootstrap theo cụm trận/CLB) và p-value hai phía
hiệu chỉnh Holm–Bonferroni từ đúng các artifact và cache đã kiểm chứng trên đĩa:
    1. Dữ liệu & Đặc trưng (Bước 1–2):
       - results/tables/official/data_significance.csv
       - results/tables/official/final_x_significance.csv
    2. XAI EPL Faithfulness, Gate D17, Adebayo & Perturbation (Bước 7–8):
       - results/xai/official/mpnn/official_test/xai_pairwise_ci.csv
       - results/xai/official/mpnn/official_test/xai_pairwise_significance.csv
       - results/xai/official/mpnn/official_test/xai_gate_d17_significance.csv
       - results/paper/xai_epl_pairwise_significance.csv
       - results/paper/xai_epl_gate_d17_significance.csv
       - results/paper/xai_adebayo_ci.csv, xai_adebayo_significance.csv (nếu có cache)
       - results/paper/xai_perturbation_ci.csv, xai_perturbation_significance.csv (nếu có cache)
    3. XAI Player Reliability, Micro-Macro, Spatial Bias & Transfer EPL vs La Liga (Bước 8–10):
       - results/paper/xai_spatial_bias_significance.csv
       - results/paper/micro_macro_stratification_significance.csv
       - results/paper/player_ranking_stability_ci.csv (nếu có Tier 4 seeds)
       - results/paper/player_ranking_stability_comparison.csv (nếu có Tier 4 seeds)
       - results/cross_league/official_5seed/script14/xai_epl_vs_laliga_transfer_significance.csv
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from xai_football.centrality.calculator import (  # noqa: E402
    apply_xai_shrinkage,
    compute_hybrid_centrality,
    compute_match_traditional_centrality,
)
from xai_football.data.splits import load_match_splits  # noqa: E402
from xai_football.evaluation.significance import (  # noqa: E402
    bootstrap_player_ranking_stability_ci,
    compare_independent_cluster_groups,
    compare_pairwise_cluster_metrics,
    compare_player_ranking_stability,
    compare_within_cluster_subgroups,
    holm_adjust,
    summarize_spearman_with_ci,
)
from xai_football.graphs.dataset import load_graphs  # noqa: E402
from xai_football.modeling.baselines.path_features import graphs_to_tabular_dataset  # noqa: E402
from xai_football.reference.expected_threat import ExpectedThreatModel  # noqa: E402
from xai_football.reference.player_stats import (  # noqa: E402
    compute_player_minutes,
    compute_player_reference_stats,
)
from xai_football.utils.io import load_yaml, save_atomic_csv  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402
from xai_football.xai.reliability import (  # noqa: E402
    PERTURBATION_MODES,
    compute_player_spatial_features,
    compute_spatial_bias_significance,
    evaluate_multi_perturbation_reliability,
)
from xai_football.xai.sampling import stratified_sample  # noqa: E402

logger = get_logger("significance_suite")

NON_RANDOM_EXPLAINERS = [
    "gnn_explainer",
    "pg_explainer",
    "edge_gradient",
    "progressive_pass",
    "last_edge",
]
SEEDS = [42, 123, 456, 789, 1024]


def _two_indep_fisher_z(r1: float, n1: int, r2: float, n2: int) -> tuple[float, float]:
    """Kiểm định 2 hệ số tương quan độc lập (như >100 vs 10-29 possessions)."""
    if n1 < 5 or n2 < 5 or np.isnan(r1) or np.isnan(r2):
        return float("nan"), float("nan")
    eps = 1.0 - 1e-9
    z1 = float(np.arctanh(np.clip(r1, -eps, eps)))
    z2 = float(np.arctanh(np.clip(r2, -eps, eps)))
    se = float(np.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3)))
    z = (z1 - z2) / max(1e-12, se)
    return float(z), float(2.0 * norm.sf(abs(z)))


def run_data_significance(n_boot: int = 2000, seed: int = 42) -> None:
    """Kiểm định khác biệt thống kê dữ liệu EPL vs La Liga và final_x theo nhãn has_shot."""
    data_cfg = load_yaml(PROJECT_ROOT / "configs/data.yaml")
    L = float(data_cfg.get("pitch", {}).get("length", 120))
    W = float(data_cfg.get("pitch", {}).get("width", 80))
    tables_dir = PROJECT_ROOT / "results/tables/official"
    tables_dir.mkdir(parents=True, exist_ok=True)

    epl_graphs, _, _ = load_graphs(PROJECT_ROOT / "data/processed/official")
    ll_graphs, _, _ = load_graphs(PROJECT_ROOT / "data/processed/cross_league_laliga")
    splits = load_match_splits(PROJECT_ROOT / "data/splits")
    tr_mids = {int(m) for m in splits["train"]}

    X_epl, y_epl, mid_epl = graphs_to_tabular_dataset(
        epl_graphs, feature_names=["final_x", "final_y"]
    )
    X_ll, y_ll, mid_ll = graphs_to_tabular_dataset(ll_graphs, feature_names=["final_x", "final_y"])

    epl_edges = np.array([int(g.edge_index.shape[1]) for g in epl_graphs], dtype=float)
    epl_nodes = np.array([int(g.x.shape[0]) for g in epl_graphs], dtype=float)
    ll_edges = np.array([int(g.edge_index.shape[1]) for g in ll_graphs], dtype=float)
    ll_nodes = np.array([int(g.x.shape[0]) for g in ll_graphs], dtype=float)

    epl_fx_m = X_epl["final_x"].to_numpy(float) * L
    epl_fy_m = X_epl["final_y"].to_numpy(float) * W
    epl_in_box = ((epl_fx_m >= 102.0) & (epl_fy_m >= 18.0) & (epl_fy_m <= 62.0)).astype(float)

    ll_fx_m = X_ll["final_x"].to_numpy(float) * L
    ll_fy_m = X_ll["final_y"].to_numpy(float) * W
    ll_in_box = ((ll_fx_m >= 102.0) & (ll_fy_m >= 18.0) & (ll_fy_m <= 62.0)).astype(float)

    m_epl = np.asarray(mid_epl, dtype=int)
    m_ll = np.asarray(mid_ll, dtype=int)

    # 1. EPL vs La Liga (cluster bootstrap 380 vs 380 trận + Mann-Whitney / two-prop z)
    epl_vs_ll = [
        compare_independent_cluster_groups(
            y_epl,
            m_epl,
            y_ll,
            m_ll,
            "has_shot_rate",
            label_a="EPL_2015_16",
            label_b="LaLiga_2015_16",
            is_proportion=True,
            n_boot=n_boot,
            seed=seed,
        ),
        compare_independent_cluster_groups(
            epl_edges,
            m_epl,
            ll_edges,
            m_ll,
            "n_edges_per_possession",
            label_a="EPL_2015_16",
            label_b="LaLiga_2015_16",
            is_proportion=False,
            n_boot=n_boot,
            seed=seed,
        ),
        compare_independent_cluster_groups(
            epl_nodes,
            m_epl,
            ll_nodes,
            m_ll,
            "n_nodes_per_possession",
            label_a="EPL_2015_16",
            label_b="LaLiga_2015_16",
            is_proportion=False,
            n_boot=n_boot,
            seed=seed,
        ),
        compare_independent_cluster_groups(
            epl_fx_m,
            m_epl,
            ll_fx_m,
            m_ll,
            "final_x_m",
            label_a="EPL_2015_16",
            label_b="LaLiga_2015_16",
            is_proportion=False,
            n_boot=n_boot,
            seed=seed,
        ),
        compare_independent_cluster_groups(
            epl_in_box,
            m_epl,
            ll_in_box,
            m_ll,
            "in_penalty_box_share",
            label_a="EPL_2015_16",
            label_b="LaLiga_2015_16",
            is_proportion=True,
            n_boot=n_boot,
            seed=seed,
        ),
    ]
    for r, ph_c, ph_u in zip(
        epl_vs_ll,
        holm_adjust([x["cluster_bootstrap_p"] for x in epl_vs_ll]),
        holm_adjust([x["unclustered_p"] for x in epl_vs_ll]),
        strict=True,
    ):
        r["cluster_bootstrap_p_holm"] = round(float(ph_c), 4)
        r["unclustered_p_holm"] = round(float(ph_u), 6)
        r["significant_cluster_holm_0.05"] = bool(ph_c < 0.05)

    save_atomic_csv(pd.DataFrame(epl_vs_ll), tables_dir / "data_significance.csv")

    # 2. Within EPL Train (266 matches) & EPL All (380 matches): has_shot=1 vs 0
    tr_mask = np.isin(m_epl, list(tr_mids))
    fx_rows = []
    for scope_name, mask in (("epl_train_266m", tr_mask), ("epl_all_380m", np.ones_like(tr_mask))):
        ind_shot = y_epl[mask] == 1
        sub_m = m_epl[mask]
        sub_rows = [
            compare_within_cluster_subgroups(
                epl_fx_m[mask],
                sub_m,
                ind_shot,
                "final_x_m",
                is_proportion=False,
                n_boot=n_boot,
                seed=seed,
            ),
            compare_within_cluster_subgroups(
                epl_in_box[mask],
                sub_m,
                ind_shot,
                "in_penalty_box_share",
                is_proportion=True,
                n_boot=n_boot,
                seed=seed,
            ),
            compare_within_cluster_subgroups(
                epl_edges[mask],
                sub_m,
                ind_shot,
                "n_edges",
                is_proportion=False,
                n_boot=n_boot,
                seed=seed,
            ),
            compare_within_cluster_subgroups(
                epl_nodes[mask],
                sub_m,
                ind_shot,
                "n_nodes",
                is_proportion=False,
                n_boot=n_boot,
                seed=seed,
            ),
        ]
        for r, ph_c, ph_u in zip(
            sub_rows,
            holm_adjust([x["cluster_bootstrap_p"] for x in sub_rows]),
            holm_adjust([x["unclustered_p"] for x in sub_rows]),
            strict=True,
        ):
            r["scope"] = scope_name
            r["cluster_bootstrap_p_holm"] = round(float(ph_c), 4)
            r["unclustered_p_holm"] = round(float(ph_u), 6)
            r["significant_cluster_holm_0.05"] = bool(ph_c < 0.05)
            fx_rows.append(r)

    save_atomic_csv(pd.DataFrame(fx_rows), tables_dir / "final_x_significance.csv")
    logger.info("Đã lưu data_significance.csv và final_x_significance.csv tại %s", tables_dir)


def run_xai_epl_significance(n_boot: int = 2000, seed: int = 42) -> None:
    """Kiểm định cặp phương pháp XAI EPL, Gate D17 p-value, Adebayo và Perturbation."""
    off_dir = PROJECT_ROOT / "results/xai/official/mpnn/official_test"
    paper_dir = PROJECT_ROOT / "results/paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = paper_dir / "xai_cache"

    xai_metrics = (
        "delta_fidelity",
        "fidelity_plus",
        "fidelity_minus",
        "deletion_auc",
        "insertion_auc",
    )
    ci_frames, pw_frames = [], []

    ref_csv = off_dir / "xai_metrics_by_graph.csv"
    if ref_csv.exists():
        df_ref = pd.read_csv(ref_csv)
        df_ref["delta_fidelity"] = df_ref["fidelity_plus"] - df_ref["fidelity_minus"]
        r_ci, r_pw = compare_pairwise_cluster_metrics(
            df_ref,
            "match_id",
            "explainer",
            xai_metrics,
            lower_is_better={"fidelity_minus", "deletion_auc"},
            id_cols=["match_id", "possession_id"],
            n_boot=max(2000, n_boot),
            seed=seed,
        )
        ci_frames.append(r_ci.assign(scope="ref_seed456_1222g"))
        pw_frames.append(r_pw.assign(scope="ref_seed456_1222g"))

    cache_5s = cache_dir / "epl_5seed_per_graph.parquet"
    if cache_5s.exists():
        df_5s = pd.read_parquet(cache_5s)
        if "delta_fidelity" not in df_5s.columns:
            df_5s["delta_fidelity"] = df_5s["fidelity_plus"] - df_5s["fidelity_minus"]
        f_ci, f_pw = compare_pairwise_cluster_metrics(
            df_5s,
            "match_id",
            "explainer",
            xai_metrics,
            lower_is_better={"fidelity_minus", "deletion_auc"},
            id_cols=["match_id", "possession_id"],
            seed_col="ckpt_seed",
            n_boot=max(2000, n_boot),
            seed=seed,
        )
        ci_frames.append(f_ci.assign(scope="5seed_1222g"))
        pw_frames.append(f_pw.assign(scope="5seed_1222g"))

    if ci_frames and pw_frames:
        all_ci = pd.concat(ci_frames, ignore_index=True)
        all_pw = pd.concat(pw_frames, ignore_index=True)
        save_atomic_csv(all_ci, off_dir / "xai_pairwise_ci.csv")
        save_atomic_csv(all_pw, off_dir / "xai_pairwise_significance.csv")
        save_atomic_csv(all_pw, paper_dir / "xai_epl_pairwise_significance.csv")

        d17 = all_pw[
            (all_pw["metric"] == "delta_fidelity")
            & ((all_pw["method_a"] == "random") | (all_pw["method_b"] == "random"))
        ].copy()
        if not d17.empty:
            # Chuẩn hóa chiều: explainer - random
            norm_rows = []
            for _, row in d17.iterrows():
                if row["method_a"] == "random":
                    expl = row["method_b"]
                    diff = -float(row["diff_a_minus_b"])
                    lo = -float(row["ci95_high"])
                    hi = -float(row["ci95_low"])
                else:
                    expl = row["method_a"]
                    diff = float(row["diff_a_minus_b"])
                    lo = float(row["ci95_low"])
                    hi = float(row["ci95_high"])
                norm_rows.append(
                    {
                        "scope": row["scope"],
                        "explainer": expl,
                        "diff_vs_random": round(diff, 6),
                        "ci95_low": round(lo, 6),
                        "ci95_high": round(hi, 6),
                        "p_value": row["p_value"],
                        "p_value_holm": row["p_value_holm"],
                        "pass_gate_d17_holm": bool(lo > 0.0 and row["p_value_holm"] < 0.05),
                    }
                )
            d17_df = pd.DataFrame(norm_rows)
            save_atomic_csv(d17_df, off_dir / "xai_gate_d17_significance.csv")
            save_atomic_csv(d17_df, paper_dir / "xai_epl_gate_d17_significance.csv")

    adb_pq = cache_dir / "epl_adebayo_per_graph.parquet"
    if adb_pq.exists():
        df_adb = pd.read_parquet(adb_pq)
        a_ci, a_pw = compare_pairwise_cluster_metrics(
            df_adb,
            "match_id",
            "explainer",
            ("mask_cosine_sim", "mask_spearman_sim", "mask_jaccard_topk", "delta_fid_drop"),
            lower_is_better={"mask_cosine_sim", "mask_spearman_sim", "mask_jaccard_topk"},
            id_cols=["match_id", "possession_id"],
            seed_col="ckpt_seed",
            n_boot=n_boot,
            seed=seed,
        )
        save_atomic_csv(a_ci, paper_dir / "xai_adebayo_ci.csv")
        save_atomic_csv(a_pw, paper_dir / "xai_adebayo_significance.csv")

    pert_pq = cache_dir / "epl_perturbation_per_graph.parquet"
    if pert_pq.exists():
        df_pert = pd.read_parquet(pert_pq)
        pert_agg = df_pert.groupby(
            ["scope", "match_id", "possession_id", "explainer", "perturbation_mode"],
            as_index=False,
        )[["cosine_sim", "jaccard_topk", "spearman_rho", "abs_pred_prob_shift"]].mean()
        p_ci_l, p_pw_l = [], []
        for (sc_val, md_val), sub_p in pert_agg.groupby(["scope", "perturbation_mode"]):
            pci, ppw = compare_pairwise_cluster_metrics(
                sub_p,
                "match_id",
                "explainer",
                ("cosine_sim", "jaccard_topk", "spearman_rho"),
                id_cols=["match_id", "possession_id"],
                n_boot=min(1500, n_boot),
                seed=seed,
            )
            if not pci.empty:
                p_ci_l.append(pci.assign(scope=sc_val, perturbation_mode=md_val))
            if not ppw.empty:
                p_pw_l.append(ppw.assign(scope=sc_val, perturbation_mode=md_val))
        if p_ci_l:
            save_atomic_csv(
                pd.concat(p_ci_l, ignore_index=True), paper_dir / "xai_perturbation_ci.csv"
            )
        if p_pw_l:
            save_atomic_csv(
                pd.concat(p_pw_l, ignore_index=True),
                paper_dir / "xai_perturbation_significance.csv",
            )
    logger.info("Đã xong kiểm định XAI EPL tại %s và %s", off_dir, paper_dir)


def run_transfer_xai_significance(n_boot: int = 2000, seed: int = 42) -> None:
    """Kiểm định 2 mẫu độc lập EPL (57 trận) vs La Liga (380 trận) cho tất cả 6 explainers."""
    ll_dir = PROJECT_ROOT / "results/cross_league/official_5seed/script14"
    ll_pq = ll_dir / "rq2_cache/xai_eval_per_graph.parquet"
    if not ll_pq.exists():
        logger.warning("Chưa có cache %s — bỏ qua kiểm định EPL vs La Liga XAI", ll_pq)
        return
    df_ll = pd.read_parquet(ll_pq)
    if "delta_fidelity" not in df_ll.columns:
        df_ll["delta_fidelity"] = df_ll["fidelity_plus"] - df_ll["fidelity_minus"]

    # EPL ref seed 456 & (nếu có) 5-seed gộp về mức đồ thị
    scopes: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
    epl_ref_csv = PROJECT_ROOT / "results/xai/official/mpnn/official_test/xai_metrics_by_graph.csv"
    if epl_ref_csv.exists():
        e_ref = pd.read_csv(epl_ref_csv)
        e_ref["delta_fidelity"] = e_ref["fidelity_plus"] - e_ref["fidelity_minus"]
        l_ref = df_ll[df_ll["ckpt_seed"] == 456].copy()
        if not l_ref.empty:
            scopes.append(("ref_seed456", e_ref, l_ref))

    epl_5s_pq = PROJECT_ROOT / "results/paper/xai_cache/epl_5seed_per_graph.parquet"
    if epl_5s_pq.exists():
        e_5s = (
            pd.read_parquet(epl_5s_pq)
            .groupby(["match_id", "possession_id", "explainer"], as_index=False)[
                [
                    "delta_fidelity",
                    "fidelity_plus",
                    "fidelity_minus",
                    "deletion_auc",
                    "insertion_auc",
                ]
            ]
            .mean()
        )
        # Chỉ giữ đồ thị La Liga có đủ 5 seed để so 5-seed cân bằng
        seed_cnt = df_ll.groupby(["explainer", "match_id", "possession_id"])["ckpt_seed"].nunique()
        full_keys = seed_cnt[seed_cnt == df_ll["ckpt_seed"].nunique()].reset_index()[
            ["explainer", "match_id", "possession_id"]
        ]
        l_5s = (
            df_ll.merge(full_keys, on=["explainer", "match_id", "possession_id"], how="inner")
            .groupby(["match_id", "possession_id", "explainer"], as_index=False)[
                [
                    "delta_fidelity",
                    "fidelity_plus",
                    "fidelity_minus",
                    "deletion_auc",
                    "insertion_auc",
                ]
            ]
            .mean()
        )
        if not l_5s.empty:
            scopes.append(("5seed_common", e_5s, l_5s))

    rows = []
    xai_metrics = (
        "delta_fidelity",
        "fidelity_plus",
        "fidelity_minus",
        "deletion_auc",
        "insertion_auc",
    )
    for sc_name, e_df, l_df in scopes:
        expls = [e for e in e_df["explainer"].unique() if e in set(l_df["explainer"].unique())]
        for met in xai_metrics:
            m_rows = []
            for expl in expls:
                se = e_df[e_df["explainer"] == expl]
                sl = l_df[l_df["explainer"] == expl]
                res = compare_independent_cluster_groups(
                    se[met].to_numpy(float),
                    se["match_id"].to_numpy(int),
                    sl[met].to_numpy(float),
                    sl["match_id"].to_numpy(int),
                    met,
                    label_a="EPL_Test",
                    label_b="LaLiga",
                    is_proportion=False,
                    n_boot=n_boot,
                    seed=seed,
                )
                m_rows.append({"scope": sc_name, "explainer": expl, **res})
            for r, ph in zip(
                m_rows, holm_adjust([x["cluster_bootstrap_p"] for x in m_rows]), strict=True
            ):
                r["cluster_bootstrap_p_holm"] = round(float(ph), 4)
                r["significant_holm_0.05"] = bool(ph < 0.05)
                rows.append(r)

    if rows:
        out_df = pd.DataFrame(rows)
        save_atomic_csv(out_df, ll_dir / "xai_epl_vs_laliga_transfer_significance.csv")
        root_cl = PROJECT_ROOT / "results/cross_league"
        save_atomic_csv(out_df, root_cl / "xai_epl_vs_laliga_transfer_significance.csv")
        logger.info("Đã lưu xai_epl_vs_laliga_transfer_significance.csv")


def run_player_xai_significance(n_boot: int = 1000, seed: int = 42) -> None:
    """Kiểm định Micro-Macro, Spatial Bias Attenuation EPL và Tier 4 Player Ranking Stability CI."""
    paper_dir = PROJECT_ROOT / "results/paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    ab_split = load_yaml(PROJECT_ROOT / "configs/hybrid_centrality.yaml")
    graphs, _, _ = load_graphs(PROJECT_ROOT / "data/processed/official")
    events_df = pd.read_parquet(PROJECT_ROOT / "data/interim/official/events.parquet")
    lineups_dir = PROJECT_ROOT / "data/raw/2/27"
    split_ab_file = PROJECT_ROOT / "data/splits/hybrid_AB_split.json"
    if split_ab_file.exists():
        import json

        ab_json = json.loads(split_ab_file.read_text(encoding="utf-8"))
        set_a_mids = {int(m) for m in ab_json["set_a"]["matches"]}
        set_b_mids = {int(m) for m in ab_json["set_b"]["matches"]}
    else:
        all_mids = sorted({int(getattr(g, "match_id", 0)) for g in graphs})
        n_a = int(ab_split.get("ab_split", {}).get("n_matches_set_a", len(all_mids) // 2))
        set_a_mids = set(all_mids[:n_a])
        set_b_mids = set(all_mids[n_a:])

    mins_b = compute_player_minutes(lineups_dir, match_ids=set_b_mids)
    xt_model = ExpectedThreatModel(n_cols=16, n_rows=12)
    xt_model.fit(events_df, match_ids=set_a_mids)
    ref_b = compute_player_reference_stats(None, minutes_df=mins_b, match_ids=set_b_mids)
    xt_b = xt_model.compute_player_xt(events_df, minutes_df=mins_b, match_ids=set_b_mids)
    ref_b = pd.merge(
        ref_b, xt_b[["player_id", "total_xt", "xt_per_90"]], on="player_id", how="left"
    ).fillna(0.0)
    spatial_b = compute_player_spatial_features(graphs, set_b_mids)

    # 1 & 2: Micro-Macro & Spatial Bias Attenuation (từ cache paper_clean sẵn có)
    mm_rows: list[dict[str, Any]] = []
    sp_rows: list[dict[str, Any]] = []
    bins = [
        ("10-29", 10, 29),
        ("30-50", 30, 50),
        ("51-100", 51, 100),
        ("101-200", 101, 200),
        (">200", 201, 10**9),
        (">100_combined", 101, 10**9),
    ]
    clean_root = PROJECT_ROOT / "results/xai/paper_clean"
    targets = ("xt_per_90", "xA_per_90", "key_passes_per_90")

    for expl in NON_RANDOM_EXPLAINERS:
        p_a = clean_root / expl / "set_a/player_importance_set_a.parquet"
        p_b = clean_root / expl / "set_b/player_importance_set_b.parquet"
        if not (p_a.exists() and p_b.exists()):
            continue
        raw_a = pd.read_parquet(p_a)
        raw_b = pd.read_parquet(p_b)
        sh_a = apply_xai_shrinkage(raw_a, shrinkage_m=20.0, min_possessions=30)
        mu_a = sh_a.attrs.get("mu_global")

        for sh_mode, m_val, x_col in (
            ("shrunk_m20", 20.0, "mean_importance"),
            ("unshrunk_m0", 0.0, "raw_mean_importance"),
        ):
            sh_b_all = apply_xai_shrinkage(
                raw_b,
                shrinkage_m=m_val,
                min_possessions=10,
                global_mean_override=(mu_a if m_val > 0 else None),
            )
            col_eff = x_col if x_col in sh_b_all.columns else "mean_importance"
            drop_dup_cols = [
                c
                for c in ("player_name", "team_name")
                if c in sh_b_all.columns and c in ref_b.columns
            ]
            m_all = pd.merge(
                sh_b_all.drop(columns=drop_dup_cols), ref_b, on="player_id", how="inner"
            ).drop_duplicates("player_id")
            m_all = pd.merge(m_all, spatial_b, on="player_id", how="inner")

            # Spatial Bias Attenuation (quần thể >= 30 possessions)
            qual = m_all[m_all["n_possessions"] >= 30].copy()
            for r_s in compute_spatial_bias_significance(
                qual,
                xai_col=col_eff,
                spatial_col="player_mean_x",
                targets=targets,
                cluster_col="team_name",
                n_boot=n_boot,
                seed=seed,
            ):
                sp_rows.append({"explainer": expl, "shrinkage_mode": sh_mode, **r_s})

            # Micro-Macro bins
            bin_stats: dict[str, dict[str, tuple[float, int]]] = {}
            for b_name, lo, hi in bins:
                sub_b = m_all[(m_all["n_possessions"] >= lo) & (m_all["n_possessions"] <= hi)]
                if len(sub_b) < 6:
                    continue
                for tgt in targets:
                    ci_r = summarize_spearman_with_ci(
                        sub_b,
                        col_eff,
                        tgt,
                        cluster_col="team_name",
                        n_boot=min(1000, n_boot),
                        seed=seed,
                    )
                    bin_stats.setdefault(tgt, {})[b_name] = (
                        float(ci_r["spearman_rho"]),
                        int(ci_r["n"]),
                    )
                    mm_rows.append(
                        {
                            "explainer": expl,
                            "shrinkage_mode": sh_mode,
                            "n_poss_bin": b_name,
                            "target": tgt,
                            **ci_r,
                        }
                    )
            # So sánh >100_combined vs 10-29 cho từng target
            for tgt in targets:
                if "10-29" in bin_stats.get(tgt, {}) and ">100_combined" in bin_stats.get(tgt, {}):
                    r_hi, n_hi = bin_stats[tgt][">100_combined"]
                    r_lo, n_lo = bin_stats[tgt]["10-29"]
                    z_d, p_d = _two_indep_fisher_z(r_hi, n_hi, r_lo, n_lo)
                    mm_rows.append(
                        {
                            "explainer": expl,
                            "shrinkage_mode": sh_mode,
                            "n_poss_bin": ">100_vs_10-29_diff",
                            "target": tgt,
                            "n": int(n_hi + n_lo),
                            "spearman_rho": round(r_hi - r_lo, 4),
                            "spearman_p": round(p_d, 6),
                            "fisher_z_diff": round(z_d, 4),
                        }
                    )

    if sp_rows:
        for tgt in targets:
            idx_t = [i for i, r in enumerate(sp_rows) if r["target"] == tgt]
            for pc, hc in (
                ("steiger_p", "steiger_p_holm"),
                ("player_boot_p", "player_boot_p_holm"),
            ):
                for i, ph in zip(idx_t, holm_adjust([sp_rows[k][pc] for k in idx_t]), strict=True):
                    sp_rows[i][hc] = round(float(ph), 4) if not np.isnan(ph) else float("nan")
        save_atomic_csv(pd.DataFrame(sp_rows), paper_dir / "xai_spatial_bias_significance.csv")

    if mm_rows:
        mm_df = pd.DataFrame(mm_rows)
        diff_idx = mm_df.index[mm_df["n_poss_bin"] == ">100_vs_10-29_diff"].tolist()
        if diff_idx:
            for tgt in targets:
                sub_i = [i for i in diff_idx if mm_df.loc[i, "target"] == tgt]
                for i, ph in zip(
                    sub_i, holm_adjust(mm_df.loc[sub_i, "spearman_p"].tolist()), strict=True
                ):
                    mm_df.loc[i, "diff_p_holm"] = round(float(ph), 4)
        save_atomic_csv(mm_df, paper_dir / "micro_macro_stratification_significance.csv")

    # 3. Tier 4 Player Ranking Stability 95% CI & Shrunk/Hybrid comparisons
    tier4_root = paper_dir / "tier4_seeds"
    if not tier4_root.exists():
        return
    cent_b = compute_match_traditional_centrality(
        events_df=events_df,
        match_ids=set_b_mids,
        lineups_dir=lineups_dir,
        min_minutes_per_match=30.0,
        aggregate_level="match_to_season_weighted",
    )
    ci_rows_t4: list[dict[str, Any]] = []
    comp_rows_t4: list[dict[str, Any]] = []
    wide_cache: dict[tuple[str, str], pd.DataFrame] = {}

    for expl in NON_RANDOM_EXPLAINERS:
        seed_dirs = [
            (s, tier4_root / expl / f"seed_{s}/player_importance_set_b.parquet") for s in SEEDS
        ]
        if not all(p.exists() for _, p in seed_dirs):
            continue
        p_a = clean_root / expl / "set_a/player_importance_set_a.parquet"
        mu_a = (
            apply_xai_shrinkage(
                pd.read_parquet(p_a), shrinkage_m=20.0, min_possessions=30
            ).attrs.get("mu_global")
            if p_a.exists()
            else None
        )

        dfs_sh: list[pd.DataFrame] = []
        dfs_un: list[pd.DataFrame] = []
        dfs_hc: list[pd.DataFrame] = []
        for s, pq_p in seed_dirs:
            raw_s = pd.read_parquet(pq_p)
            sh_s = apply_xai_shrinkage(
                raw_s, shrinkage_m=20.0, min_possessions=30, global_mean_override=mu_a
            )
            un_s = apply_xai_shrinkage(raw_s, shrinkage_m=0.0, min_possessions=30)
            dfs_sh.append(
                sh_s[["player_id", "mean_importance"]].rename(columns={"mean_importance": f"s_{s}"})
            )
            col_u = (
                "raw_mean_importance"
                if "raw_mean_importance" in un_s.columns
                else "mean_importance"
            )
            dfs_un.append(un_s[["player_id", col_u]].rename(columns={col_u: f"s_{s}"}))
            alpha_use = 0.75 if expl in ("gnn_explainer", "edge_gradient") else 0.70
            hc_s = compute_hybrid_centrality(
                centrality_df=cent_b,
                xai_player_df=sh_s,
                alpha=alpha_use,
                centrality_col="betweenness",
                xai_col="mean_importance",
                exclude_goalkeepers=True,
                lineups_dir=lineups_dir,
                minutes_df=mins_b,
                min_minutes=90.0,
            )
            dfs_hc.append(
                hc_s[["player_id", "hybrid_centrality"]].rename(
                    columns={"hybrid_centrality": f"s_{s}"}
                )
            )

        def _merge_wide(parts: list[pd.DataFrame]) -> pd.DataFrame:
            out = parts[0]
            for nxt in parts[1:]:
                out = out.merge(nxt, on="player_id", how="inner")
            return out.drop_duplicates("player_id").reset_index(drop=True)

        seed_cols = [f"s_{s}" for s in SEEDS]
        w_sh = _merge_wide(dfs_sh)
        w_un = _merge_wide(dfs_un)
        w_hc = _merge_wide(dfs_hc)
        wide_cache[(expl, "shrunk_m20")] = w_sh
        wide_cache[(expl, "unshrunk_m0")] = w_un
        wide_cache[(expl, "hybrid_shrunk")] = w_hc

        for mode_k, w_df in (("shrunk_m20", w_sh), ("unshrunk_m0", w_un), ("hybrid_shrunk", w_hc)):
            if len(w_df) < 10:
                continue
            ci_t4 = bootstrap_player_ranking_stability_ci(
                w_df, seed_cols, top_ks=(10, 20, 50), n_boot=min(400, n_boot), seed=seed
            )
            ci_rows_t4.append({"explainer": expl, "mode": mode_k, **ci_t4})

        # Shrunk vs Unshrunk & Hybrid vs Pure XAI
        for c_name, wa, wb in (
            ("shrunk_vs_unshrunk", w_sh, w_un),
            ("hybrid_vs_pure_xai", w_hc, w_sh),
        ):
            for r_c in compare_player_ranking_stability(
                wa, wb, seed_cols, top_ks=(10, 20, 50), n_boot=min(300, n_boot), seed=seed
            ):
                comp_rows_t4.append({"explainer": expl, "comparison": c_name, **r_c})

    # Đối chiếu chéo giữa các explainer ở chế độ shrunk_m20
    avail_expls = [e for e in NON_RANDOM_EXPLAINERS if (e, "shrunk_m20") in wide_cache]
    for i, ea in enumerate(avail_expls):
        for eb in avail_expls[i + 1 :]:
            wa = wide_cache[(ea, "shrunk_m20")]
            wb = wide_cache[(eb, "shrunk_m20")]
            for r_c in compare_player_ranking_stability(
                wa, wb, seed_cols, top_ks=(10, 20, 50), n_boot=min(300, n_boot), seed=seed
            ):
                comp_rows_t4.append(
                    {"explainer": f"{ea}_vs_{eb}", "comparison": "cross_explainer_shrunk", **r_c}
                )

    if ci_rows_t4:
        save_atomic_csv(pd.DataFrame(ci_rows_t4), paper_dir / "player_ranking_stability_ci.csv")
    if comp_rows_t4:
        for cmp_k in {r["comparison"] for r in comp_rows_t4}:
            for met_k in {r["metric"] for r in comp_rows_t4}:
                sub_i = [
                    i
                    for i, r in enumerate(comp_rows_t4)
                    if r["comparison"] == cmp_k and r["metric"] == met_k
                ]
                for i, ph in zip(
                    sub_i, holm_adjust([comp_rows_t4[k]["p_value"] for k in sub_i]), strict=True
                ):
                    comp_rows_t4[i]["p_value_holm"] = round(float(ph), 4)
                    comp_rows_t4[i]["significant_holm_0.05"] = bool(ph < 0.05)
        save_atomic_csv(
            pd.DataFrame(comp_rows_t4), paper_dir / "player_ranking_stability_comparison.csv"
        )
    logger.info("Đã xong kiểm định Player Ranking Stability CI, Micro-Macro và Spatial Bias EPL")


def _worker_pert_cache_chunk(payload: dict[str, Any]) -> pd.DataFrame:
    """Worker sinh per-graph perturbation cache dùng lại hàm thư viện `evaluate_multi_perturbation_reliability`."""
    from xai_football.modeling.gnn import build_gnn_model
    from xai_football.xai.explainers import FootballPGExplainer, build_explainer

    torch.set_num_threads(1)
    ckpt = torch.load(payload["ckpt_path"], map_location="cpu", weights_only=False)
    state = (
        ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    )
    model = build_gnn_model(
        payload["model_cfg"],
        node_in_dim=payload["node_in_dim"],
        edge_in_dim=payload["edge_in_dim"],
    )
    model.load_state_dict(state)
    model.eval()

    expl_name = str(payload["explainer"])
    eval_seed = int(payload["eval_seed"])
    xai_cfg = payload["xai_cfg"]
    if expl_name == "pg_explainer":
        pg = build_explainer(
            "pg_explainer", model=model, xai_cfg=xai_cfg, device="cpu", seed=eval_seed
        )
        assert isinstance(pg, FootballPGExplainer)
        pg.train_on_graphs(payload["train_graphs"], max_graphs=len(payload["train_graphs"]))
        builders = {expl_name: pg}
    else:
        builders = {
            expl_name: build_explainer(
                expl_name, model=model, xai_cfg=xai_cfg, device="cpu", seed=eval_seed
            )
        }

    df = evaluate_multi_perturbation_reliability(
        model,
        builders,
        payload["eval_graphs"],
        modes=payload["modes"],
        n_repeats=int(payload["n_repeats"]),
        seed=int(payload["pert_seed"]),
        node_noise_std=float(payload["node_noise_std"]),
        coord_noise_std=float(payload["coord_noise_std"]),
        edge_noise_std=float(payload["edge_noise_std"]),
        device="cpu",
    )
    df.insert(0, "checkpoint_seed", int(payload["ckpt_seed"]))
    df.insert(0, "scope", str(payload["scope"]))
    return df


def build_perturbation_caches(workers: int = 10) -> None:
    """Sinh cache perturbation mức đồ thị (ref seed 456) cho EPL 1.222 & La Liga 1.200."""
    model_cfg = load_yaml(PROJECT_ROOT / "configs/model/mpnn.yaml")
    xai_cfg = load_yaml(PROJECT_ROOT / "configs/xai.yaml")
    stab_cfg = xai_cfg.get("stability", {})
    modes = tuple(stab_cfg.get("perturbations", PERTURBATION_MODES))
    node_std = float(stab_cfg.get("noise_std", 0.01))
    coord_std = float(stab_cfg.get("coord_noise_std", 0.02))
    edge_std = float(stab_cfg.get("edge_noise_std", 0.02))
    min_edges = int(xai_cfg.get("min_edges", 4))
    eval_seed = int(xai_cfg.get("sampling", {}).get("seed", 42))

    ckpt_456 = PROJECT_ROOT / "models/paper_mpnn_5seed/456/best_model.pt"
    epl_graphs, _, _ = load_graphs(PROJECT_ROOT / "data/processed/official")
    splits = load_match_splits(PROJECT_ROOT / "data/splits")
    tr_mids = {int(m) for m in splits["train"]}
    te_mids = {int(m) for m in splits["test"]}
    tr_500 = stratified_sample(
        [g for g in epl_graphs if int(getattr(g, "match_id", 0)) in tr_mids],
        n_pos=250,
        n_neg=250,
        seed=eval_seed,
        min_edges=min_edges,
    )
    epl_1222 = stratified_sample(
        [g for g in epl_graphs if int(getattr(g, "match_id", 0)) in te_mids],
        n_pos=611,
        n_neg=611,
        seed=eval_seed,
        min_edges=min_edges,
    )
    ll_graphs, _, _ = load_graphs(PROJECT_ROOT / "data/processed/cross_league_laliga")
    ll_1200 = stratified_sample(
        ll_graphs, n_pos=600, n_neg=600, seed=eval_seed, min_edges=min_edges
    )

    sample_g = epl_1222[0]
    node_dim = int(sample_g.x.shape[1])
    edge_dim = int(sample_g.edge_attr.shape[1])

    def _run_domain_pert(eval_gs: list[Any], out_pq: Path, scope_lbl: str) -> None:
        if out_pq.exists():
            logger.info("Đã có perturbation cache tại %s", out_pq)
            return
        payloads = []
        n_chunks = max(4, min(workers, 10))
        for expl in NON_RANDOM_EXPLAINERS:
            if expl == "gnn_explainer":
                for ci in range(n_chunks):
                    sub_g = eval_gs[ci::n_chunks]
                    if sub_g:
                        payloads.append(
                            {
                                "scope": scope_lbl,
                                "ckpt_seed": 456,
                                "ckpt_path": str(ckpt_456),
                                "eval_seed": eval_seed + ci,
                                "pert_seed": 42 + ci,
                                "model_cfg": model_cfg,
                                "xai_cfg": xai_cfg,
                                "node_in_dim": node_dim,
                                "edge_in_dim": edge_dim,
                                "explainer": expl,
                                "train_graphs": [],
                                "eval_graphs": sub_g,
                                "modes": modes,
                                "n_repeats": 1,
                                "node_noise_std": node_std,
                                "coord_noise_std": coord_std,
                                "edge_noise_std": edge_std,
                            }
                        )
            else:
                payloads.append(
                    {
                        "scope": scope_lbl,
                        "ckpt_seed": 456,
                        "ckpt_path": str(ckpt_456),
                        "eval_seed": eval_seed,
                        "pert_seed": 42,
                        "model_cfg": model_cfg,
                        "xai_cfg": xai_cfg,
                        "node_in_dim": node_dim,
                        "edge_in_dim": edge_dim,
                        "explainer": expl,
                        "train_graphs": tr_500 if expl == "pg_explainer" else [],
                        "eval_graphs": eval_gs,
                        "modes": modes,
                        "n_repeats": 3,
                        "node_noise_std": node_std,
                        "coord_noise_std": coord_std,
                        "edge_noise_std": edge_std,
                    }
                )
        logger.info(
            "Sinh %s perturbation cache (%d tasks, workers=%d)...",
            out_pq.name,
            len(payloads),
            workers,
        )
        with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as ex:
            df_out = pd.concat(list(ex.map(_worker_pert_cache_chunk, payloads)), ignore_index=True)
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_parquet(out_pq, index=False)
        logger.info("Đã lưu %s (%d dòng)", out_pq, len(df_out))

    _run_domain_pert(
        epl_1222,
        PROJECT_ROOT / "results/paper/xai_cache/epl_perturbation_per_graph.parquet",
        "ref_seed456_1222g",
    )
    _run_domain_pert(
        ll_1200,
        PROJECT_ROOT
        / "results/cross_league/official_5seed/script14/rq2_cache/xai_perturbation_per_graph.parquet",
        "ref_seed456_1200g",
    )


def run_laliga_perturbation_significance(n_boot: int = 1500, seed: int = 42) -> None:
    """Tính kiểm định cặp perturbation cho La Liga từ cache mà không ghi đè summary cũ."""
    ll_dir = PROJECT_ROOT / "results/cross_league/official_5seed/script14"
    pert_pq = ll_dir / "rq2_cache/xai_perturbation_per_graph.parquet"
    if not pert_pq.exists():
        return
    raw_p = pd.read_parquet(pert_pq)
    agg = raw_p.groupby(
        ["scope", "match_id", "possession_id", "explainer", "perturbation_mode"],
        as_index=False,
    )[["cosine_sim", "jaccard_topk", "spearman_rho", "abs_pred_prob_shift"]].mean()
    ci_l, pw_l = [], []
    for (sc_val, md_val), sub_p in agg.groupby(["scope", "perturbation_mode"]):
        pci, ppw = compare_pairwise_cluster_metrics(
            sub_p,
            "match_id",
            "explainer",
            ("cosine_sim", "jaccard_topk", "spearman_rho"),
            id_cols=["match_id", "possession_id"],
            n_boot=n_boot,
            seed=seed,
        )
        if not pci.empty:
            ci_l.append(pci.assign(scope=sc_val, perturbation_mode=md_val))
        if not ppw.empty:
            pw_l.append(ppw.assign(scope=sc_val, perturbation_mode=md_val))
    root_cl = PROJECT_ROOT / "results/cross_league"
    if ci_l:
        df_ci = pd.concat(ci_l, ignore_index=True)
        save_atomic_csv(df_ci, ll_dir / "xai_transfer_perturbation_ci.csv")
        save_atomic_csv(df_ci, root_cl / "xai_transfer_perturbation_ci.csv")
    if pw_l:
        df_pw = pd.concat(pw_l, ignore_index=True)
        save_atomic_csv(df_pw, ll_dir / "xai_transfer_perturbation_significance.csv")
        save_atomic_csv(df_pw, root_cl / "xai_transfer_perturbation_significance.csv")
    logger.info("Đã xong kiểm định perturbation La Liga")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="Chạy tất cả module có sẵn artifact")
    ap.add_argument("--data", action="store_true")
    ap.add_argument("--xai-epl", action="store_true")
    ap.add_argument("--transfer", action="store_true")
    ap.add_argument("--player-xai", action="store_true")
    ap.add_argument("--extract-pert-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.extract_pert_cache:
        build_perturbation_caches(workers=int(args.workers))

    run_any = args.all or args.data or args.xai_epl or args.transfer or args.player_xai
    if not run_any:
        args.all = True

    if args.all or args.data:
        run_data_significance(n_boot=args.n_boot, seed=args.seed)
    if args.all or args.xai_epl:
        run_xai_epl_significance(n_boot=args.n_boot, seed=args.seed)
    if args.all or args.transfer:
        run_transfer_xai_significance(n_boot=args.n_boot, seed=args.seed)
        run_laliga_perturbation_significance(n_boot=min(1500, args.n_boot), seed=args.seed)
    if args.all or args.player_xai:
        run_player_xai_significance(n_boot=min(args.n_boot, 1000), seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
