"""Kiểm toán Gate 0 — Xác minh quy trình Set A/B sạch rò rỉ dữ liệu và đối chiếu HC theo từng Explainer.

Đầu ra:
- results/paper/leakage_audit_report.json
- results/paper/phase0_hybrid_explainer_comparison.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_football.data.splits import compute_protocol_overlap, load_match_splits
from xai_football.utils.io import save_atomic_csv, save_atomic_json
from xai_football.utils.logging import get_logger
from xai_football.utils.provenance import compute_file_sha256, get_git_info

logger = get_logger("audit_phase0")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ab-split", default="data/splits/hybrid_AB_split.json")
    parser.add_argument("--train-manifest", default="models/crossfit_set_a/crossfit_train_manifest.json")
    parser.add_argument("--xai-clean-dir", default="results/xai/paper_clean")
    parser.add_argument("--hybrid-clean-dir", default="results/paper/phase0_clean")
    parser.add_argument("--legacy-manifest", default="results/tables/official/hybrid_centrality_manifest.json")
    parser.add_argument("--output-dir", default="results/paper")
    parser.add_argument(
        "--explainers",
        nargs="+",
        default=[
            "pg_explainer",
            "gnn_explainer",
            "edge_gradient",
            "progressive_pass",
            "last_edge",
            "random",
        ],
    )
    args = parser.parse_args()

    ab_data = json.loads(Path(args.ab_split).read_text(encoding="utf-8"))
    set_a_mids = {int(m) for m in ab_data["set_a"]["matches"]}
    set_b_mids = {int(m) for m in ab_data["set_b"]["matches"]}
    assert set_a_mids.isdisjoint(set_b_mids), "Set A và Set B không được giao nhau!"

    train_manifest_path = Path(args.train_manifest)
    if not train_manifest_path.exists():
        logger.error("Không tìm thấy train manifest: %s", train_manifest_path)
        return 1
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))

    ckpt_audit: dict[str, Any] = {}
    all_checks_passed = True

    for entry in train_manifest.get("results", []):
        f_name = entry["fold"]
        tr_m = {int(m) for m in entry.get("train_matches", [])}
        va_m = {int(m) for m in entry.get("val_matches", [])}
        te_m = {int(m) for m in entry.get("test_matches", [])}
        ckpt_p = Path(entry["checkpoint_path"])
        actual_sha = compute_file_sha256(ckpt_p) if ckpt_p.exists() else ""

        tr_in_b = len(tr_m.intersection(set_b_mids))
        va_in_b = len(va_m.intersection(set_b_mids))
        tr_te_overlap = len(tr_m.intersection(te_m))
        va_te_overlap = len(va_m.intersection(te_m))
        sha_ok = bool(actual_sha) and (actual_sha == entry.get("checkpoint_sha256", ""))

        passed = (tr_in_b == 0) and (va_in_b == 0) and (tr_te_overlap == 0) and (va_te_overlap == 0) and sha_ok
        if not passed:
            all_checks_passed = False

        ckpt_audit[f_name] = {
            "checkpoint_sha256": actual_sha,
            "sha_verified": sha_ok,
            "n_train_matches": len(tr_m),
            "n_val_matches": len(va_m),
            "n_test_matches": len(te_m),
            "train_in_set_b": tr_in_b,
            "val_in_set_b": va_in_b,
            "train_test_overlap": tr_te_overlap,
            "val_test_overlap": va_te_overlap,
            "val_auc_pr": entry.get("val_auc_pr"),
            "test_auc_pr": entry.get("test_auc_pr"),
            "passed": passed,
        }

    xai_audit: dict[str, Any] = {}
    graph_sets_a: dict[str, set[tuple[int, int]]] = {}
    graph_sets_b: dict[str, set[tuple[int, int]]] = {}
    hybrid_comp_rows: list[dict[str, Any]] = []

    for expl in args.explainers:
        expl_dir = Path(args.xai_clean_dir) / expl
        set_a_dir = expl_dir / "set_a"
        set_b_dir = expl_dir / "set_b"

        if not (set_a_dir / "crossfit_explain_manifest.json").exists() or not (set_b_dir / "crossfit_explain_manifest.json").exists():
            logger.warning("Thiếu XAI outputs cho %s trong %s", expl, expl_dir)
            all_checks_passed = False
            continue

        man_a = json.loads((set_a_dir / "crossfit_explain_manifest.json").read_text(encoding="utf-8"))
        man_b = json.loads((set_b_dir / "crossfit_explain_manifest.json").read_text(encoding="utf-8"))

        # Kiểm tra không có trận Set B trong train hay explained của Set A
        set_a_fold_leak = 0
        for f_name, f_info in man_a.get("folds", {}).items():
            tr_f = {int(m) for m in f_info.get("train_matches", [])}
            ex_f = {int(m) for m in f_info.get("explained_matches", [])}
            set_a_fold_leak += len(tr_f.intersection(set_b_mids)) + len(ex_f.intersection(set_b_mids)) + len(tr_f.intersection(ex_f))

        # Kiểm tra Set B: train chỉ dùng Set A, explained chỉ thuộc Set B
        set_b_leak = 0
        for f_name, f_info in man_b.get("folds", {}).items():
            tr_f = {int(m) for m in f_info.get("train_matches", [])}
            ex_f = {int(m) for m in f_info.get("explained_matches", [])}
            set_b_leak += len(tr_f.intersection(set_b_mids)) + len(ex_f.intersection(set_a_mids)) + len(tr_f.intersection(ex_f))

        p_a_path = Path(man_a["player_file"])
        p_b_path = Path(man_b["player_file"])
        df_pa = pd.read_parquet(p_a_path)
        df_pb = pd.read_parquet(p_b_path)

        mids_pa = {int(m) for m in df_pa["match_id"].unique()}
        mids_pb = {int(m) for m in df_pb["match_id"].unique()}
        parquet_leak = len(mids_pa.intersection(set_b_mids)) + len(mids_pb.intersection(set_a_mids)) + len(mids_pa.intersection(mids_pb))

        exp_a_df = pd.read_parquet(set_a_dir / "explanations_oof.parquet")
        exp_b_df = pd.read_parquet(set_b_dir / "explanations_oof.parquet")
        graph_sets_a[expl] = {(int(r.match_id), int(r.possession_id)) for r in exp_a_df.itertuples(index=False)}
        graph_sets_b[expl] = {(int(r.match_id), int(r.possession_id)) for r in exp_b_df.itertuples(index=False)}

        passed = (set_a_fold_leak == 0) and (set_b_leak == 0) and (parquet_leak == 0)
        if not passed:
            all_checks_passed = False

        xai_audit[expl] = {
            "set_a_graphs": len(exp_a_df),
            "set_b_graphs": len(exp_b_df),
            "set_a_matches": len(mids_pa),
            "set_b_matches": len(mids_pb),
            "set_a_fold_leak_count": set_a_fold_leak,
            "set_b_leak_count": set_b_leak,
            "parquet_match_leak_count": parquet_leak,
            "set_a_player_sha256": compute_file_sha256(p_a_path),
            "set_b_player_sha256": compute_file_sha256(p_b_path),
            "passed": passed,
        }

        hc_man_path = Path(args.hybrid_clean_dir) / expl / "hybrid_centrality_manifest.json"
        if hc_man_path.exists():
            hc_man = json.loads(hc_man_path.read_text(encoding="utf-8"))
            shrink_info = hc_man.get("shrinkage_frozen_from_set_a", {})
            if not shrink_info.get("set_b_global_mean_overridden", False):
                all_checks_passed = False
            sp = hc_man.get("spearman_correlations_set_b", {})
            ols = hc_man.get("out_of_sample_ols_regression_xt", {})
            hybrid_comp_rows.append({
                "variant": f"Clean_{expl}",
                "explainer": expl,
                "optimal_alpha": hc_man.get("optimal_alpha"),
                "n_players_set_b": hc_man.get("n_players_evaluated_set_b"),
                "player_overlap_ratio": hc_man.get("player_overlap_stats", {}).get("overlap_ratio_of_set_b"),
                "mu_global_set_a": shrink_info.get("mu_global"),
                "set_b_mu_overridden": shrink_info.get("set_b_global_mean_overridden"),
                "hc_spearman_xt90": sp.get("xt_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
                "hc_spearman_xa90": sp.get("xA_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
                "hc_spearman_kp90": sp.get("key_passes_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
                "hc_spearman_assists90": sp.get("assists_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
                "xai_spearman_xt90": sp.get("xt_per_90", {}).get("pure_xai", {}).get("spearman"),
                "xai_spearman_kp90": sp.get("key_passes_per_90", {}).get("pure_xai", {}).get("spearman"),
                "oos_r2_base": ols.get("r2_pure_centrality"),
                "oos_r2_full": ols.get("r2_full_model"),
                "oos_delta_r2": ols.get("delta_r2"),
                "oos_delta_r2_ci95": str(ols.get("ci_95_bootstrap")),
            })

    # Kiểm tra tất cả explainer đều giải thích ĐÚNG cùng một tập đồ thị
    same_graphs_a = len({frozenset(s) for s in graph_sets_a.values()}) == 1 if graph_sets_a else False
    same_graphs_b = len({frozenset(s) for s in graph_sets_b.values()}) == 1 if graph_sets_b else False
    if not (same_graphs_a and same_graphs_b):
        all_checks_passed = False

    # Đọc bản legacy (380 trận OOF) để đối chiếu trước/sau vá rò rỉ
    legacy_path = Path(args.legacy_manifest)
    if legacy_path.exists():
        leg = json.loads(legacy_path.read_text(encoding="utf-8"))
        sp = leg.get("spearman_correlations_set_b", {})
        ols = leg.get("out_of_sample_ols_regression_xt", {})
        hybrid_comp_rows.append({
            "variant": "Legacy_380OOF_pg_explainer",
            "explainer": "pg_explainer (legacy_380_oof)",
            "optimal_alpha": leg.get("optimal_alpha"),
            "n_players_set_b": leg.get("n_players_evaluated_set_b"),
            "player_overlap_ratio": None,
            "mu_global_set_a": None,
            "set_b_mu_overridden": False,
            "hc_spearman_xt90": sp.get("xt_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
            "hc_spearman_xa90": sp.get("xA_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
            "hc_spearman_kp90": sp.get("key_passes_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
            "hc_spearman_assists90": sp.get("assists_per_90", {}).get("hybrid_centrality", {}).get("spearman"),
            "xai_spearman_xt90": sp.get("xt_per_90", {}).get("pure_xai", {}).get("spearman"),
            "xai_spearman_kp90": sp.get("key_passes_per_90", {}).get("pure_xai", {}).get("spearman"),
            "oos_r2_base": ols.get("r2_pure_centrality"),
            "oos_r2_full": ols.get("r2_full_model"),
            "oos_delta_r2": ols.get("delta_r2"),
            "oos_delta_r2_ci95": str(ols.get("ci_95_bootstrap")),
        })

    # Đối chiếu chéo giữa hai giao thức Train/Val/Test và Set A/B + hiện diện CLB
    tvt_splits = load_match_splits("data/splits")
    set_a_cf_path = Path("data/splits/set_a_crossfit_5fold.json")
    set_a_cf_meta = (
        json.loads(set_a_cf_path.read_text(encoding="utf-8")) if set_a_cf_path.exists() else None
    )
    events_path = Path("data/interim/official/events.parquet")
    events_df = (
        pd.read_parquet(events_path, columns=["match_id", "team_id"])
        if events_path.exists()
        else None
    )
    proto_df, proto_checks = compute_protocol_overlap(
        splits=tvt_splits,
        ab_split=ab_data,
        set_a_crossfit=set_a_cf_meta,
        events_df=events_df,
    )
    proto_audit_summary: dict[str, Any] = {
        "checks": [
            {"name": c.check, "value": c.value, "status": c.status, "note": c.note}
            for c in proto_checks
        ],
        "overview": proto_df.to_dict(orient="records"),
    }
    if any(c.status == "FAIL" for c in proto_checks):
        all_checks_passed = False

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "gate_0_status": "PASS" if all_checks_passed else "FAIL",
        "audited_explainers": list(args.explainers),
        "identical_graph_set_across_explainers_set_a": same_graphs_a,
        "identical_graph_set_across_explainers_set_b": same_graphs_b,
        "split_protocols_audit": proto_audit_summary,
        "checkpoints_audit": ckpt_audit,
        "xai_extraction_audit": xai_audit,
        "git": get_git_info(),
    }
    save_atomic_json(report, out_dir / "leakage_audit_report.json")

    if hybrid_comp_rows:
        comp_df = pd.DataFrame(hybrid_comp_rows)
        save_atomic_csv(comp_df, out_dir / "phase0_hybrid_explainer_comparison.csv")
        print("\n=== ĐỐI CHIẾU HYBRID CENTRALITY SẠCH RÒ RỈ (SET B, N=190 TRẬN) ===")
        print(comp_df.to_string(index=False))

    print(f"\nGATE 0 STATUS: {report['gate_0_status']}")
    print(f"Báo cáo kiểm toán đã lưu tại: {out_dir / 'leakage_audit_report.json'}")
    return 0 if all_checks_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
