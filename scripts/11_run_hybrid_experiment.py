"""Thực nghiệm Hybrid Centrality và Đánh giá Tham chiếu (Phase 4).

Tham chiếu:
- docs/decisions/0002-cong-thuc-hybrid-centrality.md (Quyết định D12, D13, D14, D15, D16, D17)
- configs/hybrid_centrality.yaml

Quy tắc thực nghiệm độc lập và nghiêm ngặt (A/B Separation):
- Set A (190 trận): Tìm alpha* tối ưu hóa với ràng buộc độ tin cậy chia đôi (split-half reliability).
- Huấn luyện xT và mô hình hồi quy OLS trên Set A.
- Phút thi đấu per-90 được tính riêng: minutes_a cho Set A, minutes_b cho Set B.
- Lọc cầu thủ: >= 30 lần tham gia possession (XAI), >= 90 phút thi đấu, loại thủ môn (exclude_goalkeepers).
- Centrality trận đấu: chỉ tính cầu thủ đá >= min_minutes_per_match (30 phút), gộp mùa có trọng số số phút.
- Co rút XAI toàn cục: m = 20.
- Set B (190 trận): Đánh giá Out-of-sample Spearman và Out-of-sample OLS Delta R^2 kèm 95% Bootstrap CI.
- Đảm bảo duy nhất 1 dòng / 1 player_id trước khi tính toán.

Đầu ra:
- results/paper/phase0_clean/<explainer>/alpha_curve.csv
- results/paper/phase0_clean/<explainer>/player_hybrid_rankings.csv
- results/paper/phase0_clean/<explainer>/hybrid_centrality_comparison.csv
- results/paper/phase0_clean/<explainer>/hybrid_centrality_baselines_comparison.csv
- results/paper/phase0_clean/<explainer>/ranking_sensitivity_by_minutes.csv
- results/paper/phase0_clean/<explainer>/sensitivity_2d_alpha_m.csv
- results/paper/phase0_clean/<explainer>/position_stratification.csv
- results/paper/phase0_clean/<explainer>/hybrid_centrality_manifest.json
(khi bật --sync-official sẽ đồng bộ bản chuẩn sang results/tables/official/)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from xai_football.centrality.calculator import (
    aggregate_match_centrality_records,
    apply_xai_shrinkage,
    compute_2d_alpha_m_sensitivity,
    compute_hybrid_centrality,
    compute_hybrid_spearman_and_baseline_significance,
    compute_match_centrality_records,
    compute_oos_ols_delta_r2,
    compute_position_stratification,
    compute_position_stratification_significance,
    compute_repeated_split_half_reliability,
    optimize_alpha_on_set_a,
    percentile_rank,
)
from xai_football.evaluation.significance import (
    compare_dependent_correlations,
    holm_adjust,
    summarize_spearman_with_ci,
)
from xai_football.reference.expected_threat import ExpectedThreatModel
from xai_football.reference.player_stats import (
    compute_player_minutes,
    compute_player_position_groups,
    compute_player_reference_stats,
    compute_player_tactical_metrics,
)
from xai_football.utils.io import load_yaml, save_atomic_csv, save_atomic_json
from xai_football.utils.logging import get_logger
from xai_football.utils.provenance import compute_file_sha256, get_git_info

logger = get_logger("hybrid_experiment")

ALL_EXPLAINERS = (
    "gnn_explainer",
    "pg_explainer",
    "edge_gradient",
    "progressive_pass",
    "last_edge",
    "random",
)


def _infer_explainer_name(
    explainer_arg: str | None, set_a_path: str | None, default_name: str
) -> str:
    if explainer_arg:
        return explainer_arg.strip().lower()
    if set_a_path:
        p = Path(set_a_path)
        for cand in (
            "gnn_explainer",
            "pg_explainer",
            "edge_gradient",
            "progressive_pass",
            "last_edge",
            "random",
        ):
            if cand in p.parts:
                return cand
    return default_name.strip().lower()


def _resolve_gate_d17_status(
    explainer_name: str,
    gate_csv: Path = Path("results/paper/xai_gate_d17_extended.csv"),
) -> dict[str, Any]:
    """Đọc động trạng thái kiểm định Gate D17 và suy biến mặt nạ cho explainer."""
    if not gate_csv.is_file():
        return {
            "explainer": explainer_name,
            "gate_d17_status": "UNKNOWN",
            "validation_tier": "UNVERIFIED",
            "note": f"Không tìm thấy bảng Gate D17 tại {gate_csv.as_posix()}.",
        }
    df = pd.read_csv(gate_csv)
    sub = df[df["explainer"].astype(str).str.lower() == explainer_name.lower()]
    if sub.empty:
        return {
            "explainer": explainer_name,
            "gate_d17_status": "UNKNOWN",
            "validation_tier": "UNVERIFIED",
            "note": f"Không có bản ghi Gate D17 cho explainer '{explainer_name}'.",
        }
    r = sub.iloc[0]
    status = str(r.get("gate_d17_status", "UNKNOWN")).upper()
    diff_val = r.get("gate_d17_delta_fid_diff")
    diff_f = float(diff_val) if pd.notna(diff_val) else None
    z_frac = (
        float(r.get("zero_mask_fraction", 0.0)) if pd.notna(r.get("zero_mask_fraction")) else 0.0
    )
    pass_rate = (
        float(r.get("gate_d17_pass_rate", 0.0)) if pd.notna(r.get("gate_d17_pass_rate")) else None
    )

    if explainer_name == "random":
        tier = "REFERENCE_CONTROL"
        note = "Baseline ngẫu nhiên đối chứng (không có năng lực dự báo hoặc giải thích có ích)."
    elif status == "PASS" and z_frac < 0.25:
        tier = "VALIDATED"
        note = (
            f"{explainer_name} đạt chuẩn Gate D17 5/5 MPNN seeds (Delta Fidelity vs Random = "
            f"{diff_f:+.4f}, pass_rate = {pass_rate:.2f}, zero_mask_fraction = {z_frac:.4f})."
        )
    elif status == "PASS":
        tier = "VALIDATED_D17_DEGENERATE_COLLAPSED"
        note = (
            f"{explainer_name} đạt Gate D17 theo thứ tự mặt nạ (Delta Fidelity vs Random = {diff_f:+.4f}), "
            f"nhưng bị suy biến mặt nạ nghiêm trọng (zero_mask_fraction = {z_frac:.4f} trên EPL Test) "
            "khiến điểm cấp cầu thủ không đáng tin cậy."
        )
    else:
        tier = "EXPLORATORY_FAILED_D17"
        note = (
            f"{explainer_name} KHÔNG đạt Gate D17 (Delta Fidelity vs Random = {diff_f:+.4f}, "
            f"status = {status}); kết quả chỉ mang tính đối chứng thăm dò."
        )

    return {
        "explainer": explainer_name,
        "gate_d17_status": status,
        "gate_d17_delta_fid_diff": round(diff_f, 4) if diff_f is not None else None,
        "gate_d17_pass_rate": round(pass_rate, 4) if pass_rate is not None else None,
        "zero_mask_fraction": round(z_frac, 4),
        "validation_tier": tier,
        "note": note,
        "source_table": gate_csv.as_posix(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hybrid_centrality.yaml")
    parser.add_argument(
        "--explainer", default=None, help="Tên explainer trong results/xai/paper_clean/<explainer>/"
    )
    parser.add_argument(
        "--explainers",
        nargs="+",
        default=None,
        help="Chạy hàng loạt nhiều explainer (truyền 'all' hoặc danh sách tên) mà không đọc lại dữ liệu gốc.",
    )
    parser.add_argument("--events-path", default="data/interim/official/events.parquet")
    parser.add_argument("--lineups-dir", default="data/raw/2/27")
    parser.add_argument("--split-file", default="data/splits/hybrid_AB_split.json")
    parser.add_argument("--xai-set-a-path", default=None, help="Tệp XAI độc lập cho Set A")
    parser.add_argument("--xai-set-b-path", default=None, help="Tệp XAI độc lập cho Set B")
    parser.add_argument(
        "--xai-results-path",
        default=None,
        help="Tệp XAI tổng hợp (chỉ dùng kèm --allow-legacy-single-file)",
    )
    parser.add_argument(
        "--allow-legacy-single-file",
        action="store_true",
        help="Cho phép đọc tệp XAI tổng hợp đơn lẻ nếu không tách Set A/B",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--n-split-half", type=int, default=50, help="Số lần lặp random split-half trên Set A"
    )
    parser.add_argument(
        "--sync-official",
        dest="sync_official",
        action="store_true",
        default=True,
        help="Đồng bộ kết quả sang results/tables/official/",
    )
    parser.add_argument(
        "--no-sync-official",
        dest="sync_official",
        action="store_false",
        help="Không ghi đè results/tables/official/",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    cfg_explainer = str(cfg.get("xai_importance", {}).get("source_explainer", "gnn_explainer"))
    if args.explainers:
        if len(args.explainers) == 1 and args.explainers[0].strip().lower() == "all":
            target_explainers = list(ALL_EXPLAINERS)
        else:
            target_explainers = [e.strip().lower() for e in args.explainers]
    else:
        target_explainers = [
            _infer_explainer_name(args.explainer, args.xai_set_a_path, cfg_explainer)
        ]

    split_path = Path(args.split_file)
    if not split_path.exists():
        logger.error("Không tìm thấy split file %s", split_path)
        return 1

    with open(split_path, encoding="utf-8") as f:
        split_meta = json.load(f)

    set_a_mids = set(split_meta["set_a"]["matches"])
    set_b_mids = set(split_meta["set_b"]["matches"])

    events_path = Path(args.events_path)
    if not events_path.exists():
        logger.error("Không tìm thấy tệp events %s", events_path)
        return 1

    # Đọc cấu hình chi tiết
    trad_cfg = cfg.get("traditional", {})
    min_mins_per_match = float(trad_cfg.get("min_minutes_per_match", 30.0))
    agg_level = str(trad_cfg.get("aggregate_level", "match_to_season_weighted"))

    xai_cfg = cfg.get("xai_importance", {})
    shrinkage_m = float(xai_cfg.get("shrinkage_m", 20.0))
    min_possessions = int(xai_cfg.get("min_possessions", 30))

    comb_cfg = cfg.get("combination", {})
    exclude_gks = bool(comb_cfg.get("exclude_goalkeepers", True))
    alpha_step = float(comb_cfg.get("alpha_search_step", 0.05))
    min_rel_ratio = float(comb_cfg.get("split_half_min_reliability_ratio", 0.70))

    logger.info("Đang đọc dữ liệu sự kiện từ %s...", events_path)
    events_df = pd.read_parquet(events_path)

    # 1. Tính số phút thi đấu ĐỘC LẬP cho Set A và Set B (chuẩn hóa denominator per-90)
    logger.info("Tính số phút thi đấu độc lập từ lineups: Set A (190 trận) và Set B (190 trận)...")
    minutes_a = compute_player_minutes(args.lineups_dir, match_ids=set_a_mids)
    minutes_b = compute_player_minutes(args.lineups_dir, match_ids=set_b_mids)

    # 2. Huấn luyện mô hình xT ĐỘC LẬP trên 190 trận Set A (D15)
    logger.info("\n[SET A] Huấn luyện mô hình Expected Threat (xT) trên 190 trận Set A...")
    xt_model = ExpectedThreatModel(n_cols=16, n_rows=12)
    xt_model.fit(events_df, match_ids=set_a_mids)

    # 3. Tính độ đo tham chiếu (Key Passes, Assists, xA, xT) chuẩn hóa theo phút của từng tập
    logger.info("Tính các chỉ số tham chiếu trên Set A (dùng minutes_a làm mẫu số per-90)...")
    ref_a = compute_player_reference_stats(None, minutes_df=minutes_a, match_ids=set_a_mids)
    xt_a = xt_model.compute_player_xt(events_df, minutes_df=minutes_a, match_ids=set_a_mids)
    ref_a = pd.merge(
        ref_a, xt_a[["player_id", "total_xt", "xt_per_90"]], on="player_id", how="left"
    ).fillna(0.0)
    ref_a = ref_a.drop_duplicates(subset=["player_id"]).reset_index(drop=True)

    logger.info("Tính các chỉ số tham chiếu trên Set B (dùng minutes_b làm mẫu số per-90)...")
    ref_b = compute_player_reference_stats(None, minutes_df=minutes_b, match_ids=set_b_mids)
    xt_b = xt_model.compute_player_xt(events_df, minutes_df=minutes_b, match_ids=set_b_mids)
    ref_b = pd.merge(
        ref_b, xt_b[["player_id", "total_xt", "xt_per_90"]], on="player_id", how="left"
    ).fillna(0.0)
    ref_b = ref_b.drop_duplicates(subset=["player_id"]).reset_index(drop=True)

    logger.info(
        "Tính các chỉ số chiến thuật độc lập (tổng chuyền, progressive passes, final-third passes)..."
    )
    tact_a = compute_player_tactical_metrics(events_df, minutes_df=minutes_a, match_ids=set_a_mids)
    tact_b = compute_player_tactical_metrics(events_df, minutes_df=minutes_b, match_ids=set_b_mids)
    pos_b = compute_player_position_groups(events_df, match_ids=set_b_mids)

    # 4. Tính Traditional Centrality (gồm Betweenness, PageRank, Eigenvector, Closeness, Degree) và lưu cache cấp trận cho Set A
    logger.info(
        "Tính các độ đo Centrality trên Set A (lọc >=%d min/trận, gộp %s)...",
        min_mins_per_match,
        agg_level,
    )
    cent_a_match_df, names_a_map = compute_match_centrality_records(
        events_df,
        match_ids=set_a_mids,
        lineups_dir=args.lineups_dir,
        min_minutes_per_match=min_mins_per_match,
    )
    cent_a = aggregate_match_centrality_records(
        cent_a_match_df, player_names=names_a_map, aggregate_level=agg_level
    )

    logger.info(
        "Tính các độ đo Centrality trên Set B (lọc >=%d min/trận, gộp %s)...",
        min_mins_per_match,
        agg_level,
    )
    cent_b_match_df, names_b_map = compute_match_centrality_records(
        events_df,
        match_ids=set_b_mids,
        lineups_dir=args.lineups_dir,
        min_minutes_per_match=min_mins_per_match,
    )
    cent_b = aggregate_match_centrality_records(
        cent_b_match_df, player_names=names_b_map, aggregate_level=agg_level
    )

    # 5. Phân chia Set A thành 2 nửa chia đôi mặc định (đối xứng theo thứ tự trận) từ cache trận đấu
    sorted_a = sorted(list(set_a_mids))
    half_a1_mids = set(sorted_a[::2])
    half_a2_mids = set(sorted_a[1::2])
    cent_a1 = aggregate_match_centrality_records(
        cent_a_match_df[cent_a_match_df["match_id"].isin(half_a1_mids)],
        player_names=names_a_map,
        aggregate_level=agg_level,
    )
    cent_a2 = aggregate_match_centrality_records(
        cent_a_match_df[cent_a_match_df["match_id"].isin(half_a2_mids)],
        player_names=names_a_map,
        aggregate_level=agg_level,
    )

    multi_mode = len(target_explainers) > 1
    for exp_name in target_explainers:
        run_args = argparse.Namespace(**vars(args))
        if multi_mode:
            run_args.xai_set_a_path = (
                f"results/xai/paper_clean/{exp_name}/set_a/player_importance_set_a.parquet"
            )
            run_args.xai_set_b_path = (
                f"results/xai/paper_clean/{exp_name}/set_b/player_importance_set_b.parquet"
            )
            run_args.output_dir = None
            run_args.sync_official = bool(args.sync_official and exp_name == cfg_explainer.lower())
        else:
            if run_args.xai_set_a_path is None:
                run_args.xai_set_a_path = (
                    f"results/xai/paper_clean/{exp_name}/set_a/player_importance_set_a.parquet"
                )
            if run_args.xai_set_b_path is None:
                run_args.xai_set_b_path = (
                    f"results/xai/paper_clean/{exp_name}/set_b/player_importance_set_b.parquet"
                )
        rc = _evaluate_single_explainer(
            args=run_args,
            explainer_name=exp_name,
            set_a_mids=set_a_mids,
            set_b_mids=set_b_mids,
            half_a1_mids=half_a1_mids,
            half_a2_mids=half_a2_mids,
            cent_a=cent_a,
            cent_b=cent_b,
            cent_a1=cent_a1,
            cent_a2=cent_a2,
            cent_a_match_df=cent_a_match_df,
            names_a_map=names_a_map,
            minutes_a=minutes_a,
            minutes_b=minutes_b,
            ref_a=ref_a,
            ref_b=ref_b,
            tact_a=tact_a,
            tact_b=tact_b,
            pos_b=pos_b,
            shrinkage_m=shrinkage_m,
            min_possessions=min_possessions,
            exclude_gks=exclude_gks,
            alpha_step=alpha_step,
            min_rel_ratio=min_rel_ratio,
            min_mins_per_match=min_mins_per_match,
            agg_level=agg_level,
        )
        if rc != 0:
            return rc
    return 0


def _evaluate_single_explainer(
    args: argparse.Namespace,
    explainer_name: str,
    set_a_mids: set[int],
    set_b_mids: set[int],
    half_a1_mids: set[int],
    half_a2_mids: set[int],
    cent_a: pd.DataFrame,
    cent_b: pd.DataFrame,
    cent_a1: pd.DataFrame,
    cent_a2: pd.DataFrame,
    cent_a_match_df: pd.DataFrame,
    names_a_map: dict[int, str],
    minutes_a: pd.DataFrame,
    minutes_b: pd.DataFrame,
    ref_a: pd.DataFrame,
    ref_b: pd.DataFrame,
    tact_a: pd.DataFrame,
    tact_b: pd.DataFrame,
    pos_b: pd.DataFrame,
    shrinkage_m: float,
    min_possessions: int,
    exclude_gks: bool,
    alpha_step: float,
    min_rel_ratio: float,
    min_mins_per_match: float,
    agg_level: str,
) -> int:
    logger.info("\n" + "=" * 70)
    logger.info("Đánh giá Hybrid Centrality cho explainer: %s", explainer_name)
    logger.info("=" * 70)

    # 6. Đọc điểm XAI của cầu thủ và phân tách nghiêm ngặt theo Set A và Set B
    set_a_xai_p = Path(args.xai_set_a_path) if args.xai_set_a_path else None
    set_b_xai_p = Path(args.xai_set_b_path) if args.xai_set_b_path else None

    if set_a_xai_p and set_a_xai_p.exists() and set_b_xai_p and set_b_xai_p.exists():
        logger.info(
            "Nạp điểm XAI độc lập đã phân tách: Set A (%s), Set B (%s)", set_a_xai_p, set_b_xai_p
        )
        xai_raw_a = (
            pd.read_parquet(set_a_xai_p)
            if set_a_xai_p.suffix == ".parquet"
            else pd.read_csv(set_a_xai_p)
        )
        xai_raw_b = (
            pd.read_parquet(set_b_xai_p)
            if set_b_xai_p.suffix == ".parquet"
            else pd.read_csv(set_b_xai_p)
        )
        if "match_id" in xai_raw_a.columns and set(xai_raw_a["match_id"].astype(int)) & set_b_mids:
            raise ValueError(
                "Tệp --xai-set-a-path chứa match_id thuộc Set B — vi phạm cô lập dữ liệu!"
            )
        if "match_id" in xai_raw_b.columns and set(xai_raw_b["match_id"].astype(int)) & set_a_mids:
            raise ValueError(
                "Tệp --xai-set-b-path chứa match_id thuộc Set A — vi phạm cô lập dữ liệu!"
            )
        xai_raw_h1 = (
            xai_raw_a[xai_raw_a["match_id"].isin(half_a1_mids)].copy()
            if "match_id" in xai_raw_a.columns
            else xai_raw_a.copy()
        )
        xai_raw_h2 = (
            xai_raw_a[xai_raw_a["match_id"].isin(half_a2_mids)].copy()
            if "match_id" in xai_raw_a.columns
            else xai_raw_a.copy()
        )
        xai_source_info = {
            "set_a_file": str(set_a_xai_p),
            "set_a_sha256": compute_file_sha256(set_a_xai_p),
            "set_b_file": str(set_b_xai_p),
            "set_b_sha256": compute_file_sha256(set_b_xai_p),
        }
    else:
        if not args.allow_legacy_single_file or not args.xai_results_path:
            raise FileNotFoundError(
                f"Không tìm thấy cặp tệp XAI tách biệt Set A ({set_a_xai_p}) và Set B ({set_b_xai_p}). "
                "Để ngăn rò rỉ dữ liệu, chế độ fallback tự động quét results/xai/ đã bị vô hiệu hóa; "
                "truyền --allow-legacy-single-file cùng --xai-results-path nếu thực sự muốn chạy tệp đơn."
            )
        xai_path = Path(args.xai_results_path)
        if not xai_path.exists():
            raise FileNotFoundError(f"Không tìm thấy --xai-results-path: {xai_path}")

        logger.info("Đọc điểm XAI của cầu thủ từ tệp tổng hợp: %s", xai_path)
        xai_raw = (
            pd.read_parquet(xai_path) if xai_path.suffix == ".parquet" else pd.read_csv(xai_path)
        )
        if "match_id" in xai_raw.columns:
            xai_raw_a = xai_raw[xai_raw["match_id"].isin(set_a_mids)].copy()
            xai_raw_b = xai_raw[xai_raw["match_id"].isin(set_b_mids)].copy()
            xai_raw_h1 = xai_raw[xai_raw["match_id"].isin(half_a1_mids)].copy()
            xai_raw_h2 = xai_raw[xai_raw["match_id"].isin(half_a2_mids)].copy()
        else:
            logger.warning("Tệp XAI không có cột match_id, sử dụng phân chia theo player tương ứng")
            xai_raw_a = xai_raw.copy()
            xai_raw_b = xai_raw.copy()
            xai_raw_h1 = xai_raw.copy()
            xai_raw_h2 = xai_raw.copy()
        xai_source_info = {
            "source_file": str(xai_path),
            "source_sha256": compute_file_sha256(xai_path),
        }

    # Áp dụng Global Shrinkage m=20 và lọc n_possessions >= 30 trên từng tập độc lập
    # QUAN TRỌNG: Đóng băng mu_global từ Set A để truyền sang Set B (chống rò rỉ thống kê Set B)
    logger.info("[SET A] Áp dụng shrinkage m=%.1f và lọc n >= %d...", shrinkage_m, min_possessions)
    xai_a = apply_xai_shrinkage(xai_raw_a, shrinkage_m=shrinkage_m, min_possessions=min_possessions)
    mu_a_global = xai_a.attrs.get("mu_global")
    mu_a_no_last = xai_a.attrs.get("mu_no_last")

    logger.info(
        "[SET B] Áp dụng shrinkage m=%.1f (mu_global đóng băng từ Set A = %s) và lọc n >= %d...",
        shrinkage_m,
        f"{mu_a_global:.4f}" if mu_a_global is not None else "None",
        min_possessions,
    )
    xai_b = apply_xai_shrinkage(
        xai_raw_b,
        shrinkage_m=shrinkage_m,
        min_possessions=min_possessions,
        global_mean_override=mu_a_global,
        global_mean_no_last_override=mu_a_no_last,
    )

    xai_h1 = apply_xai_shrinkage(
        xai_raw_h1, shrinkage_m=shrinkage_m, min_possessions=max(10, min_possessions // 2)
    )
    xai_h2 = apply_xai_shrinkage(
        xai_raw_h2, shrinkage_m=shrinkage_m, min_possessions=max(10, min_possessions // 2)
    )

    # Ghép cho 2 nửa split-half Set A và bổ sung thông tin số phút thi đấu từ Set A
    half_a1_df = pd.merge(cent_a1, xai_h1, on="player_id", how="inner").drop_duplicates(
        subset=["player_id"]
    )
    half_a2_df = pd.merge(cent_a2, xai_h2, on="player_id", how="inner").drop_duplicates(
        subset=["player_id"]
    )
    if minutes_a is not None and not minutes_a.empty:
        cols_to_use = [
            c for c in ["player_id", "minutes_played", "is_goalkeeper"] if c in minutes_a.columns
        ]
        m_sub = minutes_a[cols_to_use].drop_duplicates("player_id")
        half_a1_df = pd.merge(half_a1_df, m_sub, on="player_id", how="left")
        half_a2_df = pd.merge(half_a2_df, m_sub, on="player_id", how="left")

    # Tạo thư mục xuất kết quả
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("results/paper/phase0_clean") / explainer_name
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Kiểm định độ ổn định split-half lặp lại (repeated balanced random split-half trên Set A)
    repeated_split_res = compute_repeated_split_half_reliability(
        match_centrality_df=cent_a_match_df,
        xai_raw_a=xai_raw_a,
        minutes_a=minutes_a,
        ref_a=ref_a,
        set_a_match_ids=set_a_mids,
        aggregate_level=agg_level,
        shrinkage_m=shrinkage_m,
        min_possessions=min_possessions,
        min_minutes=90.0,
        exclude_goalkeepers=exclude_gks,
        alpha_step=alpha_step,
        split_half_min_reliability_ratio=min_rel_ratio,
        n_splits=args.n_split_half,
        seed=42,
    )

    # 7. [SET A] Grid Search Alpha tối ưu có ràng buộc độ tin cậy (D16)
    logger.info(
        "\n[SET A] Thực hiện Grid Search alpha trên Set A (bước %.2f, ràng buộc tin cậy >= %.2f)...",
        alpha_step,
        min_rel_ratio,
    )
    best_alpha, alpha_curve_df = optimize_alpha_on_set_a(
        centrality_df=cent_a,
        xai_player_df=xai_a,
        reference_df=ref_a,
        alpha_step=alpha_step,
        target_metric="xt_per_90",
        split_half_min_reliability_ratio=min_rel_ratio,
        half_a1_df=half_a1_df,
        half_a2_df=half_a2_df,
        minutes_df=minutes_a,
        min_minutes=90.0,
        exclude_goalkeepers=exclude_gks,
    )
    alpha_curve_df.to_csv(out_dir / "alpha_curve.csv", index=False, encoding="utf-8-sig")

    # 8. [SET B] Đánh giá độc lập trên Set B với alpha* (D15)
    logger.info(
        "\n[SET B] Đánh giá độc lập chất lượng Hybrid Centrality trên Set B tại alpha* = %.2f...",
        best_alpha,
    )
    hc_b = compute_hybrid_centrality(
        centrality_df=cent_b,
        xai_player_df=xai_b,
        alpha=best_alpha,
        centrality_col="betweenness",
        xai_col="mean_importance",
        exclude_goalkeepers=exclude_gks,
        lineups_dir=args.lineups_dir,
        minutes_df=minutes_b,
        min_minutes=90.0,
    )

    # Đảm bảo hc_b luôn có đầy đủ player_name, team_name, minutes_played từ minutes_b
    if "player_name" not in hc_b.columns and "player_name" in ref_b.columns:
        hc_b = pd.merge(
            hc_b, ref_b[["player_id", "player_name", "team_name"]], on="player_id", how="left"
        )

    drop_cols_b = [
        c
        for c in ["player_name", "team_name", "minutes_played"]
        if c in hc_b.columns and c in ref_b.columns
    ]
    ref_b_clean = ref_b.drop(columns=drop_cols_b)
    eval_merged = (
        pd.merge(hc_b, ref_b_clean, on="player_id", how="inner")
        .drop_duplicates(subset=["player_id"])
        .reset_index(drop=True)
    )
    if "team_name" not in eval_merged.columns and "team_name_x" in eval_merged.columns:
        eval_merged["team_name"] = eval_merged["team_name_x"]
    if "player_name" not in eval_merged.columns and "player_name_x" in eval_merged.columns:
        eval_merged["player_name"] = eval_merged["player_name_x"]

    # Tính tương quan Spearman
    metrics = ["xt_per_90", "xA_per_90", "key_passes_per_90", "assists_per_90"]
    spearman_results = {}
    comparison_rows = []

    for m in metrics:
        if m not in eval_merged.columns:
            continue
        corr_hc, p_hc = spearmanr(eval_merged["hybrid_centrality"], eval_merged[m])
        corr_cent, p_cent = spearmanr(eval_merged["rank_centrality"], eval_merged[m])
        corr_xai, p_xai = spearmanr(eval_merged["rank_xai"], eval_merged[m])
        gain = float(corr_hc - corr_cent)

        spearman_results[m] = {
            "hybrid_centrality": {
                "spearman": round(float(corr_hc), 4),
                "p_value": round(float(p_hc), 4),
            },
            "pure_centrality": {
                "spearman": round(float(corr_cent), 4),
                "p_value": round(float(p_cent), 4),
            },
            "pure_xai": {"spearman": round(float(corr_xai), 4), "p_value": round(float(p_xai), 4)},
            "gain_over_centrality": round(gain, 4),
        }
        comparison_rows.append(
            {
                "metric": m,
                "hybrid_centrality_spearman": f"{corr_hc:.4f}",
                "hybrid_p_value": f"{p_hc:.4f}",
                "pure_centrality_spearman": f"{corr_cent:.4f}",
                "centrality_p_value": f"{p_cent:.4f}",
                "pure_xai_spearman": f"{corr_xai:.4f}",
                "xai_p_value": f"{p_xai:.4f}",
                "gain_over_centrality": f"{gain:+.4f}",
            }
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(out_dir / "hybrid_centrality_comparison.csv", index=False, encoding="utf-8-sig")

    # Đánh giá biến thể đối chứng Ablation: No-Last-Edge (loại cạnh cuối cùng)
    hc_b_no_last = compute_hybrid_centrality(
        centrality_df=cent_b,
        xai_player_df=xai_b,
        alpha=best_alpha,
        centrality_col="betweenness",
        xai_col="mean_importance_no_last",
        exclude_goalkeepers=exclude_gks,
        lineups_dir=args.lineups_dir,
        minutes_df=minutes_b,
        min_minutes=90.0,
    )
    eval_no_last = (
        pd.merge(hc_b_no_last, ref_b_clean, on="player_id", how="inner")
        .drop_duplicates(subset=["player_id"])
        .reset_index(drop=True)
    )

    # Lập bảng đối sánh đa biến thể kiểm chứng (Baselines, Đa độ đo Centrality & Simple Hybrid Baselines)
    # Lưu ý: giữ dòng đầu tiên (index 0) là Pure Centrality (Betweenness, alpha=1.0) để đồng bộ hoàn toàn với paper/make_tables.py
    eval_no_last_aligned = pd.merge(
        eval_merged[
            ["player_id"]
            + (["team_name"] if "team_name" in eval_merged.columns else [])
            + [m for m in metrics if m in eval_merged.columns]
        ],
        eval_no_last[["player_id", "rank_xai", "hybrid_centrality"]].rename(
            columns={"rank_xai": "rank_xai_no_last", "hybrid_centrality": "hc_no_last"}
        ),
        on="player_id",
        how="inner",
    )
    eval_merged["hc_equal_050"] = (
        0.50 * eval_merged["rank_centrality"] + 0.50 * eval_merged["rank_xai"]
    )

    # Ghép các chỉ số chuyền bóng chiến thuật độc lập & tìm alpha tốt nhất cho Simple Hybrid trên Set A (out-of-sample trên Set B)
    eval_ext = pd.merge(eval_merged, tact_b, on="player_id", how="left").fillna(0.0)
    hc_a_tmp = compute_hybrid_centrality(
        centrality_df=cent_a,
        xai_player_df=xai_a,
        alpha=best_alpha,
        centrality_col="betweenness",
        xai_col="mean_importance",
        exclude_goalkeepers=exclude_gks,
        lineups_dir=args.lineups_dir,
        minutes_df=minutes_a,
        min_minutes=90.0,
    )
    ref_a_cols_drop = [
        c
        for c in ["player_name", "team_name", "minutes_played"]
        if c in hc_a_tmp.columns and c in ref_a.columns
    ]
    train_a_tmp = pd.merge(
        hc_a_tmp, ref_a.drop(columns=ref_a_cols_drop), on="player_id", how="inner"
    )
    train_a_tact = pd.merge(train_a_tmp, tact_a, on="player_id", how="left").fillna(0.0)

    def _fit_simple_hybrid_alpha(tact_col: str) -> float:
        if tact_col not in train_a_tact.columns or len(train_a_tact) < 15:
            return 0.70
        c_r = train_a_tact["rank_centrality"]
        t_r = percentile_rank(train_a_tact[tact_col])
        best_a, best_r = 0.70, -1.0
        for a in np.arange(0.0, 1.0 + alpha_step / 2.0, alpha_step):
            r_v, _ = spearmanr(a * c_r + (1.0 - a) * t_r, train_a_tact["xt_per_90"])
            if not np.isnan(r_v) and float(r_v) > best_r:
                best_r = float(r_v)
                best_a = round(float(a), 2)
        return best_a

    alpha_sh_prog = _fit_simple_hybrid_alpha("progressive_passes_per_90")
    alpha_sh_f3 = _fit_simple_hybrid_alpha("final_third_passes_per_90")

    for col in (
        "pagerank",
        "eigenvector",
        "closeness",
        "degree_out",
        "degree_in",
        "progressive_passes_per_90",
        "final_third_passes_per_90",
        "total_passes_per_90",
    ):
        if col in eval_ext.columns:
            eval_ext[f"rank_{col}"] = percentile_rank(eval_ext[col].fillna(0.0))

    if "rank_progressive_passes_per_90" in eval_ext.columns:
        eval_ext["sh_betw_prog"] = (
            alpha_sh_prog * eval_ext["rank_centrality"]
            + (1.0 - alpha_sh_prog) * eval_ext["rank_progressive_passes_per_90"]
        )
    if "rank_final_third_passes_per_90" in eval_ext.columns:
        eval_ext["sh_betw_f3"] = (
            alpha_sh_f3 * eval_ext["rank_centrality"]
            + (1.0 - alpha_sh_f3) * eval_ext["rank_final_third_passes_per_90"]
        )

    baseline_variants = [
        ("Pure Centrality (Betweenness, alpha=1.0)", eval_merged, "rank_centrality"),
        ("Pure XAI (Full, alpha=0.0)", eval_merged, "rank_xai"),
        ("Pure XAI Control (No Last Edge, alpha=0.0)", eval_no_last_aligned, "rank_xai_no_last"),
        (f"Hybrid Centrality (Full, alpha={best_alpha:.2f})", eval_merged, "hybrid_centrality"),
        (
            f"Hybrid Control (No Last Edge, alpha={best_alpha:.2f})",
            eval_no_last_aligned,
            "hc_no_last",
        ),
        ("Hybrid Centrality (Equal-weight, alpha=0.50)", eval_merged, "hc_equal_050"),
    ]
    for label, col_name in [
        ("Pure Centrality (PageRank)", "rank_pagerank"),
        ("Pure Centrality (Eigenvector)", "rank_eigenvector"),
        ("Pure Centrality (Closeness)", "rank_closeness"),
        ("Pure Centrality (Degree Out)", "rank_degree_out"),
        ("Pure Centrality (Degree In)", "rank_degree_in"),
        ("Tactical Count (Progressive Passes/90)", "rank_progressive_passes_per_90"),
        ("Tactical Count (Final-Third Passes/90)", "rank_final_third_passes_per_90"),
        (
            f"Simple Hybrid (Betweenness + ProgressivePasses/90, alpha={alpha_sh_prog:.2f})",
            "sh_betw_prog",
        ),
        (
            f"Simple Hybrid (Betweenness + FinalThirdPasses/90, alpha={alpha_sh_f3:.2f})",
            "sh_betw_f3",
        ),
    ]:
        if col_name in eval_ext.columns:
            baseline_variants.append((label, eval_ext, col_name))

    base_comp_rows = []
    for var_name, df_src, col_val in baseline_variants:
        row_dict: dict[str, Any] = {"variant": var_name}
        for m in metrics:
            if m in df_src.columns:
                corr_v, _ = spearmanr(df_src[col_val], df_src[m])
                row_dict[m] = round(float(corr_v), 4)
        base_comp_rows.append(row_dict)
    base_comp_df = pd.DataFrame(base_comp_rows)
    save_atomic_csv(base_comp_df, out_dir / "hybrid_centrality_baselines_comparison.csv")

    hybrid_sp_sig_df, hybrid_base_sig_df = compute_hybrid_spearman_and_baseline_significance(
        eval_merged, baseline_variants, metrics=metrics, cluster_col="team_name", n_boot=1000
    )
    save_atomic_csv(hybrid_sp_sig_df, out_dir / "hybrid_spearman_significance.csv")
    save_atomic_csv(hybrid_base_sig_df, out_dir / "hybrid_baselines_significance.csv")

    # 9. Out-of-sample OLS Regression: Fit trên Set A, Evaluate trên Set B (kèm Cluster Bootstrap theo CLB)
    hc_a = compute_hybrid_centrality(
        centrality_df=cent_a,
        xai_player_df=xai_a,
        alpha=best_alpha,
        centrality_col="betweenness",
        xai_col="mean_importance",
        exclude_goalkeepers=exclude_gks,
        lineups_dir=args.lineups_dir,
        minutes_df=minutes_a,
        min_minutes=90.0,
    )
    if "player_name" not in hc_a.columns and "player_name" in ref_a.columns:
        hc_a = pd.merge(
            hc_a, ref_a[["player_id", "player_name", "team_name"]], on="player_id", how="left"
        )
    drop_cols_a = [
        c
        for c in ["player_name", "team_name", "minutes_played"]
        if c in hc_a.columns and c in ref_a.columns
    ]
    ref_a_clean = ref_a.drop(columns=drop_cols_a)
    train_a_merged = (
        pd.merge(hc_a, ref_a_clean, on="player_id", how="inner")
        .drop_duplicates(subset=["player_id"])
        .reset_index(drop=True)
    )

    eval_ols_df = eval_merged.copy()
    if "team_name" not in eval_ols_df.columns and "team_name_x" in eval_ols_df.columns:
        eval_ols_df["team_name"] = eval_ols_df["team_name_x"]
    ols_res = compute_oos_ols_delta_r2(
        df_train=train_a_merged,
        df_test=eval_ols_df,
        y_col="xt_per_90",
        cent_col="rank_centrality",
        xai_col="rank_xai",
        cluster_col="team_name",
    )

    # Kiểm định Out-of-sample OLS Delta R^2 cho CẢ 4 chỉ số (kèm player & team-cluster p-value + Holm)
    oos_all_rows: list[dict[str, Any]] = []
    for y_m in metrics:
        if y_m not in train_a_merged.columns or y_m not in eval_ols_df.columns:
            continue
        r_m = compute_oos_ols_delta_r2(
            df_train=train_a_merged,
            df_test=eval_ols_df,
            y_col=y_m,
            cent_col="rank_centrality",
            xai_col="rank_xai",
            cluster_col="team_name",
            n_boot=2000,
        )
        oos_all_rows.append(
            {
                "explainer": explainer_name,
                "metric": y_m,
                "n_train_players": int(len(train_a_merged)),
                "n_test_players": int(len(eval_ols_df)),
                **r_m,
                "sig_player_0.05": bool(r_m["ci_lower"] > 0.0),
                "sig_team_cluster_0.05": bool(r_m["cluster_ci_lower"] > 0.0),
            }
        )
    if oos_all_rows:
        p_pl_h = holm_adjust([r["player_boot_p"] for r in oos_all_rows])
        p_tm_h = holm_adjust([r["cluster_boot_p"] for r in oos_all_rows])
        for r_o, ph1, ph2 in zip(oos_all_rows, p_pl_h, p_tm_h, strict=True):
            r_o["player_boot_p_holm"] = round(float(ph1), 4)
            r_o["cluster_boot_p_holm"] = round(float(ph2), 4)
            r_o["sig_team_holm_0.05"] = bool(ph2 < 0.05)
    oos_all_df = pd.DataFrame(oos_all_rows)
    save_atomic_csv(oos_all_df, out_dir / "hybrid_oos_all_metrics.csv")

    # Đối chiếu OOS OLS cho Simple Hybrid (Betweenness + ProgressivePasses/90) trên cùng Set A -> Set B
    ols_simple_prog = compute_oos_ols_delta_r2(
        df_train=(
            train_a_tact.assign(
                rank_prog=percentile_rank(train_a_tact["progressive_passes_per_90"])
            )
            if "progressive_passes_per_90" in train_a_tact
            else train_a_merged
        ),
        df_test=(
            eval_ext.assign(rank_prog=eval_ext["rank_progressive_passes_per_90"])
            if "rank_progressive_passes_per_90" in eval_ext
            else eval_ols_df
        ),
        y_col="xt_per_90",
        cent_col="rank_centrality",
        xai_col="rank_prog" if "rank_progressive_passes_per_90" in eval_ext else "rank_xai",
        cluster_col="team_name",
    )

    # 10. Bảng xếp hạng cầu thủ Set B (Hybrid Centrality)
    p_name_col = "player_name_x" if "player_name_x" in eval_merged.columns else "player_name"
    t_name_col = "team_name_x" if "team_name_x" in eval_merged.columns else "team_name"

    top_cols = [
        "player_id",
        p_name_col,
        t_name_col,
        "minutes_played",
        "hybrid_centrality",
        "rank_centrality",
        "rank_xai",
        "betweenness",
        "mean_importance",
        "xt_per_90",
        "xA_per_90",
        "key_passes",
        "key_passes_per_90",
        "assists",
    ]
    top_cols = [c for c in top_cols if c in eval_merged.columns]
    player_rankings = eval_merged[top_cols].copy()
    player_rankings.rename(
        columns={p_name_col: "player_name", t_name_col: "team_name"}, inplace=True
    )
    player_rankings = (
        player_rankings.drop_duplicates(subset=["player_id"])
        .sort_values(by="hybrid_centrality", ascending=False)
        .reset_index(drop=True)
    )
    player_rankings.to_csv(
        out_dir / "player_hybrid_rankings.csv", index=False, encoding="utf-8-sig"
    )

    # 11. Bảng xếp hạng phụ: Creative Contribution Ranking (Playmaking / Chance Creation)
    logger.info("Tính toán bảng xếp hạng phụ: Creative Contribution Ranking...")
    cc_df = eval_merged.copy()
    cc_df["rank_kp90"] = cc_df["key_passes_per_90"].rank(pct=True)
    cc_df["rank_xa90"] = cc_df["xA_per_90"].rank(pct=True)
    cc_df["creative_contribution_score"] = np.round(
        0.5 * cc_df["rank_kp90"] + 0.5 * cc_df["rank_xa90"], 4
    )
    cc_df["hybrid_centrality_rank"] = (
        cc_df["hybrid_centrality"].rank(ascending=False, method="min").astype(int)
    )
    cc_df = cc_df.sort_values(by="creative_contribution_score", ascending=False).reset_index(
        drop=True
    )
    cc_df["rank"] = np.arange(1, len(cc_df) + 1)

    creative_cols = [
        "rank",
        "player_id",
        "player_name",
        "team_name",
        "minutes_played",
        "creative_contribution_score",
        "rank_kp90",
        "rank_xa90",
        "key_passes",
        "key_passes_per_90",
        "xA",
        "xA_per_90",
        "assists",
        "hybrid_centrality_rank",
    ]
    creative_cols = [c for c in creative_cols if c in cc_df.columns]
    creative_top = cc_df[creative_cols].head(25)
    creative_top.to_csv(
        out_dir / "creative_contribution_top_players.csv", index=False, encoding="utf-8-sig"
    )

    # 12. Phân tích độ nhạy theo thời lượng thi đấu (Sensitivity Analysis: 90m, 450m, 900m)
    logger.info("Thực hiện phân tích độ nhạy thời lượng thi đấu (90m, 450m, 900m)...")
    sens_rows = []
    sens_sig_rows = []
    sens_summary_manifest = {}
    for th in [90.0, 450.0, 900.0]:
        hc_th = compute_hybrid_centrality(
            centrality_df=cent_b,
            xai_player_df=xai_b,
            alpha=best_alpha,
            centrality_col="betweenness",
            xai_col="mean_importance",
            exclude_goalkeepers=exclude_gks,
            lineups_dir=args.lineups_dir,
            minutes_df=minutes_b,
            min_minutes=th,
        )
        if "player_name" not in hc_th.columns and "player_name" in ref_b.columns:
            hc_th = pd.merge(
                hc_th, ref_b[["player_id", "player_name", "team_name"]], on="player_id", how="left"
            )
        merged_th = (
            pd.merge(hc_th, ref_b_clean, on="player_id", how="inner")
            .drop_duplicates(subset=["player_id"])
            .reset_index(drop=True)
        )
        if "team_name" not in merged_th.columns and "team_name_x" in merged_th.columns:
            merged_th["team_name"] = merged_th["team_name_x"]
        p_name = "player_name" if "player_name" in merged_th.columns else "player_id"
        top5_str = ", ".join(
            merged_th.sort_values(by="hybrid_centrality", ascending=False)[p_name]
            .astype(str)
            .head(5)
            .tolist()
        )

        sp_xt, _ = spearmanr(merged_th["hybrid_centrality"], merged_th["xt_per_90"])
        sp_xt_c, _ = spearmanr(merged_th["rank_centrality"], merged_th["xt_per_90"])
        sp_xa, _ = spearmanr(merged_th["hybrid_centrality"], merged_th["xA_per_90"])
        sp_kp, _ = spearmanr(merged_th["hybrid_centrality"], merged_th["key_passes_per_90"])
        sp_ast, _ = spearmanr(merged_th["hybrid_centrality"], merged_th["assists_per_90"])

        for m_s in metrics:
            if m_s not in merged_th.columns:
                continue
            ci_s = summarize_spearman_with_ci(
                merged_th, "hybrid_centrality", m_s, cluster_col="team_name", n_boot=1000
            )
            cmp_s = compare_dependent_correlations(
                merged_th,
                m_s,
                "hybrid_centrality",
                "rank_centrality",
                cluster_col="team_name",
                n_boot=1000,
            )
            sens_sig_rows.append(
                {
                    "min_minutes": int(th),
                    "metric": m_s,
                    **ci_s,
                    "gain_vs_centrality": cmp_s["delta_rho"],
                    "gain_steiger_z": cmp_s["steiger_z"],
                    "gain_steiger_p": cmp_s["steiger_p"],
                    "gain_player_ci95_low": cmp_s["player_ci95_low"],
                    "gain_player_ci95_high": cmp_s["player_ci95_high"],
                    "gain_player_boot_p": cmp_s["player_boot_p"],
                    "gain_team_boot_p": cmp_s["team_boot_p"],
                }
            )

        sens_rows.append(
            {
                "min_minutes": int(th),
                "n_players": len(merged_th),
                "spearman_xt90": round(float(sp_xt), 4),
                "gain_xt90": round(float(sp_xt - sp_xt_c), 4),
                "spearman_xa90": round(float(sp_xa), 4),
                "spearman_kp90": round(float(sp_kp), 4),
                "spearman_assists90": round(float(sp_ast), 4),
                "top_5_hybrid_players": top5_str,
            }
        )
        sens_summary_manifest[f"threshold_{int(th)}m"] = {
            "n_players": len(merged_th),
            "spearman_xt90": round(float(sp_xt), 4),
            "gain_xt90": round(float(sp_xt - sp_xt_c), 4),
            "top_5_players": merged_th.sort_values(by="hybrid_centrality", ascending=False)[
                "player_name"
            ]
            .head(5)
            .tolist(),
        }

    sens_df = pd.DataFrame(sens_rows)
    save_atomic_csv(sens_df, out_dir / "ranking_sensitivity_by_minutes.csv")
    if sens_sig_rows:
        for m_s in metrics:
            idx_m = [i for i, r in enumerate(sens_sig_rows) if r["metric"] == m_s]
            for pc, hc in (
                ("gain_steiger_p", "gain_steiger_p_holm"),
                ("gain_player_boot_p", "gain_player_boot_p_holm"),
            ):
                adj = holm_adjust([sens_sig_rows[i][pc] for i in idx_m])
                for i, ph in zip(idx_m, adj, strict=True):
                    sens_sig_rows[i][hc] = round(float(ph), 4) if not np.isnan(ph) else float("nan")
    sens_sig_df = pd.DataFrame(sens_sig_rows)
    save_atomic_csv(sens_sig_df, out_dir / "ranking_sensitivity_significance.csv")

    # 12b. Phân tích độ nhạy 2 chiều (alpha, shrinkage_m) & phân tầng theo vị trí DF / MF / FW
    logger.info(
        "Tính độ nhạy 2D (alpha, shrinkage_m) và phân tầng theo vị trí cầu thủ trên Set B..."
    )
    sens_2d_df = compute_2d_alpha_m_sensitivity(
        cent_b=cent_b,
        xai_raw_a=xai_raw_a,
        xai_raw_b=xai_raw_b,
        ref_b=ref_b,
        minutes_b=minutes_b,
        alphas=tuple(sorted({0.3, 0.5, 0.7, 0.75, 0.9, round(best_alpha, 2)})),
        shrinkage_ms=(0.0, 10.0, 20.0, 40.0),
        min_possessions=min_possessions,
        min_minutes=90.0,
        exclude_goalkeepers=exclude_gks,
        lineups_dir=args.lineups_dir,
    )
    save_atomic_csv(sens_2d_df, out_dir / "sensitivity_2d_alpha_m.csv")
    sens_2d_sig_df = compute_2d_alpha_m_sensitivity(
        cent_b=cent_b,
        xai_raw_a=xai_raw_a,
        xai_raw_b=xai_raw_b,
        ref_b=ref_b,
        minutes_b=minutes_b,
        alphas=tuple(sorted({0.3, 0.5, 0.7, 0.75, 0.9, round(best_alpha, 2)})),
        shrinkage_ms=(0.0, 10.0, 20.0, 40.0),
        min_possessions=min_possessions,
        min_minutes=90.0,
        exclude_goalkeepers=exclude_gks,
        lineups_dir=args.lineups_dir,
        include_significance=True,
        n_boot=500,
    )
    save_atomic_csv(sens_2d_sig_df, out_dir / "sensitivity_2d_alpha_m_significance.csv")

    pos_strat_df = compute_position_stratification(eval_merged, pos_b)
    save_atomic_csv(pos_strat_df, out_dir / "position_stratification.csv")
    pos_strat_sig_df = compute_position_stratification_significance(
        eval_merged, pos_b, metrics=metrics, cluster_col="team_name", n_boot=1000
    )
    save_atomic_csv(pos_strat_sig_df, out_dir / "position_stratification_significance.csv")

    # 13. Manifest lưu trữ cấu hình, kết quả và nguồn gốc dữ liệu (Provenance)
    pids_a_qualified = set(train_a_merged["player_id"].tolist())
    pids_b_qualified = set(eval_merged["player_id"].tolist())
    pids_overlap = pids_a_qualified.intersection(pids_b_qualified)
    git_info = get_git_info()
    d17_meta = _resolve_gate_d17_status(explainer_name)
    manifest = {
        "step": "Phase 0/4: Hybrid Centrality Official Evaluation (Match-Disjoint Out-of-Sample Protocol)",
        "explainer": explainer_name,
        "run_id": run_id,
        "clean_working_tree": bool(git_info.get("clean_working_tree", False)),
        "d17_validation": d17_meta,
        "d17_note": d17_meta["note"],
        "decisions": {
            "D12": "unbiased player importance (mean per participation, global shrinkage m=20, min_possessions=30)",
            "D13": "match-to-season minute-weighted passing network, min 30 mins/match, betweenness primary measure (with pagerank, eigenvector, closeness, degree baselines)",
            "D14": "percentile rank normalization across qualified players (filtered min_minutes and goalkeepers pre-ranking)",
            "D15": "A/B match split (190 Set A, 190 Set B, disjoint halves), per-90 rates standardized by split minutes",
            "D16": "Grid search alpha on Set A with split-half reliability constraint (verified over 50 random split-halves), evaluate Out-of-Sample on Set B",
            "D17": f"Dynamic Gate D17 status check for {explainer_name}: {d17_meta['validation_tier']}",
        },
        "optimal_alpha": best_alpha,
        "repeated_split_half": {
            k: v for k, v in repeated_split_res.items() if k != "reliability_by_alpha"
        },
        "repeated_split_half_curve": repeated_split_res.get("reliability_by_alpha", []),
        "shrinkage_frozen_from_set_a": {
            "mu_global": round(float(mu_a_global), 6) if mu_a_global is not None else None,
            "mu_no_last": round(float(mu_a_no_last), 6) if mu_a_no_last is not None else None,
            "set_b_global_mean_overridden": bool(xai_b.attrs.get("global_mean_overridden", False)),
        },
        "player_overlap_stats": {
            "n_players_set_a": len(pids_a_qualified),
            "n_players_set_b": len(pids_b_qualified),
            "n_players_overlap": len(pids_overlap),
            "overlap_ratio_of_set_b": round(len(pids_overlap) / max(1, len(pids_b_qualified)), 4),
        },
        "set_a_matches": len(set_a_mids),
        "set_b_matches": len(set_b_mids),
        "n_players_evaluated_set_b": len(eval_merged),
        "spearman_correlations_set_b": spearman_results,
        "out_of_sample_ols_regression_xt": {
            "r2_pure_centrality": ols_res["r2_pure_centrality"],
            "r2_full_model": ols_res["r2_full_model"],
            "delta_r2": ols_res["delta_r2"],
            "ci_95_bootstrap": [ols_res["ci_lower"], ols_res["ci_upper"]],
            "ci_95_team_cluster_bootstrap": [
                ols_res["cluster_ci_lower"],
                ols_res["cluster_ci_upper"],
            ],
            "n_team_clusters": ols_res["n_clusters"],
            "statistically_significant": ols_res["ci_lower"] > 0.0,
            "statistically_significant_team_clustered": ols_res["cluster_ci_lower"] > 0.0,
        },
        "out_of_sample_ols_all_metrics": oos_all_rows,
        "simple_hybrid_progressive_pass_ols": ols_simple_prog,
        "position_stratification": pos_strat_df.to_dict(orient="records"),
        "sensitivity_analysis": sens_summary_manifest,
        "xai_provenance": xai_source_info,
        "git": git_info,
        "tables": {
            "comparison": "results/tables/official/hybrid_centrality_comparison.csv",
            "baselines_comparison": "results/tables/official/hybrid_centrality_baselines_comparison.csv",
            "hybrid_spearman_significance": "results/tables/official/hybrid_spearman_significance.csv",
            "hybrid_baselines_significance": "results/tables/official/hybrid_baselines_significance.csv",
            "hybrid_oos_all_metrics": "results/tables/official/hybrid_oos_all_metrics.csv",
            "top_players": "results/tables/official/hybrid_centrality_top_players.csv",
            "sensitivity": "results/tables/official/ranking_sensitivity_by_minutes.csv",
            "sensitivity_significance": "results/tables/official/ranking_sensitivity_significance.csv",
            "sensitivity_2d": "results/tables/official/sensitivity_2d_alpha_m.csv",
            "sensitivity_2d_significance": "results/tables/official/sensitivity_2d_alpha_m_significance.csv",
            "position_stratification": "results/tables/official/position_stratification.csv",
            "position_stratification_significance": "results/tables/official/position_stratification_significance.csv",
            "creative_contribution": "results/tables/official/creative_contribution_top_players.csv",
        },
    }

    save_atomic_json(manifest, out_dir / "hybrid_centrality_manifest.json")

    if args.sync_official:
        official_dir = Path("results/tables/official")
        official_dir.mkdir(parents=True, exist_ok=True)
        save_atomic_csv(alpha_curve_df, official_dir / "alpha_curve.csv")
        save_atomic_csv(comp_df, official_dir / "hybrid_centrality_comparison.csv")
        save_atomic_csv(base_comp_df, official_dir / "hybrid_centrality_baselines_comparison.csv")
        save_atomic_csv(hybrid_sp_sig_df, official_dir / "hybrid_spearman_significance.csv")
        save_atomic_csv(hybrid_base_sig_df, official_dir / "hybrid_baselines_significance.csv")
        save_atomic_csv(oos_all_df, official_dir / "hybrid_oos_all_metrics.csv")
        save_atomic_csv(player_rankings, official_dir / "hybrid_centrality_top_players.csv")
        save_atomic_csv(sens_df, official_dir / "ranking_sensitivity_by_minutes.csv")
        save_atomic_csv(sens_sig_df, official_dir / "ranking_sensitivity_significance.csv")
        save_atomic_csv(sens_2d_df, official_dir / "sensitivity_2d_alpha_m.csv")
        save_atomic_csv(sens_2d_sig_df, official_dir / "sensitivity_2d_alpha_m_significance.csv")
        save_atomic_csv(pos_strat_df, official_dir / "position_stratification.csv")
        save_atomic_csv(pos_strat_sig_df, official_dir / "position_stratification_significance.csv")
        save_atomic_csv(creative_top, official_dir / "creative_contribution_top_players.csv")
        save_atomic_json(manifest, official_dir / "hybrid_centrality_manifest.json")
        logger.info("Đã đồng bộ kết quả chính thức (%s) sang %s", explainer_name, official_dir)

    print("\n=== KẾT QUẢ ĐÁNH GIÁ HYBRID CENTRALITY TRÊN SET B (PHASE 4 - OUT-OF-SAMPLE) ===")
    print(f"Alpha* tối ưu từ Set A: {best_alpha:.2f}")
    print("\nTương quan Spearman với các chỉ số tham chiếu bóng đá:")
    for m, res in spearman_results.items():
        print(
            f"  [{m}]: Hybrid={res['hybrid_centrality']['spearman']:.4f} (p={res['hybrid_centrality']['p_value']:.4f}) | "
            f"Centrality={res['pure_centrality']['spearman']:.4f} | XAI={res['pure_xai']['spearman']:.4f}"
        )

    print("\nHồi quy OLS Out-of-sample cho Expected Threat (xT/90):")
    print(f"  R^2 (Pure Centrality, OOS): {ols_res['r2_pure_centrality']:.4f}")
    print(f"  R^2 (Full: Centrality + XAI, OOS): {ols_res['r2_full_model']:.4f}")
    print(
        f"  Delta R^2 (OOS): {ols_res['delta_r2']:.4f} (95% CI: [{ols_res['ci_lower']:.4f}, {ols_res['ci_upper']:.4f}])"
    )
    print(f"\nToàn bộ kết quả và bảng xếp hạng đã lưu vào: {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
