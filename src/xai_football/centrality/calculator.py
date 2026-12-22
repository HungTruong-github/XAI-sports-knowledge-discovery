"""Module tính toán và tối ưu hóa chỉ số Hybrid Centrality (Phase 4).

Tham chiếu:
- docs/decisions/0002-cong-thuc-hybrid-centrality.md (Quyết định D12, D13, D14, D15, D16, D17)
- configs/hybrid_centrality.yaml

Công thức:
    HC(p; alpha) = alpha * PercentileRank(C(p)) + (1 - alpha) * PercentileRank(X(p))
Trong đó:
    - C(p): Độ đo Betweenness centrality truyền thống trên đồ thị chuyền bóng cấp trận đấu (D13),
            lọc cầu thủ đá >= min_minutes_per_match (30 phút) và gộp theo mùa có trọng số số phút.
    - X(p): Điểm XAI có co rút toàn cục (Global Shrinkage m=20) và lọc n_possessions >= 30 (D12).
    - PercentileRank: Chuẩn hoá thứ hạng phân vị trên đoạn [0, 1] (D14).
    - exclude_goalkeepers: Loại thủ môn khỏi bảng xếp hạng.
    - alpha*: Tối ưu hoá trên tập Set A với ràng buộc độ tin cậy chia đôi (D16) và kiểm định độc lập trên Set B (D15).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from xai_football.reference.player_stats import compute_player_minutes
from xai_football.utils.logging import get_logger

logger = get_logger("hybrid_centrality")


def compute_match_centrality_records(
    events_df: pd.DataFrame,
    match_ids: set[int] | None = None,
    lineups_dir: str | Path | None = None,
    min_minutes_per_match: float = 30.0,
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Xây dựng bảng độ đo centrality ở cấp độ từng (match_id, player_id)."""
    df = events_df
    if match_ids is not None:
        df = df[df["match_id"].isin(match_ids)]

    player_names = (
        df[["player_id", "player_name"]]
        .dropna()
        .drop_duplicates("player_id")
        .set_index("player_id")["player_name"]
        .to_dict()
    )

    match_minutes_map: dict[tuple[int, int], float] = {}
    valid_players_by_match: dict[int, set[int]] | None = None

    if lineups_dir is not None and Path(lineups_dir).exists() and min_minutes_per_match > 0:
        match_mins_df = compute_player_minutes(
            lineups_dir=lineups_dir, match_ids=match_ids, return_match_level=True
        )
        if not match_mins_df.empty:
            for _, r in match_mins_df.iterrows():
                mid = int(r["match_id"])
                pid = int(r["player_id"])
                mins = float(r["minutes"])
                match_minutes_map[(mid, pid)] = mins

            valid_sub = match_mins_df[match_mins_df["minutes"] >= min_minutes_per_match]
            valid_players_by_match = valid_sub.groupby("match_id")["player_id"].apply(set).to_dict()

    passes = df[
        (df["event_type"] == "Pass")
        & (df["pass_outcome"].isna())
        & (df["player_id"].notna())
        & (df["pass_recipient_id"].notna())
    ].copy()

    if passes.empty:
        return pd.DataFrame(), player_names

    has_team = "team_id" in passes.columns
    group_cols = ["match_id", "team_id"] if has_team else ["match_id"]
    match_grouped = passes.groupby(group_cols)
    match_records = []

    for grp_key, m_passes in match_grouped:
        if has_team:
            mid, tid = grp_key
            mid = int(mid)
            tid = int(tid) if pd.notna(tid) else None
        else:
            mid = int(grp_key[0]) if isinstance(grp_key, (tuple, list)) else int(grp_key)
            tid = None

        if valid_players_by_match is not None and mid in valid_players_by_match:
            valid_set = valid_players_by_match[mid]
            m_passes = m_passes[
                m_passes["player_id"].isin(valid_set)
                & m_passes["pass_recipient_id"].isin(valid_set)
            ]

        if m_passes.empty:
            continue

        G = nx.DiGraph()
        edge_weights = m_passes.groupby(["player_id", "pass_recipient_id"]).size()

        for (u, v), w in edge_weights.items():
            G.add_edge(int(u), int(v), weight=float(w))

        if len(G) < 3:
            continue

        for _, _, d in G.edges(data=True):
            d["distance"] = 1.0 / max(1.0, d["weight"])

        try:
            betw = nx.betweenness_centrality(G, weight="distance", normalized=True)
        except Exception:
            betw = {n: 0.0 for n in G.nodes()}

        deg_in = dict(G.in_degree(weight="weight"))
        deg_out = dict(G.out_degree(weight="weight"))

        try:
            clos = nx.closeness_centrality(G, distance="distance")
        except Exception:
            clos = {n: 0.0 for n in G.nodes()}

        try:
            eig = nx.eigenvector_centrality(G, max_iter=200, weight="weight")
        except Exception:
            eig = {n: 0.0 for n in G.nodes()}

        try:
            pr = nx.pagerank(G, weight="weight")
        except Exception:
            pr = {n: 1.0 / max(1, len(G)) for n in G.nodes()}

        for n in G.nodes():
            pid = int(n)
            mins = match_minutes_map.get((mid, pid))
            if mins is None:
                if match_minutes_map:
                    p_events = m_passes[
                        (m_passes["player_id"] == pid) | (m_passes["pass_recipient_id"] == pid)
                    ]
                    if not p_events.empty and "minute" in p_events.columns:
                        mins = max(
                            1.0, float(p_events["minute"].max() - p_events["minute"].min() + 1.0)
                        )
                    else:
                        mins = 1.0
                    logger.warning(
                        "Cầu thủ %s trong trận %s không có trong lineups minutes map; ước tính %s phút (không gán 90.0 mặc định)",
                        pid,
                        mid,
                        mins,
                    )
                else:
                    mins = 90.0

            rec = {
                "match_id": mid,
                "player_id": pid,
                "minutes": mins,
                "betweenness": float(betw.get(n, 0.0)),
                "degree_in": float(deg_in.get(n, 0.0)),
                "degree_out": float(deg_out.get(n, 0.0)),
                "closeness": float(clos.get(n, 0.0)),
                "eigenvector": float(eig.get(n, 0.0)),
                "pagerank": float(pr.get(n, 0.0)),
            }
            if tid is not None:
                rec["team_id"] = tid
            match_records.append(rec)

    return pd.DataFrame(match_records), player_names


def aggregate_match_centrality_records(
    m_df: pd.DataFrame,
    player_names: dict[int, str] | None = None,
    aggregate_level: str = "match_to_season_weighted",
    metrics_cols: tuple[str, ...] = (
        "betweenness",
        "degree_in",
        "degree_out",
        "closeness",
        "eigenvector",
        "pagerank",
    ),
) -> pd.DataFrame:
    """Tổng hợp bảng centrality cấp trận thành cấp mùa/tập con theo từng player_id (vectorized)."""
    if m_df.empty:
        return pd.DataFrame(columns=["player_id", "player_name", *metrics_cols, "matches_played"])

    avail_cols = [c for c in metrics_cols if c in m_df.columns]
    if aggregate_level == "match_to_season_weighted" and "minutes" in m_df.columns:
        work = m_df[["player_id", "match_id"]].copy()
        mins = m_df["minutes"].to_numpy(dtype=float)
        work["minutes"] = mins
        agg_spec: dict[str, Any] = {"match_id": "nunique", "minutes": "sum"}
        for col in avail_cols:
            w_col = f"__w_{col}"
            work[w_col] = m_df[col].to_numpy(dtype=float) * mins
            agg_spec[w_col] = "sum"
        grouped = work.groupby("player_id", as_index=False).agg(agg_spec)
        grouped.rename(columns={"match_id": "matches_played"}, inplace=True)
        tot_m = grouped["minutes"].to_numpy(dtype=float)
        safe_m = np.where(tot_m > 0.0, tot_m, 1.0)
        for col in avail_cols:
            grouped[col] = np.where(
                tot_m > 0.0, grouped[f"__w_{col}"].to_numpy(dtype=float) / safe_m, 0.0
            )
        agg = grouped[["player_id", "matches_played", *avail_cols]].copy()
    else:
        agg_dict: dict[str, Any] = {col: "mean" for col in avail_cols}
        agg_dict["match_id"] = "nunique"
        agg = m_df.groupby("player_id").agg(agg_dict).reset_index()
        agg.rename(columns={"match_id": "matches_played"}, inplace=True)

    if player_names is not None:
        agg["player_name"] = agg["player_id"].map(player_names)
    return agg.drop_duplicates(subset=["player_id"]).reset_index(drop=True)


def compute_match_traditional_centrality(
    events_df: pd.DataFrame,
    match_ids: set[int] | None = None,
    lineups_dir: str | Path | None = None,
    min_minutes_per_match: float = 30.0,
    aggregate_level: str = "match_to_season_weighted",
) -> pd.DataFrame:
    """Xây dựng mạng lưới chuyền bóng cấp trận đấu và tính các độ đo Centrality (D13).

    Quy tắc cấu hình:
        - min_minutes_per_match: Chỉ tính trận cầu thủ đá từ min_minutes_per_match phút (mặc định 30).
        - aggregate_level: Gộp theo mùa bằng trung bình có trọng số số phút ("match_to_season_weighted")
          hoặc trung bình đơn giản ("mean").
    """
    m_df, player_names = compute_match_centrality_records(
        events_df=events_df,
        match_ids=match_ids,
        lineups_dir=lineups_dir,
        min_minutes_per_match=min_minutes_per_match,
    )
    return aggregate_match_centrality_records(
        m_df=m_df,
        player_names=player_names,
        aggregate_level=aggregate_level,
    )


def apply_xai_shrinkage(
    player_xai_df: pd.DataFrame,
    shrinkage_m: float = 20.0,
    min_possessions: int = 30,
    importance_col: str = "mean_importance",
    count_col: str | None = None,
    global_mean_override: float | None = None,
    global_mean_no_last_override: float | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Áp dụng co rút toàn cục (Global Shrinkage) và lọc tối thiểu số lần tham gia (D12).

    Công thức:
        I_shrunk(i) = (n_i * bar_I_i + m * mu_global) / (n_i + m)
    Trong đó:
        - n_i: Số lần tham gia possession (n_i >= min_possessions).
        - bar_I_i: Điểm quan trọng trung bình gốc.
        - mu_global: Giá trị trung bình toàn cục của các cầu thủ (hoặc đóng băng từ Set A).
        - m: Tham số co rút (shrinkage_m = 20).
    """
    df = player_xai_df.copy()
    if df.empty:
        return df

    # Nếu DataFrame ở cấp possession (chứa nhiều dòng trên 1 player_id), gom nhóm
    if df["player_id"].duplicated().any() or count_col is None:
        agg_rules: dict[str, Any] = {importance_col: ["mean", "count"]}
        if "total_importance" in df.columns:
            agg_rules["total_importance"] = "sum"
        if "mean_importance_no_last" in df.columns:
            agg_rules["mean_importance_no_last"] = "mean"
        if "total_importance_no_last" in df.columns:
            agg_rules["total_importance_no_last"] = "sum"

        grouped = df.groupby("player_id").agg(agg_rules)
        # Làm phẳng multi-index columns
        grouped.columns = [f"{c[0]}_{c[1]}" if c[1] != "" else c[0] for c in grouped.columns]
        grouped = grouped.reset_index()

        # Chuẩn hóa tên cột
        mean_col = f"{importance_col}_mean"
        n_col = f"{importance_col}_count"
        grouped.rename(
            columns={mean_col: "raw_mean_importance", n_col: "n_possessions"}, inplace=True
        )
        if "mean_importance_no_last_mean" in grouped.columns:
            grouped.rename(
                columns={"mean_importance_no_last_mean": "raw_mean_no_last"}, inplace=True
            )
        df = grouped
    else:
        n_col = count_col if count_col in df.columns else "n_possessions"
        if n_col not in df.columns:
            df["n_possessions"] = 30
            n_col = "n_possessions"
        df["raw_mean_importance"] = df[importance_col]
        if "mean_importance_no_last" in df.columns:
            df["raw_mean_no_last"] = df["mean_importance_no_last"]

    # Lọc tối thiểu số lần tham gia possession
    filtered = df[df["n_possessions"] >= min_possessions].copy()
    if filtered.empty:
        logger.warning("Không có cầu thủ nào thỏa mãn n_possessions >= %d", min_possessions)
        return df

    # Tính mu_global (ưu tiên dùng giá trị đóng băng từ Set A nếu được truyền)
    mu_global = (
        float(global_mean_override)
        if global_mean_override is not None
        else float(filtered["raw_mean_importance"].mean())
    )
    n_i = filtered["n_possessions"].values
    bar_i = filtered["raw_mean_importance"].values

    shrunk = (n_i * bar_i + shrinkage_m * mu_global) / (n_i + shrinkage_m)
    filtered["shrunk_importance"] = shrunk
    filtered["mean_importance"] = shrunk

    mu_no_last: float | None = None
    if "raw_mean_no_last" in filtered.columns:
        mu_no_last = (
            float(global_mean_no_last_override)
            if global_mean_no_last_override is not None
            else float(filtered["raw_mean_no_last"].mean())
        )
        bar_no_last = filtered["raw_mean_no_last"].values
        shrunk_no_last = (n_i * bar_no_last + shrinkage_m * mu_no_last) / (n_i + shrinkage_m)
        filtered["shrunk_importance_no_last"] = shrunk_no_last
        filtered["mean_importance_no_last"] = shrunk_no_last

    result = filtered.drop_duplicates(subset=["player_id"]).reset_index(drop=True)
    result.attrs["mu_global"] = mu_global
    result.attrs["mu_no_last"] = mu_no_last
    result.attrs["global_mean_overridden"] = global_mean_override is not None

    if verbose:
        logger.info(
            "Đã áp dụng shrinkage m=%.1f (mu_global=%.4f, override=%s) trên %d cầu thủ (lọc từ %d cầu thủ)",
            shrinkage_m,
            mu_global,
            global_mean_override is not None,
            len(result),
            len(df),
        )
    return result


def percentile_rank(series: pd.Series) -> pd.Series:
    """Chuẩn hoá phân vị trên đoạn [0, 1] theo Quyết định D14."""
    n = len(series)
    if n <= 1:
        return pd.Series(0.5, index=series.index)
    ranks = rankdata(series.values, method="average")
    return pd.Series((ranks - 1.0) / (n - 1.0), index=series.index)


def compute_hybrid_centrality(
    centrality_df: pd.DataFrame,
    xai_player_df: pd.DataFrame,
    alpha: float = 0.5,
    centrality_col: str = "betweenness",
    xai_col: str = "mean_importance",
    exclude_goalkeepers: bool = True,
    lineups_dir: str | Path | None = None,
    min_minutes: float = 90.0,
    minutes_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tính chỉ số Hybrid Centrality kết hợp giữa Network Centrality và XAI (D12, D14).

    Quy trình chuẩn hóa chuẩn mực:
    1. Ghép centrality và XAI theo duy nhất player_id.
    2. Lọc cầu thủ đủ điều kiện (loại thủ môn và lọc minutes_played >= min_minutes)
       TRƯỚC KHI tính Percentile Rank để đảm bảo không bị méo mó phân phối phân vị.
    3. Chuẩn hóa Percentile Rank trên đoạn [0, 1] trên tập cầu thủ đã lọc.
    4. Kết hợp tuyến tính: HC = alpha * Rank_Centrality + (1 - alpha) * Rank_XAI.
    """
    cent = centrality_df.drop_duplicates(subset=["player_id"]).copy()
    xai = xai_player_df.drop_duplicates(subset=["player_id"]).copy()

    merged = pd.merge(cent, xai, on="player_id", how="inner")
    if merged.empty:
        return pd.DataFrame()

    # Ghép thông tin số phút và thủ môn nếu có
    if minutes_df is not None and not minutes_df.empty:
        cols_to_use = [
            c
            for c in ["player_id", "player_name", "team_name", "minutes_played", "is_goalkeeper"]
            if c in minutes_df.columns
        ]
        m_sub = minutes_df[cols_to_use].drop_duplicates("player_id")
        merged = pd.merge(merged, m_sub, on="player_id", how="left")

    # Loại bỏ thủ môn TRƯỚC KHI tính percentile nếu được yêu cầu
    if exclude_goalkeepers:
        if (
            "is_goalkeeper" not in merged.columns
            and lineups_dir is not None
            and Path(lineups_dir).exists()
        ):
            gk_df = compute_player_minutes(lineups_dir)[
                ["player_id", "is_goalkeeper"]
            ].drop_duplicates("player_id")
            merged = pd.merge(merged, gk_df, on="player_id", how="left")

        if "is_goalkeeper" in merged.columns:
            merged = merged[~merged["is_goalkeeper"].fillna(False)].copy()

    # Lọc số phút thi đấu tối thiểu TRƯỚC KHI tính percentile
    if min_minutes > 0.0 and "minutes_played" in merged.columns:
        merged = merged[merged["minutes_played"] >= min_minutes].copy()

    if merged.empty:
        return pd.DataFrame()

    c_vals = merged[centrality_col].fillna(0.0)
    x_vals = merged[xai_col].fillna(0.0)

    merged["rank_centrality"] = percentile_rank(c_vals)
    merged["rank_xai"] = percentile_rank(x_vals)

    merged["alpha"] = alpha
    merged["hybrid_centrality"] = (
        alpha * merged["rank_centrality"] + (1.0 - alpha) * merged["rank_xai"]
    )

    return (
        merged.drop_duplicates(subset=["player_id"])
        .sort_values(by="hybrid_centrality", ascending=False)
        .reset_index(drop=True)
    )


def optimize_alpha_on_set_a(
    centrality_df: pd.DataFrame,
    xai_player_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    alpha_step: float = 0.05,
    target_metric: str = "xt_per_90",
    split_half_min_reliability_ratio: float = 0.70,
    min_minutes: float = 90.0,
    exclude_goalkeepers: bool = True,
    lineups_dir: str | Path | None = None,
    half_a1_df: pd.DataFrame | None = None,
    half_a2_df: pd.DataFrame | None = None,
    minutes_df: pd.DataFrame | None = None,
) -> tuple[float, pd.DataFrame]:
    """Quét grid search alpha in [0, 1] trên Set A để tìm alpha* tối ưu (Quyết định D16).

    Có áp dụng lọc thủ môn và phút thi đấu trước khi tính percentile,
    và ràng buộc độ tin cậy chia đôi (split-half reliability constraint):
        r_rel(alpha) >= split_half_min_reliability_ratio * max_alpha(r_rel(alpha))
    """
    merged_base = pd.merge(
        centrality_df.drop_duplicates(subset=["player_id"]),
        xai_player_df.drop_duplicates(subset=["player_id"]),
        on="player_id",
        how="inner",
    )
    merged = pd.merge(
        merged_base,
        reference_df.drop_duplicates(subset=["player_id"]),
        on="player_id",
        how="inner",
    )

    if minutes_df is not None and not minutes_df.empty and "minutes_played" not in merged.columns:
        cols_to_use = [
            c for c in ["player_id", "minutes_played", "is_goalkeeper"] if c in minutes_df.columns
        ]
        m_sub = minutes_df[cols_to_use].drop_duplicates("player_id")
        merged = pd.merge(merged, m_sub, on="player_id", how="left")

    # Loại bỏ thủ môn nhất quán trước khi tính percentile
    if exclude_goalkeepers:
        if (
            "is_goalkeeper" not in merged.columns
            and lineups_dir is not None
            and Path(lineups_dir).exists()
        ):
            gk_df = compute_player_minutes(lineups_dir)[
                ["player_id", "is_goalkeeper"]
            ].drop_duplicates("player_id")
            merged = pd.merge(merged, gk_df, on="player_id", how="left")
        if "is_goalkeeper" in merged.columns:
            merged = merged[~merged["is_goalkeeper"].fillna(False)].copy()

    # Lọc cầu thủ có >= min_minutes phút thi đấu TRƯỚC KHI tính percentile
    if min_minutes > 0.0 and "minutes_played" in merged.columns:
        merged = merged[merged["minutes_played"] >= min_minutes].copy()

    if len(merged) < 10 or target_metric not in merged.columns:
        logger.warning("Không đủ dữ liệu trên Set A để tối ưu alpha! Trả về mặc định 0.5")
        return 0.5, pd.DataFrame()

    c_rank = percentile_rank(merged["betweenness"].fillna(0.0))
    x_rank = percentile_rank(merged["mean_importance"].fillna(0.0))
    y_target = merged[target_metric].values

    # Tính độ tin cậy chia đôi nếu có dữ liệu 2 nửa Set A
    has_split_halves = half_a1_df is not None and half_a2_df is not None
    half_reliabilities: dict[float, float] = {}

    alphas = np.arange(0.0, 1.0 + alpha_step / 2.0, alpha_step)

    if has_split_halves:
        # Lọc nghiêm ngặt tập cầu thủ của 2 nửa split-half đồng nhất với quần thể Set A (D16)
        valid_pids = set(merged["player_id"])
        common_pids = (
            set(half_a1_df["player_id"])
            .intersection(set(half_a2_df["player_id"]))
            .intersection(valid_pids)
        )
        if len(common_pids) >= 10:
            h1 = (
                half_a1_df[half_a1_df["player_id"].isin(common_pids)]
                .sort_values("player_id")
                .copy()
            )
            h2 = (
                half_a2_df[half_a2_df["player_id"].isin(common_pids)]
                .sort_values("player_id")
                .copy()
            )

            if exclude_goalkeepers and "is_goalkeeper" in h1.columns:
                h1 = h1[~h1["is_goalkeeper"].fillna(False)]
                h2 = h2[~h2["is_goalkeeper"].fillna(False)]

            h1_c = percentile_rank(h1["betweenness"].fillna(0.0))
            h1_x = percentile_rank(h1["mean_importance"].fillna(0.0))
            h2_c = percentile_rank(h2["betweenness"].fillna(0.0))
            h2_x = percentile_rank(h2["mean_importance"].fillna(0.0))

            for a in alphas:
                hc1 = a * h1_c + (1.0 - a) * h1_x
                hc2 = a * h2_c + (1.0 - a) * h2_x
                r_rel, _ = spearmanr(hc1, hc2)
                half_reliabilities[round(float(a), 2)] = (
                    float(r_rel) if not np.isnan(r_rel) else 0.0
                )

    max_rel = max(half_reliabilities.values()) if half_reliabilities else 1.0
    min_allowed_rel = split_half_min_reliability_ratio * max_rel if half_reliabilities else -1.0

    curve_rows = []
    best_alpha = 0.5
    best_corr = -1.0

    for a in alphas:
        a_key = round(float(a), 2)
        hc = a * c_rank + (1.0 - a) * x_rank
        corr, p_val = spearmanr(hc, y_target)
        corr_val = float(corr) if not np.isnan(corr) else 0.0

        corr_kp, _ = (
            spearmanr(hc, merged["key_passes_per_90"])
            if "key_passes_per_90" in merged
            else (0.0, 1.0)
        )
        corr_xa, _ = spearmanr(hc, merged["xA_per_90"]) if "xA_per_90" in merged else (0.0, 1.0)

        rel_val = half_reliabilities.get(a_key, 1.0)
        passes_constraint = rel_val >= min_allowed_rel

        curve_rows.append(
            {
                "alpha": a_key,
                f"spearman_{target_metric}": round(corr_val, 4),
                "p_value": round(float(p_val), 4),
                "spearman_key_passes": round(float(corr_kp), 4),
                "spearman_xa": round(float(corr_xa), 4),
                "split_half_reliability": round(rel_val, 4) if has_split_halves else 1.0,
                "meets_reliability_constraint": passes_constraint,
            }
        )

        if passes_constraint and corr_val > best_corr:
            best_corr = corr_val
            best_alpha = a_key

    curve_df = pd.DataFrame(curve_rows)
    logger.info(
        "Hoàn tất quét alpha trên Set A! Alpha* tối ưu = %.2f (Spearman=%s: %.4f, Ràng buộc tin cậy: %s)",
        best_alpha,
        target_metric,
        best_corr,
        "Có" if has_split_halves else "Không",
    )
    return best_alpha, curve_df


def compute_repeated_split_half_reliability(
    match_centrality_df: pd.DataFrame,
    xai_raw_a: pd.DataFrame,
    minutes_a: pd.DataFrame,
    ref_a: pd.DataFrame,
    set_a_match_ids: set[int],
    aggregate_level: str = "match_to_season_weighted",
    shrinkage_m: float = 20.0,
    min_possessions: int = 30,
    min_minutes: float = 90.0,
    exclude_goalkeepers: bool = True,
    alpha_step: float = 0.05,
    split_half_min_reliability_ratio: float = 0.70,
    n_splits: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Đánh giá độ ổn định của split-half reliability và alpha* qua nhiều lát cắt ngẫu nhiên cân bằng."""
    mids_sorted = sorted(int(m) for m in set_a_match_ids)
    n_half = len(mids_sorted) // 2
    if n_half < 10 or match_centrality_df.empty or xai_raw_a.empty:
        return {
            "n_splits": 0,
            "alpha_star_mode": None,
            "alpha_star_mean": None,
            "alpha_star_std": None,
            "reliability_by_alpha": [],
        }

    full_cent = aggregate_match_centrality_records(
        match_centrality_df, aggregate_level=aggregate_level
    )
    full_xai = apply_xai_shrinkage(
        xai_raw_a, shrinkage_m=shrinkage_m, min_possessions=min_possessions
    )
    if full_cent.empty or full_xai.empty:
        return {
            "n_splits": 0,
            "alpha_star_mode": None,
            "alpha_star_mean": None,
            "alpha_star_std": None,
            "reliability_by_alpha": [],
        }

    merged_a = pd.merge(full_cent, full_xai, on="player_id", how="inner")
    merged_a = pd.merge(merged_a, ref_a.drop_duplicates("player_id"), on="player_id", how="inner")
    if minutes_a is not None and not minutes_a.empty:
        m_cols = [
            c
            for c in ["player_id", "minutes_played", "is_goalkeeper"]
            if c in minutes_a.columns and c not in merged_a.columns
        ]
        if m_cols:
            merged_a = pd.merge(
                merged_a,
                minutes_a[["player_id", *m_cols]].drop_duplicates("player_id"),
                on="player_id",
                how="left",
            )
    if exclude_goalkeepers and "is_goalkeeper" in merged_a.columns:
        merged_a = merged_a[~merged_a["is_goalkeeper"].fillna(False)].copy()
    if min_minutes > 0.0 and "minutes_played" in merged_a.columns:
        merged_a = merged_a[merged_a["minutes_played"] >= min_minutes].copy()
    if len(merged_a) < 15 or "xt_per_90" not in merged_a.columns:
        return {
            "n_splits": 0,
            "alpha_star_mode": None,
            "alpha_star_mean": None,
            "alpha_star_std": None,
            "reliability_by_alpha": [],
        }

    valid_pids = set(merged_a["player_id"])
    c_rank_a = percentile_rank(merged_a["betweenness"].fillna(0.0))
    x_rank_a = percentile_rank(merged_a["mean_importance"].fillna(0.0))
    y_target_a = merged_a["xt_per_90"].values
    alphas = [round(float(a), 2) for a in np.arange(0.0, 1.0 + alpha_step / 2.0, alpha_step)]
    corrs_by_alpha = {}
    for a_key in alphas:
        corr_v, _ = spearmanr(a_key * c_rank_a + (1.0 - a_key) * x_rank_a, y_target_a)
        corrs_by_alpha[a_key] = float(corr_v) if not np.isnan(corr_v) else 0.0

    rng = np.random.default_rng(seed)
    m_min_half_poss = max(10, min_possessions // 2)
    rel_traces: dict[float, list[float]] = {a_key: [] for a_key in alphas}
    alpha_stars: list[float] = []

    m_col_sub = (
        minutes_a[
            [c for c in ["player_id", "minutes_played", "is_goalkeeper"] if c in minutes_a.columns]
        ].drop_duplicates("player_id")
        if minutes_a is not None
        else None
    )

    for s_idx in range(n_splits):
        perm = rng.permutation(mids_sorted) if s_idx > 0 else np.asarray(mids_sorted)
        h1_mids = set(perm[::2].tolist()) if s_idx == 0 else set(perm[:n_half].tolist())
        h2_mids = set(perm[1::2].tolist()) if s_idx == 0 else set(perm[n_half:].tolist())

        c1 = aggregate_match_centrality_records(
            match_centrality_df[match_centrality_df["match_id"].isin(h1_mids)],
            aggregate_level=aggregate_level,
            metrics_cols=("betweenness",),
        )
        c2 = aggregate_match_centrality_records(
            match_centrality_df[match_centrality_df["match_id"].isin(h2_mids)],
            aggregate_level=aggregate_level,
            metrics_cols=("betweenness",),
        )
        x1 = apply_xai_shrinkage(
            xai_raw_a[xai_raw_a["match_id"].isin(h1_mids)],
            shrinkage_m=shrinkage_m,
            min_possessions=m_min_half_poss,
            verbose=False,
        )
        x2 = apply_xai_shrinkage(
            xai_raw_a[xai_raw_a["match_id"].isin(h2_mids)],
            shrinkage_m=shrinkage_m,
            min_possessions=m_min_half_poss,
            verbose=False,
        )

        h1_df = pd.merge(c1, x1, on="player_id", how="inner")
        h2_df = pd.merge(c2, x2, on="player_id", how="inner")
        if (
            m_col_sub is not None
            and "is_goalkeeper" not in h1_df.columns
            and "is_goalkeeper" in m_col_sub.columns
        ):
            h1_df = pd.merge(
                h1_df, m_col_sub[["player_id", "is_goalkeeper"]], on="player_id", how="left"
            )
            h2_df = pd.merge(
                h2_df, m_col_sub[["player_id", "is_goalkeeper"]], on="player_id", how="left"
            )

        common = (
            set(h1_df["player_id"]).intersection(set(h2_df["player_id"])).intersection(valid_pids)
        )
        if len(common) < 15:
            continue

        h1_df = h1_df[h1_df["player_id"].isin(common)].sort_values("player_id")
        h2_df = h2_df[h2_df["player_id"].isin(common)].sort_values("player_id")
        h1_c = percentile_rank(h1_df["betweenness"].fillna(0.0))
        h1_x = percentile_rank(h1_df["mean_importance"].fillna(0.0))
        h2_c = percentile_rank(h2_df["betweenness"].fillna(0.0))
        h2_x = percentile_rank(h2_df["mean_importance"].fillna(0.0))

        split_rels: dict[float, float] = {}
        for a_key in alphas:
            r_val, _ = spearmanr(
                a_key * h1_c + (1.0 - a_key) * h1_x, a_key * h2_c + (1.0 - a_key) * h2_x
            )
            r_f = float(r_val) if not np.isnan(r_val) else 0.0
            split_rels[a_key] = r_f
            rel_traces[a_key].append(r_f)

        max_rel_s = max(split_rels.values()) if split_rels else 1.0
        min_allowed_s = split_half_min_reliability_ratio * max_rel_s
        best_a_s = max(
            (a_k for a_k in alphas if split_rels[a_k] >= min_allowed_s),
            key=lambda a_k: corrs_by_alpha[a_k],
            default=0.5,
        )
        alpha_stars.append(best_a_s)

    rel_summary = [
        {
            "alpha": a_key,
            "mean_split_half_rho": (
                round(float(np.mean(rel_traces[a_key])), 4) if rel_traces[a_key] else None
            ),
            "std_split_half_rho": (
                round(float(np.std(rel_traces[a_key], ddof=1)), 4)
                if len(rel_traces[a_key]) > 1
                else 0.0
            ),
        }
        for a_key in alphas
    ]
    alpha_counts = pd.Series(alpha_stars).value_counts() if alpha_stars else pd.Series(dtype=int)
    return {
        "n_splits": len(alpha_stars),
        "alpha_star_mode": float(alpha_counts.index[0]) if not alpha_counts.empty else None,
        "alpha_star_mode_freq": (
            round(float(alpha_counts.iloc[0] / max(1, len(alpha_stars))), 4)
            if not alpha_counts.empty
            else 0.0
        ),
        "alpha_star_mean": round(float(np.mean(alpha_stars)), 4) if alpha_stars else None,
        "alpha_star_std": (
            round(float(np.std(alpha_stars, ddof=1)), 4) if len(alpha_stars) > 1 else 0.0
        ),
        "reliability_by_alpha": rel_summary,
    }


def compute_oos_ols_delta_r2(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    y_col: str,
    cent_col: str,
    xai_col: str,
    cluster_col: str | None = "team_name",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Ước lượng OLS trên tập huấn luyện và đánh giá OOS R^2 / Delta R^2 kèm bootstrap đơn lẻ và phân cụm theo đội."""
    from sklearn.linear_model import LinearRegression

    cols_tr = [y_col, cent_col, xai_col]
    cols_te = [y_col, cent_col, xai_col] + (
        [cluster_col] if cluster_col and cluster_col in df_test.columns else []
    )
    sub_tr = df_train[cols_tr].dropna()
    sub_te = df_test[cols_te].dropna(subset=[y_col, cent_col, xai_col])

    empty_res = {
        "r2_pure_centrality": 0.0,
        "r2_full_model": 0.0,
        "delta_r2": 0.0,
        "ci_lower": 0.0,
        "ci_upper": 0.0,
        "player_boot_p": 1.0,
        "cluster_ci_lower": 0.0,
        "cluster_ci_upper": 0.0,
        "cluster_boot_p": 1.0,
        "n_clusters": 0,
    }
    if len(sub_tr) < 15 or len(sub_te) < 15:
        return empty_res

    y_tr = sub_tr[y_col].to_numpy(dtype=float)
    X_base_tr = sub_tr[[cent_col]].to_numpy(dtype=float)
    X_full_tr = sub_tr[[cent_col, xai_col]].to_numpy(dtype=float)

    y_te = sub_te[y_col].to_numpy(dtype=float)
    X_base_te = sub_te[[cent_col]].to_numpy(dtype=float)
    X_full_te = sub_te[[cent_col, xai_col]].to_numpy(dtype=float)

    reg_base = LinearRegression().fit(X_base_tr, y_tr)
    reg_full = LinearRegression().fit(X_full_tr, y_tr)
    y_pred_base = reg_base.predict(X_base_te)
    y_pred_full = reg_full.predict(X_full_te)

    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    if ss_tot <= 0.0:
        return empty_res

    r2_base_oos = float(1.0 - np.sum((y_te - y_pred_base) ** 2) / ss_tot)
    r2_full_oos = float(1.0 - np.sum((y_te - y_pred_full) ** 2) / ss_tot)
    delta_r2 = float(r2_full_oos - r2_base_oos)

    rng = np.random.default_rng(seed)
    n = len(sub_te)
    deltas = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        y_b = y_te[idx]
        tot_b = float(np.sum((y_b - np.mean(y_b)) ** 2))
        if tot_b <= 0.0:
            continue
        r2_b_base = 1.0 - float(np.sum((y_b - y_pred_base[idx]) ** 2)) / tot_b
        r2_b_full = 1.0 - float(np.sum((y_b - y_pred_full[idx]) ** 2)) / tot_b
        deltas.append(r2_b_full - r2_b_base)

    ci_l = float(np.percentile(deltas, 2.5)) if deltas else 0.0
    ci_u = float(np.percentile(deltas, 97.5)) if deltas else 0.0

    # Cluster bootstrap theo đội bóng
    cluster_deltas = []
    n_clusters = 0
    if cluster_col and cluster_col in sub_te.columns:
        groups = [
            np.flatnonzero(sub_te[cluster_col].astype(str).to_numpy() == c)
            for c in sub_te[cluster_col].dropna().astype(str).unique()
        ]
        groups = [g for g in groups if len(g) > 0]
        n_clusters = len(groups)
        if n_clusters >= 5:
            rng_c = np.random.default_rng(seed + 1)
            for _ in range(n_boot):
                c_idx = rng_c.integers(0, n_clusters, size=n_clusters)
                idx = np.concatenate([groups[i] for i in c_idx])
                y_b = y_te[idx]
                tot_b = float(np.sum((y_b - np.mean(y_b)) ** 2))
                if tot_b <= 0.0:
                    continue
                r2_b_base = 1.0 - float(np.sum((y_b - y_pred_base[idx]) ** 2)) / tot_b
                r2_b_full = 1.0 - float(np.sum((y_b - y_pred_full[idx]) ** 2)) / tot_b
                cluster_deltas.append(r2_b_full - r2_b_base)

    from xai_football.evaluation.significance import two_sided_bootstrap_p

    c_ci_l = float(np.percentile(cluster_deltas, 2.5)) if cluster_deltas else ci_l
    c_ci_u = float(np.percentile(cluster_deltas, 97.5)) if cluster_deltas else ci_u
    p_player = two_sided_bootstrap_p(np.asarray(deltas, dtype=float)) if deltas else 1.0
    p_cluster = (
        two_sided_bootstrap_p(np.asarray(cluster_deltas, dtype=float))
        if cluster_deltas
        else p_player
    )

    return {
        "r2_pure_centrality": round(r2_base_oos, 4),
        "r2_full_model": round(r2_full_oos, 4),
        "delta_r2": round(delta_r2, 4),
        "ci_lower": round(ci_l, 4),
        "ci_upper": round(ci_u, 4),
        "player_boot_p": round(float(p_player), 4),
        "cluster_ci_lower": round(c_ci_l, 4),
        "cluster_ci_upper": round(c_ci_u, 4),
        "cluster_boot_p": round(float(p_cluster), 4),
        "n_clusters": int(n_clusters),
    }


def compute_2d_alpha_m_sensitivity(
    cent_b: pd.DataFrame,
    xai_raw_a: pd.DataFrame,
    xai_raw_b: pd.DataFrame,
    ref_b: pd.DataFrame,
    minutes_b: pd.DataFrame,
    alphas: tuple[float, ...] = (0.3, 0.5, 0.7, 0.75, 0.9),
    shrinkage_ms: tuple[float, ...] = (0.0, 10.0, 20.0, 40.0),
    min_possessions: int = 30,
    min_minutes: float = 90.0,
    exclude_goalkeepers: bool = True,
    lineups_dir: str | Path | None = None,
    include_significance: bool = False,
    n_boot: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Đánh giá độ nhạy 2 chiều theo (alpha, shrinkage_m) trên Set B với mu_global đóng băng từ Set A."""
    from xai_football.evaluation.significance import (
        compare_dependent_correlations,
        holm_adjust,
        summarize_spearman_with_ci,
    )

    rows = []
    ref_cols_drop = [
        c for c in ["player_name", "team_name", "minutes_played"] if c in ref_b.columns
    ]
    ref_clean = ref_b.drop(columns=ref_cols_drop)
    team_lookup = (
        ref_b[["player_id", "team_name"]].drop_duplicates("player_id")
        if "team_name" in ref_b.columns
        else None
    )

    for m_val in shrinkage_ms:
        xa = apply_xai_shrinkage(xai_raw_a, shrinkage_m=m_val, min_possessions=min_possessions)
        mu_freeze = xa.attrs.get("mu_global")
        xb = apply_xai_shrinkage(
            xai_raw_b,
            shrinkage_m=m_val,
            min_possessions=min_possessions,
            global_mean_override=mu_freeze,
        )
        for alpha_val in alphas:
            hc = compute_hybrid_centrality(
                centrality_df=cent_b,
                xai_player_df=xb,
                alpha=alpha_val,
                centrality_col="betweenness",
                xai_col="mean_importance",
                exclude_goalkeepers=exclude_goalkeepers,
                lineups_dir=lineups_dir,
                minutes_df=minutes_b,
                min_minutes=min_minutes,
            )
            merged = pd.merge(hc, ref_clean, on="player_id", how="inner").drop_duplicates(
                "player_id"
            )
            if len(merged) < 10:
                continue
            rho_xt, _ = (
                spearmanr(merged["hybrid_centrality"], merged["xt_per_90"])
                if "xt_per_90" in merged
                else (np.nan, np.nan)
            )
            rho_xt_c, _ = (
                spearmanr(merged["rank_centrality"], merged["xt_per_90"])
                if "xt_per_90" in merged
                else (np.nan, np.nan)
            )
            rho_xa, _ = (
                spearmanr(merged["hybrid_centrality"], merged["xA_per_90"])
                if "xA_per_90" in merged
                else (np.nan, np.nan)
            )
            rho_kp, _ = (
                spearmanr(merged["hybrid_centrality"], merged["key_passes_per_90"])
                if "key_passes_per_90" in merged
                else (np.nan, np.nan)
            )
            rho_ast, _ = (
                spearmanr(merged["hybrid_centrality"], merged["assists_per_90"])
                if "assists_per_90" in merged
                else (np.nan, np.nan)
            )
            row_2d = {
                "alpha": round(float(alpha_val), 2),
                "shrinkage_m": round(float(m_val), 1),
                "n_players": int(len(merged)),
                "mu_global_set_a": (round(float(mu_freeze), 6) if mu_freeze is not None else None),
                "spearman_xt90": round(float(rho_xt), 4),
                "gain_xt90": round(float(rho_xt - rho_xt_c), 4),
                "spearman_xa90": round(float(rho_xa), 4),
                "spearman_kp90": round(float(rho_kp), 4),
                "spearman_assists90": round(float(rho_ast), 4),
            }
            if include_significance:
                if "team_name" not in merged.columns and team_lookup is not None:
                    merged = pd.merge(merged, team_lookup, on="player_id", how="left")
                c_col = "team_name" if "team_name" in merged.columns else None
                if "xt_per_90" in merged.columns:
                    ci_xt = summarize_spearman_with_ci(
                        merged,
                        "hybrid_centrality",
                        "xt_per_90",
                        cluster_col=c_col,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    cmp_xt = compare_dependent_correlations(
                        merged,
                        "xt_per_90",
                        "hybrid_centrality",
                        "rank_centrality",
                        cluster_col=c_col,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    row_2d.update(
                        {
                            "xt90_fisher_ci95_low": ci_xt["fisher_ci95_low"],
                            "xt90_fisher_ci95_high": ci_xt["fisher_ci95_high"],
                            "xt90_team_ci95_low": ci_xt["team_ci95_low"],
                            "xt90_team_ci95_high": ci_xt["team_ci95_high"],
                            "gain_xt90_steiger_z": cmp_xt["steiger_z"],
                            "gain_xt90_steiger_p": cmp_xt["steiger_p"],
                            "gain_xt90_player_boot_p": cmp_xt["player_boot_p"],
                            "gain_xt90_team_boot_p": cmp_xt["team_boot_p"],
                        }
                    )
            rows.append(row_2d)
    df_2d = pd.DataFrame(rows)
    if include_significance and not df_2d.empty and "gain_xt90_steiger_p" in df_2d.columns:
        df_2d["gain_xt90_steiger_p_holm"] = [
            round(float(v), 4) if not np.isnan(v) else float("nan")
            for v in holm_adjust(df_2d["gain_xt90_steiger_p"].tolist())
        ]
        df_2d["gain_xt90_player_boot_p_holm"] = [
            round(float(v), 4) if not np.isnan(v) else float("nan")
            for v in holm_adjust(df_2d["gain_xt90_player_boot_p"].tolist())
        ]
    return df_2d


def compute_position_stratification(eval_df: pd.DataFrame, pos_df: pd.DataFrame) -> pd.DataFrame:
    """Phân tầng tương quan Hybrid Centrality theo nhóm vị trí DF / MF / FW."""
    if eval_df.empty or pos_df.empty or "position_group" not in pos_df.columns:
        return pd.DataFrame()
    merged = pd.merge(
        eval_df,
        pos_df[["player_id", "dominant_position", "position_group"]].drop_duplicates("player_id"),
        on="player_id",
        how="inner",
    )
    rows = []
    for grp_name in ["DF", "MF", "FW"]:
        sub = merged[merged["position_group"] == grp_name]
        if len(sub) < 10:
            continue
        rho_xt, _ = (
            spearmanr(sub["hybrid_centrality"], sub["xt_per_90"])
            if "xt_per_90" in sub
            else (np.nan, np.nan)
        )
        rho_c_xt, _ = (
            spearmanr(sub["rank_centrality"], sub["xt_per_90"])
            if "xt_per_90" in sub
            else (np.nan, np.nan)
        )
        rho_xa, _ = (
            spearmanr(sub["hybrid_centrality"], sub["xA_per_90"])
            if "xA_per_90" in sub
            else (np.nan, np.nan)
        )
        rho_kp, _ = (
            spearmanr(sub["hybrid_centrality"], sub["key_passes_per_90"])
            if "key_passes_per_90" in sub
            else (np.nan, np.nan)
        )
        rho_xai_kp, _ = (
            spearmanr(sub["rank_xai"], sub["key_passes_per_90"])
            if "key_passes_per_90" in sub
            else (np.nan, np.nan)
        )
        rows.append(
            {
                "position_group": grp_name,
                "n_players": int(len(sub)),
                "mean_rank_centrality": round(float(sub["rank_centrality"].mean()), 4),
                "mean_rank_xai": round(float(sub["rank_xai"].mean()), 4),
                "mean_hybrid": round(float(sub["hybrid_centrality"].mean()), 4),
                "hc_spearman_xt90": round(float(rho_xt), 4),
                "cent_spearman_xt90": round(float(rho_c_xt), 4),
                "gain_xt90": round(float(rho_xt - rho_c_xt), 4),
                "hc_spearman_xa90": round(float(rho_xa), 4),
                "hc_spearman_kp90": round(float(rho_kp), 4),
                "pure_xai_spearman_kp90": round(float(rho_xai_kp), 4),
            }
        )
    return pd.DataFrame(rows)


def compute_hybrid_spearman_and_baseline_significance(
    eval_df: pd.DataFrame,
    baseline_variants: Sequence[tuple[str, pd.DataFrame, str]],
    metrics: Sequence[str] = ("xt_per_90", "xA_per_90", "key_passes_per_90", "assists_per_90"),
    *,
    cluster_col: str | None = "team_name",
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kiểm định tương quan phụ thuộc (Steiger Z + bootstrap) cho Hybrid và toàn bộ baseline."""
    from xai_football.evaluation.significance import (
        compare_dependent_correlations,
        holm_adjust,
        summarize_spearman_with_ci,
    )

    # 1. Cặp chính: Hybrid vs Pure Centrality vs Pure XAI trên tất cả target
    pairs = [
        ("hybrid_vs_centrality", "hybrid_centrality", "rank_centrality"),
        ("hybrid_vs_pure_xai", "hybrid_centrality", "rank_xai"),
        ("centrality_vs_pure_xai", "rank_centrality", "rank_xai"),
    ]
    main_rows: list[dict[str, Any]] = []
    for m in metrics:
        if m not in eval_df.columns:
            continue
        for p_name, col_a, col_b in pairs:
            if col_a not in eval_df.columns or col_b not in eval_df.columns:
                continue
            res = compare_dependent_correlations(
                eval_df,
                m,
                col_a,
                col_b,
                cluster_col=cluster_col,
                n_boot=n_boot,
                seed=seed,
            )
            main_rows.append({"comparison": p_name, "metric": m, **res})

    if main_rows:
        for pair_key in {r["comparison"] for r in main_rows}:
            idx_list = [i for i, r in enumerate(main_rows) if r["comparison"] == pair_key]
            st_h = holm_adjust([main_rows[i]["steiger_p"] for i in idx_list])
            pl_h = holm_adjust([main_rows[i]["player_boot_p"] for i in idx_list])
            tm_h = holm_adjust([main_rows[i]["team_boot_p"] for i in idx_list])
            for i, sh, ph, th in zip(idx_list, st_h, pl_h, tm_h, strict=True):
                main_rows[i]["steiger_p_holm"] = (
                    round(float(sh), 4) if not np.isnan(sh) else float("nan")
                )
                main_rows[i]["player_boot_p_holm"] = (
                    round(float(ph), 4) if not np.isnan(ph) else float("nan")
                )
                main_rows[i]["team_boot_p_holm"] = (
                    round(float(th), 4) if not np.isnan(th) else float("nan")
                )
                main_rows[i]["significant_steiger_holm"] = bool(not np.isnan(sh) and sh < 0.05)

    # 2. Tất cả các baseline trong baseline_variants: single CI + so sánh với Betweenness & Hybrid
    base_rows: list[dict[str, Any]] = []
    ref_cols = [c for c in ("rank_centrality", "hybrid_centrality") if c in eval_df.columns]
    ref_rename = {c: f"__ref_{c}" for c in ref_cols}
    if cluster_col and cluster_col in eval_df.columns:
        ref_rename[cluster_col] = f"__ref_{cluster_col}"
    ref_src = eval_df[["player_id", *ref_rename]].rename(columns=ref_rename)

    for var_name, df_src, col_val in baseline_variants:
        if col_val not in df_src.columns or "player_id" not in df_src.columns:
            continue
        merged = df_src.merge(ref_src, on="player_id", how="inner")
        c_use = (
            f"__ref_{cluster_col}"
            if cluster_col and f"__ref_{cluster_col}" in merged.columns
            else (cluster_col if cluster_col and cluster_col in merged.columns else None)
        )
        for m in metrics:
            if m not in merged.columns:
                continue
            ci_res = summarize_spearman_with_ci(
                merged, col_val, m, cluster_col=c_use, n_boot=n_boot, seed=seed
            )
            row_b: dict[str, Any] = {"variant": var_name, "metric": m, **ci_res}
            for r_col in ref_cols:
                tag = "vs_betweenness" if r_col == "rank_centrality" else "vs_hybrid"
                if col_val == r_col and len(merged) == len(eval_df):
                    row_b[f"diff_{tag}"] = 0.0
                    row_b[f"steiger_p_{tag}"] = 1.0
                    row_b[f"player_boot_p_{tag}"] = 1.0
                    row_b[f"team_boot_p_{tag}"] = 1.0
                else:
                    cmp_r = compare_dependent_correlations(
                        merged,
                        m,
                        col_val,
                        f"__ref_{r_col}",
                        cluster_col=c_use,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    row_b[f"diff_{tag}"] = cmp_r["delta_rho"]
                    row_b[f"steiger_z_{tag}"] = cmp_r["steiger_z"]
                    row_b[f"steiger_p_{tag}"] = cmp_r["steiger_p"]
                    row_b[f"player_ci95_low_{tag}"] = cmp_r["player_ci95_low"]
                    row_b[f"player_ci95_high_{tag}"] = cmp_r["player_ci95_high"]
                    row_b[f"player_boot_p_{tag}"] = cmp_r["player_boot_p"]
                    row_b[f"team_boot_p_{tag}"] = cmp_r["team_boot_p"]
            base_rows.append(row_b)

    if base_rows:
        for m in metrics:
            idx_m = [i for i, r in enumerate(base_rows) if r["metric"] == m]
            if not idx_m:
                continue
            for tag in ("vs_betweenness", "vs_hybrid"):
                p_col = f"steiger_p_{tag}"
                if all(p_col in base_rows[i] for i in idx_m):
                    adj = holm_adjust([base_rows[i][p_col] for i in idx_m])
                    for i, ph in zip(idx_m, adj, strict=True):
                        base_rows[i][f"steiger_p_holm_{tag}"] = (
                            round(float(ph), 4) if not np.isnan(ph) else float("nan")
                        )

    return pd.DataFrame(main_rows), pd.DataFrame(base_rows)


def compute_position_stratification_significance(
    eval_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    metrics: Sequence[str] = ("xt_per_90", "xA_per_90", "key_passes_per_90", "assists_per_90"),
    *,
    cluster_col: str | None = "team_name",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Kiểm định 95% CI + Steiger Z + bootstrap cho phân tầng vị trí (DF/MF/FW)."""
    from xai_football.evaluation.significance import (
        compare_dependent_correlations,
        holm_adjust,
        summarize_spearman_with_ci,
    )

    if eval_df.empty or pos_df.empty or "position_group" not in pos_df.columns:
        return pd.DataFrame()
    merged = pd.merge(
        eval_df,
        pos_df[["player_id", "dominant_position", "position_group"]].drop_duplicates("player_id"),
        on="player_id",
        how="inner",
    )
    rows: list[dict[str, Any]] = []
    for grp_name in ("DF", "MF", "FW"):
        sub = merged[merged["position_group"] == grp_name]
        if len(sub) < 10:
            continue
        c_use = cluster_col if cluster_col and cluster_col in sub.columns else None
        for m in metrics:
            if m not in sub.columns:
                continue
            s_hc = summarize_spearman_with_ci(
                sub, "hybrid_centrality", m, cluster_col=c_use, n_boot=n_boot, seed=seed
            )
            s_c = summarize_spearman_with_ci(
                sub, "rank_centrality", m, cluster_col=c_use, n_boot=n_boot, seed=seed
            )
            s_x = summarize_spearman_with_ci(
                sub, "rank_xai", m, cluster_col=c_use, n_boot=n_boot, seed=seed
            )
            d_hc = compare_dependent_correlations(
                sub,
                m,
                "hybrid_centrality",
                "rank_centrality",
                cluster_col=c_use,
                n_boot=n_boot,
                seed=seed,
            )
            d_hx = compare_dependent_correlations(
                sub, m, "hybrid_centrality", "rank_xai", cluster_col=c_use, n_boot=n_boot, seed=seed
            )
            rows.append(
                {
                    "position_group": grp_name,
                    "metric": m,
                    "n_players": int(len(sub)),
                    "hc_rho": s_hc["spearman_rho"],
                    "hc_fisher_ci95_low": s_hc["fisher_ci95_low"],
                    "hc_fisher_ci95_high": s_hc["fisher_ci95_high"],
                    "hc_team_ci95_low": s_hc["team_ci95_low"],
                    "hc_team_ci95_high": s_hc["team_ci95_high"],
                    "cent_rho": s_c["spearman_rho"],
                    "pure_xai_rho": s_x["spearman_rho"],
                    "gain_vs_centrality": d_hc["delta_rho"],
                    "gain_steiger_z": d_hc["steiger_z"],
                    "gain_steiger_p": d_hc["steiger_p"],
                    "gain_player_boot_p": d_hc["player_boot_p"],
                    "gain_team_boot_p": d_hc["team_boot_p"],
                    "diff_vs_pure_xai": d_hx["delta_rho"],
                    "diff_xai_steiger_p": d_hx["steiger_p"],
                    "diff_xai_player_boot_p": d_hx["player_boot_p"],
                }
            )
    if rows:
        for m in metrics:
            idx_m = [i for i, r in enumerate(rows) if r["metric"] == m]
            for p_col, h_col in (
                ("gain_steiger_p", "gain_steiger_p_holm"),
                ("gain_player_boot_p", "gain_player_boot_p_holm"),
            ):
                adj = holm_adjust([rows[i][p_col] for i in idx_m])
                for i, ph in zip(idx_m, adj, strict=True):
                    rows[i][h_col] = round(float(ph), 4) if not np.isnan(ph) else float("nan")
    return pd.DataFrame(rows)
