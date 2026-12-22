"""Module tính toán số phút thi đấu và các chỉ số tấn công cơ bản (xA, Key Passes, Assists).

Dữ liệu nguồn:
- Lineups: data/raw/2/27/*.lineups.json (thời gian ra sân chính xác từng cầu thủ)
- Events: data/interim/official/events.parquet (các sự kiện đường chuyền và cú sút)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from xai_football.utils.logging import get_logger

logger = get_logger("player_stats")


def _parse_time_str(t_str: str | None, default_val: float = 90.0) -> float:
    """Chuyển đổi chuỗi thời gian 'MM:SS' sang số phút thực (float)."""
    if t_str is None or pd.isna(t_str):
        return default_val
    try:
        parts = str(t_str).strip().split(":")
        if len(parts) == 2:
            return float(parts[0]) + float(parts[1]) / 60.0
        elif len(parts) == 3:
            return float(parts[0]) * 60.0 + float(parts[1]) + float(parts[2]) / 60.0
        return float(parts[0])
    except Exception:
        return default_val


def compute_player_minutes(
    lineups_dir: Path | str = "data/raw/2/27",
    match_ids: set[int] | None = None,
    return_match_level: bool = False,
) -> pd.DataFrame:
    """Tính tổng số phút thi đấu của từng cầu thủ từ các tệp *.lineups.json.

    Args:
        lineups_dir: Thư mục chứa các tệp lineups json của mùa giải.
        match_ids: Tập match_id cần lọc (nếu None, tính toàn bộ 380 trận).
        return_match_level: Nếu True, trả về chi tiết từng trận [match_id, player_id, minutes, is_goalkeeper].

    Returns:
        DataFrame: [player_id, player_name, team_name, minutes_played, match_count, is_goalkeeper]
    """
    p_dir = Path(lineups_dir)
    lineup_files = list(p_dir.glob("*.lineups.json"))
    if not lineup_files:
        logger.warning("Không tìm thấy tệp lineup nào tại %s", p_dir)
        cols = (
            ["match_id", "player_id", "minutes", "is_goalkeeper"]
            if return_match_level
            else [
                "player_id",
                "player_name",
                "team_name",
                "minutes_played",
                "match_count",
                "is_goalkeeper",
            ]
        )
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []

    for fpath in lineup_files:
        try:
            mid = int(fpath.stem.split(".")[0])
        except ValueError:
            continue

        if match_ids is not None and mid not in match_ids:
            continue

        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("Lỗi đọc tệp %s: %s", fpath, exc)
            continue

        # Lineup json có định dạng dict: {team_name: [players...]}
        for team_name, players in data.items():
            if not isinstance(players, list):
                continue
            for p in players:
                pid = p.get("player_id")
                pname = p.get("player_name")
                positions = p.get("positions", [])
                if not pid or not positions:
                    continue

                total_p_mins = 0.0
                is_gk = any(
                    pos.get("position") == "Goalkeeper" or pos.get("position_id") == 1
                    for pos in positions
                )
                for pos in positions:
                    t_from = _parse_time_str(pos.get("from"), default_val=0.0)
                    t_to = _parse_time_str(pos.get("to"), default_val=90.0)
                    # Cầu thủ vào sân ở phút bù giờ (from >= 90.0) và thi đấu đến hết trận (to is None)
                    if pos.get("to") is None and t_from >= 90.0:
                        t_to = max(t_from + 1.0, 95.0)
                    duration = max(0.0, t_to - t_from)
                    total_p_mins += duration

                if total_p_mins > 0.0:
                    rows.append(
                        {
                            "match_id": mid,
                            "team_name": team_name,
                            "player_id": int(pid),
                            "player_name": pname,
                            "minutes": total_p_mins,
                            "is_goalkeeper": is_gk,
                        }
                    )

    if not rows:
        return pd.DataFrame(
            columns=[
                "player_id",
                "player_name",
                "team_name",
                "minutes_played",
                "match_count",
                "is_goalkeeper",
            ]
        )

    df = pd.DataFrame(rows)
    if return_match_level:
        return df

    # Tổng hợp theo duy nhất player_id để đảm bảo 1 dòng / 1 cầu thủ
    agg = (
        df.groupby("player_id")
        .agg(
            player_name=("player_name", "last"),
            team_name=("team_name", "last"),
            minutes_played=("minutes", "sum"),
            match_count=("match_id", "nunique"),
            is_goalkeeper=("is_goalkeeper", "any"),
        )
        .reset_index()
    )

    agg["minutes_played"] = np.round(agg["minutes_played"], 1)
    logger.info(
        "Đã tính số phút thi đấu cho %d cầu thủ trên %d trận", len(agg), df["match_id"].nunique()
    )
    return agg


def compute_player_reference_stats(
    events_df: pd.DataFrame | None = None,
    minutes_df: pd.DataFrame | None = None,
    match_ids: set[int] | None = None,
    cache_path: Path | str = "data/interim/official/player_reference_stats.parquet",
    raw_json_dir: Path | str = "data/raw/2/27",
) -> pd.DataFrame:
    """Trích xuất Key Passes, Assists và Expected Assists (xA) từ dữ liệu sự kiện.

    Sử dụng liên kết chính thức StatsBomb: `shot.key_pass_id` trỏ trực tiếp tới sự kiện Pass tương ứng.
    Nếu có tệp cache `player_reference_stats.parquet`, nạp trực tiếp để tối ưu tốc độ.
    Nếu không có, tự động trích xuất từ `data/raw/2/27/*.json` hoặc dữ liệu `events_df`.

    Args:
        events_df: Bảng sự kiện trận đấu dự phòng (events.parquet).
        minutes_df: Bảng số phút thi đấu của cầu thủ (từ compute_player_minutes).
        match_ids: Lọc tập trận đấu (vd: Set A hoặc Set B).
        cache_path: Đường dẫn tệp cache chứa thống kê sự kiện cấp trận.
        raw_json_dir: Thư mục chứa tệp JSON sự kiện gốc của StatsBomb.

    Returns:
        DataFrame: [player_id, player_name, team_name, minutes_played, key_passes, assists, xA, key_passes_per_90, xA_per_90]
    """
    # Nếu người dùng truyền events_df cụ thể (vd trong unit test), ưu tiên xử lý trực tiếp events_df
    if events_df is not None and not events_df.empty:
        df = events_df
        if match_ids is not None:
            df = df[df["match_id"].isin(match_ids)]

        kp_rows: list[dict[str, Any]] = []
        # Tối ưu hóa tốc độ: chỉ nhóm các possession thực sự có cú sút (loại bỏ >90% possession rỗng)
        shot_poss = df[df["event_type"] == "Shot"][["match_id", "possession_id"]].drop_duplicates()
        df_shots = pd.merge(df, shot_poss, on=["match_id", "possession_id"], how="inner")
        grouped = df_shots.groupby(["match_id", "possession_id"])
        for (_, _), group in grouped:
            shots = group[group["event_type"] == "Shot"].sort_values("event_index")
            if shots.empty:
                continue

            credited_pass_indices: set[int] = set()
            for _, shot in shots.iterrows():
                shot_idx = shot["event_index"]
                shot_xg = float(shot["shot_xg"]) if pd.notna(shot["shot_xg"]) else 0.0
                is_goal = shot.get("shot_outcome") == "Goal"

                prior_passes = group[
                    (group["event_index"] < shot_idx)
                    & (group["event_type"] == "Pass")
                    & (group["pass_outcome"].isna())
                    & (~group["event_index"].isin(credited_pass_indices))
                ]
                if not prior_passes.empty:
                    last_pass = prior_passes.iloc[-1]
                    pass_idx = int(last_pass["event_index"])
                    credited_pass_indices.add(pass_idx)
                    passer_id = last_pass.get("player_id")
                    passer_name = last_pass.get("player_name")
                    team_name = last_pass.get("team_name")

                    if pd.notna(passer_id):
                        kp_rows.append(
                            {
                                "player_id": int(passer_id),
                                "player_name": passer_name,
                                "team_name": team_name,
                                "key_passes": 1,
                                "assists": 1 if is_goal else 0,
                                "xA": shot_xg,
                            }
                        )

        if not kp_rows:
            kp_df = pd.DataFrame(
                columns=["player_id", "player_name", "team_name", "key_passes", "assists", "xA"]
            )
        else:
            kp_raw = pd.DataFrame(kp_rows)
            kp_df = (
                kp_raw.groupby("player_id")
                .agg(
                    player_name=("player_name", "last"),
                    team_name=("team_name", "last"),
                    key_passes=("key_passes", "sum"),
                    assists=("assists", "sum"),
                    xA=("xA", "sum"),
                )
                .reset_index()
            )
    else:
        # Khi không truyền events_df, nạp từ cache chính thức hoặc raw JSON
        c_path = Path(cache_path) if cache_path else None
        if c_path and c_path.exists():
            ref_match_df = pd.read_parquet(c_path)
            if match_ids is not None:
                ref_match_df = ref_match_df[ref_match_df["match_id"].isin(match_ids)]

            kp_df = (
                ref_match_df.groupby("player_id")
                .agg(
                    player_name=("player_name", "last"),
                    team_name=("team_name", "last"),
                    key_passes=("key_passes", "sum"),
                    assists=("assists", "sum"),
                    xA=("xA", "sum"),
                )
                .reset_index()
            )
        else:
            raw_dir = Path(raw_json_dir) if raw_json_dir else None
            json_files = (
                [p for p in raw_dir.glob("*.json") if not p.name.endswith(".lineups.json")]
                if raw_dir and raw_dir.exists()
                else []
            )
            if json_files:
                kp_records = []
                for p in json_files:
                    try:
                        mid = int(p.stem.split(".")[0])
                    except ValueError:
                        continue
                    if match_ids is not None and mid not in match_ids:
                        continue

                    try:
                        with open(p, encoding="utf-8") as f:
                            events = json.load(f)
                    except Exception:
                        continue

                    pass_map = {}
                    shots = []
                    for ev in events:
                        etype = ev.get("type", {}).get("name")
                        if etype == "Pass":
                            eid = ev.get("id")
                            pid = ev.get("player", {}).get("id")
                            pname = ev.get("player", {}).get("name")
                            tname = ev.get("team", {}).get("name")
                            if eid and pid:
                                pass_map[eid] = (pid, pname, tname)
                        elif etype == "Shot":
                            shots.append(ev)

                    for s in shots:
                        s_obj = s.get("shot", {})
                        kpid = s_obj.get("key_pass_id")
                        if kpid and kpid in pass_map:
                            pid, pname, tname = pass_map[kpid]
                            xg = float(s_obj.get("statsbomb_xg", 0.0))
                            is_goal = s_obj.get("outcome", {}).get("name") == "Goal"
                            kp_records.append(
                                {
                                    "match_id": mid,
                                    "player_id": int(pid),
                                    "player_name": pname,
                                    "team_name": tname,
                                    "key_passes": 1,
                                    "assists": 1 if is_goal else 0,
                                    "xA": xg,
                                }
                            )

                if kp_records:
                    ref_match_df = pd.DataFrame(kp_records)
                    if c_path is not None:
                        c_path.parent.mkdir(parents=True, exist_ok=True)
                        ref_match_df.to_parquet(c_path, index=False)
                    kp_df = (
                        ref_match_df.groupby("player_id")
                        .agg(
                            player_name=("player_name", "last"),
                            team_name=("team_name", "last"),
                            key_passes=("key_passes", "sum"),
                            assists=("assists", "sum"),
                            xA=("xA", "sum"),
                        )
                        .reset_index()
                    )
                else:
                    kp_df = pd.DataFrame(
                        columns=[
                            "player_id",
                            "player_name",
                            "team_name",
                            "key_passes",
                            "assists",
                            "xA",
                        ]
                    )
            else:
                kp_df = pd.DataFrame(
                    columns=["player_id", "player_name", "team_name", "key_passes", "assists", "xA"]
                )

    # Ghép với số phút thi đấu nếu có
    if minutes_df is not None and not minutes_df.empty:
        merged = pd.merge(minutes_df, kp_df, on="player_id", how="left")
        merged["player_name"] = merged["player_name_x"].combine_first(merged["player_name_y"])
        merged["team_name"] = merged["team_name_x"].combine_first(merged["team_name_y"])
        merged = merged.drop(
            columns=["player_name_x", "player_name_y", "team_name_x", "team_name_y"],
            errors="ignore",
        )
        merged["key_passes"] = merged["key_passes"].fillna(0).astype(int)
        merged["assists"] = merged["assists"].fillna(0).astype(int)
        merged["xA"] = np.round(merged["xA"].fillna(0.0), 3)

        # Tính per 90 (chỉ tính cho cầu thủ có >= 90 phút thi đấu để tránh mẫu nhỏ)
        mins = merged["minutes_played"]
        merged["key_passes_per_90"] = np.where(
            mins >= 90.0, np.round((merged["key_passes"] / mins) * 90.0, 3), 0.0
        )
        merged["assists_per_90"] = np.where(
            mins >= 90.0, np.round((merged["assists"] / mins) * 90.0, 3), 0.0
        )
        merged["xA_per_90"] = np.where(mins >= 90.0, np.round((merged["xA"] / mins) * 90.0, 3), 0.0)
        return (
            merged.drop_duplicates(subset=["player_id"])
            .sort_values(by="xA", ascending=False)
            .reset_index(drop=True)
        )

    return (
        kp_df.drop_duplicates(subset=["player_id"])
        .sort_values(by="xA", ascending=False)
        .reset_index(drop=True)
    )


def map_position_group(position_name: str | None) -> str:
    """Ánh xạ tên vị trí StatsBomb thành 4 nhóm chính: GK, DF, MF, FW."""
    if not position_name or not isinstance(position_name, str):
        return "OTHER"
    p = position_name.lower()
    if "goalkeeper" in p:
        return "GK"
    if "back" in p:
        return "DF"
    if "midfield" in p:
        return "MF"
    if "forward" in p or "wing" in p or "striker" in p:
        return "FW"
    return "OTHER"


def compute_player_position_groups(
    events_df: pd.DataFrame,
    match_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Xác định vị trí thi đấu chủ đạo (dominant_position) và nhóm vị trí (DF/MF/FW/GK) theo cầu thủ."""
    if events_df is None or events_df.empty or "position_name" not in events_df.columns:
        return pd.DataFrame(columns=["player_id", "dominant_position", "position_group"])
    df = events_df
    if match_ids is not None:
        df = df[df["match_id"].isin(match_ids)]
    sub = df[["player_id", "position_name"]].dropna()
    sub = sub[sub["position_name"].astype(str) != "Substitute"]
    if sub.empty:
        return pd.DataFrame(columns=["player_id", "dominant_position", "position_group"])

    counts = sub.groupby(["player_id", "position_name"]).size().reset_index(name="n")
    dom = counts.sort_values(["player_id", "n"], ascending=[True, False]).drop_duplicates(
        "player_id"
    )
    dom["player_id"] = dom["player_id"].astype(int)
    dom["dominant_position"] = dom["position_name"].astype(str)
    dom["position_group"] = dom["dominant_position"].map(map_position_group)
    return dom[["player_id", "dominant_position", "position_group"]].reset_index(drop=True)


def compute_player_tactical_metrics(
    events_df: pd.DataFrame,
    minutes_df: pd.DataFrame | None = None,
    match_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Tính các biến đếm chuyền bóng chiến thuật độc lập (tổng chuyền, progressive passes, final-third passes)."""
    cols = [
        "player_id",
        "total_passes",
        "total_passes_per_90",
        "progressive_passes",
        "progressive_passes_per_90",
        "final_third_passes",
        "final_third_passes_per_90",
    ]
    if events_df is None or events_df.empty:
        return pd.DataFrame(columns=cols)
    df = events_df
    if match_ids is not None:
        df = df[df["match_id"].isin(match_ids)]

    passes = df[
        (df["event_type"] == "Pass")
        & (df["pass_outcome"].isna())
        & (df["player_id"].notna())
        & (df["x"].notna())
        & (df["y"].notna())
        & (df["pass_end_x"].notna())
        & (df["pass_end_y"].notna())
    ].copy()
    if passes.empty:
        return pd.DataFrame(columns=cols)

    x0 = passes["x"].to_numpy(dtype=float)
    y0 = passes["y"].to_numpy(dtype=float)
    x1 = passes["pass_end_x"].to_numpy(dtype=float)
    y1 = passes["pass_end_y"].to_numpy(dtype=float)
    d_start = np.hypot(120.0 - x0, 40.0 - y0)
    d_end = np.hypot(120.0 - x1, 40.0 - y1)
    prog_mask = ((d_start - d_end) / np.maximum(d_start, 1e-6) >= 0.25) | (
        (x1 - x0 >= 10.0) & (x1 >= 60.0)
    )
    f3_mask = x1 >= 80.0

    passes["player_id"] = passes["player_id"].astype(int)
    passes["total_passes"] = 1
    passes["progressive_passes"] = prog_mask.astype(int)
    passes["final_third_passes"] = f3_mask.astype(int)

    agg = passes.groupby("player_id", as_index=False)[
        ["total_passes", "progressive_passes", "final_third_passes"]
    ].sum()
    if minutes_df is not None and not minutes_df.empty:
        agg = pd.merge(
            agg,
            minutes_df[["player_id", "minutes_played"]].drop_duplicates("player_id"),
            on="player_id",
            how="left",
        )
        mins = agg["minutes_played"].fillna(0.0)
        for col in ["total_passes", "progressive_passes", "final_third_passes"]:
            agg[f"{col}_per_90"] = np.where(
                mins >= 90.0, np.round((agg[col] / mins) * 90.0, 3), 0.0
            )
    else:
        for col in ["total_passes", "progressive_passes", "final_third_passes"]:
            agg[f"{col}_per_90"] = 0.0
    return agg[cols].reset_index(drop=True)
