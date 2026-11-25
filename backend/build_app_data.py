"""Sinh dữ liệu phục vụ ứng dụng web từ kết quả kiểm thử ngoài La Liga.

Chạy MỘT lần sau scripts/16_evaluate_cross_league_all_seeds.py:
    python backend/build_app_data.py

Không huấn luyện gì. Chỉ:
    - gom siêu dữ liệu trận / đội / cầu thủ (StatsBomb Open Data),
    - ghép xác suất dự đoán của 20 mô hình EPL vào từng possession La Liga,
    - tính sẵn giải thích occlusion (bỏ từng đường chuyền) cho mô hình mặc định,
    - tự kiểm tính nhất quán (tỉ số trận, số đồ thị, xác suất tính lại).

Đầu ra: data/processed/cross_league_laliga/app/
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))

from app.config import DEFAULT_MODEL, DEFAULT_SEED, SETTINGS  # noqa: E402
from app.inference import ModelZoo, occlusion_batch  # noqa: E402

from xai_football.graphs.dataset import load_graphs  # noqa: E402

MATCH_META = ROOT / "data/external/laliga_matches.json"


def fetch_match_meta() -> list[dict]:
    """Siêu dữ liệu 380 trận La Liga 2015/16 từ StatsBomb Open Data (ngày, vòng, tỉ số, sân)."""
    from statsbombpy import sb

    df = sb.matches(competition_id=11, season_id=27)
    rows = []
    for r in df.sort_values(["match_date", "match_id"]).itertuples():
        rows.append(
            {
                "match_id": int(r.match_id),
                "match_date": str(r.match_date)[:10],
                "kick_off": str(r.kick_off),
                "match_week": int(r.match_week),
                "home_team": r.home_team,
                "away_team": r.away_team,
                "home_score": int(r.home_score),
                "away_score": int(r.away_score),
                "stadium": None if pd.isna(r.stadium) else r.stadium,
                "referee": None if pd.isna(r.referee) else r.referee,
            }
        )
    return rows


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = SETTINGS.app_dir
    out.mkdir(parents=True, exist_ok=True)
    checks: dict[str, object] = {}

    graphs, index_df, feat = load_graphs(SETTINGS.processed_dir)
    pred = pd.read_parquet(SETTINGS.results_dir / "predictions_laliga.parquet")
    assert len(pred) == len(graphs) == len(index_df)
    assert (pred["match_id"].to_numpy() == index_df["match_id"].to_numpy()).all()
    assert (pred["possession_id"].to_numpy() == index_df["possession_id"].to_numpy()).all()

    events = pd.read_parquet(
        SETTINGS.interim_dir / "events.parquet",
        columns=[
            "match_id",
            "event_id",
            "event_index",
            "period",
            "minute",
            "second",
            "possession_id",
            "team_id",
            "team_name",
            "player_id",
            "player_name",
            "event_type",
            "x",
            "y",
            "shot_outcome",
            "shot_xg",
            "possession_team_id",
        ],
    )
    poss = pd.read_parquet(SETTINGS.interim_dir / "possessions.parquet")
    pe = pd.read_parquet(SETTINGS.interim_dir / "possession_events.parquet")

    # ------------------------------------------------------------------ đội
    team_df = events[["team_id", "team_name"]].drop_duplicates()
    assert team_df["team_id"].is_unique and len(team_df) == 20, "La Liga phải có đúng 20 đội"
    name_to_id = dict(zip(team_df["team_name"], team_df["team_id"].astype(int)))
    id_to_name = {v: k for k, v in name_to_id.items()}

    # ------------------------------------------------------------------ trận
    if not MATCH_META.exists():  # cần mạng một lần; sau đó dùng bản đã lưu
        MATCH_META.parent.mkdir(parents=True, exist_ok=True)
        MATCH_META.write_text(json.dumps(fetch_match_meta(), ensure_ascii=False), encoding="utf-8")
    meta = json.loads(MATCH_META.read_text(encoding="utf-8"))
    assert len(meta) == 380
    match_teams = events.groupby("match_id")["team_id"].unique().to_dict()
    shots_all = events[events["event_type"] == "Shot"]
    goals = (
        shots_all[shots_all["shot_outcome"] == "Goal"]
        .groupby(["match_id", "team_id"])
        .size()
        .to_dict()
    )
    own_for = (
        events[events["event_type"] == "Own Goal For"]
        .groupby(["match_id", "team_id"])
        .size()
        .to_dict()
    )
    n_poss = pred.groupby("match_id").size().to_dict()
    n_pos = pred.groupby("match_id")["y_true"].sum().to_dict()

    matches, score_mismatch = [], []
    for m in meta:
        mid = int(m["match_id"])
        h, a = name_to_id[m["home_team"]], name_to_id[m["away_team"]]
        assert set(map(int, match_teams[mid])) == {
            h,
            a,
        }, f"Đội trong events không khớp siêu dữ liệu trận {mid}"
        ev_h = goals.get((mid, h), 0) + own_for.get((mid, h), 0)
        ev_a = goals.get((mid, a), 0) + own_for.get((mid, a), 0)
        if (ev_h, ev_a) != (m["home_score"], m["away_score"]):
            score_mismatch.append(mid)
        matches.append(
            {
                "match_id": mid,
                "date": m["match_date"],
                "week": int(m["match_week"]),
                "stadium": m.get("stadium"),
                "home_id": h,
                "home": m["home_team"],
                "away_id": a,
                "away": m["away_team"],
                "home_score": int(m["home_score"]),
                "away_score": int(m["away_score"]),
                "n_possessions": int(n_poss.get(mid, 0)),
                "n_shot_possessions": int(n_pos.get(mid, 0)),
            }
        )
    matches.sort(key=lambda r: (r["date"], r["match_id"]))
    assert {r["match_id"] for r in matches} == set(
        pred["match_id"].unique()
    ), "Tập trận của đồ thị khác siêu dữ liệu"
    checks["matches"] = len(matches)
    checks["score_mismatch_vs_events"] = score_mismatch
    (out / "matches.json").write_text(json.dumps(matches, ensure_ascii=False), encoding="utf-8")

    # --------------------------------------------------------------- cầu thủ
    players: dict[int, dict] = {}
    teams_of: dict[int, set] = defaultdict(set)
    for f in sorted(SETTINGS.raw_dir.glob("*.lineups.json")):
        for team_name, plist in json.loads(f.read_text(encoding="utf-8")).items():
            for p in plist:
                pid = int(p["player_id"])
                players[pid] = {
                    "id": pid,
                    "name": p["player_name"],
                    "nickname": p.get("player_nickname") or p["player_name"],
                    "jersey": p.get("jersey_number"),
                }
                teams_of[pid].add(team_name)
    for pid, rec in players.items():
        rec["teams"] = sorted(teams_of[pid])
    graph_pids = {int(i) for g in graphs for i in g.player_ids.tolist()}
    missing = graph_pids - set(players)
    assert not missing, f"{len(missing)} cầu thủ trong đồ thị không có trong lineups"
    checks["players"] = len(players)
    (out / "players.json").write_text(
        json.dumps(list(players.values()), ensure_ascii=False), encoding="utf-8"
    )

    # ------------------------------------------------------------ possessions
    start = (
        pe.sort_values("event_index")
        .groupby(["match_id", "possession_id"])
        .agg(period=("period", "first"), minute=("minute", "first"), second=("second", "first"))
        .reset_index()
    )
    tab = pred.merge(start, on=["match_id", "possession_id"], how="left", validate="one_to_one")
    tab = tab.merge(
        poss[["match_id", "possession_id", "play_pattern", "has_goal", "n_shots", "n_passes"]],
        on=["match_id", "possession_id"],
        how="left",
        validate="one_to_one",
    )
    assert tab["period"].notna().all() and tab["play_pattern"].notna().all()
    assert (tab["match_id"].to_numpy() == pred["match_id"].to_numpy()).all()
    # Chỉ tính cú sút của CHÍNH đội đang kiểm soát bóng (đúng định nghĩa nhãn has_shot). Một số ít
    # possession của StatsBomb chứa cả cú sút của đối phương; chúng không thuộc pha bóng này.
    own_shots = shots_all[shots_all["team_id"] == shots_all["possession_team_id"]]
    xg = (
        own_shots.groupby(["match_id", "possession_id"])["shot_xg"]
        .max()
        .rename("max_xg")
        .reset_index()
    )
    tab = tab.merge(xg, on=["match_id", "possession_id"], how="left")
    tab.insert(0, "graph_idx", np.arange(len(tab)))
    # nhãn đồ thị phải trùng nhãn possession (có cú sút)
    has_shot = poss.set_index(["match_id", "possession_id"])["has_shot"]
    lab = (
        has_shot.reindex(pd.MultiIndex.from_frame(tab[["match_id", "possession_id"]]))
        .to_numpy()
        .astype(int)
    )
    assert (lab == tab["y_true"].to_numpy()).all(), "Nhãn đồ thị khác nhãn possession"
    tab.to_parquet(out / "possessions.parquet", index=False)

    n_own = own_shots.groupby(["match_id", "possession_id"]).size()
    key = pd.MultiIndex.from_frame(tab[["match_id", "possession_id"]])
    assert (
        (n_own.reindex(key).fillna(0).to_numpy() > 0).astype(int) == tab["y_true"].to_numpy()
    ).all(), "Cú sút hiển thị không khớp nhãn"
    checks["possessions_with_opponent_shot_excluded"] = int(
        shots_all[shots_all["team_id"] != shots_all["possession_team_id"]][
            ["match_id", "possession_id"]
        ]
        .drop_duplicates()
        .shape[0]
    )
    shots = own_shots[
        [
            "match_id",
            "possession_id",
            "team_id",
            "player_id",
            "player_name",
            "minute",
            "second",
            "x",
            "y",
            "shot_outcome",
            "shot_xg",
            "event_index",
        ]
    ].copy()
    shots["player_id"] = shots["player_id"].astype(int)
    shots.to_parquet(out / "shots.parquet", index=False)

    # ------------------------------------- occlusion cho mô hình mặc định
    zoo = ModelZoo(SETTINGS)
    model = zoo.get(DEFAULT_MODEL, DEFAULT_SEED)
    col = f"{DEFAULT_MODEL}_s{DEFAULT_SEED}"
    rows, max_diff = [], 0.0
    for i, g in enumerate(graphs):
        base, drops = occlusion_batch(model, g)
        max_diff = max(max_diff, abs(base - float(pred[col].iat[i])))
        for k, d in enumerate(drops):
            rows.append((i, k, d))
        if (i + 1) % 10000 == 0:
            print(f"  occlusion {i + 1}/{len(graphs)}")
    occ = pd.DataFrame(rows, columns=["graph_idx", "edge_idx", "prob_without"])
    occ["prob_without"] = occ["prob_without"].astype(np.float32)
    occ.to_parquet(out / f"occlusion_{col}.parquet", index=False)
    checks["live_vs_batch_max_prob_diff"] = max_diff
    assert max_diff < 1e-4, f"Xác suất tính lại lệch {max_diff}"
    assert len(occ) == int(sum(g.edge_index.shape[1] for g in graphs))

    (out / "teams.json").write_text(
        json.dumps(
            [{"id": i, "name": n} for i, n in sorted(id_to_name.items(), key=lambda t: t[1])],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out / "meta.json").write_text(
        json.dumps(
            {
                "graphs": len(graphs),
                "positives": int(pred["y_true"].sum()),
                "feature_names": feat,
                "default_model": DEFAULT_MODEL,
                "default_seed": DEFAULT_SEED,
                "checks": checks,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
