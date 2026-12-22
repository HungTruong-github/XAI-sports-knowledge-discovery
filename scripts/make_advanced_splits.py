"""Tạo phân chia trận đấu nâng cao cho RQ3 (Hybrid Set A/B & Cross-fitting nội bộ Set A).

Tham chiếu:
- docs/decisions/0002-cong-thuc-hybrid-centrality.md (Quyết định D15)
- docs/decisions/0006-giao-thuc-xai.md (Quyết định D11)
Đầu ra:
- data/splits/hybrid_AB_split.json (Set A / Set B stratified match-level, seed 42)
- data/splits/set_a_crossfit_5fold.json (5-fold match-level cross-fitting chỉ trong Set A)
- results/tables/official/split_protocols_overview.csv
- results/tables/official/split_protocols_checks.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from xai_football.data.splits import compute_protocol_overlap, load_match_splits  # noqa: E402
from xai_football.data.validation import has_critical_failure, run_all_checks  # noqa: E402
from xai_football.utils.io import save_atomic_csv  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402

logger = get_logger("advanced_splits")


def main() -> int:
    poss_path = Path("data/interim/official/possessions.parquet")
    if not poss_path.exists():
        logger.error("Không tìm thấy tệp %s", poss_path)
        return 1

    poss_df = pd.read_parquet(poss_path)
    # Tính tỷ lệ cú sút của từng trận đấu
    match_stats = poss_df.groupby("match_id")["has_shot"].agg(["count", "mean"]).reset_index()
    match_stats.columns = ["match_id", "n_possessions", "shot_rate"]
    match_stats = match_stats.sort_values(by="match_id").reset_index(drop=True)

    n_matches = len(match_stats)
    logger.info("Tổng số trận đấu: %d", n_matches)

    # Phân thành 5 nhóm quantile theo shot_rate để phân tầng cân bằng
    match_stats["strata"] = pd.qcut(match_stats["shot_rate"], q=5, labels=False)

    out_dir = Path("data/splits")
    out_dir.mkdir(parents=True, exist_ok=True)

    skf_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    match_ids = match_stats["match_id"].values
    strata = match_stats["strata"].values

    # 1. Tạo Hybrid Set A / Set B split (Quyết định D15)
    skf_2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    set_a_idx, set_b_idx = next(skf_2.split(match_ids, strata))

    set_a_matches = sorted([int(m) for m in match_ids[set_a_idx]])
    set_b_matches = sorted([int(m) for m in match_ids[set_b_idx]])

    assert len(set_a_matches) == 190, f"Set A phải có 190 trận, thực tế: {len(set_a_matches)}"
    assert len(set_b_matches) == 190, f"Set B phải có 190 trận, thực tế: {len(set_b_matches)}"
    assert set(set_a_matches).isdisjoint(set(set_b_matches)), "Set A và Set B không được giao nhau!"

    hybrid_dict = {
        "description": "Set A (tuning alpha, fitting xT) and Set B (evaluation) split per Decision D15",
        "n_matches": n_matches,
        "seed": 42,
        "set_a": {
            "purpose": "Học tham số alpha của Hybrid Centrality và huấn luyện mô hình xT",
            "n_matches": len(set_a_matches),
            "matches": set_a_matches,
        },
        "set_b": {
            "purpose": "Đánh giá độc lập chất lượng Hybrid Centrality và các độ đo tham chiếu",
            "n_matches": len(set_b_matches),
            "matches": set_b_matches,
        },
    }

    hybrid_path = out_dir / "hybrid_AB_split.json"
    with open(hybrid_path, "w", encoding="utf-8") as f:
        json.dump(hybrid_dict, f, indent=2)
    logger.info("Đã lưu hybrid A/B split vào %s", hybrid_path)

    # 3. Tạo phân chia 5-fold cross-fitting NỘI BỘ tập Set A (D15, D16)
    set_a_sub = (
        match_stats[match_stats["match_id"].isin(set_a_matches)]
        .sort_values(by="match_id")
        .reset_index(drop=True)
    )
    a_mids = set_a_sub["match_id"].values
    a_strata = set_a_sub["strata"].values

    set_a_crossfit_dict = {
        "description": "5-fold match-level stratified cross-fitting split strictly WITHIN Set A (190 matches)",
        "n_matches": len(set_a_matches),
        "seed": 42,
        "folds": {},
    }

    for fold_idx, (train_idx, val_idx) in enumerate(skf_5.split(a_mids, a_strata)):
        fold_train = [int(m) for m in a_mids[train_idx]]
        fold_val = [int(m) for m in a_mids[val_idx]]
        set_a_crossfit_dict["folds"][f"fold_{fold_idx + 1}"] = {
            "train_matches": fold_train,
            "test_matches": fold_val,
            "n_train": len(fold_train),
            "n_test": len(fold_val),
        }

    set_a_crossfit_path = out_dir / "set_a_crossfit_5fold.json"
    with open(set_a_crossfit_path, "w", encoding="utf-8") as f:
        json.dump(set_a_crossfit_dict, f, indent=2)
    logger.info("Đã lưu Set A internal crossfit split vào %s", set_a_crossfit_path)

    legacy_cf = out_dir / "crossfit_5fold.json"
    if legacy_cf.exists():
        legacy_cf.unlink()
        logger.info("Đã xóa split 380 trận cũ: %s", legacy_cf)

    tables_dir = Path("results/tables/official")
    tables_dir.mkdir(parents=True, exist_ok=True)
    events_path = Path("data/interim/official/events.parquet")
    events_df = (
        pd.read_parquet(events_path, columns=["match_id", "team_id"])
        if events_path.exists()
        else None
    )
    splits = load_match_splits(out_dir)
    overview_df, checks = compute_protocol_overlap(
        splits=splits,
        ab_split=hybrid_dict,
        set_a_crossfit=set_a_crossfit_dict,
        events_df=events_df,
    )
    save_atomic_csv(overview_df, tables_dir / "split_protocols_overview.csv")
    checks_df = run_all_checks(checks)
    save_atomic_csv(checks_df, tables_dir / "split_protocols_checks.csv")
    print("\n=== ĐỐI CHIẾU HAI GIAO THỨC CHIA TRẬN ===")
    print(overview_df.to_string(index=False))
    print("\n=== KIỂM TOÁN GIAO THỨC ===")
    print(checks_df.to_string(index=False))
    return 1 if has_critical_failure(checks_df) else 0


if __name__ == "__main__":
    raise SystemExit(main())
