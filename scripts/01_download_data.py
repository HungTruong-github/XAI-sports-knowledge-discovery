"""Bước 1 — Tải dữ liệu thô từ StatsBomb Open Data và sinh manifest nguồn gốc.

Cách dùng:
    python scripts/01_download_data.py                                      # tải theo configs/data.yaml
    python scripts/01_download_data.py --config configs/data_cross_league_laliga.yaml --workers 4
    python scripts/01_download_data.py --limit-matches 5                    # chạy thử 5 trận
    python scripts/01_download_data.py --list-competitions                  # xem kho có gì
    python scripts/01_download_data.py --provenance-only                    # cập nhật manifest SHA-256

Đầu ra:
    data/raw/{competition_id}/{season_id}/{match_id}.json
    data/raw/{competition_id}/{season_id}/{match_id}.lineups.json
    results/tables/<run_name>/collection_report.csv
    results/metadata/official/data_provenance_manifest.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from xai_football.data.collect import (  # noqa: E402
    download_all,
    list_competitions,
    save_data_provenance_manifest,
)
from xai_football.utils.io import load_yaml, save_atomic_csv  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402
from xai_football.utils.paths import get_run_name, get_tables_dir  # noqa: E402

logger = get_logger("download")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="data.yaml", help="Tệp cấu hình (mặc định: configs/data.yaml)"
    )
    parser.add_argument(
        "--limit-matches",
        type=int,
        default=None,
        help="Chỉ tải N trận đầu mỗi giải — dùng để chạy thử",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Số luồng tải đồng thời cho mỗi giải đấu (mặc định: 1)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Tải lại cả những trận đã có sẵn trong data/raw"
    )
    parser.add_argument(
        "--list-competitions",
        action="store_true",
        help="Chỉ in danh sách giải-mùa có trong kho rồi thoát",
    )
    parser.add_argument(
        "--provenance-only",
        action="store_true",
        help="Không gọi API; chỉ cập nhật manifest checksum dữ liệu từ tệp hiện có",
    )
    parser.add_argument(
        "--no-provenance",
        action="store_true",
        help="Bỏ qua bước cập nhật data_provenance_manifest.json sau khi tải",
    )
    args = parser.parse_args()

    if args.list_competitions:
        df = list_competitions()
        cols = ["competition_id", "season_id", "competition_name", "season_name"]
        print(df[cols].to_string(index=False))
        print(f"\nTổng: {len(df)} cặp giải-mùa")
        return 0

    if args.provenance_only:
        _, manifest_path = save_data_provenance_manifest()
        print(f"Đã ghi manifest nguồn gốc dữ liệu: {manifest_path}")
        return 0

    reports = download_all(
        config_path=args.config,
        limit_matches=args.limit_matches,
        overwrite=args.overwrite,
        workers=args.workers,
    )

    config = load_yaml(args.config)
    table = pd.DataFrame([r.as_row() for r in reports])
    out_dir = get_tables_dir(config)
    out_path = out_dir / "collection_report.csv"
    save_atomic_csv(table, out_path, index=False)

    print()
    print(table.to_string(index=False))
    print(f"\nĐã ghi: {out_path}")

    if not args.no_provenance and args.limit_matches is None and get_run_name(config) != "pilot":
        _, manifest_path = save_data_provenance_manifest()
        print(f"Đã cập nhật manifest nguồn gốc dữ liệu: {manifest_path}")

    failed = {r.competition_name: r.failed_match_ids for r in reports if r.failed_match_ids}
    if failed:
        logger.warning("Các trận tải lỗi: %s", failed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
