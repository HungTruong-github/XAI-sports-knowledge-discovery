"""Bước 1-2 và Bước 4 — Thu thập, tiền xử lý, gán nhãn và chia tập dữ liệu.

Module:
    collect.py       Tải dữ liệu từ StatsBomb Open Data (competitions/matches/
                     events/lineups), lưu JSON thô theo
                     data/raw/{competition_id}/{season_id}/{match_id}.json và sinh
                     manifest checksum nguồn dữ liệu.
    canonicalize.py  Chuyển raw JSON thành canonical event representation,
                     lưu vào data/interim/<run_name>/events.parquet.
    possession.py    Trích xuất possession sequence từ event data (Bước 2.1).
    clean.py         Làm sạch: loại possession quá ngắn, hiệp phụ, thiếu tọa độ
                     (Bước 2.2); kiểm định hệ tọa độ sân 120x80 (Bước 2.4).
    labeling.py      Gán nhãn nhị phân possession -> sút/bàn thắng (Bước 2.3),
                     chốt chính thức `possession_level` + `shot` theo Quyết định 0001.
    validation.py    Các phép kiểm tra tính toàn vẹn dữ liệu Bước 1-2.
    splits.py        Chia train/val/test theo TRẬN ĐẤU (Bước 4) — chống rò rỉ.
"""

from xai_football.data.collect import (
    build_data_provenance_manifest,
    download_all,
    download_competition,
    get_dataset_checksum_summary,
    list_competitions,
    resolve_competitions,
    save_data_provenance_manifest,
    verify_data_provenance_manifest,
)
from xai_football.data.splits import (
    compute_match_stats,
    load_match_splits,
    make_stratified_match_split,
    save_match_splits,
    summarize_splits,
    validate_splits,
)

__all__ = [
    "build_data_provenance_manifest",
    "compute_match_stats",
    "download_all",
    "download_competition",
    "get_dataset_checksum_summary",
    "list_competitions",
    "load_match_splits",
    "make_stratified_match_split",
    "resolve_competitions",
    "save_data_provenance_manifest",
    "save_match_splits",
    "summarize_splits",
    "validate_splits",
    "verify_data_provenance_manifest",
]
