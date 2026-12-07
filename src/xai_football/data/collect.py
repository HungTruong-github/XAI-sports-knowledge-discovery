"""Bước 1 — Thu thập dữ liệu và quản lý nguồn gốc (provenance/checksum) từ StatsBomb Open Data.

Tham chiếu: docs/Quy_trinh_XAI_Football.md (Mục 1) và docs/Nguon_du_lieu_XAI_Football.md.

Nguyên tắc:
  - Lưu nguyên JSON gốc theo cấu trúc `data/raw/{competition_id}/{season_id}/{match_id}.json`
    và `{match_id}.lineups.json` để truy vết đầy đủ và không cần gọi lại API.
  - Ghi nhận báo cáo thu thập (`collection_report.csv`) và manifest mã băm SHA-256
    (`results/metadata/official/data_provenance_manifest.json`) kèm phiên bản `statsbombpy`
    và thời điểm snapshot của tập JSON thô.
  - Số trận thực tế luôn đọc trực tiếp từ `statsbombpy` và đối chiếu với `expected_matches`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.io import load_yaml, save_atomic_json, save_json
from ..utils.logging import get_logger
from ..utils.paths import (
    METADATA_DIR,
    PROJECT_ROOT,
    lineup_json_path,
    match_json_path,
)
from ..utils.provenance import compute_file_sha256

logger = get_logger(__name__)

STATSBOMB_OPEN_DATA_URL = "https://github.com/statsbomb/open-data"

OFFICIAL_DATASET_SPECS: tuple[dict[str, Any], ...] = (
    {
        "run_name": "official",
        "competition_name": "Premier League",
        "season_name": "2015/2016",
        "competition_id": 2,
        "season_id": 27,
        "config_path": "configs/data.yaml",
        "expected_matches": 380,
    },
    {
        "run_name": "cross_league_laliga",
        "competition_name": "La Liga",
        "season_name": "2015/2016",
        "competition_id": 11,
        "season_id": 27,
        "config_path": "configs/data_cross_league_laliga.yaml",
        "expected_matches": 380,
    },
)


@dataclass
class CollectionReport:
    """Nhật ký thu thập của một cặp giải–mùa."""

    competition_name: str
    competition_id: int
    season_id: int
    n_matches_listed: int = 0
    n_matches_attempted: int = 0
    n_matches_complete: int = 0
    n_matches_failed: int = 0
    n_events_total: int = 0
    failed_match_ids: list[int] = field(default_factory=list)

    @property
    def n_matches_downloaded(self) -> int:
        """Alias cho backward compatibility — tương đương n_matches_complete."""
        return self.n_matches_complete

    @property
    def drop_rate(self) -> float:
        if self.n_matches_listed == 0:
            return 0.0
        return self.n_matches_failed / self.n_matches_listed

    def as_row(self) -> dict[str, Any]:
        return {
            "competition": self.competition_name,
            "competition_id": self.competition_id,
            "season_id": self.season_id,
            "matches_listed": self.n_matches_listed,
            "matches_attempted": self.n_matches_attempted,
            "matches_complete": self.n_matches_complete,
            "matches_downloaded": self.n_matches_downloaded,
            "matches_failed": self.n_matches_failed,
            "drop_rate": round(self.drop_rate, 4),
            "events_total": self.n_events_total,
            "events_per_match": (
                round(self.n_events_total / self.n_matches_complete, 1)
                if self.n_matches_complete
                else 0.0
            ),
        }


def _statsbombpy():
    """Nạp statsbombpy và tắt cảnh báo NoAuthWarning cho dữ liệu mở."""
    import warnings

    from statsbombpy import sb
    from statsbombpy.api_client import NoAuthWarning

    warnings.simplefilter("ignore", NoAuthWarning)
    return sb


def list_competitions() -> pd.DataFrame:
    """Danh sách toàn bộ cặp giải–mùa có trong StatsBomb Open Data."""
    return _statsbombpy().competitions()


def resolve_competitions(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Điền `competition_id`/`season_id` còn thiếu bằng cách tra theo tên.

    Cho phép `configs/data.yaml` khai báo bằng tên giải + mùa cho dễ đọc,
    nhưng vẫn chạy đúng khi chỉ có id.
    """
    entries = config.get("competitions") or []
    need_lookup = any(
        e.get("competition_id") is None or e.get("season_id") is None for e in entries
    )
    catalogue = list_competitions() if need_lookup else None

    resolved: list[dict[str, Any]] = []
    for entry in entries:
        comp_id, season_id = entry.get("competition_id"), entry.get("season_id")

        if (comp_id is None or season_id is None) and catalogue is not None:
            mask = pd.Series(True, index=catalogue.index)
            if entry.get("name"):
                mask &= catalogue["competition_name"] == entry["name"]
            if entry.get("season"):
                mask &= catalogue["season_name"] == entry["season"]
            hits = catalogue[mask]
            if len(hits) != 1:
                raise ValueError(
                    f"Không tra được duy nhất một cặp giải-mùa cho {entry!r}: "
                    f"tìm thấy {len(hits)} kết quả. Hãy điền thẳng "
                    f"competition_id / season_id vào configs/data.yaml."
                )
            comp_id = int(hits.iloc[0]["competition_id"])
            season_id = int(hits.iloc[0]["season_id"])

        if comp_id is None or season_id is None:
            raise ValueError(
                f"Mục {entry!r} trong configs/data.yaml chưa đủ thông tin. "
                f"Cần competition_id + season_id, hoặc name + season để tra."
            )

        resolved.append(
            {
                "name": entry.get("name") or f"competition_{comp_id}",
                "season": entry.get("season"),
                "competition_id": int(comp_id),
                "season_id": int(season_id),
            }
        )
    return resolved


def _is_valid_json_file(path: Path, *, require_nonempty_events: bool = False) -> tuple[bool, int]:
    """Kiểm tra file JSON thô tồn tại và parse hợp lệ."""
    if not path.exists():
        return False, 0
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, (list, dict)):
            return False, 0
        if require_nonempty_events and len(data) == 0:
            return False, 0
        return True, len(data)
    except (OSError, ValueError):
        return False, 0


def _download_single_match(
    sb: Any,
    competition_id: int,
    season_id: int,
    match_id: int,
    *,
    overwrite: bool = False,
    with_lineups: bool = True,
    max_retries: int = 4,
) -> tuple[int, bool, int, str | None]:
    """Tải dữ liệu events (và lineups) cho một trận với cơ chế retry/backoff."""
    events_path = match_json_path(competition_id, season_id, match_id)
    lineup_path = lineup_json_path(competition_id, season_id, match_id)

    events_valid, event_count = (
        _is_valid_json_file(events_path, require_nonempty_events=True)
        if not overwrite
        else (False, 0)
    )
    if with_lineups:
        lineups_valid, _ = _is_valid_json_file(lineup_path) if not overwrite else (False, 0)
    else:
        lineups_valid = True

    last_exc: str | None = None

    if not events_valid:
        for attempt in range(max_retries):
            try:
                events = sb.events(match_id=match_id, fmt="dict")
                records = list(events.values()) if isinstance(events, dict) else events
                save_json(records, events_path)
                event_count = len(records)
                events_valid = True
                break
            except Exception as exc:  # noqa: BLE001 — thử lại trước khi ghi nhận lỗi
                last_exc = str(exc)
                if attempt + 1 < max_retries:
                    time.sleep(1.0 + attempt * 1.5)

    if events_valid and with_lineups and not lineups_valid:
        for attempt in range(max_retries):
            try:
                lineups = sb.lineups(match_id=match_id)
                save_json(
                    {team: df.to_dict("records") for team, df in lineups.items()},
                    lineup_path,
                )
                lineups_valid = True
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = str(exc)
                if attempt + 1 < max_retries:
                    time.sleep(1.0 + attempt * 1.5)

    return match_id, (events_valid and lineups_valid), event_count, last_exc


def download_competition(
    competition_id: int,
    season_id: int,
    competition_name: str = "",
    limit_matches: int | None = None,
    overwrite: bool = False,
    with_lineups: bool = True,
    workers: int = 1,
    max_retries: int = 4,
) -> CollectionReport:
    """Tải toàn bộ event (và đội hình) của một cặp giải–mùa."""
    sb = _statsbombpy()
    report = CollectionReport(
        competition_name or f"competition_{competition_id}", competition_id, season_id
    )

    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    report.n_matches_listed = len(matches)
    logger.info(
        "%s (comp=%s, season=%s): %d trận trong kho",
        report.competition_name,
        competition_id,
        season_id,
        len(matches),
    )

    match_ids = matches["match_id"].astype(int).tolist()
    if limit_matches is not None:
        match_ids = match_ids[:limit_matches]
        logger.info("Giới hạn chạy thử: chỉ tải %d trận đầu", len(match_ids))

    report.n_matches_attempted = len(match_ids)

    def _record_result(mid: int, ok: bool, n_ev: int, err: str | None) -> None:
        if ok:
            report.n_events_total += n_ev
            report.n_matches_complete += 1
        else:
            logger.warning("Trận %s lỗi download/load, bỏ qua: %s", mid, err or "unknown error")
            report.n_matches_failed += 1
            report.failed_match_ids.append(mid)

    if workers > 1 and len(match_ids) > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    _download_single_match,
                    sb,
                    competition_id,
                    season_id,
                    mid,
                    overwrite=overwrite,
                    with_lineups=with_lineups,
                    max_retries=max_retries,
                )
                for mid in match_ids
            ]
            for fut in as_completed(futures):
                _record_result(*fut.result())
        report.failed_match_ids.sort()
    else:
        for mid in match_ids:
            res = _download_single_match(
                sb,
                competition_id,
                season_id,
                mid,
                overwrite=overwrite,
                with_lineups=with_lineups,
                max_retries=max_retries,
            )
            _record_result(*res)

    logger.info(
        "%s: hoàn thành %d/%d trận, %d sự kiện, tỉ lệ loại %.2f%%",
        report.competition_name,
        report.n_matches_complete,
        len(match_ids),
        report.n_events_total,
        report.drop_rate * 100,
    )
    return report


def download_all(
    config_path: str = "data.yaml",
    limit_matches: int | None = None,
    overwrite: bool = False,
    with_lineups: bool = True,
    workers: int = 1,
) -> list[CollectionReport]:
    """Tải toàn bộ các cặp giải–mùa khai báo trong tệp cấu hình."""
    config = load_yaml(config_path)
    reports = []
    for entry in resolve_competitions(config):
        reports.append(
            download_competition(
                competition_id=entry["competition_id"],
                season_id=entry["season_id"],
                competition_name=entry["name"],
                limit_matches=limit_matches,
                overwrite=overwrite,
                with_lineups=with_lineups,
                workers=workers,
            )
        )
    return reports


def get_default_provenance_manifest_path(repo_root: Path | None = None) -> Path:
    """Đường dẫn chuẩn cho manifest nguồn gốc dữ liệu chính thức."""
    root = Path(repo_root) if repo_root else PROJECT_ROOT
    return (
        root / "results" / "metadata" / "official" / "data_provenance_manifest.json"
        if repo_root is not None
        else METADATA_DIR / "official" / "data_provenance_manifest.json"
    )


def _get_statsbombpy_version() -> str:
    try:
        return importlib.metadata.version("statsbombpy")
    except Exception:
        return "unknown"


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": compute_file_sha256(path),
    }


def _collect_raw_snapshot(
    competition_id: int, season_id: int, root: Path, include_file_hashes: bool = True
) -> dict[str, Any]:
    raw_season_dir = root / "data" / "raw" / str(competition_id) / str(season_id)
    if not raw_season_dir.is_dir():
        return {"present": False, "n_event_files": 0, "n_lineup_files": 0, "total_json_files": 0}

    json_files = sorted(raw_season_dir.glob("*.json"))
    event_files = [p for p in json_files if not p.name.endswith(".lineups.json")]
    lineup_files = [p for p in json_files if p.name.endswith(".lineups.json")]
    mtimes = [p.stat().st_mtime for p in json_files]
    total_bytes = sum(p.stat().st_size for p in json_files)

    tree_hasher = hashlib.sha256()
    file_entries: list[dict[str, Any]] = []
    for p in json_files:
        sha = compute_file_sha256(p)
        rel = p.relative_to(root).as_posix()
        tree_hasher.update(rel.encode("utf-8"))
        tree_hasher.update(sha.encode("utf-8"))
        if include_file_hashes:
            file_entries.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha})

    snapshot: dict[str, Any] = {
        "present": True,
        "directory": raw_season_dir.relative_to(root).as_posix(),
        "n_event_files": len(event_files),
        "n_lineup_files": len(lineup_files),
        "total_json_files": len(json_files),
        "total_bytes": total_bytes,
        "raw_tree_sha256": tree_hasher.hexdigest() if json_files else "",
        "snapshot_window_utc": (
            {
                "earliest_mtime": datetime.fromtimestamp(min(mtimes), tz=timezone.utc).isoformat(),
                "latest_mtime": datetime.fromtimestamp(max(mtimes), tz=timezone.utc).isoformat(),
            }
            if mtimes
            else None
        ),
    }
    if include_file_hashes:
        snapshot["files"] = file_entries
    return snapshot


def _collect_dataset_artifacts(
    spec: dict[str, Any], root: Path, include_raw_file_hashes: bool = True
) -> dict[str, Any]:
    run_name = spec["run_name"]
    cfg_rel = spec["config_path"]
    cfg_path = root / cfg_rel
    cfg = load_yaml(cfg_path) if cfg_path.exists() else {}

    interim_dir = root / "data" / "interim" / run_name
    processed_dir = root / "data" / "processed" / run_name
    tables_dir = root / "results" / "tables" / run_name

    interim_artifacts: dict[str, Any] = {}
    for fname in (
        "events.parquet",
        "possessions.parquet",
        "possession_events.parquet",
        "player_reference_stats.parquet",
    ):
        fpath = interim_dir / fname
        if fpath.is_file():
            entry = _file_record(fpath, root)
            if fname == "possessions.parquet":
                poss_df = pd.read_parquet(fpath, columns=["has_shot", "has_goal", "n_passes"])
                entry["n_clean_possessions"] = int(len(poss_df))
                entry["n_has_shot"] = int(poss_df["has_shot"].sum())
                entry["n_has_goal"] = int(poss_df["has_goal"].sum())
                entry["n_passes_total"] = int(poss_df["n_passes"].sum())
            elif fname == "events.parquet":
                entry["n_rows"] = int(len(pd.read_parquet(fpath, columns=["event_id"])))
            interim_artifacts[fname] = entry

    processed_artifacts: dict[str, Any] = {}
    for fname in ("graphs.pt", "graph_index.parquet", "feature_names.json"):
        fpath = processed_dir / fname
        if fpath.is_file():
            entry = _file_record(fpath, root)
            if fname == "graph_index.parquet":
                idx_df = pd.read_parquet(fpath)
                entry["n_graphs"] = int(len(idx_df))
                entry["n_positive"] = int(idx_df["y"].sum())
                entry["positive_rate"] = round(float(idx_df["y"].mean()), 6) if len(idx_df) else 0.0
                if "has_goal" in idx_df.columns:
                    entry["n_goal"] = int(idx_df["has_goal"].sum())
            processed_artifacts[fname] = entry

    splits_artifacts: dict[str, Any] = {}
    if run_name == "official":
        splits_dir = root / "data" / "splits"
        for split_name in ("train.csv", "val.csv", "test.csv"):
            spath = splits_dir / split_name
            if spath.is_file():
                entry = _file_record(spath, root)
                entry["n_matches"] = int(len(pd.read_csv(spath)))
                splits_artifacts[split_name] = entry

    summary_tables: dict[str, Any] = {}
    for tname in (
        "dataset_inventory.csv",
        "collection_report.csv",
        "cleaning_report.csv",
        "data_pipeline_summary.csv",
        "graph_build_report.csv",
        "preprocessing_impact_summary.csv",
    ):
        tpath = tables_dir / tname
        if tpath.is_file():
            summary_tables[tname] = _file_record(tpath, root)

    return {
        "run_name": run_name,
        "competition_name": spec["competition_name"],
        "season_name": spec["season_name"],
        "competition_id": spec["competition_id"],
        "season_id": spec["season_id"],
        "expected_matches": spec["expected_matches"],
        "config": {
            "path": cfg_rel,
            "sha256": compute_file_sha256(cfg_path) if cfg_path.is_file() else "",
            "preprocessing": cfg.get("preprocessing", {}),
            "labeling": cfg.get("labeling", {}),
            "labeling_status": "Approved — Decision 0001 (possession_level, shot)",
        },
        "raw_snapshot": _collect_raw_snapshot(
            spec["competition_id"],
            spec["season_id"],
            root,
            include_file_hashes=include_raw_file_hashes,
        ),
        "interim_artifacts": interim_artifacts,
        "processed_artifacts": processed_artifacts,
        "splits_artifacts": splits_artifacts,
        "summary_tables": summary_tables,
    }


def build_data_provenance_manifest(
    repo_root: Path | None = None,
    include_raw_file_hashes: bool = True,
) -> dict[str, Any]:
    """Xây dựng manifest nguồn gốc dữ liệu, phiên bản và checksum cho Bước 1-2."""
    root = Path(repo_root) if repo_root else PROJECT_ROOT
    graph_cfg_path = root / "configs" / "graph.yaml"
    graph_cfg = load_yaml(graph_cfg_path) if graph_cfg_path.exists() else {}

    datasets = {
        spec["run_name"]: _collect_dataset_artifacts(
            spec, root, include_raw_file_hashes=include_raw_file_hashes
        )
        for spec in OFFICIAL_DATASET_SPECS
    }

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "provider": "StatsBomb Open Data",
            "repository_url": STATSBOMB_OPEN_DATA_URL,
            "client_package": "statsbombpy",
            "client_version": _get_statsbombpy_version(),
        },
        "graph_config": {
            "path": "configs/graph.yaml",
            "sha256": compute_file_sha256(graph_cfg_path) if graph_cfg_path.is_file() else "",
            "multi_edge_strategy": graph_cfg.get("multi_edge_strategy"),
            "truncate_at_first_shot": graph_cfg.get("truncate_at_first_shot"),
            "play_patterns_keep": graph_cfg.get("play_patterns_keep"),
        },
        "datasets": datasets,
    }


def save_data_provenance_manifest(
    output_path: Path | str | None = None,
    repo_root: Path | str | None = None,
    include_raw_file_hashes: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Ghi manifest nguồn gốc dữ liệu an toàn xuống đĩa."""
    root = Path(repo_root) if repo_root else PROJECT_ROOT
    manifest = build_data_provenance_manifest(
        repo_root=root, include_raw_file_hashes=include_raw_file_hashes
    )
    dest = (
        Path(output_path) if output_path is not None else get_default_provenance_manifest_path(root)
    )
    save_atomic_json(manifest, dest)
    return manifest, dest


def verify_data_provenance_manifest(
    manifest_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Đối chiếu checksum trên đĩa với manifest dữ liệu (bỏ qua mượt nếu file cục bộ chưa tải)."""
    root = Path(repo_root) if repo_root else PROJECT_ROOT
    path = (
        Path(manifest_path)
        if manifest_path is not None
        else get_default_provenance_manifest_path(root)
    )
    if not path.is_file():
        return {"status": "FAIL", "reason": f"Missing manifest: {path}", "mismatches": []}

    manifest = json.loads(path.read_text(encoding="utf-8"))
    checked = 0
    absent_local = 0
    mismatches: list[str] = []

    for run_name, ds in (manifest.get("datasets") or {}).items():
        for bucket in (
            "interim_artifacts",
            "processed_artifacts",
            "splits_artifacts",
            "summary_tables",
        ):
            for name, meta in (ds.get(bucket) or {}).items():
                rel = meta.get("path")
                expected_sha = meta.get("sha256")
                if not rel or not expected_sha:
                    continue
                target = root / rel
                if not target.is_file():
                    absent_local += 1
                    continue
                checked += 1
                actual_sha = compute_file_sha256(target)
                if actual_sha != expected_sha:
                    mismatches.append(
                        f"{run_name}/{bucket}/{name}: {actual_sha[:12]} != {expected_sha[:12]}"
                    )

        raw_snap = ds.get("raw_snapshot") or {}
        if raw_snap.get("present") and raw_snap.get("raw_tree_sha256"):
            raw_dir = root / raw_snap["directory"]
            if raw_dir.is_dir():
                current_snap = _collect_raw_snapshot(
                    int(ds["competition_id"]),
                    int(ds["season_id"]),
                    root,
                    include_file_hashes=False,
                )
                checked += 1
                if current_snap.get("raw_tree_sha256") != raw_snap["raw_tree_sha256"]:
                    mismatches.append(f"{run_name}/raw_tree_sha256 mismatch")
            else:
                absent_local += 1

    status = "FAIL" if mismatches else "PASS"
    return {
        "status": status,
        "checked_artifacts": checked,
        "absent_local_artifacts": absent_local,
        "mismatches": mismatches,
    }


def get_dataset_checksum_summary(
    run_name: str = "official",
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Trả về tóm tắt nguồn gốc và mã băm SHA-256 của dữ liệu để gắn vào manifest mô hình/XAI."""
    root = Path(repo_root) if repo_root else PROJECT_ROOT
    manifest_path = get_default_provenance_manifest_path(root)
    manifest_sha = compute_file_sha256(manifest_path) if manifest_path.is_file() else None

    manifest_ds: dict[str, Any] = {}
    source_meta: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_meta = manifest_data.get("source") or {}
        manifest_ds = (manifest_data.get("datasets") or {}).get(run_name) or {}

    def _disk_or_manifest_sha(bucket: str, fname: str, disk_path: Path) -> str | None:
        if disk_path.is_file():
            return compute_file_sha256(disk_path)
        return ((manifest_ds.get(bucket) or {}).get(fname) or {}).get("sha256")

    interim_dir = root / "data" / "interim" / run_name
    processed_dir = root / "data" / "processed" / run_name

    graphs_sha = _disk_or_manifest_sha(
        "processed_artifacts", "graphs.pt", processed_dir / "graphs.pt"
    )
    graph_idx_sha = _disk_or_manifest_sha(
        "processed_artifacts", "graph_index.parquet", processed_dir / "graph_index.parquet"
    )
    feat_sha = _disk_or_manifest_sha(
        "processed_artifacts", "feature_names.json", processed_dir / "feature_names.json"
    )
    poss_sha = _disk_or_manifest_sha(
        "interim_artifacts", "possessions.parquet", interim_dir / "possessions.parquet"
    )

    manifest_graphs_sha = (
        (manifest_ds.get("processed_artifacts") or {}).get("graphs.pt") or {}
    ).get("sha256")
    manifest_poss_sha = (
        (manifest_ds.get("interim_artifacts") or {}).get("possessions.parquet") or {}
    ).get("sha256")
    checksum_matches_manifest = (
        manifest_path.is_file()
        and (manifest_graphs_sha is None or graphs_sha == manifest_graphs_sha)
        and (manifest_poss_sha is None or poss_sha == manifest_poss_sha)
    )

    return {
        "run_name": run_name,
        "source": source_meta.get("provider", "StatsBomb Open Data"),
        "statsbombpy_version": source_meta.get("client_version") or _get_statsbombpy_version(),
        "provenance_manifest_path": (
            manifest_path.relative_to(root).as_posix() if manifest_path.is_file() else None
        ),
        "provenance_manifest_sha256": manifest_sha,
        "raw_tree_sha256": (manifest_ds.get("raw_snapshot") or {}).get("raw_tree_sha256"),
        "possessions_parquet_sha256": poss_sha,
        "graphs_pt_sha256": graphs_sha,
        "graph_index_parquet_sha256": graph_idx_sha,
        "feature_names_json_sha256": feat_sha,
        "matches_provenance_manifest": checksum_matches_manifest,
        "labeling_status": "Approved — Decision 0001 (possession_level, shot)",
    }
