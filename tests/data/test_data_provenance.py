"""Unit tests cho Step 1 provenance manifest, checksum verification và preprocessing impact."""

from __future__ import annotations

import json
from pathlib import Path

from xai_football.data.collect import (
    build_data_provenance_manifest,
    get_dataset_checksum_summary,
    save_data_provenance_manifest,
    verify_data_provenance_manifest,
)
from xai_football.utils.provenance import compute_file_sha256


def test_data_provenance_manifest_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    """Xác minh sinh manifest SHA-256, đối chiếu PASS và phát hiện thay đổi tệp."""
    raw_dir = tmp_path / "data" / "raw" / "2" / "27"
    raw_dir.mkdir(parents=True)
    ev_file = raw_dir / "1001.json"
    lu_file = raw_dir / "1001.lineups.json"
    ev_file.write_text('[{"id": "e1"}]', encoding="utf-8")
    lu_file.write_text('{"Arsenal": []}', encoding="utf-8")

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "data.yaml").write_text(
        "run_name: official\nlabeling:\n  mode: possession_level\n  target: shot\n",
        encoding="utf-8",
    )
    (cfg_dir / "graph.yaml").write_text("truncate_at_first_shot: true\n", encoding="utf-8")

    proc_dir = tmp_path / "data" / "processed" / "official"
    proc_dir.mkdir(parents=True)
    graphs_pt = proc_dir / "graphs.pt"
    graphs_pt.write_bytes(b"dummy-graph-bytes")
    feat_json = proc_dir / "feature_names.json"
    feat_json.write_text('{"node_features": [], "edge_features": []}', encoding="utf-8")

    manifest_path = tmp_path / "results" / "metadata" / "official" / "data_provenance_manifest.json"
    manifest, saved_path = save_data_provenance_manifest(
        output_path=manifest_path, repo_root=tmp_path
    )

    assert saved_path == manifest_path
    assert manifest["source"]["provider"] == "StatsBomb Open Data"
    epl = manifest["datasets"]["official"]
    assert epl["raw_snapshot"]["n_event_files"] == 1
    assert epl["raw_snapshot"]["n_lineup_files"] == 1
    assert len(epl["raw_snapshot"]["files"]) == 2
    assert epl["processed_artifacts"]["graphs.pt"]["sha256"] == compute_file_sha256(graphs_pt)

    ok_res = verify_data_provenance_manifest(manifest_path, repo_root=tmp_path)
    assert ok_res["status"] == "PASS"
    assert ok_res["mismatches"] == []

    summary = get_dataset_checksum_summary("official", repo_root=tmp_path)
    assert summary["matches_provenance_manifest"] is True
    assert summary["graphs_pt_sha256"] == compute_file_sha256(graphs_pt)

    # Giả lập sai lệch trên file raw JSON -> verify phải phát hiện mismatch
    ev_file.write_text('[{"id": "tampered"}]', encoding="utf-8")
    bad_res = verify_data_provenance_manifest(manifest_path, repo_root=tmp_path)
    assert bad_res["status"] == "FAIL"
    assert any("raw_tree_sha256" in m for m in bad_res["mismatches"])

    # Portable check: build without raw file hashes still works
    compact = build_data_provenance_manifest(repo_root=tmp_path, include_raw_file_hashes=False)
    assert "files" not in compact["datasets"]["official"]["raw_snapshot"]
    assert isinstance(json.dumps(compact), str)
