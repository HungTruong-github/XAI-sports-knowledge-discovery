"""Kiểm thử hồi quy cho pipeline runner, bộ kiểm toán toàn diện Bước 0–10 và manifest bằng chứng."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_run_pipeline_cli_help() -> None:
    res = subprocess.run(
        [sys.executable, "scripts/run_pipeline_0_6.py", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert res.returncode == 0
    assert "audit-existing" in res.stdout


def test_run_pipeline_existing_mode_step_0(tmp_path: Path) -> None:
    res = subprocess.run(
        [
            sys.executable,
            "scripts/run_pipeline_0_6.py",
            "--mode",
            "audit-existing",
            "--steps",
            "0",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert res.returncode == 0
    assert (tmp_path / "run_registry.json").is_file()


def test_audit_pipeline_cli_help() -> None:
    res = subprocess.run(
        [sys.executable, "scripts/audit_pipeline.py", "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert res.returncode == 0
    assert "audit_pipeline.py" in res.stdout


def test_pipeline_audit_json_validates_schema_steps_0_to_10() -> None:
    audit_file = PROJECT_ROOT / "results" / "metadata" / "official" / "pipeline_audit.json"
    schema_file = PROJECT_ROOT / "results" / "metadata" / "official" / "pipeline_audit.schema.json"
    assert audit_file.is_file(), f"Thiếu {audit_file}"
    assert schema_file.is_file(), f"Thiếu {schema_file}"

    data = json.loads(audit_file.read_text(encoding="utf-8"))
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=schema)

    step_ids = [int(s["step"]) for s in data.get("steps", [])]
    assert step_ids == list(range(11)), f"Phải kiểm toán đủ Bước 0..10, nhận được: {step_ids}"
    assert data.get("overall_status") in {"PASS", "BLOCKED", "PARTIAL"}


def test_evidence_manifest_validity_steps_0_to_10() -> None:
    manifest_file = PROJECT_ROOT / "results" / "reproducibility" / "evidence_manifest.json"
    assert manifest_file.is_file(), f"Thiếu {manifest_file}"

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", [])
    assert isinstance(artifacts, list) and len(artifacts) == manifest.get("total_artifacts")
    assert len(artifacts) >= 80

    covered_steps = {int(a["pipeline_step"]) for a in artifacts}
    missing_steps = set(range(11)) - covered_steps
    assert not missing_steps, f"Thiếu bước trong evidence_manifest.json: {sorted(missing_steps)}"

    for item in artifacts:
        if item.get("verification_status") == "VERIFIED":
            assert item.get("sha256"), f"Thiếu SHA-256 cho artifact VERIFIED: {item.get('path')}"
            assert (
                PROJECT_ROOT / item["path"]
            ).exists(), f"Thiếu file VERIFIED: {item.get('path')}"


def test_step9_hybrid_centrality_synchronized_and_clean() -> None:
    import pandas as pd
    import yaml

    cfg_path = PROJECT_ROOT / "configs" / "hybrid_centrality.yaml"
    off_dir = PROJECT_ROOT / "results" / "tables" / "official"
    manifest_path = off_dir / "hybrid_centrality_manifest.json"
    assert cfg_path.is_file() and manifest_path.is_file()

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg_expl = str(cfg["xai_importance"]["source_explainer"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["explainer"] == cfg_expl
    assert manifest["shrinkage_frozen_from_set_a"]["set_b_global_mean_overridden"] is True
    assert manifest["repeated_split_half"]["n_splits"] >= 20
    assert "ci_95_team_cluster_bootstrap" in manifest["out_of_sample_ols_regression_xt"]
    assert manifest["d17_validation"]["validation_tier"] == "VALIDATED"

    for fname in (
        "hybrid_centrality_comparison.csv",
        "hybrid_centrality_baselines_comparison.csv",
        "ranking_sensitivity_by_minutes.csv",
        "sensitivity_2d_alpha_m.csv",
        "position_stratification.csv",
    ):
        assert (off_dir / fname).is_file(), f"Thiếu bảng Bước 9: {fname}"

    by_expl = pd.read_csv(PROJECT_ROOT / "results" / "paper" / "hybrid_by_explainer_comparison.csv")
    clean_variants = {v for v in by_expl["variant"] if str(v).startswith("Clean_")}
    assert len(clean_variants) == 6

    for legacy_rel in (
        "results/hybrid",
        "results/xai/hybrid",
        "results/xai/crossfit",
        "models/crossfit",
        "scripts/audit_steps_0_6.py",
        "results/reproducibility/step_0_6_evidence_manifest.json",
    ):
        assert not (
            PROJECT_ROOT / legacy_rel
        ).exists(), f"Còn tồn tại artifact lỗi thời: {legacy_rel}"


def test_step10_cross_league_rq3_all_explainers_synced() -> None:
    import pandas as pd

    cl_dir = PROJECT_ROOT / "results" / "cross_league"
    s14_dir = cl_dir / "official_5seed" / "script14"
    for fname in (
        "hybrid_centrality_by_explainer.csv",
        "hybrid_centrality_gnn_explainer_metrics.csv",
        "hybrid_centrality_metrics.csv",
        "hybrid_centrality_baselines_comparison.csv",
    ):
        assert (cl_dir / fname).is_file(), f"Thiếu {fname} ở results/cross_league/"
        assert (s14_dir / fname).is_file(), f"Thiếu {fname} ở script14/"

    by_expl = pd.read_csv(cl_dir / "hybrid_centrality_by_explainer.csv")
    assert set(by_expl["explainer"]) == {
        "gnn_explainer",
        "pg_explainer",
        "edge_gradient",
        "progressive_pass",
        "last_edge",
        "random",
    }
    assert (by_expl["n_players"] == 394).all()
    assert (by_expl["n_players_oos_split_b"] == 379).all()

    base_df = pd.read_csv(cl_dir / "hybrid_centrality_baselines_comparison.csv")
    assert any("PageRank" in v for v in base_df["variant"])
    assert any("Simple Hybrid" in v for v in base_df["variant"])
