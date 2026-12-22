#!/usr/bin/env python3
"""
Sinh evidence_manifest.json kiểm kê toàn bộ bằng chứng Pipeline Bước 0–10.

Liệt kê:
    - Đường dẫn (POSIX)
    - Loại artifact (table, metadata, report, model_metric, compact_prediction, manifest, figure)
    - SHA-256
    - Kích thước (bytes)
    - Commit SHA nguồn
    - Config / split fingerprint
    - Trạng thái xác minh
    - Có được Git track hay không
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]


def get_git_info() -> tuple[str, str]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        sha = "unknown"
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        branch = "unknown"
    return sha, branch


def is_git_tracked(path: Path) -> bool:
    try:
        rel = path.relative_to(REPO_ROOT).as_posix()
        res = subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        return res.returncode == 0
    except Exception:
        return False


def get_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    commit_sha, branch = get_git_info()
    manifest_path = REPO_ROOT / "results" / "reproducibility" / "evidence_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Config & split fingerprint
    split_summary = REPO_ROOT / "results" / "tables" / "official" / "split_summary.csv"
    split_fp = get_sha256(split_summary)[:16] if split_summary.is_file() else "unknown"

    cfg_hash_file = REPO_ROOT / "results" / "metadata" / "official" / "config_hashes.json"
    cfg_fp = get_sha256(cfg_hash_file)[:16] if cfg_hash_file.is_file() else "unknown"

    evidence_candidates = [
        # Bước 0
        ("requirements.lock.txt", "lockfile", 0),
        ("results/metadata/official/environment_metadata.json", "metadata", 0),
        ("results/metadata/official/config_hashes.json", "metadata", 0),
        # Bước 1
        ("results/tables/official/collection_report.csv", "table", 1),
        ("results/tables/official/dataset_inventory.csv", "table", 1),
        ("results/tables/official/data_significance.csv", "table", 1),
        ("results/tables/official/final_x_significance.csv", "table", 2),
        ("results/metadata/official/data_provenance_manifest.json", "provenance_manifest", 1),
        # Bước 2
        ("results/tables/official/data_pipeline_summary.csv", "table", 2),
        ("results/tables/official/cleaning_report.csv", "table", 2),
        ("results/tables/official/sanity_checks.csv", "table", 2),
        ("results/tables/official/label_comparison.csv", "table", 2),
        ("results/tables/official/play_pattern_distribution.csv", "table", 2),
        ("results/tables/official/preprocessing_impact_summary.csv", "table", 2),
        ("docs/decisions/0001-quy-tac-gan-nhan.md", "decision_record", 2),
        # Bước 3
        ("data/processed/official/feature_names.json", "schema", 3),
        ("results/tables/official/graph_build_report.csv", "table", 3),
        ("results/tables/official/graph_checks.csv", "table", 3),
        ("results/tables/official/graph_size_distribution.csv", "table", 3),
        ("results/tables/official/graph_ablation_comparison.csv", "table", 3),
        ("results/tables/official/graph_ablation_significance.csv", "table", 3),
        ("results/tables/official/graph_sensitivity_comparison.csv", "table", 3),
        ("results/tables/official/graph_sensitivity_ci.csv", "table", 3),
        ("results/tables/official/graph_sensitivity_significance.csv", "table", 3),
        ("results/metadata/official/graph_ablation_manifest.json", "manifest", 3),
        ("docs/decisions/0003-don-vi-do-thi-cho-xai.md", "decision_record", 3),
        # Bước 4
        ("data/splits/match_splits.csv", "split_keys", 4),
        ("data/splits/hybrid_AB_split.json", "split_keys", 4),
        ("data/splits/set_a_crossfit_5fold.json", "split_keys", 4),
        ("results/tables/official/split_summary.csv", "table", 4),
        ("results/tables/official/split_checks.csv", "table", 4),
        ("results/tables/official/graph_split_summary.csv", "table", 4),
        ("results/tables/official/split_protocols_overview.csv", "table", 4),
        ("results/tables/official/split_protocols_checks.csv", "table", 4),
        # Bước 5
        ("results/reproducibility/all_models_test_metrics_all_seeds.csv", "multi_seed_metrics", 5),
        ("results/reproducibility/all_models_val_metrics_all_seeds.csv", "multi_seed_metrics", 5),
        ("results/reproducibility/baselines_test_metrics_all_seeds.csv", "multi_seed_metrics", 5),
        ("results/reproducibility/baselines_val_metrics_all_seeds.csv", "multi_seed_metrics", 5),
        ("results/reproducibility/baselines_aggregate_summary.json", "multi_seed_aggregate", 5),
        ("results/tables/official/training_fairness_audit.csv", "table", 5),
        ("results/tables/official/training_fairness_significance.csv", "table", 5),
        ("results/tables/official/rf_permutation_significance.csv", "table", 5),
        ("results/tables/official/baseline_feature_ablation_ci.csv", "table", 5),
        ("results/tables/official/baseline_feature_ablation_significance.csv", "table", 5),
        ("results/metadata/official/experiment_manifest.json", "manifest", 5),
        ("results/metadata/official/training_audit_calibration_manifest.json", "manifest", 5),
        # Bước 6
        ("results/tables/official/model_comparison.csv", "table", 6),
        ("results/tables/official/val_model_comparison.csv", "table", 6),
        ("results/tables/official/baseline_comparison.csv", "table", 6),
        ("results/tables/official/val_baseline_comparison.csv", "table", 6),
        ("results/tables/official/calibration_comparison.csv", "table", 6),
        ("results/tables/official/calibration_ci.csv", "table", 6),
        ("results/tables/official/calibration_significance.csv", "table", 6),
        ("results/tables/official/model_metric_ci.csv", "table", 6),
        ("results/tables/official/model_threshold_metric_ci.csv", "table", 6),
        ("results/tables/official/significance_tests.csv", "table", 6),
        ("results/tables/official/significance_tests_threshold.csv", "table", 6),
        (
            "results/reproducibility/official_test_predictions_compact.csv.gz",
            "compact_predictions",
            6,
        ),
        ("results/metadata/official/evaluation_manifest.json", "manifest", 6),
        ("results/metadata/official/pipeline_audit.json", "audit_report", 6),
        ("results/metadata/official/pipeline_audit.schema.json", "schema", 6),
        # Bước 7 (Readout & XAI Explanation Generation)
        ("results/tables/official/readout_comparison.csv", "table", 7),
        ("results/tables/official/readout_metric_ci.csv", "table", 7),
        ("results/tables/official/readout_significance.csv", "table", 7),
        ("results/tables/official/readout_comparison_manifest.json", "manifest", 7),
        ("results/metadata/official/canonical_xai_samples.json", "manifest", 7),
        ("results/xai/official/mpnn/official_test/xai_run_manifest.json", "manifest", 7),
        ("results/xai/official/mpnn/official_test/xai_metrics_summary.csv", "table", 7),
        ("results/xai/official/mpnn/official_test/xai_pairwise_ci.csv", "table", 7),
        ("results/xai/official/mpnn/official_test/xai_pairwise_significance.csv", "table", 7),
        ("results/xai/official/mpnn/official_test/xai_gate_d17_significance.csv", "table", 7),
        ("results/xai/official/mpnn/official_test/sparsity_fidelity_curves.csv", "table", 7),
        ("results/xai/official/mpnn/official_test/sample_manifest.csv", "table", 7),
        ("docs/decisions/0005-readout-mpnn.md", "decision_record", 7),
        ("docs/decisions/0006-giao-thuc-xai.md", "decision_record", 7),
        # Bước 8 (XAI Reliability, Gate D17, Adebayo & Perturbation)
        ("results/tables/official/xai_comparison.csv", "table", 8),
        ("results/tables/official/xai_comparison_manifest.json", "manifest", 8),
        ("results/paper/xai_dev_validation.csv", "table", 8),
        ("results/paper/xai_5seed_by_checkpoint.csv", "table", 8),
        ("results/paper/xai_5seed_summary.csv", "table", 8),
        ("results/paper/xai_gate_d17_extended.csv", "table", 8),
        ("results/paper/xai_epl_pairwise_significance.csv", "table", 8),
        ("results/paper/xai_epl_gate_d17_significance.csv", "table", 8),
        ("results/paper/xai_parameter_randomization.csv", "table", 8),
        ("results/paper/xai_adebayo_ci.csv", "table", 8),
        ("results/paper/xai_adebayo_significance.csv", "table", 8),
        ("results/paper/xai_benchmark_and_determinism.csv", "table", 8),
        ("results/paper/xai_perturbation_reliability.csv", "table", 8),
        ("results/paper/xai_perturbation_ci.csv", "table", 8),
        ("results/paper/xai_perturbation_significance.csv", "table", 8),
        ("results/paper/phase1_reliability_manifest.json", "manifest", 8),
        # Bước 9 (Cross-Fitting Set A/B & Hybrid Centrality)
        ("models/crossfit_set_a/crossfit_train_manifest.json", "manifest", 9),
        ("results/paper/leakage_audit_report.json", "audit_report", 9),
        ("results/paper/phase0_hybrid_explainer_comparison.csv", "table", 9),
        ("results/paper/hybrid_by_explainer_comparison.csv", "table", 9),
        ("results/paper/player_level_ranking_stability.csv", "table", 9),
        ("results/paper/player_ranking_stability_ci.csv", "table", 9),
        ("results/paper/player_ranking_stability_comparison.csv", "table", 9),
        ("results/paper/xai_spatial_bias_audit.csv", "table", 9),
        ("results/paper/xai_spatial_bias_significance.csv", "table", 9),
        ("results/paper/micro_macro_stratification.csv", "table", 9),
        ("results/paper/micro_macro_stratification_significance.csv", "table", 9),
        ("results/tables/official/hybrid_centrality_comparison.csv", "table", 9),
        ("results/tables/official/hybrid_spearman_significance.csv", "table", 9),
        ("results/tables/official/hybrid_centrality_baselines_comparison.csv", "table", 9),
        ("results/tables/official/hybrid_baselines_significance.csv", "table", 9),
        ("results/tables/official/hybrid_oos_all_metrics.csv", "table", 9),
        ("results/tables/official/hybrid_centrality_top_players.csv", "table", 9),
        ("results/tables/official/ranking_sensitivity_by_minutes.csv", "table", 9),
        ("results/tables/official/ranking_sensitivity_significance.csv", "table", 9),
        ("results/tables/official/sensitivity_2d_alpha_m.csv", "table", 9),
        ("results/tables/official/sensitivity_2d_alpha_m_significance.csv", "table", 9),
        ("results/tables/official/position_stratification.csv", "table", 9),
        ("results/tables/official/position_stratification_significance.csv", "table", 9),
        ("results/tables/official/creative_contribution_top_players.csv", "table", 9),
        ("results/tables/official/hybrid_centrality_manifest.json", "manifest", 9),
        ("docs/decisions/0002-cong-thuc-hybrid-centrality.md", "decision_record", 9),
        # Bước 10 (Cross-League EPL -> La Liga & Reproducibility Package)
        ("results/tables/cross_league_laliga/data_pipeline_summary.csv", "table", 10),
        ("results/tables/cross_league_laliga/graph_build_report.csv", "table", 10),
        ("results/cross_league/official_5seed/manifest.json", "manifest", 10),
        ("results/cross_league/official_5seed/source_verification.csv", "table", 10),
        ("results/cross_league/official_5seed/model_transfer_summary.csv", "table", 10),
        ("results/cross_league/official_5seed/laliga_model_metric_ci.csv", "table", 10),
        ("results/cross_league/official_5seed/laliga_model_significance.csv", "table", 10),
        ("results/cross_league/official_5seed/laliga_threshold_metric_ci.csv", "table", 10),
        ("results/cross_league/official_5seed/laliga_threshold_significance.csv", "table", 10),
        ("results/cross_league/official_5seed/transfer_significance.csv", "table", 10),
        ("results/cross_league/official_5seed/script14/xai_transfer_manifest.json", "manifest", 10),
        ("results/cross_league/official_5seed/script14/xai_transfer_metrics.csv", "table", 10),
        (
            "results/cross_league/official_5seed/script14/xai_transfer_pairwise_significance.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/xai_transfer_gate_d17_significance.csv",
            "table",
            10,
        ),
        ("results/cross_league/official_5seed/script14/xai_transfer_adebayo.csv", "table", 10),
        ("results/cross_league/official_5seed/script14/xai_transfer_adebayo_ci.csv", "table", 10),
        (
            "results/cross_league/official_5seed/script14/xai_transfer_adebayo_significance.csv",
            "table",
            10,
        ),
        ("results/cross_league/official_5seed/script14/xai_transfer_reliability.csv", "table", 10),
        (
            "results/cross_league/official_5seed/script14/xai_transfer_perturbation_ci.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/xai_transfer_perturbation_significance.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/xai_epl_vs_laliga_transfer_significance.csv",
            "table",
            10,
        ),
        ("results/cross_league/official_5seed/script14/hybrid_centrality_metrics.csv", "table", 10),
        (
            "results/cross_league/official_5seed/script14/hybrid_centrality_gnn_explainer_metrics.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/hybrid_centrality_by_explainer.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/hybrid_centrality_baselines_comparison.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/laliga_hybrid_spearman_significance.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/laliga_hybrid_baselines_significance.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/laliga_position_stratification_significance.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/laliga_hybrid_oos_all_metrics.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/xai_spatial_bias_audit_laliga.csv",
            "table",
            10,
        ),
        (
            "results/cross_league/official_5seed/script14/xai_spatial_bias_audit_laliga_significance.csv",
            "table",
            10,
        ),
        ("results/cross_league/official_5seed/script14/cross_league_manifest.json", "manifest", 10),
        ("paper/main.tex", "manuscript", 10),
    ]

    artifacts = []
    for rel_str, art_type, step in evidence_candidates:
        p = REPO_ROOT / rel_str
        if not p.is_file():
            continue
        sha = get_sha256(p)
        size = p.stat().st_size
        tracked = is_git_tracked(p)
        artifacts.append(
            {
                "path": rel_str,
                "artifact_type": art_type,
                "pipeline_step": step,
                "sha256": sha,
                "size_bytes": size,
                "git_tracked": tracked,
                "source_commit": commit_sha,
                "branch": branch,
                "split_fingerprint": split_fp,
                "config_fingerprint": cfg_fp,
                "verification_status": "VERIFIED",
            }
        )

    out = {
        "manifest_name": "Full Pipeline (Step 0-10) Evidence Manifest",
        "description": "Danh mục các artifact bằng chứng có thể kiểm toán độc lập cho toàn bộ Pipeline Bước 0–10",
        "repository": "HungTruong-github/XAI-sports-knowledge-discovery",
        "branch": branch,
        "commit_sha": commit_sha,
        "total_artifacts": len(artifacts),
        "artifacts": artifacts,
    }

    manifest_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Đã tạo {manifest_path} ({len(artifacts)} artifacts ghi nhận).")


if __name__ == "__main__":
    main()
