"""Kiểm định tính đồng bộ xuyên suốt Pipeline (Bước 5, 6, 7, 8 và 10).

Bảo đảm toàn bộ kết quả dự đoán (20 checkpoint GNN + 5 seed baselines), giải thích XAI EPL
(tập chuẩn 1.222 đồ thị Test), và chuyển giao La Liga (46.480 đồ thị RQ1 + 1.200 đồ thị RQ2)
đều truy vết về cùng một bộ trọng số checkpoint SHA-256 và quy mô mẫu đồng nhất.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 456, 789, 1024]
GNN_MODELS = ["mpnn", "gcn", "gatv2", "graphsage"]
EXPECTED_BEST_SEEDS = {"mpnn": 456, "gcn": 789, "gatv2": 1024, "graphsage": 1024}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(rel_path: str) -> dict:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def test_all_20_gnn_checkpoints_and_baselines_present_and_synced() -> None:
    """Đủ 20 checkpoint .pt, 5 models.joblib và chữ ký SHA-256 khớp tuyệt đối."""
    for model in GNN_MODELS:
        best_seed = EXPECTED_BEST_SEEDS[model]
        for seed in SEEDS:
            ckpt = REPO_ROOT / "experiments" / "official" / model / str(seed) / "best_model.pt"
            assert ckpt.is_file(), f"Thiếu checkpoint {ckpt}"
        best_ckpt = REPO_ROOT / "models" / "official" / f"{model}_best.pt"
        exp_best_ckpt = REPO_ROOT / "experiments" / "official" / model / "best_model.pt"
        seed_best_ckpt = (
            REPO_ROOT / "experiments" / "official" / model / str(best_seed) / "best_model.pt"
        )
        assert best_ckpt.is_file(), f"Thiếu đại diện {best_ckpt}"
        expected_sha = _sha256(seed_best_ckpt)
        assert _sha256(best_ckpt) == expected_sha
        assert _sha256(exp_best_ckpt) == expected_sha

    for seed in SEEDS:
        # Đồng bộ 1-1 giữa paper_mpnn_5seed và experiments/official/mpnn
        p_ckpt = REPO_ROOT / "models" / "paper_mpnn_5seed" / str(seed) / "best_model.pt"
        e_ckpt = REPO_ROOT / "experiments" / "official" / "mpnn" / str(seed) / "best_model.pt"
        assert p_ckpt.is_file(), f"Thiếu {p_ckpt}"
        assert _sha256(p_ckpt) == _sha256(e_ckpt)

        # Kiểm tra 5 bundle models.joblib của tabular baselines
        base_bundle = (
            REPO_ROOT / "experiments" / "official" / "baselines" / str(seed) / "models.joblib"
        )
        assert base_bundle.is_file(), f"Thiếu {base_bundle}"


def test_step5_and_step6_tables_and_calibration_consistency() -> None:
    """Bước 5 & 6: model_comparison, calibration và compact predictions khớp hoàn toàn."""
    mc = pd.read_csv(REPO_ROOT / "results" / "tables" / "official" / "model_comparison.csv")
    assert len(mc) == 7
    assert (mc["n_runs"] == 5).all()
    assert mc["complete"].astype(bool).all()

    cal = pd.read_csv(REPO_ROOT / "results" / "tables" / "official" / "calibration_comparison.csv")
    official_gnns = cal[cal["scope"] == "5seed_official"].set_index("model")
    assert set(official_gnns.index) == set(GNN_MODELS)

    mc_map = {str(r["model"]).split()[0].lower(): float(r["auc_pr"]) for _, r in mc.iterrows()}
    for m in GNN_MODELS:
        assert abs(float(official_gnns.loc[m, "auc_pr_mean"]) - mc_map[m]) <= 1e-4

    compact = pd.read_csv(
        REPO_ROOT / "results" / "reproducibility" / "official_test_predictions_compact.csv.gz"
    )
    assert len(compact) == 6646
    assert list(compact.columns) == [
        "match_id",
        "possession_id",
        "y_true",
        "mpnn_prob",
        "rf_prob",
        "lr_prob",
        "ann_prob",
    ]


def test_epl_xai_uniform_1222_sample_and_checkpoint_provenance() -> None:
    """Bước 7–8 EPL: mọi phép thử XAI chính dùng đúng 1.222 đồ thị và đúng 5 SHA MPNN."""
    expected_shas = {
        s: _sha256(REPO_ROOT / "experiments" / "official" / "mpnn" / str(s) / "best_model.pt")
        for s in SEEDS
    }

    samples_meta = _load_json("results/metadata/official/canonical_xai_samples.json")
    assert samples_meta["samples"]["epl_test_official"]["n_graphs"] == 1222
    assert samples_meta["samples"]["epl_val_dev"]["n_graphs"] == 200
    assert samples_meta["samples"]["epl_train_pg"]["n_graphs"] == 500
    for v in samples_meta["module_sizes"].values():
        assert int(v) == 1222

    d17 = pd.read_csv(REPO_ROOT / "results" / "paper" / "xai_gate_d17_extended.csv")
    assert len(d17) == 6
    assert (d17["n_graphs"] == 1222).all()
    assert (d17["n_checkpoints"] == 5).all()
    assert (d17["ref_ckpt_seed"] == 456).all()

    adb = pd.read_csv(REPO_ROOT / "results" / "paper" / "xai_parameter_randomization.csv")
    assert (adb["n_graphs"] == 1222).all()
    assert (adb["n_checkpoints"] == 5).all()

    bench = pd.read_csv(REPO_ROOT / "results" / "paper" / "xai_benchmark_and_determinism.csv")
    non_train = bench[bench["scope"] != "train"]
    assert (non_train["n_graphs"] == 1222).all()

    pert = pd.read_csv(REPO_ROOT / "results" / "paper" / "xai_perturbation_reliability.csv")
    assert (pert["n_graphs_per_ckpt"] == 1222).all()
    assert set(pert["scope"].unique()) == {"5seed_1222g", "ref_seed456_1222g"}

    p1_man = _load_json("results/paper/phase1_reliability_manifest.json")
    assert p1_man["official_mpnn_sha256"] == expected_shas[456]
    assert int(p1_man["val_selected_seed"]) == 456
    for ck in p1_man["five_seed_mpnn_checkpoints"]:
        assert ck["sha256"] == expected_shas[int(ck["seed"])]

    off_man = _load_json("results/xai/official/mpnn/official_test/xai_run_manifest.json")
    assert off_man["model_checkpoint_sha256"] == expected_shas[456]
    assert int(off_man["n_graphs_explained"]) == 1222


def test_laliga_uniform_1200_and_20_checkpoint_provenance() -> None:
    """Bước 10 La Liga: 20/20 source verification PASS và đủ 1.200 đồ thị × 5 seed khớp SHA."""
    sv = pd.read_csv(
        REPO_ROOT / "results" / "cross_league" / "official_5seed" / "source_verification.csv"
    )
    assert len(sv) == 20
    assert (sv["status"] == "PASS").all()

    expected_mpnn_shas = {
        s: _sha256(REPO_ROOT / "experiments" / "official" / "mpnn" / str(s) / "best_model.pt")
        for s in SEEDS
    }
    ll_man = _load_json("results/cross_league/official_5seed/script14/xai_transfer_manifest.json")
    assert ll_man["n_laliga_eval_graphs"] == 1200
    assert ll_man["n_gnn_seed_graphs"] == 1200
    assert ll_man["n_adebayo_graphs"] == 1200
    assert ll_man["n_pert_graphs"] == 1200
    assert ll_man["val_selected_seed"] == 456
    for ck in ll_man["checkpoints"]:
        assert ck["sha256"] == expected_mpnn_shas[int(ck["seed"])]

    for subdir in [
        REPO_ROOT / "results" / "cross_league" / "official_5seed" / "script14",
        REPO_ROOT / "results" / "cross_league",
    ]:
        xm = pd.read_csv(subdir / "xai_transfer_metrics.csv")
        assert (xm["n_graphs"] == 1200).all()
        assert (xm["n_checkpoints"] == 5).all()

        xckpt = pd.read_csv(subdir / "xai_transfer_by_checkpoint.csv")
        assert len(xckpt) == 30
        assert (xckpt["n_graphs"] == 1200).all()

        xadb = pd.read_csv(subdir / "xai_transfer_adebayo.csv")
        assert (xadb["n_graphs"] == 1200).all()
        assert (xadb["n_checkpoints"] == 5).all()

        xpert = pd.read_csv(subdir / "xai_transfer_reliability.csv")
        assert (xpert["n_graphs_per_ckpt"] == 1200).all()
        assert set(xpert["scope"].unique()) == {"5seed_1200g", "ref_seed456_1200g"}


def test_statistical_significance_suite_outputs_valid() -> None:
    """Toàn bộ 14 nhóm bảng kiểm định ý nghĩa thống kê & CI (Bước 1–10) tồn tại và hợp lệ."""
    # Bảo toàn bất biến 63 dòng cho significance_tests.csv
    main_sig = pd.read_csv(REPO_ROOT / "results" / "tables" / "official" / "significance_tests.csv")
    assert len(main_sig) == 63

    expected_tables = [
        # Bước 1-2 & Data descriptive + Step 5 RF permutation
        "results/tables/official/data_significance.csv",
        "results/tables/official/final_x_significance.csv",
        "results/tables/official/rf_permutation_significance.csv",
        # Bước 3-6 Prediction / Graph / Readout / Calibration / Baseline ablation
        "results/tables/official/graph_sensitivity_ci.csv",
        "results/tables/official/graph_sensitivity_significance.csv",
        "results/tables/official/model_threshold_metric_ci.csv",
        "results/tables/official/significance_tests_threshold.csv",
        "results/tables/official/baseline_feature_ablation_ci.csv",
        "results/tables/official/baseline_feature_ablation_significance.csv",
        "results/tables/official/readout_metric_ci.csv",
        "results/tables/official/readout_significance.csv",
        "results/tables/official/calibration_ci.csv",
        "results/tables/official/calibration_significance.csv",
        # Bước 7-8 EPL XAI
        "results/xai/official/mpnn/official_test/xai_pairwise_ci.csv",
        "results/xai/official/mpnn/official_test/xai_pairwise_significance.csv",
        "results/xai/official/mpnn/official_test/xai_gate_d17_significance.csv",
        "results/paper/xai_epl_pairwise_significance.csv",
        "results/paper/xai_epl_gate_d17_significance.csv",
        "results/paper/xai_adebayo_ci.csv",
        "results/paper/xai_adebayo_significance.csv",
        "results/paper/xai_perturbation_ci.csv",
        "results/paper/xai_perturbation_significance.csv",
        # Bước 9 EPL Player XAI & Hybrid Centrality
        "results/paper/player_ranking_stability_ci.csv",
        "results/paper/player_ranking_stability_comparison.csv",
        "results/paper/micro_macro_stratification_significance.csv",
        "results/paper/xai_spatial_bias_significance.csv",
        "results/tables/official/hybrid_spearman_significance.csv",
        "results/tables/official/hybrid_baselines_significance.csv",
        "results/tables/official/hybrid_oos_all_metrics.csv",
        "results/tables/official/ranking_sensitivity_significance.csv",
        "results/tables/official/sensitivity_2d_alpha_m_significance.csv",
        "results/tables/official/position_stratification_significance.csv",
        # Bước 10 La Liga RQ1-RQ3 & Cross-League Transfer
        "results/cross_league/official_5seed/laliga_model_metric_ci.csv",
        "results/cross_league/official_5seed/laliga_model_significance.csv",
        "results/cross_league/official_5seed/laliga_threshold_metric_ci.csv",
        "results/cross_league/official_5seed/laliga_threshold_significance.csv",
        "results/cross_league/official_5seed/transfer_significance.csv",
    ]
    laliga_synced_tables = [
        "xai_transfer_pairwise_significance.csv",
        "xai_transfer_gate_d17_significance.csv",
        "xai_transfer_adebayo_ci.csv",
        "xai_transfer_adebayo_significance.csv",
        "xai_transfer_perturbation_ci.csv",
        "xai_transfer_perturbation_significance.csv",
        "xai_epl_vs_laliga_transfer_significance.csv",
        "laliga_hybrid_spearman_significance.csv",
        "laliga_hybrid_baselines_significance.csv",
        "laliga_position_stratification_significance.csv",
        "laliga_hybrid_oos_all_metrics.csv",
        "xai_spatial_bias_audit_laliga.csv",
        "xai_spatial_bias_audit_laliga_significance.csv",
    ]
    for name in laliga_synced_tables:
        expected_tables.append(f"results/cross_league/official_5seed/script14/{name}")
        expected_tables.append(f"results/cross_league/{name}")

    for rel in expected_tables:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Thiếu bảng thống kê {rel}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Bảng rỗng: {rel}"

        pcols = [
            c
            for c in df.columns
            if c.startswith("p_val") or c.endswith("_p") or "bootstrap_p" in c or "holm" in c
        ]
        for c in pcols:
            if df[c].dtype.kind in "fi":
                vals = df[c].dropna()
                if len(vals) > 0:
                    assert (vals >= -1e-9).all() and (
                        vals <= 1.0 + 1e-9
                    ).all(), f"Giá trị p ngoài [0, 1] ở {rel}:{c}"

        if "p_value" in df.columns and "p_value_holm" in df.columns:
            both = df[["p_value", "p_value_holm"]].dropna()
            if len(both) > 0:
                assert (
                    both["p_value_holm"] >= both["p_value"] - 1e-9
                ).all(), f"Holm < p_raw ở {rel}"
