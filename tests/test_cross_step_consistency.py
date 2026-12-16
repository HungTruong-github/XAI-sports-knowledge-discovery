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
