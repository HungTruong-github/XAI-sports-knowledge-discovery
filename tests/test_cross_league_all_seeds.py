"""Kiểm tra kết quả kiểm thử ngoài EPL -> La Liga với 4 GNN x 5 seed.

Sinh bởi scripts/16_evaluate_cross_league_all_seeds.py. Bỏ qua nếu chưa có kết quả
(checkpoint và dữ liệu không nằm trong git).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cross_league" / "official_5seed"
MODELS = ["gcn", "gatv2", "graphsage", "mpnn"]
SEEDS = [42, 123, 456, 789, 1024]

pytestmark = pytest.mark.skipif(not (OUT / "manifest.json").exists(), reason="chưa chạy scripts/16")


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def per_seed() -> pd.DataFrame:
    return pd.read_csv(OUT / "per_seed_metrics.csv")


@pytest.fixture(scope="module")
def pred() -> pd.DataFrame:
    path = OUT / "predictions_laliga.parquet"
    if not path.exists():  # *.parquet không nằm trong git
        pytest.skip("thiếu predictions_laliga.parquet — chạy lại scripts/16")
    return pd.read_parquet(path)


def test_protocol_is_pure_external_test(manifest):
    p = manifest["protocol"]
    assert p["training_on_target"] is False
    assert p["fine_tuning_on_target"] is False
    assert p["threshold_reselected_on_target"] is False
    assert manifest["checks"]["match_id_overlap_with_epl"] == 0


def test_all_20_checkpoints_reproduce_epl_test():
    ver = pd.read_csv(OUT / "source_verification.csv")
    assert len(ver) == 20
    assert set(zip(ver.model, ver.seed)) == {(m, s) for m in MODELS for s in SEEDS}
    assert (ver.status == "PASS").all()
    assert ver.max_abs_prob_diff.max() <= 1e-4
    assert ver.max_abs_metric_diff.max() <= 6e-4


def test_epl_side_matches_committed_table(per_seed):
    ref = pd.read_csv(ROOT / "results/reproducibility/all_models_test_metrics_all_seeds.csv")
    names = {"gcn": "GCN", "gatv2": "GATv2", "graphsage": "GraphSAGE", "mpnn": "MPNN"}
    epl = per_seed[per_seed.domain == "epl_test"]
    for m in MODELS:
        for s in SEEDS:
            got = epl[(epl.model == m) & (epl.seed == s)].iloc[0]
            exp = ref[ref.model.str.startswith(names[m]) & (ref.seed == s)].iloc[0]
            assert abs(got.auc_pr - exp.auc_pr) <= 6e-4
            assert abs(got.auc_roc - exp.auc_roc) <= 6e-4
            assert abs(got.threshold - exp.threshold) <= 1e-9


def test_target_covers_whole_laliga_season(per_seed, pred, manifest):
    ll = per_seed[per_seed.domain == "laliga"]
    assert len(ll) == 20
    assert (ll.n_matches == 380).all()
    assert (ll.n_graphs == len(pred)).all()
    assert pred.match_id.nunique() == 380
    assert not pred.duplicated(["match_id", "possession_id"]).any()
    assert manifest["target_domain"]["graphs"] == len(pred)
    idx_path = ROOT / "data/processed/cross_league_laliga/graph_index.parquet"
    if idx_path.exists():
        idx = pd.read_parquet(idx_path)
        assert len(idx) == len(pred)
        assert (idx.y.to_numpy() == pred.y_true.to_numpy()).all()


def test_metrics_recomputed_from_saved_predictions(per_seed, pred):
    y = pred.y_true.to_numpy()
    ll = per_seed[per_seed.domain == "laliga"].set_index(["model", "seed"])
    for m in MODELS:
        for s in SEEDS:
            p = pred[f"{m}_s{s}"].to_numpy(dtype=float)
            assert ((p >= 0) & (p <= 1)).all()
            row = ll.loc[(m, s)]
            assert abs(average_precision_score(y, p) - row.auc_pr) < 1e-5
            assert abs(roc_auc_score(y, p) - row.auc_roc) < 1e-5
            assert abs(brier_score_loss(y, p) - row.brier_score) < 1e-5
        assert np.allclose(
            pred[f"{m}_mean"], pred[[f"{m}_s{s}" for s in SEEDS]].mean(axis=1), atol=1e-6
        )


def test_summary_is_mean_of_seeds_and_ci_brackets_it(per_seed):
    summ = pd.read_csv(OUT / "model_transfer_summary.csv").set_index("model")
    for m in MODELS:
        for metric in ("auc_pr", "auc_roc", "brier_score"):
            for dom in ("epl_test", "laliga"):
                vals = per_seed[(per_seed.model == m) & (per_seed.domain == dom)][metric]
                mean = summ.loc[m, f"{dom}_{metric}_mean"]
                assert abs(vals.mean() - mean) < 6e-5
                assert (
                    summ.loc[m, f"{dom}_{metric}_ci_lo"]
                    <= mean
                    <= summ.loc[m, f"{dom}_{metric}_ci_hi"]
                )
            d = summ.loc[m, f"delta_{metric}"]
            assert (
                abs(
                    d
                    - (
                        summ.loc[m, f"laliga_{metric}_mean"]
                        - summ.loc[m, f"epl_test_{metric}_mean"]
                    )
                )
                < 2.1e-4
            )
            assert summ.loc[m, f"delta_{metric}_ci_lo"] <= d <= summ.loc[m, f"delta_{metric}_ci_hi"]


def test_checkpoint_fingerprints(manifest):
    cks = manifest["checkpoints"]
    assert len(cks) == 20
    official = (ROOT / "results/metadata/official/experiment_manifest.json").read_text(
        encoding="utf-8"
    )
    best = {"gcn": 789, "mpnn": 456, "gatv2": 1024, "graphsage": 1024}
    for c in cks:
        path = ROOT / c["path"]
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == c["sha256"]
        if best[c["model"]] == c["seed"]:
            assert (
                c["sha256"] in official
            ), "checkpoint tốt nhất phải trùng SHA với lần chạy chính thức"
