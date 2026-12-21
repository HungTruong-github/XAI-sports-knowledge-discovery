"""Unit tests cho kiểm định thống kê ở Bước 6 (paired cluster bootstrap theo trận)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xai_football.evaluation.significance import (
    align_predictions,
    cluster_bootstrap_indices,
    compare_models,
    holm_adjust,
    two_sided_bootstrap_p,
)


def _toy_data(n_matches: int = 30, per_match: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_matches), per_match)
    y = (rng.random(len(groups)) < 0.2).astype(int)
    strong = np.clip(0.75 * y + 0.25 * rng.random(len(y)), 0, 1)  # gần như tách hoàn hảo
    random_model = rng.random(len(y))  # đoán ngẫu nhiên
    return y, groups, strong, random_model


def test_cluster_bootstrap_resamples_whole_matches():
    groups = np.array([1, 1, 1, 2, 2, 3])
    samples = cluster_bootstrap_indices(groups, n_boot=50, seed=1)
    assert len(samples) == 50
    for idx in samples:
        picked = groups[idx]
        # Mỗi trận được chọn phải xuất hiện đủ toàn bộ possession của nó (bội số kích thước)
        for g, size in ((1, 3), (2, 2), (3, 1)):
            assert np.sum(picked == g) % size == 0
    # Tất định theo seed
    again = cluster_bootstrap_indices(groups, n_boot=50, seed=1)
    assert all(np.array_equal(a, b) for a, b in zip(samples, again, strict=True))


def test_strong_model_beats_random_model_significantly():
    y, groups, strong, rand = _toy_data()
    ci_df, pairs = compare_models(
        y, groups, {"strong": [strong, strong], "random": [rand]}, n_boot=300, seed=0
    )
    row = pairs[(pairs["metric"] == "auc_pr")].iloc[0]
    assert row["model_a"] == "strong" and row["model_b"] == "random"
    assert row["diff_a_minus_b"] > 0.3
    assert row["ci95_low"] > 0
    assert row["significant_holm_0.05"]
    assert row["verdict"] == "strong tốt hơn"

    brier = pairs[pairs["metric"] == "brier_score"].iloc[0]
    assert brier["diff_a_minus_b"] < 0  # strong có Brier thấp hơn
    assert brier["verdict"] == "strong tốt hơn"

    strong_ci = ci_df[(ci_df["model"] == "strong") & (ci_df["metric"] == "auc_pr")].iloc[0]
    assert strong_ci["ci95_low"] <= strong_ci["value"] <= strong_ci["ci95_high"]


def test_identical_models_are_not_significant():
    y, groups, strong, _ = _toy_data()
    _, pairs = compare_models(y, groups, {"a": [strong], "b": [strong]}, n_boot=200, seed=0)
    assert (pairs["diff_a_minus_b"] == 0).all()
    assert not pairs["significant_holm_0.05"].any()


def test_two_sided_p_and_holm():
    assert two_sided_bootstrap_p(np.full(99, 1.0)) == pytest.approx(2 / 100)
    assert two_sided_bootstrap_p(np.linspace(-1, 1, 101)) == pytest.approx(1.0)
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_align_predictions_reorders_and_validates():
    ref = pd.DataFrame({"match_id": [1, 1, 2], "possession_id": [1, 2, 1], "y_true": [0, 1, 0]})
    shuffled = pd.DataFrame(
        {
            "match_id": [2, 1, 1],
            "possession_id": [1, 2, 1],
            "y_true": [0, 1, 0],
            "p": [0.3, 0.9, 0.1],
        }
    )
    assert align_predictions(ref, shuffled, "p").tolist() == [0.1, 0.9, 0.3]

    wrong_label = shuffled.assign(y_true=[1, 1, 0])
    with pytest.raises(ValueError, match="Nhãn"):
        align_predictions(ref, wrong_label, "p")

    missing = shuffled.iloc[:2]
    with pytest.raises(ValueError, match="không phủ"):
        align_predictions(ref, missing, "p")


def test_compare_models_rejects_length_mismatch():
    y, groups, strong, _ = _toy_data()
    with pytest.raises(ValueError):
        compare_models(y, groups, {"a": [strong[:-1]]}, n_boot=10)


@pytest.mark.parametrize("metric", ["auc_pr", "auc_roc", "brier_score"])
def test_fast_metrics_match_sklearn(metric):
    """Bản numpy dùng trong bootstrap phải cho đúng số như sklearn (kể cả khi điểm trùng nhau)."""
    from xai_football.evaluation.significance import METRIC_FUNCS, SKLEARN_METRIC_FUNCS

    rng = np.random.default_rng(7)
    for trial in range(30):
        n = int(rng.integers(20, 3000))
        y = (rng.random(n) < rng.uniform(0.05, 0.5)).astype(int)
        if y.min() == y.max():
            y[0] = 1 - y[0]
        p = rng.random(n)
        if trial % 2 == 0:
            p = np.round(p, 1)  # nhiều điểm trùng nhau
        assert METRIC_FUNCS[metric](y, p) == pytest.approx(
            SKLEARN_METRIC_FUNCS[metric](y, p), abs=1e-12
        )


def test_holm_keeps_nan_as_nan():
    """p-value không tính được (NaN) không được biến thành 1.0 và không làm lệch hệ số Holm."""
    out = holm_adjust([0.01, float("nan"), 0.03])
    assert np.isnan(out[1])
    assert out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.03)


def test_fast_ece_matches_compute_ece():
    """fast_ece dùng trong bootstrap phải khớp compute_ece từ metrics.py."""
    from xai_football.evaluation.metrics import compute_ece
    from xai_football.evaluation.significance import fast_ece

    rng = np.random.default_rng(19)
    for _ in range(15):
        y = (rng.random(500) < 0.2).astype(int)
        p = np.clip(rng.normal(0.2, 0.15, size=500), 0.0, 1.0)
        assert abs(fast_ece(y, p, n_bins=10) - compute_ece(y, p, n_bins=10)["ece"]) <= 1e-6


def test_compare_models_thresholded_and_calibration():
    """Kiểm định thresholded metrics + calibration comparison trên dữ liệu tổng hợp."""
    from xai_football.evaluation.significance import (
        compare_calibration_models,
        compare_models_thresholded,
    )

    y, groups, strong, rand = _toy_data(n_matches=25, per_match=30, seed=5)
    probs = {"strong": [strong, strong], "random": [rand, rand]}
    thresholds = {"strong": [0.5, 0.5], "random": [0.5, 0.5]}

    ci_df, pairs_df = compare_models_thresholded(
        y, groups, probs, thresholds, metrics=("accuracy", "f1"), n_boot=200, seed=1
    )
    f1_row = pairs_df[pairs_df["metric"] == "f1"].iloc[0]
    assert f1_row["diff_a_minus_b"] > 0.3
    assert bool(f1_row["significant_holm_0.05"])
    assert len(ci_df) == 4

    # Calibration test: model predictions bị lệch tỷ lệ -> Platt cải thiện ECE
    p_biased = np.clip(strong * 0.4, 0.01, 0.99)
    y_val, _, s_val, r_val = _toy_data(n_matches=20, per_match=30, seed=9)
    cal_ci, cal_within, cal_between = compare_calibration_models(
        y_val,
        y,
        groups,
        {"biased": [np.clip(s_val * 0.4, 0.01, 0.99)], "random": [r_val]},
        {"biased": [p_biased], "random": [rand]},
        n_boot=150,
        seed=2,
    )
    assert len(cal_ci) == 2 * 3 * 2
    biased_platt = cal_within[
        (cal_within["model"] == "biased")
        & (cal_within["metric"] == "ece")
        & (cal_within["model_a"] == "raw")
        & (cal_within["model_b"] == "platt")
    ].iloc[0]
    assert biased_platt["diff_a_minus_b"] > 0.05
    assert bool(biased_platt["significant_holm_0.05"])
    assert len(cal_between) > 0


def test_pairwise_cluster_metrics_and_independent_groups():
    """Kiểm định generic paired cluster bootstrap (XAI/ablation) & 2 nhóm độc lập."""
    from xai_football.evaluation.significance import (
        compare_independent_cluster_groups,
        compare_pairwise_cluster_metrics,
        compare_within_cluster_subgroups,
    )

    rng = np.random.default_rng(11)
    rows = []
    for mid in range(1, 26):
        for gid in range(20):
            base = rng.normal(0.02, 0.02)
            rows.append(
                {"match_id": mid, "possession_id": gid, "method": "good", "dfid": base + 0.08}
            )
            rows.append({"match_id": mid, "possession_id": gid, "method": "bad", "dfid": base})
    df = pd.DataFrame(rows)
    ci_df, pair_df = compare_pairwise_cluster_metrics(
        df,
        "match_id",
        "method",
        ["dfid"],
        id_cols=["match_id", "possession_id"],
        n_boot=300,
        seed=3,
    )
    assert len(ci_df) == 2
    assert pair_df.iloc[0]["diff_a_minus_b"] == pytest.approx(0.08, abs=1e-4)
    assert bool(pair_df.iloc[0]["significant_holm_0.05"])

    ind = compare_independent_cluster_groups(
        rng.normal(1.0, 0.2, 400),
        np.repeat(np.arange(20), 20),
        rng.normal(0.0, 0.2, 400),
        np.repeat(np.arange(20), 20),
        "xai_gap",
        n_boot=200,
        seed=4,
    )
    assert ind["cluster_bootstrap_p"] < 0.05
    assert ind["effect_size"] > 0.8

    within = compare_within_cluster_subgroups(
        np.r_[rng.normal(95.0, 5.0, 200), rng.normal(60.0, 5.0, 200)],
        np.r_[np.repeat(np.arange(20), 10), np.repeat(np.arange(20), 10)],
        np.r_[np.ones(200), np.zeros(200)],
        "final_x",
        n_boot=200,
        seed=4,
    )
    assert within["diff_a_minus_b"] > 25.0
    assert within["cluster_bootstrap_p"] < 0.05


def test_steiger_dependent_correlations_and_ranking_stability_ci():
    """Steiger Z, attenuation test và ranking stability bootstrap CI."""
    from xai_football.evaluation.significance import (
        bootstrap_player_ranking_stability_ci,
        compare_dependent_correlations,
        compare_player_ranking_stability,
        steiger_z_test,
        test_correlation_attenuation,
    )

    z_same, p_same = steiger_z_test(0.5, 0.5, 0.9, 200)
    assert z_same == 0.0 and p_same == 1.0
    z_diff, p_diff = steiger_z_test(0.75, 0.25, 0.5, 200)
    assert z_diff > 4.0 and p_diff < 1e-4

    rng = np.random.default_rng(7)
    n = 150
    y = rng.normal(size=n)
    a = 0.8 * y + 0.3 * rng.normal(size=n)
    b = 0.2 * y + 0.8 * rng.normal(size=n)
    teams = np.repeat(np.arange(15), 10)
    df = pd.DataFrame({"target": y, "a": a, "b": b, "team": teams})
    cmp = compare_dependent_correlations(
        df, "target", "a", "b", cluster_col="team", n_boot=200, seed=1
    )
    assert cmp["delta_rho"] > 0.3 and cmp["steiger_p"] < 0.01 and cmp["player_boot_p"] < 0.05

    att = test_correlation_attenuation(
        df, "a", "b", "target", cluster_col="team", n_boot=200, seed=1
    )
    assert att["attenuation_pct"] > 50.0

    scores = rng.normal(size=(40, 3))
    stable = pd.DataFrame(
        {
            "player_id": np.arange(40),
            "s1": scores[:, 0],
            "s2": scores[:, 0] + 0.05 * rng.normal(size=40),
            "s3": scores[:, 0] + 0.05 * rng.normal(size=40),
        }
    )
    noisy = pd.DataFrame(
        {
            "player_id": np.arange(40),
            "s1": rng.normal(size=40),
            "s2": rng.normal(size=40),
            "s3": rng.normal(size=40),
        }
    )
    ci_s = bootstrap_player_ranking_stability_ci(
        stable, ["s1", "s2", "s3"], top_ks=(10,), n_boot=100, seed=2
    )
    assert ci_s["icc_2_1_ci95_low"] <= ci_s["icc_2_1"] <= ci_s["icc_2_1_ci95_high"]
    diff_rows = compare_player_ranking_stability(
        stable, noisy, ["s1", "s2", "s3"], top_ks=(10,), n_boot=100, seed=2
    )
    icc_row = next(r for r in diff_rows if r["metric"] == "icc_2_1")
    assert icc_row["diff_a_minus_b"] > 0.5 and icc_row["p_value"] < 0.05


def test_fast_compare_models_exact_equivalence():
    """Vectorized weighted cumsum trong compare_models phải khớp tuyệt đối với bootstrap_metric_matrix."""
    from xai_football.evaluation.significance import (
        bootstrap_metric_matrix,
        cluster_bootstrap_indices,
        two_sided_bootstrap_p,
    )

    y, groups, strong, rand = _toy_data(n_matches=20, per_match=35, seed=123)
    # Có nhiều điểm trùng nhau để kiểm tra tie handling
    s_tied = np.round(strong, 1)
    r_tied = np.round(rand, 1)
    probs = {"a": [strong, s_tied], "b": [rand, r_tied]}
    ci_df, pairs_df = compare_models(y, groups, probs, n_boot=100, seed=17)

    samples = cluster_bootstrap_indices(groups, n_boot=100, seed=17)
    for metric in ("auc_pr", "auc_roc", "brier_score"):
        mat_a = bootstrap_metric_matrix(y, probs["a"], samples, metric)
        mat_b = bootstrap_metric_matrix(y, probs["b"], samples, metric)
        diffs = mat_a - mat_b
        row_a = ci_df[(ci_df["model"] == "a") & (ci_df["metric"] == metric)].iloc[0]
        assert row_a["ci95_low"] == pytest.approx(
            round(float(np.nanpercentile(mat_a, 2.5)), 4), abs=1e-4
        )
        assert row_a["ci95_high"] == pytest.approx(
            round(float(np.nanpercentile(mat_a, 97.5)), 4), abs=1e-4
        )
        prow = pairs_df[pairs_df["metric"] == metric].iloc[0]
        assert prow["p_value"] == pytest.approx(round(two_sided_bootstrap_p(diffs), 4), abs=1e-4)
