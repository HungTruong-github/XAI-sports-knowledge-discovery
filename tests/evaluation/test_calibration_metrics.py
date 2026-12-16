"""Unit tests cho Bước 6 — Calibration metrics (ECE, Brier decomposition, Temperature/Platt scaling)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from xai_football.evaluation.metrics import (
    apply_platt_scaling,
    apply_temperature_scaling,
    compute_brier_decomposition,
    compute_ece,
    fit_platt_scaling,
    fit_temperature_scaling,
)


def _synthetic_miscalibrated_data(
    n: int = 800, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.4, size=n * 2)
    true_p = 1.0 / (1.0 + np.exp(-(-1.8 + z)))
    y = rng.binomial(1, true_p)

    # Simulate class-weighted inflation (positive log-odds shift + steep temperature)
    inflated_logits = 1.6 * (-1.8 + z) + 1.5
    p_inflated = 1.0 / (1.0 + np.exp(-inflated_logits))
    return y[:n], p_inflated[:n], y[n:], p_inflated[n:]


def test_brier_decomposition_identity():
    y_val, p_val, _, _ = _synthetic_miscalibrated_data(n=500, seed=11)
    ece = compute_ece(y_val, p_val, n_bins=10)
    decomp = compute_brier_decomposition(y_val, p_val, n_bins=10)

    assert 0.0 <= ece["ece"] <= 1.0
    assert 0.0 <= ece["mce"] <= 1.0
    assert sum(ece["bin_counts"]) == len(y_val)
    assert np.isclose(
        decomp["brier_reconstructed"],
        decomp["brier_reliability"] - decomp["brier_resolution"] + decomp["brier_uncertainty"],
        atol=1e-6,
    )


def test_temperature_scaling_preserves_ranking_and_improves_brier():
    y_val, p_val, y_test, p_test = _synthetic_miscalibrated_data(n=800, seed=19)
    temp = fit_temperature_scaling(y_val, p_val)
    assert temp > 0.0
    p_cal = apply_temperature_scaling(p_test, temp)

    # Strict monotonicity in logit preserves ROC-AUC and PR-AUC identically
    assert np.isclose(roc_auc_score(y_test, p_cal), roc_auc_score(y_test, p_test), atol=1e-6)
    assert np.isclose(
        average_precision_score(y_test, p_cal), average_precision_score(y_test, p_test), atol=1e-6
    )
    assert brier_score_loss(y_test, p_cal) < brier_score_loss(y_test, p_test)


def test_platt_scaling_reduces_inflated_brier_and_ece():
    y_val, p_val, y_test, p_test = _synthetic_miscalibrated_data(n=800, seed=23)
    coef, intercept = fit_platt_scaling(y_val, p_val)
    p_platt = apply_platt_scaling(p_test, coef, intercept)

    raw_brier = float(brier_score_loss(y_test, p_test))
    cal_brier = float(brier_score_loss(y_test, p_platt))
    raw_ece = compute_ece(y_test, p_test, n_bins=10)["ece"]
    cal_ece = compute_ece(y_test, p_platt, n_bins=10)["ece"]

    assert cal_brier < raw_brier
    assert cal_ece < raw_ece


def test_calibration_edge_cases():
    with pytest.raises(ValueError):
        compute_ece([], [], n_bins=10)
    with pytest.raises(ValueError):
        compute_ece([0, 1], [0.2, 0.8], n_bins=0)
    with pytest.raises(ValueError):
        apply_temperature_scaling([0.3, 0.7], temperature=0.0)

    assert fit_temperature_scaling([1, 1, 1], [0.8, 0.7, 0.9]) == 1.0
    assert fit_platt_scaling([0, 0, 0], [0.1, 0.2, 0.3]) == (1.0, 0.0)
