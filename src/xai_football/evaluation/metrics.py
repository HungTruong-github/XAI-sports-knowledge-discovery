"""Bước 6 — Độ đo đánh giá mô hình dự đoán (Bài toán 1).

Tham chiếu: docs/Quy_trinh_XAI_Football.md, mục 6 và phản hồi GV ngày 25/08.

Bộ độ đo:
    - Accuracy (chỉ tham khảo)
    - Precision, Recall, F1-score
    - AUC-ROC (độc lập với ngưỡng)
    - AUC-PR (độ đo chính — độc lập với ngưỡng, phù hợp lớp mất cân bằng)
    - Brier score (độ đo độ tin cậy/calibration)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_threshold(
    y_true: np.ndarray | list[int | float],
    y_prob: np.ndarray | list[float],
    metric: str = "f1",
    n_thresholds: int = 100,
) -> float:
    """Tìm ngưỡng nhị phân tối ưu trên tập Validation (mặc định tối ưu F1-score).

    Quy tắc:
        - CHỈ ĐƯỢC CHẠY TRÊN TẬP VALIDATION. Tuyệt đối không dùng tập Test để tìm ngưỡng.
        - Ngưỡng tìm được sẽ được cố định và chuyển sang tập Test để đánh giá khách quan.

    Args:
        y_true: Nhãn thực tế (0 hoặc 1).
        y_prob: Xác suất dự đoán thuộc lớp 1.
        metric: Tên độ đo cần tối ưu (mặc định: 'f1').
        n_thresholds: Số lượng ngưỡng quét đều trong khoảng (0.05, 0.95).

    Returns:
        Ngưỡng tối ưu (float, làm tròn 4 chữ số thập phân).
    """
    y_t = np.asarray(y_true).astype(int)
    y_p = np.clip(np.asarray(y_prob).astype(float), 0.0, 1.0)

    if len(np.unique(y_t)) <= 1:
        return 0.5

    thresholds = np.linspace(0.05, 0.95, n_thresholds)
    best_thresh = 0.5
    best_score = -1.0

    for th in thresholds:
        y_pred = (y_p >= th).astype(int)
        if metric == "f1":
            score = float(f1_score(y_t, y_pred, zero_division=0))
        elif metric == "precision":
            score = float(precision_score(y_t, y_pred, zero_division=0))
        elif metric == "recall":
            score = float(recall_score(y_t, y_pred, zero_division=0))
        elif metric == "accuracy":
            score = float(accuracy_score(y_t, y_pred))
        else:
            raise ValueError(f"Metric {metric} không được hỗ trợ để tìm threshold.")

        if score > best_score:
            best_score = score
            best_thresh = float(th)

    return round(best_thresh, 4)


def compute_binary_metrics(
    y_true: np.ndarray | list[int | float],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Tính toàn bộ bộ độ đo đánh giá cho bài toán phân loại nhị phân.

    Lưu ý:
        - AUC-ROC và AUC-PR được tính trực tiếp từ xác suất liên tục y_prob,
          hoàn toàn độc lập với ngưỡng phân loại `threshold`.
        - Accuracy, Precision, Recall, F1 phụ thuộc vào `threshold`.

    Args:
        y_true: Nhãn thực tế (0 hoặc 1).
        y_prob: Xác suất dự đoán thuộc lớp 1 (trong đoạn [0, 1]).
        threshold: Ngưỡng quyết định nhị phân (mặc định 0.5).

    Returns:
        dict chứa accuracy, precision, recall, f1, auc_roc, auc_pr, brier_score, threshold.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.clip(np.asarray(y_prob).astype(float), 0.0, 1.0)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    # Tránh crash nếu một tập toàn 0 hoặc toàn 1 (ví dụ batch quá nhỏ)
    has_both_classes = len(np.unique(y_true_arr)) > 1

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    auc_roc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.5
    auc_pr = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if has_both_classes
        else float(np.mean(y_true_arr))
    )
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auc_roc": round(auc_roc, 4),
        "auc_pr": round(auc_pr, 4),
        "brier_score": round(brier, 4),
        "threshold": round(float(threshold), 4),
    }


def _probs_to_logits(y_prob: np.ndarray | list[float], eps: float = 1e-6) -> np.ndarray:
    """Convert clipped probabilities in (0, 1) to log-odds logits."""
    probs = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)
    return np.log(probs / (1.0 - probs))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(np.asarray(logits, dtype=float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def compute_ece(
    y_true: np.ndarray | list[int | float],
    y_prob: np.ndarray | list[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute equal-width Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n_total = len(y_true_arr)
    if n_total == 0:
        raise ValueError("y_true must not be empty")

    bin_idx = np.minimum((y_prob_arr * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    mce = 0.0
    bin_counts: list[int] = []
    bin_confidences: list[float] = []
    bin_accuracies: list[float] = []

    for b in range(n_bins):
        mask = bin_idx == b
        count = int(np.sum(mask))
        bin_counts.append(count)
        if count == 0:
            bin_confidences.append(0.0)
            bin_accuracies.append(0.0)
            continue
        conf = float(np.mean(y_prob_arr[mask]))
        acc = float(np.mean(y_true_arr[mask]))
        gap = abs(acc - conf)
        ece += (count / n_total) * gap
        mce = max(mce, gap)
        bin_confidences.append(round(conf, 6))
        bin_accuracies.append(round(acc, 6))

    return {
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "n_bins": int(n_bins),
        "bin_counts": bin_counts,
        "bin_confidences": bin_confidences,
        "bin_accuracies": bin_accuracies,
    }


def compute_brier_decomposition(
    y_true: np.ndarray | list[int | float],
    y_prob: np.ndarray | list[float],
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Murphy (1973) Brier score decomposition: REL - RES + UNC."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n_total = len(y_true_arr)
    if n_total == 0:
        raise ValueError("y_true must not be empty")

    base_rate = float(np.mean(y_true_arr))
    uncertainty = base_rate * (1.0 - base_rate)
    bin_idx = np.minimum((y_prob_arr * n_bins).astype(int), n_bins - 1)

    reliability = 0.0
    resolution = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(np.sum(mask))
        if count == 0:
            continue
        conf = float(np.mean(y_prob_arr[mask]))
        acc = float(np.mean(y_true_arr[mask]))
        weight = count / n_total
        reliability += weight * ((conf - acc) ** 2)
        resolution += weight * ((acc - base_rate) ** 2)

    brier_exact = float(brier_score_loss(y_true_arr, y_prob_arr))
    brier_reconstructed = float(reliability - resolution + uncertainty)
    return {
        "brier_score": round(brier_exact, 6),
        "brier_reliability": round(float(reliability), 6),
        "brier_resolution": round(float(resolution), 6),
        "brier_uncertainty": round(float(uncertainty), 6),
        "brier_reconstructed": round(brier_reconstructed, 6),
    }


def fit_temperature_scaling(
    y_val: np.ndarray | list[int | float],
    p_val: np.ndarray | list[float],
) -> float:
    """Fit post-hoc temperature T > 0 on validation predictions by minimizing NLL."""
    y_arr = np.asarray(y_val, dtype=float)
    logits = _probs_to_logits(p_val)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 1.0

    def _nll(log_t: float) -> float:
        temp = float(np.exp(log_t))
        probs = np.clip(_sigmoid(logits / temp), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_arr * np.log(probs) + (1.0 - y_arr) * np.log(1.0 - probs)))

    res = minimize_scalar(_nll, bounds=(-4.0, 4.0), method="bounded")
    return float(np.exp(res.x))


def apply_temperature_scaling(
    y_prob: np.ndarray | list[float],
    temperature: float,
) -> np.ndarray:
    """Apply fitted temperature scalar T > 0 to probability predictions."""
    if temperature <= 0:
        raise ValueError("temperature must be strictly positive")
    return _sigmoid(_probs_to_logits(y_prob) / float(temperature))


def fit_platt_scaling(
    y_val: np.ndarray | list[int | float],
    p_val: np.ndarray | list[float],
) -> tuple[float, float]:
    """Fit logistic Platt recalibration (coef, intercept) on validation log-odds."""
    y_arr = np.asarray(y_val, dtype=int)
    logits = _probs_to_logits(p_val).reshape(-1, 1)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 1.0, 0.0

    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    clf.fit(logits, y_arr)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def apply_platt_scaling(
    y_prob: np.ndarray | list[float],
    coef: float,
    intercept: float,
) -> np.ndarray:
    """Apply fitted Platt logistic parameters (coef, intercept) to probabilities."""
    return _sigmoid(float(coef) * _probs_to_logits(y_prob) + float(intercept))
