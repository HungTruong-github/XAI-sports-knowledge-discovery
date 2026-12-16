"""Bước 6 — Đánh giá Bài toán 1 (dự đoán).

Bộ độ đo đã thống nhất:
    Accuracy (chỉ tham khảo), Precision, Recall, F1,
    AUC-ROC, AUC-PR (độ đo chính do mất cân bằng lớp),
    Brier score, ECE, Brier decomposition, và hiệu chỉnh hậu kiểm (calibration).
"""

from xai_football.evaluation.metrics import (
    apply_platt_scaling,
    apply_temperature_scaling,
    compute_binary_metrics,
    compute_brier_decomposition,
    compute_ece,
    find_best_threshold,
    fit_platt_scaling,
    fit_temperature_scaling,
)

__all__ = [
    "apply_platt_scaling",
    "apply_temperature_scaling",
    "compute_binary_metrics",
    "compute_brier_decomposition",
    "compute_ece",
    "find_best_threshold",
    "fit_platt_scaling",
    "fit_temperature_scaling",
]
