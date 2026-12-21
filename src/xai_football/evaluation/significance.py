"""Bước 6 — Kiểm định ý nghĩa thống kê khi so sánh các mô hình (Bài toán 1).

Vì sao cần: bảng mean ± std qua 5 seed chỉ phản ánh dao động do khởi tạo ngẫu
nhiên. Nó KHÔNG cho biết chênh lệch giữa hai mô hình có vượt qua dao động do
chọn tập test hay không (tập test chỉ có 57 trận).

Phương pháp — paired cluster bootstrap theo TRẬN:
    1. Mọi mô hình được đánh giá trên cùng một tập đồ thị test (ghép theo
       khóa match_id, possession_id).
    2. Mỗi vòng bootstrap lấy mẫu có hoàn lại 57 trận test (không lấy mẫu từng
       possession, vì các possession cùng trận tương quan với nhau — cùng lý do
       Bước 4 chia tập theo trận).
    3. Trên mẫu đó tính độ đo của TỪNG seed rồi lấy trung bình qua seed, cho
       từng mô hình. Chênh lệch giữa hai mô hình được tính trên CÙNG mẫu
       (paired), nên nhiễu chung do chọn trận bị triệt tiêu.
    4. Khoảng tin cậy 95% = phân vị 2.5% và 97.5% của phân phối chênh lệch.
       p-value hai phía = 2 * min(P(diff <= 0), P(diff >= 0)), có hiệu chỉnh +1.
    5. Nhiều cặp so sánh cùng lúc -> hiệu chỉnh Holm–Bonferroni theo từng độ đo.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _binary_clf_curve(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Số TP, FP tích lũy tại mỗi ngưỡng phân biệt (giảm dần) — như sklearn."""
    order = np.argsort(-p, kind="mergesort")
    y_s, p_s = y[order], p[order]
    idx = np.r_[np.flatnonzero(np.diff(p_s)), len(y_s) - 1]
    tps = np.cumsum(y_s)[idx].astype(float)
    fps = 1.0 + idx - tps
    return tps, fps


def fast_average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """AUC-PR (average precision) — cùng công thức với sklearn.average_precision_score.

    Viết lại bằng numpy vì bootstrap gọi hàm này hàng trăm nghìn lần; bản sklearn tốn
    phần lớn thời gian cho kiểm tra đầu vào. Có test đối chiếu với sklearn.
    """
    tps, fps = _binary_clf_curve(y, p)
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def fast_roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC-ROC — cùng kết quả với sklearn.roc_auc_score (diện tích hình thang)."""
    tps, fps = _binary_clf_curve(y, p)
    tpr = np.r_[0.0, tps / tps[-1]]
    fpr = np.r_[0.0, fps / fps[-1]]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


# Độ đo không phụ thuộc ngưỡng — phù hợp cho so sánh giữa các mô hình
METRIC_FUNCS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "auc_pr": fast_average_precision,
    "auc_roc": fast_roc_auc,
    "brier_score": lambda y, p: float(np.mean((p - y) ** 2)),
}
# Bản sklearn gốc — dùng trong test để đối chiếu
SKLEARN_METRIC_FUNCS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "auc_pr": lambda y, p: float(average_precision_score(y, p)),
    "auc_roc": lambda y, p: float(roc_auc_score(y, p)),
    "brier_score": lambda y, p: float(brier_score_loss(y, p)),
}
# Với Brier score, giá trị THẤP hơn là tốt hơn
LOWER_IS_BETTER = {"brier_score"}


def iter_cluster_bootstrap_indices(
    groups: Sequence[int] | np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Iterator[np.ndarray]:
    """Sinh lần lượt `n_boot` mẫu bootstrap theo cụm (cụm = trận đấu).

    Mỗi mẫu là mảng chỉ số hàng: chọn có hoàn lại đúng bằng số trận gốc, rồi lấy
    toàn bộ possession của mỗi trận được chọn. Sinh từng mẫu (generator) để không
    phải giữ cả n_boot mẫu trong RAM (10.000 mẫu x 6.646 dòng ~ 0,5 GB).
    """
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        picked = rng.choice(unique, size=len(unique), replace=True)
        yield np.concatenate([rows_by_group[g] for g in picked])


def cluster_bootstrap_indices(
    groups: Sequence[int] | np.ndarray, n_boot: int = 2000, seed: int = 42
) -> list[np.ndarray]:
    """Như `iter_cluster_bootstrap_indices` nhưng trả về list (cùng chuỗi mẫu với cùng seed)."""
    return list(iter_cluster_bootstrap_indices(groups, n_boot=n_boot, seed=seed))


def bootstrap_metric_matrix(
    y_true: np.ndarray,
    seed_probs: Sequence[np.ndarray],
    samples: Sequence[np.ndarray],
    metric: str,
) -> np.ndarray:
    """Độ đo trung bình qua seed của một mô hình trên từng mẫu bootstrap.

    Returns:
        Mảng [n_boot]. Mẫu nào chỉ có một lớp (không tính được AUC) -> NaN.
    """
    func = METRIC_FUNCS[metric]
    y_true = np.asarray(y_true).astype(int)
    out = np.full(len(samples), np.nan)
    for b, idx in enumerate(samples):
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        out[b] = float(np.mean([func(y_b, np.asarray(p)[idx]) for p in seed_probs]))
    return out


def point_metric(y_true: np.ndarray, seed_probs: Sequence[np.ndarray], metric: str) -> float:
    """Độ đo trung bình qua seed trên toàn bộ tập test (không bootstrap)."""
    func = METRIC_FUNCS[metric]
    y_true = np.asarray(y_true).astype(int)
    return float(np.mean([func(y_true, np.asarray(p)) for p in seed_probs]))


def two_sided_bootstrap_p(diffs: np.ndarray) -> float:
    """p-value hai phía cho giả thuyết H0: chênh lệch = 0, từ phân phối bootstrap."""
    d = diffs[~np.isnan(diffs)]
    if len(d) == 0:
        return float("nan")
    n = len(d)
    p_le = (np.sum(d <= 0) + 1) / (n + 1)
    p_ge = (np.sum(d >= 0) + 1) / (n + 1)
    return float(min(1.0, 2 * min(p_le, p_ge)))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Hiệu chỉnh Holm–Bonferroni (kiểm soát FWER) — giữ nguyên thứ tự đầu vào."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)  # p-value NaN (không tính được) giữ nguyên NaN
    valid = np.flatnonzero(~np.isnan(p))
    m = len(valid)
    running_max = 0.0
    for rank, i in enumerate(valid[np.argsort(p[valid])]):
        running_max = max(running_max, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running_max
    return adjusted.tolist()


def compare_models(
    y_true: np.ndarray,
    groups: np.ndarray,
    model_probs: dict[str, Sequence[np.ndarray]],
    metrics: Sequence[str] = ("auc_pr", "auc_roc", "brier_score"),
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """So sánh mọi cặp mô hình bằng paired cluster bootstrap.

    Args:
        y_true: Nhãn thật, đã căn theo cùng thứ tự với mọi mảng xác suất.
        groups: match_id của từng hàng (cụm bootstrap).
        model_probs: {tên mô hình: [xác suất của seed 1, seed 2, ...]}.

    Returns:
        (ci_df, pairs_df)
        ci_df: mỗi (mô hình, độ đo) một dòng — giá trị và KTC 95% theo trận.
        pairs_df: mỗi (cặp A–B, độ đo) một dòng — chênh lệch A − B, KTC 95%,
            p-value thô, p-value Holm, kết luận.
    """
    y_true = np.asarray(y_true).astype(int)
    groups = np.asarray(groups)
    for name, probs in model_probs.items():
        for p in probs:
            if len(p) != len(y_true):
                raise ValueError(f"{name}: số dự đoán ({len(p)}) khác số nhãn ({len(y_true)})")

    names = list(model_probs)
    probs = {name: [np.asarray(p, dtype=float) for p in model_probs[name]] for name in names}

    # Sinh trước ma trận tần suất cụm W [n_boot, n_groups] bằng ĐÚNG chuỗi RNG của
    # iter_cluster_bootstrap_indices để kết quả khớp tuyệt đối từng mẫu bootstrap.
    unique_groups, g_inv = np.unique(groups, return_inverse=True)
    n_groups = len(unique_groups)
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, n_groups), dtype=np.float64)
    for b in range(n_boot):
        picked = rng.choice(unique_groups, size=n_groups, replace=True)
        picked_idx = np.searchsorted(unique_groups, picked)
        W[b] = np.bincount(picked_idx, minlength=n_groups)

    y_cnt_by_g = np.bincount(g_inv, weights=y_true.astype(float), minlength=n_groups)
    n_cnt_by_g = np.bincount(g_inv, minlength=n_groups).astype(float)
    pos_b = W @ y_cnt_by_g
    tot_b = W @ n_cnt_by_g
    neg_b = tot_b - pos_b
    valid_boot = (pos_b > 0) & (neg_b > 0)

    need_curve = any(m in ("auc_pr", "auc_roc") for m in metrics)
    need_pr = "auc_pr" in metrics
    need_roc = "auc_roc" in metrics
    need_brier = "brier_score" in metrics
    unknown = [m for m in metrics if m not in METRIC_FUNCS]
    if unknown:
        raise KeyError(f"Metric không hỗ trợ: {unknown}")

    chunk = max(16, min(256, 2_000_000 // max(1, len(y_true))))
    boot: dict[tuple[str, str], np.ndarray] = {
        (name, metric): np.full(n_boot, np.nan) for name in names for metric in metrics
    }
    zeros_col = None

    for name in names:
        seed_cnt = len(probs[name])
        acc_pr = np.zeros(n_boot, dtype=np.float64)
        acc_roc = np.zeros(n_boot, dtype=np.float64)
        acc_brier = np.zeros(n_boot, dtype=np.float64)

        for p_arr in probs[name]:
            if need_brier:
                m_sq = np.bincount(g_inv, weights=(p_arr - y_true) ** 2, minlength=n_groups)
                acc_brier += (W @ m_sq) / np.maximum(tot_b, 1.0)

            if need_curve:
                order = np.argsort(-p_arr, kind="mergesort")
                p_s = p_arr[order]
                y_s = y_true[order].astype(np.float64)
                g_s = g_inv[order]
                tie_idx = np.r_[np.flatnonzero(np.diff(p_s)), len(p_s) - 1]
                pos_mask = y_s > 0.5
                y_s_f = pos_mask.astype(np.float64)

                for s in range(0, n_boot, chunk):
                    e = min(s + chunk, n_boot)
                    Wb = W[s:e]
                    wt = Wb[:, g_s]
                    tot_all = np.cumsum(wt, axis=1)[:, tie_idx]
                    tps_all = np.cumsum(wt * y_s_f, axis=1)[:, tie_idx]
                    pos_c = np.maximum(pos_b[s:e, None], 1.0)
                    neg_c = np.maximum(neg_b[s:e, None], 1.0)

                    if zeros_col is None or zeros_col.shape[0] != (e - s):
                        zeros_col = np.zeros((e - s, 1), dtype=np.float64)

                    if need_pr:
                        prec = np.where(tot_all > 0, tps_all / np.maximum(tot_all, 1.0), 0.0)
                        rec = tps_all / pos_c
                        d_rec = np.diff(np.concatenate([zeros_col, rec], axis=1), axis=1)
                        acc_pr[s:e] += np.sum(d_rec * prec, axis=1)

                    if need_roc:
                        tpr = tps_all / pos_c
                        fpr = (tot_all - tps_all) / neg_c
                        tpr_pad = np.concatenate([zeros_col, tpr], axis=1)
                        d_fpr = np.diff(np.concatenate([zeros_col, fpr], axis=1), axis=1)
                        acc_roc[s:e] += np.sum(
                            d_fpr * (tpr_pad[:, 1:] + tpr_pad[:, :-1]) * 0.5, axis=1
                        )

        if need_pr:
            arr = acc_pr / seed_cnt
            boot[(name, "auc_pr")][valid_boot] = arr[valid_boot]
        if need_roc:
            arr = acc_roc / seed_cnt
            boot[(name, "auc_roc")][valid_boot] = arr[valid_boot]
        if need_brier:
            arr = acc_brier / seed_cnt
            boot[(name, "brier_score")][valid_boot] = arr[valid_boot]

    ci_rows = []
    for metric in metrics:
        for name in names:
            mat = boot[(name, metric)]
            ci_rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "n_seeds": len(model_probs[name]),
                    "value": round(point_metric(y_true, model_probs[name], metric), 4),
                    "ci95_low": round(float(np.nanpercentile(mat, 2.5)), 4),
                    "ci95_high": round(float(np.nanpercentile(mat, 97.5)), 4),
                    "n_boot_valid": int(np.sum(~np.isnan(mat))),
                }
            )

    pair_rows = []
    for metric in metrics:
        metric_rows = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                diffs = boot[(a, metric)] - boot[(b, metric)]
                point = point_metric(y_true, model_probs[a], metric) - point_metric(
                    y_true, model_probs[b], metric
                )
                metric_rows.append(
                    {
                        "metric": metric,
                        "model_a": a,
                        "model_b": b,
                        "diff_a_minus_b": round(point, 4),
                        "ci95_low": round(float(np.nanpercentile(diffs, 2.5)), 4),
                        "ci95_high": round(float(np.nanpercentile(diffs, 97.5)), 4),
                        "p_value": two_sided_bootstrap_p(diffs),
                        "_diff": point,  # giá trị chưa làm tròn — dùng để xác định chiều kết luận
                    }
                )
        adjusted = holm_adjust([r["p_value"] for r in metric_rows])
        for row, p_adj in zip(metric_rows, adjusted, strict=True):
            row["p_value"] = round(row["p_value"], 4)
            row["p_value_holm"] = round(p_adj, 4)
            significant = bool(p_adj < alpha)  # NaN -> False
            diff = row.pop("_diff")
            if not significant:
                verdict = "không khác biệt có ý nghĩa"
            else:
                a_better = (diff < 0) == (metric in LOWER_IS_BETTER)
                verdict = f"{row['model_a'] if a_better else row['model_b']} tốt hơn"
            row["significant_holm_0.05"] = bool(significant)
            row["verdict"] = verdict
            pair_rows.append(row)

    ci_df = pd.DataFrame(ci_rows)
    pairs_df = pd.DataFrame(pair_rows)
    return ci_df, pairs_df


def align_predictions(
    reference_keys: pd.DataFrame, frame: pd.DataFrame, prob_col: str, label_col: str = "y_true"
) -> np.ndarray:
    """Căn một bảng dự đoán theo thứ tự khóa (match_id, possession_id) tham chiếu.

    Báo lỗi nếu thiếu khóa, thừa khóa hoặc nhãn không khớp — không ghép âm thầm.
    """
    keys = ["match_id", "possession_id"]
    if frame.duplicated(keys).any():
        raise ValueError("Bảng dự đoán có khóa (match_id, possession_id) trùng lặp.")
    other = frame[keys + [label_col, prob_col]].rename(
        columns={label_col: "_label_other", prob_col: "_prob_other"}
    )
    merged = reference_keys[keys + ["y_true"]].merge(
        other, on=keys, how="left", validate="one_to_one"
    )
    if merged["_prob_other"].isna().any() or len(frame) != len(reference_keys):
        raise ValueError(
            f"Dự đoán '{prob_col}' không phủ đúng tập test tham chiếu "
            f"({len(frame)} dòng so với {len(reference_keys)})."
        )
    if not np.array_equal(merged["y_true"].to_numpy(int), merged["_label_other"].to_numpy(int)):
        raise ValueError(f"Nhãn của '{prob_col}' không khớp nhãn tham chiếu.")
    return merged["_prob_other"].to_numpy(float)


# =============================================================================
# Bổ sung kiểm định cho các bước 1–10 (Thresholded, Calibration, XAI, Hybrid, Data)
# =============================================================================

LOWER_IS_BETTER_CALIBRATION = {"brier_score", "ece"}


def fast_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE (Expected Calibration Error) khớp với `compute_ece` (10 bins đều)."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    n_total = len(y_arr)
    if n_total == 0:
        return float("nan")
    bin_idx = np.minimum((p_arr * n_bins).astype(int), n_bins - 1)
    sum_p = np.bincount(bin_idx, weights=p_arr, minlength=n_bins)
    sum_y = np.bincount(bin_idx, weights=y_arr, minlength=n_bins)
    return float(np.sum(np.abs(sum_y - sum_p)) / n_total)


def _confusion_metrics_from_counts(
    tp: np.ndarray | float, fp: np.ndarray | float, fn: np.ndarray | float, tn: np.ndarray | float
) -> dict[str, np.ndarray | float]:
    """Tính accuracy, precision, recall, f1 vectorized từ TP/FP/FN/TN."""
    total = tp + fp + fn + tn
    acc = np.where(total > 0, (tp + tn) / np.maximum(total, 1.0), np.nan)
    pos_pred = tp + fp
    prec = np.where(pos_pred > 0, tp / np.maximum(pos_pred, 1.0), 0.0)
    pos_true = tp + fn
    rec = np.where(pos_true > 0, tp / np.maximum(pos_true, 1.0), 0.0)
    f1_den = 2.0 * tp + fp + fn
    f1 = np.where(f1_den > 0, 2.0 * tp / np.maximum(f1_den, 1.0), 0.0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def _finalize_pairwise_holm(
    pair_rows: list[dict],
    *,
    group_cols: Sequence[str] = (),
    metric_col: str = "metric",
    name_a_col: str = "model_a",
    name_b_col: str = "model_b",
    lower_is_better: set[str] | frozenset[str] = LOWER_IS_BETTER,
    alpha: float = 0.05,
) -> list[dict]:
    """Áp dụng Holm–Bonferroni theo từng họ `(group_cols, metric)` và chuẩn hóa kết luận."""
    if not pair_rows:
        return []
    buckets: dict[tuple, list[dict]] = {}
    for row in pair_rows:
        key = tuple(row[c] for c in group_cols) + (row[metric_col],)
        buckets.setdefault(key, []).append(row)

    out: list[dict] = []
    for bucket in buckets.values():
        adjusted = holm_adjust([r["p_value"] for r in bucket])
        for row, p_adj in zip(bucket, adjusted, strict=True):
            row["p_value"] = (
                round(float(row["p_value"]), 4) if not np.isnan(row["p_value"]) else float("nan")
            )
            row["p_value_holm"] = round(float(p_adj), 4) if not np.isnan(p_adj) else float("nan")
            significant = bool(not np.isnan(p_adj) and p_adj < alpha)
            diff = row.pop("_diff")
            metric = row[metric_col]
            if not significant:
                verdict = "không khác biệt có ý nghĩa"
            else:
                a_better = (diff < 0) == (metric in lower_is_better)
                verdict = f"{row[name_a_col] if a_better else row[name_b_col]} tốt hơn"
            row["significant_holm_0.05"] = significant
            row["verdict"] = verdict
            out.append(row)
    return out


def _sample_cluster_matrix(n_groups: int, n_boot: int, seed: int) -> np.ndarray:
    """Sinh ma trận chỉ số cụm `(n_boot, n_groups)` cùng chuỗi `iter_cluster_bootstrap_indices`."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, n_groups), dtype=np.int32)
    for b in range(n_boot):
        out[b] = rng.integers(0, n_groups, size=n_groups, dtype=np.int32)
    return out


def compare_models_thresholded(
    y_true: np.ndarray,
    groups: Sequence[int] | np.ndarray,
    model_probs: dict[str, Sequence[np.ndarray]],
    model_thresholds: dict[str, Sequence[float]],
    metrics: Sequence[str] = ("accuracy", "precision", "recall", "f1"),
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired match-cluster bootstrap cho các metric phụ thuộc ngưỡng (`accuracy/precision/recall/f1`).

    Mỗi seed dùng đúng ngưỡng tối ưu theo Validation của chính seed đó (`model_thresholds`).
    """
    y_arr = np.asarray(y_true, dtype=np.int8)
    groups_arr = np.asarray(groups)
    if len(y_arr) != len(groups_arr):
        raise ValueError("y_true và groups phải cùng độ dài")
    for m, probs in model_probs.items():
        if m not in model_thresholds or len(model_thresholds[m]) != len(probs):
            raise ValueError(f"Thiếu ngưỡng hoặc lệch số seed cho mô hình '{m}'")
        for p in probs:
            if len(p) != len(y_arr):
                raise ValueError(f"Độ dài xác suất của '{m}' không khớp y_true")

    _, g_inv = np.unique(groups_arr, return_inverse=True)
    n_groups = int(g_inv.max()) + 1
    picked_mat = _sample_cluster_matrix(n_groups, n_boot=n_boot, seed=seed)

    # TP/FP/FN/TN cộng tính hoàn toàn theo từng trận -> bootstrap vectorized toàn bộ n_boot lượt
    point_vals: dict[tuple[str, str], float] = {}
    seed_stds: dict[tuple[str, str], float] = {}
    boot_vals: dict[tuple[str, str], np.ndarray] = {}

    for model, probs in model_probs.items():
        thresholds = model_thresholds[model]
        n_seeds = len(probs)
        seed_point: dict[str, list[float]] = {k: [] for k in metrics}
        boot_accum = {k: np.zeros(n_boot, dtype=float) for k in metrics}

        for p_seed, thresh in zip(probs, thresholds, strict=True):
            pred = (np.asarray(p_seed, dtype=float) >= float(thresh)).astype(np.int8)
            tp_r = ((y_arr == 1) & (pred == 1)).astype(np.float64)
            fp_r = ((y_arr == 0) & (pred == 1)).astype(np.float64)
            fn_r = ((y_arr == 1) & (pred == 0)).astype(np.float64)
            tn_r = ((y_arr == 0) & (pred == 0)).astype(np.float64)

            pt_m = _confusion_metrics_from_counts(tp_r.sum(), fp_r.sum(), fn_r.sum(), tn_r.sum())
            for k in metrics:
                seed_point[k].append(float(pt_m[k]))

            m_tp = np.bincount(g_inv, weights=tp_r, minlength=n_groups)
            m_fp = np.bincount(g_inv, weights=fp_r, minlength=n_groups)
            m_fn = np.bincount(g_inv, weights=fn_r, minlength=n_groups)
            m_tn = np.bincount(g_inv, weights=tn_r, minlength=n_groups)

            bt_m = _confusion_metrics_from_counts(
                m_tp[picked_mat].sum(axis=1),
                m_fp[picked_mat].sum(axis=1),
                m_fn[picked_mat].sum(axis=1),
                m_tn[picked_mat].sum(axis=1),
            )
            for k in metrics:
                boot_accum[k] += bt_m[k]

        for k in metrics:
            point_vals[(model, k)] = float(np.mean(seed_point[k]))
            seed_stds[(model, k)] = float(np.std(seed_point[k], ddof=1)) if n_seeds > 1 else 0.0
            boot_vals[(model, k)] = boot_accum[k] / float(n_seeds)

    models = list(model_probs.keys())
    ci_rows: list[dict] = []
    pair_rows: list[dict] = []

    for metric in metrics:
        for model in models:
            arr = boot_vals[(model, metric)]
            ci_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "value": round(point_vals[(model, metric)], 4),
                    "seed_std": round(seed_stds[(model, metric)], 4),
                    "ci95_low": round(float(np.nanpercentile(arr, 2.5)), 4),
                    "ci95_high": round(float(np.nanpercentile(arr, 97.5)), 4),
                    "n_clusters": n_groups,
                    "n_samples": len(y_arr),
                    "n_boot": n_boot,
                }
            )
        for i, a in enumerate(models):
            for b in models[i + 1 :]:
                point = point_vals[(a, metric)] - point_vals[(b, metric)]
                diffs = boot_vals[(a, metric)] - boot_vals[(b, metric)]
                pair_rows.append(
                    {
                        "metric": metric,
                        "model_a": a,
                        "model_b": b,
                        "diff_a_minus_b": round(point, 4),
                        "ci95_low": round(float(np.nanpercentile(diffs, 2.5)), 4),
                        "ci95_high": round(float(np.nanpercentile(diffs, 97.5)), 4),
                        "p_value": two_sided_bootstrap_p(diffs),
                        "_diff": point,
                    }
                )

    finalized = _finalize_pairwise_holm(pair_rows, lower_is_better=set(), alpha=alpha)
    return pd.DataFrame(ci_rows), pd.DataFrame(finalized)


def compare_calibration_models(
    y_val: np.ndarray,
    y_test: np.ndarray,
    groups_test: Sequence[int] | np.ndarray,
    raw_val_probs: dict[str, Sequence[np.ndarray]],
    raw_test_probs: dict[str, Sequence[np.ndarray]],
    metrics: Sequence[str] = ("brier_score", "ece"),
    n_bins: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đánh giá ý nghĩa thống kê của hiệu chỉnh xác suất (Raw vs Temperature vs Platt) trên Test.

    Temperature T và tham số Platt (a, b) được fit cố định trên Validation theo từng seed
    trước khi chạy cluster bootstrap trên Test để phản ánh đúng độ bất định chọn trận Test.
    """
    from xai_football.evaluation.metrics import (
        apply_platt_scaling,
        apply_temperature_scaling,
        fit_platt_scaling,
        fit_temperature_scaling,
    )

    y_val_arr = np.asarray(y_val, dtype=int)
    y_test_arr = np.asarray(y_test, dtype=int)
    groups_arr = np.asarray(groups_test)
    if len(y_test_arr) != len(groups_arr):
        raise ValueError("y_test và groups_test phải cùng độ dài")

    metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "brier_score": lambda y, p: float(np.mean((p - y) ** 2)),
        "ece": lambda y, p: fast_ece(y, p, n_bins=n_bins),
    }

    models = list(raw_test_probs.keys())
    cal_methods = ("raw", "temperature", "platt")

    # Bước 1: Fit Temp & Platt trên Val cho từng (model, seed) và lưu mảng Test đã hiệu chỉnh
    cal_test: dict[tuple[str, str], list[np.ndarray]] = {}
    for model in models:
        val_seeds = raw_val_probs[model]
        test_seeds = raw_test_probs[model]
        if len(val_seeds) != len(test_seeds):
            raise ValueError(f"Số seed Val và Test không khớp cho '{model}'")
        raw_list, temp_list, platt_list = [], [], []
        for pv, pt in zip(val_seeds, test_seeds, strict=True):
            pv_arr = np.asarray(pv, dtype=float)
            pt_arr = np.asarray(pt, dtype=float)
            temp_val = fit_temperature_scaling(y_val_arr, pv_arr)
            a_coef, b_int = fit_platt_scaling(y_val_arr, pv_arr)
            raw_list.append(pt_arr)
            temp_list.append(apply_temperature_scaling(pt_arr, temp_val))
            platt_list.append(apply_platt_scaling(pt_arr, a_coef, b_int))
        cal_test[(model, "raw")] = raw_list
        cal_test[(model, "temperature")] = temp_list
        cal_test[(model, "platt")] = platt_list

    # Bước 2: Cluster bootstrap trên các trận Test
    samples = list(iter_cluster_bootstrap_indices(groups_arr, n_boot=n_boot, seed=seed))
    n_clusters = int(len(np.unique(groups_arr)))

    point_vals: dict[tuple[str, str, str], float] = {}
    seed_stds: dict[tuple[str, str, str], float] = {}
    boot_vals: dict[tuple[str, str, str], np.ndarray] = {}

    for model in models:
        for method in cal_methods:
            probs = cal_test[(model, method)]
            for metric in metrics:
                fn = metric_fns[metric]
                per_seed = [fn(y_test_arr, p) for p in probs]
                point_vals[(model, method, metric)] = float(np.mean(per_seed))
                seed_stds[(model, method, metric)] = (
                    float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
                )
                mat = np.empty(n_boot, dtype=float)
                for b, idx in enumerate(samples):
                    y_b = y_test_arr[idx]
                    mat[b] = float(np.mean([fn(y_b, p[idx]) for p in probs]))
                boot_vals[(model, method, metric)] = mat

    ci_rows = [
        {
            "model": model,
            "calibration_method": method,
            "metric": metric,
            "value": round(point_vals[(model, method, metric)], 6),
            "seed_std": round(seed_stds[(model, method, metric)], 6),
            "ci95_low": round(float(np.nanpercentile(boot_vals[(model, method, metric)], 2.5)), 6),
            "ci95_high": round(
                float(np.nanpercentile(boot_vals[(model, method, metric)], 97.5)), 6
            ),
            "n_clusters": n_clusters,
            "n_samples": len(y_test_arr),
            "n_boot": n_boot,
        }
        for model in models
        for method in cal_methods
        for metric in metrics
    ]

    # So sánh trong từng mô hình: raw vs temperature, raw vs platt, temperature vs platt
    within_rows: list[dict] = []
    method_pairs = [("raw", "temperature"), ("raw", "platt"), ("temperature", "platt")]
    for model in models:
        for metric in metrics:
            for m_a, m_b in method_pairs:
                point = point_vals[(model, m_a, metric)] - point_vals[(model, m_b, metric)]
                diffs = boot_vals[(model, m_a, metric)] - boot_vals[(model, m_b, metric)]
                within_rows.append(
                    {
                        "comparison_scope": "within_model",
                        "model": model,
                        "calibration_method": "paired_methods",
                        "metric": metric,
                        "model_a": m_a,
                        "model_b": m_b,
                        "diff_a_minus_b": round(point, 6),
                        "ci95_low": round(float(np.nanpercentile(diffs, 2.5)), 6),
                        "ci95_high": round(float(np.nanpercentile(diffs, 97.5)), 6),
                        "p_value": two_sided_bootstrap_p(diffs),
                        "_diff": point,
                    }
                )
    within_final = _finalize_pairwise_holm(
        within_rows,
        group_cols=("model",),
        lower_is_better=LOWER_IS_BETTER_CALIBRATION,
        alpha=alpha,
    )

    # So sánh liên mô hình trên cùng trạng thái hiệu chỉnh (Raw / Temperature / Platt)
    between_rows: list[dict] = []
    for method in cal_methods:
        for metric in metrics:
            for i, a in enumerate(models):
                for b in models[i + 1 :]:
                    point = point_vals[(a, method, metric)] - point_vals[(b, method, metric)]
                    diffs = boot_vals[(a, method, metric)] - boot_vals[(b, method, metric)]
                    between_rows.append(
                        {
                            "comparison_scope": "between_models",
                            "calibration_method": method,
                            "metric": metric,
                            "model_a": a,
                            "model_b": b,
                            "diff_a_minus_b": round(point, 6),
                            "ci95_low": round(float(np.nanpercentile(diffs, 2.5)), 6),
                            "ci95_high": round(float(np.nanpercentile(diffs, 97.5)), 6),
                            "p_value": two_sided_bootstrap_p(diffs),
                            "_diff": point,
                        }
                    )
    between_final = _finalize_pairwise_holm(
        between_rows,
        group_cols=("calibration_method",),
        lower_is_better=LOWER_IS_BETTER_CALIBRATION,
        alpha=alpha,
    )

    return pd.DataFrame(ci_rows), pd.DataFrame(within_final), pd.DataFrame(between_final)


def compare_pairwise_cluster_metrics(
    frame: pd.DataFrame,
    group_col: str,
    method_col: str,
    metrics: Sequence[str],
    *,
    lower_is_better: set[str] | frozenset[str] = frozenset(),
    id_cols: Sequence[str] | None = None,
    seed_col: str | None = None,
    paired: bool = True,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired/independent cluster bootstrap cho metric từng đồ thị (XAI, Adebayo, Perturbation).

    Sử dụng tổng hợp theo cụm (`match_sum` và `match_count`) nên chạy nhanh gấp ~100x
    mà giữ nguyên chính xác trung bình có trọng số kích thước trận đấu.
    Nếu `seed_col` được cung cấp, tính thêm `seed_std` và trung bình qua seed cho từng đồ thị.
    """
    df = frame.copy()
    if group_col not in df.columns or method_col not in df.columns:
        raise ValueError(f"Thiếu cột '{group_col}' hoặc '{method_col}' trong DataFrame")

    methods = list(dict.fromkeys(df[method_col].tolist()))
    if len(methods) < 1:
        return pd.DataFrame(), pd.DataFrame()

    # Lưu seed_std trước khi gộp nhiều seed về mức đồ thị
    seed_stds: dict[tuple[str, str], float] = {}
    if seed_col and seed_col in df.columns:
        for method in methods:
            sub = df[df[method_col] == method]
            by_seed = sub.groupby(seed_col)[list(metrics)].mean()
            for metric in metrics:
                vals = by_seed[metric].dropna()
                seed_stds[(method, metric)] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0

    # Nếu ghép paired theo id_cols: giữ phần tử chung cho tất cả phương pháp
    if paired and id_cols:
        key_cols = list(id_cols)
        if seed_col and seed_col in df.columns and seed_col not in key_cols:
            # Gộp qua các seed về mức đồ thị (giữ đúng từng đồ thị chung)
            agg_cols = [c for c in key_cols if c != group_col]
            unit_cols = [group_col, *agg_cols]
            df = df.groupby([method_col, *unit_cols], as_index=False)[list(metrics)].mean()
        else:
            unit_cols = key_cols if group_col in key_cols else [group_col, *key_cols]

        common_keys: pd.DataFrame | None = None
        for method in methods:
            sub_keys = df.loc[df[method_col] == method, unit_cols].drop_duplicates()
            common_keys = (
                sub_keys
                if common_keys is None
                else common_keys.merge(sub_keys, on=unit_cols, how="inner")
            )
        if common_keys is not None and len(common_keys) > 0:
            df = df.merge(common_keys, on=unit_cols, how="inner")
    elif seed_col and seed_col in df.columns:
        # Không yêu cầu paired nhưng vẫn cần khử lặp seed để tính cluster trên số đồ thị thực tế
        row_id_cols = [
            c for c in df.columns if c not in {seed_col, method_col, *metrics} and c != group_col
        ]
        if row_id_cols:
            df = df.groupby([method_col, group_col, *row_id_cols], as_index=False)[
                list(metrics)
            ].mean()

    unique_groups = np.sort(df[group_col].unique())
    n_groups = len(unique_groups)
    g_map = {g: i for i, g in enumerate(unique_groups)}
    picked_mat = _sample_cluster_matrix(n_groups, n_boot=n_boot, seed=seed)

    point_vals: dict[tuple[str, str], float] = {}
    boot_vals: dict[tuple[str, str], np.ndarray] = {}
    counts_by_pair: dict[tuple[str, str], int] = {}

    for method in methods:
        sub = df[df[method_col] == method]
        g_idx = sub[group_col].map(g_map).to_numpy(dtype=np.int32)
        for metric in metrics:
            vals = sub[metric].to_numpy(dtype=float)
            valid = ~np.isnan(vals)
            counts_by_pair[(method, metric)] = int(np.sum(valid))
            if not np.any(valid):
                point_vals[(method, metric)] = float("nan")
                boot_vals[(method, metric)] = np.full(n_boot, np.nan)
                continue
            v_g = g_idx[valid]
            v_x = vals[valid]
            point_vals[(method, metric)] = float(np.mean(v_x))
            m_sum = np.bincount(v_g, weights=v_x, minlength=n_groups)
            m_cnt = np.bincount(v_g, minlength=n_groups).astype(float)
            # Đánh giá theo chunk nhỏ để tiết kiệm RAM
            bt = np.empty(n_boot, dtype=float)
            for s in range(0, n_boot, 2000):
                e = min(s + 2000, n_boot)
                pk = picked_mat[s:e]
                tot_s = m_sum[pk].sum(axis=1)
                tot_c = m_cnt[pk].sum(axis=1)
                bt[s:e] = np.where(tot_c > 0, tot_s / np.maximum(tot_c, 1.0), np.nan)
            boot_vals[(method, metric)] = bt

    ci_rows = []
    pair_rows = []
    for metric in metrics:
        for method in methods:
            arr = boot_vals[(method, metric)]
            row_ci = {
                "method": method,
                "metric": metric,
                "value": (
                    round(point_vals[(method, metric)], 6)
                    if not np.isnan(point_vals[(method, metric)])
                    else float("nan")
                ),
                "ci95_low": (
                    round(float(np.nanpercentile(arr, 2.5)), 6)
                    if np.any(~np.isnan(arr))
                    else float("nan")
                ),
                "ci95_high": (
                    round(float(np.nanpercentile(arr, 97.5)), 6)
                    if np.any(~np.isnan(arr))
                    else float("nan")
                ),
                "n_clusters": n_groups,
                "n_obs": counts_by_pair[(method, metric)],
                "n_boot": n_boot,
            }
            if (method, metric) in seed_stds:
                row_ci["seed_std"] = round(seed_stds[(method, metric)], 6)
            ci_rows.append(row_ci)

        for i, a in enumerate(methods):
            for b in methods[i + 1 :]:
                point = point_vals[(a, metric)] - point_vals[(b, metric)]
                diffs = boot_vals[(a, metric)] - boot_vals[(b, metric)]
                pair_rows.append(
                    {
                        "metric": metric,
                        "method_a": a,
                        "method_b": b,
                        "diff_a_minus_b": round(point, 6) if not np.isnan(point) else float("nan"),
                        "ci95_low": (
                            round(float(np.nanpercentile(diffs, 2.5)), 6)
                            if np.any(~np.isnan(diffs))
                            else float("nan")
                        ),
                        "ci95_high": (
                            round(float(np.nanpercentile(diffs, 97.5)), 6)
                            if np.any(~np.isnan(diffs))
                            else float("nan")
                        ),
                        "p_value": two_sided_bootstrap_p(diffs),
                        "n_clusters": n_groups,
                        "_diff": point,
                    }
                )

    final_pairs = _finalize_pairwise_holm(
        pair_rows,
        name_a_col="method_a",
        name_b_col="method_b",
        lower_is_better=lower_is_better,
        alpha=alpha,
    )
    return pd.DataFrame(ci_rows), pd.DataFrame(final_pairs)


def compare_independent_cluster_groups(
    values_a: Sequence[float] | np.ndarray,
    groups_a: Sequence[int] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    groups_b: Sequence[int] | np.ndarray,
    metric_name: str,
    *,
    label_a: str = "group_a",
    label_b: str = "group_b",
    is_proportion: bool = False,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float | str | int]:
    """Kiểm định 2 nhóm độc lập theo cụm trận đấu (vd EPL vs La Liga, Dữ liệu/XAI transfer)."""
    from scipy.stats import mannwhitneyu, norm

    xa = np.asarray(values_a, dtype=float)
    ga = np.asarray(groups_a)
    xb = np.asarray(values_b, dtype=float)
    gb = np.asarray(groups_b)
    va = ~np.isnan(xa)
    vb = ~np.isnan(xb)
    xa, ga = xa[va], ga[va]
    xb, gb = xb[vb], gb[vb]

    def _cluster_boot(x: np.ndarray, g: np.ndarray, s: int) -> tuple[np.ndarray, int]:
        _, g_inv = np.unique(g, return_inverse=True)
        ng = int(g_inv.max()) + 1
        pk = _sample_cluster_matrix(ng, n_boot=n_boot, seed=s)
        ms = np.bincount(g_inv, weights=x, minlength=ng)
        mc = np.bincount(g_inv, minlength=ng).astype(float)
        bt = np.empty(n_boot, dtype=float)
        for idx in range(0, n_boot, 2000):
            end = min(idx + 2000, n_boot)
            sub = pk[idx:end]
            bt[idx:end] = ms[sub].sum(axis=1) / np.maximum(mc[sub].sum(axis=1), 1.0)
        return bt, ng

    boot_a, ng_a = _cluster_boot(xa, ga, seed)
    boot_b, ng_b = _cluster_boot(xb, gb, seed + 1)
    diffs = boot_a - boot_b
    mean_a = float(np.mean(xa))
    mean_b = float(np.mean(xb))
    diff = mean_a - mean_b

    if is_proportion:
        na, nb = len(xa), len(xb)
        ka, kb = float(np.sum(xa)), float(np.sum(xb))
        p_pool = (ka + kb) / float(na + nb)
        se = float(np.sqrt(max(1e-18, p_pool * (1.0 - p_pool) * (1.0 / na + 1.0 / nb))))
        stat_val = (mean_a - mean_b) / se
        p_unclustered = float(2.0 * norm.sf(abs(stat_val)))
        stat_name = "two_prop_z"
        pa_clip = np.clip(mean_a, 1e-9, 1.0 - 1e-9)
        pb_clip = np.clip(mean_b, 1e-9, 1.0 - 1e-9)
        eff_val = float(2.0 * (np.arcsin(np.sqrt(pa_clip)) - np.arcsin(np.sqrt(pb_clip))))
        eff_name = "cohens_h"
    else:
        u_stat, p_unclustered = mannwhitneyu(xa, xb, alternative="two-sided")
        stat_val = float(u_stat)
        p_unclustered = float(p_unclustered)
        stat_name = "mann_whitney_u"
        eff_val = float(2.0 * stat_val / float(len(xa) * len(xb)) - 1.0)
        eff_name = "cliffs_delta"

    return {
        "metric": metric_name,
        "group_a": label_a,
        "group_b": label_b,
        "n_a": int(len(xa)),
        "n_b": int(len(xb)),
        "n_clusters_a": ng_a,
        "n_clusters_b": ng_b,
        "mean_a": round(mean_a, 6),
        "ci95_a_low": round(float(np.nanpercentile(boot_a, 2.5)), 6),
        "ci95_a_high": round(float(np.nanpercentile(boot_a, 97.5)), 6),
        "mean_b": round(mean_b, 6),
        "ci95_b_low": round(float(np.nanpercentile(boot_b, 2.5)), 6),
        "ci95_b_high": round(float(np.nanpercentile(boot_b, 97.5)), 6),
        "diff_a_minus_b": round(diff, 6),
        "diff_ci95_low": round(float(np.nanpercentile(diffs, 2.5)), 6),
        "diff_ci95_high": round(float(np.nanpercentile(diffs, 97.5)), 6),
        "cluster_bootstrap_p": round(two_sided_bootstrap_p(diffs), 4),
        "unclustered_test": stat_name,
        "unclustered_stat": round(stat_val, 4),
        "unclustered_p": round(p_unclustered, 6),
        "effect_size_name": eff_name,
        "effect_size": round(eff_val, 4),
    }


def compare_within_cluster_subgroups(
    values: Sequence[float] | np.ndarray,
    groups: Sequence[int] | np.ndarray,
    indicator: Sequence[int] | Sequence[bool] | np.ndarray,
    metric_name: str,
    *,
    label_pos: str = "has_shot=1",
    label_neg: str = "has_shot=0",
    is_proportion: bool = False,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float | str | int]:
    """So sánh 2 phân nhóm (vd `has_shot=1 vs 0`) trong cùng tập trận bằng match-cluster bootstrap."""
    from scipy.stats import mannwhitneyu, norm

    x = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    ind = np.asarray(indicator, dtype=bool)
    valid = ~np.isnan(x)
    x, g, ind = x[valid], g[valid], ind[valid]

    _, g_inv = np.unique(g, return_inverse=True)
    ng = int(g_inv.max()) + 1
    pk = _sample_cluster_matrix(ng, n_boot=n_boot, seed=seed)

    sum_pos = np.bincount(g_inv[ind], weights=x[ind], minlength=ng)
    cnt_pos = np.bincount(g_inv[ind], minlength=ng).astype(float)
    sum_neg = np.bincount(g_inv[~ind], weights=x[~ind], minlength=ng)
    cnt_neg = np.bincount(g_inv[~ind], minlength=ng).astype(float)

    bt_pos = np.empty(n_boot, dtype=float)
    bt_neg = np.empty(n_boot, dtype=float)
    for idx in range(0, n_boot, 2000):
        end = min(idx + 2000, n_boot)
        sub = pk[idx:end]
        bt_pos[idx:end] = sum_pos[sub].sum(axis=1) / np.maximum(cnt_pos[sub].sum(axis=1), 1.0)
        bt_neg[idx:end] = sum_neg[sub].sum(axis=1) / np.maximum(cnt_neg[sub].sum(axis=1), 1.0)

    diffs = bt_pos - bt_neg
    xp, xn = x[ind], x[~ind]
    mean_p, mean_n = float(np.mean(xp)), float(np.mean(xn))

    if is_proportion:
        np_c, nn_c = len(xp), len(xn)
        p_pool = (float(np.sum(xp)) + float(np.sum(xn))) / float(np_c + nn_c)
        se = float(np.sqrt(max(1e-18, p_pool * (1.0 - p_pool) * (1.0 / np_c + 1.0 / nn_c))))
        stat_val = (mean_p - mean_n) / se
        p_unclustered = float(2.0 * norm.sf(abs(stat_val)))
        stat_name = "two_prop_z"
        pp_c, pn_c = np.clip(mean_p, 1e-9, 1.0 - 1e-9), np.clip(mean_n, 1e-9, 1.0 - 1e-9)
        eff_val = float(2.0 * (np.arcsin(np.sqrt(pp_c)) - np.arcsin(np.sqrt(pn_c))))
        eff_name = "cohens_h"
    else:
        u_stat, p_unclustered = mannwhitneyu(xp, xn, alternative="two-sided")
        stat_val = float(u_stat)
        p_unclustered = float(p_unclustered)
        stat_name = "mann_whitney_u"
        eff_val = float(2.0 * stat_val / float(len(xp) * len(xn)) - 1.0)
        eff_name = "cliffs_delta"

    return {
        "metric": metric_name,
        "group_a": label_pos,
        "group_b": label_neg,
        "n_a": int(len(xp)),
        "n_b": int(len(xn)),
        "n_clusters": ng,
        "mean_a": round(mean_p, 6),
        "ci95_a_low": round(float(np.nanpercentile(bt_pos, 2.5)), 6),
        "ci95_a_high": round(float(np.nanpercentile(bt_pos, 97.5)), 6),
        "mean_b": round(mean_n, 6),
        "ci95_b_low": round(float(np.nanpercentile(bt_neg, 2.5)), 6),
        "ci95_b_high": round(float(np.nanpercentile(bt_neg, 97.5)), 6),
        "diff_a_minus_b": round(mean_p - mean_n, 6),
        "diff_ci95_low": round(float(np.nanpercentile(diffs, 2.5)), 6),
        "diff_ci95_high": round(float(np.nanpercentile(diffs, 97.5)), 6),
        "cluster_bootstrap_p": round(two_sided_bootstrap_p(diffs), 4),
        "unclustered_test": stat_name,
        "unclustered_stat": round(stat_val, 4),
        "unclustered_p": round(p_unclustered, 6),
        "effect_size_name": eff_name,
        "effect_size": round(eff_val, 4),
    }


def steiger_z_test(r12: float, r13: float, r23: float, n: int) -> tuple[float, float]:
    """Steiger's (1980) asymptotic Z-test cho 2 hệ số tương quan phụ thuộc chung biến mục tiêu.

    So sánh `r12 = corr(target, X_A)` với `r13 = corr(target, X_B)` khi `r23 = corr(X_A, X_B)`.
    """
    from scipy.stats import norm

    if n < 6 or any(np.isnan(v) for v in (r12, r13, r23)):
        return float("nan"), float("nan")
    if abs(r12 - r13) < 1e-12:
        return 0.0, 1.0
    eps = 1.0 - 1e-9
    r12_c = float(np.clip(r12, -eps, eps))
    r13_c = float(np.clip(r13, -eps, eps))
    r23_c = float(np.clip(r23, -eps, eps))

    r_bar = 0.5 * (r12_c + r13_c)
    one_minus_r2 = 1.0 - r_bar**2
    if one_minus_r2 <= 1e-12:
        return float("nan"), float("nan")
    # Steiger (1980) Eq. (14): covariance trên thang Fisher z
    cov_num = r23_c * (1.0 - 2.0 * r_bar**2) - 0.5 * (r_bar**2) * (1.0 - 2.0 * r_bar**2 - r23_c**2)
    s_bar = float(np.clip(cov_num / (one_minus_r2**2), -eps, eps))
    denom = float(np.sqrt(max(1e-12, 2.0 * (1.0 - s_bar))))
    z_diff = float(np.arctanh(r12_c) - np.arctanh(r13_c))
    z_stat = z_diff * float(np.sqrt(n - 3)) / denom
    p_val = float(2.0 * norm.sf(abs(z_stat)))
    return z_stat, p_val


def _rank_centered_2d(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Xếp hạng trung bình (tie-aware) trừ tâm cho ma trận [B, N] và trả kèm tổng bình phương."""
    from scipy.stats import rankdata

    r = rankdata(mat, method="average", axis=1) - (mat.shape[1] + 1) * 0.5
    ss = np.sum(r * r, axis=1)
    return r, ss


def _batch_spearman_from_centered(
    rx: np.ndarray, ss_x: np.ndarray, ry: np.ndarray, ss_y: np.ndarray
) -> np.ndarray:
    num = np.sum(rx * ry, axis=1)
    den = np.sqrt(np.maximum(ss_x * ss_y, 1e-24))
    return np.where((ss_x > 1e-12) & (ss_y > 1e-12), np.clip(num / den, -1.0, 1.0), np.nan)


def _rank_centered_1d(arr: np.ndarray) -> tuple[np.ndarray, float]:
    from scipy.stats import rankdata

    r = rankdata(arr, method="average") - (len(arr) + 1) * 0.5
    ss = float(np.dot(r, r))
    return r, ss


def _spearman_pair_1d(rx: np.ndarray, ss_x: float, y: np.ndarray) -> float:
    if ss_x <= 1e-12:
        return float("nan")
    ry, ss_y = _rank_centered_1d(y)
    if ss_y <= 1e-12:
        return float("nan")
    return float(np.clip(np.dot(rx, ry) / np.sqrt(ss_x * ss_y), -1.0, 1.0))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy.stats import spearmanr

    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    rho, p_val = spearmanr(x, y)
    return float(rho), float(p_val)


def summarize_spearman_with_ci(
    df: pd.DataFrame,
    metric_col: str,
    target_col: str,
    *,
    cluster_col: str | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Tính Spearman rho kèm KTC 95% (Fisher z, player bootstrap và team-cluster bootstrap)."""
    cols = [metric_col, target_col] + (
        [cluster_col] if cluster_col and cluster_col in df.columns else []
    )
    sub = df[cols].dropna().reset_index(drop=True)
    n = len(sub)
    if n < 5:
        return {
            "n": n,
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "fisher_ci95_low": float("nan"),
            "fisher_ci95_high": float("nan"),
            "player_ci95_low": float("nan"),
            "player_ci95_high": float("nan"),
            "player_boot_p": float("nan"),
            "team_ci95_low": float("nan"),
            "team_ci95_high": float("nan"),
            "team_boot_p": float("nan"),
        }

    x = sub[metric_col].to_numpy(dtype=float)
    y = sub[target_col].to_numpy(dtype=float)
    rho, sp_p = _safe_spearman(x, y)

    # Fisher z 95% CI (hiệu chỉnh Bonett–Wright độ chính xác cho Spearman)
    if not np.isnan(rho) and abs(rho) < 1.0 - 1e-9:
        z_r = float(np.arctanh(rho))
        se_z = float(np.sqrt((1.0 + (rho**2) / 2.0) / max(n - 3, 1)))
        f_low = float(np.tanh(z_r - 1.959964 * se_z))
        f_high = float(np.tanh(z_r + 1.959964 * se_z))
    else:
        f_low, f_high = float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    rx_mat, ssx_mat = _rank_centered_2d(x[idx_mat])
    ry_mat, ssy_mat = _rank_centered_2d(y[idx_mat])
    p_rhos = _batch_spearman_from_centered(rx_mat, ssx_mat, ry_mat, ssy_mat)

    t_low = t_high = t_p = float("nan")
    if cluster_col and cluster_col in sub.columns:
        clusters = sub[cluster_col].to_numpy()
        uniq = np.unique(clusters)
        if len(uniq) >= 5:
            rows_by_c = [np.flatnonzero(clusters == c) for c in uniq]
            t_rhos = np.empty(n_boot, dtype=float)
            rng_c = np.random.default_rng(seed + 1)
            n_c = len(rows_by_c)
            for b in range(n_boot):
                pk = rng_c.integers(0, n_c, size=n_c)
                idx_c = np.concatenate([rows_by_c[i] for i in pk])
                rx_c, ssx_c = _rank_centered_1d(x[idx_c])
                t_rhos[b] = _spearman_pair_1d(rx_c, ssx_c, y[idx_c])
            if np.any(~np.isnan(t_rhos)):
                t_low = round(float(np.nanpercentile(t_rhos, 2.5)), 4)
                t_high = round(float(np.nanpercentile(t_rhos, 97.5)), 4)
                t_p = round(two_sided_bootstrap_p(t_rhos), 4)

    return {
        "n": int(n),
        "spearman_rho": round(rho, 4) if not np.isnan(rho) else float("nan"),
        "spearman_p": round(sp_p, 6) if not np.isnan(sp_p) else float("nan"),
        "fisher_ci95_low": round(f_low, 4) if not np.isnan(f_low) else float("nan"),
        "fisher_ci95_high": round(f_high, 4) if not np.isnan(f_high) else float("nan"),
        "player_ci95_low": (
            round(float(np.nanpercentile(p_rhos, 2.5)), 4)
            if np.any(~np.isnan(p_rhos))
            else float("nan")
        ),
        "player_ci95_high": (
            round(float(np.nanpercentile(p_rhos, 97.5)), 4)
            if np.any(~np.isnan(p_rhos))
            else float("nan")
        ),
        "player_boot_p": round(two_sided_bootstrap_p(p_rhos), 4),
        "team_ci95_low": t_low,
        "team_ci95_high": t_high,
        "team_boot_p": t_p,
    }


def compare_dependent_correlations(
    df: pd.DataFrame,
    target_col: str,
    metric_a_col: str,
    metric_b_col: str,
    *,
    cluster_col: str | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Kiểm định `rho(target, A) - rho(target, B)` bằng Steiger's Z + player/team bootstrap."""
    cols = [target_col, metric_a_col, metric_b_col] + (
        [cluster_col] if cluster_col and cluster_col in df.columns else []
    )
    sub = df[cols].dropna().reset_index(drop=True)
    n = len(sub)
    if n < 6:
        return {
            "n": int(n),
            "rho_a": float("nan"),
            "rho_b": float("nan"),
            "rho_ab": float("nan"),
            "delta_rho": float("nan"),
            "steiger_z": float("nan"),
            "steiger_p": float("nan"),
            "player_ci95_low": float("nan"),
            "player_ci95_high": float("nan"),
            "player_boot_p": float("nan"),
            "team_ci95_low": float("nan"),
            "team_ci95_high": float("nan"),
            "team_boot_p": float("nan"),
        }

    y = sub[target_col].to_numpy(dtype=float)
    xa = sub[metric_a_col].to_numpy(dtype=float)
    xb = sub[metric_b_col].to_numpy(dtype=float)
    rho_a, _ = _safe_spearman(y, xa)
    rho_b, _ = _safe_spearman(y, xb)
    rho_ab, _ = _safe_spearman(xa, xb)
    delta = rho_a - rho_b if not (np.isnan(rho_a) or np.isnan(rho_b)) else float("nan")
    z_stat, z_p = steiger_z_test(rho_a, rho_b, rho_ab, n)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    ry_m, ssy_m = _rank_centered_2d(y[idx_mat])
    rxa_m, ssxa_m = _rank_centered_2d(xa[idx_mat])
    rxb_m, ssxb_m = _rank_centered_2d(xb[idx_mat])
    p_diffs = _batch_spearman_from_centered(
        ry_m, ssy_m, rxa_m, ssxa_m
    ) - _batch_spearman_from_centered(ry_m, ssy_m, rxb_m, ssxb_m)

    t_low = t_high = t_p = float("nan")
    if cluster_col and cluster_col in sub.columns:
        clusters = sub[cluster_col].to_numpy()
        uniq = np.unique(clusters)
        if len(uniq) >= 5:
            rows_by_c = [np.flatnonzero(clusters == c) for c in uniq]
            t_diffs = np.empty(n_boot, dtype=float)
            rng_c = np.random.default_rng(seed + 1)
            n_c = len(rows_by_c)
            for b in range(n_boot):
                pk = rng_c.integers(0, n_c, size=n_c)
                idx_c = np.concatenate([rows_by_c[i] for i in pk])
                ry_c, ssy_c = _rank_centered_1d(y[idx_c])
                ra_c = _spearman_pair_1d(ry_c, ssy_c, xa[idx_c])
                rb_c = _spearman_pair_1d(ry_c, ssy_c, xb[idx_c])
                t_diffs[b] = ra_c - rb_c
            if np.any(~np.isnan(t_diffs)):
                t_low = round(float(np.nanpercentile(t_diffs, 2.5)), 4)
                t_high = round(float(np.nanpercentile(t_diffs, 97.5)), 4)
                t_p = round(two_sided_bootstrap_p(t_diffs), 4)

    return {
        "n": int(n),
        "rho_a": round(rho_a, 4) if not np.isnan(rho_a) else float("nan"),
        "rho_b": round(rho_b, 4) if not np.isnan(rho_b) else float("nan"),
        "rho_ab": round(rho_ab, 4) if not np.isnan(rho_ab) else float("nan"),
        "delta_rho": round(delta, 4) if not np.isnan(delta) else float("nan"),
        "steiger_z": round(z_stat, 4) if not np.isnan(z_stat) else float("nan"),
        "steiger_p": round(z_p, 4) if not np.isnan(z_p) else float("nan"),
        "player_ci95_low": (
            round(float(np.nanpercentile(p_diffs, 2.5)), 4)
            if np.any(~np.isnan(p_diffs))
            else float("nan")
        ),
        "player_ci95_high": (
            round(float(np.nanpercentile(p_diffs, 97.5)), 4)
            if np.any(~np.isnan(p_diffs))
            else float("nan")
        ),
        "player_boot_p": round(two_sided_bootstrap_p(p_diffs), 4),
        "team_ci95_low": t_low,
        "team_ci95_high": t_high,
        "team_boot_p": t_p,
    }


def bootstrap_player_ranking_stability_ci(
    seed_scores_df: pd.DataFrame,
    seed_cols: Sequence[str],
    *,
    top_ks: Sequence[int] = (10, 20, 50),
    rbo_p: float = 0.9,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Player bootstrap 95% CI cho các chỉ số ổn định bảng xếp hạng (`ICC(2,1)`, Spearman, Kendall, RBO, Top-K)."""
    from xai_football.xai.reliability import compute_player_ranking_stability

    cols = list(seed_cols)
    df = seed_scores_df[cols].dropna().reset_index(drop=True)
    n = len(df)
    base = compute_player_ranking_stability(
        df.assign(player_id=np.arange(n)), cols, top_ks=top_ks, rbo_p=rbo_p
    )["summary"]

    tracked = [
        "icc_2_1",
        "spearman_rho_mean",
        "kendall_tau_mean",
        f"rbo_p{rbo_p}_mean",
        *[f"top_{k}_overlap_mean" for k in top_ks],
    ]
    mat = df[cols].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boot: dict[str, list[float]] = {m: [] for m in tracked}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub_df = pd.DataFrame(mat[idx], columns=cols)
        sub_df["player_id"] = np.arange(n)
        res = compute_player_ranking_stability(sub_df, cols, top_ks=top_ks, rbo_p=rbo_p)["summary"]
        for m in tracked:
            boot[m].append(float(res[m]))

    out: dict[str, float | int] = {
        "n_players": int(n),
        "n_seeds": int(len(cols)),
        "n_boot": int(n_boot),
    }
    for m in tracked:
        arr = np.asarray(boot[m], dtype=float)
        out[m] = round(float(base[m]), 4)
        out[f"{m}_ci95_low"] = round(float(np.nanpercentile(arr, 2.5)), 4)
        out[f"{m}_ci95_high"] = round(float(np.nanpercentile(arr, 97.5)), 4)
    return out


def compare_player_ranking_stability(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    seed_cols: Sequence[str],
    *,
    id_col: str = "player_id",
    top_ks: Sequence[int] = (10, 20, 50),
    rbo_p: float = 0.9,
    n_boot: int = 500,
    seed: int = 42,
) -> list[dict[str, float | int | str]]:
    """So sánh độ ổn định xếp hạng (paired player bootstrap) giữa 2 biến thể (vd shrunk vs unshrunk)."""
    from xai_football.xai.reliability import compute_player_ranking_stability

    cols = list(seed_cols)
    a_clean = df_a[[id_col, *cols]].dropna().rename(columns={c: f"__a_{c}" for c in cols})
    b_clean = df_b[[id_col, *cols]].dropna().rename(columns={c: f"__b_{c}" for c in cols})
    merged = a_clean.merge(b_clean, on=id_col, how="inner").reset_index(drop=True)
    n = len(merged)
    if n < 5:
        return []

    a_cols = [f"__a_{c}" for c in cols]
    b_cols = [f"__b_{c}" for c in cols]
    mat_a = merged[a_cols].to_numpy(dtype=float)
    mat_b = merged[b_cols].to_numpy(dtype=float)

    base_a = compute_player_ranking_stability(
        pd.DataFrame(mat_a, columns=cols).assign(player_id=np.arange(n)),
        cols,
        top_ks=top_ks,
        rbo_p=rbo_p,
    )["summary"]
    base_b = compute_player_ranking_stability(
        pd.DataFrame(mat_b, columns=cols).assign(player_id=np.arange(n)),
        cols,
        top_ks=top_ks,
        rbo_p=rbo_p,
    )["summary"]

    tracked = [
        "icc_2_1",
        "spearman_rho_mean",
        "kendall_tau_mean",
        f"rbo_p{rbo_p}_mean",
        *[f"top_{k}_overlap_mean" for k in top_ks],
    ]
    boot_diffs: dict[str, list[float]] = {m: [] for m in tracked}
    rng = np.random.default_rng(seed)
    pid = np.arange(n)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ra = compute_player_ranking_stability(
            pd.DataFrame(mat_a[idx], columns=cols).assign(player_id=pid),
            cols,
            top_ks=top_ks,
            rbo_p=rbo_p,
        )["summary"]
        rb = compute_player_ranking_stability(
            pd.DataFrame(mat_b[idx], columns=cols).assign(player_id=pid),
            cols,
            top_ks=top_ks,
            rbo_p=rbo_p,
        )["summary"]
        for m in tracked:
            boot_diffs[m].append(float(ra[m]) - float(rb[m]))

    rows = []
    for m in tracked:
        arr = np.asarray(boot_diffs[m], dtype=float)
        rows.append(
            {
                "metric": m,
                "n_players": int(n),
                "val_a": round(float(base_a[m]), 4),
                "val_b": round(float(base_b[m]), 4),
                "diff_a_minus_b": round(float(base_a[m]) - float(base_b[m]), 4),
                "ci95_low": round(float(np.nanpercentile(arr, 2.5)), 4),
                "ci95_high": round(float(np.nanpercentile(arr, 97.5)), 4),
                "p_value": round(two_sided_bootstrap_p(arr), 4),
                "n_boot": int(n_boot),
            }
        )
    return rows


def test_correlation_attenuation(
    df: pd.DataFrame,
    raw_col: str,
    resid_col: str,
    target_col: str,
    *,
    cluster_col: str | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Kiểm định độ suy giảm tương quan `raw_rho - resid_rho` sau khử nhiễu không gian."""
    res = compare_dependent_correlations(
        df, target_col, raw_col, resid_col, cluster_col=cluster_col, n_boot=n_boot, seed=seed
    )
    raw_rho = float(res["rho_a"])
    resid_rho = float(res["rho_b"])
    atten_pct = (
        round(100.0 * (raw_rho - resid_rho) / abs(raw_rho), 2)
        if not np.isnan(raw_rho) and abs(raw_rho) > 1e-6 and not np.isnan(resid_rho)
        else float("nan")
    )
    return {**res, "attenuation_pct": atten_pct}
