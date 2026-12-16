"""Baseline PHI ĐỒ THỊ (Tabular Baselines) — Tầng 3(a).

Tham chiếu: configs/model/baseline_tabular.yaml và docs/Quy_trinh_XAI_Football.md, mục 5.2.
Các mô hình:
    - Logistic Regression
    - Random Forest
    - Artificial Neural Network (MLP/ANN)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from xai_football.evaluation.metrics import compute_binary_metrics, find_best_threshold
from xai_football.utils.logging import get_logger

logger = get_logger("tabular_baselines")


def train_and_eval_tabular_baselines(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    X_val: pd.DataFrame | np.ndarray,
    y_val: np.ndarray,
    X_test: pd.DataFrame | np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    config: dict | None = None,
    threshold_strategy: str = "val_optimal",
    seed: int = 42,
) -> dict[str, Any]:
    """Huấn luyện và đánh giá 3 mô hình baseline phi đồ thị:
    Logistic Regression, Random Forest, ANN.

    Quy tắc phân định Validation - Test:
        - Threshold tối ưu được tìm DUY NHẤT trên tập Validation (tối đa hóa F1).
        - Ngưỡng này sau đó được áp dụng cố định khi đánh giá trên tập Test.
        - AUC-PR và AUC-ROC được tính từ xác suất liên tục, không phụ thuộc threshold.

    Args:
        X_train, y_train: Dữ liệu huấn luyện.
        X_val, y_val: Dữ liệu kiểm định.
        X_test, y_test: Dữ liệu kiểm tra độc lập.
        config: Cấu hình siêu tham số từ baseline_tabular.yaml.
        threshold_strategy: 'val_optimal' (tìm ngưỡng tốt nhất trên val) hoặc 'fixed_0.5'.
        seed: Random seed cho việc khởi tạo mô hình.

    Returns:
        dict gồm:
            "models": dict các model đã huấn luyện,
            "scaler": StandardScaler,
            "val_metrics": dict độ đo trên tập validation,
            "test_metrics": dict độ đo trên tập test (nếu có X_test),
            "val_probs": dict xác suất dự đoán trên tập validation,
            "test_probs": dict xác suất dự đoán trên tập test,
            "thresholds": dict ngưỡng quyết định đã chọn cho từng mô hình.
    """
    cfg = config or {}
    models_cfg = cfg.get("models", {})

    # Chuẩn hóa đặc trưng cho các mô hình nhạy cảm với khoảng giá trị (Logistic Regression, ANN)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_va_scaled = scaler.transform(X_val)
    X_te_scaled = scaler.transform(X_test) if X_test is not None else None

    results: dict[str, Any] = {
        "models": {},
        "scaler": scaler,
        "val_metrics": {},
        "test_metrics": {},
        "val_probs": {},
        "test_probs": {},
        "thresholds": {},
    }

    # 1. Logistic Regression
    lr_cfg = models_cfg.get("logistic_regression", {})
    lr = LogisticRegression(
        class_weight=lr_cfg.get("class_weight", "balanced"),
        max_iter=int(lr_cfg.get("max_iter", 1000)),
        random_state=seed,
    )
    lr.fit(X_tr_scaled, y_train)
    va_prob_lr = lr.predict_proba(X_va_scaled)[:, 1]
    th_lr = (
        find_best_threshold(y_val, va_prob_lr, metric="f1")
        if threshold_strategy == "val_optimal"
        else 0.5
    )
    results["models"]["logistic_regression"] = lr
    results["val_probs"]["logistic_regression"] = va_prob_lr
    results["thresholds"]["logistic_regression"] = th_lr
    results["val_metrics"]["logistic_regression"] = compute_binary_metrics(
        y_val, va_prob_lr, threshold=th_lr
    )

    if X_te_scaled is not None and y_test is not None:
        te_prob_lr = lr.predict_proba(X_te_scaled)[:, 1]
        results["test_probs"]["logistic_regression"] = te_prob_lr
        results["test_metrics"]["logistic_regression"] = compute_binary_metrics(
            y_test, te_prob_lr, threshold=th_lr
        )

    # 2. Random Forest
    rf_cfg = models_cfg.get("random_forest", {})
    rf = RandomForestClassifier(
        n_estimators=int(rf_cfg.get("n_estimators", 500)),
        class_weight=rf_cfg.get("class_weight", "balanced"),
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)  # Tree-based không bắt buộc scale
    va_prob_rf = rf.predict_proba(X_val)[:, 1]
    th_rf = (
        find_best_threshold(y_val, va_prob_rf, metric="f1")
        if threshold_strategy == "val_optimal"
        else 0.5
    )
    results["models"]["random_forest"] = rf
    results["val_probs"]["random_forest"] = va_prob_rf
    results["thresholds"]["random_forest"] = th_rf
    results["val_metrics"]["random_forest"] = compute_binary_metrics(
        y_val, va_prob_rf, threshold=th_rf
    )

    if X_test is not None and y_test is not None:
        te_prob_rf = rf.predict_proba(X_test)[:, 1]
        results["test_probs"]["random_forest"] = te_prob_rf
        results["test_metrics"]["random_forest"] = compute_binary_metrics(
            y_test, te_prob_rf, threshold=th_rf
        )

    # 3. ANN (MLP Classifier)
    # Lưu ý phương pháp luận: sklearn MLPClassifier không hỗ trợ dropout trong kiến trúc.
    # Cơ chế regularization được kiểm soát qua tham số L2 penalty (alpha).
    ann_cfg = models_cfg.get("ann", {})
    hidden_layers = tuple(ann_cfg.get("hidden_layers", [64, 32]))
    max_iter = int(ann_cfg.get("epochs", 200))
    alpha = float(ann_cfg.get("alpha", 0.0001))
    ann = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        max_iter=max_iter,
        alpha=alpha,
        random_state=seed,
        early_stopping=True,
    )
    ann.fit(X_tr_scaled, y_train)
    va_prob_ann = ann.predict_proba(X_va_scaled)[:, 1]
    th_ann = (
        find_best_threshold(y_val, va_prob_ann, metric="f1")
        if threshold_strategy == "val_optimal"
        else 0.5
    )
    results["models"]["ann"] = ann
    results["val_probs"]["ann"] = va_prob_ann
    results["thresholds"]["ann"] = th_ann
    results["val_metrics"]["ann"] = compute_binary_metrics(y_val, va_prob_ann, threshold=th_ann)

    if X_te_scaled is not None and y_test is not None:
        te_prob_ann = ann.predict_proba(X_te_scaled)[:, 1]
        results["test_probs"]["ann"] = te_prob_ann
        results["test_metrics"]["ann"] = compute_binary_metrics(
            y_test, te_prob_ann, threshold=th_ann
        )

    logger.info("Hoàn tất huấn luyện 3 baseline phi đồ thị (strategy: %s):", threshold_strategy)
    for name, m in results["val_metrics"].items():
        logger.info(
            "  %s | Val PR: %.4f | Val ROC: %.4f | F1: %.4f (th=%.4f)",
            name,
            m["auc_pr"],
            m["auc_roc"],
            m["f1"],
            results["thresholds"][name],
        )

    return results


def train_and_eval_matched_pytorch_mlp(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray | list[int],
    X_val: pd.DataFrame | np.ndarray,
    y_val: np.ndarray | list[int],
    X_test: pd.DataFrame | np.ndarray | None = None,
    y_test: np.ndarray | list[int] | None = None,
    *,
    hidden_dims: tuple[int, ...] = (64, 32),
    epochs: int = 200,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lr_patience: int = 10,
    lr_factor: float = 0.5,
    early_stopping_patience: int = 20,
    use_pos_weight: bool = True,
    threshold_strategy: str = "val_optimal",
    seed: int = 42,
) -> dict[str, Any]:
    """Train a PyTorch MLP under the exact GNN training protocol for fairness auditing.

    Matches `configs/train.yaml`: AdamW, optional train-split `pos_weight`,
    ReduceLROnPlateau, and early stopping monitored strictly on external
    validation `auc_pr` before threshold selection on validation probabilities.
    """
    import copy

    import torch
    import torch.nn as nn
    from sklearn.metrics import average_precision_score
    from torch.utils.data import DataLoader, TensorDataset

    from xai_football.utils.seed import set_seed

    set_seed(seed)
    torch_device = torch.device("cpu")

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(np.asarray(X_train, dtype=np.float32))
    x_va = scaler.transform(np.asarray(X_val, dtype=np.float32))
    x_te = scaler.transform(np.asarray(X_test, dtype=np.float32)) if X_test is not None else None

    y_tr_arr = np.asarray(y_train, dtype=np.float32)
    y_va_arr = np.asarray(y_val, dtype=int)
    y_te_arr = np.asarray(y_test, dtype=int) if y_test is not None else None

    layers: list[nn.Module] = []
    in_dim = x_tr.shape[1]
    for h_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, int(h_dim)))
        layers.append(nn.ReLU())
        in_dim = int(h_dim)
    layers.append(nn.Linear(in_dim, 1))
    model = nn.Sequential(*layers).to(torch_device)

    n_pos = float(np.sum(y_tr_arr == 1))
    n_neg = float(np.sum(y_tr_arr == 0))
    pos_weight_val = (n_neg / n_pos) if (use_pos_weight and n_pos > 0 and n_neg > 0) else 1.0
    criterion = (
        nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
        if use_pos_weight
        else nn.BCEWithLogitsLoss()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=lr_factor, patience=lr_patience
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_arr)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    x_va_tensor = torch.from_numpy(x_va)
    has_both_val = len(np.unique(y_va_arr)) > 1

    best_val_pr = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    epochs_trained = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx).squeeze(-1)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs_ep = torch.sigmoid(model(x_va_tensor).squeeze(-1)).numpy()
        val_pr = (
            float(average_precision_score(y_va_arr, va_probs_ep))
            if has_both_val
            else float(np.mean(y_va_arr))
        )
        scheduler.step(val_pr)
        epochs_trained = epoch

        if val_pr > best_val_pr + 1e-9:
            best_val_pr = val_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stopping_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_probs = torch.sigmoid(model(x_va_tensor).squeeze(-1)).numpy()
        te_probs = (
            torch.sigmoid(model(torch.from_numpy(x_te)).squeeze(-1)).numpy()
            if x_te is not None
            else None
        )

    th = (
        find_best_threshold(y_va_arr, va_probs, metric="f1")
        if threshold_strategy == "val_optimal"
        else 0.5
    )
    out: dict[str, Any] = {
        "model": model,
        "scaler": scaler,
        "val_probs": va_probs,
        "test_probs": te_probs,
        "threshold": float(th),
        "val_metrics": compute_binary_metrics(y_va_arr, va_probs, threshold=th),
        "test_metrics": (
            compute_binary_metrics(y_te_arr, te_probs, threshold=th)
            if (te_probs is not None and y_te_arr is not None)
            else None
        ),
        "best_epoch": int(best_epoch),
        "epochs_trained": int(epochs_trained),
        "best_val_auc_pr": round(float(best_val_pr), 6),
        "pos_weight_used": round(float(pos_weight_val), 6),
    }
    return out
