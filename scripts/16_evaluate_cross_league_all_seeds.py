"""Kiểm thử ngoài (external test) EPL -> La Liga 2015/16 với ĐỦ 4 GNN x 5 seed.

Nguyên tắc (không được vi phạm):
    - Mô hình đã huấn luyện trên Premier League 2015/16 (run "official"). Script này
      KHÔNG huấn luyện, KHÔNG tinh chỉnh, KHÔNG chọn lại ngưỡng trên La Liga.
    - Toàn bộ 380 trận La Liga 2015/16 là dữ liệu kiểm thử.
    - Ngưỡng quyết định của mỗi seed lấy đúng từ validation EPL của chính seed đó
      (experiments/official/<model>/<seed>/run_manifest.json).

Hai bước:
    1. KIỂM CHỨNG NGUỒN: chạy lại 20 checkpoint trên tập test EPL và so với
       (a) xác suất đã lưu test_predictions.parquet, (b) chỉ số trong run_manifest.json.
       Lệch quá dung sai -> dừng, không sinh kết quả La Liga.
    2. KIỂM THỬ NGOÀI: suy luận trên toàn bộ đồ thị La Liga; chỉ số từng seed, trung bình
       5 seed, khoảng tin cậy 95% bằng bootstrap theo cụm trận (bootstrap độc lập trên
       hai miền để có CI cho hiệu số La Liga - EPL).

Đầu ra (results/cross_league/official_5seed/):
    source_verification.csv, per_seed_metrics.csv, model_transfer_summary.csv,
    per_team_metrics.csv, curves.json, predictions_laliga.parquet, manifest.json

Cách dùng:
    python scripts/16_evaluate_cross_league_all_seeds.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from xai_football.evaluation.significance import (  # noqa: E402
    compare_models,
    compare_models_thresholded,
    holm_adjust,
    two_sided_bootstrap_p,
)
from xai_football.graphs.dataset import load_graphs  # noqa: E402
from xai_football.modeling.gnn import build_gnn_model  # noqa: E402
from xai_football.utils.io import load_yaml  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402
from xai_football.utils.provenance import get_git_info  # noqa: E402

logger = get_logger("cross_league_all_seeds")

MODELS = ["gcn", "gatv2", "graphsage", "mpnn"]
SEEDS = [42, 123, 456, 789, 1024]
PROB_TOL = 1e-4  # sai khác xác suất tối đa so với test_predictions.parquet đã lưu
METRIC_TOL = 6e-4  # chỉ số trong manifest được làm tròn 4 chữ số


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def predict(
    model: torch.nn.Module, graphs: list, device: torch.device, batch_size: int = 1024
) -> np.ndarray:
    model.eval()
    out = []
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        logits = model(
            x=batch.x, edge_index=batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch
        )
        out.append(torch.sigmoid(logits.view(-1)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (p >= threshold).astype(int)
    prevalence = float(y.mean())
    ap = float(average_precision_score(y, p))
    return {
        "auc_pr": ap,
        "auc_roc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "prevalence": prevalence,
        "auc_pr_lift": ap / prevalence,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def graph_frame(graphs: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [int(g.match_id) for g in graphs],
            "possession_id": [int(g.possession_id) for g in graphs],
            "team_id": [int(g.team_id) for g in graphs],
            "y_true": [int(g.y.view(-1)[0].item()) for g in graphs],
            "n_nodes": [int(g.num_nodes) for g in graphs],
            "n_edges": [int(g.edge_index.shape[1]) for g in graphs],
        }
    )


def seed_mean_metric(y: np.ndarray, probs: np.ndarray, fn) -> float:
    """Trung bình chỉ số qua các seed (probs: [n_seed, n])."""
    return float(np.mean([fn(y, probs[i]) for i in range(probs.shape[0])]))


def cluster_bootstrap(
    frame: pd.DataFrame,
    probs: dict[str, np.ndarray],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, np.ndarray]]:
    """Bootstrap theo cụm trận. Trả về phân phối chỉ số trung-bình-5-seed cho từng model."""
    y = frame["y_true"].to_numpy()
    groups = [np.asarray(idx) for idx in frame.groupby("match_id").indices.values()]
    n_matches = len(groups)
    dist = {m: {"auc_pr": [], "auc_roc": [], "brier_score": []} for m in probs}
    for b in range(n_boot):
        pick = rng.integers(0, n_matches, size=n_matches)
        idx = np.concatenate([groups[i] for i in pick])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for m, pm in probs.items():
            pb = pm[:, idx]
            dist[m]["auc_pr"].append(seed_mean_metric(yb, pb, average_precision_score))
            dist[m]["auc_roc"].append(seed_mean_metric(yb, pb, roc_auc_score))
            dist[m]["brier_score"].append(seed_mean_metric(yb, pb, brier_score_loss))
        if (b + 1) % 100 == 0:
            logger.info("  bootstrap %d/%d", b + 1, n_boot)
    return {m: {k: np.asarray(v) for k, v in d.items()} for m, d in dist.items()}


def ci(a: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def downsample_curve(xs: np.ndarray, ys: np.ndarray, n: int = 200) -> list[list[float]]:
    if len(xs) > n:
        sel = np.unique(np.linspace(0, len(xs) - 1, n).round().astype(int))
        xs, ys = xs[sel], ys[sel]
    return [[round(float(a), 5), round(float(b), 5)] for a, b in zip(xs, ys)]


def curves_for(y: np.ndarray, p: np.ndarray) -> dict:
    prec, rec, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    bins = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(p, bins) - 1, 0, 9)
    calib = []
    for i in range(10):
        mask = which == i
        if mask.any():
            calib.append(
                {
                    "bin_lo": round(float(bins[i]), 2),
                    "bin_hi": round(float(bins[i + 1]), 2),
                    "n": int(mask.sum()),
                    "mean_pred": round(float(p[mask].mean()), 5),
                    "observed": round(float(y[mask].mean()), 5),
                }
            )
    return {
        "pr": downsample_curve(rec[::-1], prec[::-1]),
        "roc": downsample_curve(fpr, tpr),
        "calibration": calib,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--experiments-dir", default="experiments/official")
    ap.add_argument("--epl-processed-dir", default="data/processed/official")
    ap.add_argument("--laliga-processed-dir", default="data/processed/cross_league_laliga")
    ap.add_argument("--epl-test-split", default="data/splits/test_matches.csv")
    ap.add_argument("--epl-train-split", default="data/splits/train_matches.csv")
    ap.add_argument("--epl-val-split", default="data/splits/val_matches.csv")
    ap.add_argument("--output-dir", default="results/cross_league/official_5seed")
    ap.add_argument("--n-bootstraps", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    root = PROJECT_ROOT
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    exp_dir = root / args.experiments_dir

    # ---------------------------------------------------------------- dữ liệu
    epl_graphs, epl_index, epl_feat = load_graphs(root / args.epl_processed_dir)
    ll_graphs, ll_index, ll_feat = load_graphs(root / args.laliga_processed_dir)
    if epl_feat != ll_feat:
        raise SystemExit("Lược đồ đặc trưng EPL và La Liga KHÁC nhau — dừng.")

    test_ids = set(pd.read_csv(root / args.epl_test_split)["match_id"].astype(int))
    train_ids = set(pd.read_csv(root / args.epl_train_split)["match_id"].astype(int))
    val_ids = set(pd.read_csv(root / args.epl_val_split)["match_id"].astype(int))
    epl_test_graphs = [g for g in epl_graphs if int(g.match_id) in test_ids]
    epl_frame = graph_frame(epl_test_graphs)
    ll_frame = graph_frame(ll_graphs)

    # Căn hàng đồ thị <-> graph_index, và kiểm tra rò rỉ giữa hai miền
    if (
        not (ll_frame["match_id"].to_numpy() == ll_index["match_id"].to_numpy()).all()
        or not (ll_frame["possession_id"].to_numpy() == ll_index["possession_id"].to_numpy()).all()
    ):
        raise SystemExit("graphs.pt và graph_index.parquet của La Liga không cùng thứ tự — dừng.")
    ll_match_ids = set(ll_frame["match_id"])
    leak = ll_match_ids & (train_ids | val_ids | test_ids)
    if leak:
        raise SystemExit(f"RÒ RỈ: {len(leak)} trận La Liga trùng match_id với EPL — dừng.")
    if ll_frame.duplicated(["match_id", "possession_id"]).any():
        raise SystemExit("La Liga có possession trùng khóa — dừng.")

    node_in_dim = int(ll_graphs[0].x.shape[1])
    edge_in_dim = int(ll_graphs[0].edge_attr.shape[1])
    logger.info(
        "EPL test: %d đồ thị / %d trận | La Liga: %d đồ thị / %d trận",
        len(epl_frame),
        epl_frame["match_id"].nunique(),
        len(ll_frame),
        ll_frame["match_id"].nunique(),
    )

    # ------------------------------------------------------- suy luận 20 mô hình
    y_epl = epl_frame["y_true"].to_numpy()
    y_ll = ll_frame["y_true"].to_numpy()
    probs_epl: dict[str, np.ndarray] = {}
    probs_ll: dict[str, np.ndarray] = {}
    thresholds_by_model: dict[str, list[float]] = {}
    verify_rows, seed_rows, ckpt_info = [], [], []

    for m in MODELS:
        cfg = load_yaml(root / f"configs/model/{m}.yaml")
        pe, pl = [], []
        for s in SEEDS:
            run_dir = exp_dir / m / str(s)
            ckpt_path = run_dir / "best_model.pt"
            manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
            if manifest["model_name"] != m or int(manifest["seed"]) != s:
                raise SystemExit(f"run_manifest không khớp thư mục: {run_dir}")
            if manifest["n_test_graphs"] != len(epl_frame):
                raise SystemExit(
                    f"Số đồ thị test EPL khác manifest ({manifest['n_test_graphs']} vs {len(epl_frame)})"
                )
            threshold = float(manifest["threshold"])
            thresholds_by_model.setdefault(m, []).append(threshold)

            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            model = build_gnn_model(cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
            model.load_state_dict(state, strict=True)
            model.to(device).eval()
            n_params = sum(p.numel() for p in model.parameters())
            if n_params != manifest["n_parameters"]:
                raise SystemExit(f"Số tham số khác manifest: {m}/{s}")

            # --- Bước 1: kiểm chứng nguồn trên test EPL
            p_e = predict(model, epl_test_graphs, device)
            stored = pd.read_parquet(run_dir / "test_predictions.parquet")
            merged = (
                epl_frame[["match_id", "possession_id"]]
                .assign(p=p_e)
                .merge(stored, on=["match_id", "possession_id"], how="inner", validate="one_to_one")
            )
            if len(merged) != len(epl_frame):
                raise SystemExit(f"test_predictions.parquet không phủ đủ tập test: {m}/{s}")
            max_prob_diff = float(np.abs(merged["p"] - merged["y_prob"]).max())
            me = point_metrics(y_epl, p_e, threshold)
            ref = manifest["test_metrics"]
            max_metric_diff = max(
                abs(me[k] - ref[k])
                for k in (
                    "auc_pr",
                    "auc_roc",
                    "brier_score",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                )
            )
            ok = max_prob_diff <= PROB_TOL and max_metric_diff <= METRIC_TOL
            verify_rows.append(
                {
                    "model": m,
                    "seed": s,
                    "max_abs_prob_diff": max_prob_diff,
                    "max_abs_metric_diff": max_metric_diff,
                    "auc_pr_recomputed": round(me["auc_pr"], 4),
                    "auc_pr_manifest": ref["auc_pr"],
                    "status": "PASS" if ok else "FAIL",
                }
            )

            # --- Bước 2: kiểm thử ngoài trên La Liga
            p_l = predict(model, ll_graphs, device)
            ml = point_metrics(y_ll, p_l, threshold)
            for dom, frame, met in (("epl_test", epl_frame, me), ("laliga", ll_frame, ml)):
                seed_rows.append(
                    {
                        "model": m,
                        "seed": s,
                        "domain": dom,
                        "n_graphs": len(frame),
                        "n_matches": int(frame["match_id"].nunique()),
                        **{k: round(v, 6) for k, v in met.items()},
                    }
                )
            ckpt_info.append(
                {
                    "model": m,
                    "seed": s,
                    "path": str(ckpt_path.relative_to(root)).replace("\\", "/"),
                    "sha256": sha256_file(ckpt_path),
                    "epoch": int(ckpt.get("epoch", -1)) if isinstance(ckpt, dict) else -1,
                    "threshold_from_epl_validation": threshold,
                    "n_parameters": n_params,
                }
            )
            pe.append(p_e)
            pl.append(p_l)
            logger.info(
                "%-9s seed %-4d | EPL test AUC-PR %.4f (manifest %.4f, %s) | La Liga AUC-PR %.4f",
                m,
                s,
                me["auc_pr"],
                ref["auc_pr"],
                "PASS" if ok else "FAIL",
                ml["auc_pr"],
            )
        probs_epl[m] = np.vstack(pe)
        probs_ll[m] = np.vstack(pl)

    verify_df = pd.DataFrame(verify_rows)
    verify_df.to_csv(out_dir / "source_verification.csv", index=False)
    n_fail = int((verify_df["status"] != "PASS").sum())
    if n_fail:
        logger.error("KIỂM CHỨNG NGUỒN THẤT BẠI %d/20 — không sinh kết quả La Liga.", n_fail)
        return 1
    logger.info("Kiểm chứng nguồn: 20/20 checkpoint tái lập đúng kết quả test EPL.")

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(out_dir / "per_seed_metrics.csv", index=False)

    # ------------------------------------------------------------- bootstrap
    logger.info("Bootstrap theo cụm trận (%d lần) — La Liga...", args.n_bootstraps)
    rng = np.random.default_rng(args.bootstrap_seed)
    boot_ll = cluster_bootstrap(ll_frame, probs_ll, args.n_bootstraps, rng)
    logger.info("Bootstrap theo cụm trận (%d lần) — EPL test...", args.n_bootstraps)
    boot_epl = cluster_bootstrap(epl_frame, probs_epl, args.n_bootstraps, rng)

    summary_rows = []
    for m in MODELS:
        row: dict = {"model": m, "n_seeds": len(SEEDS)}
        for metric in ("auc_pr", "auc_roc", "brier_score"):
            e = seed_df[(seed_df.model == m) & (seed_df.domain == "epl_test")][metric]
            ll = seed_df[(seed_df.model == m) & (seed_df.domain == "laliga")][metric]
            n = min(len(boot_ll[m][metric]), len(boot_epl[m][metric]))
            diff = boot_ll[m][metric][:n] - boot_epl[m][metric][:n]
            lo_l, hi_l = ci(boot_ll[m][metric])
            lo_e, hi_e = ci(boot_epl[m][metric])
            lo_d, hi_d = ci(diff)
            delta = float(ll.mean() - e.mean())
            row.update(
                {
                    f"epl_test_{metric}_mean": round(float(e.mean()), 4),
                    f"epl_test_{metric}_std": round(float(e.std(ddof=1)), 4),
                    f"epl_test_{metric}_ci_lo": round(lo_e, 4),
                    f"epl_test_{metric}_ci_hi": round(hi_e, 4),
                    f"laliga_{metric}_mean": round(float(ll.mean()), 4),
                    f"laliga_{metric}_std": round(float(ll.std(ddof=1)), 4),
                    f"laliga_{metric}_ci_lo": round(lo_l, 4),
                    f"laliga_{metric}_ci_hi": round(hi_l, 4),
                    f"delta_{metric}": round(delta, 4),
                    f"delta_{metric}_ci_lo": round(lo_d, 4),
                    f"delta_{metric}_ci_hi": round(hi_d, 4),
                    f"delta_{metric}_significant": bool(lo_d > 0 or hi_d < 0),
                }
            )
        for dom in ("epl_test", "laliga"):
            sub = seed_df[(seed_df.model == m) & (seed_df.domain == dom)]
            row[f"{dom}_prevalence"] = round(float(sub["prevalence"].iloc[0]), 4)
            row[f"{dom}_auc_pr_lift_mean"] = round(float(sub["auc_pr_lift"].mean()), 4)
            for k in ("accuracy", "precision", "recall", "f1"):
                row[f"{dom}_{k}_mean"] = round(float(sub[k].mean()), 4)
        row["relative_change_auc_pr_pct"] = round(
            100 * row["delta_auc_pr"] / row["epl_test_auc_pr_mean"], 2
        )
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "model_transfer_summary.csv", index=False)

    # Kiểm định paired cluster bootstrap (380 trận La Liga) giữa 4 GNN + Holm–Bonferroni
    ll_probs_list = {m: [probs_ll[m][i] for i in range(len(SEEDS))] for m in MODELS}
    ll_ci_cont, ll_pairs_cont = compare_models(
        y_true=y_ll.astype(int),
        groups=ll_frame["match_id"].to_numpy(),
        model_probs=ll_probs_list,
        metrics=("auc_pr", "auc_roc", "brier_score"),
        n_boot=max(2000, int(args.n_bootstraps)),
        seed=int(args.bootstrap_seed),
    )
    ll_ci_thr, ll_pairs_thr = compare_models_thresholded(
        y_true=y_ll.astype(int),
        groups=ll_frame["match_id"].to_numpy(),
        model_probs=ll_probs_list,
        model_thresholds=thresholds_by_model,
        metrics=("accuracy", "precision", "recall", "f1"),
        n_boot=max(2000, int(args.n_bootstraps)),
        seed=int(args.bootstrap_seed),
    )
    ll_ci_cont.to_csv(out_dir / "laliga_model_metric_ci.csv", index=False)
    ll_pairs_cont.to_csv(out_dir / "laliga_model_significance.csv", index=False)
    ll_ci_thr.to_csv(out_dir / "laliga_threshold_metric_ci.csv", index=False)
    ll_pairs_thr.to_csv(out_dir / "laliga_threshold_significance.csv", index=False)

    # Kiểm định EPL vs La Liga (p-value hai phía + Holm) cho từng mô hình & metric
    transfer_rows = []
    for metric in ("auc_pr", "auc_roc", "brier_score"):
        p_raw = []
        sub_rows = []
        for m in MODELS:
            n = min(len(boot_ll[m][metric]), len(boot_epl[m][metric]))
            diff = boot_ll[m][metric][:n] - boot_epl[m][metric][:n]
            e_mean = float(
                seed_df[(seed_df.model == m) & (seed_df.domain == "epl_test")][metric].mean()
            )
            ll_mean = float(
                seed_df[(seed_df.model == m) & (seed_df.domain == "laliga")][metric].mean()
            )
            p_val = two_sided_bootstrap_p(diff)
            p_raw.append(p_val)
            sub_rows.append(
                {
                    "model": m,
                    "metric": metric,
                    "epl_mean": round(e_mean, 4),
                    "laliga_mean": round(ll_mean, 4),
                    "delta_laliga_minus_epl": round(ll_mean - e_mean, 4),
                    "ci95_low": round(float(np.percentile(diff, 2.5)), 4),
                    "ci95_high": round(float(np.percentile(diff, 97.5)), 4),
                    "p_value": round(float(p_val), 4),
                }
            )
        for r, ph in zip(sub_rows, holm_adjust(p_raw), strict=True):
            r["p_value_holm"] = round(float(ph), 4)
            r["significant_holm_0.05"] = bool(ph < 0.05)
            transfer_rows.append(r)
    pd.DataFrame(transfer_rows).to_csv(out_dir / "transfer_significance.csv", index=False)

    # ------------------------------------------------- theo đội + đường cong + dự đoán
    team_rows = []
    for tid, idx in ll_frame.groupby("team_id").indices.items():
        idx = np.asarray(idx)
        yt = y_ll[idx]
        for m in MODELS:
            team_rows.append(
                {
                    "team_id": int(tid),
                    "model": m,
                    "n_graphs": int(len(idx)),
                    "prevalence": round(float(yt.mean()), 4),
                    "auc_pr": round(
                        seed_mean_metric(yt, probs_ll[m][:, idx], average_precision_score), 4
                    ),
                    "auc_roc": round(seed_mean_metric(yt, probs_ll[m][:, idx], roc_auc_score), 4),
                }
            )
    pd.DataFrame(team_rows).to_csv(out_dir / "per_team_metrics.csv", index=False)

    # Đường cong vẽ từ xác suất trung bình 5 seed (chỉ để minh họa; bảng số dùng trung bình chỉ số từng seed)
    curves = {
        m: {
            "epl_test": curves_for(y_epl, probs_epl[m].mean(axis=0)),
            "laliga": curves_for(y_ll, probs_ll[m].mean(axis=0)),
        }
        for m in MODELS
    }
    (out_dir / "curves.json").write_text(json.dumps(curves), encoding="utf-8")

    pred = ll_frame.copy()
    for m in MODELS:
        for i, s in enumerate(SEEDS):
            pred[f"{m}_s{s}"] = probs_ll[m][i].astype(np.float32)
        pred[f"{m}_mean"] = probs_ll[m].mean(axis=0).astype(np.float32)
    pred.to_parquet(out_dir / "predictions_laliga.parquet", index=False)

    manifest_out = {
        "title": "External test: models trained on Premier League 2015/16, tested on La Liga 2015/16",
        "protocol": {
            "training_on_target": False,
            "fine_tuning_on_target": False,
            "threshold_reselected_on_target": False,
            "threshold_source": "EPL validation, per seed (run_manifest.json)",
            "target_matches_used": "all 380 as test",
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": get_git_info(root),
        "source_domain": {
            "competition": "Premier League",
            "season": "2015/2016",
            "test_matches": len(test_ids),
            "test_graphs": int(len(epl_frame)),
            "test_prevalence": round(float(y_epl.mean()), 6),
        },
        "target_domain": {
            "competition": "La Liga",
            "season": "2015/2016",
            "competition_id": 11,
            "season_id": 27,
            "matches": int(ll_frame["match_id"].nunique()),
            "graphs": int(len(ll_frame)),
            "positives": int(y_ll.sum()),
            "prevalence": round(float(y_ll.mean()), 6),
            "graphs_sha256": sha256_file(root / args.laliga_processed_dir / "graphs.pt"),
        },
        "feature_names": ll_feat,
        "checks": {
            "source_verification": "20/20 PASS",
            "prob_tolerance": PROB_TOL,
            "metric_tolerance": METRIC_TOL,
            "match_id_overlap_with_epl": 0,
            "feature_schema_identical": True,
        },
        "bootstrap": {
            "type": "cluster by match, independent in each domain",
            "n": args.n_bootstraps,
            "seed": args.bootstrap_seed,
            "statistic": "mean over 5 seeds of the per-seed metric",
        },
        "checkpoints": ckpt_info,
        "significance_outputs": [
            "laliga_model_metric_ci.csv",
            "laliga_model_significance.csv",
            "laliga_threshold_metric_ci.csv",
            "laliga_threshold_significance.csv",
            "transfer_significance.csv",
        ],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== KIỂM THỬ NGOÀI EPL -> LA LIGA (trung bình 5 seed) ===")
    show = summary_df[
        [
            "model",
            "epl_test_auc_pr_mean",
            "laliga_auc_pr_mean",
            "laliga_auc_pr_ci_lo",
            "laliga_auc_pr_ci_hi",
            "delta_auc_pr",
            "delta_auc_pr_ci_lo",
            "delta_auc_pr_ci_hi",
            "epl_test_auc_roc_mean",
            "laliga_auc_roc_mean",
        ]
    ]
    print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
