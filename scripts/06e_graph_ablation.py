"""Bước 3 & 5 (bổ sung) — Graph Structural Ablation & Construction Sensitivity Analysis.

Kiểm chứng trực tiếp vai trò của cấu trúc đồ thị (Step 3.1) và độ nhạy cách dựng
đồ thị (Step 3.2) trên cùng split 266/57/57 và cùng hyperparameters `configs/train.yaml`:

Structural Ablation (`graph_ablation_comparison.csv`, cùng 6,646 đồ thị Test):
    - mpnn_full               : MPNN đầy đủ (x, edge_index, edge_attr)
    - gatv2_with_edge_attr    : GATv2 (2 layers, 4 heads, edge_dim=12) có dùng edge_attr
    - mpnn_coalesce_weighted  : Gộp đa cạnh cùng (u, v) + trọng số bội số (13 chiều cạnh)
    - mpnn_no_edge_attr       : MPNN với edge_attr = 0 (chỉ cấu trúc + node features)
    - mpnn_shuffled_edges     : Xáo trộn tất định kết nối (u != v), giữ nguyên túi x & edge_attr
    - mpnn_no_message_passing : Không truyền thông điệp (cạnh rỗng [2, 0] -> Node MLP)

Construction Sensitivity (`graph_sensitivity_comparison.csv`):
    - match_dominant_roles    : Vai trò chủ đạo theo trận (cấu hình chính thức = mpnn_full)
    - starting_roles          : Vai trò xuất phát đầu trận (an toàn thời gian tuyệt đối)
    - coalesce_weighted       : Tóm tắt gộp đa cạnh vs keep_multi_edge
    - min_edges_ge_3          : Lọc đồ thị >= 3 đường chuyền (cả train và test)
    - min_edges_ge_4          : Lọc đồ thị >= 4 đường chuyền (ngưỡng mẫu XAI Gate D17)
    - open_play_only          : Chỉ giữ Regular Play (loại set-piece)

Đầu ra:
    results/tables/<run>/graph_ablation_comparison.csv
    results/tables/<run>/graph_ablation_all_seeds.csv
    results/tables/<run>/graph_ablation_significance.csv
    results/tables/<run>/graph_sensitivity_comparison.csv
    results/tables/<run>/graph_sensitivity_all_seeds.csv
    results/metadata/<run>/graph_ablation_manifest.json
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_football.data.splits import load_match_splits  # noqa: E402
from xai_football.evaluation.metrics import (  # noqa: E402
    compute_binary_metrics,
    find_best_threshold,
)
from xai_football.evaluation.significance import (  # noqa: E402
    _finalize_pairwise_holm,
    align_predictions,
    bootstrap_metric_matrix,
    compare_models,
    compare_models_thresholded,
    point_metric,
    two_sided_bootstrap_p,
)
from xai_football.graphs.ablation import (  # noqa: E402
    coalesce_weighted_graphs,
    disable_message_passing,
    filter_graphs_by_min_edges,
    filter_graphs_by_play_pattern,
    remap_starting_roles,
    shuffle_graph_edges,
    strip_for_training,
    zero_edge_attr,
)
from xai_football.graphs.dataset import load_graphs, load_player_starting_roles  # noqa: E402
from xai_football.modeling.gnn import build_gnn_model  # noqa: E402
from xai_football.training.losses import build_loss_fn  # noqa: E402
from xai_football.training.optimizers import build_optimizer, build_scheduler  # noqa: E402
from xai_football.utils.io import load_yaml, save_atomic_csv, save_atomic_json  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402
from xai_football.utils.paths import (  # noqa: E402
    get_interim_dir,
    get_metadata_dir,
    get_processed_dir,
    get_split_dir,
    get_tables_dir,
)
from xai_football.utils.provenance import get_git_info  # noqa: E402

logger = get_logger("graph_ablation")

STRUCTURAL_VARIANTS = [
    "mpnn_full",
    "gatv2_with_edge_attr",
    "mpnn_coalesce_weighted",
    "mpnn_no_edge_attr",
    "mpnn_shuffled_edges",
    "mpnn_no_message_passing",
]
SENSITIVITY_VARIANTS = [
    "starting_roles",
    "min_edges_ge_3",
    "min_edges_ge_4",
    "open_play_only",
]
ALL_VARIANTS = STRUCTURAL_VARIANTS + SENSITIVITY_VARIANTS
METRICS = ["accuracy", "precision", "recall", "f1", "auc_roc", "auc_pr", "brier_score"]


def _pack_dataset(graphs: list[Any], match_splits: dict[str, list[int]]) -> dict[str, Any]:
    """Đóng gói đồ thị nhẹ theo 3 tập train/val/test để truyền nhanh qua đĩa cho worker."""
    tr_m = set(match_splits["train"])
    va_m = set(match_splits["val"])
    te_m = set(match_splits["test"])

    def _split_pack(mids: set[int]) -> dict[str, Any]:
        sub = [g for g in graphs if int(g.match_id) in mids]
        return {
            "x": [g.x for g in sub],
            "edge_index": [g.edge_index for g in sub],
            "edge_attr": [g.edge_attr for g in sub],
            "y": torch.tensor([float(g.y.item()) for g in sub], dtype=torch.float32),
            "match_id": [int(g.match_id) for g in sub],
            "possession_id": [int(g.possession_id) for g in sub],
        }

    return {
        "train": _split_pack(tr_m),
        "val": _split_pack(va_m),
        "test": _split_pack(te_m),
    }


def _iter_fast_batches(
    pack: dict[str, Any], batch_size: int, shuffle: bool, rng: np.random.Generator | None = None
):
    """Tạo mini-batch PyTorch trực tiếp từ danh sách tensor, tránh overhead PyG Collater."""
    xs = pack["x"]
    eis = pack["edge_index"]
    eas = pack["edge_attr"]
    ys = pack["y"]
    n_total = len(xs)
    order = rng.permutation(n_total) if (shuffle and rng is not None) else np.arange(n_total)

    for start in range(0, n_total, batch_size):
        idx = order[start : start + batch_size]
        x_cat = torch.cat([xs[int(i)] for i in idx], dim=0)
        ea_cat = torch.cat([eas[int(i)] for i in idx], dim=0)
        y_cat = ys[torch.from_numpy(idx).long()]

        counts = [xs[int(i)].size(0) for i in idx]
        batch_vec = torch.repeat_interleave(
            torch.arange(len(counts), dtype=torch.long),
            torch.tensor(counts, dtype=torch.long),
        )
        e_parts = []
        off = 0
        for g_k, i in enumerate(idx):
            ei = eis[int(i)]
            if ei.size(1) > 0:
                e_parts.append(ei + off)
            off += counts[g_k]
        if e_parts:
            ei_cat = torch.cat(e_parts, dim=1)
        else:
            ei_cat = torch.empty((2, 0), dtype=torch.long)

        yield x_cat, ei_cat, ea_cat, y_cat, batch_vec


@torch.no_grad()
def _eval_pack(
    model: torch.nn.Module,
    pack: dict[str, Any],
    loss_fn: torch.nn.Module,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_probs: list[np.ndarray] = []
    total_loss = 0.0
    n_samples = len(pack["x"])
    for bx, bei, bea, by, bvec in _iter_fast_batches(pack, batch_size=batch_size, shuffle=False):
        bx = bx.to(device)
        bei = bei.to(device)
        bea = bea.to(device)
        by = by.to(device)
        bvec = bvec.to(device)
        logits = model(bx, bei, bea, bvec).view(-1)
        loss = loss_fn(logits, by)
        total_loss += float(loss.item()) * int(by.numel())
        all_probs.append(torch.sigmoid(logits).cpu().numpy())

    probs = np.concatenate(all_probs, axis=0) if all_probs else np.array([], dtype=float)
    targets = pack["y"].numpy().astype(int)
    avg_loss = total_loss / max(1, n_samples)
    return targets, probs, avg_loss


def _run_worker_job(job: dict[str, Any]) -> dict[str, Any]:
    """Worker huấn luyện một cặp (variant, seed) độc lập."""
    torch.set_num_threads(int(job.get("threads_per_worker", 1)))
    variant: str = job["variant"]
    seed: int = int(job["seed"])
    model_cfg: dict[str, Any] = job["model_cfg"]
    train_cfg: dict[str, Any] = job["train_cfg"]
    pack_path: str = job["pack_path"]
    pred_out_path: str = job["pred_out_path"]
    epochs: int = int(job["epochs"])
    batch_size: int = int(job["batch_size"])
    patience: int = int(job["patience"])
    device_str: str = job["device"]

    metrics_out_path: str = job["metrics_out_path"]
    if (
        not job.get("overwrite", False)
        and Path(metrics_out_path).exists()
        and Path(pred_out_path).exists()
    ):
        import json as _json

        return _json.loads(Path(metrics_out_path).read_text(encoding="utf-8"))
    device = torch.device(device_str)
    pack = torch.load(pack_path, weights_only=False)
    tr_pack, va_pack, te_pack = pack["train"], pack["val"], pack["test"]

    node_in_dim = int(tr_pack["x"][0].size(1))
    edge_in_dim = int(tr_pack["edge_attr"][0].size(1))

    n_pos = int(tr_pack["y"].sum().item())
    n_neg = int(len(tr_pack["y"]) - n_pos)
    pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    model = build_gnn_model(model_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim).to(device)
    optimizer = build_optimizer(model, train_cfg.get("optimizer", {}))
    loss_fn = build_loss_fn(train_cfg.get("loss", {}), pos_weight=pos_weight, device=device)
    scheduler = build_scheduler(optimizer, train_cfg.get("scheduler", {}), epochs=epochs)

    best_val_pr = -float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    rng = np.random.default_rng(seed)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, bei, bea, by, bvec in _iter_fast_batches(
            tr_pack, batch_size=batch_size, shuffle=True, rng=rng
        ):
            bx = bx.to(device)
            bei = bei.to(device)
            bea = bea.to(device)
            by = by.to(device)
            bvec = bvec.to(device)
            optimizer.zero_grad()
            logits = model(bx, bei, bea, bvec).view(-1)
            loss = loss_fn(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        va_y, va_p, _ = _eval_pack(model, va_pack, loss_fn, batch_size=batch_size, device=device)
        val_pr = compute_binary_metrics(va_y, va_p, threshold=0.5)["auc_pr"]

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_pr)
            else:
                scheduler.step()

        if val_pr > best_val_pr + 1e-5:
            best_val_pr = val_pr
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if no_improve >= patience:
            break

        if job.get("log_every") and (epoch == 1 or epoch % int(job["log_every"]) == 0):
            logger.info(
                "  [%s | seed=%d] ep %d/%d | val_pr=%.4f (best=%.4f @ ep %d)",
                variant,
                seed,
                epoch,
                epochs,
                val_pr,
                best_val_pr,
                best_epoch,
            )

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Validation threshold selection -> apply unchanged to Test
    va_y, va_p, va_loss = _eval_pack(model, va_pack, loss_fn, batch_size=batch_size, device=device)
    best_thresh = find_best_threshold(va_y, va_p, metric="f1")
    val_metrics = compute_binary_metrics(va_y, va_p, threshold=best_thresh)
    val_metrics["loss"] = round(va_loss, 4)

    te_y, te_p, te_loss = _eval_pack(model, te_pack, loss_fn, batch_size=batch_size, device=device)
    test_metrics = compute_binary_metrics(te_y, te_p, threshold=best_thresh)
    test_metrics["loss"] = round(te_loss, 4)

    pred_df = pd.DataFrame(
        {
            "match_id": te_pack["match_id"],
            "possession_id": te_pack["possession_id"],
            "y_true": te_y,
            "y_prob": te_p,
        }
    )
    Path(pred_out_path).parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_parquet(pred_out_path, index=False, engine="pyarrow")

    res_dict = {
        "variant": variant,
        "seed": seed,
        "n_train_graphs": len(tr_pack["x"]),
        "n_val_graphs": len(va_pack["x"]),
        "n_test_graphs": len(te_pack["x"]),
        "node_in_dim": node_in_dim,
        "edge_in_dim": edge_in_dim,
        "n_params": sum(p.numel() for p in model.parameters()),
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "training_time_sec": round(elapsed, 2),
        "val_auc_pr": val_metrics["auc_pr"],
        "val_auc_roc": val_metrics["auc_roc"],
        "threshold": best_thresh,
        **{m: test_metrics[m] for m in METRICS},
        "loss": test_metrics["loss"],
        "pred_path": pred_out_path,
    }
    save_atomic_json(res_dict, Path(metrics_out_path))
    return res_dict


def _aggregate_seed_rows(
    df_all: pd.DataFrame, variant_meta: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variant, sub in df_all.groupby("variant", sort=False):
        meta = variant_meta[str(variant)]
        row: dict[str, Any] = {
            "variant": variant,
            "group": meta["group"],
            "description": meta["description"],
            "n_seeds": len(sub),
            "n_train_graphs": int(sub["n_train_graphs"].iloc[0]),
            "n_val_graphs": int(sub["n_val_graphs"].iloc[0]),
            "n_test_graphs": int(sub["n_test_graphs"].iloc[0]),
            "edge_in_dim": int(sub["edge_in_dim"].iloc[0]),
            "n_params": int(sub["n_params"].iloc[0]),
            "val_auc_pr_mean": round(float(sub["val_auc_pr"].mean()), 4),
            "val_auc_pr_std": round(
                float(sub["val_auc_pr"].std(ddof=1)) if len(sub) > 1 else 0.0, 4
            ),
        }
        for m in METRICS:
            row[f"{m}_mean"] = round(float(sub[m].mean()), 4)
            row[f"{m}_std"] = round(float(sub[m].std(ddof=1)) if len(sub) > 1 else 0.0, 4)
        row["best_epoch_mean"] = round(float(sub["best_epoch"].mean()), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--model-config", default="configs/model/mpnn.yaml")
    ap.add_argument("--gat-config", default="configs/model/gatv2.yaml")
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--split-config", default="configs/split.yaml")
    ap.add_argument("--variants", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--lr-patience", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    data_cfg = load_yaml(args.config)
    mpnn_cfg = load_yaml(args.model_config)
    gat_cfg = load_yaml(args.gat_config)
    train_cfg = load_yaml(args.train_config)
    split_cfg = load_yaml(args.split_config)

    if args.lr_patience is not None:
        train_cfg.setdefault("scheduler", {})["patience"] = int(args.lr_patience)

    epochs = int(args.epochs or train_cfg.get("epochs", 200))
    patience = int(args.patience or (train_cfg.get("early_stopping") or {}).get("patience", 20))
    batch_size = int(args.batch_size or train_cfg.get("batch_size", 64))
    seeds = args.seeds or [int(s) for s in train_cfg["seeds"][: int(train_cfg.get("n_runs", 5))]]

    run_name = data_cfg.get("run_name", "official")
    processed_dir = get_processed_dir(data_cfg)
    interim_dir = get_interim_dir(data_cfg)
    tables_dir = get_tables_dir(data_cfg)
    metadata_dir = get_metadata_dir(data_cfg)
    split_dir = get_split_dir(split_cfg, run_name)

    selected_variants = ALL_VARIANTS if "all" in args.variants else list(args.variants)
    unknown = [v for v in selected_variants if v not in ALL_VARIANTS]
    if unknown:
        raise ValueError(f"Biến thể không hợp lệ: {unknown}. Hỗ trợ: {ALL_VARIANTS}")

    logger.info("Đọc đồ thị từ %s ...", processed_dir)
    raw_graphs, _, _ = load_graphs(processed_dir)
    splits = load_match_splits(split_dir)

    variant_meta: dict[str, dict[str, Any]] = {}
    variant_graphs: dict[str, tuple[list[Any], dict[str, Any]]] = {}

    role_stats: dict[str, Any] = {}
    coal_stats: dict[str, Any] = {}

    if "mpnn_full" in selected_variants:
        variant_meta["mpnn_full"] = {
            "group": "structural",
            "description": "MPNN đầy đủ (keep_multi_edge, match-dominant roles, 12D edge_attr)",
        }
        variant_graphs["mpnn_full"] = (strip_for_training(raw_graphs), mpnn_cfg)

    if "gatv2_with_edge_attr" in selected_variants:
        gat_edge_cfg = {**gat_cfg, "name": "gatv2_edge_attr", "edge_dim": 12}
        variant_meta["gatv2_with_edge_attr"] = {
            "group": "structural",
            "description": "GATv2 + 12D edge_attr (cô lập kiến trúc GATv2 vs MPNN)",
        }
        variant_graphs["gatv2_with_edge_attr"] = (strip_for_training(raw_graphs), gat_edge_cfg)

    if "mpnn_coalesce_weighted" in selected_variants:
        coal_g = coalesce_weighted_graphs(raw_graphs, append_count_feature=True)
        e_before = sum(int(g.edge_index.size(1)) for g in raw_graphs)
        e_after = sum(int(g.edge_index.size(1)) for g in coal_g)
        coal_stats = {
            "edges_before_coalesce": e_before,
            "edges_after_coalesce": e_after,
            "reduction_pct": round(100.0 * (e_before - e_after) / max(1, e_before), 2),
        }
        logger.info(
            "Coalesce weighted: %d -> %d cạnh (-%.2f%%)",
            e_before,
            e_after,
            coal_stats["reduction_pct"],
        )
        variant_meta["mpnn_coalesce_weighted"] = {
            "group": "structural",
            "description": "MPNN gộp đa cạnh cùng (u,v) + trọng số bội số (13D edge_attr)",
        }
        variant_graphs["mpnn_coalesce_weighted"] = (coal_g, mpnn_cfg)

    if "mpnn_no_edge_attr" in selected_variants:
        variant_meta["mpnn_no_edge_attr"] = {
            "group": "structural",
            "description": "MPNN với edge_attr = 0 (cô lập đồ thị + vai trò/tọa độ nút)",
        }
        variant_graphs["mpnn_no_edge_attr"] = (zero_edge_attr(raw_graphs), mpnn_cfg)

    if "mpnn_shuffled_edges" in selected_variants:
        variant_meta["mpnn_shuffled_edges"] = {
            "group": "structural",
            "description": "MPNN xáo trộn ngẫu nhiên edge_index (giữ nguyên túi x & edge_attr)",
        }
        variant_graphs["mpnn_shuffled_edges"] = (shuffle_graph_edges(raw_graphs, seed=42), mpnn_cfg)

    if "mpnn_no_message_passing" in selected_variants:
        variant_meta["mpnn_no_message_passing"] = {
            "group": "structural",
            "description": "MPNN vô hiệu hóa truyền tin (cạnh rỗng [2,0] -> Node MLP + mean pool)",
        }
        variant_graphs["mpnn_no_message_passing"] = (disable_message_passing(raw_graphs), mpnn_cfg)

    if "starting_roles" in selected_variants:
        st_roles = load_player_starting_roles(interim_dir / "events.parquet")
        remapped, n_chg, n_tot = remap_starting_roles(raw_graphs, st_roles)
        role_stats = {
            "nodes_changed": n_chg,
            "nodes_total": n_tot,
            "pct_nodes_changed": round(100.0 * n_chg / max(1, n_tot), 4),
        }
        logger.info(
            "Starting roles: %d/%d nút đổi vai trò (%.2f%%)",
            n_chg,
            n_tot,
            role_stats["pct_nodes_changed"],
        )
        variant_meta["starting_roles"] = {
            "group": "sensitivity",
            "description": "Thay vai trò chủ đạo trận bằng vai trò xuất phát đầu trận",
        }
        variant_graphs["starting_roles"] = (remapped, mpnn_cfg)

    if "min_edges_ge_3" in selected_variants:
        sub_ge3 = strip_for_training(filter_graphs_by_min_edges(raw_graphs, 3))
        variant_meta["min_edges_ge_3"] = {
            "group": "sensitivity",
            "description": "Lọc possession có ít nhất 3 đường chuyền trước cú sút",
        }
        variant_graphs["min_edges_ge_3"] = (sub_ge3, mpnn_cfg)

    if "min_edges_ge_4" in selected_variants:
        sub_ge4 = strip_for_training(filter_graphs_by_min_edges(raw_graphs, 4))
        variant_meta["min_edges_ge_4"] = {
            "group": "sensitivity",
            "description": "Lọc possession có ít nhất 4 đường chuyền (ngưỡng XAI Gate D17)",
        }
        variant_graphs["min_edges_ge_4"] = (sub_ge4, mpnn_cfg)

    if "open_play_only" in selected_variants:
        sub_op = strip_for_training(filter_graphs_by_play_pattern(raw_graphs, ("Regular Play",)))
        variant_meta["open_play_only"] = {
            "group": "sensitivity",
            "description": "Chỉ giữ bóng sống Regular Play (loại tình huống cố định)",
        }
        variant_graphs["open_play_only"] = (sub_op, mpnn_cfg)

    play_patterns_by_key: dict[tuple[int, int], str | None] = {
        (int(g.match_id), int(g.possession_id)): getattr(g, "play_pattern", None)
        for g in raw_graphs
    }
    edges_by_key: dict[tuple[int, int], int] = {
        (int(g.match_id), int(g.possession_id)): int(g.edge_index.size(1)) for g in raw_graphs
    }
    del raw_graphs  # Giải phóng bộ nhớ bản gốc sau khi đã tạo xong từng pack biến thể
    gc.collect()

    pred_dir = Path("experiments") / run_name / "graph_ablation"
    pred_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        jobs: list[dict[str, Any]] = []
        n_workers = max(1, min(int(args.workers), len(selected_variants) * len(seeds)))
        threads_per_worker = 1 if n_workers > 1 else min(4, os.cpu_count() or 4)

        for variant in selected_variants:
            needs_variant = bool(args.overwrite) or any(
                not (
                    (pred_dir / variant / f"seed_{seed}_test_predictions.parquet").exists()
                    and (pred_dir / variant / f"seed_{seed}_metrics.json").exists()
                )
                for seed in seeds
            )
            pack_file = tmp_path / f"{variant}.pt"
            if needs_variant:
                v_graphs, v_cfg = variant_graphs[variant]
                pack = _pack_dataset(v_graphs, splits)
                torch.save(pack, pack_file)
            else:
                _, v_cfg = variant_graphs[variant]
            for seed in seeds:
                jobs.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "model_cfg": v_cfg,
                        "train_cfg": train_cfg,
                        "pack_path": str(pack_file),
                        "pred_out_path": str(
                            pred_dir / variant / f"seed_{seed}_test_predictions.parquet"
                        ),
                        "metrics_out_path": str(pred_dir / variant / f"seed_{seed}_metrics.json"),
                        "overwrite": bool(args.overwrite),
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "patience": patience,
                        "device": args.device,
                        "threads_per_worker": threads_per_worker,
                        "log_every": 10,
                    }
                )
        del variant_graphs  # Giải phóng RAM trước khi spawn workers
        gc.collect()

        missing_jobs = sum(
            bool(args.overwrite)
            or not (Path(j["metrics_out_path"]).exists() and Path(j["pred_out_path"]).exists())
            for j in jobs
        )
        run_workers = n_workers if missing_jobs > 0 else 1

        logger.info(
            "Chạy %d tác vụ (%d cần train, %d biến thể x %d seeds) với workers=%d...",
            len(jobs),
            missing_jobs,
            len(selected_variants),
            len(seeds),
            run_workers,
        )

        results: list[dict[str, Any]] = []
        if run_workers == 1:
            for job in jobs:
                res = _run_worker_job(job)
                results.append(res)
                logger.info(
                    "[%s | seed=%d] best_ep=%d/%d | Val PR=%.4f | Test PR=%.4f ROC=%.4f (%.1fs)",
                    res["variant"],
                    res["seed"],
                    res["best_epoch"],
                    res["epochs_run"],
                    res["val_auc_pr"],
                    res["auc_pr"],
                    res["auc_roc"],
                    res["training_time_sec"],
                )
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                fut_map = {ex.submit(_run_worker_job, job): job for job in jobs}
                for fut in as_completed(fut_map):
                    res = fut.result()
                    results.append(res)
                    logger.info(
                        "[%s | seed=%d] best_ep=%d/%d | Val PR=%.4f | Test PR=%.4f ROC=%.4f (%.1fs)",
                        res["variant"],
                        res["seed"],
                        res["best_epoch"],
                        res["epochs_run"],
                        res["val_auc_pr"],
                        res["auc_pr"],
                        res["auc_roc"],
                        res["training_time_sec"],
                    )

    # Sắp xếp kết quả theo thứ tự variants và seeds ban đầu
    var_order = {v: i for i, v in enumerate(selected_variants)}
    seed_order = {s: i for i, s in enumerate(seeds)}
    results.sort(key=lambda r: (var_order[r["variant"]], seed_order[int(r["seed"])]))

    df_all = pd.DataFrame(results)
    df_struct_all = df_all[df_all["variant"].isin(STRUCTURAL_VARIANTS)].copy()
    df_sens_all = df_all[df_all["variant"].isin(["mpnn_full", *SENSITIVITY_VARIANTS])].copy()

    # Tách sensitivity riêng (nếu có mpnn_full thì đưa thêm dòng match_dominant_roles tham chiếu vào sensitivity)
    if not df_struct_all.empty:
        struct_agg = _aggregate_seed_rows(df_struct_all, variant_meta)
        save_atomic_csv(
            df_struct_all.drop(columns=["pred_path"]), tables_dir / "graph_ablation_all_seeds.csv"
        )
        save_atomic_csv(struct_agg, tables_dir / "graph_ablation_comparison.csv")
        print("\n=== GRAPH STRUCTURAL ABLATION (TEST MEAN ± STD) ===")
        print(
            struct_agg[
                [
                    "variant",
                    "n_test_graphs",
                    "auc_pr_mean",
                    "auc_pr_std",
                    "auc_roc_mean",
                    "brier_score_mean",
                ]
            ].to_string(index=False)
        )

    if not df_sens_all.empty:
        sens_meta = {**variant_meta}
        if "mpnn_full" in sens_meta:
            sens_meta["mpnn_full"] = {
                "group": "sensitivity",
                "description": "Tham chiếu chính thức (match-dominant role, >=2 edges, all patterns)",
            }
        sens_agg = _aggregate_seed_rows(df_sens_all, sens_meta)
        # Bổ sung lát cắt in-domain từ mpnn_full (không retrain) cho >=3, >=4 và Open-Play
        if "mpnn_full" in variant_meta:
            mpnn_seed_files = (
                df_all[df_all["variant"] == "mpnn_full"]
                .sort_values("seed")[["seed", "threshold", "pred_path"]]
                .to_dict("records")
            )
            slice_specs = [
                (
                    "mpnn_full_slice_ge3",
                    "Cắt test >= 3 cạnh trên MPNN chính thức (không retrain)",
                    lambda k: edges_by_key.get(k, 0) >= 3,
                ),
                (
                    "mpnn_full_slice_ge4",
                    "Cắt test >= 4 cạnh trên MPNN chính thức (không retrain)",
                    lambda k: edges_by_key.get(k, 0) >= 4,
                ),
                (
                    "mpnn_full_slice_open_play",
                    "Cắt test Regular Play trên MPNN chính thức (không retrain)",
                    lambda k: play_patterns_by_key.get(k) == "Regular Play",
                ),
            ]
            slice_rows: list[dict[str, Any]] = []
            for s_name, s_desc, s_pred in slice_specs:
                seed_metrics: list[dict[str, float]] = []
                n_sub_test = 0
                for rec in mpnn_seed_files:
                    pf = pd.read_parquet(rec["pred_path"])
                    mask = [
                        (s_pred((int(m), int(p))))
                        for m, p in zip(pf["match_id"], pf["possession_id"], strict=True)
                    ]
                    sub_pf = pf[mask]
                    n_sub_test = len(sub_pf)
                    if n_sub_test:
                        seed_metrics.append(
                            compute_binary_metrics(
                                sub_pf["y_true"].to_numpy(int),
                                sub_pf["y_prob"].to_numpy(float),
                                threshold=float(rec["threshold"]),
                            )
                        )
                if seed_metrics:
                    sm_df = pd.DataFrame(seed_metrics)
                    s_row: dict[str, Any] = {
                        "variant": s_name,
                        "group": "sensitivity_slice",
                        "description": s_desc,
                        "n_seeds": len(sm_df),
                        "n_train_graphs": int(
                            sens_agg.loc[sens_agg["variant"] == "mpnn_full", "n_train_graphs"].iloc[
                                0
                            ]
                        ),
                        "n_val_graphs": int(
                            sens_agg.loc[sens_agg["variant"] == "mpnn_full", "n_val_graphs"].iloc[0]
                        ),
                        "n_test_graphs": n_sub_test,
                        "edge_in_dim": 12,
                        "n_params": int(
                            sens_agg.loc[sens_agg["variant"] == "mpnn_full", "n_params"].iloc[0]
                        ),
                        "val_auc_pr_mean": None,
                        "val_auc_pr_std": None,
                    }
                    for m in METRICS:
                        s_row[f"{m}_mean"] = round(float(sm_df[m].mean()), 4)
                        s_row[f"{m}_std"] = round(
                            float(sm_df[m].std(ddof=1)) if len(sm_df) > 1 else 0.0, 4
                        )
                    s_row["best_epoch_mean"] = None
                    slice_rows.append(s_row)
            if slice_rows:
                sens_agg = pd.concat([sens_agg, pd.DataFrame(slice_rows)], ignore_index=True)
        save_atomic_csv(
            df_sens_all.drop(columns=["pred_path"]), tables_dir / "graph_sensitivity_all_seeds.csv"
        )
        save_atomic_csv(sens_agg, tables_dir / "graph_sensitivity_comparison.csv")
        print("\n=== GRAPH CONSTRUCTION SENSITIVITY (TEST MEAN ± STD) ===")
        print(
            sens_agg[
                [
                    "variant",
                    "n_test_graphs",
                    "auc_pr_mean",
                    "auc_pr_std",
                    "auc_roc_mean",
                    "brier_score_mean",
                ]
            ].to_string(index=False)
        )

    # Kiểm định paired cluster bootstrap theo 57 trận Test cho các biến thể dùng chung 6,646 đồ thị
    full_test_variants = [v for v in [*STRUCTURAL_VARIANTS, "starting_roles"] if v in variant_meta]
    sig_pairs_df = pd.DataFrame()
    if len(full_test_variants) >= 2:
        ref_v = full_test_variants[0]
        ref_seed_dfs = [
            pd.read_parquet(p)
            for p in df_all[df_all["variant"] == ref_v].sort_values("seed")["pred_path"].tolist()
        ]
        y_true = ref_seed_dfs[0]["y_true"].to_numpy(int)
        groups = ref_seed_dfs[0]["match_id"].to_numpy(int)
        model_probs: dict[str, list[np.ndarray]] = {}
        for v in full_test_variants:
            s_paths = df_all[df_all["variant"] == v].sort_values("seed")["pred_path"].tolist()
            model_probs[v] = [pd.read_parquet(p)["y_prob"].to_numpy(float) for p in s_paths]

        _, sig_pairs_df = compare_models(
            y_true=y_true,
            groups=groups,
            model_probs=model_probs,
            metrics=("auc_pr", "auc_roc", "brier_score"),
            n_boot=int(args.n_boot),
            seed=42,
        )
        save_atomic_csv(sig_pairs_df, tables_dir / "graph_ablation_significance.csv")
        print("\n=== PAIRED CLUSTER BOOTSTRAP (57 MATCHES, HOLM-ADJUSTED) ===")
        mpnn_rows = sig_pairs_df[
            (sig_pairs_df["metric"] == "auc_pr")
            & ((sig_pairs_df["model_a"] == "mpnn_full") | (sig_pairs_df["model_b"] == "mpnn_full"))
        ]
        if not mpnn_rows.empty:
            print(mpnn_rows.to_string(index=False))

    # Kiểm định 95% CI & significance cho các biến thể Graph Sensitivity (kèm matched subsets)
    if not df_sens_all.empty and "mpnn_full" in variant_meta:
        sens_ci_frames: list[pd.DataFrame] = []
        sens_pair_rows: list[dict[str, Any]] = []

        def _load_variant_preds(
            var_name: str, key_filter=None
        ) -> tuple[pd.DataFrame, list[np.ndarray], list[float]]:
            sub_rows = df_all[df_all["variant"] == var_name].sort_values("seed")
            dfs = [pd.read_parquet(p) for p in sub_rows["pred_path"].tolist()]
            ths = [float(t) for t in sub_rows["threshold"].tolist()]
            if key_filter is not None:
                dfs = [
                    d[
                        [
                            key_filter((int(m), int(p)))
                            for m, p in zip(d["match_id"], d["possession_id"], strict=True)
                        ]
                    ].reset_index(drop=True)
                    for d in dfs
                ]
            ref = dfs[0][["match_id", "possession_id", "y_true"]].reset_index(drop=True)
            probs = [align_predictions(ref, d, "y_prob") for d in dfs]
            return ref, probs, ths

        slice_preds_map = {
            "mpnn_full_slice_ge3": lambda k: edges_by_key.get(k, 0) >= 3,
            "mpnn_full_slice_ge4": lambda k: edges_by_key.get(k, 0) >= 4,
            "mpnn_full_slice_open_play": lambda k: play_patterns_by_key.get(k) == "Regular Play",
        }
        sens_bundles: dict[str, tuple[pd.DataFrame, list[np.ndarray], list[float]]] = {}
        for v_name in sens_agg["variant"].tolist():
            if v_name in slice_preds_map:
                sens_bundles[v_name] = _load_variant_preds("mpnn_full", slice_preds_map[v_name])
            elif v_name in df_all["variant"].values:
                sens_bundles[v_name] = _load_variant_preds(v_name)

        for v_name, (v_ref, v_probs, v_ths) in sens_bundles.items():
            ci_c, _ = compare_models(
                v_ref["y_true"].to_numpy(int),
                v_ref["match_id"].to_numpy(),
                {v_name: v_probs},
                metrics=("auc_pr", "auc_roc", "brier_score"),
                n_boot=int(args.n_boot),
                seed=42,
            )
            ci_t, _ = compare_models_thresholded(
                v_ref["y_true"].to_numpy(int),
                v_ref["match_id"].to_numpy(),
                {v_name: v_probs},
                {v_name: v_ths},
                metrics=("accuracy", "f1"),
                n_boot=int(args.n_boot),
                seed=42,
            )
            sens_ci_frames.extend([ci_c, ci_t])

        # (A) Đối chiếu paired trên CÙNG tập possession
        matched_pairs = [
            ("starting_roles", "mpnn_full", "matched_all_6646"),
            ("min_edges_ge_3", "mpnn_full_slice_ge3", "matched_subset"),
            ("min_edges_ge_4", "mpnn_full_slice_ge4", "matched_subset"),
            ("open_play_only", "mpnn_full_slice_open_play", "matched_subset"),
        ]
        for va, vb, scope_tag in matched_pairs:
            if va not in sens_bundles or vb not in sens_bundles:
                continue
            ref_a, probs_a, _ = sens_bundles[va]
            ref_b, probs_b, _ = sens_bundles[vb]
            common = ref_a[["match_id", "possession_id", "y_true"]].merge(
                ref_b[["match_id", "possession_id"]], on=["match_id", "possession_id"], how="inner"
            )
            idx_a = (
                ref_a.reset_index()
                .merge(common[["match_id", "possession_id"]], on=["match_id", "possession_id"])[
                    "index"
                ]
                .to_numpy()
            )
            idx_b = (
                ref_b.reset_index()
                .merge(common[["match_id", "possession_id"]], on=["match_id", "possession_id"])[
                    "index"
                ]
                .to_numpy()
            )
            _, p_df = compare_models(
                common["y_true"].to_numpy(int),
                common["match_id"].to_numpy(),
                {va: [p[idx_a] for p in probs_a], vb: [p[idx_b] for p in probs_b]},
                metrics=("auc_pr", "auc_roc", "brier_score"),
                n_boot=int(args.n_boot),
                seed=42,
            )
            p_df["contrast_scope"] = scope_tag
            sens_pair_rows.extend(p_df.to_dict("records"))

        # (B) Đối chiếu theo cùng 57 trận Test: biến thể lọc tập vs mpnn_full trên 6,646 đồ thị
        if "mpnn_full" in sens_bundles:
            ref_full, probs_full, _ = sens_bundles["mpnn_full"]
            y_full = ref_full["y_true"].to_numpy(int)
            g_full = ref_full["match_id"].to_numpy(int)
            uniq_matches = np.sort(ref_full["match_id"].unique())
            rng_m = np.random.default_rng(42)
            picked_mids = [
                rng_m.choice(uniq_matches, size=len(uniq_matches), replace=True)
                for _ in range(int(args.n_boot))
            ]
            # Chuyển danh sách match thành hàng theo từng biến thể rồi ghép đối sánh theo từng cặp trận giống nhau
            full_rows_by_m = {m: np.flatnonzero(g_full == m) for m in uniq_matches}
            full_samples = [np.concatenate([full_rows_by_m[m] for m in pk]) for pk in picked_mids]
            raw_domain_rows = []
            for vf in ("min_edges_ge_3", "min_edges_ge_4", "open_play_only"):
                if vf not in sens_bundles:
                    continue
                ref_f, probs_f, _ = sens_bundles[vf]
                y_f = ref_f["y_true"].to_numpy(int)
                g_f = ref_f["match_id"].to_numpy(int)
                f_rows_by_m = {m: np.flatnonzero(g_f == m) for m in uniq_matches}
                f_samples = [
                    np.concatenate([f_rows_by_m[m] for m in pk if len(f_rows_by_m[m]) > 0])
                    for pk in picked_mids
                ]
                for metric in ("auc_pr", "auc_roc", "brier_score"):
                    pt_diff = point_metric(y_f, probs_f, metric) - point_metric(
                        y_full, probs_full, metric
                    )
                    bt_f = bootstrap_metric_matrix(y_f, probs_f, f_samples, metric)
                    bt_full = bootstrap_metric_matrix(y_full, probs_full, full_samples, metric)
                    diffs = bt_f - bt_full
                    raw_domain_rows.append(
                        {
                            "contrast_scope": "same_57_matches_vs_full_test",
                            "metric": metric,
                            "model_a": vf,
                            "model_b": "mpnn_full",
                            "diff_a_minus_b": round(pt_diff, 4),
                            "ci95_low": round(float(np.nanpercentile(diffs, 2.5)), 4),
                            "ci95_high": round(float(np.nanpercentile(diffs, 97.5)), 4),
                            "p_value": two_sided_bootstrap_p(diffs),
                            "_diff": pt_diff,
                        }
                    )
            if raw_domain_rows:
                sens_pair_rows.extend(
                    _finalize_pairwise_holm(
                        raw_domain_rows, group_cols=("contrast_scope",), alpha=0.05
                    )
                )

        if sens_ci_frames:
            save_atomic_csv(
                pd.concat(sens_ci_frames, ignore_index=True),
                tables_dir / "graph_sensitivity_ci.csv",
            )
        if sens_pair_rows:
            sens_sig_df = pd.DataFrame(sens_pair_rows)
            # Re-adjust Holm cleanly per (contrast_scope, metric) across matched sensitivity pairs
            re_sens = []
            for row in sens_sig_df.to_dict("records"):
                row["_diff"] = float(row["diff_a_minus_b"])
                re_sens.append(row)
            sens_sig_df = pd.DataFrame(
                _finalize_pairwise_holm(re_sens, group_cols=("contrast_scope",), alpha=0.05)
            )
            save_atomic_csv(sens_sig_df, tables_dir / "graph_sensitivity_significance.csv")

    manifest = {
        "generated_by": "scripts/06e_graph_ablation.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "seeds": seeds,
        "training_params": {
            "epochs_cap": epochs,
            "early_stopping_patience": patience,
            "lr_scheduler_patience": (train_cfg.get("scheduler") or {}).get("patience"),
            "batch_size": batch_size,
            "optimizer": train_cfg.get("optimizer"),
            "loss": train_cfg.get("loss"),
        },
        "coalesce_stats": coal_stats,
        "starting_roles_stats": role_stats,
        "n_boot": int(args.n_boot),
        "variants_run": selected_variants,
        "git": get_git_info(),
    }
    save_atomic_json(manifest, metadata_dir / "graph_ablation_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
