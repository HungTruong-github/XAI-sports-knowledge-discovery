"""Huấn luyện mô hình theo giao thức Cross-Fitting 5-fold nội bộ Set A (RQ3 / Phase 0).

Tham chiếu:
- docs/decisions/0002-cong-thuc-hybrid-centrality.md (Quyết định D15)
- docs/decisions/0006-giao-thuc-xai.md (Quyết định D11)
- data/splits/set_a_crossfit_5fold.json
- data/splits/hybrid_AB_split.json
Cách dùng:
    python scripts/06d_crossfit_train.py --fold all --full-split-file data/splits/hybrid_AB_split.json --epochs 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_football.graphs.dataset import load_graphs
from xai_football.modeling.gnn import build_gnn_model
from xai_football.training.losses import build_loss_fn
from xai_football.training.optimizers import build_optimizer, build_scheduler
from xai_football.training.trainer import GNNTrainer
from xai_football.utils.io import load_yaml
from xai_football.utils.logging import get_logger
from xai_football.utils.paths import get_processed_dir
from xai_football.utils.provenance import compute_file_sha256, get_git_info
from xai_football.utils.seed import seed_everything

logger = get_logger("crossfit_train")


def _split_match_ids_for_early_stopping(
    train_match_ids: set[int], val_ratio: float = 0.15, seed: int = 42
) -> tuple[set[int], set[int]]:
    """Chia tập trận huấn luyện thành (actual_train_mids, val_mids) theo cấp trận đấu."""
    sorted_mids = sorted(train_match_ids)
    n_total = len(sorted_mids)
    if n_total < 4:
        return set(sorted_mids), set(sorted_mids)
    n_val = max(2, int(round(n_total * val_ratio)))
    n_val = min(n_val, n_total - 2)
    rng = np.random.default_rng(seed)
    val_indices = set(rng.choice(n_total, size=n_val, replace=False).tolist())
    val_mids = {sorted_mids[i] for i in val_indices}
    actual_train_mids = {sorted_mids[i] for i in range(n_total) if i not in val_indices}
    return actual_train_mids, val_mids


def train_single_fold(
    fold_name: str,
    fold_data: dict[str, Any],
    graphs: list[Any],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    out_dir: Path,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Huấn luyện mô hình trên tập train của một fold cụ thể (chia val nội bộ ở cấp trận)."""
    seed_everything(seed)
    train_mids = set(int(m) for m in fold_data["train_matches"])
    test_mids = set(int(m) for m in fold_data["test_matches"])
    assert train_mids.isdisjoint(test_mids), f"Rò rỉ trận đấu giữa train và test ở {fold_name}!"

    actual_train_mids, val_mids = _split_match_ids_for_early_stopping(
        train_mids, val_ratio=0.15, seed=seed
    )
    assert actual_train_mids.isdisjoint(test_mids) and val_mids.isdisjoint(test_mids)

    actual_train = [g for g in graphs if int(getattr(g, "match_id", 0)) in actual_train_mids]
    val_graphs = [g for g in graphs if int(getattr(g, "match_id", 0)) in val_mids]
    test_graphs = [g for g in graphs if int(getattr(g, "match_id", 0)) in test_mids]

    logger.info(
        "[%s] Phân chia cấp trận (Match-Disjoint): Train=%d trận (%d đồ thị), Val=%d trận (%d đồ thị), OOF Test=%d trận (%d đồ thị)",
        fold_name,
        len(actual_train_mids),
        len(actual_train),
        len(val_mids),
        len(val_graphs),
        len(test_mids),
        len(test_graphs),
    )

    sample_g = graphs[0]
    node_in_dim = sample_g.x.shape[1]
    edge_in_dim = (
        sample_g.edge_attr.shape[1]
        if hasattr(sample_g, "edge_attr") and sample_g.edge_attr is not None
        else 12
    )

    model = build_gnn_model(model_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
    model.to(device)

    train_loader = DataLoader(actual_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)

    fold_ckpt_dir = out_dir / fold_name
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # pos_weight
    train_labels = [int(g.y.item()) for g in actual_train if hasattr(g, "y")]
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    opt_cfg = train_cfg.get("optimizer", {})
    optimizer = build_optimizer(model, opt_cfg)
    loss_fn = build_loss_fn(train_cfg.get("loss"), pos_weight=pos_weight, device=device)
    sched_cfg = train_cfg.get("scheduler", {})
    scheduler = build_scheduler(optimizer, sched_cfg, epochs=epochs)
    es_cfg = train_cfg.get("early_stopping", {})

    trainer = GNNTrainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scheduler=scheduler,
        scheduler_monitor=str(sched_cfg.get("monitor", "val_auc_pr")),
        early_stopping_patience=int(es_cfg.get("patience", 15)),
        early_stopping_monitor="val_auc_pr",
        early_stopping_mode="max",
        threshold_strategy=str(train_cfg.get("threshold_strategy", "val_optimal")),
        device=device,
        output_dir=fold_ckpt_dir,
        seed=seed,
        model_name=f"mpnn_{fold_name}",
    )

    metrics = trainer.fit(epochs=epochs)

    ckpt_path = fold_ckpt_dir / "best_model.pt"
    ckpt_sha = compute_file_sha256(ckpt_path) if ckpt_path.exists() else ""

    return {
        "fold": fold_name,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "n_train_matches": len(actual_train_mids),
        "n_val_matches": len(val_mids),
        "n_test_matches": len(test_mids),
        "train_matches": sorted(actual_train_mids),
        "val_matches": sorted(val_mids),
        "test_matches": sorted(test_mids),
        "val_auc_pr": metrics.get("val_metrics", {}).get("auc_pr", 0.0),
        "test_auc_pr": metrics.get("test_metrics", {}).get("auc_pr", 0.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", default="all", help="Chỉ số fold (1..5), 'full_set', hoặc 'all'")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--split-file", default="data/splits/set_a_crossfit_5fold.json")
    parser.add_argument(
        "--full-split-file",
        default="data/splits/hybrid_AB_split.json",
        help="Tệp split JSON (vd: hybrid_AB_split.json) để huấn luyện thêm mô hình full_set_a",
    )
    parser.add_argument("--full-train-key", default="set_a")
    parser.add_argument("--full-eval-key", default="set_b")
    parser.add_argument(
        "--output-dir", default="models/crossfit_set_a", help="Thư mục lưu checkpoints và manifest"
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    split_path = Path(args.split_file)
    if not split_path.exists():
        logger.error("Không tìm thấy file split %s", split_path)
        return 1

    with open(split_path, encoding="utf-8") as f:
        crossfit_meta = json.load(f)

    data_cfg = load_yaml(args.config)
    train_cfg = load_yaml(args.train_config)
    model_cfg = (
        load_yaml(args.model_config) if args.model_config else load_yaml("configs/model/mpnn.yaml")
    )

    processed_dir = get_processed_dir(data_cfg)
    graphs, _, _ = load_graphs(processed_dir)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folds = crossfit_meta["folds"]
    if args.fold == "all":
        folds_to_run = list(folds.keys())
    elif args.fold == "full_set":
        folds_to_run = []
    else:
        folds_to_run = [f"fold_{args.fold}"]

    results = []
    for idx, f_name in enumerate(folds_to_run):
        if f_name not in folds:
            logger.error("Không tìm thấy fold %s trong cấu hình split", f_name)
            continue
        logger.info("\n========== BẮT ĐẦU HUẤN LUYỆN CROSSFIT %s ==========", f_name.upper())
        res = train_single_fold(
            fold_name=f_name,
            fold_data=folds[f_name],
            graphs=graphs,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            out_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed + idx,
        )
        results.append(res)

    if args.full_split_file:
        full_p = Path(args.full_split_file)
        if not full_p.exists():
            logger.error("Không tìm thấy full-split-file %s", full_p)
            return 1
        with open(full_p, encoding="utf-8") as f:
            full_meta = json.load(f)
        tr_matches = (
            full_meta[args.full_train_key]["matches"]
            if isinstance(full_meta[args.full_train_key], dict)
            else full_meta[args.full_train_key]
        )
        ev_matches = (
            full_meta[args.full_eval_key]["matches"]
            if isinstance(full_meta[args.full_eval_key], dict)
            else full_meta[args.full_eval_key]
        )
        logger.info(
            "\n========== HUẤN LUYỆN MÔ HÌNH FULL_%s (ĐỘC LẬP HOÀN TOÀN VỚI %s) ==========",
            args.full_train_key.upper(),
            args.full_eval_key.upper(),
        )
        res_full = train_single_fold(
            fold_name=f"full_{args.full_train_key}",
            fold_data={"train_matches": tr_matches, "test_matches": ev_matches},
            graphs=graphs,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            out_dir=out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
        )
        results.append(res_full)

    manifest = {
        "step": "Phase 0/3: Cross-fitting 5-fold training (Match-Disjoint)",
        "model_name": model_cfg.get("name", "mpnn"),
        "split_file": str(split_path),
        "split_file_sha256": compute_file_sha256(split_path),
        "full_split_file": str(args.full_split_file) if args.full_split_file else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "results": results,
        "git": get_git_info(),
    }
    with open(out_dir / "crossfit_train_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info(
        "Hoàn tất huấn luyện Cross-fitting! Manifest lưu tại %s",
        out_dir / "crossfit_train_manifest.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
