"""Giải thích Out-of-Fold bằng mô hình Cross-Fitting hoặc Mô hình Set A -> Set B (Phase 0 & Phase 3).

Tham chiếu:
- docs/decisions/0006-giao-thuc-xai.md (Quyết định D8, D11)
- docs/research/Ke_hoach_hoan_thien_paper_XAI_Football.md (Phase 0)
- data/splits/set_a_crossfit_5fold.json
- data/splits/hybrid_AB_split.json

Quy tắc bảo vệ chống rò rỉ dữ liệu:
1. Chế độ Cross-Fitting nội bộ (Set A 5-fold):
   Với mỗi fold k in 1..5:
   - Nạp mô hình fold_{k}/best_model.pt (huấn luyện chỉ trên train_matches của fold k).
   - Nếu dùng PGExplainer, huấn luyện explainer chỉ trên mẫu phân tầng từ train_matches của fold k (D8: train_samples=500).
   - Chỉ giải thích trên test_matches của fold k (rời nhau hoàn toàn với train_matches).
2. Chế độ Set A -> Set B (đánh giá độc lập):
   - Nạp mô hình full_set_a/best_model.pt (huấn luyện chỉ trên Set A).
   - Nếu dùng PGExplainer, huấn luyện explainer chỉ trên mẫu phân tầng từ Set A.
   - Giải thích trên các trận thuộc Set B (Set B hoàn toàn không tham gia huấn luyện GNN hay XAI).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xai_football.graphs.dataset import load_graphs
from xai_football.modeling.gnn import build_gnn_model
from xai_football.utils.io import load_yaml
from xai_football.utils.logging import get_logger
from xai_football.utils.paths import get_processed_dir
from xai_football.utils.provenance import compute_file_sha256, get_git_info
from xai_football.utils.seed import seed_everything
from xai_football.xai.explainers import FootballPGExplainer, build_explainer
from xai_football.xai.sampling import stratified_sample
from xai_football.xai.subgraph import aggregate_player_importance, map_explanation_to_passes

logger = get_logger("crossfit_explain")


def _explain_chunk_worker(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[pd.DataFrame], list[pd.DataFrame]]:
    """Worker song song để chạy giải thích một phần danh sách đồ thị trên CPU."""
    torch.set_num_threads(1)
    model_cfg = payload["model_cfg"]
    xai_cfg = payload["xai_cfg"]
    explainer_name = payload["explainer_name"]
    state_dict = payload["state_dict"]
    node_in_dim = payload["node_in_dim"]
    edge_in_dim = payload["edge_in_dim"]
    fold_name = payload["fold_name"]
    seed = int(payload["seed"])
    items = payload["items"]  # list of (global_idx, graph)

    model = build_gnn_model(model_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
    model.load_state_dict(state_dict)
    model.to(torch.device("cpu"))
    model.eval()

    xai_cfg_local = json.loads(json.dumps(xai_cfg))
    xai_cfg_local.setdefault("sampling", {})["seed"] = seed
    explainer = build_explainer(explainer_name, model=model, xai_cfg=xai_cfg_local, device="cpu")

    exp_rows: list[dict[str, Any]] = []
    pass_rows: list[pd.DataFrame] = []
    player_rows: list[pd.DataFrame] = []

    for global_idx, g in items:
        mid = int(getattr(g, "match_id", 0))
        pid = int(getattr(g, "possession_id", 0))
        # Seed tất định theo từng đồ thị để kết quả bất biến với số worker
        per_graph_seed = (seed * 1000003 + mid * 1009 + pid * 37 + global_idx) & 0x7FFFFFFF
        seed_everything(per_graph_seed)

        exp_res = explainer.explain_graph(g, graph_index=global_idx, target_class=1)
        row_dict = exp_res.to_dict()
        row_dict["fold"] = fold_name
        exp_rows.append(row_dict)

        pass_df = map_explanation_to_passes(g, exp_res)
        if not pass_df.empty:
            pass_df["fold"] = fold_name
            pass_rows.append(pass_df)

        player_df = aggregate_player_importance(g, exp_res)
        if not player_df.empty:
            player_df["fold"] = fold_name
            player_rows.append(player_df)

    return exp_rows, pass_rows, player_rows


def _select_fold_graphs(
    graphs: list[Any],
    target_mids: set[int],
    min_edges: int,
    max_graphs_per_match: int,
) -> tuple[list[Any], int]:
    """Lọc đồ thị hợp lệ theo danh sách match_id theo thứ tự tất định."""
    match_graphs: dict[int, list[Any]] = defaultdict(list)
    for g in graphs:
        mid = int(getattr(g, "match_id", 0))
        if mid in target_mids and g.edge_index is not None and g.edge_index.shape[1] >= min_edges:
            match_graphs[mid].append(g)

    ordered_graphs: list[Any] = []
    for mid in sorted(match_graphs.keys()):
        m_list = sorted(match_graphs[mid], key=lambda item: int(getattr(item, "possession_id", 0)))
        ordered_graphs.extend(m_list[:max_graphs_per_match])
    return ordered_graphs, len(match_graphs)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--xai-config", default="configs/xai.yaml")
    parser.add_argument("--split-file", default="data/splits/set_a_crossfit_5fold.json")
    parser.add_argument(
        "--explainer",
        default="pg_explainer",
        help="Explainer sử dụng (pg_explainer, gnn_explainer, edge_gradient, progressive_pass, last_edge, random)",
    )
    parser.add_argument("--max-graphs-per-match", type=int, default=30)
    parser.add_argument("--min-edges", type=int, default=4)
    parser.add_argument(
        "--model-dir", default="models/crossfit_set_a", help="Thư mục chứa checkpoints của các fold"
    )
    parser.add_argument(
        "--fold-name",
        default=None,
        help="Tên checkpoint đơn (vd: full_set_a) khi chạy chế độ Set A -> Set B",
    )
    parser.add_argument(
        "--full-train-key",
        default="set_a",
        help="Key chứa tập trận train trong --split-file khi dùng --fold-name",
    )
    parser.add_argument(
        "--target-matches-file",
        default=None,
        help="Tệp split JSON chứa các trận đấu đích cần giải thích (vd: Set B)",
    )
    parser.add_argument(
        "--target-split-key",
        default=None,
        help="Key trong tệp split JSON chứa danh sách trận (vd: set_b)",
    )
    parser.add_argument("--output-dir", default="results/xai/paper_clean/default")
    parser.add_argument(
        "--output-player-file",
        default="player_importance_oof.parquet",
        help="Tên tệp parquet điểm cầu thủ đầu ra",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Số tiến trình song song CPU cho GNNExplainer/Baselines",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    seed_everything(args.seed)

    split_path = Path(args.split_file)
    if not split_path.exists():
        logger.error("Không tìm thấy file split %s", split_path)
        return 1

    with open(split_path, encoding="utf-8") as f:
        split_meta = json.load(f)

    override_test_mids: set[int] | None = None
    if args.target_matches_file:
        t_path = Path(args.target_matches_file)
        if not t_path.exists():
            logger.error("Không tìm thấy target-matches-file %s", t_path)
            return 1
        with open(t_path, encoding="utf-8") as f:
            t_data = json.load(f)
        key = args.target_split_key or "matches"
        if key in t_data and isinstance(t_data[key], dict) and "matches" in t_data[key]:
            override_test_mids = {int(m) for m in t_data[key]["matches"]}
        elif key in t_data and isinstance(t_data[key], list):
            override_test_mids = {int(m) for m in t_data[key]}
        logger.info(
            "Đã tải %d trận đấu đích từ %s (key=%s)",
            len(override_test_mids) if override_test_mids else 0,
            t_path,
            key,
        )

    data_cfg = load_yaml(args.config)
    xai_cfg = load_yaml(args.xai_config)
    xai_cfg.setdefault("sampling", {})["seed"] = args.seed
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

    sample_g = graphs[0]
    node_in_dim = sample_g.x.shape[1]
    edge_in_dim = (
        sample_g.edge_attr.shape[1]
        if hasattr(sample_g, "edge_attr") and sample_g.edge_attr is not None
        else 12
    )

    # Xây dựng danh sách tác vụ chạy theo fold hoặc chạy 1 mô hình full_set_a -> set_b
    execution_jobs: list[tuple[str, dict[str, Any]]] = []
    if args.fold_name:
        if "folds" in split_meta and args.fold_name in split_meta["folds"]:
            f_data = split_meta["folds"][args.fold_name]
            tr_mids = [int(m) for m in f_data["train_matches"]]
            te_mids = (
                sorted(override_test_mids)
                if override_test_mids is not None
                else [int(m) for m in f_data["test_matches"]]
            )
        else:
            tr_raw = (
                split_meta[args.full_train_key]["matches"]
                if isinstance(split_meta[args.full_train_key], dict)
                else split_meta[args.full_train_key]
            )
            tr_mids = [int(m) for m in tr_raw]
            if override_test_mids is not None:
                te_mids = sorted(override_test_mids)
            else:
                tgt_k = args.target_split_key or "set_b"
                te_raw = (
                    split_meta[tgt_k]["matches"]
                    if isinstance(split_meta[tgt_k], dict)
                    else split_meta[tgt_k]
                )
                te_mids = [int(m) for m in te_raw]
        execution_jobs.append((args.fold_name, {"train_matches": tr_mids, "test_matches": te_mids}))
    else:
        folds = split_meta["folds"]
        for f_name, f_data in folds.items():
            tr_mids = [int(m) for m in f_data["train_matches"]]
            te_mids = (
                sorted(override_test_mids)
                if override_test_mids is not None
                else [int(m) for m in f_data["test_matches"]]
            )
            execution_jobs.append((f_name, {"train_matches": tr_mids, "test_matches": te_mids}))

    for job_name, job_mids in execution_jobs:
        overlap = set(job_mids["train_matches"]) & set(job_mids["test_matches"])
        if overlap:
            raise ValueError(
                f"Phát hiện rò rỉ dữ liệu ở job '{job_name}': {len(overlap)} trận trùng giữa train và target!"
            )
            if override_test_mids is not None:
                break

    all_exp_rows: list[dict[str, Any]] = []
    all_pass_rows: list[pd.DataFrame] = []
    all_player_rows: list[pd.DataFrame] = []
    fold_manifests: dict[str, Any] = {}

    pg_train_samples = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )

    for fold_idx, (fold_name, fold_data) in enumerate(execution_jobs):
        ckpt_path = Path(args.model_dir) / fold_name / "best_model.pt"
        if not ckpt_path.exists():
            logger.error(
                "Không tìm thấy checkpoint %s. Hãy chạy scripts/06d_crossfit_train.py trước.",
                ckpt_path,
            )
            return 1

        train_mids = {int(m) for m in fold_data["train_matches"]}
        test_mids = {int(m) for m in fold_data["test_matches"]}
        assert train_mids.isdisjoint(
            test_mids
        ), f"VI PHẠM CHỐNG RÒ RỈ: train_matches giao nhau với test_matches tại {fold_name}!"

        ckpt_sha = compute_file_sha256(ckpt_path)
        logger.info(
            "\n========== GIẢI THÍCH OOF (%s) VỚI %s (SHA: %s) ==========",
            args.explainer.upper(),
            fold_name.upper(),
            ckpt_sha[:8],
        )

        model = build_gnn_model(model_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
        checkpoint = torch.load(ckpt_path, map_location=device)
        state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        fold_graphs, n_matches_explained = _select_fold_graphs(
            graphs,
            target_mids=test_mids,
            min_edges=args.min_edges,
            max_graphs_per_match=args.max_graphs_per_match,
        )
        logger.info(
            "[%s] Số đồ thị đích thỏa điều kiện (>=%d cạnh, max %d/trận): %d đồ thị trên %d trận",
            fold_name,
            args.min_edges,
            args.max_graphs_per_match,
            len(fold_graphs),
            n_matches_explained,
        )

        explainer_name_norm = args.explainer.strip().lower()
        pg_train_time = 0.0
        n_pg_train = 0

        t_inf_start = time.perf_counter()
        if explainer_name_norm in ("pg_explainer", "pgexplainer"):
            seed_everything(args.seed + fold_idx)
            explainer = build_explainer(args.explainer, model=model, xai_cfg=xai_cfg, device=device)
            assert isinstance(explainer, FootballPGExplainer)
            train_pool = [
                g
                for g in graphs
                if int(getattr(g, "match_id", 0)) in train_mids
                and g.edge_index is not None
                and g.edge_index.shape[1] >= args.min_edges
            ]
            train_sub = stratified_sample(
                train_pool,
                n_pos=pg_train_samples // 2,
                n_neg=pg_train_samples - (pg_train_samples // 2),
                seed=args.seed + fold_idx,
                min_edges=args.min_edges,
            )
            n_pg_train = len(train_sub)
            t_tr0 = time.perf_counter()
            explainer.train_on_graphs(train_sub, max_graphs=pg_train_samples)
            pg_train_time = time.perf_counter() - t_tr0

            t_inf_start = time.perf_counter()
            for idx, g in enumerate(fold_graphs):
                exp_res = explainer.explain_graph(g, graph_index=idx, target_class=1)
                row_dict = exp_res.to_dict()
                row_dict["fold"] = fold_name
                all_exp_rows.append(row_dict)

                pass_df = map_explanation_to_passes(g, exp_res)
                if not pass_df.empty:
                    pass_df["fold"] = fold_name
                    all_pass_rows.append(pass_df)

                player_df = aggregate_player_importance(g, exp_res)
                if not player_df.empty:
                    player_df["fold"] = fold_name
                    all_player_rows.append(player_df)
        elif args.workers > 1 and str(device) == "cpu":
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            indexed = list(enumerate(fold_graphs))
            n_w = min(args.workers, max(1, len(indexed)))
            chunks = [indexed[i::n_w] for i in range(n_w)]
            payloads = [
                {
                    "model_cfg": model_cfg,
                    "xai_cfg": xai_cfg,
                    "explainer_name": args.explainer,
                    "state_dict": cpu_state,
                    "node_in_dim": node_in_dim,
                    "edge_in_dim": edge_in_dim,
                    "fold_name": fold_name,
                    "seed": args.seed + fold_idx,
                    "items": chunk,
                }
                for chunk in chunks
                if chunk
            ]
            logger.info(
                "[%s] Chạy song song %d CPU workers cho %d đồ thị...",
                fold_name,
                len(payloads),
                len(fold_graphs),
            )
            with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
                for exp_rows_c, pass_rows_c, player_rows_c in ex.map(
                    _explain_chunk_worker, payloads
                ):
                    all_exp_rows.extend(exp_rows_c)
                    all_pass_rows.extend(pass_rows_c)
                    all_player_rows.extend(player_rows_c)
        else:
            explainer = build_explainer(args.explainer, model=model, xai_cfg=xai_cfg, device=device)
            for idx, g in enumerate(fold_graphs):
                mid = int(getattr(g, "match_id", 0))
                pid = int(getattr(g, "possession_id", 0))
                per_graph_seed = (args.seed * 1000003 + mid * 1009 + pid * 37 + idx) & 0x7FFFFFFF
                seed_everything(per_graph_seed)

                exp_res = explainer.explain_graph(g, graph_index=idx, target_class=1)
                row_dict = exp_res.to_dict()
                row_dict["fold"] = fold_name
                all_exp_rows.append(row_dict)

                pass_df = map_explanation_to_passes(g, exp_res)
                if not pass_df.empty:
                    pass_df["fold"] = fold_name
                    all_pass_rows.append(pass_df)

                player_df = aggregate_player_importance(g, exp_res)
                if not player_df.empty:
                    player_df["fold"] = fold_name
                    all_player_rows.append(player_df)

                if (idx + 1) % 250 == 0 or idx == len(fold_graphs) - 1:
                    logger.info(
                        "[%s] Đã giải thích %d/%d đồ thị", fold_name, idx + 1, len(fold_graphs)
                    )

        inf_time = time.perf_counter() - t_inf_start
        fold_manifests[fold_name] = {
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "n_train_matches": len(train_mids),
            "n_explained_matches": n_matches_explained,
            "train_matches": sorted(train_mids),
            "explained_matches": sorted(test_mids),
            "match_overlap_count": len(train_mids.intersection(test_mids)),
            "n_graphs_explained": len(fold_graphs),
            "n_pg_train_graphs": n_pg_train,
            "pg_train_time_sec": round(pg_train_time, 3),
            "inference_time_sec": round(inf_time, 3),
        }
        logger.info(
            "[%s] Hoàn tất sau %.2fs (train=%.2fs, inf=%.2fs)",
            fold_name,
            pg_train_time + inf_time,
            pg_train_time,
            inf_time,
        )

    # Lưu kết quả tổng hợp Out-of-Fold
    if all_exp_rows:
        exp_df = pd.DataFrame(all_exp_rows)
        exp_df.to_parquet(out_dir / "explanations_oof.parquet", index=False)
        logger.info(
            "Đã lưu %d giải thích vào %s", len(exp_df), out_dir / "explanations_oof.parquet"
        )

    player_out_path = out_dir / args.output_player_file
    if all_player_rows:
        total_player_df = pd.concat(all_player_rows, ignore_index=True)
        total_player_df.to_parquet(player_out_path, index=False)
        logger.info("Đã lưu điểm cầu thủ vào %s (%d dòng)", player_out_path, len(total_player_df))

    if all_pass_rows:
        total_pass_df = pd.concat(all_pass_rows, ignore_index=True)
        total_pass_df.to_parquet(out_dir / "top_passes_oof.parquet", index=False)

    manifest = {
        "step": "Phase 0/3: Leak-Free Out-of-Fold XAI Extraction",
        "explainer": args.explainer,
        "seed": args.seed,
        "workers": args.workers,
        "max_graphs_per_match": args.max_graphs_per_match,
        "min_edges": args.min_edges,
        "pg_train_samples_target": pg_train_samples,
        "split_file": str(split_path),
        "split_file_sha256": compute_file_sha256(split_path),
        "target_matches_file": str(args.target_matches_file) if args.target_matches_file else None,
        "n_total_explanations": len(all_exp_rows),
        "player_file": str(player_out_path),
        "player_file_sha256": (
            compute_file_sha256(player_out_path) if player_out_path.exists() else ""
        ),
        "folds": fold_manifests,
        "git": get_git_info(),
    }
    with open(out_dir / "crossfit_explain_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Hoàn tất giải thích OOF! Toàn bộ kết quả lưu tại: %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
