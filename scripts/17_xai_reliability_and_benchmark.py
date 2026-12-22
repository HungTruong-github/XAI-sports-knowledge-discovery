"""Phase 1 (RQ2): Độ tin cậy, Ổn định đa tầng, Benchmark Tài nguyên & Gate D17 Mở rộng.

Tích hợp 4 Module thực nghiệm:
    - Module A: Benchmark Thời gian (Train + Inference) & Peak RAM công bằng trên 500 đồ thị Test.
    - Module B: Kiểm định Determinism & Stability 4 tầng:
        * Tầng 1: Inference Determinism (5 lần lặp trên 100 đồ thị).
        * Tầng 2: Explainer Training-Seed Stability cho PGExplainer (5 seeds train trên 500 đồ thị).
        * Tầng 3: Cross-GNN Checkpoint Stability (5 seeds MPNN chính thức trên split 266/57/57).
        * Tầng 4: Player-Level Ranking Stability (5 seeds độc lập trên 190 trận Set B -> Spearman, Kendall, Top-K, RBO, ICC).
    - Module C: Kiểm chứng giả thuyết triệt tiêu nhiễu vi mô->vĩ mô (phân tầng n_poss) & Spatial Bias Audit.
    - Module D: Gate D17 Mở rộng (bổ sung ProgressivePass & EdgeGradient trên 1.222 đồ thị Test)
                + Adebayo Model Parameter Randomization Sanity Check (200 đồ thị Test).

Đầu ra chuẩn hóa tại results/paper/:
    - results/paper/xai_gate_d17_extended.csv
    - results/paper/xai_parameter_randomization.csv
    - results/paper/xai_benchmark_and_determinism.csv
    - results/paper/xai_tier1_3_stability_detail.csv
    - results/paper/player_level_ranking_stability.csv
    - results/paper/player_level_ranking_stability_pairs.csv
    - results/paper/micro_macro_stratification.csv
    - results/paper/xai_spatial_bias_audit.csv
    - results/paper/phase1_reliability_manifest.json
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import platform
import sys
import time
import tracemalloc
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from xai_football.centrality.calculator import (  # noqa: E402
    apply_xai_shrinkage,
    compute_hybrid_centrality,
    compute_match_traditional_centrality,
)
from xai_football.data.splits import load_match_splits  # noqa: E402
from xai_football.graphs.dataset import load_graphs  # noqa: E402
from xai_football.modeling.gnn import build_gnn_model  # noqa: E402
from xai_football.reference.expected_threat import ExpectedThreatModel  # noqa: E402
from xai_football.reference.player_stats import (  # noqa: E402
    compute_player_minutes,
    compute_player_reference_stats,
)
from xai_football.utils.io import load_yaml, save_atomic_csv, save_atomic_json  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402
from xai_football.utils.paths import get_processed_dir, get_split_dir  # noqa: E402
from xai_football.utils.provenance import compute_file_sha256, get_git_info  # noqa: E402
from xai_football.utils.seed import seed_everything  # noqa: E402
from xai_football.xai.explainers import (  # noqa: E402
    FootballPGExplainer,
    build_explainer,
)
from xai_football.xai.metrics import (  # noqa: E402
    compute_gate_d17_cluster_bootstrap,
    evaluate_explanation_quality,
    resolve_top_k,
)
from xai_football.xai.reliability import (  # noqa: E402
    compute_mask_pair_similarity,
    compute_player_ranking_stability,
    compute_spatial_bias_audit,
)
from xai_football.xai.sampling import stratified_sample  # noqa: E402
from xai_football.xai.subgraph import aggregate_player_importance  # noqa: E402

logger = get_logger("phase1_xai_reliability")

DEFAULT_SEEDS = [42, 123, 456, 789, 1024]


def _load_script_module(mod_name: str, rel_path: str):
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _hardware_snapshot() -> dict[str, Any]:
    mem_gb = round(psutil.virtual_memory().total / (1024.0**3), 2)
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": mem_gb,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_num_threads": int(torch.get_num_threads()),
    }


def _load_mpnn_from_checkpoint(
    ckpt_path: Path,
    model_cfg: dict[str, Any],
    node_in_dim: int,
    edge_in_dim: int,
    device: torch.device | str = "cpu",
) -> torch.nn.Module:
    model = build_gnn_model(model_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _randomize_model_parameters(model: torch.nn.Module, seed: int = 999) -> torch.nn.Module:
    """Khởi tạo ngẫu nhiên toàn bộ trọng số mô hình cho kiểm định Adebayo et al. (2018)."""
    seed_everything(seed)
    rand_model = copy.deepcopy(model)
    for mod in rand_model.modules():
        if hasattr(mod, "reset_parameters") and callable(mod.reset_parameters):
            mod.reset_parameters()
    for p in rand_model.parameters():
        if p.ndim >= 2:
            torch.nn.init.xavier_uniform_(p)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.1)
    rand_model.eval()
    return rand_model


def _is_zero_collapsed(mask: np.ndarray, tol: float = 1e-8) -> bool:
    arr = np.asarray(mask, dtype=float)
    return arr.size > 0 and float(np.max(arr)) <= tol


def _select_match_capped_graphs(
    graphs: list[Any],
    target_mids: set[int],
    min_edges: int = 4,
    max_graphs_per_match: int = 30,
) -> list[Any]:
    by_match: dict[int, list[Any]] = defaultdict(list)
    for g in graphs:
        mid = int(getattr(g, "match_id", 0))
        if mid in target_mids and g.edge_index is not None and g.edge_index.shape[1] >= min_edges:
            by_match[mid].append(g)
    selected: list[Any] = []
    for mid in sorted(by_match.keys()):
        m_list = sorted(by_match[mid], key=lambda item: int(getattr(item, "possession_id", 0)))
        selected.extend(m_list[:max_graphs_per_match])
    return selected


# ==============================================================================
# WORKERS SONG SONG TRÊN CPU
# ==============================================================================


def _worker_explain_eval_chunk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker song song tính mask + metrics XAI cho tập đồ thị."""
    torch.set_num_threads(1)
    model = build_gnn_model(
        payload["model_cfg"],
        node_in_dim=payload["node_in_dim"],
        edge_in_dim=payload["edge_in_dim"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(torch.device("cpu"))
    model.eval()

    expl_name = payload["explainer_name"]
    seed = int(payload["seed"])
    xai_cfg = json.loads(json.dumps(payload["xai_cfg"]))
    xai_cfg.setdefault("sampling", {})["seed"] = seed

    explainer = build_explainer(expl_name, model=model, xai_cfg=xai_cfg, device="cpu", seed=seed)
    n_stab_samples = int(payload.get("n_stab_samples", 25))
    n_stab_repeats = int(payload.get("n_stab_repeats", 5))
    noise_std = float(payload.get("noise_std", 0.01))
    compute_metrics = bool(payload.get("compute_metrics", True))
    compute_player_agg = bool(payload.get("compute_player_agg", False))
    store_masks = bool(payload.get("store_masks", False))

    results: list[dict[str, Any]] = []
    for idx, g in payload["items"]:
        mid = int(getattr(g, "match_id", 0))
        pid = int(getattr(g, "possession_id", 0))
        per_graph_seed = (seed * 1000003 + mid * 1009 + pid * 37 + idx) & 0x7FFFFFFF
        seed_everything(per_graph_seed)

        exp_res = explainer.explain_graph(g, graph_index=idx, target_class=1)
        out: dict[str, Any] = {
            "match_id": mid,
            "possession_id": pid,
            "graph_index": idx,
            "explainer": expl_name,
            "num_edges": exp_res.num_edges,
            "pred_prob": exp_res.pred_prob,
            "target": exp_res.target,
            "mean_edge_importance": (
                float(np.mean(exp_res.edge_mask)) if exp_res.edge_mask.size else 0.0
            ),
            "max_edge_importance": (
                float(np.max(exp_res.edge_mask)) if exp_res.edge_mask.size else 0.0
            ),
            "is_zero_collapsed": _is_zero_collapsed(exp_res.edge_mask),
        }
        if store_masks:
            out["edge_mask"] = exp_res.edge_mask
        if compute_metrics:
            k_val = resolve_top_k(exp_res.num_edges)
            run_stab = (idx < n_stab_samples) and (
                expl_name in ("gnn_explainer", "pg_explainer", "edge_gradient")
            )
            met = evaluate_explanation_quality(
                model=model,
                graph=g,
                edge_mask=exp_res.edge_mask,
                top_k=k_val,
                device="cpu",
                explainer_func=(explainer.explain_graph if run_stab else None),
                n_stability_repeats=n_stab_repeats,
                noise_std=noise_std,
            )
            out.update(met)
        if compute_player_agg:
            p_df = aggregate_player_importance(g, exp_res)
            out["player_rows"] = p_df.to_dict(orient="records") if not p_df.empty else []

        results.append(out)
    return results


def _worker_train_and_eval_pg_seed(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker huấn luyện PGExplainer theo seed và suy luận trên tập đồ thị đánh giá."""
    torch.set_num_threads(1)
    seed = int(payload["seed"])
    seed_everything(seed)

    model = build_gnn_model(
        payload["model_cfg"],
        node_in_dim=payload["node_in_dim"],
        edge_in_dim=payload["edge_in_dim"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(torch.device("cpu"))
    model.eval()

    xai_cfg = payload["xai_cfg"]
    explainer = build_explainer(
        "pg_explainer", model=model, xai_cfg=xai_cfg, device="cpu", seed=seed
    )
    assert isinstance(explainer, FootballPGExplainer)

    t0 = time.perf_counter()
    explainer.train_on_graphs(payload["train_graphs"], max_graphs=len(payload["train_graphs"]))
    train_sec = time.perf_counter() - t0

    masks: list[np.ndarray] = []
    player_dfs: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    t_inf0 = time.perf_counter()
    collect_players = bool(payload.get("collect_players", False))
    compute_metrics = bool(payload.get("compute_metrics", False))
    n_stab_samples = int(payload.get("n_stab_samples", 0))
    n_stab_repeats = int(payload.get("n_stab_repeats", 3))
    noise_std = float(payload.get("noise_std", 0.01))
    expl_label = str(payload.get("explainer_label", "pg_explainer"))
    n_repeats = int(payload.get("n_repeats", 1))
    zero_count = 0
    for idx, g in enumerate(payload["eval_graphs"]):
        mid = int(getattr(g, "match_id", 0))
        pid = int(getattr(g, "possession_id", 0))
        res = explainer.explain_graph(g, graph_index=idx, target_class=1)
        masks.append(res.edge_mask)
        is_zero = _is_zero_collapsed(res.edge_mask)
        if is_zero:
            zero_count += 1
        if collect_players:
            p_df = aggregate_player_importance(g, res)
            if not p_df.empty:
                player_dfs.append(p_df)
        if compute_metrics:
            k_val = resolve_top_k(res.num_edges)
            run_stab = idx < n_stab_samples
            per_graph_seed = (seed * 1000003 + mid * 1009 + pid * 37 + idx) & 0x7FFFFFFF
            seed_everything(per_graph_seed)
            met = evaluate_explanation_quality(
                model=model,
                graph=g,
                edge_mask=res.edge_mask,
                top_k=k_val,
                device="cpu",
                explainer_func=(explainer.explain_graph if run_stab else None),
                n_stability_repeats=n_stab_repeats,
                noise_std=noise_std,
            )
            metric_rows.append(
                {
                    "match_id": mid,
                    "possession_id": pid,
                    "graph_index": idx,
                    "explainer": expl_label,
                    "num_edges": res.num_edges,
                    "pred_prob": res.pred_prob,
                    "target": res.target,
                    "mean_edge_importance": (
                        float(np.mean(res.edge_mask)) if res.edge_mask.size else 0.0
                    ),
                    "max_edge_importance": (
                        float(np.max(res.edge_mask)) if res.edge_mask.size else 0.0
                    ),
                    "is_zero_collapsed": is_zero,
                    **met,
                }
            )
    inf_sec = time.perf_counter() - t_inf0

    repeat_masks: list[list[np.ndarray]] | None = None
    if n_repeats > 1:
        repeat_masks = [masks]
        for _ in range(1, n_repeats):
            rep_list = [
                explainer.explain_graph(g, graph_index=i, target_class=1).edge_mask
                for i, g in enumerate(payload["eval_graphs"])
            ]
            repeat_masks.append(rep_list)

    return {
        "seed": seed,
        "ckpt_seed": int(payload.get("ckpt_seed", seed)),
        "train_time_sec": round(train_sec, 3),
        "inf_time_sec": round(inf_sec, 3),
        "n_eval": len(masks),
        "zero_mask_fraction": round(zero_count / max(1, len(masks)), 4),
        "mean_edge_importance": (
            round(float(np.mean([np.mean(m) for m in masks if m.size])), 6) if masks else 0.0
        ),
        "mean_max_mask": (
            round(float(np.mean([np.max(m) for m in masks if m.size])), 6) if masks else 0.0
        ),
        "masks": masks,
        "repeat_masks": repeat_masks,
        "metric_rows": metric_rows,
        "player_df": pd.concat(player_dfs, ignore_index=True) if player_dfs else pd.DataFrame(),
    }


def _worker_train_mpnn_seed(payload: dict[str, Any]) -> dict[str, Any]:
    """Huấn luyện 1 seed MPNN chuẩn 266/57/57 nếu chưa có sẵn checkpoint 5-seed."""
    torch.set_num_threads(1)
    s06 = _load_script_module("s06_train", "scripts/06_train.py")
    out_dir = Path(payload["out_dir"])
    res = s06.train_single_run(
        model_cfg=payload["model_cfg"],
        train_cfg=payload["train_cfg"],
        data_cfg=payload["data_cfg"],
        split_cfg=payload["split_cfg"],
        seed=int(payload["seed"]),
        train_graphs=payload["train_graphs"],
        val_graphs=payload["val_graphs"],
        test_graphs=payload["test_graphs"],
        device=torch.device("cpu"),
        exp_dir=out_dir,
        epochs=int(payload.get("epochs", 200)),
        batch_size=int(payload.get("batch_size", 64)),
        smoke_test=False,
        git_info=payload.get("git_info", {}),
    )
    return {
        "seed": int(payload["seed"]),
        "ckpt_path": str(out_dir / "best_model.pt"),
        "val_metrics": res.get("val_metrics", {}),
        "test_metrics": res.get("test_metrics", {}),
    }


def _run_parallel_explain(
    expl_name: str,
    model: torch.nn.Module,
    model_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    graphs: list[Any],
    seed: int = 42,
    workers: int = 1,
    compute_metrics: bool = True,
    compute_player_agg: bool = False,
    store_masks: bool = False,
    n_stab_samples: int = 25,
    n_stab_repeats: int = 5,
    noise_std: float = 0.01,
) -> list[dict[str, Any]]:
    node_in_dim = graphs[0].x.shape[1]
    edge_in_dim = (
        graphs[0].edge_attr.shape[1] if getattr(graphs[0], "edge_attr", None) is not None else 12
    )
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    indexed = list(enumerate(graphs))

    if workers <= 1 or len(indexed) < 20:
        return _worker_explain_eval_chunk(
            {
                "model_cfg": model_cfg,
                "xai_cfg": xai_cfg,
                "explainer_name": expl_name,
                "state_dict": state_dict,
                "node_in_dim": node_in_dim,
                "edge_in_dim": edge_in_dim,
                "seed": seed,
                "items": indexed,
                "compute_metrics": compute_metrics,
                "compute_player_agg": compute_player_agg,
                "store_masks": store_masks,
                "n_stab_samples": n_stab_samples,
                "n_stab_repeats": n_stab_repeats,
                "noise_std": noise_std,
            }
        )

    n_w = min(workers, len(indexed))
    chunks = [indexed[i::n_w] for i in range(n_w)]
    payloads = [
        {
            "model_cfg": model_cfg,
            "xai_cfg": xai_cfg,
            "explainer_name": expl_name,
            "state_dict": state_dict,
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "seed": seed,
            "items": ch,
            "compute_metrics": compute_metrics,
            "compute_player_agg": compute_player_agg,
            "store_masks": store_masks,
            "n_stab_samples": n_stab_samples,
            "n_stab_repeats": n_stab_repeats,
            "noise_std": noise_std,
        }
        for ch in chunks
        if ch
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
        for res_chunk in ex.map(_worker_explain_eval_chunk, payloads):
            rows.extend(res_chunk)
    rows.sort(key=lambda r: int(r["graph_index"]))
    return rows


# ==============================================================================
# MODULE A — BENCHMARK TÀI NGUYÊN & THỜI GIAN CÔNG BẰNG
# ==============================================================================


def run_module_a_benchmark(
    model: torch.nn.Module,
    train_graphs_all: list[Any],
    test_graphs_all: list[Any],
    xai_cfg: dict[str, Any],
    n_bench_graphs: int = 1222,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Đo chi phí thời gian train/inference thuần và Peak RAM/RSS trên cùng phần cứng."""
    logger.info("\n" + "=" * 60)
    logger.info("[MODULE A] Benchmark tài nguyên & thời gian thuần (%d đồ thị)", n_bench_graphs)
    logger.info("=" * 60)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    proc = psutil.Process(os.getpid())

    bench_graphs = stratified_sample(
        test_graphs_all,
        n_pos=n_bench_graphs // 2,
        n_neg=n_bench_graphs - (n_bench_graphs // 2),
        seed=seed,
        min_edges=4,
    )
    train_100 = stratified_sample(train_graphs_all, n_pos=50, n_neg=50, seed=seed, min_edges=4)
    train_500 = stratified_sample(train_graphs_all, n_pos=250, n_neg=250, seed=seed, min_edges=4)

    # Warm-up PyTorch để tránh cold-start overhead cho phương pháp chạy đầu tiên
    with torch.no_grad():
        g0 = bench_graphs[0]
        _ = model(
            x=g0.x,
            edge_index=g0.edge_index,
            edge_attr=getattr(g0, "edge_attr", None),
            batch=torch.zeros(g0.x.shape[0], dtype=torch.long),
        )

    rows: list[dict[str, Any]] = []

    def _measure_block(label: str, phase_type: str, fn) -> dict[str, Any]:
        tracemalloc.start()
        rss_before = proc.memory_info().rss / (1024.0**2)
        t0 = time.perf_counter()
        latencies_ms, extra = fn()
        total_sec = time.perf_counter() - t0
        _, peak_tm_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_after = proc.memory_info().rss / (1024.0**2)

        n_g = len(latencies_ms) if latencies_ms else int(extra.get("n_graphs", 0))
        if latencies_ms:
            arr = np.asarray(latencies_ms, dtype=float)
            mean_ms = float(np.mean(arr))
            med_ms = float(np.median(arr))
            p95_ms = float(np.percentile(arr, 95))
            tp = float(n_g / total_sec) if total_sec > 0 else 0.0
        else:
            mean_ms = float(total_sec * 1000.0 / max(1, n_g))
            med_ms = mean_ms
            p95_ms = mean_ms
            tp = float(n_g / total_sec) if total_sec > 0 else 0.0

        return {
            "section": "benchmark",
            "explainer": label,
            "scope": phase_type,
            "n_graphs": n_g,
            "train_time_sec": round(total_sec, 3) if phase_type == "train" else 0.0,
            "inf_total_sec": round(total_sec, 3) if phase_type != "train" else 0.0,
            "mean_ms_per_graph": round(mean_ms, 3),
            "median_ms_per_graph": round(med_ms, 3),
            "p95_ms_per_graph": round(p95_ms, 3),
            "throughput_gps": round(tp, 2),
            "peak_tracemalloc_mb": round(peak_tm_bytes / (1024.0**2), 3),
            "rss_delta_mb": round(max(0.0, rss_after - rss_before), 3),
            "extrap_11400_sec": (
                round(11400.0 * mean_ms / 1000.0, 1) if phase_type != "train" else 0.0
            ),
            "cosine_sim_mean": None,
            "jaccard_topk_mean": None,
            "spearman_mean": None,
            "collapse_fraction": extra.get("collapse_fraction"),
            "notes": extra.get("notes", f"single-thread CPU ({platform.processor()})"),
        }

    # 1. Train PGExplainer trên 100 và 500 đồ thị
    seed_everything(seed)
    pge_100 = build_explainer("pg_explainer", model=model, xai_cfg=xai_cfg, device="cpu", seed=seed)
    assert isinstance(pge_100, FootballPGExplainer)
    rows.append(
        _measure_block(
            "pg_explainer_train_100",
            "train",
            lambda: (
                (pge_100.train_on_graphs(train_100, max_graphs=100), [])[1],
                {"n_graphs": len(train_100), "notes": "PGExplainer 30 epochs on 100 graphs"},
            ),
        )
    )

    seed_everything(seed)
    pge_500 = build_explainer("pg_explainer", model=model, xai_cfg=xai_cfg, device="cpu", seed=seed)
    assert isinstance(pge_500, FootballPGExplainer)
    rows.append(
        _measure_block(
            "pg_explainer_train_500",
            "train",
            lambda: (
                (pge_500.train_on_graphs(train_500, max_graphs=500), [])[1],
                {"n_graphs": len(train_500), "notes": "PGExplainer 30 epochs on 500 graphs (D8)"},
            ),
        )
    )
    pg_train_500_sec = rows[-1]["train_time_sec"]

    # 2. Inference thuần trên 500 đồ thị (không tính Fidelity metrics)
    def _bench_inf(explainer_obj, is_pg: bool = False):
        lat_ms = []
        zero_cnt = 0
        for idx, g in enumerate(bench_graphs):
            tg0 = time.perf_counter()
            res = explainer_obj.explain_graph(g, graph_index=idx, target_class=1)
            lat_ms.append((time.perf_counter() - tg0) * 1000.0)
            if _is_zero_collapsed(res.edge_mask):
                zero_cnt += 1
        c_frac = round(zero_cnt / max(1, len(bench_graphs)), 4)
        extra = {
            "collapse_fraction": c_frac,
            "notes": (
                f"extrap_total_with_train500={round(pg_train_500_sec + 11400.0 * float(np.mean(lat_ms)) / 1000.0, 1)}s"
                if is_pg
                else "pure explain_graph inference (1 CPU thread)"
            ),
        }
        return lat_ms, extra

    rows.append(
        _measure_block("pg_explainer", "inference", lambda: _bench_inf(pge_500, is_pg=True))
    )

    for e_name in ["gnn_explainer", "edge_gradient", "progressive_pass", "last_edge", "random"]:
        seed_everything(seed)
        expl_obj = build_explainer(e_name, model=model, xai_cfg=xai_cfg, device="cpu", seed=seed)
        rows.append(_measure_block(e_name, "inference", lambda o=expl_obj: _bench_inf(o)))

    torch.set_num_threads(prev_threads)
    return rows


# ==============================================================================
# MODULE B — ĐỘ ỔN ĐỊNH ĐA TẦNG (TẦNG 1-3 + TẦNG 4 CẤP CẦU THỦ)
# ==============================================================================


def run_module_b_tiers_1_3(
    official_model: torch.nn.Module,
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    split_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    graphs: list[Any],
    train_graphs_all: list[Any],
    val_graphs_all: list[Any],
    test_graphs_all: list[Any],
    seeds: list[int],
    n_tier_graphs: int = 1222,
    workers: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tầng 1 (Inference Determinism), Tầng 2 (PGE Train-Seed), Tầng 3 (Cross-GNN Checkpoints)."""
    logger.info("\n" + "=" * 60)
    logger.info(
        "[MODULE B — TẦNG 1-3] Kiểm định Determinism & Graph Stability (%d đồ thị)", n_tier_graphs
    )
    logger.info("=" * 60)

    tier_graphs = stratified_sample(
        test_graphs_all,
        n_pos=n_tier_graphs // 2,
        n_neg=n_tier_graphs - (n_tier_graphs // 2),
        seed=42,
        min_edges=4,
    )
    train_500 = stratified_sample(train_graphs_all, n_pos=250, n_neg=250, seed=42, min_edges=4)

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    def _summarize_mask_matrix(
        masks_by_run: dict[str, list[np.ndarray]],
        section: str,
        expl_label: str,
        scope: str,
        collapse_frac: float | None = None,
        notes: str = "",
    ) -> None:
        keys = list(masks_by_run.keys())
        cos_vals, jac_vals, sp_vals = [], [], []
        for k1, k2 in combinations(keys, 2):
            m1_list, m2_list = masks_by_run[k1], masks_by_run[k2]
            pair_cos, pair_jac, pair_sp = [], [], []
            for m1, m2 in zip(m1_list, m2_list):
                sim = compute_mask_pair_similarity(m1, m2)
                pair_cos.append(sim["cosine"])
                pair_jac.append(sim["jaccard"])
                pair_sp.append(sim["spearman"])
            detail_rows.append(
                {
                    "tier": section,
                    "explainer": expl_label,
                    "run_a": k1,
                    "run_b": k2,
                    "cosine_mean": round(float(np.mean(pair_cos)), 4),
                    "jaccard_mean": round(float(np.mean(pair_jac)), 4),
                    "spearman_mean": round(float(np.mean(pair_sp)), 4),
                    "n_graphs": len(m1_list),
                }
            )
            cos_vals.extend(pair_cos)
            jac_vals.extend(pair_jac)
            sp_vals.extend(pair_sp)

        summary_rows.append(
            {
                "section": section,
                "explainer": expl_label,
                "scope": scope,
                "n_graphs": len(tier_graphs),
                "train_time_sec": None,
                "inf_total_sec": None,
                "mean_ms_per_graph": None,
                "median_ms_per_graph": None,
                "p95_ms_per_graph": None,
                "throughput_gps": None,
                "peak_tracemalloc_mb": None,
                "rss_delta_mb": None,
                "extrap_11400_sec": None,
                "cosine_sim_mean": round(float(np.mean(cos_vals)), 4),
                "jaccard_topk_mean": round(float(np.mean(jac_vals)), 4),
                "spearman_mean": round(float(np.mean(sp_vals)), 4),
                "collapse_fraction": collapse_frac,
                "notes": notes,
            }
        )

    # --- Tầng 2 trước (hoặc song song) để dùng luôn seed=42 trained MLP cho Tầng 1 ---
    node_in_dim = tier_graphs[0].x.shape[1]
    edge_in_dim = tier_graphs[0].edge_attr.shape[1]
    off_state = {k: v.detach().cpu() for k, v in official_model.state_dict().items()}
    pg_seed_payloads = [
        {
            "seed": s,
            "model_cfg": model_cfg,
            "xai_cfg": xai_cfg,
            "state_dict": off_state,
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "train_graphs": train_500,
            "eval_graphs": tier_graphs,
            "collect_players": False,
            "n_repeats": (5 if s == 42 else 1),
        }
        for s in seeds
    ]
    n_p_workers = min(len(seeds), max(1, workers))
    pg_seed_outputs: list[dict[str, Any]] = []
    if n_p_workers > 1:
        with ProcessPoolExecutor(max_workers=n_p_workers) as ex:
            pg_seed_outputs = list(ex.map(_worker_train_and_eval_pg_seed, pg_seed_payloads))
    else:
        pg_seed_outputs = [_worker_train_and_eval_pg_seed(p) for p in pg_seed_payloads]

    # Tầng 1a: PGExplainer (cùng trained MLP seed=42 lặp 5 lần)
    s42_out = next((o for o in pg_seed_outputs if int(o["seed"]) == 42), pg_seed_outputs[0])
    rep_list = s42_out.get("repeat_masks") or [s42_out["masks"]] * 5
    pg_repeats = {f"rep_{idx + 1}": m_list for idx, m_list in enumerate(rep_list)}
    _summarize_mask_matrix(
        pg_repeats,
        "tier1_determinism",
        "pg_explainer",
        "same_trained_mlp_5repeats",
        collapse_frac=s42_out["zero_mask_fraction"],
        notes="Deterministic forward() on trained MLP",
    )

    # Tầng 1b: GNNExplainer unseeded repeat (natural optimization stochasticity) vs fixed-seed repeat
    gnne_unseeded: dict[str, list[np.ndarray]] = {}
    for rep in range(5):
        out_r = _run_parallel_explain(
            "gnn_explainer",
            official_model,
            model_cfg,
            xai_cfg,
            tier_graphs,
            seed=42 + rep * 17,
            workers=workers,
            compute_metrics=False,
            store_masks=True,
        )
        gnne_unseeded[f"rep_{rep+1}"] = [r["edge_mask"] for r in out_r]
    _summarize_mask_matrix(
        gnne_unseeded,
        "tier1_determinism",
        "gnn_explainer_unseeded",
        "5_repeats_stochastic_init",
        collapse_frac=0.0,
        notes="Re-optimizing without identical per-graph seed",
    )

    gnne_seeded: dict[str, list[np.ndarray]] = {}
    for rep in range(2):
        out_r = _run_parallel_explain(
            "gnn_explainer",
            official_model,
            model_cfg,
            xai_cfg,
            tier_graphs,
            seed=42,
            workers=workers,
            compute_metrics=False,
            store_masks=True,
        )
        gnne_seeded[f"seeded_rep_{rep+1}"] = [r["edge_mask"] for r in out_r]
    _summarize_mask_matrix(
        gnne_seeded,
        "tier1_determinism",
        "gnn_explainer_fixed_seed",
        "2_repeats_same_per_graph_seed",
        collapse_frac=0.0,
        notes="Per-graph fixed seed reproducibility",
    )

    # Tầng 1c: Baselines xác thực tất định
    for b_name in ["edge_gradient", "progressive_pass", "last_edge"]:
        b_runs = {}
        for rep in range(2):
            out_b = _run_parallel_explain(
                b_name,
                official_model,
                model_cfg,
                xai_cfg,
                tier_graphs,
                seed=42,
                workers=1,
                compute_metrics=False,
                store_masks=True,
            )
            b_runs[f"rep_{rep+1}"] = [r["edge_mask"] for r in out_b]
        _summarize_mask_matrix(
            b_runs,
            "tier1_determinism",
            b_name,
            "2_repeats_exact",
            collapse_frac=0.0,
            notes="Analytic / heuristic baseline",
        )

    # Tổng hợp Tầng 2 (PGExplainer 5 training seeds)
    pg_masks_by_seed = {f"seed_{o['seed']}": o["masks"] for o in pg_seed_outputs}
    avg_collapse_t2 = round(float(np.mean([o["zero_mask_fraction"] for o in pg_seed_outputs])), 4)
    collapse_desc = ", ".join(
        f"s{o['seed']}:{o['zero_mask_fraction']:.2f}" for o in pg_seed_outputs
    )
    _summarize_mask_matrix(
        pg_masks_by_seed,
        "tier2_train_seed",
        "pg_explainer",
        "5_training_seeds_same_mpnn",
        collapse_frac=avg_collapse_t2,
        notes=f"zero_frac=[{collapse_desc}]",
    )

    # --- Tầng 3: Cross-GNN Checkpoint Stability (5 seeds MPNN chính thức 266/57/57) ---
    mpnn_5seed_root = PROJECT_ROOT / "models" / "paper_mpnn_5seed"
    mpnn_ckpt_paths: dict[int, Path] = {}
    missing_train_payloads = []
    git_info = get_git_info()
    for s in seeds:
        cand_exp = PROJECT_ROOT / "experiments" / "official" / "mpnn" / str(s) / "best_model.pt"
        cand_paper = mpnn_5seed_root / str(s) / "best_model.pt"
        if cand_exp.exists():
            mpnn_ckpt_paths[s] = cand_exp
        elif cand_paper.exists():
            mpnn_ckpt_paths[s] = cand_paper
        else:
            missing_train_payloads.append(
                {
                    "seed": s,
                    "out_dir": str(mpnn_5seed_root / str(s)),
                    "model_cfg": model_cfg,
                    "train_cfg": train_cfg,
                    "data_cfg": data_cfg,
                    "split_cfg": split_cfg,
                    "train_graphs": train_graphs_all,
                    "val_graphs": val_graphs_all,
                    "test_graphs": test_graphs_all,
                    "epochs": int(train_cfg.get("epochs", 200)),
                    "batch_size": int(train_cfg.get("batch_size", 64)),
                    "git_info": git_info,
                }
            )

    if missing_train_payloads:
        logger.info(
            "Huấn luyện %d checkpoint MPNN 266/57/57 riêng tại models/paper_mpnn_5seed/...",
            len(missing_train_payloads),
        )
        n_tr_w = min(len(missing_train_payloads), max(1, workers))
        if n_tr_w > 1:
            with ProcessPoolExecutor(max_workers=n_tr_w) as ex:
                trained_res = list(ex.map(_worker_train_mpnn_seed, missing_train_payloads))
        else:
            trained_res = [_worker_train_mpnn_seed(p) for p in missing_train_payloads]
        for tr in trained_res:
            mpnn_ckpt_paths[int(tr["seed"])] = Path(tr["ckpt_path"])
            logger.info(
                "Seed %d Test AUC-PR = %.4f", tr["seed"], tr["test_metrics"].get("auc_pr", 0.0)
            )

    cross_gnne_masks: dict[str, list[np.ndarray]] = {}
    cross_edgegrad_masks: dict[str, list[np.ndarray]] = {}
    cross_pge_masks: dict[str, list[np.ndarray]] = {}
    cross_pge_collapses: list[float] = []

    pge_t3_payloads = []
    for s in seeds:
        ckpt_m = _load_mpnn_from_checkpoint(
            mpnn_ckpt_paths[s], model_cfg, node_in_dim, edge_in_dim, "cpu"
        )
        out_ge = _run_parallel_explain(
            "gnn_explainer",
            ckpt_m,
            model_cfg,
            xai_cfg,
            tier_graphs,
            seed=42,
            workers=workers,
            compute_metrics=False,
            store_masks=True,
        )
        cross_gnne_masks[f"mpnn_s{s}"] = [r["edge_mask"] for r in out_ge]

        out_eg = _run_parallel_explain(
            "edge_gradient",
            ckpt_m,
            model_cfg,
            xai_cfg,
            tier_graphs,
            seed=42,
            workers=1,
            compute_metrics=False,
            store_masks=True,
        )
        cross_edgegrad_masks[f"mpnn_s{s}"] = [r["edge_mask"] for r in out_eg]

        pge_t3_payloads.append(
            {
                "seed": 42,
                "tag": f"mpnn_s{s}",
                "model_cfg": model_cfg,
                "xai_cfg": xai_cfg,
                "state_dict": {k: v.detach().cpu() for k, v in ckpt_m.state_dict().items()},
                "node_in_dim": node_in_dim,
                "edge_in_dim": edge_in_dim,
                "train_graphs": train_500,
                "eval_graphs": tier_graphs,
                "collect_players": False,
            }
        )

    if n_p_workers > 1:
        with ProcessPoolExecutor(max_workers=n_p_workers) as ex:
            pge_t3_res = list(ex.map(_worker_train_and_eval_pg_seed, pge_t3_payloads))
    else:
        pge_t3_res = [_worker_train_and_eval_pg_seed(p) for p in pge_t3_payloads]
    for p_tag, res_obj in zip([f"mpnn_s{s}" for s in seeds], pge_t3_res):
        cross_pge_masks[p_tag] = res_obj["masks"]
        cross_pge_collapses.append(res_obj["zero_mask_fraction"])

    _summarize_mask_matrix(
        cross_gnne_masks,
        "tier3_cross_gnn",
        "gnn_explainer",
        "5_mpnn_checkpoints",
        collapse_frac=0.0,
        notes="Sensitivity to MPNN training seed (266/57/57)",
    )
    _summarize_mask_matrix(
        cross_pge_masks,
        "tier3_cross_gnn",
        "pg_explainer",
        "5_mpnn_checkpoints",
        collapse_frac=round(float(np.mean(cross_pge_collapses)), 4),
        notes=f"zero_frac_avg={np.mean(cross_pge_collapses):.2f}",
    )
    _summarize_mask_matrix(
        cross_edgegrad_masks,
        "tier3_cross_gnn",
        "edge_gradient",
        "5_mpnn_checkpoints",
        collapse_frac=0.0,
        notes="Sensitivity of L2 gradient saliency to MPNN seed",
    )

    return summary_rows, detail_rows


def _build_set_a_references(
    events_df: pd.DataFrame, lineups_dir: str, split_path: Path
) -> dict[str, Any]:
    ab = json.loads(split_path.read_text(encoding="utf-8"))
    set_a_mids = {int(m) for m in ab["set_a"]["matches"]}
    set_b_mids = {int(m) for m in ab["set_b"]["matches"]}

    minutes_a = compute_player_minutes(lineups_dir, match_ids=set_a_mids)
    minutes_b = compute_player_minutes(lineups_dir, match_ids=set_b_mids)
    xt_model = ExpectedThreatModel(n_cols=16, n_rows=12)
    xt_model.fit(events_df, match_ids=set_a_mids)

    ref_a = compute_player_reference_stats(None, minutes_df=minutes_a, match_ids=set_a_mids)
    xt_a = xt_model.compute_player_xt(events_df, minutes_df=minutes_a, match_ids=set_a_mids)
    ref_a = pd.merge(
        ref_a, xt_a[["player_id", "total_xt", "xt_per_90"]], on="player_id", how="left"
    ).fillna(0.0)
    ref_a = ref_a.drop_duplicates("player_id").reset_index(drop=True)

    ref_b = compute_player_reference_stats(None, minutes_df=minutes_b, match_ids=set_b_mids)
    xt_b = xt_model.compute_player_xt(events_df, minutes_df=minutes_b, match_ids=set_b_mids)
    ref_b = pd.merge(
        ref_b, xt_b[["player_id", "total_xt", "xt_per_90"]], on="player_id", how="left"
    ).fillna(0.0)
    ref_b = ref_b.drop_duplicates("player_id").reset_index(drop=True)

    cent_a = compute_match_traditional_centrality(
        events_df,
        match_ids=set_a_mids,
        lineups_dir=lineups_dir,
        min_minutes_per_match=30.0,
        aggregate_level="match_to_season_weighted",
    )
    cent_b = compute_match_traditional_centrality(
        events_df,
        match_ids=set_b_mids,
        lineups_dir=lineups_dir,
        min_minutes_per_match=30.0,
        aggregate_level="match_to_season_weighted",
    )
    return {
        "set_a_mids": set_a_mids,
        "set_b_mids": set_b_mids,
        "minutes_a": minutes_a,
        "minutes_b": minutes_b,
        "ref_a": ref_a,
        "ref_b": ref_b,
        "cent_a": cent_a,
        "cent_b": cent_b,
    }


def run_module_b_tier4_player_stability(
    graphs: list[Any],
    model_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    ab_ctx: dict[str, Any],
    seeds: list[int],
    workers: int = 8,
    max_graphs_per_match: int = 30,
    tier4_cache_dir: Path = PROJECT_ROOT / "results" / "paper" / "tier4_seeds",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Tầng 4 (Trọng tâm Vấn đề 2): Player-Level Ranking Stability qua 5 seeds độc lập trên 190 trận Set B."""
    logger.info("\n" + "=" * 60)
    logger.info(
        "[MODULE B — TẦNG 4] Player-Level Ranking Stability trên 190 trận Set B (%s)", seeds
    )
    logger.info("=" * 60)

    full_set_a_ckpt = PROJECT_ROOT / "models" / "crossfit_set_a" / "full_set_a" / "best_model.pt"
    sample_g = graphs[0]
    node_in_dim = sample_g.x.shape[1]
    edge_in_dim = (
        sample_g.edge_attr.shape[1] if getattr(sample_g, "edge_attr", None) is not None else 12
    )
    full_a_model = _load_mpnn_from_checkpoint(
        full_set_a_ckpt, model_cfg, node_in_dim, edge_in_dim, "cpu"
    )
    full_a_sha = compute_file_sha256(full_set_a_ckpt)

    set_a_mids = ab_ctx["set_a_mids"]
    set_b_mids = ab_ctx["set_b_mids"]
    set_b_graphs = _select_match_capped_graphs(
        graphs, set_b_mids, min_edges=4, max_graphs_per_match=max_graphs_per_match
    )

    pg_train_samples = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )
    set_a_pool = [
        g
        for g in graphs
        if int(getattr(g, "match_id", 0)) in set_a_mids
        and g.edge_index is not None
        and g.edge_index.shape[1] >= 4
    ]

    # Lưu seed outputs cho cả gnn_explainer và pg_explainer trên 5.700 đồ thị Set B
    tier4_cache_dir.mkdir(parents=True, exist_ok=True)
    seed_stats: dict[str, dict[int, dict[str, Any]]] = {"gnn_explainer": {}, "pg_explainer": {}}

    # 1. GNNExplainer 5 seeds trên 5.700 đồ thị Set B (tái sử dụng seed=42 sạch ở Phase 0 nếu khớp SHA!)
    for s in seeds:
        s_dir = tier4_cache_dir / "gnn_explainer" / f"seed_{s}"
        s_dir.mkdir(parents=True, exist_ok=True)
        p_cache = s_dir / "player_importance_set_b.parquet"
        m_cache = s_dir / "meta.json"

        phase0_p = (
            PROJECT_ROOT
            / "results"
            / "xai"
            / "paper_clean"
            / "gnn_explainer"
            / "set_b"
            / "player_importance_set_b.parquet"
        )
        phase0_man = (
            PROJECT_ROOT
            / "results"
            / "xai"
            / "paper_clean"
            / "gnn_explainer"
            / "set_b"
            / "crossfit_explain_manifest.json"
        )
        if s == 42 and not p_cache.exists() and phase0_p.exists() and phase0_man.exists():
            man_data = json.loads(phase0_man.read_text(encoding="utf-8"))
            fold_sha = man_data.get("folds", {}).get("full_set_a", {}).get("checkpoint_sha256", "")
            if fold_sha == full_a_sha and int(man_data.get("seed", 0)) == 42:
                df_42 = pd.read_parquet(phase0_p)
                df_42.to_parquet(p_cache, index=False)
                meta_42 = {
                    "seed": 42,
                    "reused_phase0": True,
                    "n_graphs": len(set_b_graphs),
                    "zero_mask_fraction": 0.0,
                }
                save_atomic_json(meta_42, m_cache)

        if p_cache.exists() and m_cache.exists():
            seed_stats["gnn_explainer"][s] = {
                "player_df": pd.read_parquet(p_cache),
                "meta": json.loads(m_cache.read_text(encoding="utf-8")),
            }
            logger.info("[Tier 4 — GNNE seed=%d] Nạp cache từ %s", s, p_cache)
            continue

        logger.info(
            "[Tier 4 — GNNE seed=%d] Đang chạy %d đồ thị Set B với %d CPU workers...",
            s,
            len(set_b_graphs),
            workers,
        )
        t0 = time.perf_counter()
        rows_ge = _run_parallel_explain(
            "gnn_explainer",
            full_a_model,
            model_cfg,
            xai_cfg,
            set_b_graphs,
            seed=s,
            workers=workers,
            compute_metrics=False,
            compute_player_agg=True,
            store_masks=False,
        )
        elapsed = time.perf_counter() - t0
        p_rows = []
        zero_cnt = 0
        for r in rows_ge:
            if r["is_zero_collapsed"]:
                zero_cnt += 1
            p_rows.extend(r["player_rows"])
        df_s = pd.DataFrame(p_rows)
        df_s.to_parquet(p_cache, index=False)
        meta_s = {
            "seed": s,
            "reused_phase0": False,
            "n_graphs": len(set_b_graphs),
            "elapsed_sec": round(elapsed, 2),
            "zero_mask_fraction": round(zero_cnt / max(1, len(set_b_graphs)), 4),
        }
        save_atomic_json(meta_s, m_cache)
        seed_stats["gnn_explainer"][s] = {"player_df": df_s, "meta": meta_s}

    # 2. PGExplainer 5 seeds trên Set B (mỗi seed train 500 đồ thị Set A, eval 5.700 đồ thị Set B)
    full_a_state = {k: v.detach().cpu() for k, v in full_a_model.state_dict().items()}
    missing_pg_payloads = []
    for s in seeds:
        s_dir = tier4_cache_dir / "pg_explainer" / f"seed_{s}"
        s_dir.mkdir(parents=True, exist_ok=True)
        p_cache = s_dir / "player_importance_set_b.parquet"
        m_cache = s_dir / "meta.json"
        if p_cache.exists() and m_cache.exists():
            seed_stats["pg_explainer"][s] = {
                "player_df": pd.read_parquet(p_cache),
                "meta": json.loads(m_cache.read_text(encoding="utf-8")),
            }
            logger.info("[Tier 4 — PGE seed=%d] Nạp cache từ %s", s, p_cache)
        else:
            tr_sub = stratified_sample(
                set_a_pool,
                n_pos=pg_train_samples // 2,
                n_neg=pg_train_samples - (pg_train_samples // 2),
                seed=s,
                min_edges=4,
            )
            missing_pg_payloads.append(
                {
                    "seed": s,
                    "model_cfg": model_cfg,
                    "xai_cfg": xai_cfg,
                    "state_dict": full_a_state,
                    "node_in_dim": node_in_dim,
                    "edge_in_dim": edge_in_dim,
                    "train_graphs": tr_sub,
                    "eval_graphs": set_b_graphs,
                    "collect_players": True,
                }
            )

    if missing_pg_payloads:
        logger.info(
            "[Tier 4 — PGE] Huấn luyện & chạy %d seeds trên 5.700 đồ thị Set B...",
            len(missing_pg_payloads),
        )
        n_pw = min(len(missing_pg_payloads), max(1, workers))
        if n_pw > 1:
            with ProcessPoolExecutor(max_workers=n_pw) as ex:
                pg_res_list = list(ex.map(_worker_train_and_eval_pg_seed, missing_pg_payloads))
        else:
            pg_res_list = [_worker_train_and_eval_pg_seed(p) for p in missing_pg_payloads]
        for res_pg in pg_res_list:
            s = int(res_pg["seed"])
            s_dir = tier4_cache_dir / "pg_explainer" / f"seed_{s}"
            p_cache = s_dir / "player_importance_set_b.parquet"
            m_cache = s_dir / "meta.json"
            df_pg = res_pg["player_df"]
            df_pg.to_parquet(p_cache, index=False)
            meta_pg = {
                "seed": s,
                "train_time_sec": res_pg["train_time_sec"],
                "inf_time_sec": res_pg["inf_time_sec"],
                "n_graphs": res_pg["n_eval"],
                "zero_mask_fraction": res_pg["zero_mask_fraction"],
                "mean_edge_importance": res_pg["mean_edge_importance"],
            }
            save_atomic_json(meta_pg, m_cache)
            seed_stats["pg_explainer"][s] = {"player_df": df_pg, "meta": meta_pg}

    # Tổng hợp điểm cầu thủ theo m=20 (đóng băng mu_global Set A) và m=0, cùng HC(alpha)
    summary_rows: list[dict[str, Any]] = []
    pair_rows_all: list[dict[str, Any]] = []
    extra_meta: dict[str, Any] = {}

    for expl_name in ["gnn_explainer", "pg_explainer"]:
        set_a_p_path = (
            PROJECT_ROOT
            / "results"
            / "xai"
            / "paper_clean"
            / expl_name
            / "set_a"
            / "player_importance_set_a.parquet"
        )
        mu_a_frozen = None
        if set_a_p_path.exists():
            raw_a = pd.read_parquet(set_a_p_path)
            shr_a = apply_xai_shrinkage(raw_a, shrinkage_m=20.0, min_possessions=30)
            mu_a_frozen = shr_a.attrs.get("mu_global")

        # Đọc alpha* tối ưu từ Phase 0 (hoặc 0.70 mặc định)
        ph0_man = (
            PROJECT_ROOT
            / "results"
            / "paper"
            / "phase0_clean"
            / expl_name
            / "hybrid_centrality_manifest.json"
        )
        alpha_opt = 0.70
        if ph0_man.exists():
            alpha_opt = float(
                json.loads(ph0_man.read_text(encoding="utf-8")).get("optimal_alpha", 0.70)
            )

        zero_fracs = [
            seed_stats[expl_name][s]["meta"].get("zero_mask_fraction", 0.0) for s in seeds
        ]
        extra_meta[expl_name] = {
            "seed_zero_mask_fractions": {
                str(s): seed_stats[expl_name][s]["meta"].get("zero_mask_fraction") for s in seeds
            },
            "mu_global_set_a_seed42": mu_a_frozen,
            "alpha_opt": alpha_opt,
        }

        for mode_label, m_val, use_hc in [
            ("Pure_XAI_shrunk_m20", 20.0, False),
            ("Pure_XAI_unshrunk_m0", 0.0, False),
            ("HC_alpha070_m20", 20.0, True),
        ]:
            score_mat_df: pd.DataFrame | None = None
            seed_col_names = []
            for s in seeds:
                raw_b = seed_stats[expl_name][s]["player_df"]
                shr_b = apply_xai_shrinkage(
                    raw_b,
                    shrinkage_m=m_val,
                    min_possessions=30,
                    global_mean_override=(mu_a_frozen if m_val > 0 else None),
                )
                if use_hc:
                    hc_df = compute_hybrid_centrality(
                        centrality_df=ab_ctx["cent_b"],
                        xai_player_df=shr_b,
                        alpha=0.70,
                        centrality_col="betweenness",
                        xai_col="mean_importance",
                        exclude_goalkeepers=True,
                        minutes_df=ab_ctx["minutes_b"],
                        min_minutes=90.0,
                    )
                    col_src = hc_df[["player_id", "hybrid_centrality"]].rename(
                        columns={"hybrid_centrality": f"seed_{s}"}
                    )
                else:
                    # Lọc cùng quần thể Set B (>=90 phút, non-GK) trước khi đo độ ổn định xếp hạng
                    pop = compute_hybrid_centrality(
                        centrality_df=ab_ctx["cent_b"],
                        xai_player_df=shr_b,
                        alpha=0.0,
                        centrality_col="betweenness",
                        xai_col="mean_importance",
                        exclude_goalkeepers=True,
                        minutes_df=ab_ctx["minutes_b"],
                        min_minutes=90.0,
                    )
                    col_src = pop[["player_id", "mean_importance"]].rename(
                        columns={"mean_importance": f"seed_{s}"}
                    )

                seed_col_names.append(f"seed_{s}")
                score_mat_df = (
                    col_src
                    if score_mat_df is None
                    else pd.merge(score_mat_df, col_src, on="player_id", how="inner")
                )

            assert score_mat_df is not None
            stab_res = compute_player_ranking_stability(score_mat_df, seed_col_names)
            sum_row = {
                "explainer": expl_name,
                "score_variant": mode_label,
                "shrinkage_m": m_val,
                "avg_seed_zero_mask_fraction": round(float(np.mean(zero_fracs)), 4),
                **stab_res["summary"],
            }
            summary_rows.append(sum_row)
            p_df = stab_res["pairs_df"].copy()
            p_df.insert(0, "explainer", expl_name)
            p_df.insert(1, "score_variant", mode_label)
            pair_rows_all.extend(p_df.to_dict(orient="records"))

    return pd.DataFrame(summary_rows), pd.DataFrame(pair_rows_all), extra_meta


# ==============================================================================
# MODULE C — MICRO-TO-MACRO STRATIFICATION & SPATIAL BIAS AUDIT
# ==============================================================================


def _compute_player_spatial_features(graphs: list[Any], match_ids: set[int]) -> pd.DataFrame:
    """Tính tọa độ tấn công trung bình `player_mean_x` (m), `player_mean_y` từ node features x."""
    sums_x: dict[int, float] = defaultdict(float)
    sums_y: dict[int, float] = defaultdict(float)
    weights: dict[int, float] = defaultdict(float)
    poss_cnt: dict[int, int] = defaultdict(int)
    fw_cnt: dict[int, int] = defaultdict(int)

    for g in graphs:
        mid = int(getattr(g, "match_id", 0))
        if mid not in match_ids or not hasattr(g, "player_ids"):
            continue
        pids = g.player_ids.detach().cpu().numpy()
        x_np = g.x.detach().cpu().numpy()
        # node feature: [0..3]=GK/DF/MF/FW, [4]=mean_x (/120), [5]=mean_y (/80), [6]=n_made, [7]=n_recv
        for i, pid in enumerate(pids):
            p = int(pid)
            w = max(1.0, float(x_np[i, 6] + x_np[i, 7])) if x_np.shape[1] >= 8 else 1.0
            sums_x[p] += float(x_np[i, 4]) * 120.0 * w
            sums_y[p] += float(x_np[i, 5]) * 80.0 * w
            weights[p] += w
            poss_cnt[p] += 1
            if x_np.shape[1] >= 4 and x_np[i, 3] > 0.5:
                fw_cnt[p] += 1

    rows = []
    for p, w in weights.items():
        rows.append(
            {
                "player_id": p,
                "player_mean_x": round(sums_x[p] / max(1e-9, w), 3),
                "player_mean_y": round(sums_y[p] / max(1e-9, w), 3),
                "fw_role_share": round(fw_cnt[p] / max(1, poss_cnt[p]), 3),
            }
        )
    return pd.DataFrame(rows)


def run_module_c_micro_macro(
    graphs: list[Any],
    ab_ctx: dict[str, Any],
    tier4_extra: dict[str, Any] | None = None,
    tier4_cache_dir: Path = PROJECT_ROOT / "results" / "paper" / "tier4_seeds",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phân tầng n_possessions (Micro->Macro) + Spatial Bias Audit trên Set B sạch."""
    logger.info("\n" + "=" * 60)
    logger.info("[MODULE C] Phân tầng n_poss & Spatial Bias Audit trên Set B")
    logger.info("=" * 60)

    set_b_mids = sorted(ab_ctx["set_b_mids"])
    even_mids = set(set_b_mids[::2])
    odd_mids = set(set_b_mids[1::2])

    spatial_df = _compute_player_spatial_features(graphs, set(set_b_mids))
    ref_b = ab_ctx["ref_b"].drop_duplicates("player_id").copy()
    if "is_goalkeeper" not in ref_b.columns or "minutes_played" not in ref_b.columns:
        cols_m = [
            c
            for c in ["player_id", "minutes_played", "is_goalkeeper"]
            if c not in ref_b.columns or c == "player_id"
        ]
        ref_b = pd.merge(
            ref_b,
            ab_ctx["minutes_b"][cols_m].drop_duplicates("player_id"),
            on="player_id",
            how="inner",
        )
    base_pop = ref_b[
        (~ref_b["is_goalkeeper"].fillna(False)) & (ref_b["minutes_played"] >= 90.0)
    ].copy()
    base_pop = pd.merge(base_pop, spatial_df, on="player_id", how="left")

    # Thu thập danh sách nguồn XAI sạch trên Set A / Set B
    sources: list[tuple[str, Path, Path | None]] = []
    for expl in ["gnn_explainer", "pg_explainer", "last_edge", "edge_gradient", "progressive_pass"]:
        p_a = (
            PROJECT_ROOT
            / "results"
            / "xai"
            / "paper_clean"
            / expl
            / "set_a"
            / "player_importance_set_a.parquet"
        )
        p_b = (
            PROJECT_ROOT
            / "results"
            / "xai"
            / "paper_clean"
            / expl
            / "set_b"
            / "player_importance_set_b.parquet"
        )
        if p_b.exists():
            sources.append((expl, p_b, p_a if p_a.exists() else None))

    # Nếu PGExplainer có seed khác (trong Tier 4) không bị zero-collapse hoàn toàn, bổ sung đối chứng
    seed_zeros: dict[str, float] = {}
    if tier4_extra and "pg_explainer" in tier4_extra:
        seed_zeros = tier4_extra["pg_explainer"].get("seed_zero_mask_fractions", {})
    elif (tier4_cache_dir / "pg_explainer").exists():
        for m_path in sorted((tier4_cache_dir / "pg_explainer").glob("seed_*/meta.json")):
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            if "seed" in m_data and "zero_mask_fraction" in m_data:
                seed_zeros[str(m_data["seed"])] = float(m_data["zero_mask_fraction"])

    if seed_zeros:
        best_non_col = sorted(
            [(int(s), float(zf)) for s, zf in seed_zeros.items() if zf is not None and zf < 0.99],
            key=lambda x: x[1],
        )
        if best_non_col and best_non_col[0][0] != 42:
            best_s = best_non_col[0][0]
            p_b_alt = (
                tier4_cache_dir
                / "pg_explainer"
                / f"seed_{best_s}"
                / "player_importance_set_b.parquet"
            )
            p_a_ref = (
                PROJECT_ROOT
                / "results"
                / "xai"
                / "paper_clean"
                / "pg_explainer"
                / "set_a"
                / "player_importance_set_a.parquet"
            )
            if p_b_alt.exists():
                sources.append(
                    (
                        f"pg_explainer_noncollapsed_s{best_s}",
                        p_b_alt,
                        p_a_ref if p_a_ref.exists() else None,
                    )
                )

    bins = [
        ("10-29", 10, 29),
        ("30-50", 30, 50),
        ("51-100", 51, 100),
        ("101-200", 101, 200),
        (">200", 201, 100000),
        (">100_combined", 101, 100000),
    ]

    strat_rows: list[dict[str, Any]] = []
    spatial_rows: list[dict[str, Any]] = []

    for label, p_b_path, p_a_path in sources:
        raw_b = pd.read_parquet(p_b_path)
        mu_a = None
        if p_a_path is not None and p_a_path.exists():
            raw_a = pd.read_parquet(p_a_path)
            shr_a = apply_xai_shrinkage(raw_a, shrinkage_m=20.0, min_possessions=30)
            mu_a = shr_a.attrs.get("mu_global")

        # Tạo bảng cầu thủ có min_possessions=10 để có thể quan sát luôn bin [10-29] và >=30
        shr_m20 = apply_xai_shrinkage(
            raw_b, shrinkage_m=20.0, min_possessions=10, global_mean_override=mu_a
        )
        shr_m0 = apply_xai_shrinkage(raw_b, shrinkage_m=0.0, min_possessions=10)

        h_even_m20 = apply_xai_shrinkage(
            raw_b[raw_b["match_id"].isin(even_mids)],
            shrinkage_m=20.0,
            min_possessions=5,
            global_mean_override=mu_a,
        )
        h_odd_m20 = apply_xai_shrinkage(
            raw_b[raw_b["match_id"].isin(odd_mids)],
            shrinkage_m=20.0,
            min_possessions=5,
            global_mean_override=mu_a,
        )
        h_even_m0 = apply_xai_shrinkage(
            raw_b[raw_b["match_id"].isin(even_mids)], shrinkage_m=0.0, min_possessions=5
        )
        h_odd_m0 = apply_xai_shrinkage(
            raw_b[raw_b["match_id"].isin(odd_mids)], shrinkage_m=0.0, min_possessions=5
        )

        for m_label, df_full, df_ev, df_od in [
            ("shrunk_m20", shr_m20, h_even_m20, h_odd_m20),
            ("unshrunk_m0", shr_m0, h_even_m0, h_odd_m0),
        ]:
            merged = pd.merge(
                base_pop,
                df_full[["player_id", "n_possessions", "mean_importance"]].rename(
                    columns={"mean_importance": "xai_score"}
                ),
                on="player_id",
                how="inner",
            )
            half_m = pd.merge(
                df_ev[["player_id", "mean_importance"]].rename(
                    columns={"mean_importance": "xai_even"}
                ),
                df_od[["player_id", "mean_importance"]].rename(
                    columns={"mean_importance": "xai_odd"}
                ),
                on="player_id",
                how="inner",
            )
            merged = pd.merge(merged, half_m, on="player_id", how="left")

            for bin_name, lo, hi in bins:
                sub = merged[
                    (merged["n_possessions"] >= lo) & (merged["n_possessions"] <= hi)
                ].copy()
                if len(sub) < 5:
                    continue
                sh_sub = sub[["xai_even", "xai_odd"]].dropna()
                if (
                    len(sh_sub) >= 5
                    and np.ptp(sh_sub["xai_even"]) > 1e-12
                    and np.ptp(sh_sub["xai_odd"]) > 1e-12
                ):
                    sh_sp = float(spearmanr(sh_sub["xai_even"], sh_sub["xai_odd"])[0])
                    sb_rel = (2.0 * sh_sp / (1.0 + sh_sp)) if (1.0 + sh_sp) > 1e-9 else 0.0
                else:
                    sh_sp, sb_rel = 0.0, 0.0

                def _sp(col: str) -> float:
                    if (
                        col not in sub.columns
                        or np.ptp(sub["xai_score"]) < 1e-12
                        or np.ptp(sub[col]) < 1e-12
                    ):
                        return 0.0
                    v = float(spearmanr(sub["xai_score"], sub[col])[0])
                    return 0.0 if np.isnan(v) else v

                strat_rows.append(
                    {
                        "explainer": label,
                        "shrinkage_mode": m_label,
                        "n_poss_bin": bin_name,
                        "n_players": int(len(sub)),
                        "n_split_half_pairs": int(len(sh_sub)),
                        "split_half_spearman": round(sh_sp, 4),
                        "spearman_brown_rel": round(sb_rel, 4),
                        "spearman_xt90": round(_sp("xt_per_90"), 4),
                        "spearman_xa90": round(_sp("xA_per_90"), 4),
                        "spearman_kp90": round(_sp("key_passes_per_90"), 4),
                    }
                )

            # Spatial Bias Audit trên quần thể đủ chuẩn (n_poss >= 30)
            qual = merged[merged["n_possessions"] >= 30].copy()
            sp_audit = compute_spatial_bias_audit(
                qual, xai_col="xai_score", spatial_col="player_mean_x"
            )
            spatial_rows.append(
                {
                    "explainer": label,
                    "shrinkage_mode": m_label,
                    **sp_audit,
                }
            )

    return pd.DataFrame(strat_rows), pd.DataFrame(spatial_rows)


# ==============================================================================
# MODULE V / M5 / P — VALIDATION DEV, 5-SEED OFFICIAL MPNN, MULTI-PERTURBATION
# ==============================================================================

CANONICAL_EXPLAINERS: tuple[str, ...] = (
    "gnn_explainer",
    "pg_explainer",
    "edge_gradient",
    "progressive_pass",
    "last_edge",
    "random",
)


def _worker_sparsity_curves_chunk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker song song tính đường cong Sparsity-Fidelity cho bộ official_test."""
    from xai_football.xai.metrics import compute_sparsity_fidelity_curve

    torch.set_num_threads(1)
    model = build_gnn_model(
        payload["model_cfg"],
        node_in_dim=payload["node_in_dim"],
        edge_in_dim=payload["edge_in_dim"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(torch.device("cpu"))
    model.eval()

    rows: list[dict[str, Any]] = []
    for g, expl_name, edge_mask in payload["items"]:
        num_edges = int(g.edge_index.shape[1]) if g.edge_index is not None else 0
        if num_edges <= 1:
            continue
        mid = int(getattr(g, "match_id", 0))
        pid = int(getattr(g, "possession_id", 0))
        for pt in compute_sparsity_fidelity_curve(model, g, edge_mask, device="cpu"):
            rows.append({"match_id": mid, "possession_id": pid, "explainer": expl_name, **pt})
    return rows


def _worker_perturbation_eval(payload: dict[str, Any]) -> pd.DataFrame:
    """Worker chạy kiểm định bền vững đa nhiễu cho 1 checkpoint × 1 explainer."""
    from xai_football.xai.reliability import evaluate_multi_perturbation_reliability

    torch.set_num_threads(1)
    ckpt_seed = int(payload["ckpt_seed"])
    eval_seed = int(payload["eval_seed"])
    seed_everything(eval_seed)

    model = _load_mpnn_from_checkpoint(
        Path(payload["ckpt_path"]),
        payload["model_cfg"],
        payload["node_in_dim"],
        payload["edge_in_dim"],
        "cpu",
    )
    expl_name = str(payload["explainer_name"])
    xai_cfg = copy.deepcopy(payload["xai_cfg"])
    expl_obj = build_explainer(
        expl_name, model=model, xai_cfg=xai_cfg, device="cpu", seed=eval_seed
    )
    if isinstance(expl_obj, FootballPGExplainer):
        expl_obj.train_on_graphs(payload["train_graphs"], max_graphs=len(payload["train_graphs"]))

    df = evaluate_multi_perturbation_reliability(
        model=model,
        explainer_builders={expl_name: expl_obj},
        graphs=payload["eval_graphs"],
        modes=tuple(payload["modes"]),
        n_repeats=int(payload["n_repeats"]),
        seed=int(payload["pert_seed"]),
        node_noise_std=float(payload["node_noise_std"]),
        coord_noise_std=float(payload["coord_noise_std"]),
        edge_noise_std=float(payload["edge_noise_std"]),
        device="cpu",
    )
    df.insert(0, "scope", str(payload["scope"]))
    df.insert(1, "checkpoint_seed", ckpt_seed)
    return df


def _get_5seed_mpnn_metadata(seeds: list[int]) -> tuple[list[dict[str, Any]], int]:
    """Đọc 5 checkpoint MPNN chính thức tại models/paper_mpnn_5seed/ và chọn seed Validation cao nhất."""
    ckpt_metas: list[dict[str, Any]] = []
    for s in seeds:
        ckpt_dir = PROJECT_ROOT / "models" / "paper_mpnn_5seed" / str(s)
        ckpt_path = ckpt_dir / "best_model.pt"
        manifest_path = ckpt_dir / "run_manifest.json"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Thiếu checkpoint MPNN chính thức cho seed {s} tại {ckpt_path}."
            )
        val_m, test_m = {}, {}
        if manifest_path.exists():
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            val_m = m_data.get("validation_metrics", m_data.get("val_metrics", {}))
            test_m = m_data.get("test_metrics", {})
        ckpt_metas.append(
            {
                "seed": int(s),
                "ckpt_path": ckpt_path,
                "sha256": compute_file_sha256(ckpt_path),
                "val_auc_pr": float(val_m.get("auc_pr", 0.0)),
                "val_auc_roc": float(val_m.get("auc_roc", 0.0)),
                "val_brier": float(val_m.get("brier_score", val_m.get("brier", 0.0))),
                "test_auc_pr": float(test_m.get("auc_pr", 0.0)),
            }
        )

    # Chọn mô hình đại diện chỉ dựa trên Validation AUC-PR (không dùng Test)
    best_meta = max(ckpt_metas, key=lambda item: item["val_auc_pr"])
    return ckpt_metas, int(best_meta["seed"])


def _summarize_eval_df(
    df_eval: pd.DataFrame,
    gate_d17: dict[str, Any],
    adebayo_map: dict[str, dict[str, Any]] | None = None,
    explainers: tuple[str, ...] | list[str] = CANONICAL_EXPLAINERS,
) -> pd.DataFrame:
    """Tổng hợp độ đo XAI và Gate D17 cho tập dòng theo từng đồ thị."""
    rows: list[dict[str, Any]] = []
    adb_lookup = adebayo_map or {}
    for expl in explainers:
        sub = df_eval[df_eval["explainer"] == expl]
        if sub.empty:
            continue
        d17 = gate_d17.get(expl, {})
        adb = adb_lookup.get(expl, {})
        stab_vals = sub["stability"].dropna() if "stability" in sub else pd.Series([], dtype=float)
        row = {
            "explainer": expl,
            "n_graphs": int(len(sub)),
            "fidelity_plus_mean": round(float(sub["fidelity_plus"].mean()), 4),
            "fidelity_plus_std": (
                round(float(sub["fidelity_plus"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
            ),
            "fidelity_minus_mean": round(float(sub["fidelity_minus"].mean()), 4),
            "fidelity_minus_std": (
                round(float(sub["fidelity_minus"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
            ),
            "delta_fidelity_mean": round(
                float((sub["fidelity_plus"] - sub["fidelity_minus"]).mean()), 4
            ),
            "sparsity_mean": round(float(sub["sparsity"].mean()), 4),
            "deletion_auc_mean": round(float(sub["deletion_auc"].mean()), 4),
            "insertion_auc_mean": round(float(sub["insertion_auc"].mean()), 4),
            "stability_mean": round(float(stab_vals.mean()), 4) if len(stab_vals) > 0 else None,
            "zero_mask_fraction": (
                round(float(sub["is_zero_collapsed"].mean()), 4)
                if "is_zero_collapsed" in sub
                else 0.0
            ),
            "mean_max_mask": (
                round(float(sub["max_edge_importance"].mean()), 4)
                if "max_edge_importance" in sub
                else None
            ),
            "gate_d17_delta_fid_diff": d17.get("mean_paired_diff") if expl != "random" else 0.0,
            "gate_d17_ci_lo": d17.get("ci_lower") if expl != "random" else None,
            "gate_d17_ci_hi": d17.get("ci_upper") if expl != "random" else None,
            "gate_d17_status": (
                "REF"
                if expl == "random"
                else ("PASS" if d17.get("gate_d17_pass", False) else "FAIL")
            ),
        }
        if adb:
            row["adebayo_mask_cosine"] = adb.get("mask_cosine_sim")
            row["adebayo_mask_spearman"] = adb.get("mask_spearman_sim")
            row["adebayo_delta_fid_drop"] = adb.get("delta_fid_drop")
        rows.append(row)
    return pd.DataFrame(rows)


def run_module_v_validation_dev(
    model_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    train_graphs_all: list[Any],
    val_graphs_all: list[Any],
    seeds: list[int],
    workers: int = 8,
    n_val_graphs: int = 200,
) -> pd.DataFrame:
    """Module V — XAI Development trên Validation: chọn mô hình GNN theo Val và khóa cấu hình explainer."""
    logger.info("\n" + "=" * 60)
    logger.info(
        "[MODULE V] XAI Development trên Validation (%d đồ thị, không chạm Test)", n_val_graphs
    )
    logger.info("=" * 60)

    val_cmp_path = PROJECT_ROOT / "results" / "tables" / "official" / "val_model_comparison.csv"
    val_leader = "mpnn"
    val_leader_auc = None
    if val_cmp_path.exists():
        vc_df = pd.read_csv(val_cmp_path)
        gnn_vc = vc_df[
            vc_df["model"].astype(str).str.lower().str.contains("mpnn|graphsage|gatv2|gcn")
        ]
        auc_col = (
            "val_auc_pr_mean"
            if "val_auc_pr_mean" in gnn_vc.columns
            else ("auc_pr" if "auc_pr" in gnn_vc.columns else "")
        )
        if not gnn_vc.empty and auc_col:
            top_row = gnn_vc.sort_values(auc_col, ascending=False).iloc[0]
            val_leader = str(top_row["model"]).split()[0].lower()
            val_leader_auc = float(top_row[auc_col])
            logger.info(
                "[Module V] Xác nhận GNN dẫn đầu Validation: %s (%s=%.4f)",
                val_leader,
                auc_col,
                val_leader_auc,
            )

    ckpt_metas, best_val_seed = _get_5seed_mpnn_metadata(seeds)
    ref_meta = next(m for m in ckpt_metas if m["seed"] == best_val_seed)
    logger.info(
        "[Module V] Chọn checkpoint đại diện theo Validation AUC-PR: seed=%d (val_auc_pr=%.4f, sha=%s)",
        best_val_seed,
        ref_meta["val_auc_pr"],
        ref_meta["sha256"][:12],
    )

    samp_cfg = xai_cfg.get("sampling", {})
    eval_seed = int(samp_cfg.get("seed", 42))
    sample_g = val_graphs_all[0]
    node_in_dim = int(sample_g.x.shape[1])
    edge_in_dim = (
        int(sample_g.edge_attr.shape[1]) if getattr(sample_g, "edge_attr", None) is not None else 12
    )
    val_model = _load_mpnn_from_checkpoint(
        ref_meta["ckpt_path"], model_cfg, node_in_dim, edge_in_dim, "cpu"
    )

    val_sample = stratified_sample(
        val_graphs_all,
        n_pos=n_val_graphs // 2,
        n_neg=n_val_graphs - (n_val_graphs // 2),
        seed=eval_seed,
        min_edges=int(xai_cfg.get("min_edges", 4)),
    )
    pg_train_samples = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )
    train_500 = stratified_sample(
        train_graphs_all,
        n_pos=pg_train_samples // 2,
        n_neg=pg_train_samples - (pg_train_samples // 2),
        seed=eval_seed,
        min_edges=int(xai_cfg.get("min_edges", 4)),
    )

    all_rows: list[dict[str, Any]] = []
    for expl in ["gnn_explainer", "edge_gradient", "progressive_pass", "last_edge", "random"]:
        w = workers if expl in ("gnn_explainer", "edge_gradient") else 1
        rows = _run_parallel_explain(
            expl,
            val_model,
            model_cfg,
            xai_cfg,
            val_sample,
            seed=eval_seed,
            workers=w,
            compute_metrics=True,
            store_masks=False,
            n_stab_samples=min(50, len(val_sample)),
            n_stab_repeats=3,
            noise_std=float(xai_cfg.get("stability", {}).get("noise_std", 0.01)),
        )
        all_rows.extend(rows)

    # Hai cấu hình PGExplainer trên Train -> đánh giá Validation để kiểm định độ bão hòa mask trước khi khóa
    pg_variants = [
        ("pg_explainer", "locked_config", copy.deepcopy(xai_cfg), "canonical_lr0.003_ep30"),
    ]
    alt_cfg = copy.deepcopy(xai_cfg)
    alt_cfg.setdefault("explainers", {}).setdefault("pg_explainer", {})["lr"] = 0.001
    alt_cfg["explainers"]["pg_explainer"]["epochs"] = 50
    pg_variants.append(
        ("pg_explainer_lr001_ep50", "dev_ablation", alt_cfg, "sensitivity_lr0.001_ep50")
    )

    state_dict = {k: v.detach().cpu() for k, v in val_model.state_dict().items()}
    pg_payloads = [
        {
            "seed": eval_seed,
            "ckpt_seed": best_val_seed,
            "model_cfg": model_cfg,
            "xai_cfg": cfg_v,
            "state_dict": state_dict,
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "train_graphs": train_500,
            "eval_graphs": val_sample,
            "collect_players": False,
            "compute_metrics": True,
            "n_stab_samples": min(50, len(val_sample)),
            "n_stab_repeats": 3,
            "noise_std": float(xai_cfg.get("stability", {}).get("noise_std", 0.01)),
            "explainer_label": label_v,
        }
        for label_v, _, cfg_v, _ in pg_variants
    ]
    with ProcessPoolExecutor(max_workers=min(len(pg_payloads), workers)) as ex:
        pg_outs = list(ex.map(_worker_train_and_eval_pg_seed, pg_payloads))
    for p_out in pg_outs:
        all_rows.extend(p_out["metric_rows"])

    df_val = pd.DataFrame(all_rows)
    canon_gate = compute_gate_d17_cluster_bootstrap(
        df_val[df_val["explainer"].isin(CANONICAL_EXPLAINERS)].copy(),
        n_bootstraps=1000,
        seed=42,
    )
    alt_gate = compute_gate_d17_cluster_bootstrap(
        df_val[df_val["explainer"].isin(["pg_explainer_lr001_ep50", "random"])].copy(),
        n_bootstraps=1000,
        seed=42,
    )
    merged_gate = {**canon_gate, **alt_gate}

    expl_seq = list(CANONICAL_EXPLAINERS) + ["pg_explainer_lr001_ep50"]
    summary_df = _summarize_eval_df(df_val, merged_gate, explainers=expl_seq)
    variant_meta = {
        "gnn_explainer": ("locked_config", "epochs=50,lr=0.02,phenomenon"),
        "pg_explainer": ("locked_config", "epochs=30,lr=0.003,train=500"),
        "pg_explainer_lr001_ep50": ("dev_ablation", "epochs=50,lr=0.001,train=500"),
        "edge_gradient": ("locked_config", "L2_grad_edge_attr"),
        "progressive_pass": ("locked_config", "end_x_minus_start_x"),
        "last_edge": ("locked_config", "last_pass_indicator"),
        "random": ("reference_baseline", "uniform_5runs"),
    }
    summary_df.insert(1, "role", summary_df["explainer"].map(lambda e: variant_meta[e][0]))
    summary_df.insert(2, "config_spec", summary_df["explainer"].map(lambda e: variant_meta[e][1]))
    summary_df["val_gnn_leader"] = val_leader
    summary_df["val_leader_auc_pr"] = val_leader_auc
    summary_df["val_ref_ckpt_seed"] = best_val_seed
    summary_df["val_ref_auc_pr"] = round(ref_meta["val_auc_pr"], 4)
    summary_df["n_pg_train_graphs"] = len(train_500)
    return summary_df


def run_module_m5_official_5seed(
    model_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    train_graphs_all: list[Any],
    test_graphs_all: list[Any],
    seeds: list[int],
    out_dir: Path,
    workers: int = 8,
    n_adebayo_graphs: int = 1222,
) -> dict[str, Any]:
    """Module M5 — Official XAI Test & Adebayo qua toàn bộ 5 checkpoint MPNN chính thức (1.222 đồ thị EPL Test)."""
    logger.info("\n" + "=" * 60)
    logger.info("[MODULE M5] Đánh giá XAI chính thức trên 5 MPNN checkpoints (%s)", seeds)
    logger.info("=" * 60)

    ckpt_metas, best_val_seed = _get_5seed_mpnn_metadata(seeds)
    samp_cfg = xai_cfg.get("sampling", {})
    o_cfg = samp_cfg.get("official", {})
    n_pos = int(o_cfg.get("n_pos", 750))
    n_neg = int(o_cfg.get("n_neg", 750))
    eval_seed = int(samp_cfg.get("seed", 42))
    min_edges = int(xai_cfg.get("min_edges", 4))

    eval_1222 = stratified_sample(
        test_graphs_all, n_pos=n_pos, n_neg=n_neg, seed=eval_seed, min_edges=min_edges
    )
    pg_train_samples = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )
    train_500 = stratified_sample(
        train_graphs_all,
        n_pos=pg_train_samples // 2,
        n_neg=pg_train_samples - (pg_train_samples // 2),
        seed=eval_seed,
        min_edges=min_edges,
    )
    adebayo_graphs = stratified_sample(
        test_graphs_all,
        n_pos=n_adebayo_graphs // 2,
        n_neg=n_adebayo_graphs - (n_adebayo_graphs // 2),
        seed=eval_seed,
        min_edges=min_edges,
    )

    sample_g = eval_1222[0]
    node_in_dim = int(sample_g.x.shape[1])
    edge_in_dim = (
        int(sample_g.edge_attr.shape[1]) if getattr(sample_g, "edge_attr", None) is not None else 12
    )
    stab_cfg = xai_cfg.get("stability", {})
    n_stab = int(stab_cfg.get("n_samples", 100))
    n_rep = int(stab_cfg.get("n_repeats", 3))
    noise_std = float(stab_cfg.get("noise_std", 0.01))

    eval_keys = [
        (int(getattr(g, "match_id", 0)), int(getattr(g, "possession_id", 0))) for g in eval_1222
    ]
    adb_keys = [
        (int(getattr(g, "match_id", 0)), int(getattr(g, "possession_id", 0)))
        for g in adebayo_graphs
    ]
    reuse_eval_for_adb = eval_keys == adb_keys

    # 1. Huấn luyện & đánh giá PGExplainer song song trên cả 5 MPNN checkpoints (Eval + Adebayo)
    pg_eval_payloads = []
    pg_adb_payloads = []
    loaded_models: dict[int, torch.nn.Module] = {}
    rand_models: dict[int, torch.nn.Module] = {}

    for meta in ckpt_metas:
        s = int(meta["seed"])
        m_s = _load_mpnn_from_checkpoint(
            meta["ckpt_path"], model_cfg, node_in_dim, edge_in_dim, "cpu"
        )
        r_s = _randomize_model_parameters(m_s, seed=999 + s)
        loaded_models[s] = m_s
        rand_models[s] = r_s
        sd_tr = {k: v.detach().cpu() for k, v in m_s.state_dict().items()}
        sd_rd = {k: v.detach().cpu() for k, v in r_s.state_dict().items()}
        pg_eval_payloads.append(
            {
                "seed": eval_seed,
                "ckpt_seed": s,
                "model_cfg": model_cfg,
                "xai_cfg": xai_cfg,
                "state_dict": sd_tr,
                "node_in_dim": node_in_dim,
                "edge_in_dim": edge_in_dim,
                "train_graphs": train_500,
                "eval_graphs": eval_1222,
                "collect_players": False,
                "compute_metrics": True,
                "n_stab_samples": (n_stab if s == best_val_seed else 0),
                "n_stab_repeats": n_rep,
                "noise_std": noise_std,
                "explainer_label": "pg_explainer",
            }
        )
        if not reuse_eval_for_adb:
            pg_adb_payloads.append(
                {
                    "seed": eval_seed,
                    "ckpt_seed": s,
                    "model_cfg": model_cfg,
                    "xai_cfg": xai_cfg,
                    "state_dict": sd_tr,
                    "node_in_dim": node_in_dim,
                    "edge_in_dim": edge_in_dim,
                    "train_graphs": train_500,
                    "eval_graphs": adebayo_graphs,
                    "collect_players": False,
                    "compute_metrics": True,
                    "n_stab_samples": 0,
                    "explainer_label": "pg_explainer",
                }
            )
        pg_adb_payloads.append(
            {
                "seed": eval_seed,
                "ckpt_seed": -s,  # Đánh dấu bản randomized weights của seed s
                "model_cfg": model_cfg,
                "xai_cfg": xai_cfg,
                "state_dict": sd_rd,
                "node_in_dim": node_in_dim,
                "edge_in_dim": edge_in_dim,
                "train_graphs": train_500,
                "eval_graphs": adebayo_graphs,
                "collect_players": False,
                "compute_metrics": True,
                "n_stab_samples": 0,
                "explainer_label": "pg_explainer",
            }
        )

    logger.info("[M5] Đang chạy PGExplainer qua %d MPNN checkpoints song song...", len(ckpt_metas))
    with ProcessPoolExecutor(max_workers=min(len(pg_eval_payloads), workers)) as ex:
        pg_eval_by_seed = {
            int(r["ckpt_seed"]): r for r in ex.map(_worker_train_and_eval_pg_seed, pg_eval_payloads)
        }
    with ProcessPoolExecutor(max_workers=min(len(pg_adb_payloads), workers)) as ex:
        pg_adb_all = {
            int(r["ckpt_seed"]): r for r in ex.map(_worker_train_and_eval_pg_seed, pg_adb_payloads)
        }

    # 2. Chạy đủ 6 explainers & Adebayo trên từng checkpoint trong 5 seeds
    per_ckpt_rows: list[dict[str, Any]] = []
    adebayo_seed_rows: list[dict[str, Any]] = []
    raw_eval_cache_rows: list[dict[str, Any]] = []
    raw_adb_cache_rows: list[dict[str, Any]] = []
    masks_by_expl_seed: dict[str, dict[int, list[np.ndarray]]] = {
        e: {} for e in CANONICAL_EXPLAINERS
    }
    ref_df_rows: list[dict[str, Any]] = []
    ref_masks: dict[str, list[np.ndarray]] = {}

    for meta in ckpt_metas:
        s = int(meta["seed"])
        m_s = loaded_models[s]
        r_s = rand_models[s]
        logger.info(
            "[M5 — Seed %d] Đánh giá 6 explainers trên %d đồ thị Test + Adebayo (%d đồ thị)...",
            s,
            len(eval_1222),
            len(adebayo_graphs),
        )

        seed_eval_rows: list[dict[str, Any]] = []
        n_s_stab = n_stab if s == best_val_seed else 0
        for expl in ["gnn_explainer", "edge_gradient", "progressive_pass", "last_edge", "random"]:
            w = workers if expl in ("gnn_explainer", "edge_gradient") else 1
            rows = _run_parallel_explain(
                expl,
                m_s,
                model_cfg,
                xai_cfg,
                eval_1222,
                seed=eval_seed,
                workers=w,
                compute_metrics=True,
                store_masks=True,
                n_stab_samples=n_s_stab,
                n_stab_repeats=n_rep,
                noise_std=noise_std,
            )
            masks_by_expl_seed[expl][s] = [r.pop("edge_mask") for r in rows]
            seed_eval_rows.extend(rows)

        pg_out = pg_eval_by_seed[s]
        masks_by_expl_seed["pg_explainer"][s] = pg_out["masks"]
        seed_eval_rows.extend(pg_out["metric_rows"])

        if s == best_val_seed:
            ref_df_rows = seed_eval_rows
            ref_masks = {expl: masks_by_expl_seed[expl][s] for expl in CANONICAL_EXPLAINERS}

        df_seed = pd.DataFrame(seed_eval_rows)
        raw_eval_cache_rows.extend(df_seed.assign(ckpt_seed=s).to_dict("records"))
        gate_s = compute_gate_d17_cluster_bootstrap(df_seed, n_bootstraps=1000, seed=42)

        # Adebayo cho checkpoint s (tái sử dụng kết quả trained khi adebayo_graphs == eval_1222)
        eval_rows_by_expl: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if reuse_eval_for_adb:
            for row_item in seed_eval_rows:
                eval_rows_by_expl[str(row_item["explainer"])].append(row_item)

        adb_map_s: dict[str, dict[str, Any]] = {}
        for expl in [
            "gnn_explainer",
            "pg_explainer",
            "edge_gradient",
            "progressive_pass",
            "last_edge",
        ]:
            if expl == "pg_explainer":
                tr_src = pg_eval_by_seed[s] if reuse_eval_for_adb else pg_adb_all[s]
                res_tr = [
                    {"edge_mask": m, **mr}
                    for m, mr in zip(tr_src["masks"], tr_src["metric_rows"], strict=True)
                ]
                res_rd = [
                    {"edge_mask": m, **mr}
                    for m, mr in zip(
                        pg_adb_all[-s]["masks"], pg_adb_all[-s]["metric_rows"], strict=True
                    )
                ]
            else:
                w = workers if expl in ("gnn_explainer", "edge_gradient") else 1
                if reuse_eval_for_adb:
                    res_tr = [
                        {"edge_mask": mk, **mr}
                        for mk, mr in zip(
                            masks_by_expl_seed[expl][s], eval_rows_by_expl[expl], strict=True
                        )
                    ]
                else:
                    res_tr = _run_parallel_explain(
                        expl,
                        m_s,
                        model_cfg,
                        xai_cfg,
                        adebayo_graphs,
                        seed=eval_seed,
                        workers=w,
                        compute_metrics=True,
                        store_masks=True,
                        n_stab_samples=0,
                    )
                res_rd = _run_parallel_explain(
                    expl,
                    r_s,
                    model_cfg,
                    xai_cfg,
                    adebayo_graphs,
                    seed=eval_seed,
                    workers=w,
                    compute_metrics=True,
                    store_masks=True,
                    n_stab_samples=0,
                )
            sims = [
                compute_mask_pair_similarity(a["edge_mask"], b["edge_mask"])
                for a, b in zip(res_tr, res_rd, strict=True)
            ]
            for a_r, b_r, sm in zip(res_tr, res_rd, sims, strict=True):
                df_tr_i = float(a_r["fidelity_plus"] - a_r["fidelity_minus"])
                df_rd_i = float(b_r["fidelity_plus"] - b_r["fidelity_minus"])
                raw_adb_cache_rows.append(
                    {
                        "ckpt_seed": s,
                        "explainer": expl,
                        "match_id": int(a_r["match_id"]),
                        "possession_id": int(a_r["possession_id"]),
                        "mask_cosine_sim": float(sm["cosine"]),
                        "mask_spearman_sim": float(sm["spearman"]),
                        "mask_jaccard_topk": float(sm["jaccard"]),
                        "trained_delta_fid": df_tr_i,
                        "randomized_delta_fid": df_rd_i,
                        "delta_fid_drop": df_tr_i - df_rd_i,
                    }
                )
            tr_fp = float(np.mean([r["fidelity_plus"] for r in res_tr]))
            rd_fp = float(np.mean([r["fidelity_plus"] for r in res_rd]))
            tr_dfid = float(np.mean([r["fidelity_plus"] - r["fidelity_minus"] for r in res_tr]))
            rd_dfid = float(np.mean([r["fidelity_plus"] - r["fidelity_minus"] for r in res_rd]))
            adb_row = {
                "ckpt_seed": s,
                "explainer": expl,
                "n_graphs": len(adebayo_graphs),
                "mask_cosine_sim": round(float(np.mean([item["cosine"] for item in sims])), 4),
                "mask_spearman_sim": round(float(np.mean([item["spearman"] for item in sims])), 4),
                "mask_jaccard_topk": round(float(np.mean([item["jaccard"] for item in sims])), 4),
                "trained_fidelity_plus": round(tr_fp, 4),
                "randomized_fidelity_plus": round(rd_fp, 4),
                "fidelity_plus_drop": round(tr_fp - rd_fp, 4),
                "trained_delta_fid": round(tr_dfid, 4),
                "randomized_delta_fid": round(rd_dfid, 4),
                "delta_fid_drop": round(tr_dfid - rd_dfid, 4),
            }
            adebayo_seed_rows.append(adb_row)
            adb_map_s[expl] = adb_row

        sum_s = _summarize_eval_df(df_seed, gate_s, adebayo_map=adb_map_s)
        sum_s.insert(0, "ckpt_seed", s)
        sum_s.insert(1, "checkpoint_sha256", meta["sha256"][:12])
        sum_s.insert(2, "val_auc_pr", round(meta["val_auc_pr"], 4))
        sum_s.insert(3, "test_auc_pr", round(meta["test_auc_pr"], 4))
        per_ckpt_rows.extend(sum_s.to_dict(orient="records"))

    by_ckpt_df = pd.DataFrame(per_ckpt_rows)
    save_atomic_csv(by_ckpt_df, out_dir / "xai_5seed_by_checkpoint.csv")

    # 3. Tổng hợp Adebayo 5-seed
    adb_all_df = pd.DataFrame(adebayo_seed_rows)
    adebayo_agg_rows: list[dict[str, Any]] = []
    adebayo_agg_map: dict[str, dict[str, Any]] = {}
    for expl in ["gnn_explainer", "pg_explainer", "edge_gradient", "progressive_pass", "last_edge"]:
        sub = adb_all_df[adb_all_df["explainer"] == expl]
        row_a = {
            "explainer": expl,
            "n_graphs": len(adebayo_graphs),
            "n_checkpoints": len(ckpt_metas),
            "mask_cosine_sim": round(float(sub["mask_cosine_sim"].mean()), 4),
            "mask_cosine_seed_std": (
                round(float(sub["mask_cosine_sim"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
            ),
            "mask_spearman_sim": round(float(sub["mask_spearman_sim"].mean()), 4),
            "mask_jaccard_topk": round(float(sub["mask_jaccard_topk"].mean()), 4),
            "trained_fidelity_plus": round(float(sub["trained_fidelity_plus"].mean()), 4),
            "randomized_fidelity_plus": round(float(sub["randomized_fidelity_plus"].mean()), 4),
            "fidelity_plus_drop": round(float(sub["fidelity_plus_drop"].mean()), 4),
            "trained_delta_fid": round(float(sub["trained_delta_fid"].mean()), 4),
            "randomized_delta_fid": round(float(sub["randomized_delta_fid"].mean()), 4),
            "delta_fid_drop": round(float(sub["delta_fid_drop"].mean()), 4),
            "delta_fid_drop_seed_std": (
                round(float(sub["delta_fid_drop"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
            ),
        }
        adebayo_agg_rows.append(row_a)
        adebayo_agg_map[expl] = row_a
    adebayo_df = pd.DataFrame(adebayo_agg_rows)
    save_atomic_csv(adebayo_df, out_dir / "xai_parameter_randomization.csv")

    # 4. Tính Cross-seed Mask Similarity qua cả 1.222 đồ thị Test cho từng explainer
    cross_seed_sim: dict[str, dict[str, float]] = {}
    seed_list = [int(m["seed"]) for m in ckpt_metas]
    for expl in CANONICAL_EXPLAINERS:
        cos_l, sp_l, jac_l = [], [], []
        for i, s1 in enumerate(seed_list):
            for s2 in seed_list[i + 1 :]:
                for m1, m2 in zip(
                    masks_by_expl_seed[expl][s1], masks_by_expl_seed[expl][s2], strict=True
                ):
                    sim = compute_mask_pair_similarity(m1, m2)
                    cos_l.append(sim["cosine"])
                    sp_l.append(sim["spearman"])
                    jac_l.append(sim["jaccard"])
        cross_seed_sim[expl] = {
            "cosine": round(float(np.mean(cos_l)), 4) if cos_l else 0.0,
            "spearman": round(float(np.mean(sp_l)), 4) if sp_l else 0.0,
            "jaccard": round(float(np.mean(jac_l)), 4) if jac_l else 0.0,
        }

    # 5. Tổng hợp bảng 5-seed chính thức (giữ tương thích cột make_tables/make_figures + bổ sung *_seed_std)
    ref_df = pd.DataFrame(ref_df_rows)
    gate_ref = compute_gate_d17_cluster_bootstrap(ref_df, n_bootstraps=1000, seed=42)
    ref_summary_df = _summarize_eval_df(ref_df, gate_ref, adebayo_map=adebayo_agg_map)
    ref_map = {str(r["explainer"]): r for r in ref_summary_df.to_dict(orient="records")}

    agg_rows: list[dict[str, Any]] = []
    for expl in CANONICAL_EXPLAINERS:
        sub = by_ckpt_df[by_ckpt_df["explainer"] == expl]
        ref_r = ref_map[expl]
        adb_r = adebayo_agg_map.get(expl, {})
        cs = cross_seed_sim[expl]
        if expl == "random":
            d17_status = "REF"
            pass_rate = None
        else:
            pass_rate = round(float((sub["gate_d17_status"] == "PASS").mean()), 4)
            d17_status = "PASS" if pass_rate == 1.0 else ("PARTIAL" if pass_rate > 0.0 else "FAIL")

        agg_rows.append(
            {
                "explainer": expl,
                "n_graphs": len(eval_1222),
                "n_checkpoints": len(ckpt_metas),
                "ref_ckpt_seed": best_val_seed,
                "fidelity_plus_mean": round(float(sub["fidelity_plus_mean"].mean()), 4),
                "fidelity_plus_seed_std": (
                    round(float(sub["fidelity_plus_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
                ),
                "fidelity_plus_std": ref_r["fidelity_plus_std"],
                "fidelity_minus_mean": round(float(sub["fidelity_minus_mean"].mean()), 4),
                "fidelity_minus_seed_std": (
                    round(float(sub["fidelity_minus_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
                ),
                "fidelity_minus_std": ref_r["fidelity_minus_std"],
                "delta_fidelity_mean": round(float(sub["delta_fidelity_mean"].mean()), 4),
                "delta_fidelity_seed_std": (
                    round(float(sub["delta_fidelity_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
                ),
                "sparsity_mean": round(float(sub["sparsity_mean"].mean()), 4),
                "deletion_auc_mean": round(float(sub["deletion_auc_mean"].mean()), 4),
                "deletion_auc_seed_std": (
                    round(float(sub["deletion_auc_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
                ),
                "insertion_auc_mean": round(float(sub["insertion_auc_mean"].mean()), 4),
                "insertion_auc_seed_std": (
                    round(float(sub["insertion_auc_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
                ),
                "stability_mean": ref_r.get("stability_mean"),
                "zero_mask_fraction": round(float(sub["zero_mask_fraction"].mean()), 4),
                "zero_mask_fraction_seed_std": (
                    round(float(sub["zero_mask_fraction"].std(ddof=1)), 4) if len(sub) > 1 else 0.0
                ),
                "mean_max_mask": round(float(sub["mean_max_mask"].mean()), 4),
                "gate_d17_delta_fid_diff": (
                    round(float(sub["gate_d17_delta_fid_diff"].mean()), 4)
                    if expl != "random"
                    else 0.0
                ),
                "gate_d17_delta_fid_diff_seed_std": (
                    round(float(sub["gate_d17_delta_fid_diff"].std(ddof=1)), 4)
                    if (expl != "random" and len(sub) > 1)
                    else 0.0
                ),
                "gate_d17_ci_lo": (
                    round(float(sub["gate_d17_ci_lo"].mean()), 4) if expl != "random" else None
                ),
                "gate_d17_ci_hi": (
                    round(float(sub["gate_d17_ci_hi"].mean()), 4) if expl != "random" else None
                ),
                "gate_d17_pass_rate": pass_rate,
                "gate_d17_status": d17_status,
                "cross_seed_mask_cosine": cs["cosine"],
                "cross_seed_mask_spearman": cs["spearman"],
                "cross_seed_mask_jaccard": cs["jaccard"],
                "adebayo_mask_cosine": adb_r.get("mask_cosine_sim"),
                "adebayo_mask_spearman": adb_r.get("mask_spearman_sim"),
                "adebayo_delta_fid_drop": adb_r.get("delta_fid_drop"),
            }
        )

    d17_5seed_df = pd.DataFrame(agg_rows)
    save_atomic_csv(d17_5seed_df, out_dir / "xai_gate_d17_extended.csv")
    save_atomic_csv(d17_5seed_df, out_dir / "xai_5seed_summary.csv")

    cache_dir = out_dir / "xai_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if raw_eval_cache_rows:
        ev_c = pd.DataFrame(raw_eval_cache_rows)
        ev_c["delta_fidelity"] = ev_c["fidelity_plus"] - ev_c["fidelity_minus"]
        ev_c.to_parquet(cache_dir / "epl_5seed_per_graph.parquet", index=False)
    if raw_adb_cache_rows:
        pd.DataFrame(raw_adb_cache_rows).to_parquet(
            cache_dir / "epl_adebayo_per_graph.parquet", index=False
        )

    # 6. Làm mới bộ artifact official_test từ checkpoint đại diện Validation (seed 456)
    out_summary = _export_official_test_bundle(
        eval_1222=eval_1222,
        train_graphs_all=train_graphs_all,
        ref_meta=next(m for m in ckpt_metas if m["seed"] == best_val_seed),
        ref_model=loaded_models[best_val_seed],
        ref_df_rows=ref_df_rows,
        ref_masks=ref_masks,
        ckpt_metas=ckpt_metas,
        best_val_seed=best_val_seed,
        model_cfg=model_cfg,
        node_in_dim=node_in_dim,
        edge_in_dim=edge_in_dim,
        min_edges=min_edges,
        workers=workers,
    )

    return {
        "d17_df": d17_5seed_df,
        "by_ckpt_df": by_ckpt_df,
        "adebayo_df": adebayo_df,
        "checkpoints": out_summary["five_seed_checkpoints"],
        "val_selected_seed": best_val_seed,
    }


def _export_official_test_bundle(
    *,
    eval_1222: list[Any],
    train_graphs_all: list[Any] | None = None,
    ref_meta: dict[str, Any],
    ref_model: torch.nn.Module,
    ref_df_rows: list[dict[str, Any]],
    ref_masks: dict[str, list[np.ndarray]],
    ckpt_metas: list[dict[str, Any]],
    best_val_seed: int,
    model_cfg: dict[str, Any],
    node_in_dim: int,
    edge_in_dim: int,
    min_edges: int,
    workers: int = 8,
) -> dict[str, Any]:
    """Xuất bộ artifact official_test & xai_comparison_manifest.json từ checkpoint đại diện Validation."""
    from xai_football.xai.explainers import ExplanationResult
    from xai_football.xai.sampling import get_size_bucket, save_sample_manifest
    from xai_football.xai.subgraph import map_explanation_to_passes

    official_dir = PROJECT_ROOT / "results" / "xai" / "official" / "mpnn" / "official_test"
    official_dir.mkdir(parents=True, exist_ok=True)
    save_sample_manifest(eval_1222, official_dir / "sample_manifest.csv")

    ref_sd = {k: v.detach().cpu() for k, v in ref_model.state_dict().items()}
    exp_rows_off = []
    pass_dfs_off = []
    player_dfs_off = []
    by_graph_enriched = []
    row_lookup = {(r["explainer"], int(r["graph_index"])): r for r in ref_df_rows}

    for expl in CANONICAL_EXPLAINERS:
        for idx, g in enumerate(eval_1222):
            mask = np.asarray(ref_masks[expl][idx], dtype=np.float32)
            base_r = row_lookup[(expl, idx)]
            num_edges = int(base_r["num_edges"])
            k_val = resolve_top_k(num_edges)
            exp_obj = ExplanationResult(
                match_id=int(base_r["match_id"]),
                possession_id=int(base_r["possession_id"]),
                graph_index=idx,
                target=int(base_r["target"]),
                pred_prob=float(base_r["pred_prob"]),
                edge_mask=mask,
                node_mask=None,
                explainer_name=expl,
                num_nodes=int(g.num_nodes),
                num_edges=num_edges,
            )
            exp_rows_off.append(exp_obj.to_dict())
            p_df = map_explanation_to_passes(g, exp_obj, top_k=k_val)
            if not p_df.empty:
                pass_dfs_off.append(p_df)
            pl_df = aggregate_player_importance(g, exp_obj)
            if not pl_df.empty:
                player_dfs_off.append(pl_df)

            pred_label = 1 if exp_obj.pred_prob >= 0.5 else 0
            actual_label = int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item())
            if pred_label == 1 and actual_label == 1:
                conf_t = "TP"
            elif pred_label == 1 and actual_label == 0:
                conf_t = "FP"
            elif pred_label == 0 and actual_label == 1:
                conf_t = "FN"
            else:
                conf_t = "TN"
            by_graph_enriched.append(
                {
                    "match_id": exp_obj.match_id,
                    "possession_id": exp_obj.possession_id,
                    "graph_index": idx,
                    "explainer": expl,
                    "pred_prob": exp_obj.pred_prob,
                    "target": exp_obj.target,
                    "actual_label": actual_label,
                    "confusion_type": conf_t,
                    "size_bucket": get_size_bucket(num_edges),
                    "play_pattern": str(getattr(g, "play_pattern", "Regular Play")),
                    "num_edges": num_edges,
                    "top_k": k_val,
                    "mean_edge_importance": base_r["mean_edge_importance"],
                    "max_edge_importance": base_r["max_edge_importance"],
                    "is_zero_collapsed": base_r["is_zero_collapsed"],
                    "fidelity_plus": base_r["fidelity_plus"],
                    "fidelity_minus": base_r["fidelity_minus"],
                    "sparsity": base_r["sparsity"],
                    "deletion_auc": base_r["deletion_auc"],
                    "insertion_auc": base_r["insertion_auc"],
                    "stability": base_r.get("stability"),
                }
            )

    exp_off_df = pd.DataFrame(exp_rows_off)
    exp_off_df.to_parquet(official_dir / "explanations.parquet", index=False)
    save_atomic_csv(exp_off_df, official_dir / "explanations.csv")
    save_atomic_csv(pd.DataFrame(by_graph_enriched), official_dir / "xai_metrics_by_graph.csv")
    if pass_dfs_off:
        save_atomic_csv(
            pd.concat(pass_dfs_off, ignore_index=True), official_dir / "top_passes_importance.csv"
        )
    if player_dfs_off:
        save_atomic_csv(
            pd.concat(player_dfs_off, ignore_index=True),
            official_dir / "player_importance_by_possession.csv",
        )

    curve_items = [
        (g, expl, ref_masks[expl][idx])
        for expl in CANONICAL_EXPLAINERS
        for idx, g in enumerate(eval_1222)
    ]
    n_cw = max(1, min(workers, len(curve_items)))
    curve_chunks = [curve_items[i::n_cw] for i in range(n_cw)]
    curve_payloads = [
        {
            "model_cfg": model_cfg,
            "state_dict": ref_sd,
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "items": ch,
        }
        for ch in curve_chunks
        if ch
    ]
    curve_rows: list[dict[str, Any]] = []
    if len(curve_payloads) > 1:
        with ProcessPoolExecutor(max_workers=len(curve_payloads)) as ex:
            for res_ch in ex.map(_worker_sparsity_curves_chunk, curve_payloads):
                curve_rows.extend(res_ch)
    else:
        for cp in curve_payloads:
            curve_rows.extend(_worker_sparsity_curves_chunk(cp))
    save_atomic_csv(pd.DataFrame(curve_rows), official_dir / "sparsity_fidelity_curves.csv")

    off_sum_rows = []
    bg_df = pd.DataFrame(by_graph_enriched)
    for expl in CANONICAL_EXPLAINERS:
        sub = bg_df[bg_df["explainer"] == expl]
        r_sum: dict[str, Any] = {"explainer": expl, "n_graphs": len(sub)}
        for c in ["fidelity_plus", "fidelity_minus", "sparsity", "deletion_auc", "insertion_auc"]:
            r_sum[f"{c}_mean"] = round(float(sub[c].mean()), 4)
            r_sum[f"{c}_std"] = round(float(sub[c].std(ddof=1)), 4)
        stab_vals = sub["stability"].dropna()
        if len(stab_vals) > 0:
            r_sum["stability_mean"] = round(float(stab_vals.mean()), 4)
            r_sum["stability_std"] = (
                round(float(stab_vals.std(ddof=1)), 4) if len(stab_vals) > 1 else 0.0
            )
        r_sum["zero_mask_fraction"] = round(float(sub["is_zero_collapsed"].mean()), 4)
        r_sum["mean_max_mask"] = round(float(sub["max_edge_importance"].mean()), 4)
        off_sum_rows.append(r_sum)
    save_atomic_csv(pd.DataFrame(off_sum_rows), official_dir / "xai_metrics_summary.csv")

    # Đồng bộ SHAP baseline (Random Forest đã fit trên 266 trận Train -> đánh giá trên đúng eval_1222)
    try:
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        from xai_football.modeling.baselines.path_features import graphs_to_tabular_dataset
        from xai_football.xai.shap_baseline import explain_tabular_baseline_shap

        base_cfg = load_yaml(PROJECT_ROOT / "configs" / "model" / "baseline_tabular.yaml")
        req_feat = base_cfg.get("features", None)
        rf_model = None
        bundle_p = (
            PROJECT_ROOT
            / "experiments"
            / "official"
            / "baselines"
            / str(best_val_seed)
            / "models.joblib"
        )
        if not bundle_p.exists():
            bundle_p = (
                PROJECT_ROOT / "experiments" / "official" / "baselines" / "42" / "models.joblib"
            )
        if bundle_p.exists():
            rf_model = joblib.load(bundle_p).get("models", {}).get("random_forest")
        if rf_model is None and train_graphs_all:
            X_tr_shap, y_tr_shap, _ = graphs_to_tabular_dataset(
                train_graphs_all, feature_names=req_feat
            )
            rf_cfg = base_cfg.get("models", {}).get("random_forest", {})
            rf_model = RandomForestClassifier(
                n_estimators=int(rf_cfg.get("n_estimators", 500)),
                class_weight=rf_cfg.get("class_weight", "balanced"),
                random_state=int(best_val_seed),
                n_jobs=-1,
            )
            rf_model.fit(X_tr_shap, y_tr_shap)
        if rf_model is not None:
            X_ev_shap, _, _ = graphs_to_tabular_dataset(eval_1222, feature_names=req_feat)
            shap_res = explain_tabular_baseline_shap(
                rf_model, X_ev_shap, max_samples=len(X_ev_shap)
            )
            save_atomic_csv(
                shap_res["feature_importance_df"], official_dir / "shap_feature_importance.csv"
            )
    except Exception as exc:
        logger.warning(
            "Không thể cập nhật shap_feature_importance.csv trong official_test: %s", exc
        )

    xai_manifest = {
        "run_id": "official_test",
        "run_name": "official",
        "status": "complete",
        "is_complete_official": True,
        "is_debug_run": False,
        "smoke_test": False,
        "allow_partial": False,
        "sample_mode": "official",
        "split": "test",
        "model_name": "mpnn",
        "model_checkpoint": str(ref_meta["ckpt_path"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "model_checkpoint_sha256": ref_meta["sha256"],
        "val_selected_seed": best_val_seed,
        "val_selected_auc_pr": round(ref_meta["val_auc_pr"], 4),
        "five_seed_summary_path": "results/paper/xai_5seed_summary.csv",
        "five_seed_checkpoints": [
            {
                "seed": int(m["seed"]),
                "checkpoint": str(m["ckpt_path"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": m["sha256"],
                "val_auc_pr": round(m["val_auc_pr"], 4),
                "test_auc_pr": round(m["test_auc_pr"], 4),
            }
            for m in ckpt_metas
        ],
        "decision_0001_status": "Approved — Decision 0001 (possession-level shot classification)",
        "explainers": list(CANONICAL_EXPLAINERS),
        "n_graphs_explained": len(eval_1222),
        "n_pos_graphs": int(
            sum(
                1
                for g in eval_1222
                if int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item()) == 1
            )
        ),
        "n_neg_graphs": int(
            sum(
                1
                for g in eval_1222
                if int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item()) == 0
            )
        ),
        "n_matches_covered": int(len(set(int(getattr(g, "match_id", 0)) for g in eval_1222))),
        "min_edges": min_edges,
        "git": get_git_info(),
        "metrics_summary": off_sum_rows,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    save_atomic_json(xai_manifest, official_dir / "xai_run_manifest.json")

    tables_dir = PROJECT_ROOT / "results" / "tables" / "official"
    save_atomic_json(
        {
            "canonical_run_id": "official_test",
            "canonical_manifest_path": "results/xai/official/mpnn/official_test/xai_run_manifest.json",
            "five_seed_summary_path": "results/paper/xai_5seed_summary.csv",
            "five_seed_gate_d17_path": "results/paper/xai_gate_d17_extended.csv",
            "val_selected_seed": best_val_seed,
            "checkpoints": xai_manifest["five_seed_checkpoints"],
            "n_graphs_explained": len(eval_1222),
            "explainers": list(CANONICAL_EXPLAINERS),
            "pg_explainer_note": (
                "PGExplainer trained on 500 stratified EPL Train graphs (epochs=30, lr=0.003); "
                "non-collapsed mask rate and zero_mask_fraction reported across all 5 MPNN checkpoints."
            ),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        tables_dir / "xai_comparison_manifest.json",
    )
    return xai_manifest


def run_module_ref_official_test(
    model_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    train_graphs_all: list[Any],
    test_graphs_all: list[Any],
    seeds: list[int],
    workers: int = 8,
) -> dict[str, Any]:
    """Module REF — Sinh riêng bộ artifact official_test trên checkpoint đại diện Validation (seed 456)."""
    logger.info("\n" + "=" * 60)
    logger.info("[MODULE REF] Làm mới artifact official_test trên checkpoint đại diện Validation")
    logger.info("=" * 60)

    ckpt_metas, best_val_seed = _get_5seed_mpnn_metadata(seeds)
    ref_meta = next(m for m in ckpt_metas if m["seed"] == best_val_seed)
    samp_cfg = xai_cfg.get("sampling", {})
    o_cfg = samp_cfg.get("official", {})
    eval_seed = int(samp_cfg.get("seed", 42))
    min_edges = int(xai_cfg.get("min_edges", 4))
    stab_cfg = xai_cfg.get("stability", {})

    eval_1222 = stratified_sample(
        test_graphs_all,
        n_pos=int(o_cfg.get("n_pos", 750)),
        n_neg=int(o_cfg.get("n_neg", 750)),
        seed=eval_seed,
        min_edges=min_edges,
    )
    pg_train_samples = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )
    train_500 = stratified_sample(
        train_graphs_all,
        n_pos=pg_train_samples // 2,
        n_neg=pg_train_samples - (pg_train_samples // 2),
        seed=eval_seed,
        min_edges=min_edges,
    )
    sample_g = eval_1222[0]
    node_in_dim = int(sample_g.x.shape[1])
    edge_in_dim = (
        int(sample_g.edge_attr.shape[1]) if getattr(sample_g, "edge_attr", None) is not None else 12
    )
    ref_model = _load_mpnn_from_checkpoint(
        ref_meta["ckpt_path"], model_cfg, node_in_dim, edge_in_dim, "cpu"
    )
    ref_sd = {k: v.detach().cpu() for k, v in ref_model.state_dict().items()}

    n_stab = int(stab_cfg.get("n_samples", 100))
    n_rep = int(stab_cfg.get("n_repeats", 3))
    noise_std = float(stab_cfg.get("noise_std", 0.01))

    ref_df_rows: list[dict[str, Any]] = []
    ref_masks: dict[str, list[np.ndarray]] = {}
    for expl in ["gnn_explainer", "edge_gradient", "progressive_pass", "last_edge", "random"]:
        w = workers if expl in ("gnn_explainer", "edge_gradient") else 1
        rows = _run_parallel_explain(
            expl,
            ref_model,
            model_cfg,
            xai_cfg,
            eval_1222,
            seed=eval_seed,
            workers=w,
            compute_metrics=True,
            store_masks=True,
            n_stab_samples=n_stab,
            n_stab_repeats=n_rep,
            noise_std=noise_std,
        )
        ref_masks[expl] = [r.pop("edge_mask") for r in rows]
        ref_df_rows.extend(rows)

    pg_out = _worker_train_and_eval_pg_seed(
        {
            "seed": eval_seed,
            "ckpt_seed": best_val_seed,
            "model_cfg": model_cfg,
            "xai_cfg": xai_cfg,
            "state_dict": ref_sd,
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "train_graphs": train_500,
            "eval_graphs": eval_1222,
            "collect_players": False,
            "compute_metrics": True,
            "n_stab_samples": n_stab,
            "n_stab_repeats": n_rep,
            "noise_std": noise_std,
            "explainer_label": "pg_explainer",
        }
    )
    ref_masks["pg_explainer"] = pg_out["masks"]
    ref_df_rows.extend(pg_out["metric_rows"])

    return _export_official_test_bundle(
        eval_1222=eval_1222,
        train_graphs_all=train_graphs_all,
        ref_meta=ref_meta,
        ref_model=ref_model,
        ref_df_rows=ref_df_rows,
        ref_masks=ref_masks,
        ckpt_metas=ckpt_metas,
        best_val_seed=best_val_seed,
        model_cfg=model_cfg,
        node_in_dim=node_in_dim,
        edge_in_dim=edge_in_dim,
        min_edges=min_edges,
        workers=workers,
    )


def run_module_p_multi_perturbation(
    model_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    train_graphs_all: list[Any],
    test_graphs_all: list[Any],
    seeds: list[int],
    workers: int = 8,
    n_ref_graphs: int = 1222,
    n_seed_graphs: int = 1222,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Module P — Kiểm định bền vững đa nhiễu (5 chế độ perturbation) trên seed đại diện & 5 MPNN seeds."""
    from xai_football.xai.reliability import PERTURBATION_MODES

    logger.info("\n" + "=" * 60)
    logger.info("[MODULE P] Robustness đa nhiễu 5 chế độ (%s)", PERTURBATION_MODES)
    logger.info("=" * 60)

    ckpt_metas, best_val_seed = _get_5seed_mpnn_metadata(seeds)
    meta_by_seed = {int(m["seed"]): m for m in ckpt_metas}
    samp_cfg = xai_cfg.get("sampling", {})
    stab_cfg = xai_cfg.get("stability", {})
    eval_seed = int(samp_cfg.get("seed", 42))
    min_edges = int(xai_cfg.get("min_edges", 4))

    ref_graphs = stratified_sample(
        test_graphs_all,
        n_pos=n_ref_graphs // 2,
        n_neg=n_ref_graphs - (n_ref_graphs // 2),
        seed=eval_seed,
        min_edges=min_edges,
    )
    seed_graphs = stratified_sample(
        test_graphs_all,
        n_pos=n_seed_graphs // 2,
        n_neg=n_seed_graphs - (n_seed_graphs // 2),
        seed=eval_seed,
        min_edges=min_edges,
    )
    pg_train_samples = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )
    train_500 = stratified_sample(
        train_graphs_all,
        n_pos=pg_train_samples // 2,
        n_neg=pg_train_samples - (pg_train_samples // 2),
        seed=eval_seed,
        min_edges=min_edges,
    )

    sample_g = ref_graphs[0]
    node_in_dim = int(sample_g.x.shape[1])
    edge_in_dim = (
        int(sample_g.edge_attr.shape[1]) if getattr(sample_g, "edge_attr", None) is not None else 12
    )

    modes = tuple(stab_cfg.get("perturbations", PERTURBATION_MODES))
    node_std = float(stab_cfg.get("noise_std", 0.01))
    coord_std = float(stab_cfg.get("coord_noise_std", 0.02))
    edge_std = float(stab_cfg.get("edge_noise_std", 0.02))
    n_rep_ref = int(stab_cfg.get("n_repeats", 3))
    non_random = ["gnn_explainer", "pg_explainer", "edge_gradient", "progressive_pass", "last_edge"]

    payloads: list[dict[str, Any]] = []
    ref_scope_name = f"ref_seed{best_val_seed}_{len(ref_graphs)}g"
    seed_scope_name = f"5seed_{len(seed_graphs)}g"
    ref_keys = [
        (int(getattr(g, "match_id", 0)), int(getattr(g, "possession_id", 0))) for g in ref_graphs
    ]
    seed_keys = [
        (int(getattr(g, "match_id", 0)), int(getattr(g, "possession_id", 0))) for g in seed_graphs
    ]
    dedup_ref = ref_keys == seed_keys
    n_gnn_chunks = max(4, min(workers, 10))

    # 1. Ref checkpoint (Validation-selected seed): chạy 1 lần n_repeats=n_rep_ref (tái sử dụng cho 5seed nếu cùng tập mẫu)
    for expl in non_random:
        if expl == "gnn_explainer":
            for ci_chunk in range(n_gnn_chunks):
                ch_g = ref_graphs[ci_chunk::n_gnn_chunks]
                if not ch_g:
                    continue
                payloads.append(
                    {
                        "scope": ref_scope_name,
                        "ckpt_seed": best_val_seed,
                        "ckpt_path": str(meta_by_seed[best_val_seed]["ckpt_path"]),
                        "eval_seed": eval_seed + ci_chunk,
                        "pert_seed": 42 + ci_chunk,
                        "model_cfg": model_cfg,
                        "xai_cfg": xai_cfg,
                        "node_in_dim": node_in_dim,
                        "edge_in_dim": edge_in_dim,
                        "explainer_name": expl,
                        "train_graphs": [],
                        "eval_graphs": ch_g,
                        "modes": modes,
                        "n_repeats": n_rep_ref,
                        "node_noise_std": node_std,
                        "coord_noise_std": coord_std,
                        "edge_noise_std": edge_std,
                    }
                )
        else:
            payloads.append(
                {
                    "scope": ref_scope_name,
                    "ckpt_seed": best_val_seed,
                    "ckpt_path": str(meta_by_seed[best_val_seed]["ckpt_path"]),
                    "eval_seed": eval_seed,
                    "pert_seed": 42,
                    "model_cfg": model_cfg,
                    "xai_cfg": xai_cfg,
                    "node_in_dim": node_in_dim,
                    "edge_in_dim": edge_in_dim,
                    "explainer_name": expl,
                    "train_graphs": train_500 if expl == "pg_explainer" else [],
                    "eval_graphs": ref_graphs,
                    "modes": modes,
                    "n_repeats": n_rep_ref,
                    "node_noise_std": node_std,
                    "coord_noise_std": coord_std,
                    "edge_noise_std": edge_std,
                }
            )

    # 2. 5-seed ensemble robustness: 2 repeats cho 3 explainer phụ thuộc mô hình trên cả 5 seeds (khử trùng lặp best_val_seed)
    for s in seeds:
        if dedup_ref and int(s) == int(best_val_seed):
            continue
        for expl in ["gnn_explainer", "pg_explainer", "edge_gradient"]:
            if expl == "gnn_explainer":
                for ci_chunk in range(n_gnn_chunks):
                    ch_g = seed_graphs[ci_chunk::n_gnn_chunks]
                    if not ch_g:
                        continue
                    payloads.append(
                        {
                            "scope": seed_scope_name,
                            "ckpt_seed": int(s),
                            "ckpt_path": str(meta_by_seed[int(s)]["ckpt_path"]),
                            "eval_seed": eval_seed + ci_chunk,
                            "pert_seed": 42 + ci_chunk,
                            "model_cfg": model_cfg,
                            "xai_cfg": xai_cfg,
                            "node_in_dim": node_in_dim,
                            "edge_in_dim": edge_in_dim,
                            "explainer_name": expl,
                            "train_graphs": [],
                            "eval_graphs": ch_g,
                            "modes": modes,
                            "n_repeats": 2,
                            "node_noise_std": node_std,
                            "coord_noise_std": coord_std,
                            "edge_noise_std": edge_std,
                        }
                    )
            else:
                payloads.append(
                    {
                        "scope": seed_scope_name,
                        "ckpt_seed": int(s),
                        "ckpt_path": str(meta_by_seed[int(s)]["ckpt_path"]),
                        "eval_seed": eval_seed,
                        "pert_seed": 42,
                        "model_cfg": model_cfg,
                        "xai_cfg": xai_cfg,
                        "node_in_dim": node_in_dim,
                        "edge_in_dim": edge_in_dim,
                        "explainer_name": expl,
                        "train_graphs": train_500 if expl == "pg_explainer" else [],
                        "eval_graphs": seed_graphs,
                        "modes": modes,
                        "n_repeats": 2,
                        "node_noise_std": node_std,
                        "coord_noise_std": coord_std,
                        "edge_noise_std": edge_std,
                    }
                )

    n_pw = max(1, min(workers, len(payloads)))
    raw_frames: list[pd.DataFrame] = []
    if n_pw > 1:
        with ProcessPoolExecutor(max_workers=n_pw) as ex:
            raw_frames = list(ex.map(_worker_perturbation_eval, payloads))
    else:
        raw_frames = [_worker_perturbation_eval(p) for p in payloads]
    raw_df = pd.concat(raw_frames, ignore_index=True)
    if dedup_ref:
        ref_for_5seed = raw_df[
            (raw_df["scope"] == ref_scope_name)
            & (raw_df["checkpoint_seed"] == best_val_seed)
            & (raw_df["explainer"].isin(["gnn_explainer", "pg_explainer", "edge_gradient"]))
            & (raw_df["repeat"] < 2)
        ].copy()
        ref_for_5seed["scope"] = seed_scope_name
        raw_df = pd.concat([raw_df, ref_for_5seed], ignore_index=True)

    pert_cache_dir = PROJECT_ROOT / "results" / "paper" / "xai_cache"
    pert_cache_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_parquet(pert_cache_dir / "epl_perturbation_per_graph.parquet", index=False)

    # Tổng hợp theo (scope, checkpoint_seed, explainer, perturbation_mode)
    by_seed_df = raw_df.groupby(
        ["scope", "checkpoint_seed", "explainer", "perturbation_mode"], as_index=False
    ).agg(
        n_obs=("cosine_sim", "count"),
        cosine_sim_mean=("cosine_sim", "mean"),
        jaccard_topk_mean=("jaccard_topk", "mean"),
        spearman_rho_mean=("spearman_rho", "mean"),
        mean_abs_mask_diff=("mean_abs_mask_diff", "mean"),
        abs_pred_prob_shift=("abs_pred_prob_shift", "mean"),
        base_zero_frac=("base_zero_mask", "mean"),
        pert_zero_frac=("pert_zero_mask", "mean"),
        mean_pert_max_mask=("pert_max_mask", "mean"),
    )
    for col in [
        "cosine_sim_mean",
        "jaccard_topk_mean",
        "spearman_rho_mean",
        "mean_abs_mask_diff",
        "abs_pred_prob_shift",
        "base_zero_frac",
        "pert_zero_frac",
        "mean_pert_max_mask",
    ]:
        by_seed_df[col] = by_seed_df[col].round(4)

    # Tổng hợp cấp báo cáo: ref 100g + 5seed Mean ± Std
    summary_rows: list[dict[str, Any]] = []
    for scope_val in sorted(by_seed_df["scope"].unique()):
        sc_sub = by_seed_df[by_seed_df["scope"] == scope_val]
        for expl in non_random:
            for mode in modes:
                sub = sc_sub[(sc_sub["explainer"] == expl) & (sc_sub["perturbation_mode"] == mode)]
                if sub.empty:
                    continue
                summary_rows.append(
                    {
                        "scope": scope_val,
                        "explainer": expl,
                        "perturbation_mode": mode,
                        "n_checkpoints": int(sub["checkpoint_seed"].nunique()),
                        "n_graphs_per_ckpt": (
                            n_ref_graphs if scope_val.startswith("ref_") else n_seed_graphs
                        ),
                        "cosine_sim_mean": round(float(sub["cosine_sim_mean"].mean()), 4),
                        "cosine_sim_seed_std": (
                            round(float(sub["cosine_sim_mean"].std(ddof=1)), 4)
                            if len(sub) > 1
                            else 0.0
                        ),
                        "jaccard_topk_mean": round(float(sub["jaccard_topk_mean"].mean()), 4),
                        "jaccard_topk_seed_std": (
                            round(float(sub["jaccard_topk_mean"].std(ddof=1)), 4)
                            if len(sub) > 1
                            else 0.0
                        ),
                        "spearman_rho_mean": round(float(sub["spearman_rho_mean"].mean()), 4),
                        "mean_abs_mask_diff": round(float(sub["mean_abs_mask_diff"].mean()), 4),
                        "abs_pred_prob_shift": round(float(sub["abs_pred_prob_shift"].mean()), 4),
                        "base_zero_frac": round(float(sub["base_zero_frac"].mean()), 4),
                        "pert_zero_frac": round(float(sub["pert_zero_frac"].mean()), 4),
                        "mean_pert_max_mask": round(float(sub["mean_pert_max_mask"].mean()), 4),
                    }
                )

    return pd.DataFrame(summary_rows), by_seed_df


# ==============================================================================
# MAIN
# ==============================================================================


def build_hybrid_by_explainer_table(
    out_dir: Path,
    hybrid_clean_dir: Path = PROJECT_ROOT / "results" / "paper" / "phase0_clean",
    legacy_manifest: Path = PROJECT_ROOT
    / "results"
    / "tables"
    / "official"
    / "hybrid_centrality_manifest.json",
) -> pd.DataFrame:
    """Tổng hợp Table 5: đối chiếu HC-GNNE, HC-PGE, HC-EdgeGrad, HC-ProgPass, HC-LastEdge, HC-Random trên Set B sạch."""
    d17_path = out_dir / "xai_gate_d17_extended.csv"
    d17_map: dict[str, dict[str, Any]] = {}
    if d17_path.exists():
        for _, r in pd.read_csv(d17_path).iterrows():
            d17_map[str(r["explainer"])] = r.to_dict()

    order = [
        "gnn_explainer",
        "pg_explainer",
        "edge_gradient",
        "progressive_pass",
        "last_edge",
        "random",
    ]
    if hybrid_clean_dir.exists():
        for d in sorted(hybrid_clean_dir.iterdir()):
            if (
                d.is_dir()
                and d.name not in order
                and (d / "hybrid_centrality_manifest.json").exists()
            ):
                order.append(d.name)

    rows: list[dict[str, Any]] = []
    for expl in order:
        man_p = hybrid_clean_dir / expl / "hybrid_centrality_manifest.json"
        if not man_p.exists():
            continue
        m = json.loads(man_p.read_text(encoding="utf-8"))
        sp = m.get("spearman_correlations_set_b", {})
        ols = m.get("out_of_sample_ols_regression_xt", {})
        shr = m.get("shrinkage_frozen_from_set_a", {})
        ov = m.get("player_overlap_stats", {})
        base_expl = "pg_explainer" if expl.startswith("pg_explainer") else expl
        d17 = d17_map.get(base_expl, {})
        rows.append(
            {
                "variant": f"Clean_{expl}",
                "explainer": expl,
                "gate_d17_status": d17.get("gate_d17_status", "UNKNOWN"),
                "gate_d17_delta_fid_diff": d17.get("gate_d17_delta_fid_diff"),
                "optimal_alpha_set_a": m.get("optimal_alpha"),
                "n_players_set_b": m.get("n_players_evaluated_set_b"),
                "player_overlap_ratio": ov.get("overlap_ratio_of_set_b"),
                "mu_global_set_a": shr.get("mu_global"),
                "set_b_mu_overridden": shr.get("set_b_global_mean_overridden"),
                "hc_spearman_xt90": sp.get("xt_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "hc_spearman_xa90": sp.get("xA_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "hc_spearman_kp90": sp.get("key_passes_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "hc_spearman_assists90": sp.get("assists_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "pure_xai_spearman_xt90": sp.get("xt_per_90", {})
                .get("pure_xai", {})
                .get("spearman"),
                "pure_xai_spearman_kp90": sp.get("key_passes_per_90", {})
                .get("pure_xai", {})
                .get("spearman"),
                "gain_xt90_over_betweenness": sp.get("xt_per_90", {}).get("gain_over_centrality"),
                "gain_kp90_over_betweenness": sp.get("key_passes_per_90", {}).get(
                    "gain_over_centrality"
                ),
                "oos_r2_base": ols.get("r2_pure_centrality"),
                "oos_r2_full": ols.get("r2_full_model"),
                "oos_delta_r2": ols.get("delta_r2"),
                "oos_delta_r2_ci95": str(ols.get("ci_95_bootstrap")),
                "statistically_significant_oos": ols.get("statistically_significant"),
            }
        )

    if legacy_manifest.exists():
        leg = json.loads(legacy_manifest.read_text(encoding="utf-8"))
        sp = leg.get("spearman_correlations_set_b", {})
        ols = leg.get("out_of_sample_ols_regression_xt", {})
        d17 = d17_map.get("pg_explainer", {})
        rows.append(
            {
                "variant": "Legacy_380OOF_pg_explainer",
                "explainer": "pg_explainer (legacy_380_oof)",
                "gate_d17_status": d17.get("gate_d17_status", "FAIL"),
                "gate_d17_delta_fid_diff": d17.get("gate_d17_delta_fid_diff"),
                "optimal_alpha_set_a": leg.get("optimal_alpha"),
                "n_players_set_b": leg.get("n_players_evaluated_set_b"),
                "player_overlap_ratio": None,
                "mu_global_set_a": None,
                "set_b_mu_overridden": False,
                "hc_spearman_xt90": sp.get("xt_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "hc_spearman_xa90": sp.get("xA_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "hc_spearman_kp90": sp.get("key_passes_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "hc_spearman_assists90": sp.get("assists_per_90", {})
                .get("hybrid_centrality", {})
                .get("spearman"),
                "pure_xai_spearman_xt90": sp.get("xt_per_90", {})
                .get("pure_xai", {})
                .get("spearman"),
                "pure_xai_spearman_kp90": sp.get("key_passes_per_90", {})
                .get("pure_xai", {})
                .get("spearman"),
                "gain_xt90_over_betweenness": sp.get("xt_per_90", {}).get("gain_over_centrality"),
                "gain_kp90_over_betweenness": sp.get("key_passes_per_90", {}).get(
                    "gain_over_centrality"
                ),
                "oos_r2_base": ols.get("r2_pure_centrality"),
                "oos_r2_full": ols.get("r2_full_model"),
                "oos_delta_r2": ols.get("delta_r2"),
                "oos_delta_r2_ci95": str(ols.get("ci_95_bootstrap")),
                "statistically_significant_oos": ols.get("statistically_significant"),
            }
        )

    t5_df = pd.DataFrame(rows)
    if not t5_df.empty:
        save_atomic_csv(t5_df, out_dir / "hybrid_by_explainer_comparison.csv")
    return t5_df


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--model-config", default="configs/model/mpnn.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument("--xai-config", default="configs/xai.yaml")
    parser.add_argument("--events-path", default="data/interim/official/events.parquet")
    parser.add_argument("--lineups-dir", default="data/raw/2/27")
    parser.add_argument("--ab-split", default="data/splits/hybrid_AB_split.json")
    parser.add_argument("--output-dir", default="results/paper")
    parser.add_argument(
        "--modules",
        nargs="+",
        default=["V", "M5", "P"],
        choices=["A", "B", "B4", "C", "D", "V", "M5", "REF", "P", "T5"],
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--n-bench-graphs", type=int, default=1222)
    parser.add_argument("--n-tier-graphs", type=int, default=1222)
    parser.add_argument("--n-adebayo-graphs", type=int, default=1222)
    parser.add_argument("--n-pert-ref-graphs", type=int, default=1222)
    parser.add_argument("--n-pert-seed-graphs", type=int, default=1222)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = load_yaml(args.config)
    model_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)
    split_cfg = load_yaml(args.split_config)
    xai_cfg = load_yaml(args.xai_config)

    run_name = data_cfg.get("run_name", "official")
    processed_dir = get_processed_dir(data_cfg)
    graphs, _, _ = load_graphs(processed_dir)
    split_dir = get_split_dir(split_cfg, run_name)
    splits = load_match_splits(split_dir)

    train_mids = {int(m) for m in splits["train"]}
    val_mids = {int(m) for m in splits["val"]}
    test_mids = {int(m) for m in splits["test"]}

    train_graphs_all = [g for g in graphs if int(getattr(g, "match_id", 0)) in train_mids]
    val_graphs_all = [g for g in graphs if int(getattr(g, "match_id", 0)) in val_mids]
    test_graphs_all = [g for g in graphs if int(getattr(g, "match_id", 0)) in test_mids]

    ckpt_metas, best_val_seed = _get_5seed_mpnn_metadata(args.seeds)
    ref_ckpt_meta = next(m for m in ckpt_metas if m["seed"] == best_val_seed)
    official_ckpt = ref_ckpt_meta["ckpt_path"]
    sample_g = graphs[0]
    official_model = _load_mpnn_from_checkpoint(
        official_ckpt,
        model_cfg,
        node_in_dim=sample_g.x.shape[1],
        edge_in_dim=sample_g.edge_attr.shape[1],
        device="cpu",
    )

    ab_ctx = None
    if any(m in args.modules for m in ("B", "B4", "C")):
        events_df = pd.read_parquet(args.events_path)
        ab_ctx = _build_set_a_references(events_df, args.lineups_dir, Path(args.ab_split))

    manifest_path = out_dir / "phase1_reliability_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prev_mods = set(manifest.get("modules_run", []))
        modules_recorded = sorted(prev_mods.union(args.modules))
    else:
        manifest = {}
        modules_recorded = sorted(args.modules)

    manifest.update(
        {
            "step": "Phase 1 (RQ2): XAI Reliability, Multi-Tier Stability, Benchmark & Gate D17 Extended",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "modules_run": modules_recorded,
            "last_modules_invoked": args.modules,
            "hardware": _hardware_snapshot(),
            "official_mpnn_checkpoint": str(official_ckpt),
            "official_mpnn_sha256": compute_file_sha256(official_ckpt),
            "seeds": args.seeds,
            "git": get_git_info(),
        }
    )

    # Lưu Canonical Sample Registry để khóa 100% danh sách đồ thị EPL XAI trên mọi module
    from xai_football.xai.sampling import save_sample_manifest as _save_samp_manifest

    samp_cfg = xai_cfg.get("sampling", {})
    eval_seed_canon = int(samp_cfg.get("seed", 42))
    min_edges_canon = int(xai_cfg.get("min_edges", 4))
    pg_train_canon = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )
    canon_dir = PROJECT_ROOT / "results" / "metadata" / "official"
    canon_dir.mkdir(parents=True, exist_ok=True)
    canon_train = stratified_sample(
        train_graphs_all,
        n_pos=pg_train_canon // 2,
        n_neg=pg_train_canon - pg_train_canon // 2,
        seed=eval_seed_canon,
        min_edges=min_edges_canon,
    )
    canon_val = stratified_sample(
        val_graphs_all, n_pos=100, n_neg=100, seed=eval_seed_canon, min_edges=min_edges_canon
    )
    o_cfg_canon = samp_cfg.get("official", {})
    canon_test = stratified_sample(
        test_graphs_all,
        n_pos=int(o_cfg_canon.get("n_pos", 750)),
        n_neg=int(o_cfg_canon.get("n_neg", 750)),
        seed=eval_seed_canon,
        min_edges=min_edges_canon,
    )
    _save_samp_manifest(canon_train, canon_dir / "canonical_epl_train_500.csv")
    _save_samp_manifest(canon_val, canon_dir / "canonical_epl_val_200.csv")
    _save_samp_manifest(canon_test, canon_dir / "canonical_epl_test_1222.csv")
    canon_registry = {
        "eval_seed": eval_seed_canon,
        "min_edges": min_edges_canon,
        "samples": {
            "epl_train_pg": {
                "n_graphs": len(canon_train),
                "path": "results/metadata/official/canonical_epl_train_500.csv",
                "sha256": compute_file_sha256(canon_dir / "canonical_epl_train_500.csv"),
            },
            "epl_val_dev": {
                "n_graphs": len(canon_val),
                "path": "results/metadata/official/canonical_epl_val_200.csv",
                "sha256": compute_file_sha256(canon_dir / "canonical_epl_val_200.csv"),
            },
            "epl_test_official": {
                "n_graphs": len(canon_test),
                "path": "results/metadata/official/canonical_epl_test_1222.csv",
                "sha256": compute_file_sha256(canon_dir / "canonical_epl_test_1222.csv"),
            },
        },
        "module_sizes": {
            "bench_graphs": args.n_bench_graphs,
            "tier_graphs": args.n_tier_graphs,
            "adebayo_graphs": args.n_adebayo_graphs,
            "pert_ref_graphs": args.n_pert_ref_graphs,
            "pert_seed_graphs": args.n_pert_seed_graphs,
        },
    }
    save_atomic_json(canon_registry, canon_dir / "canonical_xai_samples.json")
    manifest["canonical_xai_samples"] = canon_registry

    def _merge_save_bench_det(new_rows: list[dict[str, Any]], replace_sections: set[str]) -> None:
        csv_p = out_dir / "xai_benchmark_and_determinism.csv"
        if csv_p.exists():
            old_df = pd.read_csv(csv_p)
            old_df = old_df[~old_df["section"].isin(replace_sections)]
            merged_df = pd.concat([old_df, pd.DataFrame(new_rows)], ignore_index=True)
        else:
            merged_df = pd.DataFrame(new_rows)
        save_atomic_csv(merged_df, csv_p)

    tier4_extra: dict[str, Any] | None = None

    if "A" in args.modules:
        bench_rows = run_module_a_benchmark(
            official_model,
            train_graphs_all,
            test_graphs_all,
            xai_cfg,
            n_bench_graphs=args.n_bench_graphs,
            seed=42,
        )
        _merge_save_bench_det(bench_rows, {"benchmark"})
        manifest["module_a_benchmark"] = bench_rows
        save_atomic_json(manifest, manifest_path)

    if "B" in args.modules or "B4" in args.modules:
        assert ab_ctx is not None
        if "B" in args.modules:
            t13_rows, t13_detail = run_module_b_tiers_1_3(
                official_model,
                model_cfg,
                train_cfg,
                data_cfg,
                split_cfg,
                xai_cfg,
                graphs,
                train_graphs_all,
                val_graphs_all,
                test_graphs_all,
                seeds=args.seeds,
                n_tier_graphs=args.n_tier_graphs,
                workers=args.workers,
            )
            _merge_save_bench_det(
                t13_rows, {"tier1_determinism", "tier2_train_seed", "tier3_cross_gnn"}
            )
            save_atomic_csv(pd.DataFrame(t13_detail), out_dir / "xai_tier1_3_stability_detail.csv")
            manifest["module_b_tiers_1_3"] = t13_rows
            save_atomic_json(manifest, manifest_path)

        tier4_df, tier4_pairs_df, tier4_extra = run_module_b_tier4_player_stability(
            graphs,
            model_cfg,
            xai_cfg,
            ab_ctx,
            seeds=args.seeds,
            workers=args.workers,
        )
        save_atomic_csv(tier4_df, out_dir / "player_level_ranking_stability.csv")
        save_atomic_csv(tier4_pairs_df, out_dir / "player_level_ranking_stability_pairs.csv")
        manifest["tier4_player_stability_summary"] = tier4_df.to_dict(orient="records")
        manifest["tier4_extra"] = tier4_extra
        save_atomic_json(manifest, manifest_path)

    if "C" in args.modules:
        assert ab_ctx is not None
        strat_df, spatial_df = run_module_c_micro_macro(
            graphs,
            ab_ctx,
            tier4_extra=tier4_extra,
        )
        save_atomic_csv(strat_df, out_dir / "micro_macro_stratification.csv")
        save_atomic_csv(spatial_df, out_dir / "xai_spatial_bias_audit.csv")
        manifest["spatial_bias_audit"] = spatial_df.to_dict(orient="records")
        save_atomic_json(manifest, manifest_path)

    if "V" in args.modules:
        val_dev_df = run_module_v_validation_dev(
            model_cfg,
            xai_cfg,
            train_graphs_all,
            val_graphs_all,
            seeds=args.seeds,
            workers=args.workers,
        )
        save_atomic_csv(val_dev_df, out_dir / "xai_dev_validation.csv")
        manifest["validation_dev"] = val_dev_df.to_dict(orient="records")
        save_atomic_json(manifest, manifest_path)

    if "M5" in args.modules or "D" in args.modules:
        m5_res = run_module_m5_official_5seed(
            model_cfg,
            xai_cfg,
            train_graphs_all,
            test_graphs_all,
            seeds=args.seeds,
            out_dir=out_dir,
            workers=args.workers,
            n_adebayo_graphs=args.n_adebayo_graphs,
        )
        manifest["gate_d17_extended"] = m5_res["d17_df"].to_dict(orient="records")
        manifest["parameter_randomization"] = m5_res["adebayo_df"].to_dict(orient="records")
        manifest["five_seed_mpnn_checkpoints"] = m5_res["checkpoints"]
        manifest["val_selected_seed"] = m5_res["val_selected_seed"]
        save_atomic_json(manifest, manifest_path)
    elif "REF" in args.modules:
        ref_man = run_module_ref_official_test(
            model_cfg,
            xai_cfg,
            train_graphs_all,
            test_graphs_all,
            seeds=args.seeds,
            workers=args.workers,
        )
        manifest["official_test_manifest"] = (
            "results/xai/official/mpnn/official_test/xai_run_manifest.json"
        )
        manifest["val_selected_seed"] = ref_man["val_selected_seed"]
        manifest["five_seed_mpnn_checkpoints"] = ref_man["five_seed_checkpoints"]
        if (out_dir / "xai_gate_d17_extended.csv").exists():
            manifest["gate_d17_extended"] = pd.read_csv(
                out_dir / "xai_gate_d17_extended.csv"
            ).to_dict(orient="records")
        if (out_dir / "xai_parameter_randomization.csv").exists():
            manifest["parameter_randomization"] = pd.read_csv(
                out_dir / "xai_parameter_randomization.csv"
            ).to_dict(orient="records")
        save_atomic_json(manifest, manifest_path)

    if "P" in args.modules:
        pert_sum_df, pert_seed_df = run_module_p_multi_perturbation(
            model_cfg,
            xai_cfg,
            train_graphs_all,
            test_graphs_all,
            seeds=args.seeds,
            workers=args.workers,
            n_ref_graphs=args.n_pert_ref_graphs,
            n_seed_graphs=args.n_pert_seed_graphs,
        )
        save_atomic_csv(pert_sum_df, out_dir / "xai_perturbation_reliability.csv")
        save_atomic_csv(pert_seed_df, out_dir / "xai_perturbation_by_seed.csv")
        manifest["multi_perturbation_reliability"] = pert_sum_df.to_dict(orient="records")
        save_atomic_json(manifest, manifest_path)

    if "T5" in args.modules or any(m in args.modules for m in ("B", "B4", "C")):
        t5_df = build_hybrid_by_explainer_table(out_dir=out_dir)
        if not t5_df.empty:
            manifest["hybrid_by_explainer_comparison"] = t5_df.to_dict(orient="records")
            save_atomic_json(manifest, manifest_path)

    logger.info("\nHoàn tất Phase 1! Kết quả đã lưu tại %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
