"""Script đánh giá mở rộng Cross-League Zero-Shot Evaluation (EPL -> La Liga 2015/16).

Mục tiêu khoa học:
    Kiểm tra tính tổng quát hóa ngoài miền dữ liệu huấn luyện (Domain Generalization)
    của pipeline GNN-XAI-Hybrid Centrality đã huấn luyện trên Premier League 2015/16 (Source Domain)
    khi chuyển sang kiểm định zero-shot trên toàn bộ giải La Liga 2015/16 (Target Domain).

Ba câu hỏi nghiên cứu (RQs):
    - RQ1 (Model Transferability): Mô hình GNN (MPNN, GCN, GATv2, GraphSAGE) huấn luyện trên EPL
      có duy trì được năng lực phân loại xác suất possession dẫn tới cú sút trên La Liga không?
      Đo lường: AUC-PR, AUC-ROC, Brier score, suy giảm hiệu năng Delta_PR kèm 95% Clustered Bootstrap CI.
    - RQ2 (XAI Sanity Check & Transferability): Lời giải thích XAI (GNNExplainer, Last-edge, Random)
      có giữ vững tính xác thực (Fidelity+, Fidelity-, Gate D17) trên cấu trúc chuyền bóng La Liga không?
    - RQ3 (Downstream Hybrid Centrality Generalization): Khi đóng băng tham số alpha* = 0.70
      và shrinkage m = 20 từ EPL, Hybrid Centrality có duy trì tương quan vượt trội với các chỉ số
      tạo cơ hội (xT, xA, Key Passes, Assists) trên La Liga và định danh chính xác các nhạc trưởng hàng đầu?

Đầu ra:
    - results/cross_league/model_transfer_metrics.csv
    - results/cross_league/xai_transfer_metrics.csv
    - results/cross_league/hybrid_centrality_metrics.csv
    - results/cross_league/hybrid_centrality_top_players.csv
    - results/cross_league/cross_league_manifest.json
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# Thêm đường dẫn src vào sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import copy  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

from xai_football.centrality.calculator import (  # noqa: E402
    apply_xai_shrinkage,
    compute_match_traditional_centrality,
    percentile_rank,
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
from xai_football.utils.provenance import compute_file_sha256, get_git_info  # noqa: E402
from xai_football.utils.seed import seed_everything  # noqa: E402
from xai_football.xai.explainers import FootballPGExplainer, build_explainer  # noqa: E402
from xai_football.xai.metrics import (  # noqa: E402
    compute_gate_d17_cluster_bootstrap,
    evaluate_explanation_quality,
    resolve_top_k,
)
from xai_football.xai.reliability import (  # noqa: E402
    PERTURBATION_MODES,
    compute_mask_pair_similarity,
    evaluate_multi_perturbation_reliability,
)
from xai_football.xai.sampling import stratified_sample  # noqa: E402

logger = get_logger("cross_league_eval")


# ==============================================================================
# 1. HÀM HỖ TRỢ ĐÁNH GIÁ RQ1: ZERO-SHOT MODEL TRANSFER
# ==============================================================================


@torch.no_grad()
def predict_graphs_batch(
    model: nn.Module,
    graphs: list[Data],
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chạy inference toàn bộ danh sách đồ thị theo mini-batch."""
    model.eval()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    all_probs = []
    all_targets = []
    all_mids = []

    for batch in loader:
        batch = batch.to(device)
        edge_attr = getattr(batch, "edge_attr", None)
        logits = model(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=edge_attr,
            batch=batch.batch,
        )
        probs = torch.sigmoid(logits.view(-1)).cpu().numpy()
        targets = batch.y.view(-1).cpu().numpy()

        all_probs.extend(probs)
        all_targets.extend(targets)

        # Trích xuất match_id theo đồ thị
        if hasattr(batch, "match_id"):
            mids = batch.match_id
            if isinstance(mids, torch.Tensor):
                all_mids.extend(mids.cpu().numpy().tolist())
            elif isinstance(mids, list):
                all_mids.extend(mids)
        else:
            all_mids.extend([0] * len(probs))

    return np.array(all_probs), np.array(all_targets), np.array(all_mids)


def cluster_bootstrap_model_metrics(
    df: pd.DataFrame,
    threshold: float,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Tính 95% Confidence Interval bằng Clustered Bootstrap theo match_id (vectorized tối ưu)."""
    # Gom nhóm theo match_id trước ngoài vòng lặp để tránh overhead lọc DataFrame
    match_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for mid, grp in df.groupby("match_id"):
        match_data[int(mid)] = (
            grp["target"].to_numpy(dtype=int),
            grp["prob"].to_numpy(dtype=float),
        )

    match_ids = np.array(list(match_data.keys()))
    n_matches = len(match_ids)
    rng = np.random.default_rng(seed)

    boot_auc_pr = []
    boot_auc_roc = []
    boot_brier = []

    for _ in range(n_bootstraps):
        sampled_mids = rng.choice(match_ids, size=n_matches, replace=True)
        y_true = np.concatenate([match_data[m][0] for m in sampled_mids])
        y_prob = np.concatenate([match_data[m][1] for m in sampled_mids])

        if len(np.unique(y_true)) < 2:
            continue

        boot_auc_pr.append(average_precision_score(y_true, y_prob))
        boot_auc_roc.append(roc_auc_score(y_true, y_prob))
        boot_brier.append(brier_score_loss(y_true, y_prob))

    return {
        "auc_pr": {
            "ci_lower": float(np.percentile(boot_auc_pr, 2.5)),
            "ci_upper": float(np.percentile(boot_auc_pr, 97.5)),
        },
        "auc_roc": {
            "ci_lower": float(np.percentile(boot_auc_roc, 2.5)),
            "ci_upper": float(np.percentile(boot_auc_roc, 97.5)),
        },
        "brier_score": {
            "ci_lower": float(np.percentile(boot_brier, 2.5)),
            "ci_upper": float(np.percentile(boot_brier, 97.5)),
        },
    }


# ==============================================================================
# 2. HÀM HỖ TRỢ ĐÁNH GIÁ RQ2: XAI TRANSFER & GATE D17
# ==============================================================================


LALIGA_CANONICAL_EXPLAINERS: tuple[str, ...] = (
    "gnn_explainer",
    "pg_explainer",
    "edge_gradient",
    "progressive_pass",
    "last_edge",
    "random",
)


def _worker_laliga_explain_chunk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker song song tính mask và metrics XAI cho tập đồ thị La Liga."""
    torch.set_num_threads(1)
    model = build_gnn_model(
        payload["model_cfg"],
        node_in_dim=payload["node_in_dim"],
        edge_in_dim=payload["edge_in_dim"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(torch.device("cpu"))
    model.eval()

    expl_name = str(payload["explainer_name"])
    seed = int(payload["seed"])
    xai_cfg = copy.deepcopy(payload["xai_cfg"])
    xai_cfg.setdefault("sampling", {})["seed"] = seed
    explainer = build_explainer(expl_name, model=model, xai_cfg=xai_cfg, device="cpu", seed=seed)

    out_rows: list[dict[str, Any]] = []
    for idx, g in payload["items"]:
        mid = int(getattr(g, "match_id", 0))
        pid = int(getattr(g, "possession_id", 0))
        per_graph_seed = (seed * 1000003 + mid * 1009 + pid * 37 + idx) & 0x7FFFFFFF
        seed_everything(per_graph_seed)
        res = explainer.explain_graph(g, graph_index=idx, target_class=1)
        k_val = resolve_top_k(res.num_edges)
        met = evaluate_explanation_quality(
            model=model,
            graph=g,
            edge_mask=res.edge_mask,
            top_k=k_val,
            device="cpu",
        )
        max_val = float(np.max(res.edge_mask)) if res.edge_mask.size else 0.0
        out_rows.append({
            "graph_index": idx,
            "match_id": mid,
            "possession_id": pid,
            "explainer": expl_name,
            "num_edges": res.num_edges,
            "max_edge_importance": max_val,
            "is_zero_collapsed": bool(max_val <= 1e-8),
            "edge_mask": res.edge_mask,
            **met,
        })
    return out_rows


def _worker_laliga_pg_seed(payload: dict[str, Any]) -> dict[str, Any]:
    """Huấn luyện PGExplainer thuần trên EPL Train và suy luận zero-shot trên La Liga."""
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

    xai_cfg = copy.deepcopy(payload["xai_cfg"])
    explainer = build_explainer("pg_explainer", model=model, xai_cfg=xai_cfg, device="cpu", seed=seed)
    assert isinstance(explainer, FootballPGExplainer)
    explainer.train_on_graphs(payload["train_graphs"], max_graphs=len(payload["train_graphs"]))

    masks: list[np.ndarray] = []
    metric_rows: list[dict[str, Any]] = []
    for idx, g in enumerate(payload["eval_graphs"]):
        mid = int(getattr(g, "match_id", 0))
        pid = int(getattr(g, "possession_id", 0))
        res = explainer.explain_graph(g, graph_index=idx, target_class=1)
        masks.append(res.edge_mask)
        k_val = resolve_top_k(res.num_edges)
        met = evaluate_explanation_quality(
            model=model,
            graph=g,
            edge_mask=res.edge_mask,
            top_k=k_val,
            device="cpu",
        )
        max_val = float(np.max(res.edge_mask)) if res.edge_mask.size else 0.0
        metric_rows.append({
            "graph_index": idx,
            "match_id": mid,
            "possession_id": pid,
            "explainer": "pg_explainer",
            "num_edges": res.num_edges,
            "max_edge_importance": max_val,
            "is_zero_collapsed": bool(max_val <= 1e-8),
            **met,
        })
    return {"tag": payload["tag"], "masks": masks, "metric_rows": metric_rows}


def _worker_laliga_perturbation(payload: dict[str, Any]) -> pd.DataFrame:
    """Worker kiểm định Robustness đa nhiễu 5 chế độ cho 1 checkpoint × 1 explainer trên La Liga."""
    torch.set_num_threads(1)
    eval_seed = int(payload["eval_seed"])
    seed_everything(eval_seed)
    model = build_gnn_model(
        payload["model_cfg"],
        node_in_dim=payload["node_in_dim"],
        edge_in_dim=payload["edge_in_dim"],
    )
    ckpt = torch.load(Path(payload["ckpt_path"]), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.to(torch.device("cpu"))
    model.eval()

    expl_name = str(payload["explainer_name"])
    xai_cfg = copy.deepcopy(payload["xai_cfg"])
    expl_obj = build_explainer(expl_name, model=model, xai_cfg=xai_cfg, device="cpu", seed=eval_seed)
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
    df.insert(1, "checkpoint_seed", int(payload["ckpt_seed"]))
    return df


def _run_laliga_parallel_explain(
    expl_name: str,
    model: nn.Module,
    model_cfg: dict[str, Any],
    xai_cfg: dict[str, Any],
    graphs: list[Data],
    *,
    seed: int = 42,
    workers: int = 8,
) -> list[dict[str, Any]]:
    sample_g = graphs[0]
    node_in_dim = int(sample_g.x.shape[1])
    edge_in_dim = int(sample_g.edge_attr.shape[1]) if getattr(sample_g, "edge_attr", None) is not None else 12
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    indexed = list(enumerate(graphs))
    if workers <= 1 or len(indexed) < 20:
        return _worker_laliga_explain_chunk({
            "model_cfg": model_cfg,
            "xai_cfg": xai_cfg,
            "explainer_name": expl_name,
            "state_dict": sd,
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "seed": seed,
            "items": indexed,
        })
    n_w = min(workers, len(indexed))
    chunks = [indexed[i::n_w] for i in range(n_w)]
    payloads = [
        {
            "model_cfg": model_cfg,
            "xai_cfg": xai_cfg,
            "explainer_name": expl_name,
            "state_dict": sd,
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "seed": seed,
            "items": ch,
        }
        for ch in chunks
        if ch
    ]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
        for ch_rows in ex.map(_worker_laliga_explain_chunk, payloads):
            rows.extend(ch_rows)
    rows.sort(key=lambda r: int(r["graph_index"]))
    return rows


def _randomize_mpnn_params(model: nn.Module, seed: int) -> nn.Module:
    seed_everything(seed)
    rand_m = copy.deepcopy(model)
    for mod in rand_m.modules():
        if hasattr(mod, "reset_parameters") and callable(mod.reset_parameters):
            mod.reset_parameters()
    for p in rand_m.parameters():
        if p.ndim >= 2:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.normal_(p, mean=0.0, std=0.1)
    rand_m.eval()
    return rand_m


def evaluate_xai_cross_league(
    model: nn.Module,
    sample_graphs: list[Data],
    device: torch.device,
    xai_cfg: dict[str, Any],
    *,
    epl_train_graphs: list[Data] | None = None,
    workers: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Đánh giá đủ 6 explainers trên mẫu đồ thị La Liga (tương thích backward & full 6-method)."""
    model_cfg = load_yaml(PROJECT_ROOT / "configs/model/mpnn.yaml")
    rows: list[dict[str, Any]] = []
    for expl_name in ["gnn_explainer", "edge_gradient", "progressive_pass", "last_edge", "random"]:
        w = workers if expl_name in ("gnn_explainer", "edge_gradient") else 1
        part = _run_laliga_parallel_explain(
            expl_name, model, model_cfg, xai_cfg, sample_graphs, seed=seed, workers=w
        )
        for r in part:
            r.pop("edge_mask", None)
            r["graph_idx"] = r["graph_index"]
        rows.extend(part)

    if epl_train_graphs:
        sample_g = sample_graphs[0]
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        pg_res = _worker_laliga_pg_seed({
            "tag": "single",
            "seed": seed,
            "model_cfg": model_cfg,
            "xai_cfg": xai_cfg,
            "state_dict": sd,
            "node_in_dim": int(sample_g.x.shape[1]),
            "edge_in_dim": int(sample_g.edge_attr.shape[1]) if getattr(sample_g, "edge_attr", None) is not None else 12,
            "train_graphs": epl_train_graphs,
            "eval_graphs": sample_graphs,
        })
        for r in pg_res["metric_rows"]:
            r["graph_idx"] = r["graph_index"]
            rows.append(r)

    return pd.DataFrame(rows)


# ==============================================================================
# 3. HÀM HỖ TRỢ ĐÁNH GIÁ RQ3: HYBRID CENTRALITY
# ==============================================================================


def extract_player_xai_scores_fast(
    graphs: list[Data],
) -> pd.DataFrame:
    """Trích xuất điểm XAI cấp possession của cầu thủ trên toàn bộ đồ thị La Liga.

    Sử dụng heuristic Last-edge (đã được chứng minh qua kiểm định Gate D17 đạt độ phân giải cao
    và không rò rỉ nhãn) để gán tầm quan trọng cho các đường chuyền trong possession.
    """
    logger.info("Trích xuất điểm XAI cầu thủ trên %d đồ thị La Liga...", len(graphs))
    player_importance_rows = []

    for g in graphs:
        n_edges = g.edge_index.shape[1] if g.edge_index is not None else 0
        if n_edges == 0:
            continue

        # Heuristic Last-edge: đường chuyền cuối cùng có tầm quan trọng = 1.0, các đường chuyền trước = 0.0
        edge_mask = np.zeros(n_edges, dtype=float)
        edge_mask[-1] = 1.0

        n_nodes = g.num_nodes
        player_ids = (
            g.player_ids.detach().cpu().numpy()
            if hasattr(g, "player_ids")
            else np.arange(n_nodes)
        )

        out_scores = np.zeros(n_nodes, dtype=float)
        in_scores = np.zeros(n_nodes, dtype=float)
        out_counts = np.zeros(n_nodes, dtype=int)
        in_counts = np.zeros(n_nodes, dtype=int)

        for k in range(n_edges):
            u = int(g.edge_index[0, k].item())
            v = int(g.edge_index[1, k].item())
            val = float(edge_mask[k])
            if u < n_nodes:
                out_scores[u] += val
                out_counts[u] += 1
            if v < n_nodes:
                in_scores[v] += val
                in_counts[v] += 1

        mid = int(getattr(g, "match_id", 0))
        poss_id = int(getattr(g, "possession_id", 0))

        for i in range(n_nodes):
            parts = int(out_counts[i] + in_counts[i])
            if parts > 0:
                tot_imp = float(out_scores[i] + in_scores[i])
                player_importance_rows.append(
                    {
                        "match_id": mid,
                        "possession_id": poss_id,
                        "player_id": int(player_ids[i]),
                        "participations": parts,
                        "mean_importance": tot_imp / parts,
                    }
                )

    return pd.DataFrame(player_importance_rows)


def evaluate_ols_delta_r2_laliga(
    df: pd.DataFrame,
    y_col: str,
    cent_col: str,
    xai_col: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Tính toán OLS R^2 và Delta R^2 trên toàn bộ tập La Liga kèm 95% Bootstrap CI."""
    sub = df[[y_col, cent_col, xai_col]].dropna()
    if len(sub) < 20:
        return {"r2_pure_centrality": 0.0, "r2_full_model": 0.0, "delta_r2": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

    y = sub[y_col].values
    X_base = sub[[cent_col]].values
    X_full = sub[[cent_col, xai_col]].values

    reg_base = LinearRegression().fit(X_base, y)
    reg_full = LinearRegression().fit(X_full, y)

    r2_base = float(reg_base.score(X_base, y))
    r2_full = float(reg_full.score(X_full, y))
    delta_r2 = float(r2_full - r2_base)

    rng = np.random.default_rng(seed)
    n = len(sub)
    deltas = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        y_b = y[idx]
        X_base_b = X_base[idx]
        X_full_b = X_full[idx]

        r2_b_base = float(LinearRegression().fit(X_base_b, y_b).score(X_base_b, y_b))
        r2_b_full = float(LinearRegression().fit(X_full_b, y_b).score(X_full_b, y_b))
        deltas.append(r2_b_full - r2_b_base)

    ci_l = float(np.percentile(deltas, 2.5)) if deltas else 0.0
    ci_u = float(np.percentile(deltas, 97.5)) if deltas else 0.0

    return {
        "r2_pure_centrality": round(r2_base, 4),
        "r2_full_model": round(r2_full, 4),
        "delta_r2": round(delta_r2, 4),
        "ci_lower": round(ci_l, 4),
        "ci_upper": round(ci_u, 4),
    }


# ==============================================================================
# 4. CHƯƠNG TRÌNH CHÍNH (MAIN ORCHESTRATOR)
# ==============================================================================


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data_cross_league_laliga.yaml")
    parser.add_argument("--epl-models-dir", default="models/official")
    parser.add_argument("--mpnn-5seed-dir", default="models/paper_mpnn_5seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1024])
    parser.add_argument("--pg-train-processed", default="data/processed/official")
    parser.add_argument("--pg-train-splits", default="data/splits")
    parser.add_argument("--events-path", default="data/interim/cross_league_laliga/events.parquet")
    parser.add_argument("--processed-dir", default="data/processed/cross_league_laliga")
    parser.add_argument("--lineups-dir", default="data/raw/11/27")
    parser.add_argument("--output-dir", default="results/cross_league")
    parser.add_argument("--n-xai-samples", type=int, default=1200)
    parser.add_argument(
        "--n-gnn-seed-samples",
        type=int,
        default=1200,
        help="Số đồ thị La Liga cho GNNExplainer trên mọi seeds (đồng nhất 1200 với mọi explainer)",
    )
    parser.add_argument("--n-adebayo-samples", type=int, default=1200)
    parser.add_argument("--n-pert-samples", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rq2-only", action="store_true", help="Chỉ chạy phần RQ2 XAI & Reliability trên La Liga")
    parser.add_argument("--force-rq1", action="store_true", help="Chạy lại RQ1 trên models/official mới")
    parser.add_argument("--force-xai", action="store_true", help="Chạy lại toàn bộ RQ2 XAI kể cả khi đã có file CSV cũ")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Thiết bị tính toán: %s", device)

    # Nạp đồ thị La Liga
    logger.info("Đang nạp đồ thị La Liga từ %s...", args.processed_dir)
    graphs, graph_index_df, feat_names = load_graphs(Path(args.processed_dir))
    n_graphs = len(graphs)
    logger.info("Tổng số đồ thị La Liga: %d", n_graphs)

    # Đọc bảng kết quả chính thức của EPL để làm baseline đối sánh
    epl_summary_path = PROJECT_ROOT / "results/tables/official/model_comparison.csv"
    epl_metrics_map = {}
    if epl_summary_path.exists():
        epl_df = pd.read_csv(epl_summary_path)
        for _, row in epl_df.iterrows():
            m_name = str(row["model"]).split()[0].lower()
            epl_metrics_map[m_name] = {
                "auc_pr": float(row["auc_pr"]),
                "auc_roc": float(row["auc_roc"]),
                "brier": float(row["brier_score"]),
                "threshold": float(row["threshold_mean"]) if pd.notna(row["threshold_mean"]) else 0.5,
            }

    # ==========================================================================
    # RQ1: ZERO-SHOT MODEL TRANSFER EVALUATION
    # ==========================================================================
    sample_g = graphs[0]
    node_in_dim = sample_g.x.shape[1]
    edge_in_dim = sample_g.edge_attr.shape[1] if hasattr(sample_g, "edge_attr") and sample_g.edge_attr is not None else 12
    models_dir = Path(args.epl_models_dir)

    if not args.rq2_only:
        logger.info("\n" + "=" * 60)
        logger.info("THỰC HIỆN RQ1: ĐÁNH GIÁ ZERO-SHOT GNN PREDICTION TRANSFER TỪ EPL SANG LA LIGA")
        logger.info("=" * 60)

        model_transfer_csv = out_dir / "model_transfer_metrics.csv"
        if model_transfer_csv.exists() and not (args.force_rq1 or args.force_xai):
            logger.info("Đã tìm thấy kết quả RQ1 tại %s, nạp trực tiếp...", model_transfer_csv)
            transfer_df = pd.read_csv(model_transfer_csv)
            print("\n=== BẢNG CHUYỂN GIAO MÔ HÌNH EPL -> LA LIGA (RQ1) ===")
            print(transfer_df[["model", "epl_test_auc_pr", "laliga_zero_shot_auc_pr", "delta_auc_pr", "degradation_pct", "epl_test_auc_roc", "laliga_zero_shot_auc_roc"]].to_string(index=False))
        else:
            model_configs = {
                "mpnn": "configs/model/mpnn.yaml",
                "gcn": "configs/model/gcn.yaml",
                "gatv2": "configs/model/gatv2.yaml",
                "graphsage": "configs/model/graphsage.yaml",
            }

            model_transfer_rows = []

            for m_key, cfg_rel_path in model_configs.items():
                ckpt_path = models_dir / f"{m_key}_best.pt"
                if not ckpt_path.exists():
                    logger.warning("Không tìm thấy checkpoint %s, bỏ qua", ckpt_path)
                    continue

                cfg_path = PROJECT_ROOT / cfg_rel_path
                m_cfg = load_yaml(cfg_path)
                model = build_gnn_model(m_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
                model.load_state_dict(state_dict)
                model.to(device)
                model.eval()

                logger.info("Chạy inference zero-shot cho mô hình: %s...", m_key.upper())
                probs, targets, mids = predict_graphs_batch(model, graphs, device=device)

                # Ngưỡng chọn từ EPL validation set
                threshold = epl_metrics_map.get(m_key, {}).get("threshold", 0.5)
                preds = (probs >= threshold).astype(int)

                ll_auc_pr = float(average_precision_score(targets, probs))
                ll_auc_roc = float(roc_auc_score(targets, probs))
                ll_brier = float(brier_score_loss(targets, probs))
                ll_acc = float(accuracy_score(targets, preds))
                ll_prec = float(precision_score(targets, preds, zero_division=0))
                ll_rec = float(recall_score(targets, preds, zero_division=0))
                ll_f1 = float(f1_score(targets, preds, zero_division=0))

                # Clustered Bootstrap 95% CI trên La Liga
                pred_df = pd.DataFrame({"match_id": mids, "target": targets, "prob": probs})
                cis = cluster_bootstrap_model_metrics(pred_df, threshold=threshold, n_bootstraps=1000)

                # Đối sánh với EPL
                epl_info = epl_metrics_map.get(m_key, {})
                epl_auc_pr = epl_info.get("auc_pr", np.nan)
                epl_auc_roc = epl_info.get("auc_roc", np.nan)
                epl_brier = epl_info.get("brier", np.nan)

                delta_pr = ll_auc_pr - epl_auc_pr if pd.notna(epl_auc_pr) else np.nan
                degradation_pct = (delta_pr / epl_auc_pr * 100) if pd.notna(epl_auc_pr) and epl_auc_pr > 0 else np.nan
                delta_roc = ll_auc_roc - epl_auc_roc if pd.notna(epl_auc_roc) else np.nan

                model_transfer_rows.append(
                    {
                        "model": m_key.upper(),
                        "epl_test_auc_pr": round(epl_auc_pr, 4),
                        "laliga_zero_shot_auc_pr": round(ll_auc_pr, 4),
                        "auc_pr_ci_95": f"[{cis['auc_pr']['ci_lower']:.4f}, {cis['auc_pr']['ci_upper']:.4f}]",
                        "delta_auc_pr": round(delta_pr, 4),
                        "degradation_pct": round(degradation_pct, 2),
                        "epl_test_auc_roc": round(epl_auc_roc, 4),
                        "laliga_zero_shot_auc_roc": round(ll_auc_roc, 4),
                        "auc_roc_ci_95": f"[{cis['auc_roc']['ci_lower']:.4f}, {cis['auc_roc']['ci_upper']:.4f}]",
                        "delta_auc_roc": round(delta_roc, 4),
                        "epl_test_brier": round(epl_brier, 4),
                        "laliga_zero_shot_brier": round(ll_brier, 4),
                        "brier_ci_95": f"[{cis['brier_score']['ci_lower']:.4f}, {cis['brier_score']['ci_upper']:.4f}]",
                        "threshold_applied": round(threshold, 4),
                        "accuracy": round(ll_acc, 4),
                        "precision": round(ll_prec, 4),
                        "recall": round(ll_rec, 4),
                        "f1": round(ll_f1, 4),
                    }
                )

            transfer_df = pd.DataFrame(model_transfer_rows)
            save_atomic_csv(transfer_df, out_dir / "model_transfer_metrics.csv")
            logger.info("Đã ghi bảng kết quả chuyển giao mô hình vào %s", out_dir / "model_transfer_metrics.csv")
            print("\n=== BẢNG CHUYỂN GIAO MÔ HÌNH EPL -> LA LIGA (RQ1) ===")
            print(transfer_df[["model", "epl_test_auc_pr", "laliga_zero_shot_auc_pr", "delta_auc_pr", "degradation_pct", "epl_test_auc_roc", "laliga_zero_shot_auc_roc"]].to_string(index=False))

    # ==========================================================================
    # RQ2: XAI TRANSFERABILITY & SANITY CHECK (6 METHODS × 5 SEEDS + ROBUSTNESS)
    # ==========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("THỰC HIỆN RQ2: ĐÁNH GIÁ XAI TRANSFERABILITY (6 PHƯƠNG PHÁP × 5 SEEDS) TRÊN LA LIGA")
    logger.info("=" * 60)

    xai_csv_path = out_dir / "xai_transfer_metrics.csv"
    if xai_csv_path.exists() and not args.force_xai:
        logger.info("Đã tìm thấy kết quả RQ2 tại %s, nạp trực tiếp...", xai_csv_path)
        xai_summary_df = pd.read_csv(xai_csv_path)
        print("\n=== BẢNG ĐỐI SÁNH XAI & KIỂM ĐỊNH GATE D17 TRÊN LA LIGA (RQ2) ===")
        print(xai_summary_df.to_string(index=False))
    else:
        mpnn_cfg = load_yaml(PROJECT_ROOT / "configs/model/mpnn.yaml")
        xai_cfg = load_yaml(PROJECT_ROOT / "configs/xai.yaml")
        min_edges = int(xai_cfg.get("min_edges", 4))
        eval_seed = int(xai_cfg.get("sampling", {}).get("seed", 42))

        # 1. Chọn mẫu phân tầng cân bằng trên La Liga (mặc định 600 pos + 600 neg = 1.200 đồ thị)
        n_half = max(1, args.n_xai_samples // 2)
        eval_graphs = stratified_sample(
            graphs, n_pos=n_half, n_neg=args.n_xai_samples - n_half, seed=eval_seed, min_edges=min_edges
        )
        n_pos_eval = int(sum(1 for g in eval_graphs if int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item()) == 1))
        n_neg_eval = len(eval_graphs) - n_pos_eval
        logger.info("Đã chọn %d đồ thị La Liga phân tầng (%d dương, %d âm)", len(eval_graphs), n_pos_eval, n_neg_eval)

        # 2. Tải 500 đồ thị EPL Train (tuyệt đối không chạm La Liga khi fit PGExplainer)
        epl_graphs_all, _, _ = load_graphs(Path(args.pg_train_processed))
        epl_splits = load_match_splits(Path(args.pg_train_splits))
        epl_train_mids = {int(m) for m in epl_splits["train"]}
        epl_train_pool = [g for g in epl_graphs_all if int(getattr(g, "match_id", 0)) in epl_train_mids]
        pg_train_n = int(xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500))
        epl_train_500 = stratified_sample(
            epl_train_pool, n_pos=pg_train_n // 2, n_neg=pg_train_n - (pg_train_n // 2),
            seed=eval_seed, min_edges=min_edges,
        )

        # 3. Nạp 5 checkpoint MPNN chính thức của EPL
        five_seed_root = PROJECT_ROOT / args.mpnn_5seed_dir
        ckpt_metas: list[dict[str, Any]] = []
        for s in args.seeds:
            ckpt_p = five_seed_root / str(s) / "best_model.pt"
            man_p = five_seed_root / str(s) / "run_manifest.json"
            if not ckpt_p.exists():
                raise FileNotFoundError(f"Thiếu checkpoint MPNN seed={s} tại {ckpt_p}")
            val_auc = 0.0
            if man_p.exists():
                m_json = json.loads(man_p.read_text(encoding="utf-8"))
                val_m = m_json.get("validation_metrics", m_json.get("val_metrics", {}))
                val_auc = float(val_m.get("auc_pr", 0.0))
            ckpt_metas.append({
                "seed": int(s),
                "ckpt_path": ckpt_p,
                "sha256": compute_file_sha256(ckpt_p),
                "val_auc_pr": val_auc,
            })
        best_val_seed = int(max(ckpt_metas, key=lambda item: item["val_auc_pr"])["seed"])

        n_adb_half = max(1, min(args.n_adebayo_samples, len(eval_graphs)) // 2)
        adebayo_graphs = (
            eval_graphs
            if args.n_adebayo_samples >= len(eval_graphs)
            else stratified_sample(eval_graphs, n_pos=n_adb_half, n_neg=n_adb_half, seed=eval_seed, min_edges=min_edges)
        )
        eval_ll_keys = [(int(getattr(g, "match_id", 0)), int(getattr(g, "possession_id", 0))) for g in eval_graphs]
        adb_ll_keys = [(int(getattr(g, "match_id", 0)), int(getattr(g, "possession_id", 0))) for g in adebayo_graphs]
        reuse_eval_for_adb = eval_ll_keys == adb_ll_keys

        from xai_football.xai.sampling import save_sample_manifest as _save_ll_samp

        _save_ll_samp(eval_graphs, out_dir / "canonical_laliga_1200.csv")

        pg_eval_payloads = []
        pg_adb_payloads = []
        loaded_models: dict[int, nn.Module] = {}
        rand_models: dict[int, nn.Module] = {}
        for meta in ckpt_metas:
            s = int(meta["seed"])
            m_s = build_gnn_model(mpnn_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
            ck = torch.load(meta["ckpt_path"], map_location="cpu", weights_only=False)
            m_s.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
            m_s.eval()
            r_s = _randomize_mpnn_params(m_s, seed=999 + s)
            loaded_models[s] = m_s
            rand_models[s] = r_s
            sd_tr = {k: v.detach().cpu() for k, v in m_s.state_dict().items()}
            sd_rd = {k: v.detach().cpu() for k, v in r_s.state_dict().items()}
            pg_eval_payloads.append({
                "tag": s,
                "seed": eval_seed,
                "model_cfg": mpnn_cfg,
                "xai_cfg": xai_cfg,
                "state_dict": sd_tr,
                "node_in_dim": node_in_dim,
                "edge_in_dim": edge_in_dim,
                "train_graphs": epl_train_500,
                "eval_graphs": eval_graphs,
            })
            if not reuse_eval_for_adb:
                pg_adb_payloads.append({
                    "tag": s,
                    "seed": eval_seed,
                    "model_cfg": mpnn_cfg,
                    "xai_cfg": xai_cfg,
                    "state_dict": sd_tr,
                    "node_in_dim": node_in_dim,
                    "edge_in_dim": edge_in_dim,
                    "train_graphs": epl_train_500,
                    "eval_graphs": adebayo_graphs,
                })
            pg_adb_payloads.append({
                "tag": -s,
                "seed": eval_seed,
                "model_cfg": mpnn_cfg,
                "xai_cfg": xai_cfg,
                "state_dict": sd_rd,
                "node_in_dim": node_in_dim,
                "edge_in_dim": edge_in_dim,
                "train_graphs": epl_train_500,
                "eval_graphs": adebayo_graphs,
            })

        with ProcessPoolExecutor(max_workers=min(len(pg_eval_payloads), args.workers)) as ex:
            pg_eval_map = {int(r["tag"]): r for r in ex.map(_worker_laliga_pg_seed, pg_eval_payloads)}
        with ProcessPoolExecutor(max_workers=min(len(pg_adb_payloads), args.workers)) as ex:
            pg_adb_map = {int(r["tag"]): r for r in ex.map(_worker_laliga_pg_seed, pg_adb_payloads)}

        # Subset dùng cho GNNExplainer qua 5 seeds & Adebayo 5 seeds (mặc định bằng đủ 1200)
        n_gnn_half = max(1, min(args.n_gnn_seed_samples, len(eval_graphs)) // 2)
        eval_gnn_sub = (
            eval_graphs
            if args.n_gnn_seed_samples <= 0 or args.n_gnn_seed_samples >= len(eval_graphs)
            else stratified_sample(eval_graphs, n_pos=n_gnn_half, n_neg=n_gnn_half, seed=eval_seed, min_edges=min_edges)
        )
        gnn_sub_keys = {
            (int(getattr(g, "match_id", 0)), int(getattr(g, "possession_id", 0)))
            for g in eval_gnn_sub
        }
        adebayo_gnn_sub = (
            adebayo_graphs
            if len(eval_gnn_sub) >= len(eval_graphs)
            else stratified_sample(adebayo_graphs, n_pos=n_adb_half // 2 or 50, n_neg=n_adb_half // 2 or 50, seed=eval_seed, min_edges=min_edges)
        )

        per_ckpt_rows: list[dict[str, Any]] = []
        adebayo_seed_rows: list[dict[str, Any]] = []
        masks_by_expl_seed: dict[str, dict[int, dict[tuple[int, int], np.ndarray]]] = {
            e: {} for e in LALIGA_CANONICAL_EXPLAINERS
        }

        for meta in ckpt_metas:
            s = int(meta["seed"])
            m_s = loaded_models[s]
            r_s = rand_models[s]
            logger.info("[La Liga RQ2 — Seed %d] Đánh giá 6 explainers trên %d đồ thị...", s, len(eval_graphs))
            seed_rows: list[dict[str, Any]] = []
            for expl_name in ["gnn_explainer", "edge_gradient", "progressive_pass", "last_edge", "random"]:
                w = args.workers if expl_name in ("gnn_explainer", "edge_gradient") else 1
                g_target = (
                    eval_graphs
                    if (expl_name != "gnn_explainer" or s == best_val_seed)
                    else eval_gnn_sub
                )
                part = _run_laliga_parallel_explain(
                    expl_name, m_s, mpnn_cfg, xai_cfg, g_target, seed=eval_seed, workers=w
                )
                masks_by_expl_seed[expl_name][s] = {
                    (int(r["match_id"]), int(r["possession_id"])): r.pop("edge_mask")
                    for r in part
                }
                seed_rows.extend(part)
            pg_r = pg_eval_map[s]
            masks_by_expl_seed["pg_explainer"][s] = {
                (int(mr["match_id"]), int(mr["possession_id"])): mk
                for mr, mk in zip(pg_r["metric_rows"], pg_r["masks"], strict=True)
            }
            seed_rows.extend(pg_r["metric_rows"])

            df_s = pd.DataFrame(seed_rows)
            gate_full = compute_gate_d17_cluster_bootstrap(
                df_s[df_s["explainer"] != "gnn_explainer"] if s != best_val_seed else df_s,
                n_bootstraps=1000,
                seed=42,
            )
            if s != best_val_seed:
                df_gnn_paired = df_s[
                    df_s["explainer"].isin(["gnn_explainer", "random"])
                    & df_s.apply(lambda r: (int(r["match_id"]), int(r["possession_id"])) in gnn_sub_keys, axis=1)
                ].copy()
                gate_gnn = compute_gate_d17_cluster_bootstrap(df_gnn_paired, n_bootstraps=1000, seed=42)
                gate_s = {**gate_full, "gnn_explainer": gate_gnn.get("gnn_explainer", {})}
            else:
                gate_s = gate_full

            # Adebayo đồng nhất trên toàn bộ adebayo_graphs (tái sử dụng eval masks khi adebayo == eval_graphs)
            seed_rows_by_expl: dict[str, list[dict[str, Any]]] = {}
            for rr in seed_rows:
                seed_rows_by_expl.setdefault(str(rr["explainer"]), []).append(rr)

            for expl_name in ["gnn_explainer", "pg_explainer", "edge_gradient", "progressive_pass", "last_edge"]:
                if expl_name == "pg_explainer":
                    tr_src = pg_eval_map[s] if reuse_eval_for_adb else pg_adb_map[s]
                    res_tr = [{"edge_mask": m, **mr} for m, mr in zip(tr_src["masks"], tr_src["metric_rows"], strict=True)]
                    res_rd = [{"edge_mask": m, **mr} for m, mr in zip(pg_adb_map[-s]["masks"], pg_adb_map[-s]["metric_rows"], strict=True)]
                    adb_used = adebayo_graphs
                else:
                    use_full_gnn = (expl_name != "gnn_explainer" or s == best_val_seed or len(eval_gnn_sub) == len(eval_graphs))
                    adb_used = adebayo_graphs if use_full_gnn else adebayo_gnn_sub
                    w = args.workers if expl_name in ("gnn_explainer", "edge_gradient") else 1
                    if reuse_eval_for_adb and len(adb_used) == len(eval_graphs) and len(masks_by_expl_seed[expl_name][s]) == len(eval_graphs):
                        ev_rows_e = seed_rows_by_expl[expl_name]
                        res_tr = [
                            {"edge_mask": masks_by_expl_seed[expl_name][s][(int(r["match_id"]), int(r["possession_id"]))], **r}
                            for r in ev_rows_e
                        ]
                    else:
                        res_tr = _run_laliga_parallel_explain(expl_name, m_s, mpnn_cfg, xai_cfg, adb_used, seed=eval_seed, workers=w)
                    res_rd = _run_laliga_parallel_explain(expl_name, r_s, mpnn_cfg, xai_cfg, adb_used, seed=eval_seed, workers=w)
                sims = [compute_mask_pair_similarity(a["edge_mask"], b["edge_mask"]) for a, b in zip(res_tr, res_rd, strict=True)]
                tr_df = float(np.mean([r["fidelity_plus"] - r["fidelity_minus"] for r in res_tr]))
                rd_df = float(np.mean([r["fidelity_plus"] - r["fidelity_minus"] for r in res_rd]))
                adebayo_seed_rows.append({
                    "ckpt_seed": s,
                    "explainer": expl_name,
                    "n_graphs": len(adb_used),
                    "mask_cosine_sim": round(float(np.mean([it["cosine"] for it in sims])), 4),
                    "mask_spearman_sim": round(float(np.mean([it["spearman"] for it in sims])), 4),
                    "mask_jaccard_topk": round(float(np.mean([it["jaccard"] for it in sims])), 4),
                    "trained_delta_fid": round(tr_df, 4),
                    "randomized_delta_fid": round(rd_df, 4),
                    "delta_fid_drop": round(tr_df - rd_df, 4),
                })

            for expl_name in LALIGA_CANONICAL_EXPLAINERS:
                sub = df_s[df_s["explainer"] == expl_name]
                d17_i = gate_s.get(expl_name, {})
                per_ckpt_rows.append({
                    "ckpt_seed": s,
                    "checkpoint_sha256": meta["sha256"][:12],
                    "explainer": expl_name,
                    "n_graphs": len(sub),
                    "fidelity_plus_mean": round(float(sub["fidelity_plus"].mean()), 4),
                    "fidelity_plus_std": round(float(sub["fidelity_plus"].std(ddof=1)), 4),
                    "fidelity_minus_mean": round(float(sub["fidelity_minus"].mean()), 4),
                    "fidelity_minus_std": round(float(sub["fidelity_minus"].std(ddof=1)), 4),
                    "delta_fidelity_mean": round(float((sub["fidelity_plus"] - sub["fidelity_minus"]).mean()), 4),
                    "sparsity_mean": round(float(sub["sparsity"].mean()), 4),
                    "deletion_auc_mean": round(float(sub["deletion_auc"].mean()), 4),
                    "insertion_auc_mean": round(float(sub["insertion_auc"].mean()), 4),
                    "zero_mask_fraction": round(float(sub["is_zero_collapsed"].mean()), 4),
                    "mean_max_mask": round(float(sub["max_edge_importance"].mean()), 4),
                    "gate_d17_delta_fid_diff": round(float(d17_i.get("mean_paired_diff", 0.0)), 4) if expl_name != "random" else 0.0,
                    "gate_d17_ci_lo": round(float(d17_i.get("ci_lower", 0.0)), 4) if expl_name != "random" else None,
                    "gate_d17_ci_hi": round(float(d17_i.get("ci_upper", 0.0)), 4) if expl_name != "random" else None,
                    "gate_d17_status": ("REF" if expl_name == "random" else ("PASS" if d17_i.get("gate_d17_pass", False) else "FAIL")),
                })

        by_ckpt_df = pd.DataFrame(per_ckpt_rows)
        save_atomic_csv(by_ckpt_df, out_dir / "xai_transfer_by_checkpoint.csv")

        adb_df = pd.DataFrame(adebayo_seed_rows)
        adb_summary_rows = []
        adb_map: dict[str, dict[str, Any]] = {}
        for expl_name in ["gnn_explainer", "pg_explainer", "edge_gradient", "progressive_pass", "last_edge"]:
            sub = adb_df[adb_df["explainer"] == expl_name]
            r_a = {
                "explainer": expl_name,
                "n_graphs": len(adebayo_graphs),
                "n_checkpoints": len(ckpt_metas),
                "mask_cosine_sim": round(float(sub["mask_cosine_sim"].mean()), 4),
                "mask_spearman_sim": round(float(sub["mask_spearman_sim"].mean()), 4),
                "mask_jaccard_topk": round(float(sub["mask_jaccard_topk"].mean()), 4),
                "delta_fid_drop": round(float(sub["delta_fid_drop"].mean()), 4),
                "delta_fid_drop_seed_std": round(float(sub["delta_fid_drop"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
            }
            adb_summary_rows.append(r_a)
            adb_map[expl_name] = r_a
        save_atomic_csv(pd.DataFrame(adb_summary_rows), out_dir / "xai_transfer_adebayo.csv")

        # Cross-seed similarity trên tập đồ thị chung qua cả 5 seeds (1.200 cho fast explainers, 300 cho GNNExplainer)
        cross_sim_ll: dict[str, dict[str, float]] = {}
        for expl_name in LALIGA_CANONICAL_EXPLAINERS:
            common_keys = sorted(set.intersection(*(set(masks_by_expl_seed[expl_name][int(s)].keys()) for s in args.seeds)))
            cos_l, sp_l, jac_l = [], [], []
            for i, s1 in enumerate(args.seeds):
                for s2 in args.seeds[i + 1 :]:
                    m1_map = masks_by_expl_seed[expl_name][int(s1)]
                    m2_map = masks_by_expl_seed[expl_name][int(s2)]
                    for k in common_keys:
                        sim = compute_mask_pair_similarity(m1_map[k], m2_map[k])
                        cos_l.append(sim["cosine"])
                        sp_l.append(sim["spearman"])
                        jac_l.append(sim["jaccard"])
            cross_sim_ll[expl_name] = {
                "cosine": round(float(np.mean(cos_l)), 4) if cos_l else 0.0,
                "spearman": round(float(np.mean(sp_l)), 4) if sp_l else 0.0,
                "jaccard": round(float(np.mean(jac_l)), 4) if jac_l else 0.0,
            }

        # Tổng hợp bảng RQ2 La Liga (tương thích schema cũ + thêm thống kê 5-seed)
        xai_summary_rows = []
        for expl_name in LALIGA_CANONICAL_EXPLAINERS:
            sub = by_ckpt_df[by_ckpt_df["explainer"] == expl_name]
            ref_r = sub[sub["ckpt_seed"] == best_val_seed].iloc[0]
            adb_r = adb_map.get(expl_name, {})
            cs = cross_sim_ll[expl_name]
            if expl_name == "random":
                d17_status = "REF"
                d17_diff: Any = "REF"
                d17_ci = "N/A"
                pass_rate = None
            else:
                pass_rate = round(float((sub["gate_d17_status"] == "PASS").mean()), 4)
                d17_status = "PASS" if pass_rate == 1.0 else ("PARTIAL" if pass_rate > 0.0 else "FAIL")
                d17_diff = round(float(sub["gate_d17_delta_fid_diff"].mean()), 4)
                d17_ci = f"[{float(sub['gate_d17_ci_lo'].mean()):.4f}, {float(sub['gate_d17_ci_hi'].mean()):.4f}]"

            xai_summary_rows.append({
                "explainer": expl_name,
                "n_graphs": len(eval_graphs),
                "n_checkpoints": len(ckpt_metas),
                "fidelity_plus_mean": round(float(sub["fidelity_plus_mean"].mean()), 4),
                "fidelity_plus_seed_std": round(float(sub["fidelity_plus_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "fidelity_plus_std": float(ref_r["fidelity_plus_std"]),
                "fidelity_minus_mean": round(float(sub["fidelity_minus_mean"].mean()), 4),
                "fidelity_minus_seed_std": round(float(sub["fidelity_minus_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "fidelity_minus_std": float(ref_r["fidelity_minus_std"]),
                "delta_fidelity_mean": round(float(sub["delta_fidelity_mean"].mean()), 4),
                "delta_fidelity_seed_std": round(float(sub["delta_fidelity_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "sparsity_mean": round(float(sub["sparsity_mean"].mean()), 4),
                "deletion_auc_mean": round(float(sub["deletion_auc_mean"].mean()), 4),
                "insertion_auc_mean": round(float(sub["insertion_auc_mean"].mean()), 4),
                "zero_mask_fraction": round(float(sub["zero_mask_fraction"].mean()), 4),
                "mean_max_mask": round(float(sub["mean_max_mask"].mean()), 4),
                "gate_d17_delta_fid_diff": d17_diff,
                "gate_d17_ci_95": d17_ci,
                "gate_d17_pass_rate": pass_rate,
                "gate_d17_status": d17_status,
                "cross_seed_mask_cosine": cs["cosine"],
                "cross_seed_mask_spearman": cs["spearman"],
                "cross_seed_mask_jaccard": cs["jaccard"],
                "adebayo_mask_cosine": adb_r.get("mask_cosine_sim"),
                "adebayo_delta_fid_drop": adb_r.get("delta_fid_drop"),
            })

        xai_summary_df = pd.DataFrame(xai_summary_rows)
        save_atomic_csv(xai_summary_df, out_dir / "xai_transfer_metrics.csv")

        # Robustness đa nhiễu 5 chế độ trên La Liga (đồng nhất trên pert_graphs, khử trùng lặp seed 456)
        stab_cfg = xai_cfg.get("stability", {})
        modes = tuple(stab_cfg.get("perturbations", PERTURBATION_MODES))
        node_std = float(stab_cfg.get("noise_std", 0.01))
        coord_std = float(stab_cfg.get("coord_noise_std", 0.02))
        edge_std = float(stab_cfg.get("edge_noise_std", 0.02))
        n_rep = int(stab_cfg.get("n_repeats", 3))
        n_pert_half = max(1, min(args.n_pert_samples, len(eval_graphs)) // 2)
        pert_graphs = (
            eval_graphs
            if args.n_pert_samples >= len(eval_graphs)
            else stratified_sample(eval_graphs, n_pos=n_pert_half, n_neg=n_pert_half, seed=eval_seed, min_edges=min_edges)
        )
        ref_scope_ll = f"ref_seed{best_val_seed}_{len(pert_graphs)}g"
        seed_scope_ll = f"5seed_{len(pert_graphs)}g"
        n_gnn_chunks_ll = max(4, min(args.workers, 10))
        non_random = ["gnn_explainer", "pg_explainer", "edge_gradient", "progressive_pass", "last_edge"]
        ref_ckpt_path = next(m["ckpt_path"] for m in ckpt_metas if int(m["seed"]) == best_val_seed)

        pert_payloads: list[dict[str, Any]] = []
        for expl_name in non_random:
            if expl_name == "gnn_explainer":
                for ci_chunk in range(n_gnn_chunks_ll):
                    ch_g = pert_graphs[ci_chunk::n_gnn_chunks_ll]
                    if not ch_g:
                        continue
                    pert_payloads.append({
                        "scope": ref_scope_ll,
                        "ckpt_seed": best_val_seed,
                        "ckpt_path": str(ref_ckpt_path),
                        "eval_seed": eval_seed + ci_chunk,
                        "pert_seed": 42 + ci_chunk,
                        "model_cfg": mpnn_cfg,
                        "xai_cfg": xai_cfg,
                        "node_in_dim": node_in_dim,
                        "edge_in_dim": edge_in_dim,
                        "explainer_name": expl_name,
                        "train_graphs": [],
                        "eval_graphs": ch_g,
                        "modes": modes,
                        "n_repeats": n_rep,
                        "node_noise_std": node_std,
                        "coord_noise_std": coord_std,
                        "edge_noise_std": edge_std,
                    })
            else:
                pert_payloads.append({
                    "scope": ref_scope_ll,
                    "ckpt_seed": best_val_seed,
                    "ckpt_path": str(ref_ckpt_path),
                    "eval_seed": eval_seed,
                    "pert_seed": 42,
                    "model_cfg": mpnn_cfg,
                    "xai_cfg": xai_cfg,
                    "node_in_dim": node_in_dim,
                    "edge_in_dim": edge_in_dim,
                    "explainer_name": expl_name,
                    "train_graphs": epl_train_500 if expl_name == "pg_explainer" else [],
                    "eval_graphs": pert_graphs,
                    "modes": modes,
                    "n_repeats": n_rep,
                    "node_noise_std": node_std,
                    "coord_noise_std": coord_std,
                    "edge_noise_std": edge_std,
                })
        for meta in ckpt_metas:
            if int(meta["seed"]) == int(best_val_seed):
                continue
            for expl_name in ["gnn_explainer", "pg_explainer", "edge_gradient"]:
                if expl_name == "gnn_explainer":
                    for ci_chunk in range(n_gnn_chunks_ll):
                        ch_g = pert_graphs[ci_chunk::n_gnn_chunks_ll]
                        if not ch_g:
                            continue
                        pert_payloads.append({
                            "scope": seed_scope_ll,
                            "ckpt_seed": int(meta["seed"]),
                            "ckpt_path": str(meta["ckpt_path"]),
                            "eval_seed": eval_seed + ci_chunk,
                            "pert_seed": 42 + ci_chunk,
                            "model_cfg": mpnn_cfg,
                            "xai_cfg": xai_cfg,
                            "node_in_dim": node_in_dim,
                            "edge_in_dim": edge_in_dim,
                            "explainer_name": expl_name,
                            "train_graphs": [],
                            "eval_graphs": ch_g,
                            "modes": modes,
                            "n_repeats": 2,
                            "node_noise_std": node_std,
                            "coord_noise_std": coord_std,
                            "edge_noise_std": edge_std,
                        })
                else:
                    pert_payloads.append({
                        "scope": seed_scope_ll,
                        "ckpt_seed": int(meta["seed"]),
                        "ckpt_path": str(meta["ckpt_path"]),
                        "eval_seed": eval_seed,
                        "pert_seed": 42,
                        "model_cfg": mpnn_cfg,
                        "xai_cfg": xai_cfg,
                        "node_in_dim": node_in_dim,
                        "edge_in_dim": edge_in_dim,
                        "explainer_name": expl_name,
                        "train_graphs": epl_train_500 if expl_name == "pg_explainer" else [],
                        "eval_graphs": pert_graphs,
                        "modes": modes,
                        "n_repeats": 2,
                        "node_noise_std": node_std,
                        "coord_noise_std": coord_std,
                        "edge_noise_std": edge_std,
                    })

        with ProcessPoolExecutor(max_workers=min(len(pert_payloads), args.workers)) as ex:
            raw_pert_ll = pd.concat(list(ex.map(_worker_laliga_perturbation, pert_payloads)), ignore_index=True)

        ref_for_5seed_ll = raw_pert_ll[
            (raw_pert_ll["scope"] == ref_scope_ll)
            & (raw_pert_ll["checkpoint_seed"] == best_val_seed)
            & (raw_pert_ll["explainer"].isin(["gnn_explainer", "pg_explainer", "edge_gradient"]))
            & (raw_pert_ll["repeat"] < 2)
        ].copy()
        ref_for_5seed_ll["scope"] = seed_scope_ll
        raw_pert_ll = pd.concat([raw_pert_ll, ref_for_5seed_ll], ignore_index=True)

        pert_by_seed = (
            raw_pert_ll.groupby(["scope", "checkpoint_seed", "explainer", "perturbation_mode"], as_index=False)
            .agg(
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
        )
        pert_sum_rows = []
        for sc in sorted(pert_by_seed["scope"].unique()):
            sc_df = pert_by_seed[pert_by_seed["scope"] == sc]
            for expl_name in non_random:
                for mode in modes:
                    sub = sc_df[(sc_df["explainer"] == expl_name) & (sc_df["perturbation_mode"] == mode)]
                    if sub.empty:
                        continue
                    pert_sum_rows.append({
                        "scope": sc,
                        "explainer": expl_name,
                        "perturbation_mode": mode,
                        "n_checkpoints": int(sub["checkpoint_seed"].nunique()),
                        "n_graphs_per_ckpt": len(pert_graphs),
                        "cosine_sim_mean": round(float(sub["cosine_sim_mean"].mean()), 4),
                        "cosine_sim_seed_std": round(float(sub["cosine_sim_mean"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                        "jaccard_topk_mean": round(float(sub["jaccard_topk_mean"].mean()), 4),
                        "spearman_rho_mean": round(float(sub["spearman_rho_mean"].mean()), 4),
                        "mean_abs_mask_diff": round(float(sub["mean_abs_mask_diff"].mean()), 4),
                        "abs_pred_prob_shift": round(float(sub["abs_pred_prob_shift"].mean()), 4),
                        "pert_zero_frac": round(float(sub["pert_zero_frac"].mean()), 4),
                    })
        save_atomic_csv(pd.DataFrame(pert_sum_rows), out_dir / "xai_transfer_reliability.csv")

        save_atomic_json(
            {
                "league": "La Liga 2015/16 (zero-shot transfer from EPL MPNN 5-seed ensemble)",
                "n_laliga_eval_graphs": len(eval_graphs),
                "n_gnn_seed_graphs": len(eval_gnn_sub),
                "n_adebayo_graphs": len(adebayo_graphs),
                "n_pert_graphs": len(pert_graphs),
                "canonical_laliga_sample_path": str((out_dir / "canonical_laliga_1200.csv").relative_to(PROJECT_ROOT)).replace("\\", "/") if out_dir.is_relative_to(PROJECT_ROOT) else str(out_dir / "canonical_laliga_1200.csv"),
                "canonical_laliga_sample_sha256": compute_file_sha256(out_dir / "canonical_laliga_1200.csv"),
                "n_pos_eval": n_pos_eval,
                "n_neg_eval": n_neg_eval,
                "pg_explainer_train_source": f"EPL train split ({len(epl_train_500)} graphs, zero La Liga leakage)",
                "val_selected_seed": best_val_seed,
                "checkpoints": [
                    {"seed": int(m["seed"]), "sha256": m["sha256"], "val_auc_pr": round(m["val_auc_pr"], 4)}
                    for m in ckpt_metas
                ],
                "explainers": list(LALIGA_CANONICAL_EXPLAINERS),
                "perturbation_modes": list(modes),
                "git": get_git_info(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            out_dir / "xai_transfer_manifest.json",
        )
        logger.info("Đã ghi toàn bộ kết quả RQ2 La Liga 6 phương pháp × 5 seeds vào %s", out_dir)
        print("\n=== BẢNG ĐỐI SÁNH XAI & KIỂM ĐỊNH GATE D17 TRÊN LA LIGA (RQ2) ===")
        print(xai_summary_df.to_string(index=False))

    if args.rq2_only:
        return 0

    # ==========================================================================
    # RQ3: HYBRID CENTRALITY GENERALIZATION & TOP PLAYER RANKINGS
    # ==========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("THỰC HIỆN RQ3: ĐÁNH GIÁ HYBRID CENTRALITY (ALPHA*=0.70) TRÊN LA LIGA")
    logger.info("=" * 60)

    events_df = pd.read_parquet(args.events_path)

    # 1. Tính số phút thi đấu toàn mùa từ lineups của 380 trận La Liga
    logger.info("Tính số phút thi đấu từ các tệp đội hình La Liga (%s)...", args.lineups_dir)
    minutes_df = compute_player_minutes(args.lineups_dir)

    # 2. Huấn luyện mô hình xT trên các sự kiện La Liga để làm ground truth tham chiếu
    logger.info("Huấn luyện mô hình Expected Threat (xT) trên dữ liệu La Liga...")
    xt_model = ExpectedThreatModel(n_cols=16, n_rows=12)
    xt_model.fit(events_df)

    # 3. Tính các chỉ số tham chiếu khách quan (xT/90, xA/90, Key Passes/90, Assists/90)
    logger.info("Tính các chỉ số kiến thiết tham chiếu từ events và lineups...")
    ref_df = compute_player_reference_stats(
        events_df=None,
        minutes_df=minutes_df,
        raw_json_dir=args.lineups_dir,
        cache_path="data/interim/cross_league_laliga/player_reference_stats.parquet",
    )
    xt_player_df = xt_model.compute_player_xt(events_df, minutes_df=minutes_df)
    ref_df = pd.merge(ref_df, xt_player_df[["player_id", "total_xt", "xt_per_90"]], on="player_id", how="left").fillna(0.0)

    # 4. Tính Betweenness Centrality truyền thống trên mạng lưới chuyền bóng phân tách theo đội
    logger.info("Tính Betweenness Centrality phân tách theo từng đội (lọc >=30 min/trận, gộp theo mùa)...")
    cent_df = compute_match_traditional_centrality(
        events_df=events_df,
        lineups_dir=args.lineups_dir,
        min_minutes_per_match=30.0,
        aggregate_level="match_to_season_weighted",
    )

    # 5. Trích xuất điểm XAI cầu thủ trên đồ thị và co rút toàn cục m = 20
    xai_raw_df = extract_player_xai_scores_fast(graphs)
    xai_player_df = apply_xai_shrinkage(xai_raw_df, shrinkage_m=20.0, min_possessions=30)

    # 6. Gộp dữ liệu Centrality + XAI + Phút thi đấu
    cent_clean = cent_df.drop(columns=[c for c in ["player_name", "team_name"] if c in cent_df.columns])
    merged_df = pd.merge(cent_clean, xai_player_df, on="player_id", how="inner")
    merged_df = pd.merge(merged_df, ref_df, on="player_id", how="inner")

    # Lọc cầu thủ đủ điều kiện: >= 90 phút thi đấu, loại thủ môn
    mins_col = "minutes_played" if "minutes_played" in merged_df.columns else "minutes"
    merged_df = merged_df[merged_df[mins_col] >= 90.0].copy()
    if "is_goalkeeper" in merged_df.columns:
        merged_df = merged_df[~merged_df["is_goalkeeper"]].copy()

    logger.info("Số cầu thủ La Liga đủ điều kiện đánh giá Hybrid Centrality: %d", len(merged_df))

    # 7. Tính Hybrid Centrality với alpha* = 0.70 đóng băng từ EPL
    alpha_frozen = 0.70
    merged_df["rank_centrality"] = percentile_rank(merged_df["betweenness"])
    merged_df["rank_xai"] = percentile_rank(merged_df["mean_importance"])
    merged_df["hybrid_centrality"] = alpha_frozen * merged_df["rank_centrality"] + (1.0 - alpha_frozen) * merged_df["rank_xai"]
    merged_df["hybrid_centrality_adj"] = merged_df["hybrid_centrality"]

    # 8. Tính Spearman rank correlation với các chỉ số tham chiếu
    metrics_to_correlate = ["xt_per_90", "xA_per_90", "key_passes_per_90", "assists_per_90"]
    corr_rows = []

    for met in metrics_to_correlate:
        if met not in merged_df.columns:
            continue
        y = merged_df[met]
        rho_hc, p_hc = spearmanr(merged_df["hybrid_centrality"], y)
        rho_cent, p_cent = spearmanr(merged_df["rank_centrality"], y)
        rho_xai, p_xai = spearmanr(merged_df["rank_xai"], y)
        gain = float(rho_hc - rho_cent)

        # Đánh giá OLS Delta R^2
        ols_res = evaluate_ols_delta_r2_laliga(
            merged_df,
            y_col=met,
            cent_col="rank_centrality",
            xai_col="rank_xai",
            n_boot=1000,
        )

        corr_rows.append(
            {
                "metric": met,
                "hybrid_centrality_spearman": round(float(rho_hc), 4),
                "hybrid_p_value": round(float(p_hc), 4),
                "pure_centrality_spearman": round(float(rho_cent), 4),
                "centrality_p_value": round(float(p_cent), 4),
                "pure_xai_spearman": round(float(rho_xai), 4),
                "xai_p_value": round(float(p_xai), 4),
                "gain_over_centrality": f"{gain:+.4f}",
                "ols_delta_r2": ols_res["delta_r2"],
                "ols_delta_r2_ci_95": f"[{ols_res['ci_lower']:.4f}, {ols_res['ci_upper']:.4f}]",
            }
        )

    corr_df = pd.DataFrame(corr_rows)
    save_atomic_csv(corr_df, out_dir / "hybrid_centrality_metrics.csv")
    logger.info("Đã ghi bảng tương quan Hybrid Centrality vào %s", out_dir / "hybrid_centrality_metrics.csv")
    print("\n=== BẢNG TƯƠNG QUAN HYBRID CENTRALITY TRÊN LA LIGA (RQ3) ===")
    print(corr_df.to_string(index=False))

    # 9. Xuất bảng Top 25 cầu thủ hàng đầu La Liga theo Hybrid Centrality
    top_cols = [
        "player_id",
        "player_name",
        "team_name",
        mins_col,
        "hybrid_centrality",
        "hybrid_centrality_adj",
        "rank_centrality",
        "rank_xai",
        "betweenness",
        "mean_importance",
        "xt_per_90",
        "xA_per_90",
        "key_passes_per_90",
        "assists",
    ]
    avail_top_cols = [c for c in top_cols if c in merged_df.columns]
    top_players = merged_df.sort_values(by="hybrid_centrality", ascending=False).head(25)[avail_top_cols].reset_index(drop=True)
    save_atomic_csv(top_players, out_dir / "hybrid_centrality_top_players.csv")
    logger.info("Đã ghi Top 25 cầu thủ La Liga vào %s", out_dir / "hybrid_centrality_top_players.csv")
    print("\n=== TOP 25 CẦU THỦ LA LIGA 2015/16 THEO HYBRID CENTRALITY ===")
    display_cols = [c for c in ["player_name", "team_name", mins_col, "hybrid_centrality", "rank_centrality", "rank_xai", "xt_per_90", "xA_per_90", "key_passes_per_90"] if c in top_players.columns]
    print(top_players[display_cols].to_string(index=False))

    # ==========================================================================
    # 10. TẠO PROVENANCE MANIFEST
    # ==========================================================================
    top_5_keys = [c for c in ["player_name", "team_name", "hybrid_centrality"] if c in top_players.columns]
    manifest = {
        "title": "Cross-League Zero-Shot Evaluation (Premier League 2015/16 -> La Liga 2015/16)",
        "source_domain": {
            "competition": "Premier League",
            "season": "2015/2016",
            "competition_id": 2,
            "season_id": 27,
            "matches": 380,
            "trained_models_dir": str(models_dir),
        },
        "target_domain": {
            "competition": "La Liga",
            "season": "2015/2016",
            "competition_id": 11,
            "season_id": 27,
            "matches": 380,
            "total_graphs": n_graphs,
            "processed_dir": str(args.processed_dir),
            "events_path": str(args.events_path),
        },
        "rq1_model_transfer": {
            "models_evaluated": list(transfer_df["model"].unique()),
            "best_model": "MPNN",
            "summary": transfer_df.to_dict(orient="records"),
        },
        "rq2_xai_transfer": {
            "explainers_evaluated": list(xai_summary_df["explainer"].unique()),
            "gate_d17_compliance": {row["explainer"]: row["gate_d17_status"] for _, row in xai_summary_df.iterrows()},
            "summary": xai_summary_df.to_dict(orient="records"),
        },
        "rq3_hybrid_centrality": {
            "frozen_alpha": alpha_frozen,
            "shrinkage_m": 20.0,
            "min_possessions": 30,
            "players_evaluated": len(merged_df),
            "correlations": corr_df.to_dict(orient="records"),
            "top_5_players": top_players[top_5_keys].head(5).to_dict(orient="records"),
        },
        "git": get_git_info(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    save_atomic_json(manifest, out_dir / "cross_league_manifest.json")
    logger.info("Đã tạo hoàn tất Cross-League Manifest tại %s", out_dir / "cross_league_manifest.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
