"""Các độ đo kiểm định độ ổn định đa tầng, xếp hạng cầu thủ và thiên lệch không gian (Phase 1 / RQ2).

Bao gồm:
    - Độ tương đồng cấp đồ thị: Top-k Jaccard, Cosine similarity, Spearman rank correlation.
    - Độ tương đồng bảng xếp hạng cầu thủ: Spearman rho, Kendall tau, Top-K Overlap,
      Rank-Biased Overlap (RBO, Webber et al. 2010), và Intraclass Correlation Coefficient ICC(2,1).
    - Kiểm chứng giả thuyết triệt tiêu nhiễu vi mô -> vĩ mô (n_poss stratification, split-half reliability).
    - Kiểm toán thiên lệch không gian sân bóng (Spatial Bias residualization).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr
from torch_geometric.data import Data

from xai_football.xai.metrics import resolve_top_k
from xai_football.xai.subgraph import select_important_edges


def compute_mask_pair_similarity(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    top_k: int | None = None,
) -> dict[str, float]:
    """Đo độ tương đồng giữa 2 edge_mask trên cùng một đồ thị."""
    a = np.asarray(mask_a, dtype=float)
    b = np.asarray(mask_b, dtype=float)
    n = len(a)
    if n == 0 or len(b) != n:
        return {"cosine": 1.0, "jaccard": 1.0, "spearman": 1.0}

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-12 and norm_b < 1e-12:
        cosine = 1.0
    elif norm_a < 1e-12 or norm_b < 1e-12:
        cosine = 0.0
    else:
        cosine = float(np.dot(a, b) / (norm_a * norm_b))

    k = resolve_top_k(n, top_k=top_k)
    set_a = set(np.where(select_important_edges(a, top_k=k))[0].tolist())
    set_b = set(np.where(select_important_edges(b, top_k=k))[0].tolist())
    union = len(set_a | set_b)
    jaccard = float(len(set_a & set_b) / union) if union > 0 else 1.0

    if n < 2 or np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        sp = 1.0 if np.allclose(a, b, atol=1e-10) else 0.0
    else:
        val, _ = spearmanr(a, b)
        sp = float(val) if not np.isnan(val) else 0.0

    return {"cosine": cosine, "jaccard": jaccard, "spearman": sp}


def compute_rbo(list_a: Sequence[Any], list_b: Sequence[Any], p: float = 0.9) -> float:
    """Tính Rank-Biased Overlap ngoại suy (Webber, Moffat & Zobel 2010) trên miền [0, 1]."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p của RBO phải nằm trong (0, 1), nhận được {p}")
    n = min(len(list_a), len(list_b))
    if n == 0:
        return 0.0

    seen_a: set[Any] = set()
    seen_b: set[Any] = set()
    overlap = 0
    rbo_sum = 0.0

    for d in range(1, n + 1):
        elem_a = list_a[d - 1]
        elem_b = list_b[d - 1]
        if elem_a == elem_b:
            overlap += 1
        else:
            if elem_a in seen_b:
                overlap += 1
            if elem_b in seen_a:
                overlap += 1
        seen_a.add(elem_a)
        seen_b.add(elem_b)
        agreement_d = overlap / float(d)
        rbo_sum += agreement_d * (p ** (d - 1))

    # Phần đuôi ngoại suy theo Webber et al. (2010) Eq. 32
    x_k = float(overlap)
    return float((1.0 - p) * rbo_sum + (p**n) * (x_k / float(n)))


def compute_icc_2_1(score_matrix: np.ndarray) -> float:
    """Tính Intraclass Correlation Coefficient ICC(2,1) (two-way random, single rater, agreement).

    Args:
        score_matrix: Ma trận kích thước [n_targets, k_raters] (cầu thủ x seeds).
    """
    Y = np.asarray(score_matrix, dtype=float)
    if Y.ndim != 2:
        raise ValueError("score_matrix phải có đúng 2 chiều [n_targets, k_raters]")
    n, k = Y.shape
    if n < 2 or k < 2:
        return float("nan")

    grand_mean = float(np.mean(Y))
    row_means = np.mean(Y, axis=1, keepdims=True)
    col_means = np.mean(Y, axis=0, keepdims=True)

    ss_total = float(np.sum((Y - grand_mean) ** 2))
    if ss_total < 1e-18:
        return 1.0

    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_rows = ss_rows / float(n - 1)
    ms_cols = ss_cols / float(k - 1)
    ms_err = ss_err / float((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / float(n))
    if denom <= 1e-18:
        return 1.0
    return float((ms_rows - ms_err) / denom)


def compute_player_ranking_stability(
    seed_scores_df: pd.DataFrame,
    seed_cols: Sequence[str],
    top_ks: Sequence[int] = (10, 20, 50),
    rbo_p: float = 0.9,
) -> dict[str, Any]:
    """Đánh giá độ ổn định bảng xếp hạng cầu thủ qua nhiều random seed.

    Args:
        seed_scores_df: DataFrame chứa cột `player_id` và các cột điểm ở từng seed.
        seed_cols: Tên các cột điểm (ít nhất 2 cột).
    """
    cols = list(seed_cols)
    df = seed_scores_df[["player_id"] + cols].dropna().copy()
    if len(df) < 5 or len(cols) < 2:
        raise ValueError("Cần tối thiểu 5 cầu thủ và 2 seed để tính độ ổn định xếp hạng.")

    ranked_lists: dict[str, list[Any]] = {}
    for c in cols:
        ordered = df.sort_values(by=[c, "player_id"], ascending=[False, True])
        ranked_lists[c] = ordered["player_id"].tolist()

    pair_rows: list[dict[str, Any]] = []
    for c1, c2 in combinations(cols, 2):
        v1 = df[c1].to_numpy(dtype=float)
        v2 = df[c2].to_numpy(dtype=float)
        rho_val = 1.0 if np.allclose(v1, v2, atol=1e-12) else float(spearmanr(v1, v2)[0])
        tau_val = 1.0 if np.allclose(v1, v2, atol=1e-12) else float(kendalltau(v1, v2)[0])
        if np.isnan(rho_val):
            rho_val = 0.0
        if np.isnan(tau_val):
            tau_val = 0.0

        row: dict[str, Any] = {
            "seed_a": c1,
            "seed_b": c2,
            "spearman_rho": rho_val,
            "kendall_tau": tau_val,
            f"rbo_p{rbo_p}": compute_rbo(ranked_lists[c1], ranked_lists[c2], p=rbo_p),
        }
        for k in top_ks:
            k_eff = min(k, len(df))
            s1 = set(ranked_lists[c1][:k_eff])
            s2 = set(ranked_lists[c2][:k_eff])
            row[f"top_{k}_overlap"] = float(len(s1 & s2) / float(k_eff))
        pair_rows.append(row)

    pairs_df = pd.DataFrame(pair_rows)
    icc = compute_icc_2_1(df[cols].to_numpy(dtype=float))

    summary: dict[str, Any] = {
        "n_players": int(len(df)),
        "n_seeds": int(len(cols)),
        "n_pairs": int(len(pairs_df)),
        "icc_2_1": round(float(icc), 4),
    }
    for metric_col in pairs_df.columns:
        if metric_col in ("seed_a", "seed_b"):
            continue
        summary[f"{metric_col}_mean"] = round(float(pairs_df[metric_col].mean()), 4)
        summary[f"{metric_col}_std"] = (
            round(float(pairs_df[metric_col].std(ddof=1)), 4) if len(pairs_df) > 1 else 0.0
        )
        summary[f"{metric_col}_min"] = round(float(pairs_df[metric_col].min()), 4)

    return {"summary": summary, "pairs_df": pairs_df}


def compute_spatial_bias_audit(
    player_df: pd.DataFrame,
    xai_col: str,
    spatial_col: str = "player_mean_x",
    targets: Sequence[str] = ("xA_per_90", "key_passes_per_90", "xt_per_90"),
) -> dict[str, Any]:
    """Kiểm tra thiên lệch vị trí sân bóng và giá trị thông tin phần dư của XAI."""
    cols = [xai_col, spatial_col] + [t for t in targets if t in player_df.columns]
    sub = player_df[cols].dropna().copy()
    if len(sub) < 15:
        return {"n_players": int(len(sub))}

    xai = sub[xai_col].to_numpy(dtype=float)
    spat = sub[spatial_col].to_numpy(dtype=float)

    if np.ptp(xai) < 1e-12 or np.ptp(spat) < 1e-12:
        sp_spat, p_sp_spat = 0.0, 1.0
        pr_spat, p_pr_spat = 0.0, 1.0
        residuals = xai - np.mean(xai)
        r2_spatial = 0.0
    else:
        sp_spat, p_sp_spat = spearmanr(xai, spat)
        pr_spat, p_pr_spat = pearsonr(xai, spat)
        slope, intercept = np.polyfit(spat, xai, deg=1)
        xai_hat = slope * spat + intercept
        residuals = xai - xai_hat
        ss_tot = float(np.sum((xai - np.mean(xai)) ** 2))
        ss_res = float(np.sum(residuals**2))
        r2_spatial = float(max(0.0, 1.0 - ss_res / ss_tot)) if ss_tot > 0 else 0.0

    out: dict[str, Any] = {
        "n_players": int(len(sub)),
        "spearman_xai_vs_spatial": round(float(sp_spat), 4),
        "spearman_spatial_p": round(float(p_sp_spat), 6),
        "pearson_xai_vs_spatial": round(float(pr_spat), 4),
        "pearson_spatial_p": round(float(p_pr_spat), 6),
        "r2_explained_by_spatial": round(r2_spatial, 4),
    }

    for tgt in targets:
        if tgt not in sub.columns:
            continue
        y = sub[tgt].to_numpy(dtype=float)
        if np.ptp(xai) < 1e-12:
            raw_sp, raw_p = 0.0, 1.0
        else:
            raw_sp, raw_p = spearmanr(xai, y)
        if np.ptp(residuals) < 1e-12:
            res_sp, res_p = 0.0, 1.0
        else:
            res_sp, res_p = spearmanr(residuals, y)
        out[f"raw_spearman_{tgt}"] = round(float(raw_sp), 4)
        out[f"raw_p_{tgt}"] = round(float(raw_p), 6)
        out[f"residual_spearman_{tgt}"] = round(float(res_sp), 4)
        out[f"residual_p_{tgt}"] = round(float(res_p), 6)

    return out


def compute_player_spatial_features(
    graphs: Sequence[Any], match_ids: set[int] | None = None
) -> pd.DataFrame:
    """Tính tọa độ tấn công trung bình `player_mean_x` (m), `player_mean_y` từ node features x."""
    sums_x: dict[int, float] = {}
    sums_y: dict[int, float] = {}
    weights: dict[int, float] = {}
    poss_cnt: dict[int, int] = {}
    fw_cnt: dict[int, int] = {}

    for g in graphs:
        mid = int(getattr(g, "match_id", 0))
        if match_ids is not None and mid not in match_ids:
            continue
        if not hasattr(g, "player_ids"):
            continue
        pids = g.player_ids.detach().cpu().numpy()
        x_np = g.x.detach().cpu().numpy()
        for i, pid in enumerate(pids):
            p = int(pid)
            w = max(1.0, float(x_np[i, 6] + x_np[i, 7])) if x_np.shape[1] >= 8 else 1.0
            sums_x[p] = sums_x.get(p, 0.0) + float(x_np[i, 4]) * 120.0 * w
            sums_y[p] = sums_y.get(p, 0.0) + float(x_np[i, 5]) * 80.0 * w
            weights[p] = weights.get(p, 0.0) + w
            poss_cnt[p] = poss_cnt.get(p, 0) + 1
            if x_np.shape[1] >= 4 and x_np[i, 3] > 0.5:
                fw_cnt[p] = fw_cnt.get(p, 0) + 1

    return pd.DataFrame(
        [
            {
                "player_id": p,
                "player_mean_x": round(sums_x[p] / max(1e-9, w), 3),
                "player_mean_y": round(sums_y[p] / max(1e-9, w), 3),
                "fw_role_share": round(fw_cnt.get(p, 0) / max(1, poss_cnt[p]), 3),
            }
            for p, w in weights.items()
        ]
    )


def compute_spatial_bias_significance(
    player_df: pd.DataFrame,
    xai_col: str,
    *,
    spatial_col: str = "player_mean_x",
    targets: Sequence[str] = ("xA_per_90", "key_passes_per_90", "xt_per_90"),
    cluster_col: str | None = "team_name",
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Kiểm định ý nghĩa thống kê suy giảm tương quan `raw - residual` sau khử nhiễu không gian."""
    from xai_football.evaluation.significance import test_correlation_attenuation

    need = [xai_col, spatial_col] + [t for t in targets if t in player_df.columns]
    extra = [cluster_col] if cluster_col and cluster_col in player_df.columns else []
    sub = player_df[list(dict.fromkeys(need + extra))].dropna(subset=[xai_col, spatial_col]).copy()
    if len(sub) < 15:
        return []

    xai = sub[xai_col].to_numpy(dtype=float)
    spat = sub[spatial_col].to_numpy(dtype=float)
    if np.ptp(xai) < 1e-12 or np.ptp(spat) < 1e-12:
        return []
    slope, intercept = np.polyfit(spat, xai, deg=1)
    sub["__xai_residual"] = xai - (slope * spat + intercept)
    c_use = cluster_col if cluster_col and cluster_col in sub.columns else None

    rows: list[dict[str, Any]] = []
    for tgt in targets:
        if tgt not in sub.columns:
            continue
        res = test_correlation_attenuation(
            sub, xai_col, "__xai_residual", tgt, cluster_col=c_use, n_boot=n_boot, seed=seed
        )
        rows.append({"target": tgt, **res})
    return rows


PERTURBATION_MODES: tuple[str, ...] = (
    "node_gaussian_noise",
    "pass_coord_perturbation",
    "edge_attr_gaussian_noise",
    "edge_removal",
    "structure_rewiring",
)


@torch.no_grad()
def _predict_single_graph_prob(
    model: torch.nn.Module, graph: Data, device: str | torch.device = "cpu"
) -> float:
    dev = torch.device(device)
    model.eval()
    g = graph.to(dev)
    batch = torch.zeros(g.x.shape[0], dtype=torch.long, device=dev)
    logit = model(
        x=g.x,
        edge_index=g.edge_index,
        edge_attr=getattr(g, "edge_attr", None),
        batch=batch,
    )
    return float(torch.sigmoid(logit.view(-1))[0].item())


def perturb_graph_variant(
    graph: Data,
    mode: str,
    rng: np.random.Generator,
    *,
    node_noise_std: float = 0.01,
    coord_noise_std: float = 0.02,
    edge_noise_std: float = 0.02,
    pitch_length: float = 120.0,
    pitch_width: float = 80.0,
) -> tuple[Data, np.ndarray | None]:
    """Tạo một bản sao đồ thị bị nhiễu theo mode cho kiểm định Robustness (Bước 8).

    Trả về `(perturbed_graph, kept_edge_indices)`. Với `edge_removal`, `kept_edge_indices`
    chứa các chỉ số cạnh gốc còn giữ lại (chiều dài E-1) để đối chiếu mask tương ứng.
    """
    if mode not in PERTURBATION_MODES:
        raise ValueError(f"Mode nhiễu '{mode}' không hợp lệ; hỗ trợ: {PERTURBATION_MODES}")

    g_pert = copy.copy(graph)
    n_edges = int(graph.edge_index.shape[1]) if graph.edge_index is not None else 0

    if mode == "node_gaussian_noise":
        noise = torch.tensor(
            rng.normal(0.0, node_noise_std, size=graph.x.shape),
            dtype=graph.x.dtype,
            device=graph.x.device,
        )
        g_pert.x = torch.clamp(graph.x + noise, min=0.0)
        return g_pert, None

    if mode == "pass_coord_perturbation":
        if (
            getattr(graph, "edge_attr", None) is None
            or graph.edge_attr.shape[1] < 7
            or n_edges == 0
        ):
            return g_pert, None
        ea = graph.edge_attr.detach().clone()
        coord_noise = torch.tensor(
            rng.normal(0.0, coord_noise_std, size=(n_edges, 4)),
            dtype=ea.dtype,
            device=ea.device,
        )
        ea[:, 0:4] = torch.clamp(ea[:, 0:4] + coord_noise, 0.0, 1.0)
        # Tính lại đồng bộ độ dài & sin/cos góc chuyền theo hệ tọa độ sân 120x80
        dx = (ea[:, 2] - ea[:, 0]) * pitch_length
        dy = (ea[:, 3] - ea[:, 1]) * pitch_width
        diagonal = math.hypot(pitch_length, pitch_width)
        dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
        ea[:, 4] = dist / diagonal
        ea[:, 5] = dy / dist
        ea[:, 6] = dx / dist
        g_pert.edge_attr = ea
        return g_pert, None

    if mode == "edge_attr_gaussian_noise":
        if getattr(graph, "edge_attr", None) is None or n_edges == 0:
            return g_pert, None
        ea = graph.edge_attr.detach().clone()
        cont_cols = [c for c in range(ea.shape[1]) if c not in (7, 8, 9)]
        noise = torch.tensor(
            rng.normal(0.0, edge_noise_std, size=(n_edges, len(cont_cols))),
            dtype=ea.dtype,
            device=ea.device,
        )
        for j, col_idx in enumerate(cont_cols):
            ea[:, col_idx] = ea[:, col_idx] + noise[:, j]
        ea[:, 0:5] = torch.clamp(ea[:, 0:5], 0.0, 1.0)
        if ea.shape[1] >= 7:
            norm = torch.sqrt(ea[:, 5] ** 2 + ea[:, 6] ** 2 + 1e-12)
            ea[:, 5] = ea[:, 5] / norm
            ea[:, 6] = ea[:, 6] / norm
        if ea.shape[1] > 10:
            ea[:, 10] = torch.clamp(ea[:, 10], 0.0, 1.0)
        if ea.shape[1] > 11:
            ea[:, 11] = torch.clamp(ea[:, 11], min=0.0)
        g_pert.edge_attr = ea
        return g_pert, None

    if mode == "edge_removal":
        if n_edges < 2:
            return g_pert, np.arange(n_edges, dtype=int)
        drop_idx = int(rng.integers(0, n_edges))
        keep_idx = np.array([i for i in range(n_edges) if i != drop_idx], dtype=int)
        keep_tensor = torch.tensor(keep_idx, dtype=torch.long, device=graph.edge_index.device)
        g_pert.edge_index = graph.edge_index[:, keep_tensor]
        if getattr(graph, "edge_attr", None) is not None:
            g_pert.edge_attr = graph.edge_attr[keep_tensor]
        return g_pert, keep_idx

    # mode == "structure_rewiring": xáo trộn ngẫu nhiên cạnh kết nối nhưng giữ nguyên x & túi edge_attr
    if n_edges >= 2 and graph.edge_index is not None:
        src = graph.edge_index[0].detach().clone()
        dst = graph.edge_index[1].detach().clone()
        orig_pairs = list(zip(src.tolist(), dst.tolist(), strict=True))
        new_src, new_dst = src, dst
        for _ in range(10):
            perm_s = rng.permutation(n_edges)
            perm_d = rng.permutation(n_edges)
            cand_s = src[torch.tensor(perm_s, dtype=torch.long, device=src.device)]
            cand_d = dst[torch.tensor(perm_d, dtype=torch.long, device=dst.device)]
            if list(zip(cand_s.tolist(), cand_d.tolist(), strict=True)) != orig_pairs:
                new_src, new_dst = cand_s, cand_d
                break
        g_pert.edge_index = torch.stack([new_src, new_dst], dim=0)
    return g_pert, None


def evaluate_multi_perturbation_reliability(
    model: torch.nn.Module,
    explainer_builders: dict[str, Any],
    graphs: Sequence[Data],
    modes: Sequence[str] = PERTURBATION_MODES,
    *,
    n_repeats: int = 3,
    seed: int = 42,
    node_noise_std: float = 0.01,
    coord_noise_std: float = 0.02,
    edge_noise_std: float = 0.02,
    zero_tol: float = 1e-8,
    device: str | torch.device = "cpu",
) -> pd.DataFrame:
    """Đo lường Robustness của từng explainer trên nhiều kiểu nhiễu đầu vào và cấu trúc."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    base_probs = [_predict_single_graph_prob(model, g, device=device) for g in graphs]
    for expl_name, expl_obj in explainer_builders.items():
        base_results = []
        for idx, g in enumerate(graphs):
            per_graph_seed = (seed * 1000003 + idx * 37 + 17) & 0x7FFFFFFF
            torch.manual_seed(per_graph_seed)
            np.random.seed(per_graph_seed % (2**31 - 1))
            base_results.append(expl_obj.explain_graph(g, graph_index=idx, target_class=1))

        for mode in modes:
            for idx, (g, base_res, base_p) in enumerate(
                zip(graphs, base_results, base_probs, strict=True)
            ):
                base_mask = np.asarray(base_res.edge_mask, dtype=float)
                base_max = float(np.max(base_mask)) if base_mask.size else 0.0
                base_zero = bool(base_max <= zero_tol)

                for rep in range(n_repeats):
                    g_pert, keep_idx = perturb_graph_variant(
                        g,
                        mode,
                        rng,
                        node_noise_std=node_noise_std,
                        coord_noise_std=coord_noise_std,
                        edge_noise_std=edge_noise_std,
                    )
                    pert_prob = _predict_single_graph_prob(model, g_pert, device=device)

                    # Giữ cùng per-graph seed khi tối ưu lại để tách nhiễu dữ liệu khỏi nhiễu seed
                    per_graph_seed = (seed * 1000003 + idx * 37 + 17) & 0x7FFFFFFF
                    torch.manual_seed(per_graph_seed)
                    np.random.seed(per_graph_seed % (2**31 - 1))
                    pert_res = expl_obj.explain_graph(g_pert, graph_index=idx, target_class=1)
                    pert_mask = np.asarray(pert_res.edge_mask, dtype=float)
                    pert_max = float(np.max(pert_mask)) if pert_mask.size else 0.0
                    pert_zero = bool(pert_max <= zero_tol)

                    ref_mask = base_mask[keep_idx] if keep_idx is not None else base_mask
                    sim = compute_mask_pair_similarity(ref_mask, pert_mask)
                    mad = (
                        float(np.mean(np.abs(ref_mask - pert_mask)))
                        if len(ref_mask) == len(pert_mask) and len(ref_mask) > 0
                        else 0.0
                    )
                    rows.append(
                        {
                            "explainer": expl_name,
                            "perturbation_mode": mode,
                            "graph_index": idx,
                            "match_id": int(getattr(g, "match_id", 0)),
                            "possession_id": int(getattr(g, "possession_id", 0)),
                            "repeat": rep,
                            "cosine_sim": sim["cosine"],
                            "jaccard_topk": sim["jaccard"],
                            "spearman_rho": sim["spearman"],
                            "mean_abs_mask_diff": mad,
                            "abs_pred_prob_shift": abs(pert_prob - base_p),
                            "base_zero_mask": base_zero,
                            "pert_zero_mask": pert_zero,
                            "pert_max_mask": pert_max,
                        }
                    )

    return pd.DataFrame(rows)
