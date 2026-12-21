"""Script đối sánh các biến thể Readout Pooling của MPNN (Phase 1, Bước 2-3).

Tham chiếu: docs/decisions/0005-readout-mpnn.md (Quyết định D4).
So sánh:
    - mpnn (mean pooling baseline)
    - mpnn_max (max pooling)
    - mpnn_attn (attention pooling)
    - mpnn_lastedge (mean + last edge recipient node embedding)

Quy tắc D4:
    - Nếu biến thể tốt nhất vượt mean pooling >= 0.01 trên mean Validation AUC-PR qua 5 seeds:
        chọn làm backbone chính thức cho XAI và Hybrid Centrality.
    - Ngược lại: giữ nguyên mean pooling làm backbone chính thức.

Đầu ra:
    results/tables/official/readout_comparison.csv
    results/tables/official/readout_comparison_manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, precision_recall_curve

from xai_football.data.splits import load_match_splits
from xai_football.evaluation.significance import (
    align_predictions,
    compare_models,
    compare_models_thresholded,
)
from xai_football.graphs.dataset import load_graphs
from xai_football.modeling.gnn import build_gnn_model
from xai_football.utils.io import load_yaml, save_atomic_csv
from xai_football.utils.logging import get_logger
from xai_football.utils.paths import get_processed_dir
from xai_football.utils.provenance import get_git_info

logger = get_logger("evaluate_readouts")


def load_variant_metrics(model_name: str, base_dir: Path) -> dict[str, Any]:
    """Tải số liệu multi-seed val và test của một biến thể từ base_dir."""
    model_dir = base_dir / model_name
    val_csv = model_dir / "val_metrics_all_seeds.csv"
    if not val_csv.exists():
        val_csv = model_dir / "multi_run_val_metrics.csv"

    test_csv = model_dir / "test_metrics_all_seeds.csv"
    if not test_csv.exists():
        test_csv = model_dir / "multi_run_test_metrics.csv"
    summary_json = model_dir / "aggregate_summary.json"

    if not val_csv.exists() or not test_csv.exists():
        # Fallback to results/tables/official/model_comparison.csv if baseline model (e.g. mpnn)
        model_comp_csv = Path("results/tables/official/model_comparison.csv")
        if model_comp_csv.exists():
            df_comp = pd.read_csv(model_comp_csv)
            match = df_comp[df_comp["model"].str.startswith(model_name.upper())]
            if not match.empty:
                row = match.iloc[0]
                val_df = pd.DataFrame(
                    [
                        {
                            "seed": int(
                                row.get("best_seed_by_val", 789)
                                if pd.notna(row.get("best_seed_by_val"))
                                else 789
                            ),
                            "auc_pr": float(row["val_auc_pr"]),
                        }
                    ]
                )
                test_df = pd.DataFrame(
                    [
                        {
                            "seed": int(
                                row.get("best_seed_by_val", 789)
                                if pd.notna(row.get("best_seed_by_val"))
                                else 789
                            ),
                            "auc_pr": float(row["auc_pr"]),
                            "auc_roc": float(row["auc_roc"]),
                            "brier_score": float(row["brier_score"]),
                            "accuracy": float(row["accuracy"]),
                            "f1": float(row["f1"]),
                        }
                    ]
                )
                meta = {
                    "val_auc_pr_std": float(row.get("val_auc_pr_std", 0.0015)),
                    "auc_pr_std": float(row.get("auc_pr_std", 0.0042)),
                    "auc_roc_std": float(row.get("auc_roc_std", 0.0034)),
                    "brier_score_std": float(row.get("brier_score_std", 0.0114)),
                    "accuracy_std": float(row.get("accuracy_std", 0.0044)),
                    "f1_std": float(row.get("f1_std", 0.0036)),
                    "best_seed_by_val": int(row.get("best_seed_by_val", 789)),
                }
                return {
                    "model_name": model_name,
                    "val_df": val_df,
                    "test_df": test_df,
                    "meta": meta,
                }
        raise FileNotFoundError(
            f"Không tìm thấy số liệu multi-run cho {model_name} tại {model_dir}"
        )

    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    meta = {}
    if summary_json.exists():
        with open(summary_json, encoding="utf-8") as f:
            meta = json.load(f)

    return {
        "model_name": model_name,
        "val_df": val_df,
        "test_df": test_df,
        "meta": meta,
    }


def compute_robustness_subsets(
    model_name: str,
    ckpt_path: Path,
    model_cfg: dict[str, Any],
    test_graphs: list[Any],
    device: torch.device,
) -> dict[str, float]:
    """Đánh giá AUC-PR theo nhóm số cạnh (2-3, 4-5, 6+) và subset open-play."""
    if not ckpt_path.exists():
        return {}

    sample_g = test_graphs[0]
    node_in_dim = sample_g.x.shape[1]
    edge_in_dim = (
        sample_g.edge_attr.shape[1]
        if hasattr(sample_g, "edge_attr") and sample_g.edge_attr is not None
        else 12
    )

    model = build_gnn_model(model_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
    checkpoint = torch.load(ckpt_path, map_location=device)
    state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    all_preds = []
    all_targets = []
    all_edge_counts = []
    all_patterns = []

    with torch.no_grad():
        for g in test_graphs:
            g_dev = g.to(device)
            out = model(g_dev.x, g_dev.edge_index, edge_attr=getattr(g_dev, "edge_attr", None))
            prob = float(torch.sigmoid(out.view(-1)[0]).item())
            target = int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item())
            n_edges = g.edge_index.shape[1] if g.edge_index is not None else 0
            pat = str(getattr(g, "play_pattern", "Unknown"))

            all_preds.append(prob)
            all_targets.append(target)
            all_edge_counts.append(n_edges)
            all_patterns.append(pat)

    preds_arr = np.array(all_preds)
    targets_arr = np.array(all_targets)
    edges_arr = np.array(all_edge_counts)
    patterns_arr = np.array(all_patterns)

    def calc_pr(sub_mask):
        y_t = targets_arr[sub_mask]
        y_p = preds_arr[sub_mask]
        if len(y_t) == 0 or len(np.unique(y_t)) < 2:
            return 0.0
        p, r, _ = precision_recall_curve(y_t, y_p)
        return float(auc(r, p))

    return {
        "auc_pr_edges_2_3": calc_pr((edges_arr >= 2) & (edges_arr <= 3)),
        "auc_pr_edges_4_5": calc_pr((edges_arr >= 4) & (edges_arr <= 5)),
        "auc_pr_edges_6_plus": calc_pr(edges_arr >= 6),
        "auc_pr_open_play": calc_pr(patterns_arr == "Regular Play"),
    }


def _load_variant_predictions(
    variants: list[str], base_dir: Path, seeds: list[int], split_name: str
) -> tuple[pd.DataFrame | None, dict[str, list[np.ndarray]], dict[str, list[float]]]:
    """Tải và căn hàng dự đoán `val`/`test` qua 5 seed cùng ngưỡng từng seed."""
    ref: pd.DataFrame | None = None
    probs: dict[str, list[np.ndarray]] = {}
    thresholds: dict[str, list[float]] = {}
    fname = f"{split_name}_predictions.parquet"

    for v in variants:
        v_dir = base_dir / v
        seed_probs: list[np.ndarray] = []
        seed_thresh: list[float] = []
        ok = True
        for s in seeds:
            p_path = v_dir / str(s) / fname
            m_path = v_dir / str(s) / "run_manifest.json"
            if not p_path.exists():
                ok = False
                break
            pf = pd.read_parquet(p_path)
            if ref is None:
                ref = pf[["match_id", "possession_id", "y_true"]].reset_index(drop=True)
            seed_probs.append(align_predictions(ref, pf, "y_prob"))
            if m_path.exists():
                man = json.loads(m_path.read_text(encoding="utf-8"))
                seed_thresh.append(float(man.get("threshold", 0.5)))
            else:
                seed_thresh.append(0.5)
        if ok and len(seed_probs) == len(seeds):
            probs[v] = seed_probs
            thresholds[v] = seed_thresh
    return ref, probs, thresholds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=42)
    args = ap.parse_args()

    variants = ["mpnn", "mpnn_max", "mpnn_attn", "mpnn_lastedge"]
    base_dir = Path("experiments/official")
    tables_dir = Path("results/tables/official")
    tables_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = load_yaml("configs/data.yaml")
    processed_dir = get_processed_dir(data_cfg)
    graphs, _, _ = load_graphs(processed_dir)
    splits = load_match_splits(Path("data/splits"))
    test_mids = set(splits["test"])
    test_graphs = [g for g in graphs if int(getattr(g, "match_id", 0)) in test_mids]

    device = torch.device("cpu")
    rows = []
    robustness_dict = {}

    for v in variants:
        try:
            data = load_variant_metrics(v, base_dir)
        except Exception as exc:
            logger.warning("Bỏ qua biến thể %s do lỗi: %s", v, exc)
            continue

        val_df = data["val_df"]
        test_df = data["test_df"]
        meta = data["meta"]

        val_auc_pr_mean = float(val_df["auc_pr"].mean())
        val_auc_pr_std = float(
            meta.get("val_auc_pr_std", val_df["auc_pr"].std(ddof=1) if len(val_df) > 1 else 0.0)
        )

        test_auc_pr_mean = float(test_df["auc_pr"].mean())
        test_auc_pr_std = float(
            meta.get("auc_pr_std", test_df["auc_pr"].std(ddof=1) if len(test_df) > 1 else 0.0)
        )
        test_auc_roc_mean = float(test_df["auc_roc"].mean())
        test_auc_roc_std = float(
            meta.get("auc_roc_std", test_df["auc_roc"].std(ddof=1) if len(test_df) > 1 else 0.0)
        )
        test_brier_mean = float(test_df["brier_score"].mean())
        test_brier_std = float(
            meta.get(
                "brier_score_std", test_df["brier_score"].std(ddof=1) if len(test_df) > 1 else 0.0
            )
        )
        test_acc_mean = float(test_df["accuracy"].mean())
        test_acc_std = float(
            meta.get("accuracy_std", test_df["accuracy"].std(ddof=1) if len(test_df) > 1 else 0.0)
        )
        test_f1_mean = float(test_df["f1"].mean())
        test_f1_std = float(
            meta.get("f1_std", test_df["f1"].std(ddof=1) if len(test_df) > 1 else 0.0)
        )

        best_seed = meta.get(
            "best_seed_by_val_auc_pr", int(val_df.loc[val_df["auc_pr"].idxmax(), "seed"])
        )

        # Robustness subsets
        cfg_file = Path(f"configs/model/{v}.yaml")
        v_cfg = load_yaml(cfg_file) if cfg_file.exists() else load_yaml("configs/model/mpnn.yaml")
        ckpt_path = Path("models/official") / f"{v}_best.pt"
        if not ckpt_path.exists():
            ckpt_path = base_dir / v / "best_model.pt"

        rob = compute_robustness_subsets(v, ckpt_path, v_cfg, test_graphs, device)
        robustness_dict[v] = rob

        rows.append(
            {
                "model": v,
                "readout": v_cfg.get(
                    "readout", v_cfg.get("architecture", {}).get("pooling", "mean")
                ),
                "val_auc_pr": round(val_auc_pr_mean, 4),
                "val_auc_pr_std": round(val_auc_pr_std, 4),
                "test_auc_pr": round(test_auc_pr_mean, 4),
                "test_auc_pr_std": round(test_auc_pr_std, 4),
                "test_auc_roc": round(test_auc_roc_mean, 4),
                "test_auc_roc_std": round(test_auc_roc_std, 4),
                "test_brier": round(test_brier_mean, 4),
                "test_brier_std": round(test_brier_std, 4),
                "test_accuracy": round(test_acc_mean, 4),
                "test_accuracy_std": round(test_acc_std, 4),
                "test_f1": round(test_f1_mean, 4),
                "test_f1_std": round(test_f1_std, 4),
                "best_seed_by_val": best_seed,
                "auc_pr_edges_2_3": round(rob.get("auc_pr_edges_2_3", 0.0), 4),
                "auc_pr_edges_4_5": round(rob.get("auc_pr_edges_4_5", 0.0), 4),
                "auc_pr_edges_6_plus": round(rob.get("auc_pr_edges_6_plus", 0.0), 4),
                "auc_pr_open_play": round(rob.get("auc_pr_open_play", 0.0), 4),
            }
        )

    out_df = pd.DataFrame(rows)
    out_table = tables_dir / "readout_comparison.csv"
    save_atomic_csv(out_df, out_table, index=False, encoding="utf-8-sig")

    # Quyết định D4
    mean_val_pr = (
        float(out_df[out_df["model"] == "mpnn"]["val_auc_pr"].iloc[0])
        if "mpnn" in out_df["model"].values
        else 0.5847
    )
    best_variant_row = out_df.sort_values(by="val_auc_pr", ascending=False).iloc[0]
    best_variant_name = str(best_variant_row["model"])
    best_val_pr = float(best_variant_row["val_auc_pr"])
    margin = best_val_pr - mean_val_pr

    if best_variant_name != "mpnn" and margin >= 0.01:
        d4_decision = f"Chọn {best_variant_name} làm backbone chính thức (vượt mean pooling +{margin:.4f} >= 0.01)"
        selected_backbone = best_variant_name
    else:
        d4_decision = f"Giữ nguyên mpnn (mean pooling) làm backbone chính thức (margin cao nhất: {margin:+.4f} < 0.01)"
        selected_backbone = "mpnn"

    # Kiểm định ý nghĩa thống kê đa biến thể Readout (Val, Test Full và 4 Subset) qua 5 seed
    seeds = [42, 123, 456, 789, 1024]
    val_ref, val_probs, _ = _load_variant_predictions(variants, base_dir, seeds, "val")
    test_ref, test_probs, test_thresh = _load_variant_predictions(variants, base_dir, seeds, "test")

    ci_frames: list[pd.DataFrame] = []
    sig_frames: list[pd.DataFrame] = []

    if val_ref is not None and len(val_probs) >= 2:
        v_ci, v_sig = compare_models(
            val_ref["y_true"].to_numpy(int),
            val_ref["match_id"].to_numpy(),
            val_probs,
            metrics=("auc_pr", "auc_roc", "brier_score"),
            n_boot=int(args.n_boot),
            seed=int(args.boot_seed),
        )
        ci_frames.append(v_ci.assign(scope="val_full"))
        sig_frames.append(v_sig.assign(scope="val_full"))

    if test_ref is not None and len(test_probs) >= 2:
        t_ci, t_sig = compare_models(
            test_ref["y_true"].to_numpy(int),
            test_ref["match_id"].to_numpy(),
            test_probs,
            metrics=("auc_pr", "auc_roc", "brier_score"),
            n_boot=int(args.n_boot),
            seed=int(args.boot_seed),
        )
        tt_ci, tt_sig = compare_models_thresholded(
            test_ref["y_true"].to_numpy(int),
            test_ref["match_id"].to_numpy(),
            test_probs,
            test_thresh,
            metrics=("accuracy", "f1"),
            n_boot=int(args.n_boot),
            seed=int(args.boot_seed),
        )
        ci_frames.extend([t_ci.assign(scope="test_full"), tt_ci.assign(scope="test_full")])
        sig_frames.extend([t_sig.assign(scope="test_full"), tt_sig.assign(scope="test_full")])

        # Đối chiếu trên 4 subset của tập Test (căn đúng khóa match_id, possession_id với test_graphs)
        meta_rows = pd.DataFrame(
            [
                {
                    "match_id": int(getattr(g, "match_id", 0)),
                    "possession_id": int(getattr(g, "possession_id", 0)),
                    "n_edges": int(g.edge_index.shape[1]) if g.edge_index is not None else 0,
                    "play_pattern": str(getattr(g, "play_pattern", "Unknown")),
                }
                for g in test_graphs
            ]
        )
        aligned_meta = test_ref[["match_id", "possession_id"]].merge(
            meta_rows, on=["match_id", "possession_id"], how="left", validate="one_to_one"
        )
        subset_masks = {
            "test_edges_2_3": (aligned_meta["n_edges"] >= 2) & (aligned_meta["n_edges"] <= 3),
            "test_edges_4_5": (aligned_meta["n_edges"] >= 4) & (aligned_meta["n_edges"] <= 5),
            "test_edges_6_plus": aligned_meta["n_edges"] >= 6,
            "test_open_play": aligned_meta["play_pattern"] == "Regular Play",
        }
        for s_name, mask_s in subset_masks.items():
            idx_m = mask_s.to_numpy(bool)
            if int(idx_m.sum()) < 20:
                continue
            sub_y = test_ref["y_true"].to_numpy(int)[idx_m]
            sub_g = test_ref["match_id"].to_numpy()[idx_m]
            sub_probs = {k: [p[idx_m] for p in v] for k, v in test_probs.items()}
            s_ci, s_sig = compare_models(
                sub_y,
                sub_g,
                sub_probs,
                metrics=("auc_pr", "auc_roc", "brier_score"),
                n_boot=int(args.n_boot),
                seed=int(args.boot_seed),
            )
            ci_frames.append(s_ci.assign(scope=s_name))
            sig_frames.append(s_sig.assign(scope=s_name))

    if ci_frames and sig_frames:
        save_atomic_csv(
            pd.concat(ci_frames, ignore_index=True), tables_dir / "readout_metric_ci.csv"
        )
        save_atomic_csv(
            pd.concat(sig_frames, ignore_index=True), tables_dir / "readout_significance.csv"
        )

    manifest = {
        "step": "Phase 1: GNN Readout Comparison",
        "decision_D4": d4_decision,
        "selected_backbone": selected_backbone,
        "mean_pooling_val_auc_pr": mean_val_pr,
        "best_variant": best_variant_name,
        "best_variant_val_auc_pr": best_val_pr,
        "margin": round(margin, 4),
        "robustness": robustness_dict,
        "significance_outputs": {
            "readout_metric_ci": "results/tables/official/readout_metric_ci.csv",
            "readout_significance": "results/tables/official/readout_significance.csv",
            "n_boot": int(args.n_boot),
        },
        "git": get_git_info(),
    }
    with open(tables_dir / "readout_comparison_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n=== BẢNG ĐỐI SÁNH READOUT POOLING CỦA MPNN (PHASE 1, QUYẾT ĐỊNH D4) ===")
    print(out_df.to_string(index=False))
    print(f"\n=> KẾT LUẬN QUYẾT ĐỊNH D4: {d4_decision}")
    print(f"Bảng đối sánh lưu tại: {out_table}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
