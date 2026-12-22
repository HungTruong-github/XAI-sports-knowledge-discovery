"""Bước 7 — Chạy giải thích mô hình GNN và Baseline (XAI Pipeline).

Tham chiếu: configs/xai.yaml và docs/Quy_trinh_XAI_Football.md, mục 7.
Cách dùng:
    python scripts/08_explain.py --config configs/data.yaml --explainer gnn_explainer --limit 20
    python scripts/08_explain.py --config configs/data.yaml --explainer all --limit 50

Đầu ra:
    results/xai/<run_name>/<model_name>/<run_id>/xai_run_manifest.json
    results/xai/<run_name>/<model_name>/<run_id>/explanations.parquet
    results/xai/<run_name>/<model_name>/<run_id>/xai_metrics_by_graph.csv
    results/xai/<run_name>/<model_name>/<run_id>/xai_metrics_summary.csv
    results/xai/<run_name>/<model_name>/<run_id>/top_passes_importance.csv
    results/xai/<run_name>/<model_name>/<run_id>/shap_feature_importance.csv (nếu bật SHAP)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from xai_football.data.collect import get_dataset_checksum_summary  # noqa: E402
from xai_football.data.splits import load_match_splits  # noqa: E402
from xai_football.graphs.dataset import load_graphs  # noqa: E402
from xai_football.modeling.baselines import (  # noqa: E402
    graphs_to_tabular_dataset,
)
from xai_football.modeling.gnn import build_gnn_model  # noqa: E402
from xai_football.utils.io import load_yaml  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402
from xai_football.utils.paths import get_processed_dir  # noqa: E402
from xai_football.utils.provenance import compute_file_sha256, get_git_info  # noqa: E402
from xai_football.utils.seed import seed_everything  # noqa: E402
from xai_football.xai.explainers import (  # noqa: E402
    FootballPGExplainer,
    build_explainer,
)
from xai_football.xai.metrics import (  # noqa: E402
    compute_sparsity_fidelity_curve,
    evaluate_explanation_quality,
    resolve_top_k,
)
from xai_football.xai.sampling import (  # noqa: E402
    get_size_bucket,
    save_sample_manifest,
    stratified_sample,
)
from xai_football.xai.shap_baseline import explain_tabular_baseline_shap  # noqa: E402
from xai_football.xai.subgraph import (  # noqa: E402
    aggregate_player_importance,
    map_explanation_to_passes,
)

logger = get_logger("explain")


def load_best_model_for_xai(
    model_name: str,
    run_name: str,
    model_cfg: dict[str, Any],
    sample_graph: Any,
    device: torch.device,
    checkpoint_path: str | Path | None = None,
) -> tuple[torch.nn.Module, Path, str]:
    """Tải checkpoint mô hình đã kiểm chứng tốt nhất để giải thích."""
    if checkpoint_path is not None:
        ckpt_path = Path(checkpoint_path)
    else:
        ckpt_path = Path("models") / run_name / f"{model_name}_best.pt"
        if not ckpt_path.exists():
            ckpt_path = Path("experiments") / run_name / model_name / "best_model.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint mô hình {model_name} tại {ckpt_path}. "
            f"Hãy chạy scripts/06_train.py trước."
        )

    node_in_dim = sample_graph.x.shape[1]
    edge_in_dim = (
        sample_graph.edge_attr.shape[1]
        if hasattr(sample_graph, "edge_attr") and sample_graph.edge_attr is not None
        else 12
    )

    model = build_gnn_model(model_cfg, node_in_dim=node_in_dim, edge_in_dim=edge_in_dim)
    checkpoint = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    ckpt_sha = compute_file_sha256(ckpt_path)
    logger.info("Đã tải mô hình %s từ %s (SHA-256: %s)", model_name, ckpt_path, ckpt_sha[:12])
    return model, ckpt_path, ckpt_sha


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--model-name", default="mpnn", help="Backbone giải thích (mặc định: mpnn)")
    parser.add_argument("--model-config", default=None, help="Đường dẫn file config mô hình")
    parser.add_argument("--xai-config", default="configs/xai.yaml")
    parser.add_argument("--split-config", default="configs/split.yaml")
    parser.add_argument(
        "--explainer",
        default="gnn_explainer",
        choices=[
            "gnn_explainer",
            "pg_explainer",
            "random",
            "last_edge",
            "progressive_pass",
            "edge_gradient",
            "all",
        ],
        help="Thuật toán giải thích",
    )
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè random seed từ xai.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--sample-mode",
        default=None,
        choices=["pilot", "official", "custom", "head"],
        help="Chế độ lấy mẫu phân tầng theo D7 (pilot=150, official=1500, head=lấy đầu)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Số lượng đồ thị giải thích mẫu")
    parser.add_argument("--shard-idx", type=int, default=0, help="Chỉ số shard (0-based)")
    parser.add_argument("--num-shards", type=int, default=1, help="Tổng số shards song song")
    parser.add_argument(
        "--resume", action="store_true", help="Tiếp tục chạy và bỏ qua đồ thị đã có"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Đường dẫn checkpoint cụ thể (mặc định tự tìm theo --run-name)",
    )
    parser.add_argument(
        "--min-edges",
        type=int,
        default=4,
        help="Số cạnh tối thiểu của đồ thị XAI (D2: min_edges=4)",
    )
    parser.add_argument("--output-dir", default=None, help="Ghi đè thư mục kết quả")
    args = parser.parse_args()

    data_cfg = load_yaml(args.config)
    xai_cfg = load_yaml(args.xai_config)
    split_cfg = load_yaml(args.split_config)

    run_name = data_cfg.get("run_name", "official")
    model_name = args.model_name.lower()

    if args.model_config:
        model_cfg = load_yaml(args.model_config)
    else:
        cfg_file = Path(f"configs/model/{model_name}.yaml")
        if not cfg_file.exists():
            cfg_file = Path("configs/model/mpnn.yaml")
        model_cfg = load_yaml(cfg_file)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    logger.info("Thiết bị sử dụng: %s", device)

    # 1. Tải đồ thị và tập split
    processed_dir = get_processed_dir(data_cfg)
    graphs, index_df, feature_names = load_graphs(processed_dir)

    base_split_dir = Path(split_cfg.get("output_dir", "data/splits"))
    split_dir = base_split_dir if run_name == "official" else base_split_dir / run_name
    splits = load_match_splits(split_dir)
    target_mids = set(splits.get(args.split, []))

    eval_graphs = [
        g
        for g in graphs
        if int(getattr(g, "match_id", 0)) in target_mids
        and g.edge_index is not None
        and g.edge_index.shape[1] >= args.min_edges
    ]
    logger.info(
        "Tìm thấy %d đồ thị trên tập %s có >= %d cạnh",
        len(eval_graphs),
        args.split,
        args.min_edges,
    )

    if not eval_graphs:
        logger.error("Không có đồ thị nào thỏa mãn điều kiện để giải thích.")
        return 1

    # Quyết định chế độ lấy mẫu theo D7
    sample_mode = args.sample_mode
    if sample_mode is None:
        if args.limit is not None and args.limit > 0:
            sample_mode = "head"
        else:
            sample_mode = "pilot" if run_name == "pilot" else "official"

    samp_cfg = xai_cfg.get("sampling", {})
    seed = int(args.seed if args.seed is not None else samp_cfg.get("seed", 42))
    seed_everything(seed)

    if sample_mode == "pilot":
        p_cfg = samp_cfg.get("pilot", {})
        n_pos = p_cfg.get("n_pos", 75)
        n_neg = p_cfg.get("n_neg", 75)
        selected_graphs = stratified_sample(
            eval_graphs, n_pos=n_pos, n_neg=n_neg, seed=seed, min_edges=args.min_edges
        )
    elif sample_mode == "official":
        o_cfg = samp_cfg.get("official", {})
        n_pos = o_cfg.get("n_pos", 750)
        n_neg = o_cfg.get("n_neg", 750)
        selected_graphs = stratified_sample(
            eval_graphs, n_pos=n_pos, n_neg=n_neg, seed=seed, min_edges=args.min_edges
        )
    elif sample_mode == "head":
        limit = args.limit if args.limit is not None else 30
        selected_graphs = eval_graphs[:limit]
    else:  # custom
        limit = args.limit if args.limit is not None else len(eval_graphs)
        selected_graphs = eval_graphs[:limit]

    logger.info(
        "Chế độ lấy mẫu: %s. Tổng số đồ thị được chọn: %d", sample_mode, len(selected_graphs)
    )

    # Áp dụng sharding nếu có
    if args.num_shards > 1:
        selected_graphs = selected_graphs[args.shard_idx :: args.num_shards]
        logger.info(
            "Phân chia shard %d/%d: chạy %d đồ thị",
            args.shard_idx,
            args.num_shards,
            len(selected_graphs),
        )

    # 2. Tải mô hình
    sample_g = selected_graphs[0]
    model, ckpt_path, ckpt_sha = load_best_model_for_xai(
        model_name, run_name, model_cfg, sample_g, device, checkpoint_path=args.checkpoint
    )

    # 3. Khởi tạo Explainers
    if args.explainer == "all":
        explainers_to_run = [
            "gnn_explainer",
            "pg_explainer",
            "edge_gradient",
            "progressive_pass",
            "last_edge",
            "random",
        ]
    else:
        explainers_to_run = [args.explainer]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path("results/xai") / run_name / model_name / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lưu sample manifest
    save_sample_manifest(selected_graphs, out_dir / "sample_manifest.csv")

    git_info = get_git_info()
    all_explanations_rows = []
    all_metrics_rows = []
    all_pass_rows = []
    all_player_rows = []
    all_curve_rows = []

    # Đọc cấu hình top_k và stability
    subgraph_cfg = xai_cfg.get("subgraph", {})
    sweep_curves = subgraph_cfg.get("sweep_sparsity_fidelity", True)
    stab_cfg = xai_cfg.get("stability", {})
    n_stab_samples = stab_cfg.get("n_samples", 100)
    n_stab_repeats = stab_cfg.get("n_repeats", 5)

    pg_train_samples = int(
        xai_cfg.get("explainers", {}).get("pg_explainer", {}).get("train_samples", 500)
    )
    for expl_name in explainers_to_run:
        logger.info("\n========== BẮT ĐẦU GIẢI THÍCH VỚI %s ==========", expl_name.upper())
        seed_everything(seed)
        explainer = build_explainer(
            expl_name, model=model, xai_cfg=xai_cfg, device=device, seed=seed
        )

        # Nếu là PGExplainer, huấn luyện phân tầng đúng train_samples theo D8 trên tập train
        if isinstance(explainer, FootballPGExplainer):
            train_mids = set(splits.get("train", []))
            train_pool = [
                g
                for g in graphs
                if int(getattr(g, "match_id", 0)) in train_mids
                and g.edge_index is not None
                and g.edge_index.shape[1] >= args.min_edges
            ]
            train_sub_graphs = stratified_sample(
                train_pool,
                n_pos=pg_train_samples // 2,
                n_neg=pg_train_samples - (pg_train_samples // 2),
                seed=seed,
                min_edges=args.min_edges,
            )
            explainer.train_on_graphs(train_sub_graphs, max_graphs=pg_train_samples)

        t_start = time.time()
        for idx, g in enumerate(selected_graphs):
            num_edges = g.edge_index.shape[1] if g.edge_index is not None else 0
            k_val = resolve_top_k(num_edges)

            exp_res = explainer.explain_graph(g, graph_index=idx, target_class=1)
            all_explanations_rows.append(exp_res.to_dict())

            # Ánh xạ về đường chuyền
            pass_df = map_explanation_to_passes(g, exp_res, top_k=k_val)
            if not pass_df.empty:
                all_pass_rows.append(pass_df)

            # Tổng hợp về cầu thủ (D12)
            player_df = aggregate_player_importance(g, exp_res)
            if not player_df.empty:
                all_player_rows.append(player_df)

            # Đánh giá chất lượng giải thích (Fidelity, Sparsity, Stability)
            noise_std = float(stab_cfg.get("noise_std", 0.01))
            run_stab = (idx < n_stab_samples) and (
                expl_name in ("gnn_explainer", "pg_explainer", "edge_gradient")
            )
            metrics = evaluate_explanation_quality(
                model=model,
                graph=g,
                edge_mask=exp_res.edge_mask,
                top_k=k_val,
                device=device,
                explainer_func=(explainer.explain_graph if run_stab else None),
                n_stability_repeats=n_stab_repeats,
                noise_std=noise_std,
            )
            mask_max = float(exp_res.edge_mask.max()) if exp_res.edge_mask.size else 0.0
            is_zero_col = bool(mask_max <= 1e-8)

            # Phân loại TP/FP/FN/TN
            pred_prob = exp_res.pred_prob
            pred_label = 1 if pred_prob >= 0.5 else 0
            actual_label = int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item())
            if pred_label == 1 and actual_label == 1:
                conf_type = "TP"
            elif pred_label == 1 and actual_label == 0:
                conf_type = "FP"
            elif pred_label == 0 and actual_label == 1:
                conf_type = "FN"
            else:
                conf_type = "TN"

            size_bucket = get_size_bucket(num_edges)
            play_pattern = str(getattr(g, "play_pattern", "Regular Play"))

            metric_row = {
                "match_id": exp_res.match_id,
                "possession_id": exp_res.possession_id,
                "graph_index": idx,
                "explainer": expl_name,
                "pred_prob": exp_res.pred_prob,
                "target": exp_res.target,
                "actual_label": actual_label,
                "confusion_type": conf_type,
                "size_bucket": size_bucket,
                "play_pattern": play_pattern,
                "num_edges": exp_res.num_edges,
                "top_k": k_val,
                "max_edge_importance": mask_max,
                "is_zero_collapsed": is_zero_col,
                **metrics,
            }
            all_metrics_rows.append(metric_row)

            # Sparsity-Fidelity curve
            if sweep_curves and num_edges > 1:
                curve_pts = compute_sparsity_fidelity_curve(
                    model, g, exp_res.edge_mask, device=device
                )
                for pt in curve_pts:
                    all_curve_rows.append(
                        {
                            "match_id": exp_res.match_id,
                            "possession_id": exp_res.possession_id,
                            "explainer": expl_name,
                            **pt,
                        }
                    )

            if (idx + 1) % 25 == 0 or idx == len(selected_graphs) - 1:
                logger.info(
                    "[%s] Đã giải thích %d/%d đồ thị", expl_name, idx + 1, len(selected_graphs)
                )

        elapsed = time.time() - t_start
        logger.info("Hoàn tất %s sau %.1f giây", expl_name, elapsed)

    # 4. Lưu kết quả XAI
    exp_df = pd.DataFrame(all_explanations_rows)
    metrics_df = pd.DataFrame(all_metrics_rows)

    exp_df.to_parquet(out_dir / "explanations.parquet", index=False)
    exp_df.to_csv(out_dir / "explanations.csv", index=False, encoding="utf-8-sig")
    metrics_df.to_csv(out_dir / "xai_metrics_by_graph.csv", index=False, encoding="utf-8-sig")

    if all_pass_rows:
        total_pass_df = pd.concat(all_pass_rows, ignore_index=True)
        total_pass_df.to_csv(
            out_dir / "top_passes_importance.csv", index=False, encoding="utf-8-sig"
        )

    if all_player_rows:
        total_player_df = pd.concat(all_player_rows, ignore_index=True)
        total_player_df.to_csv(
            out_dir / "player_importance_by_possession.csv", index=False, encoding="utf-8-sig"
        )

    if all_curve_rows:
        curves_df = pd.DataFrame(all_curve_rows)
        curves_df.to_csv(
            out_dir / "sparsity_fidelity_curves.csv", index=False, encoding="utf-8-sig"
        )

    # 5. Tổng hợp Metric Summary
    num_cols = ["fidelity_plus", "fidelity_minus", "sparsity", "deletion_auc", "insertion_auc"]
    summary_rows = []
    for expl in explainers_to_run:
        sub = metrics_df[metrics_df["explainer"] == expl]
        row_s: dict[str, Any] = {"explainer": expl, "n_graphs": len(sub)}
        for c in num_cols:
            if c in sub:
                row_s[f"{c}_mean"] = round(float(sub[c].mean()), 4)
                row_s[f"{c}_std"] = round(float(sub[c].std(ddof=1)), 4) if len(sub) > 1 else 0.0
        if "stability" in sub and sub["stability"].dropna().any():
            stab_vals = sub["stability"].dropna()
            row_s["stability_mean"] = round(float(stab_vals.mean()), 4)
            row_s["stability_std"] = (
                round(float(stab_vals.std(ddof=1)), 4) if len(stab_vals) > 1 else 0.0
            )
        if "is_zero_collapsed" in sub:
            row_s["zero_mask_fraction"] = round(float(sub["is_zero_collapsed"].mean()), 4)
        if "max_edge_importance" in sub:
            row_s["mean_max_mask"] = round(float(sub["max_edge_importance"].mean()), 4)
        summary_rows.append(row_s)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "xai_metrics_summary.csv", index=False, encoding="utf-8-sig")

    # 6. Chạy SHAP trên Tabular Baseline theo đúng split Train và cùng tập đồ thị đang giải thích
    shap_cfg = xai_cfg.get("shap_baseline", {})
    if shap_cfg.get("enabled", True):
        try:
            import joblib
            from sklearn.ensemble import RandomForestClassifier

            logger.info(
                "Chạy SHAP trên Baseline phi đồ thị (Random Forest — đồng bộ split & mẫu XAI)..."
            )
            base_cfg = load_yaml("configs/model/baseline_tabular.yaml")
            req_feat = base_cfg.get("features", None)

            rf_model = None
            bundle_path = Path("experiments") / run_name / "baselines" / "456" / "models.joblib"
            if not bundle_path.exists():
                bundle_path = Path("experiments") / run_name / "baselines" / "42" / "models.joblib"
            if bundle_path.exists():
                bundle = joblib.load(bundle_path)
                rf_model = bundle.get("models", {}).get("random_forest")

            if rf_model is None:
                train_mids = set(splits.get("train", []))
                train_graphs_shap = [
                    g for g in graphs if int(getattr(g, "match_id", 0)) in train_mids
                ]
                X_tr, y_tr, _ = graphs_to_tabular_dataset(train_graphs_shap, feature_names=req_feat)
                rf_cfg = base_cfg.get("models", {}).get("random_forest", {})
                rf_model = RandomForestClassifier(
                    n_estimators=int(rf_cfg.get("n_estimators", 500)),
                    class_weight=rf_cfg.get("class_weight", "balanced"),
                    random_state=42,
                    n_jobs=-1,
                )
                rf_model.fit(X_tr, y_tr)

            X_eval_shap, _, _ = graphs_to_tabular_dataset(selected_graphs, feature_names=req_feat)
            shap_res = explain_tabular_baseline_shap(
                rf_model,
                X_eval_shap,
                max_samples=len(X_eval_shap),
            )
            shap_df = shap_res["feature_importance_df"]
            shap_df.to_csv(
                out_dir / "shap_feature_importance.csv", index=False, encoding="utf-8-sig"
            )
            logger.info(
                "Đã lưu SHAP baseline feature importance (%d mẫu) vào %s", len(X_eval_shap), out_dir
            )
        except Exception as exc:
            logger.warning("Không thể chạy SHAP baseline: %s", exc)

    # 7. Ghi Manifest
    xai_manifest = {
        "run_id": run_id,
        "run_name": run_name,
        "sample_mode": sample_mode,
        "model_name": model_name,
        "model_checkpoint": str(ckpt_path),
        "model_checkpoint_sha256": ckpt_sha,
        "dataset_provenance": get_dataset_checksum_summary(run_name),
        "decision_0001_status": "Approved — Decision 0001 (possession-level shot classification)",
        "explainers": explainers_to_run,
        "n_graphs_explained": len(selected_graphs),
        "n_pos_graphs": int(
            sum(
                1
                for g in selected_graphs
                if int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item()) == 1
            )
        ),
        "n_neg_graphs": int(
            sum(
                1
                for g in selected_graphs
                if int(getattr(g, "y", torch.tensor([0])).view(-1)[0].item()) == 0
            )
        ),
        "n_matches_covered": int(len(set(int(getattr(g, "match_id", 0)) for g in selected_graphs))),
        "min_edges": args.min_edges,
        "split": args.split,
        "git": git_info,
        "metrics_summary": summary_df.to_dict(orient="records"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "xai_run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(xai_manifest, f, indent=2, ensure_ascii=False)

    print("\n=== TỔNG HỢP ĐỘ ĐO CHẤT LƯỢNG GIẢI THÍCH (XAI METRICS SUMMARY) ===")
    print(summary_df.to_string(index=False))
    print(f"\nĐã lưu toàn bộ artifact giải thích vào: {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
