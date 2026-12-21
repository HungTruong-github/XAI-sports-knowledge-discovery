"""Bước 5–6 (bổ sung) — Ablation đặc trưng của baseline phi đồ thị.

Trả lời câu hỏi GV (19/10/2026): "Nhóm phi đồ thị lại cho kết quả tốt hơn?"
Giả thuyết: lợi thế của RF/ANN đến chủ yếu từ final_x/final_y — điểm rơi của
đường chuyền cuối cùng trước khi possession kết thúc (với possession có sút:
ngay trước cú sút). GNN gộp đỉnh bằng mean pooling nên không biết cạnh nào là
cạnh cuối.

Thí nghiệm: huấn luyện lại LR/RF/ANN (cùng split, cùng 5 seed, cùng cấu hình)
trên các tập đặc trưng khác nhau, và đo độ quan trọng hoán vị (permutation
importance) của RF trên tập validation.

Cách dùng:
    python scripts/06c_baseline_feature_ablation.py --config configs/data.yaml

Đầu ra:
    results/tables/<run>/baseline_feature_ablation.csv          (mean/std 5 seed, test)
    results/tables/<run>/baseline_feature_ablation_all_seeds.csv
    results/tables/<run>/rf_permutation_importance.csv          (validation)
    results/tables/<run>/final_x_by_label.csv                   (mô tả final_x theo nhãn)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ttest_rel, wilcoxon  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from xai_football.data.splits import load_match_splits  # noqa: E402
from xai_football.evaluation.significance import (  # noqa: E402
    _finalize_pairwise_holm,
    compare_models,
    compare_models_thresholded,
    holm_adjust,
)
from xai_football.graphs.dataset import load_graphs  # noqa: E402
from xai_football.modeling.baselines import (  # noqa: E402
    graphs_to_tabular_dataset,
    train_and_eval_tabular_baselines,
)
from xai_football.utils.io import load_yaml  # noqa: E402
from xai_football.utils.logging import get_logger  # noqa: E402
from xai_football.utils.paths import get_processed_dir, get_split_dir, get_tables_dir  # noqa: E402
from xai_football.utils.seed import seed_everything  # noqa: E402

logger = get_logger("baseline_ablation")

FULL = [
    "n_passes",
    "n_players_involved",
    "sequence_length",
    "mean_pass_distance",
    "mean_pass_angle",
    "duration",
    "start_x",
    "start_y",
    "final_x",
    "final_y",
]
FEATURE_SETS: dict[str, list[str]] = {
    "A_full_10": FULL,
    "B_no_final_xy": [f for f in FULL if f not in ("final_x", "final_y")],
    "C_no_start_final_xy": [
        f for f in FULL if f not in ("final_x", "final_y", "start_x", "start_y")
    ],
    "D_only_final_xy": ["final_x", "final_y"],
}
METRICS = ["accuracy", "precision", "recall", "f1", "auc_roc", "auc_pr", "brier_score"]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--model-config", default="configs/model/baseline_tabular.yaml")
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--split-config", default="configs/split.yaml")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=42)
    args = ap.parse_args()

    data_cfg = load_yaml(args.config)
    baseline_cfg = load_yaml(args.model_config)
    train_cfg = load_yaml(args.train_config)
    split_cfg = load_yaml(args.split_config)
    seeds = [int(s) for s in train_cfg["seeds"][: int(train_cfg.get("n_runs", 5))]]
    run_name = data_cfg.get("run_name", "official")
    tables_dir = get_tables_dir(data_cfg)

    graphs, _, _ = load_graphs(get_processed_dir(data_cfg))
    splits = load_match_splits(get_split_dir(split_cfg, run_name))
    X_all, y_all, mids = graphs_to_tabular_dataset(graphs, feature_names=FULL)
    mids = np.asarray(mids)
    tr = np.isin(mids, list(splits["train"]))
    va = np.isin(mids, list(splits["val"]))
    te = np.isin(mids, list(splits["test"]))
    logger.info("Train=%d Val=%d Test=%d", tr.sum(), va.sum(), te.sum())

    # Mô tả: final_x theo nhãn (chỉ tập train để không nhìn test).
    # Tọa độ cạnh đã chuẩn hóa theo kích thước sân 120x80 -> quy đổi vòng cấm
    # (x >= 102, 18 <= y <= 62) về thang 0-1.
    L = float(data_cfg.get("pitch", {}).get("length", 120))
    W = float(data_cfg.get("pitch", {}).get("width", 80))
    desc = []
    for lab in (0, 1):
        fx = X_all.loc[tr & (y_all == lab), "final_x"]
        fy = X_all.loc[tr & (y_all == lab), "final_y"]
        in_box = ((fx >= 102 / L) & (fy >= 18 / W) & (fy <= 62 / W)).mean()
        desc.append(
            {
                "split": "train",
                "label": lab,
                "n": int(len(fx)),
                "final_x_mean_m": round(float(fx.mean()) * L, 1),
                "final_x_median_m": round(float(fx.median()) * L, 1),
                "share_final_in_penalty_box": round(float(in_box), 4),
            }
        )
    pd.DataFrame(desc).to_csv(
        tables_dir / "final_x_by_label.csv", index=False, encoding="utf-8-sig"
    )

    rows = []
    # Lưu xác suất và ngưỡng theo (feature_set, model) qua 5 seed cho kiểm định cluster bootstrap
    ablation_probs: dict[str, list[np.ndarray]] = {}
    ablation_thresholds: dict[str, list[float]] = {}
    pi_seed_means: dict[str, list[float]] = {f: [] for f in FULL}
    pi_all_repeats: dict[str, list[float]] = {f: [] for f in FULL}
    gini_seed_vals: dict[str, list[float]] = {f: [] for f in FULL}

    for set_name, feats in FEATURE_SETS.items():
        for seed in seeds:
            seed_everything(seed)
            res = train_and_eval_tabular_baselines(
                X_all.loc[tr, feats],
                y_all[tr],
                X_all.loc[va, feats],
                y_all[va],
                X_all.loc[te, feats],
                y_all[te],
                config=baseline_cfg,
                seed=seed,
            )
            for model, m in res["test_metrics"].items():
                key = f"{set_name}:{model}"
                ablation_probs.setdefault(key, []).append(
                    np.asarray(res["test_probs"][model], dtype=float)
                )
                ablation_thresholds.setdefault(key, []).append(float(res["thresholds"][model]))
                rows.append(
                    {
                        "feature_set": set_name,
                        "n_features": len(feats),
                        "model": model,
                        "seed": seed,
                        **{k: m[k] for k in METRICS},
                    }
                )
            logger.info("%s seed=%d xong", set_name, seed)

            if set_name == "A_full_10":
                rf = res["models"]["random_forest"]
                pi = permutation_importance(
                    rf,
                    X_all.loc[va, feats],
                    y_all[va],
                    scoring="average_precision",
                    n_repeats=10,
                    random_state=seed,
                    n_jobs=-1,
                )
                for j, feat in enumerate(feats):
                    pi_seed_means[feat].append(float(pi.importances_mean[j]))
                    pi_all_repeats[feat].extend(pi.importances[j].astype(float).tolist())
                    gini_seed_vals[feat].append(float(rf.feature_importances_[j]))

                if seed == seeds[0]:
                    pd.DataFrame(
                        {
                            "feature": feats,
                            "auc_pr_drop_mean": np.round(pi.importances_mean, 4),
                            "auc_pr_drop_std": np.round(pi.importances_std, 4),
                            "gini_importance": np.round(rf.feature_importances_, 4),
                        }
                    ).sort_values("auc_pr_drop_mean", ascending=False).to_csv(
                        tables_dir / "rf_permutation_importance.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

    # Kiểm định 5-seed RF permutation importance trên validation
    pi_sorted = sorted(FULL, key=lambda f: float(np.mean(pi_seed_means[f])), reverse=True)
    top_feat = pi_sorted[0]
    pi_sig_rows = []
    p_vs_top_raw: list[float] = []
    p_vs_next_raw: list[float] = []
    for idx_f, feat in enumerate(pi_sorted):
        vals_5 = np.asarray(pi_seed_means[feat], dtype=float)
        vals_50 = np.asarray(pi_all_repeats[feat], dtype=float)
        g_5 = np.asarray(gini_seed_vals[feat], dtype=float)
        sd_5 = float(np.std(vals_5, ddof=1)) if len(vals_5) > 1 else 0.0
        # t-95% CI qua 5 seed (df=4) + bootstrap 95% CI qua 50 lượt lặp validation
        from scipy.stats import t as student_t

        t_crit = float(student_t.ppf(0.975, df=max(len(vals_5) - 1, 1)))
        se_5 = sd_5 / np.sqrt(max(len(vals_5), 1))
        mean_5 = float(np.mean(vals_5))
        rng_pi = np.random.default_rng(42 + idx_f)
        boot_50 = np.array(
            [
                np.mean(vals_50[rng_pi.integers(0, len(vals_50), size=len(vals_50))])
                for _ in range(2000)
            ]
        )
        if feat == top_feat:
            p_top = 1.0
        else:
            _, p_top_w = wilcoxon(
                np.asarray(pi_all_repeats[top_feat]) - vals_50, alternative="greater"
            )
            p_top = float(p_top_w)
        if idx_f < len(pi_sorted) - 1:
            nxt = pi_sorted[idx_f + 1]
            _, p_nxt_w = wilcoxon(vals_50 - np.asarray(pi_all_repeats[nxt]), alternative="greater")
            p_nxt = float(p_nxt_w)
            _, p_nxt_t = ttest_rel(vals_5, np.asarray(pi_seed_means[nxt]))
            p_nxt_seed_t = float(p_nxt_t)
        else:
            p_nxt = float("nan")
            p_nxt_seed_t = float("nan")
        p_vs_top_raw.append(p_top)
        p_vs_next_raw.append(p_nxt)
        pi_sig_rows.append(
            {
                "rank": idx_f + 1,
                "feature": feat,
                "n_seeds": len(vals_5),
                "n_repeats_total": len(vals_50),
                "auc_pr_drop_mean_5seed": round(mean_5, 4),
                "auc_pr_drop_std_5seed": round(sd_5, 4),
                "seed_t_ci95_low": round(mean_5 - t_crit * se_5, 4),
                "seed_t_ci95_high": round(mean_5 + t_crit * se_5, 4),
                "repeats_boot_ci95_low": round(float(np.percentile(boot_50, 2.5)), 4),
                "repeats_boot_ci95_high": round(float(np.percentile(boot_50, 97.5)), 4),
                "gini_mean_5seed": round(float(np.mean(g_5)), 4),
                "gini_std_5seed": round(float(np.std(g_5, ddof=1)), 4),
                "diff_vs_top": round(float(np.mean(pi_seed_means[top_feat])) - mean_5, 4),
                "p_wilcoxon_vs_top": round(p_top, 6),
                "p_wilcoxon_vs_next": round(p_nxt, 6) if not np.isnan(p_nxt) else float("nan"),
                "p_paired_t_5seed_vs_next": (
                    round(p_nxt_seed_t, 6) if not np.isnan(p_nxt_seed_t) else float("nan")
                ),
            }
        )
    holm_top = holm_adjust(p_vs_top_raw)
    holm_next = holm_adjust(p_vs_next_raw)
    for row_pi, pt_h, pn_h in zip(pi_sig_rows, holm_top, holm_next, strict=True):
        row_pi["p_holm_vs_top"] = round(float(pt_h), 6) if not np.isnan(pt_h) else float("nan")
        row_pi["p_holm_vs_next"] = round(float(pn_h), 6) if not np.isnan(pn_h) else float("nan")
        row_pi["significant_vs_top_holm"] = bool(
            row_pi["rank"] > 1 and not np.isnan(pt_h) and pt_h < 0.05
        )
    pd.DataFrame(pi_sig_rows).to_csv(
        tables_dir / "rf_permutation_significance.csv", index=False, encoding="utf-8-sig"
    )

    df = pd.DataFrame(rows)
    df.to_csv(
        tables_dir / "baseline_feature_ablation_all_seeds.csv", index=False, encoding="utf-8-sig"
    )
    agg = df.groupby(["feature_set", "n_features", "model"], sort=False)[METRICS].agg(
        ["mean", "std"]
    )
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.round(4).reset_index()
    agg.to_csv(tables_dir / "baseline_feature_ablation.csv", index=False, encoding="utf-8-sig")

    # Kiểm định paired match-cluster bootstrap (57 trận test) cho 12 tổ hợp (feature_set × model)
    y_test = y_all[te].astype(int)
    groups_test = mids[te]
    ci_cont_df, pairs_cont_df = compare_models(
        y_true=y_test,
        groups=groups_test,
        model_probs=ablation_probs,
        metrics=("auc_pr", "auc_roc", "brier_score"),
        n_boot=int(args.n_boot),
        seed=int(args.boot_seed),
    )
    ci_f1_df, pairs_f1_df = compare_models_thresholded(
        y_true=y_test,
        groups=groups_test,
        model_probs=ablation_probs,
        model_thresholds=ablation_thresholds,
        metrics=("f1",),
        n_boot=int(args.n_boot),
        seed=int(args.boot_seed),
    )
    ab_ci_df = pd.concat([ci_cont_df, ci_f1_df], ignore_index=True)
    ab_ci_df[["feature_set", "model_name"]] = ab_ci_df["model"].str.split(":", n=1, expand=True)
    ab_ci_df.to_csv(
        tables_dir / "baseline_feature_ablation_ci.csv", index=False, encoding="utf-8-sig"
    )

    # Lọc các cặp có ý nghĩa nghiên cứu: cùng mô hình khác tập đặc trưng, hoặc cùng tập khác mô hình
    all_ab_pairs = pd.concat([pairs_cont_df, pairs_f1_df], ignore_index=True)
    all_ab_pairs[["set_a", "m_a"]] = all_ab_pairs["model_a"].str.split(":", n=1, expand=True)
    all_ab_pairs[["set_b", "m_b"]] = all_ab_pairs["model_b"].str.split(":", n=1, expand=True)
    within_model_mask = all_ab_pairs["m_a"] == all_ab_pairs["m_b"]
    within_set_mask = all_ab_pairs["set_a"] == all_ab_pairs["set_b"]
    sig_focus = all_ab_pairs[within_model_mask | within_set_mask].copy()
    sig_focus["comparison_family"] = np.where(
        sig_focus["m_a"] == sig_focus["m_b"],
        "within_model_feature_sets",
        "within_feature_set_models",
    )
    # Tái hiệu chỉnh Holm theo từng (comparison_family, metric) cho tập giả thuyết có cấu trúc
    re_rows = []
    for _, row in sig_focus.iterrows():
        d = row.to_dict()
        d["_diff"] = float(d["diff_a_minus_b"])
        re_rows.append(d)
    sig_focus_df = pd.DataFrame(
        _finalize_pairwise_holm(
            re_rows,
            group_cols=("comparison_family",),
            lower_is_better={"brier_score"},
            alpha=0.05,
        )
    )
    sig_focus_df.to_csv(
        tables_dir / "baseline_feature_ablation_significance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(
        agg[
            ["feature_set", "model", "auc_roc_mean", "auc_pr_mean", "f1_mean", "brier_score_mean"]
        ].to_string(index=False)
    )
    print(pd.read_csv(tables_dir / "rf_permutation_importance.csv").to_string(index=False))
    print(pd.DataFrame(desc).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
