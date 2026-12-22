"""Tests bảo vệ tính toàn vẹn chống rò rỉ dữ liệu cho Phase 0 (Set A / Set B Cross-Fitting)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_set_a_crossfit_strictly_disjoint_from_set_b():
    """Đảm bảo 5 fold của Set A không chứa bất kỳ trận đấu nào thuộc Set B."""
    set_a_cf_path = ROOT / "data" / "splits" / "set_a_crossfit_5fold.json"
    ab_path = ROOT / "data" / "splits" / "hybrid_AB_split.json"
    assert set_a_cf_path.exists()
    assert ab_path.exists()

    set_a_cf = json.loads(set_a_cf_path.read_text(encoding="utf-8"))
    ab = json.loads(ab_path.read_text(encoding="utf-8"))

    set_a_matches = set(ab["set_a"]["matches"])
    set_b_matches = set(ab["set_b"]["matches"])
    assert len(set_a_matches) == 190
    assert len(set_b_matches) == 190
    assert set_a_matches.isdisjoint(set_b_matches)

    all_oof_test: set[int] = set()
    for fold_name, fold in set_a_cf["folds"].items():
        tr = set(fold["train_matches"])
        te = set(fold["test_matches"])
        assert tr.isdisjoint(te), f"{fold_name}: train giao test"
        assert tr.isdisjoint(set_b_matches), f"{fold_name}: train dính Set B"
        assert te.isdisjoint(set_b_matches), f"{fold_name}: test dính Set B"
        assert tr.union(te) == set_a_matches
        all_oof_test.update(te)

    assert all_oof_test == set_a_matches


def test_match_level_early_stopping_split():
    """Kiểm tra chia tập train/val nội bộ theo cấp trận đấu của 06d_crossfit_train."""
    mod = _load_script("s06d", "scripts/06d_crossfit_train.py")
    train_mids = set(range(1, 101))
    actual_tr, val_m = mod._split_match_ids_for_early_stopping(train_mids, val_ratio=0.15, seed=42)
    assert actual_tr.isdisjoint(val_m)
    assert actual_tr.union(val_m) == train_mids
    assert len(val_m) == 15
    assert len(actual_tr) == 85


def test_select_fold_graphs_deterministic():
    """Kiểm tra _select_fold_graphs lọc min_edges, max_graphs_per_match và sắp xếp tất định."""
    mod = _load_script("s10", "scripts/10_crossfit_explain.py")
    graphs = []
    for mid in [20, 10]:
        for pid in [3, 1, 2, 4]:
            n_edges = 2 if pid == 4 else 5
            graphs.append(
                Data(
                    x=torch.zeros((n_edges + 1, 8)),
                    edge_index=torch.zeros((2, n_edges), dtype=torch.long),
                    edge_attr=torch.zeros((n_edges, 12)),
                    y=torch.tensor([1]),
                    match_id=mid,
                    possession_id=pid,
                )
            )
    selected, n_m = mod._select_fold_graphs(
        graphs, target_mids={10, 20}, min_edges=4, max_graphs_per_match=2
    )
    assert n_m == 2
    assert [(int(g.match_id), int(g.possession_id)) for g in selected] == [
        (10, 1),
        (10, 2),
        (20, 1),
        (20, 2),
    ]


def test_phase0_leakage_report_covers_all_six_explainers():
    """Đảm bảo audit Gate 0 bao phủ đủ 6 explainer sạch và các script mặc định an toàn."""
    report_path = ROOT / "results" / "paper" / "leakage_audit_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["gate_0_status"] == "PASS"
    expected_explainers = [
        "pg_explainer",
        "gnn_explainer",
        "edge_gradient",
        "progressive_pass",
        "last_edge",
        "random",
    ]
    assert set(report["xai_extraction_audit"].keys()) == set(expected_explainers)
    assert all(v["passed"] for v in report["xai_extraction_audit"].values())
    assert report["identical_graph_set_across_explainers_set_a"] is True
    assert report["identical_graph_set_across_explainers_set_b"] is True
    assert all(c["status"] == "PASS" for c in report["split_protocols_audit"]["checks"])

    # Kiểm tra các script crossfit / hybrid không còn default trỏ vào đường dẫn 380-OOF rò rỉ
    s06d = (ROOT / "scripts" / "06d_crossfit_train.py").read_text(encoding="utf-8")
    s10 = (ROOT / "scripts" / "10_crossfit_explain.py").read_text(encoding="utf-8")
    s11 = (ROOT / "scripts" / "11_run_hybrid_experiment.py").read_text(encoding="utf-8")
    assert 'set_a_crossfit_5fold.json"' in s06d
    assert 'default="data/splits/crossfit_5fold.json"' not in s06d
    assert 'default="data/splits/crossfit_5fold.json"' not in s10
    assert 'default="models/crossfit"' not in s06d
    assert 'default="models/crossfit"' not in s10
    assert 'default="results/xai/hybrid/' not in s11
