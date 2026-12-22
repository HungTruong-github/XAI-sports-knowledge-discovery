"""Unit tests cho Graph Structural Ablation, Coalesce Weighted và Graph Size Distribution."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch, Data

from xai_football.graphs.ablation import (
    coalesce_weighted_graphs,
    disable_message_passing,
    filter_graphs_by_min_edges,
    filter_graphs_by_play_pattern,
    remap_starting_roles,
    shuffle_graph_edges,
    zero_edge_attr,
)
from xai_football.graphs.build import build_graph
from xai_football.graphs.dataset import compute_graph_size_distribution
from xai_football.modeling.gnn import build_gnn_model
from xai_football.utils.io import load_yaml


def _sample_graphs() -> list[Data]:
    cfg = load_yaml("configs/graph.yaml")
    passes = [
        {
            "match_id": 1,
            "possession_id": 1,
            "event_id": "e1",
            "event_index": 1,
            "minute": 0,
            "second": 0,
            "passer_id": 10,
            "recipient_id": 11,
            "start_x": 20.0,
            "start_y": 40.0,
            "end_x": 40.0,
            "end_y": 40.0,
            "height": "Ground Pass",
        },
        {
            "match_id": 1,
            "possession_id": 1,
            "event_id": "e2",
            "event_index": 2,
            "minute": 0,
            "second": 3,
            "passer_id": 10,
            "recipient_id": 11,
            "start_x": 25.0,
            "start_y": 42.0,
            "end_x": 45.0,
            "end_y": 38.0,
            "height": "Ground Pass",
        },
        {
            "match_id": 1,
            "possession_id": 1,
            "event_id": "e3",
            "event_index": 3,
            "minute": 0,
            "second": 6,
            "passer_id": 11,
            "recipient_id": 12,
            "start_x": 45.0,
            "start_y": 38.0,
            "end_x": 80.0,
            "end_y": 40.0,
            "height": "High Pass",
        },
    ]
    poss1 = {"match_id": 1, "possession_id": 1, "team_id": 5, "play_pattern": "Regular Play"}
    poss2 = {"match_id": 1, "possession_id": 2, "team_id": 5, "play_pattern": "From Corner"}
    roles = {10: "DF", 11: "MF", 12: "FW"}
    g1 = build_graph(poss1, passes, roles, 1, cfg)
    g2 = build_graph(poss2, passes[:2], roles, 0, cfg)
    return [g1, g2]


def test_zero_edge_attr_and_shuffle_edges_preserve_counts():
    graphs = _sample_graphs()
    zeroed = zero_edge_attr(graphs)
    for g0, gz in zip(graphs, zeroed, strict=True):
        assert torch.equal(gz.x, g0.x)
        assert torch.equal(gz.edge_index, g0.edge_index)
        assert gz.edge_attr.shape == g0.edge_attr.shape
        assert float(gz.edge_attr.abs().sum()) == 0.0

    shuf_a = shuffle_graph_edges(graphs, seed=42)
    shuf_b = shuffle_graph_edges(graphs, seed=42)
    for g0, sa, sb in zip(graphs, shuf_a, shuf_b, strict=True):
        assert torch.equal(sa.edge_index, sb.edge_index)
        assert sa.edge_index.shape == g0.edge_index.shape
        assert torch.equal(sa.x, g0.x)
        assert torch.equal(sa.edge_attr, g0.edge_attr)
        # Mọi cạnh đều nối hai đỉnh phân biệt
        assert bool((sa.edge_index[0] != sa.edge_index[1]).all())


def test_disable_message_passing_runs_in_mpnn():
    graphs = _sample_graphs()
    no_mp = disable_message_passing(graphs)
    assert no_mp[0].edge_index.shape == (2, 0)
    assert no_mp[0].edge_attr.shape == (0, graphs[0].edge_attr.size(1))

    batch = Batch.from_data_list(no_mp)
    model = build_gnn_model({"name": "mpnn", "hidden_dim": 16, "num_layers": 2}, 8, 12)
    logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_coalesce_weighted_build_and_ablation_transform():
    graphs = _sample_graphs()
    # Đồ thị 1 có 2 lần chuyền 10->11 (indices 0->1) và 1 lần 11->12 (1->2) => 2 cạnh duy nhất
    coal = coalesce_weighted_graphs(graphs, append_count_feature=True)
    assert coal[0].edge_index.shape == (2, 2)
    assert coal[0].edge_attr.shape == (2, 13)
    assert coal[0].edge_weight.tolist() == [2.0, 1.0]
    assert coal[0].edge_attr[:, 12].tolist() == pytest.approx([2.0 / 3.0, 1.0 / 3.0])

    # build_graph cũng hỗ trợ multi_edge_strategy = 'coalesce_weighted'
    cfg = load_yaml("configs/graph.yaml")
    cfg_coal = {**cfg, "edges": {**cfg["edges"], "multi_edge_strategy": "coalesce_weighted"}}
    passes = [
        {
            "match_id": 1,
            "possession_id": 1,
            "event_id": "e1",
            "event_index": 1,
            "minute": 0,
            "second": 0,
            "passer_id": 10,
            "recipient_id": 11,
            "start_x": 20.0,
            "start_y": 40.0,
            "end_x": 40.0,
            "end_y": 40.0,
            "height": "Ground Pass",
        },
        {
            "match_id": 1,
            "possession_id": 1,
            "event_id": "e2",
            "event_index": 2,
            "minute": 0,
            "second": 3,
            "passer_id": 10,
            "recipient_id": 11,
            "start_x": 30.0,
            "start_y": 40.0,
            "end_x": 50.0,
            "end_y": 40.0,
            "height": "Ground Pass",
        },
    ]
    g_built = build_graph(
        {"match_id": 1, "possession_id": 1, "team_id": 5}, passes, {10: "DF", 11: "MF"}, 1, cfg_coal
    )
    assert g_built.edge_index.shape == (2, 1)
    assert g_built.edge_attr.shape == (1, 12)
    assert g_built.edge_weight.tolist() == [2.0]


def test_gatv2_with_edge_attr_and_sensitivity_helpers():
    graphs = _sample_graphs()
    batch = Batch.from_data_list(graphs)
    model = build_gnn_model(
        {"name": "gatv2_edge_attr", "hidden_dim": 16, "heads": 4, "num_layers": 2},
        node_in_dim=8,
        edge_in_dim=12,
    )
    logits = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()

    remapped, n_chg, n_tot = remap_starting_roles(
        graphs, {(1, 10): "MF", (1, 11): "MF", (1, 12): "FW"}
    )
    assert n_chg == 2  # player 10 đổi từ DF -> MF ở cả 2 đồ thị
    assert n_tot == 5
    assert remapped[0].x[0, :4].tolist() == [0.0, 0.0, 1.0, 0.0]

    assert len(filter_graphs_by_min_edges(graphs, 3)) == 1
    assert len(filter_graphs_by_play_pattern(graphs, ("Regular Play",))) == 1


def test_compute_graph_size_distribution_and_official_consistency():
    idx_df = pd.DataFrame(
        {
            "n_nodes": [3, 3, 4],
            "n_edges": [2, 2, 3],
            "y": [1, 0, 1],
        }
    )
    dist = compute_graph_size_distribution(idx_df)
    assert dist["count"].tolist() == [2, 1]
    assert dist["n_positive"].tolist() == [1, 1]

    # Kiểm tra trực tiếp file official đã sinh lại
    dist_off_path = "results/tables/official/graph_size_distribution.csv"
    rep_off_path = "results/tables/official/graph_build_report.csv"
    if pd.io.common.file_exists(dist_off_path) and pd.io.common.file_exists(rep_off_path):
        dist_off = pd.read_csv(dist_off_path)
        rep_off = pd.read_csv(rep_off_path).iloc[0]
        assert int(dist_off["n_edges"].min()) >= 2
        assert int(dist_off["count"].sum()) == int(rep_off["graphs_output"]) == 45047
        assert int(dist_off["n_positive"].sum()) == int(rep_off["positive_graphs"]) == 6153
