"""Unit tests cho các thành phần Phase 1: Stronger Baselines, Reliability Metrics, Gate D17 Extended."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from xai_football.modeling.gnn.mpnn import MPNNModel
from xai_football.xai.explainers import (
    EdgeGradientExplainer,
    ProgressivePassExplainer,
    build_explainer,
)
from xai_football.xai.reliability import (
    compute_icc_2_1,
    compute_mask_pair_similarity,
    compute_player_ranking_stability,
    compute_rbo,
    compute_spatial_bias_audit,
)


@pytest.fixture
def mpnn_and_graph():
    torch.manual_seed(42)
    model = MPNNModel(node_in_dim=8, edge_in_dim=12, hidden_dim=16, num_layers=2)
    x = torch.randn(5, 8)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    # start_x at idx 0, end_x at idx 2 -> edge 2 advances furthest (+0.30)
    edge_attr = torch.zeros(4, 12)
    edge_attr[:, 0] = torch.tensor([0.20, 0.30, 0.40, 0.65])
    edge_attr[:, 2] = torch.tensor([0.22, 0.25, 0.70, 0.60])
    graph = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([1], dtype=torch.long),
        match_id=1001,
        possession_id=7,
        player_ids=torch.tensor([11, 22, 33, 44, 55]),
    )
    return model, graph


def test_progressive_pass_explainer_prefers_forward_gain(mpnn_and_graph):
    model, graph = mpnn_and_graph
    expl = build_explainer("progressive_pass", model=model)
    assert isinstance(expl, ProgressivePassExplainer)
    res = expl.explain_graph(graph, graph_index=0, target_class=1)

    assert res.explainer_name == "ProgressivePassExplainer"
    assert len(res.edge_mask) == 4
    # Edge 2 (+0.30) phải cao nhất (= 1.0), edge 1 & 3 (-0.05) thấp nhất (= 0.0)
    assert int(np.argmax(res.edge_mask)) == 2
    assert res.edge_mask[2] == pytest.approx(1.0)
    assert res.edge_mask[1] == pytest.approx(0.0)


def test_edge_gradient_explainer_outputs_valid_normalized_mask(mpnn_and_graph):
    model, graph = mpnn_and_graph
    expl = build_explainer("edge_gradient", model=model)
    assert isinstance(expl, EdgeGradientExplainer)
    res = expl.explain_graph(graph, graph_index=0, target_class=1)

    assert res.explainer_name == "EdgeGradientExplainer"
    assert len(res.edge_mask) == 4
    assert np.all(res.edge_mask >= 0.0) and np.all(res.edge_mask <= 1.0)
    assert float(np.max(res.edge_mask)) > 0.0


def test_rbo_and_icc_exact_properties():
    identical = list(range(1, 21))
    reversed_l = list(reversed(identical))
    disjoint = list(range(101, 121))
    assert compute_rbo(identical, identical, p=0.9) == pytest.approx(1.0, abs=1e-6)
    assert compute_rbo(identical, disjoint, p=0.9) == pytest.approx(0.0, abs=1e-6)
    assert compute_rbo(identical, reversed_l, p=0.9) < 0.6

    # Perfect agreement across 4 raters
    rng = np.random.default_rng(42)
    base = rng.normal(size=(50, 1))
    perfect_mat = np.repeat(base, 4, axis=1)
    assert compute_icc_2_1(perfect_mat) == pytest.approx(1.0, abs=1e-6)

    # Constant matrix must safely return 1.0 instead of NaN
    zero_mat = np.zeros((20, 5))
    assert compute_icc_2_1(zero_mat) == pytest.approx(1.0)


def test_player_ranking_stability_and_spatial_audit():
    rng = np.random.default_rng(7)
    n = 60
    true_skill = np.linspace(0.0, 1.0, n)
    df = pd.DataFrame({
        "player_id": np.arange(100, 100 + n),
        "seed_1": true_skill + rng.normal(0, 0.02, n),
        "seed_2": true_skill + rng.normal(0, 0.02, n),
        "seed_3": true_skill + rng.normal(0, 0.02, n),
    })
    res = compute_player_ranking_stability(df, ["seed_1", "seed_2", "seed_3"])
    assert res["summary"]["n_players"] == 60
    assert res["summary"]["n_pairs"] == 3
    assert res["summary"]["spearman_rho_mean"] > 0.95
    assert res["summary"]["icc_2_1"] > 0.95

    sim = compute_mask_pair_similarity(np.array([0.1, 0.9, 0.4, 0.2]), np.array([0.1, 0.9, 0.4, 0.2]))
    assert sim["cosine"] == pytest.approx(1.0)
    assert sim["jaccard"] == pytest.approx(1.0)
    assert sim["spearman"] == pytest.approx(1.0)

    spatial_x = np.linspace(30.0, 90.0, n)
    indep_skill = rng.normal(0.0, 1.0, n)
    spatial_df = pd.DataFrame({
        "player_mean_x": spatial_x,
        "xai_score": 0.02 * spatial_x + 0.3 * indep_skill,
        "key_passes_per_90": 2.0 * indep_skill,
    })
    audit = compute_spatial_bias_audit(spatial_df, xai_col="xai_score", targets=("key_passes_per_90",))
    assert audit["r2_explained_by_spatial"] > 0.20
    assert audit["residual_spearman_key_passes_per_90"] > 0.90
