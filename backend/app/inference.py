"""Nạp checkpoint EPL và suy luận / giải thích trên đồ thị La Liga.

Chỉ suy luận (model.eval(), no_grad). Không có đường nào cập nhật trọng số.
"""

from __future__ import annotations

import copy
import json
import sys
import threading

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from .config import MODELS, ROOT, SEEDS, Settings

sys.path.insert(0, str(ROOT / "src"))

from xai_football.modeling.gnn import build_gnn_model  # noqa: E402
from xai_football.utils.io import load_yaml  # noqa: E402
from xai_football.xai.explainers import build_explainer  # noqa: E402

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


class ModelZoo:
    """20 mô hình (4 kiến trúc x 5 seed) đã huấn luyện trên Premier League 2015/16."""

    def __init__(self, settings: Settings, node_in_dim: int = 8, edge_in_dim: int = 12) -> None:
        self.settings = settings
        self.node_in_dim, self.edge_in_dim = node_in_dim, edge_in_dim
        self._models: dict[tuple[str, int], torch.nn.Module] = {}
        self._lock = threading.Lock()
        self.thresholds: dict[tuple[str, int], float] = {}
        self.manifests: dict[tuple[str, int], dict] = {}
        for m in MODELS:
            for s in SEEDS:
                man = json.loads(
                    (settings.experiments_dir / m / str(s) / "run_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.manifests[(m, s)] = man
                self.thresholds[(m, s)] = float(man["threshold"])

    def get(self, model: str, seed: int) -> torch.nn.Module:
        key = (model, int(seed))
        if key not in self.thresholds:
            raise KeyError(f"Không có mô hình {model}/seed {seed}")
        with self._lock:
            if key not in self._models:
                cfg = load_yaml(self.settings.root / f"configs/model/{model}.yaml")
                net = build_gnn_model(
                    cfg, node_in_dim=self.node_in_dim, edge_in_dim=self.edge_in_dim
                )
                ckpt = torch.load(
                    self.settings.experiments_dir / model / str(seed) / "best_model.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                net.load_state_dict(
                    ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt, strict=True
                )
                net.eval()
                for p in net.parameters():
                    p.requires_grad_(False)
                self._models[key] = net
            return self._models[key]


@torch.no_grad()
def predict_many(model: torch.nn.Module, graphs: list[Data]) -> np.ndarray:
    batch = Batch.from_data_list([_strip(g) for g in graphs])
    logits = model(
        x=batch.x, edge_index=batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch
    )
    return torch.sigmoid(logits.view(-1)).numpy().astype(float)


def _strip(g: Data) -> Data:
    """Chỉ giữ các trường mô hình dùng (tránh lỗi collate với metadata)."""
    return Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, num_nodes=g.x.shape[0])


def occlusion_batch(model: torch.nn.Module, g: Data) -> tuple[float, list[float]]:
    """Bỏ lần lượt từng đường chuyền rồi dự đoán lại.

    Trả về (xác suất gốc, [xác suất khi thiếu đường chuyền k]). Giữ nguyên đặc trưng đỉnh,
    giống cách can thiệp của compute_fidelity_plus trong xai_football.xai.metrics.
    """
    n_edges = int(g.edge_index.shape[1])
    variants = [g]
    for k in range(n_edges):
        keep = [i for i in range(n_edges) if i != k]
        v = copy.copy(g)
        v.edge_index = g.edge_index[:, keep]
        v.edge_attr = g.edge_attr[keep]
        variants.append(v)
    probs = predict_many(model, variants)
    return float(probs[0]), [float(p) for p in probs[1:]]


def gnn_explainer_mask(
    model: torch.nn.Module, g: Data, xai_cfg: dict, seed: int = 42
) -> np.ndarray:
    """Mặt nạ cạnh của GNNExplainer (cấu hình configs/xai.yaml), cố định seed để lặp lại được."""
    net = copy.deepcopy(model)  # GNNExplainer cần gradient theo mặt nạ; không đụng mô hình gốc
    torch.manual_seed(seed)
    explainer = build_explainer(
        "gnn_explainer", model=net, xai_cfg=xai_cfg, device=torch.device("cpu")
    )
    res = explainer.explain_graph(_strip_with_meta(g), graph_index=0, target_class=1)
    return np.asarray(res.edge_mask, dtype=float)


def _strip_with_meta(g: Data) -> Data:
    d = _strip(g)
    d.y = g.y
    d.match_id = int(g.match_id)
    d.possession_id = int(g.possession_id)
    return d
