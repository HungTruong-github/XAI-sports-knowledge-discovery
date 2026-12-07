"""Các phép biến đổi đồ thị phục vụ Graph Structural Ablation và Sensitivity Analysis (Bước 3).

Cho phép biến đổi danh sách đồ thị `torch_geometric.data.Data` trong RAM một cách tất định:
    - zero_edge_attr: giữ nguyên cấu trúc liên kết & node features, gán edge_attr = 0.
    - shuffle_graph_edges: giữ nguyên node features x, edge_attr và (N, E),
      xáo trộn tất định các cặp đỉnh nguồn-đích (u != v) để phá cấu trúc quan hệ.
    - disable_message_passing: loại bỏ cạnh truyền tin (edge_index rỗng [2, 0]),
      biến MPNN thành mô hình thuần node-MLP + global readout với cùng số tham số.
    - coalesce_weighted_graphs: gộp đa cạnh trùng cặp (u, v) thành đồ thị đơn có hướng
      kèm đặc trưng bội số chuẩn hóa (count / E) ở chiều cạnh thứ 13.
    - remap_starting_roles: thay thế 4 cột role one-hot bằng vai trò xuất phát đầu trận
      (load_player_starting_roles) để kiểm tra độ nhạy giả định thời gian.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from .features import ROLES


def strip_for_training(graphs: Sequence[Data]) -> list[Data]:
    """Tạo bản sao nhẹ chỉ giữ các tensor cần thiết cho huấn luyện và đánh giá GNN."""
    out: list[Data] = []
    for g in graphs:
        out.append(
            Data(
                x=g.x,
                edge_index=g.edge_index,
                edge_attr=g.edge_attr,
                y=g.y,
                num_nodes=int(g.num_nodes),
                match_id=int(getattr(g, "match_id", -1)),
                possession_id=int(getattr(g, "possession_id", -1)),
            )
        )
    return out


def zero_edge_attr(graphs: Sequence[Data]) -> list[Data]:
    """Giữ nguyên node features x và edge_index, gán toàn bộ edge_attr bằng 0."""
    out: list[Data] = []
    for g in graphs:
        ea = torch.zeros_like(g.edge_attr)
        out.append(
            Data(
                x=g.x,
                edge_index=g.edge_index,
                edge_attr=ea,
                y=g.y,
                num_nodes=int(g.num_nodes),
                match_id=int(getattr(g, "match_id", -1)),
                possession_id=int(getattr(g, "possession_id", -1)),
            )
        )
    return out


def shuffle_graph_edges(graphs: Sequence[Data], seed: int = 42) -> list[Data]:
    """Xáo trộn tất định cấu trúc liên kết edge_index trên từng đồ thị.

    Bảo toàn số đỉnh N >= 2, số cạnh E, đặc trưng đỉnh x và túi đặc trưng cạnh edge_attr,
    nhưng gán ngẫu nhiên từng cạnh tới một cặp đỉnh có hướng phân biệt (u != v).
    """
    out: list[Data] = []
    for i, g in enumerate(graphs):
        n = int(g.num_nodes)
        e = int(g.edge_index.size(1))
        if n >= 2 and e > 0:
            rng = np.random.default_rng(seed + i)
            u = rng.integers(0, n, size=e, dtype=np.int64)
            off = rng.integers(1, n, size=e, dtype=np.int64)
            v = (u + off) % n
            new_ei = torch.from_numpy(np.vstack([u, v])).to(dtype=torch.long)
        else:
            new_ei = g.edge_index.clone()
        out.append(
            Data(
                x=g.x,
                edge_index=new_ei,
                edge_attr=g.edge_attr,
                y=g.y,
                num_nodes=n,
                match_id=int(getattr(g, "match_id", -1)),
                possession_id=int(getattr(g, "possession_id", -1)),
            )
        )
    return out


def disable_message_passing(graphs: Sequence[Data]) -> list[Data]:
    """Vô hiệu hóa truyền thông điệp giữa các đỉnh bằng cạnh rỗng [2, 0]."""
    out: list[Data] = []
    for g in graphs:
        edge_dim = int(g.edge_attr.size(1)) if g.edge_attr is not None else 12
        out.append(
            Data(
                x=g.x,
                edge_index=torch.empty((2, 0), dtype=torch.long),
                edge_attr=torch.empty((0, edge_dim), dtype=g.edge_attr.dtype),
                y=g.y,
                num_nodes=int(g.num_nodes),
                match_id=int(getattr(g, "match_id", -1)),
                possession_id=int(getattr(g, "possession_id", -1)),
            )
        )
    return out


def coalesce_weighted_graphs(
    graphs: Sequence[Data], append_count_feature: bool = True
) -> list[Data]:
    """Gộp đa cạnh giữa cùng cặp (u, v) thành đồ thị đơn có hướng mang trọng số bội số.

    Với mỗi cặp có hướng (u, v), vector đặc trưng cạnh là trung bình cộng các lần chuyền
    giữa u và v; nếu `append_count_feature=True`, nối thêm 1 chiều bội số chuẩn hóa
    `count / E_orig` vào `edge_attr` (tổng số chiều 12 -> 13).
    """
    out: list[Data] = []
    for g in graphs:
        e_orig = int(g.edge_index.size(1))
        if e_orig == 0:
            edge_dim = int(g.edge_attr.size(1)) + (1 if append_count_feature else 0)
            new_ei = g.edge_index.clone()
            new_ea = torch.empty((0, edge_dim), dtype=g.edge_attr.dtype)
            ew = torch.empty((0,), dtype=g.edge_attr.dtype)
        else:
            grouped: dict[tuple[int, int], list[int]] = {}
            src_arr = g.edge_index[0].tolist()
            dst_arr = g.edge_index[1].tolist()
            for k, (u, v) in enumerate(zip(src_arr, dst_arr, strict=True)):
                grouped.setdefault((int(u), int(v)), []).append(k)

            srcs: list[int] = []
            dsts: list[int] = []
            rows: list[torch.Tensor] = []
            counts: list[float] = []
            for (u, v), idxs in grouped.items():
                srcs.append(u)
                dsts.append(v)
                mean_ea = g.edge_attr[idxs].mean(dim=0)
                if append_count_feature:
                    mult = torch.tensor([len(idxs) / float(e_orig)], dtype=g.edge_attr.dtype)
                    rows.append(torch.cat([mean_ea, mult], dim=0))
                else:
                    rows.append(mean_ea)
                counts.append(float(len(idxs)))

            new_ei = torch.tensor([srcs, dsts], dtype=torch.long)
            new_ea = torch.stack(rows, dim=0)
            ew = torch.tensor(counts, dtype=g.edge_attr.dtype)

        out.append(
            Data(
                x=g.x,
                edge_index=new_ei,
                edge_attr=new_ea,
                edge_weight=ew,
                y=g.y,
                num_nodes=int(g.num_nodes),
                match_id=int(getattr(g, "match_id", -1)),
                possession_id=int(getattr(g, "possession_id", -1)),
            )
        )
    return out


def remap_starting_roles(
    graphs: Sequence[Data],
    starting_roles: dict[tuple[int, int], str | None],
) -> tuple[list[Data], int, int]:
    """Thay 4 cột role one-hot (GK/DF/MF/FW) bằng vai trò xuất phát đầu trận.

    Trả về `(graphs_remapped, n_nodes_changed, n_nodes_total)`.
    """
    role_to_idx = {r: idx for idx, r in enumerate(ROLES)}
    n_roles = len(ROLES)
    n_changed = 0
    n_total = 0
    out: list[Data] = []
    for g in graphs:
        mid = int(getattr(g, "match_id", -1))
        pids = g.player_ids.tolist() if hasattr(g, "player_ids") else []
        new_x = g.x.clone()
        for row_idx, pid in enumerate(pids):
            n_total += 1
            role = starting_roles.get((mid, int(pid)))
            new_vec = torch.zeros(n_roles, dtype=new_x.dtype)
            if role in role_to_idx:
                new_vec[role_to_idx[role]] = 1.0
            if not torch.equal(new_x[row_idx, :n_roles], new_vec):
                n_changed += 1
                new_x[row_idx, :n_roles] = new_vec
        out.append(
            Data(
                x=new_x,
                edge_index=g.edge_index,
                edge_attr=g.edge_attr,
                y=g.y,
                num_nodes=int(g.num_nodes),
                match_id=mid,
                possession_id=int(getattr(g, "possession_id", -1)),
            )
        )
    return out, n_changed, n_total


def filter_graphs_by_min_edges(graphs: Sequence[Data], min_edges: int) -> list[Data]:
    """Lọc các đồ thị có ít nhất `min_edges` cạnh (đường chuyền)."""
    return [g for g in graphs if int(g.edge_index.size(1)) >= min_edges]


def filter_graphs_by_play_pattern(
    graphs: Sequence[Data], allowed_patterns: set[str] | tuple[str, ...]
) -> list[Data]:
    """Lọc đồ thị theo thuộc tính `play_pattern` (ví dụ chỉ giữ Regular Play)."""
    allowed = set(allowed_patterns)
    return [g for g in graphs if getattr(g, "play_pattern", None) in allowed]
