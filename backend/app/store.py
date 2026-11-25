"""Kho dữ liệu chỉ-đọc của ứng dụng: đồ thị La Liga, dự đoán của mô hình EPL, kết quả kiểm thử."""

from __future__ import annotations

import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import DEFAULT_MODEL, DEFAULT_SEED, MODEL_LABELS, MODELS, ROOT, SEEDS, Settings
from .inference import ModelZoo, gnn_explainer_mask, occlusion_batch

sys.path.insert(0, str(ROOT / "src"))

from xai_football.graphs.dataset import load_graphs  # noqa: E402
from xai_football.utils.io import load_yaml  # noqa: E402
from xai_football.xai.metrics import resolve_top_k  # noqa: E402

PITCH_X, PITCH_Y = 120.0, 80.0
ROLES = ["GK", "DF", "MF", "FW"]


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", force_ascii=False))


class Store:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        app = settings.app_dir
        if not (app / "meta.json").exists():
            raise RuntimeError(
                f"Chưa có dữ liệu ứng dụng tại {app}. Chạy: python backend/build_app_data.py"
            )
        self.meta = json.loads((app / "meta.json").read_text(encoding="utf-8"))
        self.matches = json.loads((app / "matches.json").read_text(encoding="utf-8"))
        self.match_by_id = {m["match_id"]: m for m in self.matches}
        self.teams = json.loads((app / "teams.json").read_text(encoding="utf-8"))
        self.team_name = {t["id"]: t["name"] for t in self.teams}
        self.players = {
            p["id"]: p for p in json.loads((app / "players.json").read_text(encoding="utf-8"))
        }
        self.poss = pd.read_parquet(app / "possessions.parquet")
        self.shots = pd.read_parquet(app / "shots.parquet")
        self.occ = pd.read_parquet(app / f"occlusion_{DEFAULT_MODEL}_s{DEFAULT_SEED}.parquet")
        self.occ_start = np.searchsorted(
            self.occ["graph_idx"].to_numpy(), np.arange(len(self.poss) + 1)
        )
        self.pass_events = pd.read_parquet(settings.interim_dir / "possession_events.parquet")

        self.graphs, _, self.feat = load_graphs(settings.processed_dir)
        assert len(self.graphs) == len(self.poss) == self.meta["graphs"]
        self.key_to_idx = {
            (int(m), int(p)): i
            for i, (m, p) in enumerate(zip(self.poss["match_id"], self.poss["possession_id"]))
        }
        self.nf = {n: i for i, n in enumerate(self.feat["node_features"])}
        self.ef = {n: i for i, n in enumerate(self.feat["edge_features"])}

        r = settings.results_dir
        self.summary = pd.read_csv(r / "model_transfer_summary.csv")
        self.per_seed = pd.read_csv(r / "per_seed_metrics.csv")
        self.per_team = pd.read_csv(r / "per_team_metrics.csv")
        self.verification = pd.read_csv(r / "source_verification.csv")
        self.curves = json.loads((r / "curves.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((r / "manifest.json").read_text(encoding="utf-8"))
        self.centrality_metrics = self._opt_csv(r / "script14" / "hybrid_centrality_metrics.csv")
        self.centrality_top = self._opt_csv(r / "script14" / "hybrid_centrality_top_players.csv")
        self.xai_transfer = self._opt_csv(r / "script14" / "xai_transfer_metrics.csv")

        self.zoo = ModelZoo(
            settings,
            node_in_dim=len(self.feat["node_features"]),
            edge_in_dim=len(self.feat["edge_features"]),
        )
        self.xai_cfg = load_yaml(ROOT / "configs/xai.yaml")
        self.zoo.get(DEFAULT_MODEL, DEFAULT_SEED)

    @staticmethod
    def _opt_csv(path) -> pd.DataFrame | None:
        return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else None

    # ------------------------------------------------------------ tổng quan
    def overview(self) -> dict:
        man = self.manifest
        order = {m: i for i, m in enumerate(MODELS)}
        summ = self.summary.assign(label=self.summary["model"].map(MODEL_LABELS)).sort_values(
            "model", key=lambda c: c.map(order)
        )
        return {
            "protocol": man["protocol"],
            "source": man["source_domain"],
            "target": man["target_domain"],
            "bootstrap": man["bootstrap"],
            "git": man.get("git", {}),
            "created_at": man["created_at"],
            "summary": _records(summ),
            "per_seed": _records(
                self.per_seed.assign(label=self.per_seed["model"].map(MODEL_LABELS))
            ),
            "verification": {
                "passed": int((self.verification["status"] == "PASS").sum()),
                "total": int(len(self.verification)),
                "max_abs_prob_diff": float(self.verification["max_abs_prob_diff"].max()),
                "max_abs_metric_diff": float(self.verification["max_abs_metric_diff"].max()),
            },
            "default": {
                "model": DEFAULT_MODEL,
                "seed": DEFAULT_SEED,
                "label": MODEL_LABELS[DEFAULT_MODEL],
                "threshold": self.zoo.thresholds[(DEFAULT_MODEL, DEFAULT_SEED)],
            },
            "model_labels": MODEL_LABELS,
            "models": MODELS,
            "seeds": SEEDS,
        }

    def models(self) -> dict:
        teams = self.per_team.assign(
            team=self.per_team["team_id"].map(self.team_name),
            label=self.per_team["model"].map(MODEL_LABELS),
        )
        return {
            "curves": self.curves,
            "per_team": _records(teams),
            "checkpoints": self.manifest["checkpoints"],
            "verification": _records(self.verification),
            "parameters": {m: self.zoo.manifests[(m, SEEDS[0])]["n_parameters"] for m in MODELS},
        }

    # ---------------------------------------------------------------- trận
    def match_detail(self, match_id: int) -> dict:
        if match_id not in self.match_by_id:
            raise KeyError("match")
        sub = self.poss[self.poss["match_id"] == match_id]
        col = f"{DEFAULT_MODEL}_s{DEFAULT_SEED}"
        thr = self.zoo.thresholds[(DEFAULT_MODEL, DEFAULT_SEED)]
        cols = [
            "graph_idx",
            "possession_id",
            "team_id",
            "period",
            "minute",
            "second",
            "play_pattern",
            "n_nodes",
            "n_edges",
            "y_true",
            "has_goal",
            "max_xg",
        ] + [f"{m}_mean" for m in MODELS]
        out = sub[cols].copy()
        out["prob"] = sub[col].astype(float).round(4)
        for m in MODELS:
            out[f"{m}_mean"] = out[f"{m}_mean"].astype(float).round(4)
        out["predicted"] = (sub[col] >= thr).astype(int)
        out = out.sort_values(["period", "minute", "second", "possession_id"])
        team_stats = []
        for tid, g in sub.groupby("team_id"):
            team_stats.append(
                {
                    "team_id": int(tid),
                    "team": self.team_name[int(tid)],
                    "n_possessions": int(len(g)),
                    "actual_shot_possessions": int(g["y_true"].sum()),
                    "expected_shot_possessions": round(float(g[col].sum()), 2),
                    "flagged": int((g[col] >= thr).sum()),
                    "hits": int(((g[col] >= thr) & (g["y_true"] == 1)).sum()),
                }
            )
        return {
            "match": self.match_by_id[match_id],
            "threshold": thr,
            "team_stats": team_stats,
            "possessions": _records(out),
        }

    # ---------------------------------------------------------- possession
    def _graph(self, match_id: int, possession_id: int):
        idx = self.key_to_idx.get((match_id, possession_id))
        if idx is None:
            raise KeyError("possession")
        return idx, self.graphs[idx]

    def _pname(self, pid: int) -> dict:
        p = self.players.get(pid)
        return {
            "id": pid,
            "name": p["nickname"] if p else str(pid),
            "full_name": p["name"] if p else str(pid),
            "jersey": p["jersey"] if p else None,
        }

    def possession(self, match_id: int, possession_id: int) -> dict:
        idx, g = self._graph(match_id, possession_id)
        row = self.poss.iloc[idx]
        x, ea, ei = g.x.numpy(), g.edge_attr.numpy(), g.edge_index.numpy()
        nodes = []
        for i, pid in enumerate(g.player_ids.tolist()):
            role = ROLES[int(np.argmax([x[i, self.nf[f"role_{r}"]] for r in ROLES]))]
            nodes.append(
                {
                    **self._pname(int(pid)),
                    "idx": i,
                    "role": role,
                    "x": round(float(x[i, self.nf["mean_x"]]) * PITCH_X, 2),
                    "y": round(float(x[i, self.nf["mean_y"]]) * PITCH_Y, 2),
                    "passes_made": int(round(float(x[i, self.nf["n_passes_made"]]))),
                    "passes_received": int(round(float(x[i, self.nf["n_passes_received"]]))),
                }
            )
        heights = ["ground", "low", "high"]
        edges = []
        for k in range(ei.shape[1]):
            h = heights[int(np.argmax([ea[k, self.ef[f"height_{t}"]] for t in heights]))]
            edges.append(
                {
                    "k": k,
                    "src": int(ei[0, k]),
                    "dst": int(ei[1, k]),
                    "x1": round(float(ea[k, self.ef["start_x"]]) * PITCH_X, 2),
                    "y1": round(float(ea[k, self.ef["start_y"]]) * PITCH_Y, 2),
                    "x2": round(float(ea[k, self.ef["end_x"]]) * PITCH_X, 2),
                    "y2": round(float(ea[k, self.ef["end_y"]]) * PITCH_Y, 2),
                    "height": h,
                    "order": k + 1,
                }
            )
        tid = int(row["team_id"])
        sh = self.shots[
            (self.shots["match_id"] == match_id)
            & (self.shots["possession_id"] == possession_id)
            & (self.shots["team_id"] == tid)
        ].sort_values("event_index")
        shots = [
            {
                "player": self._pname(int(r.player_id))["name"],
                "x": float(r.x),
                "y": float(r.y),
                "minute": int(r.minute),
                "second": int(r.second),
                "outcome": r.shot_outcome,
                "xg": None if pd.isna(r.shot_xg) else round(float(r.shot_xg), 3),
            }
            for r in sh.itertuples()
        ]
        probs = []
        for m in MODELS:
            per_seed = [
                {
                    "seed": s,
                    "prob": round(float(row[f"{m}_s{s}"]), 4),
                    "threshold": self.zoo.thresholds[(m, s)],
                    "predicted": int(row[f"{m}_s{s}"] >= self.zoo.thresholds[(m, s)]),
                }
                for s in SEEDS
            ]
            probs.append(
                {
                    "model": m,
                    "label": MODEL_LABELS[m],
                    "mean": round(float(row[f"{m}_mean"]), 4),
                    "min": min(p["prob"] for p in per_seed),
                    "max": max(p["prob"] for p in per_seed),
                    "votes": sum(p["predicted"] for p in per_seed),
                    "seeds": per_seed,
                }
            )
        match = self.match_by_id[match_id]
        return {
            "match": match,
            "possession_id": possession_id,
            "graph_idx": idx,
            "team_id": tid,
            "team": self.team_name[tid],
            "opponent": match["away"] if tid == match["home_id"] else match["home"],
            "period": int(row["period"]),
            "minute": int(row["minute"]),
            "second": int(row["second"]),
            "play_pattern": row["play_pattern"],
            "label": int(row["y_true"]),
            "has_goal": bool(row["has_goal"]),
            "nodes": nodes,
            "edges": edges,
            "shots": shots,
            "probs": probs,
            "base_rate": round(self.meta["positives"] / self.meta["graphs"], 4),
        }

    @lru_cache(maxsize=512)
    def explain(
        self, match_id: int, possession_id: int, model: str, seed: int, method: str
    ) -> dict:
        idx, g = self._graph(match_id, possession_id)
        n_edges = int(g.edge_index.shape[1])
        net = self.zoo.get(model, seed)
        if (model, seed) == (DEFAULT_MODEL, DEFAULT_SEED):
            base = float(self.poss.iloc[idx][f"{model}_s{seed}"])
            without = (
                self.occ["prob_without"]
                .to_numpy()[self.occ_start[idx] : self.occ_start[idx + 1]]
                .astype(float)
                .tolist()
            )
        else:
            base, without = occlusion_batch(net, g)
        delta = [base - w for w in without]
        if method == "occlusion":
            score = np.asarray(delta, dtype=float)
        elif method == "gnn_explainer":
            score = gnn_explainer_mask(net, g, self.xai_cfg) if n_edges else np.zeros(0)
        else:
            raise ValueError("method")
        k = resolve_top_k(n_edges) if n_edges else 0
        order = np.argsort(-score, kind="stable")
        top = set(order[:k].tolist())
        rank = {int(e): r + 1 for r, e in enumerate(order)}

        # Fidelity của tập top-k: xác suất khi BỎ top-k (Fid+) và khi CHỈ GIỮ top-k (Fid-)
        fid = None
        if n_edges:
            import copy

            from .inference import predict_many

            keep_rest = [i for i in range(n_edges) if i not in top]
            keep_top = sorted(top)
            g_rest, g_top = copy.copy(g), copy.copy(g)
            g_rest.edge_index, g_rest.edge_attr = g.edge_index[:, keep_rest], g.edge_attr[keep_rest]
            g_top.edge_index, g_top.edge_attr = g.edge_index[:, keep_top], g.edge_attr[keep_top]
            p_rest, p_top = predict_many(net, [g_rest, g_top])
            fid = {
                "k": k,
                "prob_without_top": round(float(p_rest), 4),
                "prob_only_top": round(float(p_top), 4),
                "fidelity_plus": round(base - float(p_rest), 4),
                "fidelity_minus": round(base - float(p_top), 4),
            }

        pids = g.player_ids.tolist()
        ei = g.edge_index.numpy()
        edges, agg = [], {}
        for e in range(n_edges):
            edges.append(
                {
                    "k": e,
                    "score": round(float(score[e]), 4),
                    "prob_without": round(without[e], 4),
                    "delta": round(delta[e], 4),
                    "rank": rank[e],
                    "top": e in top,
                }
            )
            for node, role in ((int(ei[0, e]), "made"), (int(ei[1, e]), "received")):
                a = agg.setdefault(node, {"made": 0.0, "received": 0.0, "n": 0})
                a[role] += delta[e]
                a["n"] += 1
        players = [
            {
                **self._pname(int(pids[n])),
                "idx": n,
                "impact_as_passer": round(a["made"], 4),
                "impact_as_receiver": round(a["received"], 4),
                "impact_total": round(a["made"] + a["received"], 4),
                "involvements": a["n"],
            }
            for n, a in agg.items()
        ]
        players.sort(key=lambda p: -p["impact_total"])
        thr = self.zoo.thresholds[(model, seed)]
        return {
            "model": model,
            "label": MODEL_LABELS[model],
            "seed": seed,
            "method": method,
            "prob": round(base, 4),
            "threshold": thr,
            "predicted": int(base >= thr),
            "edges": edges,
            "players": players,
            "fidelity": fid,
            "score_meaning": "delta_prob" if method == "occlusion" else "mask_0_1",
        }

    # --------------------------------------------------------- cầu thủ / đội
    @lru_cache(maxsize=1)
    def _player_impact(self) -> pd.DataFrame:
        col = f"{DEFAULT_MODEL}_s{DEFAULT_SEED}"
        base = self.poss[col].to_numpy(dtype=float)
        gi = self.occ["graph_idx"].to_numpy()
        delta = base[gi] - self.occ["prob_without"].to_numpy(dtype=float)
        src = np.concatenate(
            [np.asarray(g.player_ids)[g.edge_index[0].numpy()] for g in self.graphs]
        )
        dst = np.concatenate(
            [np.asarray(g.player_ids)[g.edge_index[1].numpy()] for g in self.graphs]
        )
        team = self.poss["team_id"].to_numpy()[gi]
        made = (
            pd.DataFrame({"player_id": src, "team_id": team, "delta": delta})
            .groupby(["player_id", "team_id"])["delta"]
            .agg(["sum", "count"])
        )
        recv = (
            pd.DataFrame({"player_id": dst, "team_id": team, "delta": delta})
            .groupby(["player_id", "team_id"])["delta"]
            .agg(["sum", "count"])
        )
        df = made.join(recv, how="outer", lsuffix="_made", rsuffix="_recv").fillna(0).reset_index()
        poss_n = (
            pd.DataFrame(
                {
                    "player_id": np.concatenate([np.asarray(g.player_ids) for g in self.graphs]),
                    "team_id": np.concatenate(
                        [np.full(g.num_nodes, int(g.team_id)) for g in self.graphs]
                    ),
                }
            )
            .groupby(["player_id", "team_id"])
            .size()
            .rename("possessions")
            .reset_index()
        )
        df = df.merge(poss_n, on=["player_id", "team_id"], how="left")
        df["passes_made"] = df["count_made"].astype(int)
        df["passes_received"] = df["count_recv"].astype(int)
        df["impact_made_mean"] = np.where(
            df["count_made"] > 0, df["sum_made"] / df["count_made"].clip(lower=1), 0.0
        )
        df["impact_recv_mean"] = np.where(
            df["count_recv"] > 0, df["sum_recv"] / df["count_recv"].clip(lower=1), 0.0
        )
        df["impact_total"] = df["sum_made"] + df["sum_recv"]
        df["impact_per_possession"] = df["impact_total"] / df["possessions"]
        return df

    def players_table(self, team_id: int | None, min_possessions: int) -> list[dict]:
        df = self._player_impact()
        df = df[df["possessions"] >= min_possessions]
        if team_id is not None:
            df = df[df["team_id"] == team_id]
        df = df.sort_values("impact_per_possession", ascending=False)
        out = []
        for r in df.itertuples():
            out.append(
                {
                    **self._pname(int(r.player_id)),
                    "team_id": int(r.team_id),
                    "team": self.team_name[int(r.team_id)],
                    "possessions": int(r.possessions),
                    "passes_made": int(r.passes_made),
                    "passes_received": int(r.passes_received),
                    "impact_made_mean": round(float(r.impact_made_mean), 4),
                    "impact_recv_mean": round(float(r.impact_recv_mean), 4),
                    "impact_per_possession": round(float(r.impact_per_possession), 4),
                    "impact_total": round(float(r.impact_total), 2),
                }
            )
        return out

    def centrality(self) -> dict:
        return {
            "available": self.centrality_metrics is not None,
            "metrics": (
                _records(self.centrality_metrics) if self.centrality_metrics is not None else []
            ),
            "top_players": _records(self.centrality_top) if self.centrality_top is not None else [],
            "xai_transfer": _records(self.xai_transfer) if self.xai_transfer is not None else [],
        }

    def team_network(self, team_id: int, match_id: int) -> dict:
        if match_id not in self.match_by_id or team_id not in (
            self.match_by_id[match_id]["home_id"],
            self.match_by_id[match_id]["away_id"],
        ):
            raise KeyError("network")
        pe = self.pass_events[
            (self.pass_events["match_id"] == match_id) & (self.pass_events["team_id"] == team_id)
        ]
        made = pe.groupby("passer_id").agg(
            x=("start_x", "mean"), y=("start_y", "mean"), made=("event_id", "count")
        )
        recv = pe.groupby("recipient_id").agg(
            rx=("end_x", "mean"), ry=("end_y", "mean"), received=("event_id", "count")
        )
        nodes = made.join(recv, how="outer")
        nodes["made"] = nodes["made"].fillna(0)
        nodes["received"] = nodes["received"].fillna(0)
        # vị trí trung bình = trung bình có trọng số của điểm chuyền đi và điểm nhận bóng
        tot = (nodes["made"] + nodes["received"]).clip(lower=1)
        nodes["px"] = (
            nodes["x"].fillna(0) * nodes["made"] + nodes["rx"].fillna(0) * nodes["received"]
        ) / tot
        nodes["py"] = (
            nodes["y"].fillna(0) * nodes["made"] + nodes["ry"].fillna(0) * nodes["received"]
        ) / tot
        links = pe.groupby(["passer_id", "recipient_id"]).size().rename("n").reset_index()
        return {
            "match": self.match_by_id[match_id],
            "team_id": team_id,
            "team": self.team_name[team_id],
            "n_passes": int(len(pe)),
            "nodes": [
                {
                    **self._pname(int(pid)),
                    "x": round(float(r.px), 2),
                    "y": round(float(r.py), 2),
                    "made": int(r.made),
                    "received": int(r.received),
                }
                for pid, r in nodes.iterrows()
            ],
            "links": [
                {"src": int(r.passer_id), "dst": int(r.recipient_id), "n": int(r.n)}
                for r in links.itertuples()
            ],
        }
