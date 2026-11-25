"""Kiểm thử API ứng dụng. Chạy: python -m pytest backend/tests -q

Cần dữ liệu ứng dụng (python backend/build_app_data.py); bỏ qua nếu chưa có.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "src"))

from app.config import DEFAULT_MODEL, DEFAULT_SEED, MODELS, SEEDS, SETTINGS  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (SETTINGS.app_dir / "meta.json").exists(), reason="chưa chạy backend/build_app_data.py"
)


@pytest.fixture(scope="module")
def client():
    from app.main import app
    from fastapi.testclient import TestClient

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def pred() -> pd.DataFrame:
    return pd.read_parquet(SETTINGS.results_dir / "predictions_laliga.parquet")


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["matches"] == 380 and r["models_available"] == 20


def test_overview_matches_result_files(client):
    o = client.get("/api/overview").json()
    summ = pd.read_csv(SETTINGS.results_dir / "model_transfer_summary.csv").set_index("model")
    assert o["protocol"]["training_on_target"] is False
    assert o["verification"] == {**o["verification"], "passed": 20, "total": 20}
    assert {r["model"] for r in o["summary"]} == set(MODELS)
    for r in o["summary"]:
        assert r["laliga_auc_pr_mean"] == pytest.approx(summ.loc[r["model"], "laliga_auc_pr_mean"])
        assert r["epl_test_auc_pr_mean"] == pytest.approx(
            summ.loc[r["model"], "epl_test_auc_pr_mean"]
        )
    assert len(o["per_seed"]) == 40


def test_models_payload(client):
    m = client.get("/api/models").json()
    assert len(m["checkpoints"]) == 20 and len(m["verification"]) == 20
    assert len(m["per_team"]) == 20 * 4
    for k in MODELS:
        for dom in ("epl_test", "laliga"):
            c = m["curves"][k][dom]
            assert c["pr"] and c["roc"] and c["calibration"]


def test_matches_and_teams(client):
    teams = client.get("/api/teams").json()
    assert len(teams) == 20
    ms = client.get("/api/matches").json()
    assert len(ms) == 380
    tid = teams[0]["id"]
    sub = client.get(f"/api/matches?team_id={tid}").json()
    assert len(sub) == 38 and all(tid in (m["home_id"], m["away_id"]) for m in sub)


def test_match_detail_consistent_with_predictions(client, pred):
    mid = int(pred.match_id.iloc[0])
    d = client.get(f"/api/matches/{mid}").json()
    sub = pred[pred.match_id == mid]
    assert len(d["possessions"]) == len(sub)
    assert sum(p["y_true"] for p in d["possessions"]) == int(sub.y_true.sum())
    col = f"{DEFAULT_MODEL}_s{DEFAULT_SEED}"
    by = {p["possession_id"]: p for p in d["possessions"]}
    for r in sub.itertuples():
        assert by[r.possession_id]["prob"] == pytest.approx(float(getattr(r, col)), abs=1e-4)
        assert by[r.possession_id]["predicted"] == int(getattr(r, col) >= d["threshold"])
    assert client.get("/api/matches/1").status_code == 404


def test_possession_and_live_inference_match_saved_predictions(client, pred):
    """Xác suất tính trực tiếp bằng checkpoint EPL phải trùng bảng dự đoán của scripts/16."""
    rng = np.random.default_rng(0)
    rows = pred.iloc[rng.choice(len(pred), size=12, replace=False)]
    for r in rows.itertuples():
        p = client.get(f"/api/possessions/{r.match_id}/{r.possession_id}").json()
        assert p["label"] == r.y_true
        assert (len(p["shots"]) > 0) == bool(r.y_true), "cú sút hiển thị phải khớp nhãn"
        assert len(p["nodes"]) == r.n_nodes and len(p["edges"]) == r.n_edges
        for e in p["edges"]:
            assert (
                0 <= e["x1"] <= 120
                and 0 <= e["x2"] <= 120
                and 0 <= e["y1"] <= 80
                and 0 <= e["y2"] <= 80
            )
            assert 0 <= e["src"] < r.n_nodes and 0 <= e["dst"] < r.n_nodes
        probs = {x["model"]: x for x in p["probs"]}
        for m in MODELS:
            for s in probs[m]["seeds"]:
                assert s["prob"] == pytest.approx(float(getattr(r, f"{m}_s{s['seed']}")), abs=1e-4)
    # suy luận trực tiếp (không qua cache) cho mô hình khác mặc định
    r = rows.iloc[0]
    for m, s in (("gcn", 42), ("gatv2", 1024), ("graphsage", 456), ("mpnn", 123)):
        e = client.get(
            f"/api/possessions/{r.match_id}/{r.possession_id}/explain?model={m}&seed={s}"
        ).json()
        assert e["prob"] == pytest.approx(float(r[f"{m}_s{s}"]), abs=1e-4)


def test_explanations(client, pred):
    big = pred[pred.n_edges >= 5].iloc[[0, 50, 500]]
    for r in big.itertuples():
        base = f"/api/possessions/{r.match_id}/{r.possession_id}/explain"
        occ = client.get(base).json()
        assert len(occ["edges"]) == r.n_edges
        assert sorted(e["rank"] for e in occ["edges"]) == list(range(1, r.n_edges + 1))
        for e in occ["edges"]:
            assert e["delta"] == pytest.approx(occ["prob"] - e["prob_without"], abs=2e-4)
            assert 0 <= e["prob_without"] <= 1
        k = occ["fidelity"]["k"]
        assert sum(e["top"] for e in occ["edges"]) == k == max(1, round(0.3 * r.n_edges))
        assert sum(pl["impact_total"] for pl in occ["players"]) == pytest.approx(
            2 * sum(e["delta"] for e in occ["edges"]), abs=5e-3
        )
        # mô hình không mặc định: occlusion tính trực tiếp phải nhất quán với chính nó
        other = client.get(base + "?model=mpnn&seed=42").json()
        assert other["prob"] == pytest.approx(float(getattr(r, "mpnn_s42")), abs=1e-4)
        gx = client.get(base + "?method=gnn_explainer").json()
        assert len(gx["edges"]) == r.n_edges and all(0 <= e["score"] <= 1 for e in gx["edges"])
        assert gx == client.get(base + "?method=gnn_explainer").json()
    assert client.get("/api/possessions/1/1/explain").status_code == 404
    r = big.iloc[0]
    assert (
        client.get(
            f"/api/possessions/{r.match_id}/{r.possession_id}/explain?model=xgboost"
        ).status_code
        == 422
    )
    assert (
        client.get(f"/api/possessions/{r.match_id}/{r.possession_id}/explain?seed=7").status_code
        == 422
    )


def test_cached_occlusion_equals_live(client, pred):
    """Cache occlusion của mô hình mặc định phải bằng kết quả tính trực tiếp."""
    from app.inference import occlusion_batch
    from app.main import state

    st = state["store"]
    net = st.zoo.get(DEFAULT_MODEL, DEFAULT_SEED)
    for idx in (0, 1234, 20000, len(pred) - 1):
        base, without = occlusion_batch(net, st.graphs[idx])
        r = pred.iloc[idx]
        e = client.get(f"/api/possessions/{r.match_id}/{r.possession_id}/explain").json()
        assert e["prob"] == pytest.approx(base, abs=1e-4)
        assert [
            x["prob_without"] for x in sorted(e["edges"], key=lambda x: x["k"])
        ] == pytest.approx(without, abs=2e-4)


def test_players_and_network(client):
    ps = client.get("/api/players?min_possessions=300").json()
    assert len(ps) > 50 and all(p["possessions"] >= 300 for p in ps)
    assert ps == sorted(ps, key=lambda p: -p["impact_per_possession"])
    m = client.get("/api/matches").json()[0]
    net = client.get(f"/api/teams/{m['home_id']}/network?match_id={m['match_id']}").json()
    ids = {n["id"] for n in net["nodes"]}
    assert (
        net["n_passes"] == sum(k["n"] for k in net["links"]) == sum(n["made"] for n in net["nodes"])
    )
    assert all(k["src"] in ids and k["dst"] in ids for k in net["links"])
    assert client.get(f"/api/teams/999999/network?match_id={m['match_id']}").status_code == 404
    assert len(SEEDS) == 5
