"""API FastAPI của ứng dụng trình diễn: mô hình huấn luyện trên Premier League, dự đoán trên La Liga.

API mỏng: chỉ đọc kết quả và gọi xai_football để suy luận / giải thích. Không huấn luyện.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import DEFAULT_MODEL, DEFAULT_SEED, MODELS, SEEDS, SETTINGS
from .store import Store

state: dict[str, Store] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["store"] = Store(SETTINGS)
    yield
    state.clear()


app = FastAPI(title="XAI Football — EPL → La Liga", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def store() -> Store:
    return state["store"]


def _check_model(model: str, seed: int) -> None:
    if model not in MODELS or seed not in SEEDS:
        raise HTTPException(422, f"model phải thuộc {MODELS}, seed thuộc {SEEDS}")


@app.get("/api/health")
def health() -> dict:
    s = store()
    return {
        "status": "ok",
        "graphs": len(s.graphs),
        "matches": len(s.matches),
        "models_available": len(s.zoo.thresholds),
    }


@app.get("/api/overview")
def overview() -> dict:
    return store().overview()


@app.get("/api/models")
def models() -> dict:
    return store().models()


@app.get("/api/teams")
def teams() -> list[dict]:
    return store().teams


@app.get("/api/matches")
def matches(team_id: int | None = None) -> list[dict]:
    ms = store().matches
    if team_id is not None:
        ms = [m for m in ms if team_id in (m["home_id"], m["away_id"])]
    return ms


@app.get("/api/matches/{match_id}")
def match_detail(match_id: int) -> dict:
    try:
        return store().match_detail(match_id)
    except KeyError:
        raise HTTPException(404, "Không tìm thấy trận đấu") from None


@app.get("/api/possessions/{match_id}/{possession_id}")
def possession(match_id: int, possession_id: int) -> dict:
    try:
        return store().possession(match_id, possession_id)
    except KeyError:
        raise HTTPException(404, "Không tìm thấy pha kiểm soát bóng") from None


@app.get("/api/possessions/{match_id}/{possession_id}/explain")
def explain(
    match_id: int,
    possession_id: int,
    model: str = DEFAULT_MODEL,
    seed: int = DEFAULT_SEED,
    method: Literal["occlusion", "gnn_explainer"] = "occlusion",
) -> dict:
    _check_model(model, seed)
    try:
        return store().explain(match_id, possession_id, model, seed, method)
    except KeyError:
        raise HTTPException(404, "Không tìm thấy pha kiểm soát bóng") from None


@app.get("/api/players")
def players(
    team_id: int | None = None, min_possessions: int = Query(150, ge=1, le=5000)
) -> list[dict]:
    return store().players_table(team_id, min_possessions)


@app.get("/api/centrality")
def centrality() -> dict:
    return store().centrality()


@app.get("/api/teams/{team_id}/network")
def team_network(team_id: int, match_id: int) -> dict:
    try:
        return store().team_network(team_id, match_id)
    except KeyError:
        raise HTTPException(404, "Đội không thi đấu trong trận này") from None


# ---- Frontend đã build (frontend/dist) được phục vụ tại "/" ----
if SETTINGS.frontend_dist.exists():
    app.mount("/assets", StaticFiles(directory=SETTINGS.frontend_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = SETTINGS.frontend_dist / path
        return FileResponse(f if path and f.is_file() else SETTINGS.frontend_dist / "index.html")
