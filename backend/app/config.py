"""Cấu hình đường dẫn của ứng dụng. Mọi thứ chỉ ĐỌC — backend không huấn luyện gì."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODELS = ["mpnn", "graphsage", "gatv2", "gcn"]
SEEDS = [42, 123, 456, 789, 1024]
MODEL_LABELS = {"mpnn": "MPNN", "graphsage": "GraphSAGE", "gatv2": "GATv2", "gcn": "GCN"}

# Mô hình mặc định của ứng dụng: MPNN, seed có AUC-PR validation EPL cao nhất
# (experiments/official/mpnn/aggregate_summary.json -> best_seed_by_val_auc_pr).
DEFAULT_MODEL = "mpnn"
DEFAULT_SEED = 789


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    experiments_dir: Path = ROOT / "experiments" / "official"
    processed_dir: Path = ROOT / "data" / "processed" / "cross_league_laliga"
    interim_dir: Path = ROOT / "data" / "interim" / "cross_league_laliga"
    raw_dir: Path = ROOT / "data" / "raw" / "11" / "27"
    results_dir: Path = Path(
        os.environ.get("XAI_APP_RESULTS", ROOT / "results" / "cross_league" / "official_5seed")
    )
    frontend_dist: Path = ROOT / "frontend" / "dist"

    @property
    def app_dir(self) -> Path:
        return self.processed_dir / "app"


SETTINGS = Settings()
