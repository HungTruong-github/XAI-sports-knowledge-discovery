"""Khởi động ứng dụng: python backend/run.py  ->  http://127.0.0.1:8000"""

import os
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("XAI_APP_HOST", "127.0.0.1"),
        port=int(os.environ.get("XAI_APP_PORT", "8000")),
        reload=False,
    )
