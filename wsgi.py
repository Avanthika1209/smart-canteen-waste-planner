"""WSGI entrypoint for production deployment (Gunicorn / Render / Railway / Docker)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from canteen_planner.app import create_app

app = create_app()

if __name__ == "__main__":
    app.run()
