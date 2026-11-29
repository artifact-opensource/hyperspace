"""Portable paths (no machine-specific absolute paths anywhere in the repo)."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("HYPERSPACE_RESULTS_DIR", REPO_ROOT / "experiments" / "results"))
LOGS_DIR = Path(os.environ.get("HYPERSPACE_LOGS_DIR", REPO_ROOT / "experiments" / "logs"))


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR, LOGS_DIR
