"""Expose repository paths to unchanged, frozen collection modules."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code/shared'))
from project_paths import REPO_ROOT, relocated_path  # noqa: E402,F401
