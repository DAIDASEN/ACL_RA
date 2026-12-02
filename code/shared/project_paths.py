"""Canonical paths and relocation of immutable historical path records."""
from pathlib import Path
import json

REPO_ROOT = Path(__file__).resolve().parents[2]


def relocated_path(value):
    path = Path(value)
    absolute = path if path.is_absolute() else REPO_ROOT / path
    if absolute.exists():
        return absolute
    if not absolute.is_relative_to(REPO_ROOT):
        return absolute
    rel = absolute.relative_to(REPO_ROOT).as_posix()
    mapping_file = REPO_ROOT / 'archive/cleanup_20261127/reorganization.json'
    moves = json.loads(mapping_file.read_text())['moves']
    for old, new in sorted(moves, key=lambda pair: len(pair[0]), reverse=True):
        if rel == old or rel.startswith(old + '/'):
            return REPO_ROOT / new / rel[len(old):].lstrip('/')
    return absolute
