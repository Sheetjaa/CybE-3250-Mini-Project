"""Freeway Drift training, evaluation and experiment paths."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GAME_ROOT = ROOT.parent
RELOCATED = {'configs', 'models', 'experiments', 'visualization', 'tests', 'train.py', 'evaluate.py', 'benchmark.py'}


def resolve_path(value):
    """Accept current paths and the old game-root paths saved in experiment metadata."""
    path = Path(value).expanduser()
    if path.exists():
        return path
    if not path.is_absolute() and path.parts[:1] == (GAME_ROOT.name,):
        relative = Path(*path.parts[1:])
    else:
        try:
            relative = path.resolve().relative_to(GAME_ROOT)
        except ValueError:
            relative = path
    if not relative.is_absolute() and relative.parts and relative.parts[0] in RELOCATED:
        return ROOT / relative
    return path


def archive_root():
    location = os.getenv('FREEWAY_ARCHIVE')
    if location:
        return Path(location).expanduser().resolve()
    index = json.loads((ROOT / 'experiments/archive.json').read_text())
    return (GAME_ROOT / index['snapshot']).resolve()
