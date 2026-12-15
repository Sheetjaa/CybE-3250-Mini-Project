"""Fixed checkpoint validation shared by the two independent loaders."""
from hashlib import sha256
from pathlib import Path


def load_weights(filename, digest):
    import torch
    from .environment import ACTIONS, FEATURE_NAMES, SCALES

    path = Path(__file__).parent / 'models' / filename
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected checkpoint hash for {path}')
    data = torch.load(path, map_location='cpu', weights_only=True)
    schema = data['schema']
    if tuple(schema['names']) != FEATURE_NAMES or tuple(schema['scales']) != SCALES:
        raise ValueError('Observation layout differs from checkpoint')
    if data.get('actions', data['config'].get('actions')) != [a.to_dict() for a in ACTIONS]:
        raise ValueError('Action mapping differs from checkpoint')
    return data
