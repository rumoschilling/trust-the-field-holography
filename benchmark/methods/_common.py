"""Shared by the classical adapters: one scene -> the batch form of trustnet/classical.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from trustnet import classical as C


def batch(objects, references, info):
    """(n, S, S) + (n, S, S) -> images (1, 2n, S, S) float32, objects first; stripe frequency (1, 2)"""
    st = torch.from_numpy(np.concatenate([objects, references]).astype(np.float32))[None]
    return st, torch.tensor(np.asarray(info["side"], np.float32))[None]


def run(objects, references, info, settings):
    """trustnet/classical.py with these settings at any image size (constants set by size256.classical_at)"""
    st, side = batch(objects, references, info)
    S = st.shape[-1]
    if S == 128:
        return C.reconstruct(st, side, **settings)["wave"][0].numpy()
    from trustnet_size import size256
    with size256.classical_at(S, S * 3 // 2):
        return C.reconstruct(st, side, **settings)["wave"][0].numpy()
