"""Our network ("trust the field"). Checkpoint: environment variable BENCHMARK_CHECKPOINT
(default models/long16.pt), optional BENCHMARK_MODEL if it holds several networks."""
import os
from pathlib import Path

import torch

from benchmark.methods import _common
from final import run_nets
from trustnet_size import size256

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = os.environ.get("BENCHMARK_CHECKPOINT", str(ROOT / "models/long16.pt"))
_net = []


def network():
    if not _net:
        nets = size256.load(CHECKPOINT, "cpu")
        name = os.environ.get("BENCHMARK_MODEL") or next(iter(nets))
        _net.append(nets[name][0])
    return _net[0]


def reconstruct(objects, references, info):
    st, side = _common.batch(objects, references, info)
    z = run_nets.run(network(), st, side)[0][0]
    return torch.complex(z[0], z[1]).numpy()
