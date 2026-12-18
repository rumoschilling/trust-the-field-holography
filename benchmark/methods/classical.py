"""Best classical: the strongest of four versions of trustnet/classical.py, chosen on tuning scenes
of the same drift (final/run_classical.py). It is TOLD the kind of drift (info["drift"]); our
network is not."""
from benchmark.methods import _common
from final import run_classical as RC


def reconstruct(objects, references, info):
    version = RC.CHOICE["drift2"] if info["drift"] == "2px" else "best"
    st, side = _common.batch(objects, references, info)
    return RC.call(version, st, side)["wave"][0].numpy()
