"""Plain average: the starter's workflow (fixed filter, no drift correction, plain unwrapping)."""
from benchmark.methods import _common
from trustnet import classical as C


def reconstruct(objects, references, info):
    return _common.run(objects, references, info, C.STARTER)
