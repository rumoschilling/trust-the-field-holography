"""Published default: filter of a third of the carrier frequency, alignment by correlation."""
from benchmark.methods import _common
from trustnet import classical as C


def reconstruct(objects, references, info):
    return _common.run(objects, references, info, C.EXPERT)
