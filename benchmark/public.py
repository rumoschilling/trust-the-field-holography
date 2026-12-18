"""Reading the public set (made by `python -m benchmark.make_set`)."""
import numpy as np

from benchmark.make_set import CELLS, DATA, PAIRS, path

SIZES = (128, 256)


class PublicSet:
    """All scenes of one image size. Arrays are memory-mapped: nothing large is read until used."""

    def __init__(self, size):
        if not path(size, "images").exists():
            raise SystemExit(f"{path(size, 'images')} is missing: run  python -m benchmark.make_set  first")
        self.size = size
        self.images = np.load(path(size, "images"), mmap_mode="r")
        self.twins = np.load(path(size, "twins"), mmap_mode="r")
        self.truth = np.load(path(size, "truth"), mmap_mode="r")
        self.ok = np.load(path(size, "ok"), mmap_mode="r")
        self.feature = np.load(path(size, "feature"), mmap_mode="r")
        self.info = dict(np.load(path(size, "info")))
        self.n = len(self.images)

    def scene(self, i, pairs, twin=False):
        """-> objects (pairs, S, S), references (pairs, S, S) as float32 counts, info for the method"""
        x = (self.twins if twin else self.images)[i].astype(np.float32)
        specimen, drift = CELLS[int(self.info["cell"][i])]
        info = dict(side=self.info["side"][i].astype(float), period_px=float(self.size / np.hypot(*self.info["side"][i])),
                    pixel_nm=float(self.info["pixel_nm"][i]), size=self.size, pairs=pairs, drift=drift)
        return x[:pairs], x[PAIRS:PAIRS + pairs], info

    def groups(self):
        """{group name: boolean mask over scenes}. Signal is split at the median of this size."""
        cell = self.info["cell"]
        specimen = np.array([CELLS[c][0] for c in cell])
        drift = np.array([CELLS[c][1] for c in cell])
        high = self.info["signal"] >= np.median(self.info["signal"])
        return {"all": np.ones(self.n, bool),
                "drift small": drift == "small", "drift 2 px/image": drift == "2px",
                "signal low": ~high, "signal high": high,
                "specimen simulated": specimen == "simulated", "specimen iron": specimen == "iron"}
