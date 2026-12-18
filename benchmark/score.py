"""Numbers per scene and comparisons between methods. Errors come from final/metrics.py, the same
definitions as in all our tables."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from benchmark.make_set import BUMP_RAD
from final import metrics as Q


def as_wave(out, size):
    """A method's answer -> unit complex map (S, S); a phase in rad or a complex map are both fine"""
    z = np.asarray(out)
    if z.shape != (size, size):
        raise ValueError(f"the method returned shape {z.shape}, expected ({size}, {size})")
    z = z.astype(np.complex64) if np.iscomplexobj(z) else np.exp(1j * z.astype(np.float64)).astype(np.complex64)
    return z / np.maximum(np.abs(z), 1e-12)


def errors(z, truth, ok):
    """Squared phase and gradient error of one map (outer 8 px left out, free overall phase)"""
    e = Q.errors(z[None], truth[None], ok[None])
    return float(e["phase2"][0]), float(e["grad2"][0])


def height(z, z_twin, feature, ok):
    """Share of the small bump that a method keeps: the difference between its maps of the scene
    with and without the bump, projected on the bump (as `feature all` in final/bias.py). nan where
    the bump lies on pixels that do not count (iron steps)."""
    m = Q.inside(len(z)) & ok
    b = feature / BUMP_RAD
    if (b * m).sum() < 0.9 * b.sum():
        return np.nan
    q = z_twin * np.conj(z)
    q = np.angle(q * np.exp(-1j * np.angle((q * m).sum())))
    b = (b - b[m].mean()) * m
    return float((q * b).sum() / (b * b).sum() / BUMP_RAD)


def compare(mine, other, mask):
    """Paired by scene: phase and gradient rmse of mine against other in % (95 % bootstrap), and the
    difference of the share of the small feature kept in points"""
    f = lambda key, who: who[key][mask]
    return dict(phase=Q.ratio(f("phase2", mine), f("phase2", other)),
                grad=Q.ratio(f("grad2", mine), f("grad2", other)),
                feature=_difference(f("height", mine), f("height", other)))


def _difference(x, y):
    if (np.isfinite(x) & np.isfinite(y)).sum() < 4:
        return (np.nan,) * 3
    return Q.difference(x, y)


def summary(r, mask):
    """rms phase and gradient error over scenes, mean share of the feature kept, counts"""
    p, g, h = (r[k][mask] for k in ("phase2", "grad2", "height"))
    return dict(n=int(mask.sum()), failed=int((~np.isfinite(p)).sum()), phase=float(Q.rms(p)), grad=float(Q.rms(g)),
                feature=float(np.nanmean(h)) if np.isfinite(h).any() else np.nan, feature_n=int(np.isfinite(h).sum()))
