"""One definition of every number, for all methods and sets. z: complex maps (b, 128, 128), numpy; only the angle counts for errors.
Region: outer 8 px left out, and only pixels with `ok` (final/sets.py). One free overall phase per scene. With ok everywhere True this equals trustnet/check_classical.errors (checked in final/check_final.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from trustnet import gpu as tgpu
from trustnet_size.model import summarise
def inside(S): m = np.zeros((S, S), bool); m[8:-8, 8:-8] = True; return m
TOL = 0.03


def residual(z, t, ok=None):
    """Phase error map in rad after the best overall phase, and the mask of pixels that count"""
    m = inside(t.shape[-1])[None] & (np.ones(t.shape, bool) if ok is None else np.asarray(ok)); e = np.asarray(z).astype(np.complex64) * np.exp(-1j * np.asarray(t)).astype(np.complex64); e /= np.maximum(np.abs(e), 1e-12)
    g = (e * m).sum((1, 2)); return np.angle(e * (g / np.maximum(np.abs(g), 1e-12)).conj()[:, None, None]), m


def errors(z, t, ok=None):
    """-> dict per scene: phase2, grad2 (mean squared errors), edge2 (phase, pixels near unresolvable steps; nan if there are none)"""
    d, m = residual(z, t, ok); mean = lambda a, w: np.where(w.any((1, 2)), (a * w).sum((1, 2)) / np.maximum(w.sum((1, 2)), 1), np.nan); u = np.exp(1j * d); off = inside(t.shape[-1])[None] & ~m
    gy, gx = np.zeros(d.shape), np.zeros(d.shape); gy[:, 1:-1] = np.angle(u[:, 2:] * u[:, :-2].conj()) / 2; gx[:, :, 1:-1] = np.angle(u[:, :, 2:] * u[:, :, :-2].conj()) / 2
    all_ok = np.ones(d.shape, bool) if ok is None else np.asarray(ok); n = all_ok.copy(); n[:, 1:-1] &= all_ok[:, 2:] & all_ok[:, :-2]; n[:, :, 1:-1] &= all_ok[:, :, 2:] & all_ok[:, :, :-2]; n &= m
    return dict(phase2=mean(d**2, m), grad2=mean(gy**2, n) + mean(gx**2, n), edge2=mean(d**2, off))


def true_value(t, ok=None):
    """Right box minus left box of the true phase; nan where an unresolvable step lies in the image"""
    if t.shape[-1] != 128: return np.full(len(t), np.nan)                 # the boxes of the value are defined at 128 px
    y = tgpu.measurement(torch.as_tensor(np.asarray(t))).numpy(); return y if ok is None else np.where(np.asarray(ok).all((1, 2)), y, np.nan)


def net_value(rows):
    """rows: one or several networks' `run_nets.stored` -> value, ends of the 95 % interval. Several: the mean of their densities"""
    k = len(rows); z0 = rows[0]["zero"]; T = lambda a: torch.from_numpy(np.concatenate(a, 1)).float()
    d = (T([r["logit"] - np.log(k) for r in rows]), T([r["mean"] + (r["zero"] - z0)[:, None] for r in rows]), T([r["logs"] for r in rows]), torch.zeros(sum(r["logit"].shape[1] for r in rows), dtype=torch.bool), None)
    est, _, lo, _, hi = summarise(d); return [v.numpy() + z0 for v in (est, lo, hi)]


def image_value(z): return tgpu.measurement(tgpu.unwrap2(torch.from_numpy(np.angle(z)))).numpy()


def mean_map(zs, unit=False):
    """Mean of several complex maps after each is turned to the overall phase of the first (the overall phase of a map is arbitrary)"""
    out = 0; first = zs[0]
    for z in zs:
        g = (first * z.conj())[:, 8:-8, 8:-8].sum((1, 2)); w = z * (g / np.maximum(np.abs(g), 1e-12))[:, None, None]; out = out + (w / np.maximum(np.abs(w), 1e-12) if unit else w)
    return out / len(zs)


# ---------------------------------------------------------------- comparisons, always paired by scene
rms = lambda a2, axis=None: np.sqrt(np.nanmean(a2, axis))


def draws(n, reps=2000): return np.random.default_rng(0).integers(0, n, (reps, n))


def ratio(a2, b2):
    """Pooled rmse of a against b in % with a 95 % bootstrap interval over scenes. a2, b2: squared errors per scene"""
    f = np.isfinite(a2) & np.isfinite(b2); a2, b2 = a2[f], b2[f]
    if len(a2) < 4: return (np.nan,) * 3
    i = draws(len(a2)); r = np.sqrt(a2[i].mean(1) / b2[i].mean(1)); return tuple(100 * (v - 1) for v in (np.sqrt(a2.mean() / b2.mean()), *np.percentile(r, [2.5, 97.5])))


def scenes(a2, b2):
    """Median over scenes of the change in rmse (%), share of scenes in which a is better (%)"""
    f = np.isfinite(a2) & np.isfinite(b2); return 100 * (np.median(np.sqrt(a2[f] / np.maximum(b2[f], 1e-12))) - 1), 100 * (a2[f] < b2[f]).mean()


def difference(x, y):
    """Mean of x - y (shares per scene) in points with a 95 % bootstrap interval"""
    d = (np.asarray(x, float) - np.asarray(y, float)); d = d[np.isfinite(d)]; m = d[draws(len(d))].mean(1); return tuple(100 * v for v in (d.mean(), *np.percentile(m, [2.5, 97.5])))


show = lambda v, unit="": f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]{unit}"
