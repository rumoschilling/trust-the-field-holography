"""Numbers from per-scene results (numpy dicts with err, nll, prob, inside, map, map_standard, kind, ...).
Empty (vacuum) scenes are left out everywhere: their true value is exactly 0, so accepting them says nothing about objects."""
import math
import numpy as np

TOL = 0.03


def threshold(prob, err, wrong):
    """Lowest threshold at which at most `wrong` of the accepted scenes are off by more than TOL."""
    i = np.argsort(-prob, kind="stable"); rate = np.cumsum(err[i] > TOL) / np.arange(1, len(i) + 1)
    ok = np.nonzero(rate <= wrong)[0]
    return np.inf if len(ok) == 0 else prob[i[ok[-1]]]


def accept(prob, err, wrong):
    """Threshold chosen on one half, scored on the other, both ways round -> (accepted share, wrong among accepted)."""
    half = np.random.default_rng(0).permutation(len(prob)) % 2 == 0; a = np.zeros(len(prob), bool)
    for h in (half, ~half): a[~h] = prob[~h] >= threshold(prob[h], err[h], wrong)
    return a.mean(), (err[a] > TOL).mean() if a.any() else 0.0


def ece(prob, good, bins=10):
    """Mean gap between stated and real hit rate, over equally filled bins."""
    return float(np.mean([abs(prob[c].mean() - good[c].mean()) for c in np.array_split(np.argsort(prob), bins)]))


KINDS = ("particles", "vortex", "pn", "smooth", "vacuum")
P_TOL = lambda s: np.array([math.erf(TOL / v / math.sqrt(2)) for v in s])      # P(|error| <= TOL) for a normal error


def table(r, kinds=(0, 1, 2, 3)):
    m = np.isin(r["kind"], kinds); g = lambda k: r[k][m]
    e = g("err"); a = g("prob") >= 0.95
    t = dict(n=len(e), nll=g("nll").mean(), err_med=np.median(e), classical_med=np.median(g("classical_err")), within=(e <= TOL).mean(),
             classical_within=(g("classical_err") <= TOL).mean(), cover95=g("inside").mean(), accept95=a.mean(), accept95_wrong=(e[a] > TOL).mean() if a.any() else 0.0,
             map=g("map").mean(), map_standard=g("map_standard").mean(), phase=g("phase").mean(), phase_standard=g("phase_standard").mean())
    if "grad" in r: t["grad"], t["grad_standard"] = g("grad").mean(), g("grad_standard").mean()
    for name in ("prob", "judge"):
        p = g(name)
        if np.isnan(p).any(): continue
        t[name + "_ece"] = ece(p, e <= TOL)
        for w in (0.01, 0.05): t[f"{name}_acc{int(100 * w)}"], t[f"{name}_acc{int(100 * w)}_wrong"] = accept(p, e, w)
    t["ideal95"], t["ideal95_known_ref"] = ((P_TOL(g(k)) >= .95).mean() for k in ("ideal", "ideal_known_ref"))      # share that electron noise alone would let through
    return t
