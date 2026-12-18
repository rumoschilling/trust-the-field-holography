"""Part C: the reconstruction of trustnet/classical.py taken apart, so that ONE step can be exchanged at a time (building blocks imported, nothing changed there).
An aperture is a name in P["ap"] -> (radius in bins (b,), order as in classical.taper). Every intermediate result is kept in P["memo"], so arms share work."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, ".")
import numpy as np, torch
from trustnet import classical as C, gpu
from trustnet import check_classical as K

S, PAD = C.S, C.PAD
OUT = "expert_check/out/"
BS = int(os.environ.get("BS", 32))                                    # scenes per batch: 16 halves the memory, results identical


def prep(st, side):
    b, n, dev = len(st), st.shape[1] // 2, st.device
    w, k, nv = C.carrier_removed(st, side); kr = k.norm(dim=1)
    P = dict(r=w[:, n:], o=w[:, :n], nr=nv[:, n:], no=nv[:, :n].mean(1), k=k, kr=kr, n=n, b=b, memo={})
    P["inside"] = (C.grid(PAD, dev)[2][None] <= 0.6 * kr[:, None, None]).float()
    P["ap"] = dict(third=(kr / 3, 8), half=(kr / 2, 8), starter=(torch.full((b,), 8.0), 0))
    return P


def memo(P, key, f):
    if key not in P["memo"]: P["memo"][key] = f()
    return P["memo"][key]


def low(P, z, ap):
    q, order = P["ap"][ap]; return torch.fft.ifft2(torch.fft.fft2(z) * C.taper(q, "cpu", S, order)[:, None]).flatten(2)


def ref_phase(P, ref, ap, weights):
    if ref == "smooth": return memo(P, ("ref", "smooth"), lambda: C.smooth_reference(P["r"], P["nr"])[0])
    if ref == "given": return P["true_ref"]
    def f():
        z = low(P, P["r"], ap); c = C.factors(z, weights=weights); return torch.einsum("bn,bnp->bp", c.conj(), z).reshape(-1, S, S).angle()
    return memo(P, ("ref", ap, weights), f)


def aligned(P, ref, refap, weights, fac, drift, al):
    """-> object images without reference phase, factors, shift (None or (b, n, 2))"""
    key = (ref, "" if ref != "wave" else refap, weights)
    o = memo(P, ("o", key), lambda: P["o"] * torch.polar(torch.ones(P["b"], S, S), -ref_phase(P, ref, refap, weights))[:, None])
    stripes = lambda s: C.factors(low(P, o if s is None else torch.fft.ifft2(torch.fft.fft2(o) * C.phases(s, S, "cpu")), fac), P["no"][:, None] / S**2, weights)
    c0 = memo(P, ("c0", key, fac), lambda: stripes(None))
    if drift is None or P["n"] == 1: return o, c0, None
    def f():
        if drift == "smooth":
            s, c = None, c0
            for _ in range(2):
                A, M = C.combine(o, c, s); v = P["no"] / C.cabs2(c).sum(1); g = C.spectrum(C.filtered(A, M, P["inside"]), v)
                s, _i = C.estimate_shift(o, c, P["no"], g, "smooth"); c = stripes(s)
            return s, c
        if drift == "true": s = P["true_shift"]
        elif drift == "correlate": s = C.correlate_shift(o, c0, P["ap"][al][0])
        else: s = drift_rules[drift](P, o, c0, P["ap"][al][0])               # own rules, see c_expert2.py
        return s, stripes(s)
    s, c = memo(P, ("s", key, fac, drift, al if drift not in ("smooth", "true") else ""), f)
    return o, c, s


drift_rules = {}


def run(P, final="third", ref="wave", refap="third", weights=False, fac="third", drift="correlate", al="third"):
    """final: aperture name or "adaptive". ref: wave | smooth | given. refap, fac, al: apertures for reference, stripe factors, alignment. -> wave, shift"""
    o, c, s = aligned(P, ref, refap, weights, fac, drift, al)
    key = ("sum", ref, refap if ref == "wave" else "", weights, fac, str(drift), al if drift not in ("smooth", "true", None) else "")
    A, M = memo(P, key, lambda: C.combine(o, c, s))
    if final != "adaptive": q, order = P["ap"][final]; return C.filtered(A, M, C.taper(q, "cpu", PAD, order)), s
    v = P["no"] / C.cabs2(c).sum(1); f = C.spectrum(C.filtered(A, M, P["inside"]), v)
    p = f(C.grid(PAD, "cpu")[2]); H = p / (p + v[:, None, None]) * P["inside"]; H[:, 0, 0] = 1
    return C.filtered(A, M, H), s


EXPERT = dict(final="third", ref="wave", refap="third", weights=False, fac="third", drift="correlate", al="third")
BEST = dict(final="adaptive", ref="smooth", refap="starter", weights=True, fac="starter", drift="smooth", al="third")


def score(w, t):
    """squared phase error, squared gradient error, error of the scored value (robust unwrapping for every arm)"""
    return K.errors(w, t, gpu.measurement(C.unwrap(w))).numpy()


# ---------- tables
def noise_groups(n=1024):
    s = np.load("runs/compare_set/tune_settings.npz"); sig = np.sqrt(2 / (s["counts"][:n] * s["visibility"][:n]**2))
    e = np.quantile(sig, np.linspace(0, 1, 7)); return np.digitize(sig, e[1:-1]), e


def line(name, v, g, base=None):
    six = " ".join(f"{v[g == i, 0].mean()**.5:.3f}" for i in range(6))
    t = f"{name:46s} {v[:, 0].mean()**.5:.4f} | med {np.median(v[:, 0])**.5:.4f} | {six} | grad {v[:, 1].mean()**.5:.3f}"
    return t + (f" | vs base {K.rmse_difference(v, base)}" if base is not None else "")


def batches(job, n, workers, tag, *extra):
    """run job((i, *extra)) for every batch of BS tuning scenes, save each to out/parts/, print progress; -> list of dicts"""
    import time, pickle; from multiprocessing import get_context
    os.makedirs(OUT + "parts", exist_ok=True); f = lambda i: f"{OUT}parts/c_{tag}_{i}.pkl"; todo = [i for i in range(0, n, BS) if not os.path.exists(f(i))]; t0 = time.time()
    with get_context("spawn").Pool(workers, maxtasksperchild=4) as p:
        for j, (i, r) in enumerate(p.imap_unordered(job, [(i, *extra) for i in todo]), 1):
            pickle.dump(r, open(f(i) + ".tmp", "wb")); os.rename(f(i) + ".tmp", f(i))
            print(f"{tag}: {j}/{len(todo)} batches, {time.time()-t0:.0f} s, rest {(time.time()-t0)/j*(len(todo)-j):.0f} s", flush=True)
    return [pickle.load(open(f(i), "rb")) for i in range(0, n, BS)]


def join(rows): return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
