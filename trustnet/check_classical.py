"""Tests and scoring of classical.py (the expert workflow without a network).
  check_classical.py make tune|score [N]    simulate the fixed image sets once (CPU) -> runs/compare_set/{tune,score}_*
  check_classical.py known                  small tests with a known answer
  check_classical.py run tune|score N ...   see `main`
Sets: tune = scenes 2,020,000+, score = 2,030,000+, 1024 each, 16 object + 16 reference images, no reference error (p_ref 0).
The 4-pair case uses images 0-3 and 16-19 of the same series."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, ".")
from multiprocessing import get_context
from pathlib import Path
import numpy as np, torch
from trustnet import gpu

DIR, FIRST, B = Path("runs/compare_set"), dict(tune=2_020_000, score=2_030_000), 32
KINDS = ("particles", "vortex", "pn", "smooth", "vacuum")


def simulate(first, off=()):
    """One batch of B scenes -> images (b, 32, 128, 128), settings, canvas phase and amplitude. `off`: effects switched off, all else identical."""
    torch.set_num_threads(1)
    from trustnet.features import config
    from trustnet.train import scene
    ph, am, px = (torch.tensor(np.stack(v)).float() for v in zip(*(scene(s) for s in range(first, first + B))))
    c = gpu.draw(B, 16, px, "cpu", torch.Generator().manual_seed(first), 0.0)
    if "stretch" in off: c["back"] = torch.eye(2).expand(B, 2, 2).clone(); c["carrier"] = c["nominal"]
    if "astig" in off: c["astig"] = c["astig"] * 0
    if "drift" in off: c["shift"], c["smear"] = c["shift"] * 0, c["smear"] * 0
    if "pattern" in off: c["gain_error"] = c["gain_error"] * 0
    st = gpu.image(ph, am, c, noise="noise" not in off, gen=torch.Generator().manual_seed(first + 500_000_000))
    c["kind"] = torch.tensor([KINDS.index(config(s).scene) for s in range(first, first + B)])
    return st, c, ph, am


def job(first):
    st, c, ph, am = simulate(first)
    assert torch.isfinite(st).all() and st.max() < 60000
    return st.numpy().astype(np.float16), {k: v.numpy() for k, v in c.items()}, ph.numpy(), am.numpy().astype(np.float16)


def make(name, n=1024):
    DIR.mkdir(parents=True, exist_ok=True); t0 = time.time(); f = DIR / name; cs = []; M = gpu.MARGIN
    im = np.lib.format.open_memmap(f"{f}_images.npy", "w+", np.float16, (n, 32, 128, 128))
    ph = np.lib.format.open_memmap(f"{f}_canvas_phase.npy", "w+", np.float32, (n, 192, 192))
    am = np.lib.format.open_memmap(f"{f}_canvas_amplitude.npy", "w+", np.float16, (n, 192, 192))
    with get_context("spawn").Pool(6) as p:
        for i, (s, c, a, b) in enumerate(p.imap(job, range(FIRST[name], FIRST[name] + n, B))):
            k = slice(i * B, i * B + B); im[k], ph[k], am[k] = s, a, b; cs.append(c)
            if i % 4 == 3: print(f"{name}: {i * B + B}/{n} scenes, {time.time()-t0:.0f} s", flush=True)
    c = {k: np.concatenate([x[k] for x in cs]) for k in cs[0]}
    np.savez(f"{f}_settings.npz", seed=np.arange(FIRST[name], FIRST[name] + n), drift_px=np.hypot(*c["shift"][:, -1].T), drift4_px=np.hypot(*c["shift"][:, 3].T), **c)
    np.save(f"{f}_truth.npy", ph[:, M:-M, M:-M]); im.flush(); ph.flush(); am.flush(); print("MAKE_DONE", name)


def load(name, i, pairs=16):
    """Scenes i (slice) of a set -> images (float32, object images first), settings, true phase."""
    f = DIR / name; k = np.r_[0:pairs, 16:16 + pairs]
    st = torch.from_numpy(np.load(f"{f}_images.npy", mmap_mode="r")[i][:, k].astype(np.float32))
    if (name not in _S): _S[name] = dict(np.load(f"{f}_settings.npz"))
    return st, {k: torch.as_tensor(v[i]) for k, v in _S[name].items()}, torch.from_numpy(np.load(f"{f}_truth.npy", mmap_mode="r")[i].copy())


_S = {}
R = slice(8, -8)                                                      # starter region: 8 px rim left out


def errors(z, truth, value=None):
    """z: complex or phase map (b, 128, 128) -> per scene mean squared phase error, mean squared gradient error, value error."""
    if not z.is_complex(): z = torch.polar(torch.ones_like(z), z)
    e = z / z.abs().clamp_min(1e-12) * torch.polar(torch.ones_like(truth), -truth)
    gy, gx = (e[:, 2:] * e[:, :-2].conj()).angle() / 2, (e[:, :, 2:] * e[:, :, :-2].conj()).angle() / 2      # central differences, as np.gradient
    grad = gy[:, 7:-7, R].square().mean((1, 2)) + gx[:, R, 7:-7].square().mean((1, 2))
    e = e[:, R, R]; e = e * e.mean((1, 2), keepdim=True).conj(); ph = e.angle().square().mean((1, 2))
    if value is None: value = gpu.measurement(gpu.unwrap2(z.angle()))
    return torch.stack([ph, grad, (value - gpu.measurement(truth)).abs()], 1)


def truth_help(c, t, k, amp, n):
    """The quantities an oracle may know: reference phase, signal power by radius, factors c_i (from the true wave), shift."""
    from trustnet import classical as C
    u = torch.arange(128) / 128; dk = c["carrier"] - k; w = torch.polar(amp, t); W = C.window("cpu")
    ref = 2 * np.pi * (dk[:, 0, None, None] * u[:, None] + dk[:, 1, None, None] * u) + c["common"]
    P = C.cabs2(torch.fft.fft2((w - (w * W).sum((1, 2), keepdim=True) / W.sum()) * W, norm="ortho")) / W.square().mean(); r = C.grid(128, "cpu")[2].round().long()
    Pr = torch.zeros(len(w), 100).index_add_(1, r.flatten(), P.flatten(1)) / torch.zeros(100).index_add_(0, r.flatten(), torch.ones(128 * 128)).clamp_min(1); Pr[:, 0] = Pr[:, 1]
    def power(q): lo = q.floor().long().clamp_max(98); return Pr[:, lo] * (1 - (q - lo)) + Pr[:, lo + 1] * (q - lo)
    return dict(ref_phase=ref, power=power, shift=c["shift"][:, :n]), w


def true_factors(st, c, k_side, ref, w, n):
    from trustnet import classical as C
    o = C.carrier_removed(st, k_side)[0][:, :n] * torch.polar(torch.ones_like(ref), -ref)[:, None]
    a = torch.fft.ifft2(torch.fft.fft2(o) * C.phases(c["shift"][:, :n], 128, "cpu")); e = slice(20, -20)
    return (a * w.conj()[:, None])[:, :, e, e].sum((2, 3)) / C.cabs2(w)[:, None, e, e].sum((2, 3))


def oracle(st, c, t, amp, ref=True, **kw):
    from trustnet import classical as C
    n = st.shape[1] // 2; k = C.carrier_removed(st, c["nominal"])[1]; h, w = truth_help(c, t, k, amp, n); h["c"] = true_factors(st, c, c["nominal"], h["ref_phase"], w, n)
    if not ref: h.pop("ref_phase")
    return C.reconstruct(st, c["nominal"], **{**h, **kw})


def known():
    """Expected answers were written before the first run."""
    from trustnet import classical as C
    f = FIRST["tune"]; rms = lambda z, t: errors(z, t)[:, 0].sqrt(); say = lambda a, b, ok: print(("ok    " if ok else "WRONG ") + a + " | " + b, flush=True)
    M = slice(32, -32)
    st, c, ph, am = simulate(f, ("noise", "stretch", "astig", "drift", "pattern")); t, a = ph[:, M, M], am[:, M, M]; K = c["nominal"]
    r = C.reconstruct(st, K)
    W = torch.polar(a, t); d = C.grid(C.PAD, "cpu")[2]; lim = (d[None] <= 0.5 * r["carrier"].norm(dim=1)[:, None, None]).float()
    best = C.filtered(torch.fft.fft2(W, s=(C.PAD,) * 2), torch.fft.fft2(torch.ones_like(t), s=(C.PAD,) * 2), lim); e, g = rms(r["wave"], t), rms(best, t)
    say("1 no noise: error = that of the true wave cut at half the carrier, within 0.02 rad (median scene)", f"{e.median():.4f} against {g.median():.4f}, largest difference {(e - g).max():.3f}", (e - g).median() < .02)
    say("1b no noise, no drift: estimated shift below 0.1 px", f"largest {r['shift'].norm(dim=2).max():.3f}", r["shift"].norm(dim=2).max() < .1)
    # constant phase per image
    st, c, ph, am = simulate(f); n = 16; x = C.reconstruct(st, K, drift=None)
    o, k, nv = C.carrier_removed(st, K); turn = torch.polar(torch.ones(B, n), 6.28 * torch.rand(B, n)); cc = C.factors(o[:, :n].flatten(2)); c2 = C.factors((o[:, :n] * turn[..., None, None]).flatten(2))
    A1, _ = C.combine(o[:, :n], cc); A2, _ = C.combine(o[:, :n] * turn[..., None, None], c2); u = (A1.conj() * A2).sum((1, 2)); q = (A2 * C.unit(u).conj()[:, None, None] - A1).abs().amax((1, 2)) / A1.abs().amax((1, 2))
    say("2 constant phase per image: combined wave unchanged (relative change < 1e-3)", f"largest {q.max():.1e}", q.max() < 1e-3)
    # drift off
    st, c, ph, am = simulate(f, ("drift",)); t, a = ph[:, M, M], am[:, M, M]
    e0, e1, e2 = (errors(C.reconstruct(st, K, drift=k)["wave"], t)[:, 0].mean().sqrt() for k in (None, "decay", "smooth"))
    say("3 drift off: alignment changes the pooled error by less than 5 %", f"none {e0:.4f}, decay {e1:.4f}, smooth {e2:.4f}", max(abs(e1 / e0 - 1), abs(e2 / e0 - 1)) < .05)
    # true drift, and its sign
    st, c, ph, am = simulate(f); far = c["shift"][:, -1].norm(dim=1) > 2; t, a = ph[:, M, M], am[:, M, M]; sh = c["shift"]
    e = {k: errors(C.reconstruct(st, K, shift=v)["wave"], t)[far, 0].mean().sqrt() for k, v in dict(true=sh, none=sh * 0, minus=-sh).items()}
    say(f"4 sign: true shift < no shift < reversed shift ({int(far.sum())} scenes with > 2 px)", ", ".join(f"{k} {v:.4f}" for k, v in e.items()), e["true"] < e["none"] < e["minus"])
    h = oracle(st, c, t, a)["wave"]; E = errors(h, t)[:, 0].mean().sqrt()
    g = C.reconstruct(st, K, shift=sh, **{k: v for k, v in truth_help(c, t, C.carrier_removed(st, K)[1], a, 16)[0].items() if k != "shift"}); g = errors(g["wave"], t)[:, 0].mean().sqrt()
    say("5 true drift, reference and spectrum given, factors from the images: equals the oracle within 3 %", f"{g:.4f} against {E:.4f}", abs(g / E - 1) < .03)
    h = C.reconstruct(st.double().float() * 3, K)["phase"]; g = C.reconstruct(st, K)["phase"]
    say("6 three times the counts scale (camera gain): same phase (< 0.01 rad)", f"largest {(h - g).abs().amax((1, 2)).median():.1e} (median scene)", (h - g).abs().amax((1, 2)).median() < .01)


ARMS = {                                                              # build-up in the order oracle, filter, reference, weights, drift
    "starter filter (old standard)": "STARTER",
    "fixed 1/2 rule": dict(filter="half", reference="wave", weights=False, drift=None, unwrapping="simple"),
    "fixed 1/3 rule": dict(filter="third", reference="wave", weights=False, drift=None, unwrapping="simple"),
    "expert": "EXPERT",
    "expert, radius tuned once (1/4)": dict(filter=0.25, reference="wave", weights=False, drift="correlate"),
    "+ adaptive filter": dict(reference="wave", weights=False, drift=None, unwrapping="simple"),
    "+ smooth reference": dict(weights=False, drift=None, unwrapping="simple"),
    "+ contrast weights": dict(drift=None, unwrapping="simple"),
    "+ drift": dict(unwrapping="simple"),
    "+ robust unwrapping = best classical": "BEST",
    "best classical, simulator's drift law": dict(drift="decay"),
    "oracle, true reference": "oracle", "oracle, reference from images": "oracle_ref", "oracle, true reference, no drift correction": "oracle_still"}


def arm_job(a):
    from trustnet import classical as C
    torch.set_num_threads(1); name, i, pairs, arms, off = a; st, c, t = load(name, slice(i, i + B), pairs); side = c["nominal"]; M = slice(32, -32); out = {}
    if off: st, c, ph, am = simulate(FIRST[name] + i, off); t = ph[:, M, M]; amp = am[:, M, M]; st = st.half().float()[:, np.r_[0:pairs, 16:16 + pairs]]
    else: amp = torch.from_numpy(np.load(f"{DIR / name}_canvas_amplitude.npy", mmap_mode="r")[i:i + B][:, M, M].astype(np.float32))
    for k, kw in arms.items():
        if kw == "oracle": r = oracle(st, c, t, amp)
        elif kw == "oracle_ref": r = oracle(st, c, t, amp, ref=False)
        elif kw == "oracle_still": r = oracle(st, c, t, amp, shift=torch.zeros(len(st), pairs, 2))
        else: r = C.reconstruct(st, side, **(getattr(C, kw) if isinstance(kw, str) else kw))
        out[k] = torch.cat([errors(r["wave"], t, r["value"]), r["sigma_raw"][:, None] if "sigma_raw" in r else torch.full((len(t), 1), torch.nan), r["value"][:, None]], 1).numpy()
    return out


def evaluate(name, n, pairs, arms=ARMS, off=(), workers=6):
    """-> per arm (n, 5): squared phase error, squared gradient error, value error, stated error bar, value"""
    with get_context("spawn").Pool(workers) as p: rows = p.map(arm_job, [(name, i, pairs, arms, off) for i in range(0, n, B)], chunksize=1)
    return {k: np.concatenate([r[k] for r in rows]) for k in arms}


def stored(name, n, pairs, arms, workers=6):
    """evaluate, but every batch is saved when it is done (runs/compare_set/parts/), so an interrupted run goes on where it stopped."""
    import hashlib
    d = DIR / "parts" / f"{name}_{pairs}"; d.mkdir(parents=True, exist_ok=True); code = Path("trustnet/classical.py").read_bytes(); f = {}; todo = []
    for k, kw in arms.items():
        tag = hashlib.md5(code + repr(kw).encode()).hexdigest()[:10]                        # changed code or options -> computed again
        for i in range(0, n, B):
            f[k, i] = d / f"{tag}_{i}.npy"
            if not f[k, i].exists(): todo.append((name, i, pairs, {k: kw}, f[k, i]))
    t0 = time.time(); todo.sort(key=lambda a: list(arms).index(next(iter(a[3]))))
    with get_context("spawn").Pool(workers) as p:
        for j, _ in enumerate(p.imap_unordered(stored_job, todo, chunksize=1), 1):
            if j % 32 == 0 or j == len(todo): print(f"{name} {pairs} pairs: {j}/{len(todo)} batches, {time.time()-t0:.0f} s, rest about {(time.time()-t0)/j*(len(todo)-j):.0f} s", flush=True)
    return {k: np.concatenate([np.load(f[k, i]) for i in range(0, n, B)]) for k in arms}


def stored_job(a):
    r = arm_job((*a[:4], ())); tmp = a[4].with_suffix(".tmp.npy"); np.save(tmp, next(iter(r.values()))); tmp.rename(a[4])


def rmse_difference(a, b, n=2000):
    """Pooled phase rmse of a minus that of b, 95 % bootstrap interval over scenes (same scenes drawn for both)."""
    i = np.random.default_rng(0).integers(0, len(a), (n, len(a))); f = lambda x, j: np.sqrt(x[j, 0].mean(-1)); d = f(a, i) - f(b, i); j = np.arange(len(a))
    return f"{f(a, j) - f(b, j):+.4f} [{np.quantile(d, .025):+.4f}, {np.quantile(d, .975):+.4f}]"


def share_difference(a, b, n=2000):
    """Share of scored values within 0.03 rad, a minus b, paired bootstrap."""
    x = (a[:, 2] < .03) * 1. - (b[:, 2] < .03); d = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return f"{x.mean():+.3f} [{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]"


def calibrate(r, ob):
    """error bar = sqrt((a sigma)^2 + floor^2), fitted on tuning scenes with objects by a t distribution with 3 degrees of freedom (errors have long tails)."""
    from scipy import stats
    e, s = r[ob, 2], r[ob, 3]; best = min((-stats.t.logpdf(e / np.hypot(a * s, f), 3).sum() + np.log(np.hypot(a * s, f)).sum(), a, f) for a in np.arange(.4, 2.01, .05) for f in np.arange(0, .0201, .001))
    return best[1:]


def final(n=1024):
    from scipy import stats
    cal = {}
    for p in (16, 4):
        q = settings("tune", n, p); r = stored("tune", n, p, {"best": "BEST"}, 5); cal[p] = calibrate(r["best"], q["kind"] != 4)
    for p in (16, 4):
        q = settings("score", n, p); r = stored("score", n, p, ARMS, 5); np.savez(DIR / f"result_score_{p}.npz", **r); ob = q["kind"] != 4
        print(f"\n===== SCORE, {p} pairs"); table(r, q); g = r["+ robust unwrapping = best classical"]
        print("paired differences: pooled phase rmse, all scenes | share of values within 0.03 rad, scenes with objects")
        for x, y in [(list(ARMS)[i], list(ARMS)[j]) for i, j in ((3, 2), (4, 3), (5, 0), (6, 5), (7, 6), (8, 7), (9, 8), (10, 9))] + [("+ robust unwrapping = best classical", k) for k in ("starter filter (old standard)", "expert", "expert, radius tuned once (1/4)", "oracle, true reference", "oracle, reference from images")]:
            print(f"   {x}  minus  {y}: {rmse_difference(r[x], r[y])} | {share_difference(r[x][ob], r[y][ob])}")
        a, f = cal[p]; s = np.hypot(a * g[ob, 3], f); e = g[ob, 2]; P = 2 * stats.t.cdf(.03 / s, 3) - 1
        print(f"error bar (scale {a:.2f}, floor {f:.3f} from the tuning scenes, t with 3 degrees of freedom): raw 95 % interval covers {(e < 1.96 * g[ob, 3]).mean():.3f}; calibrated {(e < stats.t.ppf(.975, 3) * s).mean():.3f}")
        for c in (.95, .9, .8): print(f"   accept if P(within 0.03) >= {c}: {(P >= c).sum()} of {ob.sum()} scenes = {(P >= c).mean():.3f}, wrong {(e[P >= c] > .03).sum()}")
    print("FINAL_DONE")


def settings(name, n, pairs):
    s = np.load(f"{DIR / name}_settings.npz"); g = s["counts"] * s["visibility"]**2
    return dict(drift=s["drift_px" if pairs == 16 else "drift4_px"][:n], signal=g[:n], cuts=np.quantile(g, [1 / 3, 2 / 3]), kind=s["kind"][:n])


def table(res, q):
    G = {"all": q["drift"] >= 0, "0-1": q["drift"] < 1, "1-4": (q["drift"] >= 1) & (q["drift"] < 4), ">4": q["drift"] >= 4}
    G.update({k: np.digitize(q["signal"], q["cuts"]) == i for i, k in enumerate(("weak", "middle", "strong"))}); G.update({k: q["kind"] == i for i, k in enumerate(KINDS)})
    G = {k: v for k, v in G.items() if v.any()}; w = max(map(len, res))
    print("phase rmse (rad), pooled".ljust(w), *(f"{k:>7s}" for k in G), "| median | grad   | value med  <0.03 (objects)\n" + "scenes".ljust(w), *(f"{v.sum():7d}" for v in G.values()))
    ob = q["kind"] != 4
    for k, v in res.items():
        print(k.ljust(w), *(f"{v[m, 0].mean()**.5:7.4f}" for m in G.values()), f"| {np.median(v[:, 0])**.5:.4f} | {v[:, 1].mean()**.5:.4f} | {np.median(v[ob, 2]):.4f} {(v[ob, 2] < .03).mean():.3f}", flush=True)


REAL = [(543, 545), (480, 560), (560, 480), (640, 448), (620, 620), (520, 600), (440, 620), (980, 800), (860, 960), (1060, 640), (130, 30), (60, 180),      # particle, film edges
        (300, 700), (250, 928), (780, 380), (400, 300), (1120, 736), (1050, 862), (927, 1023), (900, 100)]                                                 # film, vacuum


def register(z, ref, reach=3.0):
    """Both waves show the same place up to a small shift and a constant phase: shift z to fit ref (same freedom for every method). Interior only."""
    from trustnet import classical as C
    F = torch.fft.fft2(z / z.abs()); u = ref.angle(); best = None; at = torch.zeros(1, 1, 2)
    for step in (1.0, 0.25, 0.1):
        g = torch.arange(-3, 3.1) * step * (reach / 3 if step == 1 else 1); D = torch.cartesian_prod(g, g)[:, None] + at
        Z = torch.fft.ifft2(F * C.phases(D, 128, "cpu")[:, 0]); e = errors(Z, u[None].expand(len(Z), -1, -1))[:, 0]; at = D[e.argmin()][None]; best = Z[e.argmin()]
    return best


def real_job(crop):
    """4 or 8 odd frames by each method, scored against the 15 even frames (independent noise, 4-8 times the dose)."""
    from trustnet import classical as C, real_data
    torch.set_num_threads(1); free = dict(drift="smooth", path=dict(reach=20)); out, keep = {}, {}
    full, side, _ = real_data.magnetite(range(0, 30, 2), crop)
    refs = {"judge: wide filter (1/2 rule)": C.reconstruct(full, side, filter="half", **free)["wave"][0], "judge: best classical": C.reconstruct(full, side, **free)["wave"][0]}
    for n in (4, 8):
        st, side, _ = real_data.magnetite(range(1, 2 * n, 2), crop)
        for k, kw in {"starter filter (old standard)": C.STARTER, "fixed 1/3 rule": dict(filter="third", reference="wave", weights=False, drift=None), "expert": C.EXPERT, "best classical without drift": dict(drift=None), "best classical": free}.items():
            z = C.reconstruct(st, side, **kw)["wave"][0]
            for j, ref in refs.items():
                m = register(z, ref); out[n, k, j] = errors(m[None], ref.angle()[None])[0, :2].numpy(); keep[n, k, j] = m.numpy()
    return out, keep, {j: r.numpy() for j, r in refs.items()}


def real():
    with get_context("spawn").Pool(5) as p: R = p.map(real_job, REAL, chunksize=1)
    import pickle; pickle.dump(R, open(DIR / "real.pkl", "wb")); print(f"{len(REAL)} places on magnetite; rmse of phase (rad) | gradient (rad/px) against the other frames; better than starter in")
    for k in R[0][0]:
        v = np.stack([r[0][k] for r in R]); s = np.stack([r[0][k[0], "starter filter (old standard)", k[2]] for r in R])
        print(f"{k[0]} frames, {k[2]:30s} {k[1]:32s} {v[:, 0].mean()**.5:.4f} | {v[:, 1].mean()**.5:.4f} | {(v[:, 0] < s[:, 0]).sum()}/{len(R)}")


if __name__ == "__main__":
    if sys.argv[1] == "make": make(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1024)
    if sys.argv[1] == "known": torch.set_num_threads(6); known()
    if sys.argv[1] == "run":                                           # run tune|score N
        for pairs in (16, 4):
            t0 = time.time(); r = evaluate(sys.argv[2], int(sys.argv[3]), pairs); np.savez(DIR / f"result_{sys.argv[2]}_{pairs}.npz", **r); print(f"\n{pairs} pairs, {time.time()-t0:.0f} s"); table(r, settings(sys.argv[2], int(sys.argv[3]), pairs))
    if sys.argv[1] == "final": final(int(sys.argv[2]) if len(sys.argv) > 2 else 1024)      # tuning scenes for the error bar, then the one final score
    if sys.argv[1] == "real": real()
