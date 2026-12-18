"""Part C.3-C.5: fixed radii, EXPERT2 (aperture read from the spectrum), Linck's filter, free position. c_expert2.py PAIRS N WORKERS
EXPERT2 rule (from A-literature.md, fixed before the first run, main case t = 2): average the aligned object images, power of that average on rings around the
side band; radius = first ring where it is below t x the noise floor, two rings in a row; none found: 1/3; clipped to [0.1, 1/3] of the carrier. Butterworth order 8."""
import sys; sys.path.insert(0, "expert_check"); sys.path.insert(0, ".")
from c_align import *
TS = (1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0)
FR = (0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30, 1 / 3, 0.375, 0.42, 0.5)
LIMIT, REACH = 2.0, None                                                  # alignment c, chosen on scenes 0-511 by position error (c_align_table.py), see C-tests.md


def rings(w, size=S):
    """power per spectrum coefficient of a wave on rings 0, 1, 2 ... px around the side band (soft window against the image edges, mean removed)"""
    W = C.window("cpu"); m = (w * W).sum((1, 2), keepdim=True) / W.sum(); p = C.cabs2(torch.fft.fft2((w - m) * W, norm="ortho")) / W.square().mean()
    r = C.grid(S, "cpu")[2].round().long().clamp_max(40); z = torch.zeros(len(w), 41).index_add_(1, r.flatten(), p.flatten(1)); return z / torch.bincount(r.flatten(), minlength=41)


def radius(power, floor, kr, t, cap=1 / 3):
    """first ring with power < t * floor, two in a row; none found or beyond the cap: the cap"""
    below = power[:, 1:] < t * floor[:, None]; below = below[:, :-1] & below[:, 1:]; first = torch.where(below.any(1), below.float().argmax(1) + 1, 999).float()
    return torch.minimum(torch.maximum(first, 0.1 * kr), cap * kr)


def rule_c(P, o, c, q, dropped=LIMIT, reach=REACH):
    """alignment c: EXPERT's correlation peaks; single shifts if they follow a straight line within 1 px, the line if they scatter more, nothing if they scatter
    by more than `dropped` px; the zero is the fitted position of image 0"""
    p = peaks(o, c, q, reach=reach); f, d = straight(p); z = f[:, :1]
    return torch.where((d < 1)[:, None, None], p - z, f - z) * (d < dropped)[:, None, None]


def rule_c_literal(P, o, c, q): return rule_c(P, o, c, q, 1e9, None)
def rule_zero(P, o, c, q):
    """only the zero: as EXPERT, but shifts refer to the fitted position of image 0"""
    p = peaks(o, c, q); f, d = straight(p); return (p - f[:, :1]) * (d < 1)[:, None, None]


def prepare(st, c, t, pairs):
    P = prep(st, c["nominal"]); P["true_ref"] = K.truth_help(c, t, P["k"], torch.ones_like(t), pairs)[0]["ref_phase"]; P["true_shift"] = c["shift"][:, :pairs]
    drift_rules.update(c=rule_c, c_literal=rule_c_literal, zero=rule_zero, as_expert=lambda P, o, c, q: aligned(P, **{k: v for k, v in EXPERT.items() if k != "final"})[2], as_c=lambda P, o, c, q: aligned(P, **{**{k: v for k, v in EXPERT.items() if k != "final"}, "drift": "c"})[2])
    _, c0, s = aligned(P, **{k: v for k, v in EXPERT.items() if k != "final"}); A, M = C.combine(P["o"], c0, s); v = P["no"] / C.cabs2(c0).sum(1); P["obj_rings"] = rings(C.filtered(A, M, P["inside"])); P["obj_floor"] = v
    cr = C.factors(low(P, P["r"], "third"), weights=False); A, M = C.combine(P["r"], cr); vr = P["nr"].mean(1) / C.cabs2(cr).sum(1); P["ref_rings"] = rings(C.filtered(A, M, P["inside"])); P["ref_floor"] = vr
    for t_ in TS: P["ap"][f"obj{t_}"] = (radius(P["obj_rings"], v, P["kr"], t_), 8); P["ap"][f"ref{t_}"] = (radius(P["ref_rings"], vr, P["kr"], t_), 8)
    P["ap"]["obj2.0half"] = (radius(P["obj_rings"], v, P["kr"], 2.0, 0.5), 8)
    for f in FR: P["ap"][f"f{f:.3f}"] = (P["kr"] * f, 8)
    return P


def linck(P, both=False):
    """EXPERT, but each coefficient of the averaged wave is multiplied by max(0, 1 - floor / |coefficient|^2) inside 1/3 (Linck 2010). both: same for the reference average."""
    H3 = C.taper(P["kr"] / 3, "cpu", S, 8); f = lambda w, v: torch.fft.ifft2((lambda F: F * H3 * (1 - v[:, None, None] / C.cabs2(F).clamp_min(1e-20)).clamp_min(0))(torch.fft.fft2(w, norm="ortho")), norm="ortho")
    if both:
        z = P["r"]; cr = C.factors(low(P, z, "third"), weights=False); P["linck_ref"] = f(torch.einsum("bn,bnyx->byx", cr.conj(), z) / C.cabs2(cr).sum(1)[:, None, None], P["ref_floor"]).angle()
        keep = P["true_ref"]; P["true_ref"] = P["linck_ref"]; o = P["o"] * torch.polar(torch.ones_like(P["true_ref"]), -P["true_ref"])[:, None]; P["true_ref"] = keep
        s = P["memo_shift"]; c = C.factors(low(P, torch.fft.ifft2(torch.fft.fft2(o) * C.phases(s, S, "cpu")), "third"), weights=False)
    else: o, c, s = aligned(P, **{k: v for k, v in EXPERT.items() if k != "final"})
    A, M = C.combine(o, c, s); return f(C.filtered(A, M, P["inside"]), P["no"] / C.cabs2(c).sum(1))


def place(w, canvas):
    """Free position: the one global shift d (px) of the TRUTH (cut from the 192 px canvas, so nothing wraps around) that fits the result best. -> score at the best d, d"""
    b = len(w); z = C.unit(w); R = torch.zeros(S, S); R[K.R, K.R] = 1; big = torch.zeros(b, 192, 192, dtype=torch.complex64); big[:, 32:160, 32:160] = z * R
    X = torch.fft.ifft2(torch.fft.fft2(torch.polar(torch.ones_like(canvas), canvas)) * torch.fft.fft2(big).conj()).abs(); g = torch.fft.fftfreq(192) * 192; X = X.masked_fill(torch.hypot(g[:, None], g[None]) > 24, 0)
    i = X.flatten(1).argmax(1); d = torch.stack([g[i // 192], g[i % 192]], 1); y = torch.arange(S).float() + 32
    def cut(d_):
        gy, gx = (y[None] + d_[:, :1] + 0.5) / 96 - 1, (y[None] + d_[:, 1:] + 0.5) / 96 - 1; q = torch.stack([gx[:, None].expand(b, S, S), gy[:, :, None].expand(b, S, S)], 3)
        return torch.nn.functional.grid_sample(canvas[:, None], q, mode="bicubic", align_corners=False, padding_mode="border")[:, 0]
    zero = torch.zeros(b); f = lambda d_: K.errors(w, cut(d_), zero); best = f(d); e0 = f(0 * d); u = e0[:, 0] < best[:, 0]; best[u], d[u] = e0[u], 0.0
    for step in (2.0, 1.0, 0.5, 0.25, 0.12, 0.06):
        for _ in range(2):
            for m in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = d + step * torch.tensor(m).float(); e = f(n); u = e[:, 0] < best[:, 0]; best[u], d[u] = e[u], n[u]
    return torch.cat([best[:, :2], d], 1).numpy(), e0.numpy()


X = {**EXPERT, "drift": "as_expert"}                                      # shifts of EXPERT, whatever the mask is; only factors, masks and reference change
ARMS = {"EXPERT": EXPERT}
for f in FR: ARMS[f"fixed {f:.3f}, both masks"] = {**X, "final": f"f{f:.3f}", "refap": f"f{f:.3f}"}
for f in (0.125, 0.175, 0.25, 0.5): ARMS[f"fixed {f:.3f}, object mask only"] = {**EXPERT, "final": f"f{f:.3f}"}
for t_ in TS: ARMS[f"a rule t={t_:g}, same mask on both"] = {**X, "final": f"obj{t_}", "refap": f"obj{t_}"}
ARMS.update({
 "a rule t=2, limit 1/2": {**X, "final": "obj2.0half", "refap": "obj2.0half"},
 "a rule t=2, object mask only": {**EXPERT, "final": "obj2.0"},
 "b reference own mask only, t=2": {**X, "refap": "ref2.0"},
 "a+b, t=2": {**X, "final": "obj2.0", "refap": "ref2.0"},
 "c alignment only": {**EXPERT, "drift": "c"},
 "c literal (no search limit, never dropped)": {**EXPERT, "drift": "c_literal"},
 "c only the fitted zero": {**EXPERT, "drift": "zero"},
 "a+c, t=2": {**X, "final": "obj2.0", "refap": "obj2.0", "drift": "as_c"},
 "a+b+c, t=2": {**X, "final": "obj2.0", "refap": "ref2.0", "drift": "as_c"},
 "a+b, t=2, true shift": {**X, "final": "obj2.0", "refap": "ref2.0", "drift": "true"},
 "a+b, t=2, shifts of BEST's method": {**X, "final": "obj2.0", "refap": "ref2.0", "drift": "smooth"},
 "a, t=2, smooth reference": {**X, "final": "obj2.0", "ref": "smooth"},
 "a, t=2, true reference, true shift": {**X, "final": "obj2.0", "ref": "given", "drift": "true"},
 "EXPERT, no alignment": {**EXPERT, "drift": None},
 "EXPERT, true shift": {**EXPERT, "drift": "true"},
 "BEST": BEST, "BEST, true shift": {**BEST, "drift": "true"}})
PLACED = ("EXPERT", "EXPERT, no alignment", "EXPERT, true shift", "BEST", "BEST, true shift", "a rule t=2, same mask on both", "c alignment only")


def job(a):
    i, pairs = a; torch.set_num_threads(1); st, c, t = K.load("tune", slice(i, i + BS), pairs); P = prepare(st, c, t, pairs); del st
    canvas = torch.from_numpy(np.load("runs/compare_set/tune_canvas_phase.npy", mmap_mode="r")[i:i + BS].copy()); out = {}
    for k, kw in ARMS.items():
        w, s = run(P, **kw); out[k] = score(w, t)
        for m in [m for m in P["memo"] if m[0] == "sum"]: P["memo"].pop(m)                  # big
        if k in PLACED: out["placed " + k], e0 = place(w, canvas); out["zero " + k] = e0
        if s is not None and k in ("EXPERT", "c alignment only", "c literal (no search limit, never dropped)", "BEST"): out["shift " + k] = s.numpy()
        if k == "EXPERT": P["memo_shift"] = s if s is not None else torch.zeros(len(t), pairs, 2)
    out["Linck on the object average"] = score(linck(P), t); out["Linck on object and reference"] = score(linck(P, True), t)
    out["radius"] = torch.stack([P["kr"]] + [P["ap"][f"{w}{t_}"][0] for w in ("obj", "ref") for t_ in TS], 1).numpy(); out["rings"] = (P["obj_rings"] / P["obj_floor"][:, None]).numpy(); out["true_shift"] = P["true_shift"].numpy()
    return i, out


if __name__ == "__main__":
    pairs, n, w = map(int, sys.argv[1:4]); r = join(batches(job, n, w, f"ex2_{pairs}_{BS}", pairs)); np.savez(f"{OUT}c_expert2_{pairs}{'' if n == 1024 else f'_{n}'}.npz", **r); g, e = noise_groups(); g = g[:n]
    for k in list(ARMS) + [k for k in r if k.startswith("Linck")]: print(line(k, r[k], g, r["EXPERT"] if k != "EXPERT" else None))
    print("EX2_DONE")
