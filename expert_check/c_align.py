"""Part C: the raw peak positions behind correlate_shift, before its rule "straight within 1 px, else no shift". c_align.py PAIRS N WORKERS"""
import sys; sys.path.insert(0, "expert_check"); sys.path.insert(0, ".")
from c_lib import *


def peaks(o, c, radius, rounds=3, others=False, reach=None):
    """Copy of classical.correlate_shift without its rule. others=True: every image is compared with the mean of the OTHER images (its own noise cannot
    pull the peak to its present place). reach: peaks are searched only within this many px of zero shift. -> peak positions p (b, n, 2)"""
    b, n = o.shape[:2]; H = C.taper(radius, "cpu", order=8)[:, None]; w = C.window("cpu"); O = torch.fft.fft2(o) * H; s = torch.zeros(b, n, 2); u = C.unit(c).conj()[..., None, None]
    bi = torch.arange(b)[:, None].expand(b, n); ni = torch.arange(n)[None].expand(b, n); f = lambda z: torch.fft.fft2((z - (z * w).sum((2, 3), keepdim=True) / w.sum()) * w); fo = f(torch.fft.ifft2(O) * u)
    g = torch.fft.fftfreq(S) * S; far = torch.hypot(g[:, None], g[None]) > (reach or 1e9)
    for k in range(rounds):
        a = torch.fft.ifft2(O * C.phases(s, S, "cpu")) * u; m = a.mean(1, keepdim=True); ref = m if k else a[:, :1]
        if k and others and n > 1: ref = (m * n - a) / (n - 1)
        X = torch.fft.ifft2(fo * f(ref).conj()).abs(); top = X.masked_fill(far, 0).flatten(2).argmax(2); y, x = top // S, top % S
        v = lambda dy, dx: X[bi, ni, (y + dy) % S, (x + dx) % S]; fine = lambda l, m_, r: (0.5 * (l - r) / (l - 2 * m_ + r).clamp_max(-1e-12)).clamp(-1, 1)
        p = torch.stack([y + fine(v(-1, 0), v(0, 0), v(1, 0)), x + fine(v(0, -1), v(0, 0), v(0, 1))], 2); p = torch.remainder(p + S / 2, S) - S / 2; s = p - p[:, :1]
    return p


def straight(p):
    """least-squares straight path -> fitted positions, rms distance of the peaks from it"""
    t = torch.arange(p.shape[1]).float(); t = (t - t.mean())[None, :, None]; fit = p.mean(1, keepdim=True) + t * ((p * t).sum(1, keepdim=True) / t.square().sum())
    return fit, (p - fit).square().sum(2).mean(1).sqrt()


def job(a):
    i, pairs = a; torch.set_num_threads(1); st, c, t = K.load("tune", slice(i, i + BS), pairs); P = prep(st, c["nominal"]); del st; q = P["kr"] / 3
    o, c0, _ = aligned(P, "wave", "third", False, "third", None, "third"); s = C.correlate_shift(o, c0, q)
    out = dict(kept=s.numpy(), true=c["shift"][:, :pairs].numpy(), plain=peaks(o, c0, q).numpy(), others=peaks(o, c0, q, others=True).numpy(), near=peaks(o, c0, q, others=True, reach=16).numpy())
    return i, out


if __name__ == "__main__":
    pairs, n, w = map(int, sys.argv[1:4]); r = join(batches(job, n, w, f"align{pairs}_{BS}", pairs)); np.savez(f"{OUT}c_align_{pairs}.npz", **r); print("ALIGN_DONE")
