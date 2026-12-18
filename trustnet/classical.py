"""Classical ("expert") reconstruction of an off-axis hologram series. No network, no truth. CPU or GPU tensors.

    from trustnet import classical
    r = classical.reconstruct(images, side)            # images (b, 2n, 128, 128), object images first; side (b, 2) rough stripe direction (row, column)
    r["phase"], r["value"], r["half_width"], r["prob"] # unwrapped phase map (b, 128, 128), scored value (b), half of its 95 % interval (b), P(value within 0.03 rad) (b)

Variants: classical.reconstruct(images, side, **classical.EXPERT) and **classical.BEST (default). Sources and results: BASELINE-NOTES.md.

Model: object image i, carrier removed = c_i * wave(x - shift_i) * exp(i reference phase) + white noise. c_i (complex) = stripe position and contrast.
1 carrier and noise level  2 smooth reference phase  3 c_i  4 shifts  5 weighted sum at the position of image 0  6 filter  7 unwrapping, value, error bar"""
import math
import torch
from trustnet import gpu

S, TAU = gpu.SIZE, 2 * math.pi
PAD = 160                                                            # room for shifted images; nothing wraps around
cabs2 = lambda z: z.real**2 + z.imag**2
unit = lambda z: z / z.abs().clamp_min(1e-12)
herm = lambda z: 0.5 * (z + z.mH)


def grid(n, dev):
    f = torch.fft.fftfreq(n, device=dev)
    return f[:, None], f[None], torch.hypot(f[:, None], f[None]) * S  # row and column frequency (cycles/px), radius in bins of a 128 px image


def taper(q, dev, size=S, order=0):
    """Filters, radius in bins. q (b,) -> (b, size, size). order 0: full to q/2, cosine to zero at q (starter). order < 0: 5 % soft edge (HoloSpy).
    order > 0: Butterworth of that order, half amplitude... 1/sqrt(2) at q."""
    d = grid(size, dev)[2][None]; q = q[:, None, None]
    if order > 0: return (1 + (d / q)**(2 * order))**-0.5
    lo = q * (0.5 if order == 0 else 0.95)
    return torch.where(d <= lo, 1.0, torch.where(d < q, 0.5 * (1 + torch.cos(math.pi * (d - lo) / (q - lo))), 0.0))


def carrier_removed(st, side):
    """-> waves (b, 2n, S, S) relative to the mean count (noise stays white), carrier (b, 2), noise variance per pixel (b, 2n)."""
    b, dev = len(st), st.device; st = st.float(); fy, fx, _ = grid(S, dev); fy, fx = fy * S, fx * S
    F = torch.fft.fft2(st / st.mean((2, 3), keepdim=True) - 1); k = gpu.find_spot(F, side)
    wrap = lambda z: torch.remainder(z + S / 2, S) - S / 2
    dist = lambda s: torch.hypot(wrap(fy - s * k[:, 0, None, None]), wrap(fx - s * k[:, 1, None, None]))
    d0, dp, dm = dist(0), dist(1), dist(-1)
    # noise: same distance from the centre as the side spot, but away from both spots
    ring = (d0 - k.norm(dim=1)[:, None, None]).abs() < 4
    quiet = (ring & (dp > 14) & (dm > 14)).float()[:, None]
    noise = (cabs2(F) * quiet).sum((2, 3)) / quiet.sum((2, 3)) / S**2
    plus = ((dp < d0) & (dp < dm)).float()
    u = torch.arange(S, device=dev) / S
    car = torch.polar(torch.ones(b, S, S, device=dev), -TAU * (k[:, 0, None, None] * u[:, None] + k[:, 1, None, None] * u))
    return torch.fft.ifft2(F * plus[:, None]) * car[:, None], k, noise


def factors(o, noise=None, weights=True, rounds=0):
    """o (b, n, pixels or coefficients) -> c (b, n): least-squares factors of one common picture in all images (leading eigenvector of the overlaps).
    weights=False: all lengths equal, only the phases are used. noise: variance of one c_i. Scale: |picture|^2 sums to the number of entries."""
    G = herm(o @ o.mH)
    lam, v = torch.linalg.eigh(G)
    c = v[..., -1] * (lam[..., -1:].clamp_min(1e-12) / o.shape[-1]).sqrt()
    if not weights: return unit(c) * c.abs().mean(1, keepdim=True)
    if noise is None: return c
    a, m = c.abs(), c.abs().mean(1, keepdim=True)                     # lengths differ partly by noise: pull them to their mean accordingly
    return unit(c) * (m + (a - m) * (1 - noise.mean(1, keepdim=True) / 2 / (a - m).square().mean(1, keepdim=True).clamp_min(1e-20)).clamp_min(0))


# ---------------------------------------------------------------- reference
_P = {}


def polynomials(dev, degree):
    """Smooth functions on the image: orthonormal polynomials, sorted by total degree. -> (m, S*S), degree of each."""
    if (str(dev), degree) not in _P:
        x = torch.linspace(-1, 1, S, dtype=torch.float64); L = [torch.ones_like(x), x]
        for j in range(1, degree): L.append(((2 * j + 1) * x * L[j] - j * L[j - 1]) / (j + 1))
        idx = sorted(((i + j, i, j) for i in range(degree + 1) for j in range(degree + 1 - i)))
        M = torch.stack([(L[i][:, None] * L[j][None]).flatten() for _, i, j in idx]); Q = torch.linalg.qr(M.T)[0].T
        _P[str(dev), degree] = Q.float().to(dev), torch.tensor([t[0] for t in idx], device=dev)
    return _P[str(dev), degree]


def smooth_reference(r, noise, degree=10, starts=(3.0, 5.0, 8.0)):
    """Phase of the averaged reference as a smooth surface: polynomials, each degree shrunk by how far it stands above the noise.
    Several first guesses (filter radii); the one that explains the reference best is kept. -> (b, S, S), variance of the fitted coefficients (b, m)"""
    b, dev = len(r), r.device; P, deg = polynomials(dev, degree); F = torch.fft.fft2(r); best = None
    for q in starts:
        H = taper(torch.full((b,), q, device=dev), dev); low = torch.fft.ifft2(F * H[:, None]); c = factors(low.flatten(2)); C = cabs2(c).sum(1)
        m = torch.einsum("bn,bnyx->byx", c.conj(), r).flatten(1) / C[:, None]; first = torch.einsum("bn,bnyx->byx", c.conj(), low)      # wide and filtered average
        co = gpu.unwrap2(first.angle()).flatten(1) @ P.T; length = m.abs().square().mean(1)
        for top in (2, 4, 6, degree, degree, degree):                                            # few terms first, all terms at the end
            co = co * (deg <= max(top, 2)); z = m * torch.polar(torch.ones_like(m.real), -(co @ P)); a = z.mean(1); z = z * unit(a).conj()[:, None]; a = a.abs().clamp_min(1e-6)
            co = co + (z.imag / a[:, None]) @ P.T * (deg <= top); v = (noise.mean(1) / C / 2 / a**2)[:, None]         # phase noise per pixel = per coefficient
            out = co.clone(); keep = torch.ones_like(co)
            for t in range(2, degree + 1):
                j = deg == t; g = (1 - v / co[:, j].square().mean(1, keepdim=True).clamp_min(1e-20)).clamp_min(0); keep[:, j] = g.expand(-1, int(j.sum()))
            co = out * keep
        score = (m * torch.polar(torch.ones_like(m.real), -(co @ P))).mean(1).abs() * C.sqrt()    # signal explained by the surface, in common units
        new = dict(co=co, score=score, var=v * keep)
        best = new if best is None else {k: torch.where((score > best["score"]).reshape(-1, *[1] * (x.dim() - 1)), x, best[k]) for k, x in new.items()}
    return (best["co"] @ P).reshape(b, S, S), best["var"]


# ---------------------------------------------------------------- spectrum and filter
def window(dev):
    x = (torch.arange(S, device=dev) + 0.5) / S; w = torch.sin(math.pi * x)
    return w[:, None] * w[None]


def spectrum(w, noise):
    """Smooth radial model of the signal power from the (noisy) wave w (b, S, S): power A / (q^2 + q0^2)^(p/2) per coefficient (unitary transform), 
    with the noise power `noise` (b,) known. The filter is averaged over all such models, weighted by their likelihood. -> function radius -> power (b, ...)"""
    dev = w.device; W = window(dev); mean = (w * W).sum((1, 2), keepdim=True) / W.sum()
    P = cabs2(torch.fft.fft2((w - mean) * W, norm="ortho")) / W.square().mean(); d = grid(S, dev)[2]
    ring = d.round().long().clamp_max(S); R = 18                                                    # rings 1..R
    N = torch.zeros(S + 1, device=dev).index_add_(0, ring.flatten(), torch.ones(S * S, device=dev))[1:R + 1]
    Pr = torch.zeros(len(w), S + 1, device=dev).index_add_(1, ring.flatten(), P.flatten(1))[:, 1:R + 1] / N
    q = torch.arange(1, R + 1, device=dev).float(); N = N.clone(); N[0] = N[0] / 2                  # the window smears the innermost ring
    p, q0, A = torch.meshgrid(torch.arange(1.5, 6.1, 0.5, device=dev), torch.tensor([0.5, 2., 4., 8.], device=dev), torch.linspace(-9, 12, 64, device=dev), indexing="ij")
    p, q0, A = p.flatten(), q0.flatten(), A.flatten()
    form = lambda r: ((q0[:, None]**2 + 4) / (q0[:, None]**2 + r**2))**(p[:, None] / 2) * A.exp()[:, None]      # power / noise; A = its logarithm at radius 2
    m = 1 + form(q); fine = torch.arange(0, 92, 0.25, device=dev); keep = form(fine); keep = keep / (1 + keep)
    L = -(N * m.log()).sum(1) - (Pr * N / noise[:, None]) @ (1 / m).T
    H = (torch.softmax(L, 1) @ keep).clamp_max(1 - 1e-6)

    def power(r):
        x = (r * 4).clamp_max(len(fine) - 1.001); lo = x.floor().long(); h = H[:, lo] * (1 - (x - lo)) + H[:, lo + 1] * (x - lo)
        return h / (1 - h) * noise.reshape(-1, *[1] * r.dim())
    return power


# ---------------------------------------------------------------- combination
def phases(shift, size, dev):
    """Fourier factors that move image i by -shift_i, back to the position of image 0."""
    fy, fx, _ = grid(size, dev)
    return torch.polar(torch.ones(*shift.shape[:2], size, size, device=dev), TAU * (shift[..., 0, None, None] * fy + shift[..., 1, None, None] * fx))


def combine(o, c, shift=None):
    """Weighted least squares: sum of conj(c_i) * image i, moved back, and the summed weight |c_i|^2 per pixel (no data = no weight). Spectra on the padded grid."""
    b, n, dev = *o.shape[:2], o.device; s = (PAD, PAD); one = torch.ones(S, S, device=dev)
    if shift is None: return torch.fft.fft2(torch.einsum("bn,bnyx->byx", c.conj(), o), s=s), torch.fft.fft2(one, s=s)[None] * cabs2(c).sum(1)[:, None, None]
    T = phases(shift, PAD, dev)
    return (torch.einsum("bn,bnyx,bnyx->byx", c.conj(), torch.fft.fft2(o, s=s), T), torch.einsum("bn,bnyx->byx", cabs2(c).to(T.dtype), T) * torch.fft.fft2(one, s=s))


def filtered(A, M, H):
    """Filtered sum / filtered weight, cut to the image. H (b, PAD, PAD)"""
    num, den = torch.fft.ifft2(A * H)[:, :S, :S], torch.fft.ifft2(M * H)[:, :S, :S].real
    return num / den.clamp_min(1e-3 * den.amax((1, 2), keepdim=True))


# ---------------------------------------------------------------- drift
def paths(n, kind, dev, speed=0.3, bend=0.02, jitter=0.0):
    """Shapes of the path over the images, as bases (n, m); shift = base @ theta with theta of order 1. px per image.
    decay: the simulator's law, one direction, constant or slowing speed (4 candidates). smooth: for real data, any smooth path of both coordinates
    (speed changes like a random walk, `bend` px per image^1.5), plus optional independent steps `jitter`."""
    t = torch.arange(n, device=dev, dtype=torch.float32)
    if kind == "decay":
        u = 1.2 * t                                                                               # seconds
        return [speed * t[:, None]] + [(speed * k * (1 - torch.exp(-u / k)) / 1.2)[:, None] for k in (150., 60., 20.)]
    lo, hi = torch.minimum(t[:, None], t[None]), torch.maximum(t[:, None], t[None])
    K = speed**2 * t[:, None] * t[None] + bend**2 * lo**2 * (3 * hi - lo) / 6 + jitter**2 * lo
    lam, v = torch.linalg.eigh(K.double()); m = min(n - 1, 4 if jitter == 0 else n - 1)
    return [(v[:, -m:] * lam[-m:].clamp_min(0).sqrt()).float()]


def estimate_shift(o, c, noise, power, kind="decay", band=10, reach=14, gain=0.0, **path):
    """Shift of every image (b, n, 2) in px, image 0 at zero, from the images alone: most likely path under the signal spectrum `power`, zero unless
    the likelihood rises by more than `gain` (tuning: 0, 1 and 3 equally good). noise (b,) per pixel, c (b, n)."""
    b, n, dev = *o.shape[:2], o.device
    x = ((torch.arange(S, device=dev) + 0.5) / 20).clamp(0, 1); e = torch.sin(math.pi / 2 * torch.minimum(x, x.flip(0)))**2; W = e[:, None] * e[None]
    mean = (o * W).sum((2, 3)) / W.sum(); w2 = W.square().mean()
    F = torch.fft.fft2((o - mean[:, :, None, None]) * W, norm="ortho") / w2.sqrt()
    fy, fx, d = grid(S, dev); i, j = torch.nonzero((d <= band) & (d > 0), as_tuple=True)
    q = torch.stack([fy[i, 0], fx[0, j]]); a = torch.cat([F[:, :, i, j], mean[:, :, None] * S], 2); q = torch.cat([q, torch.zeros(2, 1, device=dev)], 1)      # last entry: the mean
    P = power(d[i, j]); P = torch.cat([P, torch.full((b, 1), 1e4, device=dev)], 1); Cw = cabs2(c).sum(1, keepdim=True); nv = noise[:, None]
    K = P / (nv * (P * Cw + nv)) * (w2**2 / W.square().square().mean())                          # last factor: the window leaves fewer independent numbers
    K[:, -1] /= w2**2 / W.square().square().mean()

    def refresh(a_, c_, K_):                                                                      # two power steps: stripe factors that fit the aligned images
        for _ in range(2):
            t = (c_.conj()[..., None] * a_).sum(-2); h = (a_ * (K_ * t.conj())[..., None, :]).sum(-1)
            c_ = h * (cabs2(c_).sum(-1, keepdim=True) / cabs2(h).sum(-1, keepdim=True).clamp_min(1e-30)).sqrt()
        return c_
    turn = lambda s: torch.polar(torch.ones((), device=dev), TAU * (s @ q))
    like = lambda s, c_: (K * cabs2((c_.conj()[..., None] * a * turn(s)).sum(1))).sum(1)
    # 1 straight paths on a grid of end points
    g = torch.arange(-reach, reach + 0.1, 2.0, device=dev); D = torch.cartesian_prod(g, g); D = D[D.norm(dim=1) <= reach + 0.5]; line = torch.arange(n, device=dev) / (n - 1)
    T = torch.polar(torch.ones((), device=dev), TAU * (line[None, :, None] * (D @ q)[:, None])); start = []
    for k in range(b):
        x = a[k][None] * T; h = refresh(x, c[k][None].expand(len(D), -1), K[k][None]); L = (K[k] * cabs2((h.conj()[..., None] * x).sum(1))).sum(1)
        start.append(D[L.argmax()])
    start = torch.stack(start)
    # 2 refine with each path shape, damped Newton steps on log likelihood - |theta|^2 / 2
    best = None
    for Bt in paths(n, kind, dev, **path):
        m = Bt.shape[1]; th = torch.linalg.pinv(Bt) @ (line[:, None] * start[:, None]); cc = refresh(a * turn(Bt @ th), c, K)
        post = lambda th_, c_: like(Bt @ th_, c_) - th_.square().sum((1, 2)) / 2
        for _ in range(8):
            x = cc.conj()[..., None] * a * turn(Bt @ th); t = x.sum(1); J = 1j * TAU * x[:, :, None] * q                                # (b, n, 2, Q)
            Jb = torch.einsum("bnkq,nm->bmkq", J, Bt.to(J.dtype)).flatten(1, 2)
            grad = 2 * (K[:, None] * (t.conj()[:, None] * Jb).real).sum(2) - th.flatten(1)
            Hs = 2 * (torch.einsum("biq,bjq->bij", Jb.conj() * K[:, None], Jb)).real
            cur = -2 * TAU**2 * torch.einsum("bq,bnq,kq,lq->bnkl", (K * t.conj()), x, q.to(x.dtype), q.to(x.dtype)).real
            Hs = Hs + torch.einsum("bnkl,nm,np->bmkpl", cur, Bt, Bt).reshape(b, 2 * m, 2 * m)
            lam, v = torch.linalg.eigh(torch.eye(2 * m, device=dev) - Hs); lam = lam.abs().clamp_min(1.0)
            step = (v @ ((v.mT @ grad[..., None]) / lam[..., None])).reshape(b, m, 2); now = post(th, cc); ok = torch.zeros(b, dtype=torch.bool, device=dev)
            for size in (1.0, 0.3, 0.1):
                new = torch.where(ok[:, None, None], th, th + size * step); good = ~ok & (post(new, cc) > now); th = torch.where(good[:, None, None], new, th); ok |= good
            cc = refresh(a * turn(Bt @ th), cc, K)
        new = dict(s=Bt @ th, L=post(th, cc))
        best = new if best is None else {k: torch.where((new["L"] > best["L"]).reshape(-1, *[1] * (x.dim() - 1)), x, best[k]) for k, x in new.items()}
    zero = like(torch.zeros(b, n, 2, device=dev), refresh(a, c, K)); s = best["s"] - best["s"][:, :1]
    return torch.where((best["L"] - zero > gain)[:, None, None], s, torch.zeros_like(s)), best["L"] - zero


def correlate_shift(o, c, radius, rounds=3):
    """What current tools do (LiberTEM-holo, holoaverage): cross-correlate every filtered object wave with the running average, peak to a fraction of a
    pixel. A careful user rejects nonsense: kept only if the shifts follow a straight path within 1 px rms, else no shift."""
    b, n, dev = *o.shape[:2], o.device; H = taper(radius, dev, order=8)[:, None]; w = window(dev); O = torch.fft.fft2(o) * H; s = torch.zeros(b, n, 2, device=dev)
    bi = torch.arange(b, device=dev)[:, None].expand(b, n); ni = torch.arange(n, device=dev)[None].expand(b, n); t = torch.arange(n, device=dev).float(); t = t - t.mean()
    for _ in range(rounds):
        a = torch.fft.ifft2(O * phases(s, S, dev)); a = a * unit(c).conj()[..., None, None]; m = a.mean(1, keepdim=True); ref = m if _ else a[:, :1]
        f = lambda z: torch.fft.fft2((z - (z * w).sum((2, 3), keepdim=True) / w.sum()) * w)
        X = torch.fft.ifft2(f(torch.fft.ifft2(O) * unit(c).conj()[..., None, None]) * f(ref).conj()).abs(); top = X.flatten(2).argmax(2); y, x = top // S, top % S
        v = lambda dy, dx: X[bi, ni, (y + dy) % S, (x + dx) % S]
        fine = lambda l, m_, r: 0.5 * (l - r) / (l - 2 * m_ + r).clamp_max(-1e-12)
        p = torch.stack([y + fine(v(-1, 0), v(0, 0), v(1, 0)), x + fine(v(0, -1), v(0, 0), v(0, 1))], 2); p = torch.remainder(p + S / 2, S) - S / 2
        s = p - p[:, :1]
    fit = s.mean(1, keepdim=True) + t[None, :, None] * ((s * t[None, :, None]).sum(1, keepdim=True) / t.square().sum()); ok = (s - fit).square().sum(2).mean(1).sqrt() < 1
    return s * ok[:, None, None]


# ---------------------------------------------------------------- the whole workflow
STARTER = dict(filter="starter", reference="wave", weights=False, drift=None, unwrapping="simple")
EXPERT = dict(filter="third", reference="wave", weights=False, drift="correlate")
BEST = dict(filter="adaptive", reference="smooth", weights=True, drift="smooth")


def reconstruct(stack, side, filter="adaptive", reference="smooth", weights=True, drift="smooth", shift=None, power=None, ref_phase=None, c=None, noise_factor=1.0, limit=0.6, rounds=2, gain=0.0, unwrapping="robust", path={}):
    """See the head of the file. filter: starter | half | third | (fraction of the carrier, Butterworth) | adaptive. reference: wave | smooth. drift: None | correlate | decay | smooth.
    shift, power (function radius -> (b, ...)), ref_phase, c: use these instead of estimates (oracle)."""
    b, n, dev = len(stack), stack.shape[1] // 2, stack.device
    o, k, nv = carrier_removed(stack, side); r, o = o[:, n:], o[:, :n]; nr, no = nv[:, n:], nv[:, :n].mean(1); kr = k.norm(dim=1)
    d = grid(PAD, dev)[2][None]; inside = (d <= limit * kr[:, None, None]).float()
    if filter == "adaptive": q = torch.full((b,), 8.0, device=dev); order = 0
    elif filter == "starter": q, order = torch.full((b,), 8.0, device=dev), 0
    elif filter in ("half", "third"): q, order = kr * dict(half=1 / 2, third=1 / 3)[filter], 8
    else: q, order = kr * filter, 8
    low = lambda z: torch.fft.ifft2(torch.fft.fft2(z) * taper(q, dev, S, order)[:, None]).flatten(2)
    rv = None
    if ref_phase is not None: phi = ref_phase
    elif reference == "smooth": phi, rv = smooth_reference(r, nr)
    else: cr = factors(low(r), weights=weights); phi = torch.einsum("bn,bnp->bp", cr.conj(), low(r)).reshape(b, S, S).angle()
    o = o * torch.polar(torch.ones_like(phi), -phi)[:, None]
    given = c; s = shift
    def stripes(s_):
        if given is not None: return given
        z = o if s_ is None else torch.fft.ifft2(torch.fft.fft2(o) * phases(s_, S, dev))
        return factors(low(z), no[:, None] / S**2, weights)
    c = stripes(s)
    def make(c_, s_):
        A, M = combine(o, c_, s_); v = noise_factor * no / cabs2(c_).sum(1)
        if filter != "adaptive": return filtered(A, M, taper(q, dev, PAD, order)), v, None, None
        f = power if power is not None else spectrum(filtered(A, M, inside), v)
        P = f(d[0]); H = P / (P + v[:, None, None]) * inside; H[:, 0, 0] = 1
        return filtered(A, M, H), v, f, P
    w, v, f, P = make(c, s); info = None
    if s is None and drift and n > 1:
        if drift == "correlate": s = correlate_shift(o, c, q); c = stripes(s); w, v, f, P = make(c, s)
        else:
            if f is None: f = spectrum(filtered(*combine(o, c), inside), v)
            for _ in range(rounds):
                s, info = estimate_shift(o, c, no, f, drift, gain=gain, **path); c = stripes(s); w, v, f_, P = make(c, s); f = f_ or f
    phase = unwrap(w) if unwrapping == "robust" else gpu.unwrap2(w.angle()); out = dict(phase=phase, value=gpu.measurement(phase), wave=w, shift=s, factors=c, ref_phase=phi, gain=info, carrier=k, noise=v)
    if P is not None:                                                 # calibrated on 1,024 tuning scenes: errors follow a t distribution with 3 degrees of freedom
        raw = error_bar(w, P, v, rv, inside); sg = torch.hypot(0.95 * raw, torch.full_like(raw, 0.005)); x = 0.03 / sg / math.sqrt(3)
        out.update(sigma_raw=raw, sigma=sg, half_width=3.182 * sg, prob=2 / math.pi * (x / (1 + x**2) + torch.atan(x)))
    return out


def unwrap(w, rounds=30):
    """Weighted least-squares unwrapping (Ghiglia & Romero 1994), then every pixel moved by whole turns to the surface. Little weight where the wave is
    weak or the phase steep, so that errors there do not spread over the image."""
    p, dev = w.angle(), w.device; turn = lambda x: torch.remainder(x + math.pi, TAU) - math.pi
    gy, gx = turn(torch.diff(p, dim=1)), turn(torch.diff(p, dim=2)); pad = torch.nn.functional.pad
    wt = cabs2(w) / (1 + 4 * (pad(gy, (0, 0, 0, 1))**2 + pad(gx, (0, 1))**2)); wy, wx = torch.minimum(wt[:, 1:], wt[:, :-1]), torch.minimum(wt[:, :, 1:], wt[:, :, :-1])
    def div(y, x): return pad(y, (0, 0, 0, 1)) - pad(y, (0, 0, 1, 0)) + pad(x, (0, 1)) - pad(x, (1, 0))
    e = 2 * torch.cos(TAU * torch.fft.fftfreq(2 * S, device=dev)); e = e[:, None] + e[None] - 4; e[0, 0] = 1
    def solve(r):                                                     # unweighted solution (mirrored Fourier transform)
        F = torch.fft.fft2(torch.cat([torch.cat([r, r.flip(1)], 1), torch.cat([r.flip(2), r.flip((1, 2))], 1)], 2)) / e; F[:, 0, 0] = 0
        return torch.fft.ifft2(F).real[:, :S, :S]
    dot = lambda a, b_: (a * b_).sum((1, 2), keepdim=True)
    r = div(wy * gy, wx * gx); u = torch.zeros_like(p); z = solve(r); step = z; rz = dot(r, z)
    for _ in range(rounds):
        q = div(wy * torch.diff(step, dim=1), wx * torch.diff(step, dim=2)); t = rz / dot(step, q).clamp_max(-1e-20)
        u, r = u + t * step, r - t * q; z = solve(r); new = dot(r, z); step = z + new / rz.clamp_max(-1e-20) * step; rz = new
    u = u + torch.polar(wt, p - u).sum((1, 2), keepdim=True).angle()
    return p + TAU * torch.round((u - p) / TAU)


def boxes(dev):
    """Weights of the scored value: right box minus left box."""
    B = torch.zeros(S, S, device=dev); y = slice(S // 3, 2 * S // 3); B[y, 5 * S // 8:7 * S // 8] = 1; B[y, S // 8:3 * S // 8] = -1
    return B / B.clamp_min(0).sum()


def error_bar(w, P, v, rv, inside):
    """Standard error of the scored value: what noise and filter leave uncertain (posterior spectrum P v / (P + v)), plus the reference surface."""
    dev = w.device; B = boxes(dev); g = B * w.conj() / cabs2(w).clamp_min(0.1 * cabs2(w).mean((1, 2), keepdim=True))
    left = torch.where(inside > 0, P * v[:, None, None] / (P + v[:, None, None]), P); left[:, 0, 0] = v
    G = cabs2(torch.fft.fft2(g, s=(PAD, PAD))) / PAD**2
    var = (G * left).sum((1, 2)) / 2
    if rv is not None: pol = polynomials(dev, 10)[0]; var = var + (rv * (pol @ B.flatten()).square()).sum(1)
    return var.sqrt()
