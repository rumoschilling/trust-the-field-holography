"""holosim's specimens, split in two: `params` draws the random numbers (numpy, cheap, same order as holosim.objects.make_scene), `raster` builds
the maps on the GPU for a whole batch. Reason: at 256 px the CPU generator (a 958 x 958 convolution per scene) would limit training.
check_port.py compares `raster` with make_scene on identical random numbers."""
import math
import numpy as np
import torch
from holosim.config import SCENES
from holosim.objects import B_MAGNETITE, E_HBAR, MFP_NM, V_CARBON, V_GAAS, V_MAGNETITE, c_e, place

CE = c_e(300.0)


def settings(seed, size, px_lo, px_hi):
    """Scene kind and pixel size, distributed as in holosim.sample_config (pixel size log-uniform)."""
    rng = np.random.default_rng([seed, 0])
    return str(rng.choice(SCENES, p=[0.4, 0.15, 0.15, 0.2, 0.1])), float(np.exp(rng.uniform(np.log(px_lo), np.log(px_hi))))


def params(kind, px, size, margin, rng, keep_noise=False):
    """keep_noise: also draw (and return) the white noise fields, so that the stream matches make_scene."""
    n, span = size + 2 * margin, size * px
    s = dict(kind=kind, px=px, noise=[], film=[0.0] * 9, objs=[], pn=[0.0] * 7, smooth=[])
    white = lambda: s["noise"].append(rng.standard_normal((n, n)).astype(np.float32)) if keep_noise else None
    if kind in ("particles", "vortex"):
        white()
        sig, t0, t1 = rng.uniform(0.8, 3) / px, rng.uniform(3, 20), rng.uniform(0.2, 1.5)
        a, w1, w2 = rng.uniform(0, 2 * np.pi), rng.uniform(5, 15), rng.uniform(2, 6)
        s["film"] = [sig, t0, t1, a, w1, w2, rng.uniform(0, 0.35) * span, float(rng.random() < 0.5), 1.0]
        for cx, cy, r in place(rng, int(rng.integers(1, 7)), span, 0.05 * span, min(0.2 * span, 60)):
            planes, height, m1, m2 = [], 0.0, 0.0, 0.0
            if kind == "vortex":
                k, height, m1 = 0, rng.uniform(5, 30), float(rng.choice([-1, 1]))
            else:
                k = 1 + ["sphere", "disk", "polyhedron"].index(str(rng.choice(["sphere", "disk", "polyhedron"])))
                if k == 2:
                    height = rng.uniform(0.3, 1.2) * r
                elif k == 3:
                    q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
                    cube = np.vstack([np.eye(3), -np.eye(3)]) @ q
                    octa = np.array([[i, j, l] for i in (1, -1) for j in (1, -1) for l in (1, -1)]) / np.sqrt(3) @ q
                    c = rng.integers(3)
                    for nrm, d in ([(cube, 0.7)] if c == 0 else [(octa, 0.7)] if c == 1 else [(cube, 0.85), (octa, 0.85)]):
                        planes += [(*v, r * d) for v in nrm]
                a, tilt = rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi / 2)
                m1, m2 = np.cos(tilt) * np.cos(a), np.cos(tilt) * np.sin(a)
            planes += [(0.0, 0.0, 1.0, 1e9)] * (14 - len(planes))       # padding: never the limiting plane
            s["objs"].append(([k, cx, cy, r, height, m1, m2], planes))
    elif kind == "pn":
        a, t = rng.uniform(0, 2 * np.pi), rng.uniform(80, 300)
        s["pn"] = [a, t, rng.uniform(-0.2, 0.2) * span, rng.uniform(-0.1, 0.1) * span, rng.uniform(0.02, 0.2) * span, rng.uniform(0.6, 1.4), rng.uniform(0, 0.02)]
    elif kind == "smooth":
        for _ in range(int(rng.integers(1, 4))):
            white(); sig = rng.uniform(0.03, 0.15) * size
            s["smooth"].append([sig, rng.uniform(0.1, 2.0)])
        white()
        s["smooth"].append([0.1 * size, 0.0])                           # last one: thickness
    return s


def collate(rows):
    """List of `params` -> flat arrays."""
    b = len(rows)
    kind = np.array([SCENES.index(r["kind"]) for r in rows])
    ob = [(i, *o) for i, r in enumerate(rows) for o in r["objs"]]
    sm = [(i, *v, float(j == len(r["smooth"]) - 1)) for i, r in enumerate(rows) for j, v in enumerate(r["smooth"])]
    T = lambda a, *shape: torch.as_tensor(np.array(a, np.float32).reshape(*shape))
    d = dict(kind=torch.as_tensor(kind), px=T([r["px"] for r in rows], b), film=T([r["film"] for r in rows], b, 9), pn=T([r["pn"] for r in rows], b, 7),
             obj=T([[o[0], *o[1]] for o in ob], -1, 8), planes=T([o[2] for o in ob], -1, 14, 4), smooth=T(sm, -1, 4))
    if rows and any(r["noise"] for r in rows):
        d["noise_film"] = torch.as_tensor(np.stack([r["noise"][0] if r["kind"] in ("particles", "vortex") else np.zeros_like(next(q["noise"][0] for q in rows if q["noise"])) for r in rows]))
        f = [z for r in rows if r["kind"] == "smooth" for z in r["noise"]]
        if f: d["noise_smooth"] = torch.as_tensor(np.stack(f))
    return d


_K = {}


def _kernel(n, dev):
    if (n, str(dev)) not in _K:
        m = 2 * n
        i = (torch.fft.fftfreq(m, device=dev, dtype=torch.float64) * m)
        i[n] = 0                                                        # index -n is never needed
        r2 = i[:, None]**2 + i[None]**2; r2 = torch.where(r2 == 0, torch.inf, r2)
        _K[n, str(dev)] = tuple(torch.fft.rfft2(k / r2).to(torch.complex64) for k in (i[:, None].expand(m, m), i[None].expand(m, m)))
    return _K[n, str(dev)]


def blur_wrap(z, sigma):
    """scipy.ndimage.gaussian_filter(z, sigma, mode='wrap'): kernel cut at int(4 sigma + 0.5). sigma: one per image."""
    n, dev = z.shape[-1], z.device
    j = torch.arange(1, int(4 * float(sigma.max()) + 0.5) + 1, device=dev)
    ker = torch.exp(-0.5 * (j / sigma[:, None])**2) * (j <= (4 * sigma[:, None] + 0.5).floor())
    tr = lambda f: (1 + 2 * ker @ torch.cos(2 * math.pi * j[:, None] * f)) / (1 + 2 * ker.sum(1, keepdim=True))
    return torch.fft.irfft2(torch.fft.rfft2(z) * tr(torch.fft.fftfreq(n, device=dev))[:, :, None] * tr(torch.fft.rfftfreq(n, device=dev))[:, None], s=(n, n))


def raster(d, size, margin, dev, gen=None):
    """-> phase, amplitude (b, n, n). Not cropped."""
    d = {k: v.to(dev, non_blocking=True) for k, v in d.items()}
    b, n = len(d["px"]), size + 2 * margin
    px = d["px"][:, None, None]; span = size * px
    ax = torch.arange(n, device=dev, dtype=torch.float32) - (n - 1) / 2
    y, x = ax[:, None] * px, ax[None, :] * px
    pot, thick, extra = (torch.zeros(b, n, n, device=dev) for _ in range(3))
    std = lambda z: z.std((1, 2), unbiased=False, keepdim=True)
    w = lambda v: v[:, None, None]
    f = (d["film"][:, 8] > 0).nonzero()[:, 0]
    mag = None
    if len(f):
        z = d["noise_film"][f] if "noise_film" in d else torch.randn(len(f), n, n, device=dev, generator=gen)
        sig, t0, t1, a, w1, w2, edge, has = d["film"][f, :8].unbind(1)
        z = blur_wrap(z, sig); t = w(t0) + w(t1) * z / std(z)
        X, Y, sp = x[f], y[f], span[f]
        u, v = X * w(a.cos()) + Y * w(a.sin()), -X * w(a.sin()) + Y * w(a.cos())
        e = w(edge) + 0.02 * sp * (torch.sin(v * w(w1) / sp) + torch.sin(v * w(w2) / sp + 1))
        film = t.clamp_min(0) * torch.where(w(has) > 0, ((e - u) / 2 + 0.5).clamp(0, 1), 1.0)
        pot[f] = V_CARBON * film; thick[f] = film
        i, k, cx, cy, r, h, m1, m2 = d["obj"].unbind(1); i = i.long()
        dx, dy = x[i] - w(cx), y[i] - w(cy); rho = torch.hypot(dx, dy)
        disk = ((w(r) - rho) / px[i] + 0.5).clamp(0, 1)
        t = torch.where(w(k) == 1, 2 * (w(r)**2 - rho**2).clamp_min(0).sqrt(), w(h) * disk)
        q = (k == 3).nonzero()[:, 0]
        if len(q):
            top, bot = torch.full((len(q), n, n), torch.inf, device=dev), torch.full((len(q), n, n), -torch.inf, device=dev)
            for p in d["planes"][q].unbind(1):
                nx, ny, nz, c = (w(g) for g in p.unbind(1))
                zz = (c - nx * dx[q] - ny * dy[q]) / nz
                top, bot = torch.where(nz > 0, torch.minimum(top, zz), top), torch.where(nz > 0, bot, torch.maximum(bot, zz))
            t[q] = (top - bot).clamp_min(0)
        turn = w(m1) * B_MAGNETITE / torch.hypot(rho, (0.2 * w(r)).clamp_max(5.0))
        vort = w(k) == 0
        mx = torch.where(vort, -turn * dy, B_MAGNETITE * w(m1)) * t
        my = torch.where(vort, turn * dx, B_MAGNETITE * w(m2)) * t
        pot.index_add_(0, i, V_MAGNETITE * t); thick.index_add_(0, i, t)
        back = torch.zeros(b, dtype=torch.long, device=dev); back[f] = torch.arange(len(f), device=dev)
        Mx, My = (torch.zeros(len(f), n, n, device=dev).index_add_(0, back[i], m) for m in (mx, my))
        ky, kx = _kernel(n, dev)
        conv = torch.fft.irfft2(torch.fft.rfft2(Mx, s=(2 * n, 2 * n)) * ky - torch.fft.rfft2(My, s=(2 * n, 2 * n)) * kx, s=(2 * n, 2 * n))[:, :n, :n]
        mag = -E_HBAR * px[f] / (2 * math.pi) * conv                    # px^2 from the area element, 1/px from the kernel in pixel units
    g = (d["kind"] == 2).nonzero()[:, 0]
    if len(g):
        a, t, o, bend, width, step, wedge = (w(c) for c in d["pn"][g].unbind(1))
        X, Y, sp = x[g], y[g], span[g]
        u, v = X * a.cos() + Y * a.sin(), -X * a.sin() + Y * a.cos()
        u = u - o - bend * (2 * v / sp)**2
        s = (u / width).clamp(-1, 1)
        th = t * (1 + wedge * v / sp)
        thick[g] = th; pot[g] = th * step * 0.5 * s * (2 - s.abs()) + V_GAAS * (th - t)
    if len(d["smooth"]):
        i, sig, am, last = d["smooth"].unbind(1); i = i.long()
        z = blur_wrap(d["noise_smooth"] if "noise_smooth" in d else torch.randn(len(i), n, n, device=dev, generator=gen), sig)
        z = z / std(z)
        extra.index_add_(0, i, z * w(am))
        l = last > 0
        thick[i[l]] = 10 * (1 + torch.tanh(z[l]))
    phase = CE * pot + extra
    if mag is not None:
        phase[f] += mag
    return phase, torch.exp(-thick / (2 * MFP_NM))
