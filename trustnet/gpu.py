"""GPU camera: holosim's imaging step and features.py, batched in torch. Objects come from holosim (CPU); drift, fringe motion, reference
error, detector, stigmator and noise are drawn fresh here for every use of an object. Distributions follow holosim.sample_config.
`image` takes explicit settings, so it can be compared with the CPU simulator image by image (check_gpu.py)."""
import math
import torch
from holosim.objects import wavelength_nm

SIZE, MARGIN, CROP, FRAMES = 128, 32, 32, 16
CANVAS, BLOCK, SUB = SIZE + 2 * MARGIN, SIZE // CROP, 16
GAIN, READ = 36.4, 18.0
EXPOSURE, GAP, DELAY = 1.0, 0.2, 30.0
TAU = 2 * math.pi


def draw(b, n, pixel_nm, dev, gen=None, p_ref=0.5):
    """Random settings for b stacks, n object + n reference frames. p_ref (number or b values): chance of each kind of reference error."""
    U = lambda lo=0.0, hi=1.0, *s: lo + (hi - lo) * torch.rand(b, *s, device=dev, generator=gen)
    L = lambda lo, hi: torch.exp(U(math.log(lo), math.log(hi)))
    M = lambda p, v: v * (U() < p)
    c = dict(counts=L(1, 200), visibility=U(0.05, 0.6), mtf=U(0, 0.8), gain_error=M(0.5, L(0.001, 0.04)), linear=U() < 0.5, pixel_nm=pixel_nm)
    f, a = SIZE / U(3.5, 6.0), U(-90, 90) * math.pi / 180
    c["nominal"] = torch.stack([f * a.sin(), f * a.cos()], 1)                 # real fringes do not fit a whole number of times
    e, ang = M(0.5, L(0.002, 0.04)), U(0, math.pi)
    c["back"] = unstretch(e, ang)
    c["carrier"] = torch.where((e > 0)[:, None], (c["back"].mT @ c["nominal"][:, :, None])[:, :, 0], c["nominal"])
    c["astig"], c["angle"] = M(0.5, L(100, 5000)), ang
    start = torch.arange(n, device=dev) * (EXPOSURE + GAP)
    start = torch.cat([start, start + FRAMES * (EXPOSURE + GAP) + DELAY])
    # thermal drift in one direction; scaled down if it would leave the canvas (the CPU simulator rejects those scenes)
    v, tau, d = M(0.7, L(0.003, 0.1)), M(0.5, L(20, 300)), U(0, TAU)
    dist = lambda t: torch.where(tau[:, None] > 0, tau[:, None] * (1 - torch.exp(-t / tau.clamp_min(1e-9)[:, None])), t.expand(b, -1)) * v[:, None] / pixel_nm[:, None]
    lo, hi = dist(start[None, :n]), dist(start[None, :n] + EXPOSURE)
    origin = (lo[:, :1] + hi[:, :1]) / 2
    room = MARGIN - 5 - (c["back"] - torch.eye(2, device=dev)).abs().sum(2).amax(1) * (SIZE - 1) / 2
    way = torch.stack([d.sin(), d.cos()], 1)[:, None]
    s = (room[:, None] / (hi - origin).abs().amax(1, keepdim=True).clamp_min(1e-6)).clamp_max(1)
    c["shift"], c["smear"] = (((lo + hi) / 2 - origin) * s)[..., None] * way, ((hi - lo) * s)[..., None] * way
    # vibration at two frequencies, averaged over each exposure
    fine = 2048
    t = (start[:, None] + (torch.arange(fine, device=dev) + 0.5) / fine * EXPOSURE).double()
    ph = 0
    for p, (al, ah), (fl, fh) in ((0.7, (0.2, 4), (0.005, 0.3)), (0.7, (0.05, 1), (0.3, 120))):
        turn = torch.remainder(L(fl, fh).double()[:, None, None] * t + U().double()[:, None, None], 1.0).float()
        ph = ph + M(p, L(al, ah))[:, None, None] * torch.sin(TAU * turn)
    c["factor"] = torch.complex(ph.cos().mean(2), ph.sin().mean(2))
    u = torch.linspace(-0.5, 0.5, SIZE, device=dev)
    y, x = u[None, :, None], u[None, None, :]
    w = lambda z: z[:, None, None]
    c["common"] = w(U(0, 1.5)) / 2 * (torch.cos(TAU * y + w(U(0, TAU))) + 0.6 * torch.sin(TAU * x + w(U(0, TAU))))
    g1, g2 = U(0, TAU), U(0, TAU)
    g = x * w(g1.cos()) + y * w(g1.sin())
    p, r = x * w(g2.cos()) + y * w(g2.sin()), -x * w(g2.sin()) + y * w(g2.cos())
    q = p**2 + w(U(-1, 1)) * r**2
    ptp = lambda z: z.amax((1, 2), keepdim=True) - z.amin((1, 2), keepdim=True)
    c["mismatch"] = w(U(-math.pi, math.pi)) + w(M(p_ref, L(0.02, 1))) * g / ptp(g) + w(M(p_ref, L(0.02, 0.5))) * q / ptp(q)
    return c


def unstretch(e, a):
    ax = torch.stack([a.sin(), a.cos()], 1)
    along = ax[:, :, None] * ax[:, None, :]
    return along / (1 + e / 2)[:, None, None] + (torch.eye(2, device=e.device) - along) / (1 - e / 2)[:, None, None]


def image(phase, amp, c, noise=True, gen=None):
    """phase, amp: b, CANVAS, CANVAS. Returns frames b, 2n, SIZE, SIZE (objects first)."""
    b, dev = len(phase), phase.device
    n = c["shift"].shape[1]
    q = torch.fft.fftfreq(CANVAS, device=dev)
    qy, qx = q[None, :, None], q[None, None, :]
    wave = torch.polar(amp.float(), phase.float())
    W = torch.fft.fft2(wave)
    a, px = 2 * c["angle"], c["pixel_nm"]
    q2 = ((qx**2 - qy**2) * a.cos()[:, None, None] + 2 * qx * qy * a.sin()[:, None, None]) / px[:, None, None]**2
    W = W * torch.polar(torch.ones_like(q2), -math.pi * wavelength_nm(300.0) * c["astig"][:, None, None] * q2)
    wave = torch.fft.ifft2(W)
    P = torch.fft.fft2(wave.abs()**2)
    dot = lambda d: d[..., 0, None, None] * qy[:, None] + d[..., 1, None, None] * qx[:, None]
    move = torch.polar(torch.sinc(dot(c["smear"])), -TAU * dot(c["shift"]))       # shift times straight-line blur
    mean = torch.fft.ifft2(W[:, None] * move)
    power = torch.fft.ifft2(P[:, None] * move).real
    maps = torch.cat([mean.real, mean.imag, power], 1)
    m = slice(MARGIN, MARGIN + SIZE)
    plain = maps[..., m, m]
    r = torch.arange(SIZE, device=dev) - (SIZE - 1) / 2
    rc = torch.stack(torch.meshgrid(r, r, indexing="ij"), -1)
    pos = torch.einsum("bij,yxj->byxi", c["back"], rc) / (CANVAS / 2)             # align_corners=False coordinates, canvas centre = 0
    warped = torch.nn.functional.grid_sample(maps, pos.flip(-1), mode="bicubic", align_corners=False)
    still = ((c["back"] - torch.eye(2, device=dev)).abs().amax((1, 2)) < 1e-9)[:, None, None, None]
    re, im, power = torch.where(still, plain, warped).chunk(3, 1)
    u = torch.arange(SIZE, device=dev) / SIZE
    k = c["carrier"]
    fr = torch.polar(torch.ones(b, SIZE, SIZE, device=dev), TAU * (k[:, 0, None, None] * u[:, None] + k[:, 1, None, None] * u) + c["common"])
    of = fr * torch.polar(torch.ones_like(c["mismatch"]), c["mismatch"])
    fac, N, v = c["factor"], c["counts"][:, None, None, None], c["visibility"][:, None, None, None]
    obj = (1 + power) / 2 + v * (fac[:, :n, None, None] * torch.complex(re, im) * of[:, None]).real
    ref = 1 + v * (fac[:, n:, None, None] * fr[:, None]).real
    ex = (N * torch.cat([obj, ref], 1)).clamp_min(0)
    f = torch.fft.fftfreq(SIZE, device=dev)
    half = torch.fft.rfftfreq(SIZE, device=dev)
    # same sampled kernel as scipy's gaussian_filter (radius int(4 sigma + 0.5))
    j, sg = torch.arange(1, 5, device=dev), c["mtf"].clamp_min(1e-6)[:, None]
    ker = torch.exp(-0.5 * (j / sg)**2) * (j <= (4 * sg + 0.5).floor())
    tr = lambda fq: (1 + 2 * ker @ torch.cos(TAU * j[:, None] * fq)) / (1 + 2 * ker.sum(1, keepdim=True))
    blur = (tr(f)[:, :, None] * tr(half)[:, None])[:, None]
    soft = lambda z: torch.fft.irfft2(torch.fft.rfft2(z) * blur, s=(SIZE, SIZE))
    lin = c["linear"][:, None, None, None]
    if not noise:
        return soft(ex)
    cnt = torch.poisson(torch.where(lin, ex, soft(ex)).clamp_min(0), generator=gen)
    out = torch.where(lin, GAIN * soft(cnt) + READ * torch.randn(cnt.shape, device=dev, generator=gen), cnt)
    return out * (1 + c["gain_error"][:, None, None, None] * torch.randn(b, 1, SIZE, SIZE, device=dev, generator=gen)).clamp_min(0)


def measurement(p):
    r = p[..., SIZE // 3:2 * SIZE // 3, :]
    return r[..., 5 * SIZE // 8:7 * SIZE // 8].mean((-1, -2)) - r[..., SIZE // 8:3 * SIZE // 8].mean((-1, -2))


def unwrap2(p):
    for d in (-2, -1):
        s = torch.diff(p, dim=d)
        w = torch.remainder(s + math.pi, TAU) - math.pi
        w = torch.where((w == -math.pi) & (s > 0), math.pi, w)
        first = p.narrow(d, 0, 1)
        p = torch.cat([first, first + torch.cumsum(w, d)], d)
    return p


def find_spot(F, side):
    """Strongest peak of the reference frames' mean power spectrum, away from the centre. `side` (b, 2) is only used to choose between the two
    mirror spots, which a hologram alone cannot tell apart."""
    b, n = F.shape[:2]
    f = torch.fft.fftfreq(SIZE, device=F.device) * SIZE
    y, x = f[:, None].expand(SIZE, SIZE), f[None].expand(SIZE, SIZE)
    ok = (torch.hypot(y, x) > 16) & (side[:, 0, None, None] * y + side[:, 1, None, None] * x > 0)
    i = (F[:, n // 2:].abs().square().mean(1) * ok).flatten(1).argmax(1)
    return torch.stack([f[i // SIZE], f[i % SIZE]], 1)


def features(stack, nominal, full=False, find=False):
    """Same numbers as features.features for one look: x (b, 2n, 3, 32, 32), noise, classical."""
    b, f2 = stack.shape[:2]
    n, dev = f2 // 2, stack.device
    F = torch.fft.fft2(stack.float())
    mean = F[:, :, 0, 0].real / SIZE**2
    k = (find_spot(F, nominal) if find else nominal).long()
    bi = torch.arange(b, device=dev)[:, None, None]
    g = torch.arange(-CROP // 2, CROP // 2, device=dev)

    def band(ky, kx):
        r, c = (ky[:, None] + g) % SIZE, (kx[:, None] + g) % SIZE
        crop = F.permute(0, 2, 3, 1)[bi, r[:, :, None], c[:, None, :]].permute(0, 3, 1, 2)
        return torch.fft.ifft2(torch.fft.ifftshift(crop, dim=(-2, -1))) / BLOCK**2

    side, centre = band(k[:, 0], k[:, 1]), band(k[:, 0] * 0, k[:, 1] * 0).real
    fr = torch.fft.fftfreq(SIZE, device=dev) * SIZE
    wrap = lambda z: torch.remainder(z + 64, 128) - 64
    far = lambda s: torch.hypot(wrap(fr[None, :, None] + s * k[:, 0, None, None]), wrap(fr[None, None, :] + s * k[:, 1, None, None])) > 18
    away = (far(1) & far(-1) & far(0)).float()[:, None]
    noise = ((F.abs()**2 * away).sum((2, 3)) / away.sum((2, 3))).sqrt() / SIZE / mean
    d = torch.hypot(fr[:, None], fr[None, :])
    ap = torch.where(d <= 4, 1.0, torch.where(d < 8, 0.5 * (1 + torch.cos(math.pi * (d - 4) / 4)), 0.0))
    grid = torch.arange(SIZE, device=dev)
    roll = F.permute(0, 2, 3, 1)[bi, ((grid + k[:, :1]) % SIZE)[:, :, None], ((grid + k[:, 1:]) % SIZE)[:, None, :]].permute(0, 3, 1, 2)
    waves = torch.fft.ifft2(roll * ap)
    unit = lambda z: torch.polar(torch.ones_like(z.real), -z.angle())

    def avg(w):
        m = w[:, 0]
        for _ in range(2):
            m = (w * unit((w * m.conj()[:, None]).sum((2, 3)))[:, :, None, None]).mean(1)
        return m

    standard = avg(waves[:, :n]) * avg(waves[:, n:]).conj()                  # the standard reconstruction
    classical = measurement(unwrap2(standard.angle()))
    standard = (standard * unit(standard.sum((1, 2)))[:, None, None]).angle()   # same phase origin as the frames the model sees
    s = side / mean[:, :, None, None]
    s = s * unit(avg(s[:, n:]))[:, None]
    s = s * unit(s.sum((2, 3)))[:, :, None, None]
    x = torch.stack([s.real, s.imag, (centre / mean[:, :, None, None] - 1) / 2], 2) * 4
    if not full:
        return x, noise.log(), classical
    # Nothing cut away: every Fourier coefficient goes to the nearest of centre / +carrier / -carrier (the last is the mirror image of +carrier).
    dist = lambda s_: torch.hypot(wrap(fr[None, :, None] - s_ * k[:, 0, None, None]), wrap(fr[None, None, :] - s_ * k[:, 1, None, None]))
    d0, dp, dm = dist(0), dist(1), dist(-1)
    plus = ((dp < d0) & (dp <= dm)).float() * torch.where(dp == dm, 0.5, 1.0)
    minus = ((dm < d0) & (dm <= dp)).float() * torch.where(dp == dm, 0.5, 1.0)
    mid = torch.fft.ifft2(F * (1 - plus - minus)[:, None]).real / mean[:, :, None, None] - 1
    u = torch.arange(SIZE, device=dev) / SIZE
    car = torch.polar(torch.ones(b, SIZE, SIZE, device=dev), -TAU * (k[:, 0, None, None] * u[:, None] + k[:, 1, None, None] * u))
    w = torch.fft.ifft2(F * plus[:, None]) * car[:, None] / mean[:, :, None, None]
    w = w * unit(avg(waves[:, n:]))[:, None]
    w = w * unit(w.sum((2, 3)))[:, :, None, None]
    return x, torch.stack([w.real, w.imag, mid], 2), noise.log(), classical, torch.stack([standard.cos(), standard.sin()], 1)
