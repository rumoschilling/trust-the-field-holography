"""trustnet/gpu.py with the image size as a parameter. `Cam` = how the hologram is recorded, `View` = what a network (and the standard method)
gets to see of it. Lengths in Fourier bins scale with the width of the view, so that filters have the same physical width everywhere.
  A (detail): 256 px, stripes 7-12 px      -> A256 all of it, A128 = 2 x 2 pixels summed
  B (area):   256 px, stripes 3.5-6 px     -> B256 all of it, B128 = central tile. Both are judged on the central tile only.
  T:          trustnet's own 128 px setting, for checking the port"""
import math
from dataclasses import dataclass, replace
import torch
from holosim.objects import wavelength_nm

FRAMES, SUB = 16, 16
GAIN, READ = 36.4, 18.0
EXPOSURE, GAP, DELAY = 1.0, 0.2, 30.0
TAU = 2 * math.pi


@dataclass(frozen=True)
class Cam:
    size: int
    stripes: tuple
    counts: tuple
    px: tuple                 # nm
    field: int                # width of the judged part in recorded pixels; smooth reference errors are defined across it
    margin: int = 32
    lab: bool = False         # the physicist's drift and stigmator settings (lab_settings); False = as before, bit-identical
    speed: float = 0.0        # with lab: every scene drifts at exactly this many px per image (0 = drawn)

    @property
    def canvas(self): return self.size + 2 * self.margin
    @property
    def rim(self): return (self.size - self.field) // 2


@dataclass(frozen=True)
class View:
    cam: str
    how: str                  # all / bin / tile
    size: int
    unit: int                 # width of the view / width of the judged field
    tokens: int = 8           # per side

    @property
    def crop(self): return 32 * self.unit
    @property
    def field(self): return self.size // self.unit
    @property
    def rim(self): return (self.size - self.field) // 2
    @property
    def scale(self): return self.field // 128
    def judged(self, z): return z[..., self.rim:self.rim + self.field, self.rim:self.rim + self.field]


CAMS = dict(T=Cam(128, (3.5, 6.0), (1, 200), (0.15, 0.6), 128), A=Cam(256, (7.0, 12.0), (0.25, 50), (0.075, 0.3), 256), B=Cam(256, (3.5, 6.0), (1, 200), (0.15, 0.6), 128))


def lab(cam, speed=0.0):
    """The same camera with the physicist's settings (Dec 17). The canvas margin grows from 32 to 64 px, so that 2-3 px per image fit for 16 images."""
    return replace(cam, margin=64, lab=True, speed=speed)


VIEWS = dict(T=View("T", "all", 128, 1), A256=View("A", "all", 256, 1), A256f=View("A", "all", 256, 1, 16), A128=View("A", "bin", 128, 1),
             B256=View("B", "all", 256, 2), B256f=View("B", "all", 256, 2, 16), B128=View("B", "tile", 128, 1))


def look(stack, v):
    """Recorded frames -> the frames this view gets."""
    if v.how == "bin": return torch.nn.functional.avg_pool2d(stack, 2) * 4
    if v.how == "tile": return stack[..., 64:192, 64:192]
    return stack


def draw(b, n, pixel_nm, dev, cam, gen=None, p_ref=0.5, walk=False):
    """Random settings for b stacks, n object + n reference frames. p_ref (number or b values): chance of each kind of reference error.
    walk: add a random walk of the specimen to every scene (DRIFT-NOTES.md, Part 2). Its random numbers are drawn after everything else,
    so walk=False is bit-identical to before and walk=True keeps the rest of each scene the same."""
    SIZE, MARGIN = cam.size, cam.margin
    U = lambda lo=0.0, hi=1.0, *s: lo + (hi - lo) * torch.rand(b, *s, device=dev, generator=gen)
    L = lambda lo, hi: torch.exp(U(math.log(lo), math.log(hi)))
    M = lambda p, v: v * (U() < p)
    c = dict(counts=L(*cam.counts), visibility=U(0.05, 0.6), mtf=U(0, 0.8), gain_error=M(0.5, L(0.001, 0.04)), linear=U() < 0.5, pixel_nm=pixel_nm)
    f, a = SIZE / U(*cam.stripes), U(-90, 90) * math.pi / 180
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
    u = (torch.arange(SIZE, device=dev) - (SIZE - 1) / 2) / (cam.field - 1)       # -0.5 to 0.5 across the judged field
    y, x = u[None, :, None], u[None, None, :]
    w = lambda z: z[:, None, None]
    c["common"] = w(U(0, 1.5)) / 2 * (torch.cos(TAU * y + w(U(0, TAU))) + 0.6 * torch.sin(TAU * x + w(U(0, TAU))))
    g1, g2 = U(0, TAU), U(0, TAU)
    g = x * w(g1.cos()) + y * w(g1.sin())
    p, r = x * w(g2.cos()) + y * w(g2.sin()), -x * w(g2.sin()) + y * w(g2.cos())
    q = p**2 + w(U(-1, 1)) * r**2
    part = lambda z: z[:, cam.rim:cam.rim + cam.field, cam.rim:cam.rim + cam.field]
    ptp = lambda z: part(z).amax((1, 2), keepdim=True) - part(z).amin((1, 2), keepdim=True)
    c["mismatch"] = w(U(-math.pi, math.pi)) + w(M(p_ref, L(0.02, 1))) * g / ptp(g) + w(M(p_ref, L(0.02, 0.5))) * q / ptp(q)
    if cam.lab: lab_settings(c, start[:n], e, v, tau, d, room, cam, gen)
    if walk: add_walk(c, start[:n], pixel_nm, room, L, gen)
    return c


STIG = 500 / 0.0349              # nm of astigmatism per unit of stretch: one stigmator causes both (example of the physicist)
SPEED = (2.0, 0.69, 10.0)        # steady drift in px per image: log-normal, median, sd of the log (99 % below 10), highest
KEEP = 0.25                      # share of scenes that keep the old, small drift (median 0.16 px per image)


def lab_settings(c, start, e, v, tau, d, room, cam, gen):
    """Physicist's settings: astigmatism proportional to the stretch, so both are on or off together, along the same axis; steady drift of about 2 px per image, below 10.
    A drift that would leave the canvas is not drawn (the distribution is cut there) instead of being scaled down to the limit. Own random numbers, after all others."""
    b, n, dev = len(e), len(start), e.device; c["astig"] = e * STIG
    if n < 2: return
    u, pick = torch.rand(2, b, device=dev, generator=gen); t = tau.clamp_min(1e-9)[:, None]
    way = lambda s: torch.where(tau[:, None] > 0, t * (1 - torch.exp(-s / t)), s.expand(b, -1)); lo, hi = way(start[None]), way(start[None] + EXPOSURE)      # constant or slowing down, as before
    mid = (lo + hi) / 2; unit = (n - 1) / (mid[:, -1:] - mid[:, :1]); path, smear = (mid - mid[:, :1]) * unit, (hi - lo) * unit                              # 1 px per image on average
    top = (room / (path + smear / 2).amax(1)).clamp_max(SPEED[2]); N = torch.distributions.Normal(0.0, 1.0)
    cut = N.cdf((top / SPEED[0]).log() / SPEED[1]); speed = SPEED[0] * torch.exp(SPEED[1] * N.icdf((u * cut).clamp(1e-6, 1 - 1e-6)))
    new = pick >= KEEP
    if cam.speed: speed, new = torch.minimum(torch.full_like(top, cam.speed), top), torch.ones_like(new)
    along = torch.stack([d.sin(), d.cos()], 1)[:, None]; k = lambda z: (z * speed[:, None])[..., None] * along
    c["shift"], c["smear"] = torch.where(new[:, None, None], k(path), c["shift"]), torch.where(new[:, None, None], k(smear), c["smear"])


WALK_NM = (0.01, 0.2)           # sd per axis in nm/sqrt(s), log-uniform (DRIFT-NOTES.md: McLeod 0.028, magnetite <= 0.055, CEMES ~0.1-0.3)


def add_walk(c, start, pixel_nm, room, L, gen):
    """Random walk on top of the steady drift, independent per axis, at the middle of each exposure, relative to image 0 (the truth
    stays at image 0). Smear within an exposure stays that of the steady drift. Line + walk is scaled down together if it would leave the canvas."""
    b, n, dev = len(pixel_nm), len(start), pixel_nm.device
    sigma = L(*WALK_NM)                                                         # nm / sqrt(s)
    dt = (start[1:] - start[:-1]).to(pixel_nm.dtype)                            # real time between image starts = between exposure middles
    steps = torch.randn(b, n - 1, 2, device=dev, generator=gen) * (sigma / pixel_nm)[:, None, None] * dt.sqrt()[None, :, None]
    c["walk_sigma_nm"] = sigma
    c["shift"] = c["shift"] + torch.cat([torch.zeros(b, 1, 2, device=dev), steps.cumsum(1)], 1)
    reach = (c["shift"].abs() + c["smear"].abs() / 2).amax((1, 2))
    s = (room / reach.clamp_min(1e-6)).clamp_max(1)[:, None, None]
    c["shift"], c["smear"] = c["shift"] * s, c["smear"] * s
    c["walk_scale"] = s[:, 0, 0]


def unstretch(e, a):
    ax = torch.stack([a.sin(), a.cos()], 1)
    along = ax[:, :, None] * ax[:, None, :]
    return along / (1 + e / 2)[:, None, None] + (torch.eye(2, device=e.device) - along) / (1 - e / 2)[:, None, None]


def image(phase, amp, c, cam, noise=True, gen=None, glow=None):
    """phase, amp: b, CANVAS, CANVAS. Returns frames b, 2n, SIZE, SIZE (objects first).
    glow (same shape): brightness without stripes, e.g. electrons that lost energy in the specimen; None = none, as before."""
    SIZE, MARGIN, CANVAS = cam.size, cam.margin, cam.canvas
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
    P = torch.fft.fft2(wave.abs()**2 if glow is None else wave.abs()**2 + glow)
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
    """Right box minus left box. p: the judged field, 128 or 256 wide; the boxes cover the same physical areas at both."""
    s = p.shape[-1] // 128
    r = p[..., 42 * s:85 * s, :]
    return r[..., 80 * s:112 * s].mean((-1, -2)) - r[..., 16 * s:48 * s].mean((-1, -2))


def unwrap2(p):
    for d in (-2, -1):
        s = torch.diff(p, dim=d)
        w = torch.remainder(s + math.pi, TAU) - math.pi
        w = torch.where((w == -math.pi) & (s > 0), math.pi, w)
        first = p.narrow(d, 0, 1)
        p = torch.cat([first, first + torch.cumsum(w, d)], d)
    return p


def find_spot(F, side, unit):
    """Strongest peak of the reference frames' mean power spectrum, away from the centre. `side` (b, 2) is only used to choose between the two
    mirror spots, which a hologram alone cannot tell apart."""
    b, n, SIZE = F.shape[:3]
    f = torch.fft.fftfreq(SIZE, device=F.device) * SIZE
    y, x = f[:, None].expand(SIZE, SIZE), f[None].expand(SIZE, SIZE)
    ok = (torch.hypot(y, x) > 16 * unit) & (side[:, 0, None, None] * y + side[:, 1, None, None] * x > 0)
    i = (F[:, n // 2:].abs().square().mean(1) * ok).flatten(1).argmax(1)
    return torch.stack([f[i // SIZE], f[i % SIZE]], 1)


def features(stack, nominal, v, full=False, find=False):
    """As trustnet.gpu.features. x (b, 2n, 3, crop, crop), noise, classical (measured in the judged field)."""
    SIZE, CROP, unit = v.size, v.crop, v.unit
    BLOCK = SIZE // CROP
    b, f2 = stack.shape[:2]
    n, dev = f2 // 2, stack.device
    F = torch.fft.fft2(stack.float())
    mean = F[:, :, 0, 0].real / SIZE**2
    k = (find_spot(F, nominal, unit) if find else nominal).long()
    bi = torch.arange(b, device=dev)[:, None, None]
    g = torch.arange(-CROP // 2, CROP // 2, device=dev)

    def band(ky, kx):
        r, c = (ky[:, None] + g) % SIZE, (kx[:, None] + g) % SIZE
        crop = F.permute(0, 2, 3, 1)[bi, r[:, :, None], c[:, None, :]].permute(0, 3, 1, 2)
        return torch.fft.ifft2(torch.fft.ifftshift(crop, dim=(-2, -1))) / BLOCK**2

    side, centre = band(k[:, 0], k[:, 1]), band(k[:, 0] * 0, k[:, 1] * 0).real
    fr = torch.fft.fftfreq(SIZE, device=dev) * SIZE
    wrap = lambda z: torch.remainder(z + SIZE // 2, SIZE) - SIZE // 2
    far = lambda s: torch.hypot(wrap(fr[None, :, None] + s * k[:, 0, None, None]), wrap(fr[None, None, :] + s * k[:, 1, None, None])) > 18 * unit
    away = (far(1) & far(-1) & far(0)).float()[:, None]
    noise = ((F.abs()**2 * away).sum((2, 3)) / away.sum((2, 3))).sqrt() / SIZE / mean / v.scale     # per 2 x 2 pixels where these are half as wide
    d = torch.hypot(fr[:, None], fr[None, :])
    d = d / unit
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
    classical = measurement(unwrap2(v.judged(standard.angle())))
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
