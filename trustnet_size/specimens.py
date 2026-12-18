"""Specimens the simulator lacks (BRIEF-simfix.md, step 3), made from the simulator's own scenes on the GPU: `train.py --mix SHARE` sends that share of the scenes through `vary`; 0 = never called.
Why: in scenes.py every particle has phase = C_E V t and amplitude = exp(-t / 240 nm) from one thickness t, at most 51 px wide, at most 4.4 rad, never darker than 0.82 of the film. The real magnetite particle is about 200 px wide,
8 rad, with a wave 0.5 as long as in vacuum, while its brightness falls only to 0.75 (simfix/real_look.py).
Half of the new scenes are "decoupled" (the old specimen, phase and darkness rescaled independently), half "large" (1 or 2 polygons, ellipses or domes of any size, also cut by the border of the image).
All random numbers come from a generator of its own, so the scenes that stay old are the same as without --mix.
Ranges. Measured on the one real particle: 8 rad, 0.5, steepest 0.29 rad/px, half of the darkening without loss of brightness. ESTIMATES, wide on purpose: everything below. Reasons: attenuation length depends on material and on
diffraction (a crystal near a zone axis is much darker than its thickness says; patches of it are dark without extra phase); electrons that lost energy still give brightness but hardly stripes.
Small weak features (`train.py --small SHARE`, module value SMALL, 0 = off and never called): see `small`. Added because the networks kept only a third of a 0.5 rad feature 7 px wide, best classical 58 % (FINAL-NOTES.md).
Not made here, kept as a test of unfamiliar objects (simfix/judge_fix.py): rings, rods, dead leaves, random 1/f fields, text."""
import math
import torch
from trustnet_size.scenes import blur_wrap

STEEP = 0.6                                                  # rad/px, highest slope: stripes 3.5-6 px carry at most 0.5-0.9 up to half their frequency
PHASE, DARK, RADIUS, LOSS = (0.5, 15.0), (0.3, 1.0), (8.0, 150.0), (0.0, 0.6)     # rad; length of the wave in the middle; px; share of the darkening that the brightness does not show
SCALE, FLOOR = (0.3, 3.0), 0.2                              # decoupled: factor on the old phase (its darkest place is drawn from DARK); shortest wave


SMALL = 0.0                                                  # share of all scenes (old and new ones) that get small features; set by train.py --small
WIDTH, WEAK, MANY, PATCH = (3.0, 15.0), (0.1, 1.0), (1, 6), 32   # px across; rad; mean number in 128 x 128 px; px, side of the square a feature is drawn in


def small(ph, am, glow, share, gen):
    """Adds a few small weak features to a share of the scenes: discs and ellipses with a flat top, domes, triangles, squares and pairs of opposite sign; both signs; half of them darker as well, independent of their phase.
    No Gaussian bump (the test of final/bias.py), no rings and rods (tests of judge_fix.py). Own random numbers: without it every scene is bit-identical. -> phase, amplitude, glow"""
    b, n = ph.shape[:2]; dev = ph.device; m = max(1, round(MANY[1] * 1.6 * (n / 128)**2)); U = lambda lo=0.0, hi=1.0, *s: lo + (hi - lo) * torch.rand(b, *(s or (m,)), device=dev, generator=gen); L = lambda lo, hi: torch.exp(U(math.log(lo), math.log(hi)))
    has = U(0, 1, 1) < share; mean = U(*MANY, 1) * (n / 128)**2 / m; here = (has & (U() < mean)).float(); size, height = L(*WIDTH), L(*WEAK); c = torch.stack([U(), U()], 2) * (n - PATCH) + PATCH / 2      # every feature wholly on the canvas
    at = c.floor().long() - PATCH // 2; u = torch.arange(PATCH, device=dev); w = lambda v: v[..., None, None]; y, x = (at[..., :1] + u - c[..., :1])[..., None], (at[..., 1:] + u - c[..., 1:])[..., None, :]
    a = U(0, 2 * math.pi); long = torch.where(U() < 0.5, 1.0, U(1.0, 2.0)); R = size / 2; p, q = (x * w(a.cos()) + y * w(a.sin())) / w(long.sqrt()), (y * w(a.cos()) - x * w(a.sin())) * w(long.sqrt())
    edge = w(torch.minimum(U(0.5, 2.0), R)); soft = lambda d: (0.5 - d / edge).clamp(0, 1); r = torch.hypot(p, q); tri = torch.stack([p * math.cos(t) + q * math.sin(t) for t in (0, 2 * math.pi / 3, 4 * math.pi / 3)]).amax(0)
    shape = torch.stack([soft(r - w(R)), (1 - (r / w(R)).square()).clamp_min(0), soft(tri - w(0.75 * R)), soft(torch.maximum(p.abs(), q.abs()) - w(0.85 * R)), soft(r - w(R)) * (p / w(R)).clamp(-1, 1)])      # disc or ellipse, dome, triangle, square, pair of signs
    kind = torch.randint(0, len(shape), (b, m), device=dev, generator=gen); f = shape.gather(0, kind[None, ..., None, None].expand(1, -1, -1, PATCH, PATCH))[0]; sign = torch.where(U() < 0.5, -1.0, 1.0)
    height = torch.minimum(height, STEEP * torch.minimum(edge[..., 0, 0] * 2, R)); dark = torch.where(U() < 0.5, U(0.02, 0.4), torch.zeros_like(size))                                                  # the steepest slope stays below about 2 x STEEP on one or two pixels
    i = torch.arange(b, device=dev)[:, None, None, None] * n * n + (at[..., :1] + u)[..., None] * n + (at[..., 1:] + u)[..., None, :]; put = lambda v: torch.zeros(b * n * n, device=dev).index_add_(0, i.flatten(), (w(here * v) * f).flatten()).view(b, n, n)
    less = torch.zeros(b * n * n, device=dev).index_add_(0, i.flatten(), (w(here * dark) * f.abs()).flatten()).view(b, n, n); k = torch.exp(-less); return ph + put(sign * height), am * k, glow * k**2


def steepest(p): return torch.maximum(p.diff(dim=1).abs().amax((1, 2)), p.diff(dim=2).abs().amax((1, 2)))


def vary(ph, am, share, gen):
    """phase, amplitude (b, n, n) -> phase, amplitude, glow (brightness without stripes), family (0 old, 1 decoupled, 2 large)"""
    b, n = ph.shape[:2]; dev = ph.device; U = lambda lo=0.0, hi=1.0: lo + (hi - lo) * torch.rand(b, device=dev, generator=gen); L = lambda lo, hi: torch.exp(U(math.log(lo), math.log(hi))); w = lambda v: v[:, None, None]
    noise = lambda: torch.randn(b, n, n, device=dev, generator=gen); std = lambda z: z / z.std((1, 2), keepdim=True).clamp_min(1e-9)
    pick = U(); family = torch.where(pick < share / 2, 1, torch.where(pick < share, 2, 0))
    # the old specimen with phase and darkness independent of each other; in a fifth of the scenes the darkness belongs to another scene altogether
    k = L(*SCALE); k = torch.minimum(k, (STEEP / steepest(ph).clamp_min(1e-6)).clamp_min(1.0)); old = ph * w(k); other = U() < 0.2
    bright = torch.where(w(other), am.roll(1, 0), am); bright = (bright / bright.amax((1, 2), keepdim=True)).clamp(1e-3, 1); least = bright.amin((1, 2)); bright = bright**w(torch.where(least < 0.995, L(*DARK).log() / least.clamp_max(0.995).log(), 1.0))
    # a film (even, fine texture, perhaps an overall slope) or the old specimen, with large particles on it
    u = (torch.arange(n, device=dev) - (n - 1) / 2); y, x = u[None, :, None], u[None, None, :]; a = U(0, 2 * math.pi); slope = U(0, 2) * (U() < 0.5) / 128
    film = w(slope) * (y * w(a.sin()) + x * w(a.cos())) + w(U(0, 0.1)) * std(blur_wrap(noise(), U(1, 6))); keep = U() < 0.4
    P, log_am = torch.where(w(keep), old, film), torch.where(w(keep), bright.log(), torch.zeros_like(am))
    for j in range(2):
        here = torch.ones(b, device=dev) if j == 0 else (U() < 0.4).float(); R = L(*RADIUS); sides = torch.randint(3, 9, (b,), device=dev, generator=gen); turn, way = U(0, 2 * math.pi), U(0, 2 * math.pi); back = R * U(0, 1.1)
        cy, cx = U(-56, 56) - back * way.sin(), U(-56, 56) - back * way.cos(); Y, X = y - w(cy), x - w(cx); out = torch.full_like(ph, -torch.inf)                                       # a point near the edge or inside lies in the image
        for s in range(8):                                  # polygon with sides at uneven distances
            t = turn + 2 * math.pi * s / sides; out = torch.where(w(s < sides), torch.maximum(out, X * w(t.cos()) + Y * w(t.sin()) - w(R * U(0.7, 1.2))), out)
        c = U(0.5, 1); rot = X * w(turn.cos()) + Y * w(turn.sin()), -X * w(turn.sin()) + Y * w(turn.cos()); ell = (torch.hypot(rot[0], rot[1] / w(c)) - w(R)) * w(c.sqrt()); out = torch.where(w(U() < 0.4), ell, out)
        width = (R * L(0.05, 1)).clamp_min(3); t = (-out / w(width)).clamp(0, 1); form = torch.randint(0, 3, (b,), device=dev, generator=gen)
        t = torch.where(w(form == 0), t, torch.where(w(form == 1), t * t * (3 - 2 * t), 1 - (1 - t)**2)); most = STEEP * width * c.sqrt() / torch.tensor([1.0, 1.5, 2.0], device=dev)[form]     # bevel, soft edge, dome
        P = P + w(here * torch.minimum(L(*PHASE), most)) * t
        log_am = log_am + w(here * L(*DARK).log()) * (t * w(L(1, 4))).clamp(0, 1)                                                                                                              # may be dark already where it is thin
    patch = torch.sigmoid(6 * (std(blur_wrap(noise(), U(3, 20))) - w(U(-0.5, 1.5)))); log_am = log_am + w((1 - U(0, 0.6) * (U() < 0.5)).log()) * patch                                          # dark patches without phase
    log_am = log_am + w(U(0.75, 1).log()); bright = bright * w(U(0.75, 1)); new_p, new_a = torch.where(w(family == 2), P, old), torch.where(w(family == 2), log_am.exp(), bright).clamp(FLOOR, 1)
    new_p = new_p * w(torch.where(U() < 0.5, -1.0, 1.0)); true = new_a**w(1 - U(*LOSS) * (U() < 0.7)); is_old = w(family == 0)                                                                 # either of the two mirror spots; brightness of the specimen
    out = torch.where(is_old, ph, new_p), torch.where(is_old, am, new_a), torch.where(is_old, 0.0, true**2 - new_a**2)
    if SMALL: out = small(*out, SMALL, torch.Generator(dev).manual_seed(gen.initial_seed() + 2**51))
    return (*out, family)
