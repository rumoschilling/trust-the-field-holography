"""An error bar for every pixel of the network's phase image and of its gradient.

    from demo import confidence as C
    r = C.run(stack, side)                     # stack (2n, 128, 128), object images first; side (2,); as in methods.run. n = 2 ... 16
    r = C.run_batch(stacks, sides)[0]          # several series with the same n at once

-> methods.Result of the network (phase, value, half_width as before), and in addition
    r.sigma                (128, 128) rad      half width of the 95 % interval of the phase: in 95 % of pixels |error| <= sigma
    r.extra["sigma68"]     (128, 128) rad      the same for 68 % ("one standard error")
    r.extra["grad"]        (2, 128, 128) rad/px  phase gradient (down the rows, along the columns) of the network's image, central differences, wrapped, as in methods.errors
    r.extra["grad95"], r.extra["grad68"]  (128, 128) rad/px    radius of a disc: the true gradient (an arrow) lies within this distance of the shown one
    r.extra["length"]      (128, 128)          length of the network's phasor, 0 to 1 (its own rough feeling of certainty)
    r.extra["amplitude"]   (128, 128)          measured: smoothed amplitude of the averaged object wave relative to the reference (1 = empty space, small = dark)
    r.extra["head"]        name of the head used, or "placeholder"
"error" = wrapped phase difference to the truth after the best overall offset (methods.align): the zero of the phase is arbitrary and has no error bar.
The outer 8 px are filled in, but the project does not score them.

How: a small per-pixel network ("head") reads the frozen network's last features and simple measured maps and predicts how the error of this pixel is spread. The network itself is
not changed. Head file: weights/confidence_<methods.MODEL>.json (made by train_confidence.py; without it a rough placeholder from the phasor length is used, extra["head"] == "placeholder").
Checked on 500 fresh simulated scenes (4, 8, 16 and one other n each): 95.0 % of pixels inside the 95 % interval, 68.1 % inside the 68 % one; by scene type, signal and n within 93.6-95.2 %
(vacuum 98 %). Single scenes vary: one scene in ten has under 89 % of its pixels inside. Design, numbers and limits: CONFIDENCE-NOTES.md."""
import base64, functools, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from demo import methods as M
from trustnet_size import series

WEIGHTS = M.ROOT / "demo/weights"
LEVELS = (0.68, 0.95)
SCENE = ("log phase noise", "log noise", "log contrast", "log counts", "log2 n", "stripe frequency", "log drift", "mean log spread", "drift doubt")
MAPS = ("log spread", "log spread 5", "log spread 15", "log step", "log step 7", "log step 15", "log bend 5", "log amplitude 1.5", "log amplitude 4", "log disagreement 1.5", "log disagreement 4",
        "log agreement 1.5", "log agreement 4", "brightness 1.5", "brightness 4", "edge")
cx = lambda z: torch.complex(z[:, 0].float(), z[:, 1].float())
box = lambda z, k: F.avg_pool2d(F.pad(z[:, None], (k // 2,) * 4, mode="replicate"), k, 1)[:, 0]
lg = lambda z, floor: (z + floor).log()


def gradient(w):
    """Complex map (b, S, S) -> phase steps per pixel (b, 2, S, S): central differences, wrapped; one-sided on the outermost rows and columns"""
    p = F.pad(torch.view_as_real(w).permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate"); p = cx(p); S = w.shape[-1]
    h = torch.full((S,), 2.0, device=w.device); h[0] = h[-1] = 1.0
    return torch.stack([(p[:, 2:, 1:-1] * p[:, :-2, 1:-1].conj()).angle() / h[:, None], (p[:, 1:-1, 2:] * p[:, 1:-1, :-2].conj()).angle() / h], 1)


def smooth(z, px):
    f = torch.fft.fftfreq(z.shape[-1], device=z.device); H = torch.exp(-2 * (math.pi * px)**2 * (f[:, None]**2 + f**2)); out = torch.fft.ifft2(torch.fft.fft2(z) * H); return out if z.is_complex() else out.real


def measured(x, z, s, wide, a):
    """x: network input (series.inputs), z: its phasor map, s, wide, a: its drift, doubt about it, and phase per object image. -> scene numbers (b, len(SCENE)), maps (b, len(MAPS), S, S), amplitude"""
    num, n, S = x["num"].float(), x["maps"].shape[1] // 2, z.shape[-1]; g = lambda i: num[:, 0, i]; noise, contrast, scale = num[:, :, 3].mean(1), g(6), g(7)
    w = cx(z); length = w.abs(); u = series.turn(w); spread = (-2 * length.clamp(1e-3, 0.9999).log()).sqrt(); ls = spread.log()
    o = torch.complex(x["maps"][:, :n, 0].float(), x["maps"][:, :n, 1].float()); o = (series.slide(o, -s) * a.conj()[..., None, None]).mean(1) * (scale - contrast).exp()[:, None, None]
    m = (series.slide(x["maps"][:, :n, 2].float(), -s)).mean(1) * g(8).exp()[:, None, None]; c = o * u.conj(); c = c * series.turn(c.sum((1, 2))).conj()[:, None, None]
    d = gradient(u); step = d.square().sum(1).sqrt(); bend = sum(v.square() for k in (0, 1) for v in (d[:, k].diff(dim=1, prepend=d[:, k, :1]), d[:, k].diff(dim=2, prepend=d[:, k, :, :1])))
    e = torch.arange(S, device=z.device); e = torch.minimum(e, S - 1 - e).clamp_max(16).float(); L = {q: smooth(o, q).abs() for q in (1.5, 4)}; A = {q: smooth(c, q) for q in (1.5, 4)}
    maps = [ls, box(ls, 5), box(ls, 15), lg(step, 1e-3), lg(box(step, 7), 1e-3), lg(box(step, 15), 1e-3), lg(box(bend, 5).sqrt(), 1e-3), *(lg(L[q], 0.02) for q in L), *(lg(A[q].angle().abs(), 1e-2) for q in A),
            *(lg(A[q].abs(), 0.02) for q in A), *(smooth(m, q) for q in (1.5, 4)), (torch.minimum(e[:, None], e) / 16).expand_as(ls)]
    scene = torch.stack([noise - contrast - 0.5 * math.log(n), noise, contrast, num[:, :, 2].mean(1) * 5, torch.full_like(noise, math.log2(n)), torch.hypot(g(9), g(10)), lg(s[:, -1].norm(dim=1), 0.1), ls.mean((1, 2)), wide[:, -1]], 1)
    return scene, torch.stack(maps, 1), L[1.5]


@torch.no_grad()
def look(stacks, sides, dev="cpu", net=None):
    """The unchanged network plus everything the head reads -> Results, inputs (b, features + SCENE + MAPS, S, S), gradient, amplitude. One forward pass; features are caught by hooks."""
    net = net or M.network(dev=dev); got = {}
    hooks = [net.map.register_forward_hook(lambda m, i, o: got.update(f=i[0].detach(), z=o.detach())), net.align.register_forward_hook(lambda m, i, o: got.update(d=o)), net.register_forward_pre_hook(lambda m, i: got.update(x=i[0]))]
    try: out = M.network_batch(stacks, sides, dev, net)
    finally: [h.remove() for h in hooks]
    scene, maps, amp = measured(got["x"], got["z"], *got["d"]); S = maps.shape[-1]
    return out, torch.cat([got["f"].float(), scene[..., None, None].expand(-1, -1, S, S), maps], 1), gradient(cx(got["z"])), amp


names = lambda width: [f"feature {i}" for i in range(width)] + list(SCENE) + list(MAPS)


# ---------------------------------------------------------------- how an error is spread: densities and their quantiles
def vonmises(e, k): return -2 * k * torch.sin(e / 2)**2 - math.log(2 * math.pi) - torch.special.i0e(k).log()     # ln of exp(k cos e) / (2 pi I0(k))


def phase_logpdf(e, p, family):
    """"vm": one von Mises curve; "mix": a narrow and a wide one, for the long tails. p (..., 3)"""
    k = p[..., 0].clamp(-6, 12).exp(); one = vonmises(e, k)
    if family == "vm": return one
    return torch.logaddexp(one + F.logsigmoid(-p[..., 2]), vonmises(e, k * torch.exp(-0.5 - F.softplus(p[..., 1]))) + F.logsigmoid(p[..., 2]))


def phase_quantiles(p, family, levels=LEVELS, steps=400):
    """Half widths a with P(|e| <= a) = level, by adding up the density on a grid that is fine near 0. p (m, 3) -> (m, levels)"""
    g = math.pi * (torch.arange(steps + 1, device=p.device) / steps)**3; d = phase_logpdf(g, p[:, None], family).exp(); c = torch.cat([torch.zeros_like(d[:, :1]), ((d[:, 1:] + d[:, :-1]) * g.diff()).cumsum(1)], 1); c = c / c[:, -1:]
    out = []
    for q in levels:
        i = torch.searchsorted(c.contiguous(), torch.full_like(c[:, :1], q)).clamp(1, steps); lo, hi = c.gather(1, i - 1), c.gather(1, i); out.append((g[i - 1] + (g[i] - g[i - 1]) * (q - lo) / (hi - lo).clamp_min(1e-12))[:, 0])
    return torch.stack(out, 1)


def grad_shape(p, family): return (2 * p[..., 0].clamp(-9, 3)).exp(), 1 + F.softplus(p[..., 1])                    # squared scale, degrees of freedom


def grad_logpdf(g, p, family):
    """Error arrow g (..., 2) of the gradient: "vm" = round Gaussian, "mix" = round Student t (long tails)"""
    r2 = g.square().sum(-1); s2, v = grad_shape(p, family)
    return -math.log(2 * math.pi) - s2.log() - (r2 / s2 / 2 if family == "vm" else (v + 2) / 2 * torch.log1p(r2 / v / s2))


def grad_quantiles(p, family, levels=LEVELS):
    s2, v = grad_shape(p, family); return torch.stack([(s2 * (-2 * math.log(1 - q) if family == "vm" else v * ((1 - q)**(-2 / v) - 1))).sqrt() for q in levels], 1)


# ---------------------------------------------------------------- the head
class Head(nn.Module):
    """use: numbers of the inputs it reads; hidden: layer widths. Output per pixel: 3 numbers for the phase error, 2 for the gradient error."""
    def __init__(self, use, hidden=(64, 64), family="mix", info=None):
        super().__init__(); self.use, self.hidden, self.family, self.info = list(use), list(hidden), family, info or {}; d = [len(self.use), *hidden]
        self.net = nn.Sequential(*[m for a, b in zip(d, d[1:]) for m in (nn.Linear(a, b), nn.GELU())], nn.Linear(d[-1], 5)); nn.init.zeros_(self.net[-1].weight)
        self.net[-1].bias.data = torch.tensor([3.0, 1.0, -1.5, -3.0, 1.5]); self.register_buffer("mean", torch.zeros(d[0])); self.register_buffer("std", torch.ones(d[0])); self.register_buffer("stretch", torch.ones(2, len(LEVELS)))

    def forward(self, X): return self.net(((X[..., self.use] - self.mean) / self.std).clamp(-5, 5))           # clamp: no wild answers for inputs never seen in training

    def widths(self, X, chunk=4096):
        """Inputs (m, all) -> half widths of the phase (m, levels) and disc radii of the gradient (m, levels); `stretch` = recalibration factors (phase / gradient, level)"""
        a = [(phase_quantiles(p, self.family), grad_quantiles(p[:, 3:], self.family)) for p in self(X).split(chunk)]; return [torch.cat(v) * self.stretch[i] for i, v in enumerate(zip(*a))]


def save(head, path):
    arr = {k: dict(shape=list(v.shape), f32=base64.b64encode(v.cpu().numpy().astype("<f4").tobytes()).decode()) for k, v in head.state_dict().items()}
    Path(path).write_text(json.dumps(dict(use=head.use, hidden=head.hidden, family=head.family, info=head.info, weights=arr)))


@functools.lru_cache(None)
def load(path=None):
    """Head from a .json file (plain text, not ignored by git). Without a path: weights/confidence_<model name>.json for methods.MODEL; None if there is none yet."""
    path = Path(path or WEIGHTS / f"confidence_{M.MODEL}.json")
    if not path.exists(): return None
    d = json.loads(path.read_text()); h = Head(d["use"], d["hidden"], d["family"], d["info"])
    h.load_state_dict({k: torch.from_numpy(np.frombuffer(base64.b64decode(v["f32"]), "<f4").copy()).reshape(v["shape"]) for k, v in d["weights"].items()}); return h.eval()


@torch.no_grad()
def run_batch(stacks, sides, dev="cpu", net=None, head=None):
    out, X, g, amp = look(stacks, sides, dev, net); head = head or load(); S = X.shape[-1]
    for i, r in enumerate(out):
        if head is None:                                     # placeholder: spread read off the phasor's length, not checked
            s = np.sqrt(-2 * np.log(r.extra["length"].clip(1e-3, 0.9999))); p, q = np.stack([s, 1.96 * s]), np.stack([s, 2 * s]) * 0.3
        else: p, q = (v.T.reshape(-1, S, S).cpu().numpy() for v in head.to(dev).widths(X[i].flatten(1).T))
        r.sigma = p[1]; r.extra.update(sigma68=p[0], grad=g[i].cpu().numpy(), grad68=q[0], grad95=q[1], amplitude=amp[i].cpu().numpy(), head="placeholder" if head is None else head.info.get("name", "?"))
    return out


def run(stack, side, **kw): return run_batch(stack[None], side[None], **kw)[0]
