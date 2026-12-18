"""`Series` (series.py) with another way to find the drift: all object images are compared together along smooth paths, then moved back by the path found.
`Align` tries many paths "image 0 to last image". For each it moves all images back, adds them up and asks how much stronger than noise the sum is. Learned: how much each
spatial frequency counts and how much "no shift" is preferred, both from the numbers of the stack (noise, contrast, ...). The answer is the mean over all paths, weighted by
their probability: at weak signal no path stands out and the mean stays near "no shift". Never told the true drift; trained only through the image loss.
`Series2` gives the moved images (exact Fourier shift, nothing lost), the shift, its uncertainty and a map of wrapped borders to the network of series.py, without its `Look`."""
import math
import torch
import torch.nn as nn
from trustnet_size.series import NUMBERS, OPTIONS, TAU, Series, inside, slide, turn

FRAME, NOISE, WAVE, BRIGHT = (NUMBERS.index(k) for k in ("frame", "log noise", "log scale wave", "log scale brightness"))

MESH = 32                                                    # coarse grid on which the sum of the moved images is judged; more than 2 x the highest frequency compared


def disc(radius, step):
    """Points (m, 2) of a square grid inside a circle, the centre included"""
    k = int(radius / step + 1e-6); g = torch.arange(-k, k + 1) * float(step); p = torch.cartesian_prod(g, g); return p[p.norm(dim=1) <= radius + 1e-6]


class Align(nn.Module):
    KNOTS = 6                                                # learned weights per frequency: values at 6 radii, straight lines in between
    ROUNDS = ((24.0, 3.0, 8), (3.0, 1.0, 12), (1.0, 1 / 3, 12))   # (reach in px, step in px, highest frequency compared): coarse, then finer around the answer
    BEND = (0.0, 0.2, 0.4)                                   # paths: straight line, speed constant or falling

    def __init__(self, hidden=16, edge=32):
        super().__init__(); self.edge, top = edge, max(r[2] for r in self.ROUNDS)
        self.read = nn.Sequential(nn.Linear(len(NUMBERS), hidden), nn.GELU(), nn.Linear(hidden, 2 * self.KNOTS + 1))
        nn.init.zeros_(self.read[2].weight)
        with torch.no_grad(): self.read[2].bias.copy_(torch.cat([torch.linspace(-0.5, -3.0, self.KNOTS).repeat(2), torch.zeros(1)]))
        q = disc(top, 1); self.register_buffer("q", q[q.norm(dim=1).argsort(stable=True)], persistent=False)         # centre first, then outwards
        for i, (reach, step, _) in enumerate(self.ROUNDS):
            if i == 0: reach = OPTIONS.get("reach", reach)                                                          # how far the first round looks (px); weights do not depend on it
            self.register_buffer(f"grid{i}", disc(reach, step), persistent=False)
        self.register_buffer("bend", torch.tensor(self.BEND), persistent=False); self.register_buffer("rest0", disc(15.0, 3.0), persistent=False)      # rest0: how far `again` looks around the path found
        # still=1: the averaged reference is divided out of all object images, so its noise (phase only, up to 8 bins) is the same in all of them and does not move: without `rest` it pulls every shift towards zero
        # again=k: k more passes. The score compares images whose window stands still while the specimen moves, which makes every path too short (even without noise: 6 % for particles, half for slopes; size256check/why_terms.py).
        # So: move the images back by the path found, cut all with one window that is fixed to the specimen, look for what is left, add it. Each pass leaves only the same share of the rest.
        self.again = OPTIONS.get("again", 0)
        self.still = OPTIONS.get("still", 0); key = {tuple(v): j for j, v in enumerate(self.q.long().tolist())}; self.register_buffer("minus", torch.tensor([key[-a, -b] for a, b in self.q.long().tolist()]), persistent=False)

    def rest(self, G):
        """Share of the resting part to take out per frequency: n images with noise 1 and a common part of variance 1/n -> 1/2 of the mean, where the reference was smoothed (series.inputs: full to 4 bins, zero at 8)"""
        d = self.q[:G.shape[-1]].norm(dim=1); h2 = torch.where(d <= 4, 1.0, torch.where(d < 8, 0.5 * (1 + torch.cos(math.pi * (d - 4) / 4)), 0.0)).square(); return torch.where(d > 0, h2 / (1 + h2), 0.0)

    def fade(self, y, S): return (math.pi / 2 * (torch.minimum(y + 0.5, S - 0.5 - y) / self.edge).clamp(0, 1)).sin().square()

    def spectra(self, maps, num, fade=None):
        """Low frequencies of wave and brightness of every object image, in units of their noise: b, n, 2, Q. The mean is taken out before the edges are faded, else the fade itself is compared."""
        S = maps.shape[-1]; z = torch.stack([torch.complex(maps[:, :, 0], maps[:, :, 1]), torch.complex(maps[:, :, 2], maps[:, :, 2] * 0)], 2)
        if fade is not None:                                  # fade (b, 1, 1, S, S): window of `again`, mean taken inside it
            i = self.q.long() % S; full = fade.sum((-1, -2), keepdim=True); mean = (z * fade).sum((-1, -2), keepdim=True) / full; G = torch.fft.fft2((z - mean) * fade)[..., i[:, 0], i[:, 1]]
            G = torch.cat([mean[..., 0] * full[..., 0], G[..., 1:]], -1); return G * (num[:, :, [WAVE, BRIGHT]] - num[:, :, [NOISE]]).exp()[..., None] / fade.square().sum((-1, -2), keepdim=True)[..., 0].sqrt()
        fade = self.fade(torch.arange(S, device=maps.device), S); fade = fade[:, None] * fade
        mean = z.mean((-1, -2), keepdim=True); i = self.q.long() % S; G = torch.fft.fft2((z - mean) * fade)[..., i[:, 0], i[:, 1]]
        G = torch.cat([mean[..., 0] * fade.sum(), G[..., 1:]], -1)
        return G * (num[:, :, [WAVE, BRIGHT]] - num[:, :, [NOISE]]).exp()[..., None] / fade.square().sum().sqrt()

    def follow(self, maps, s):
        """Images moved back by s (b, n, 2), and the window all of them cover, faded over `edge` px at its rim"""
        S = maps.shape[-1]; at = torch.arange(S, device=maps.device, dtype=s.dtype); low, high = (-s).amax(1), S - 1 + (-s).amin(1)       # covered by all: low .. high, per axis
        y = torch.minimum(at - low[..., None] + 0.5, high[..., None] + 0.5 - at); w = (math.pi / 2 * (y / self.edge).clamp(0, 1)).sin().square() + 1e-6; w = w[:, 0, :, None] * w[:, 1, None]
        z = slide(torch.complex(maps[:, :, 0], maps[:, :, 1]), -s); return torch.stack([z.real, z.imag, slide(maps[:, :, 2], -s)], 2), w[:, None, None]

    def forward(self, maps, num):
        """maps (b, n, 3, S, S), num (b, n, numbers) of the object images -> shift (b, n, 2) px, uncertainty (b, n) px, phase (b, n) complex that makes the images agree"""
        with torch.autocast(maps.device.type, enabled=False):
            maps, num = maps.float(), num.float(); n, S = maps.shape[1], maps.shape[-1]; G = self.spectra(maps, num)
            t = num[:, :, FRAME]; t = t - t.amin(1, keepdim=True); u = t / t.amax(1, keepdim=True); hook = torch.nn.functional.one_hot(t.argmin(1), n).to(G.dtype)      # 0 = first image, 1 = last
            say = self.read(num.mean(1)); rad = self.q.norm(dim=1); k = rad / rad[-1] * (self.KNOTS - 1); lo = k.long().clamp(max=self.KNOTS - 2)
            w = say[:, :-1].unflatten(1, (2, -1)); w = (w[..., lo] + (w[..., lo + 1] - w[..., lo]) * (k - lo)).exp() * torch.tensor([[1.0], [0.5]], device=k.device)     # b, 2, Q
            shy = nn.functional.softplus(say[:, -1:] + 1.85); D = torch.zeros(len(G), 2, device=k.device)
            for i, (reach, step, top) in enumerate(self.ROUNDS):
                m = int((rad <= top).sum()); bend = self.bend if i else self.bend[1:2]; d = (D[:, None] + getattr(self, f"grid{i}"))[:, :, None].expand(-1, -1, len(bend), -1).flatten(1, 2); c = bend.repeat(d.shape[1] // len(bend))
                path = d[:, :, None] * (u[:, None] + c[:, None] * (u * (1 - u))[:, None])[..., None]                  # b, paths, n, 2
                E, turns = self.strength(G[..., :m], w[..., :m], path, self.q[:m] / S, hook, S)
                p = (E - shy * (1 + d.square().sum(2)).log()).softmax(1); s = (p[..., None, None] * path).sum(1); D = (p[..., None] * d).sum(1)
                if not i: wide = (p * (d - D[:, None]).square().sum(2)).sum(1).clamp_min(1e-6).sqrt()
            best = p.argmax(1); a = turns[torch.arange(len(p), device=p.device), best]
            for _ in range(self.again):
                old, far = s.detach(), D.detach(); moved, window = self.follow(maps, old); G = self.spectra(moved, num, window); D = torch.zeros_like(far)
                for i, (reach, step, top) in enumerate(self.ROUNDS):
                    m = int((rad <= top).sum()); bend = self.bend if i else self.bend[1:2]; d = (D[:, None] + (self.rest0 if i == 0 else getattr(self, f"grid{i}")))[:, :, None].expand(-1, -1, len(bend), -1).flatten(1, 2); c = bend.repeat(d.shape[1] // len(bend))
                    path = d[:, :, None] * (u[:, None] + c[:, None] * (u * (1 - u))[:, None])[..., None] if i else d[:, :, None] * u[:, None, :, None]          # what is left: first along the path found, then bent as well
                    E, turns = self.strength(G[..., :m], w[..., :m], path, self.q[:m] / S, hook, S, 1); p = (E - shy * (1 + (far[:, None] + d).square().sum(2)).log()).softmax(1); ds = (p[..., None, None] * path).sum(1); D = (p[..., None] * d).sum(1)
                s = old + ds; D = far + D; a = turns[torch.arange(len(p), device=p.device), p.argmax(1)]
            return s, wide[:, None] * u, a

    def strength(self, G, w, path, f, hook, S, flatly=0):
        """How far the sum of all moved images stands out from noise (log likelihood ratio, up to a constant) for every path; the phase of each image is free.
        The edges stay where they are while the specimen moves: without dividing by the number of images at each place the shifts come out too short."""
        a = TAU * (path @ f.T); left = None
        if self.still:                                       # best weights for a moving specimen on top of a resting phase error of known strength, instead of for independent noise alone
            r = self.rest(G); M = G[:, :, 0].mean(1); M = (M - M[:, self.minus[:len(f)]].conj()) / 2; G = torch.stack([G[:, :, 0] - r * M[:, None], G[:, :, 1]], 2); left = 1 - r / 2 * torch.polar(torch.ones_like(a), a).mean(2).abs().square()
        A = G[:, None] * torch.polar(torch.ones_like(a), a)[:, :, :, None]                    # b, paths, n, 2, Q
        wave, flat = A[..., 0, :], A[..., 1, :]
        with torch.no_grad():
            m = torch.einsum("bn,bhnq->bhq", hook, wave)                                                              # start from the first image
            for _ in range(3): one = turn(torch.einsum("bhnq,bhq,bq->bhn", wave, m.conj(), w[:, 0].to(m.dtype))); m = torch.einsum("bhnq,bhn->bhq", wave, one.conj())
            one = one * turn(m[..., 0])[..., None]                                                                    # overall phase: mean of the summed wave is real
        # on a coarse grid: |sum of the moved images|^2 / number of images that cover the place (+ a fifth, else the empty rim is blown up)
        at = torch.arange(MESH, device=f.device) / MESH + path[..., None] / S; c = self.fade(torch.remainder(at, 1) * S, S); c = torch.einsum("bhny,bhnx->bhyx", c[..., 0, :], c[..., 1, :]) + 0.2 * path.shape[2]
        if flatly: c = torch.full_like(c, float(path.shape[2]))                                                  # again: the window moves with the specimen, so every place is covered equally
        i = self.q[:len(f)].long() % MESH; E = 0
        for m, v in ((torch.einsum("bhnq,bhn->bhq", wave, one.conj()), w[:, 0]), (flat.sum(2), w[:, 1])):
            if left is not None: m, left = m / left.sqrt(), None                                                      # the wave (first) only
            v = torch.cat([v[:, :1] * 0, v[:, 1:].sqrt()], 1); z = torch.zeros(*m.shape[:2], MESH, MESH, dtype=m.dtype, device=f.device); z[:, :, i[:, 0], i[:, 1]] = m * v[:, None]
            E = E + (torch.fft.ifft2(z, norm="ortho").abs().square() / c).sum((2, 3))
        return E, one


class Series2(Series):
    """Same call and outputs as `Series`. width = the only size knob."""
    def __init__(self, width=16, depth=2, mix=6, leak=0.0):
        super().__init__(width, depth, "series", mix, leak=leak); e = 4 * width; self.kind = "series2"; self.align = Align()
        self.num = nn.Sequential(nn.Linear(len(NUMBERS) + 5, e), nn.GELU(), nn.Linear(e, e))                          # + shift (2), its uncertainty, phase (2)
        self.look = nn.ModuleList(nn.Identity() for _ in range(depth))
        del self.frame; self.register_buffer("frame", torch.zeros(2, 16, e), persistent=False)                        # the frame number is among the numbers: the order in memory must not matter

    def forward(self, x, classical):
        maps, valid, num = x["maps"], x["valid"], x["num"]; n = maps.shape[1] // 2; s, wide, a = self.align(maps[:, :n], num[:, :n])
        w = slide(torch.complex(maps[:, :n, 0].float(), maps[:, :n, 1].float()), -s) * a.conj()[..., None, None]
        o = torch.stack([w.real, w.imag, slide(maps[:, :n, 2].float(), -s)], 2); v = valid[:, :n] * inside(maps.shape[-1], s)[:, :, None]
        more = torch.cat([s / 8, wide[..., None] / 8, a.real[..., None], a.imag[..., None]], 2); more = torch.cat([more, torch.zeros_like(more)], 1)
        out = super().forward({**x, "maps": torch.cat([o, maps[:, n:]], 1), "valid": torch.cat([v, valid[:, n:]], 1), "num": torch.cat([num, more], 2)}, classical)
        self.moved = s; return out
