"""Transformer over frames. Output: a probability density for the true scored value, so error bars and P(|error| <= 0.03) follow from it,
plus a phase map. The classical answer is the starting point; the density is for (truth - classical)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LOOKS = (2, 4, 8, 16)
NMAX = 16
TOL = 0.03


class Block(nn.Module):
    """Attention within a frame, then across frames at the same place, then an MLP."""
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q1, self.q2 = nn.Linear(d, 3 * d), nn.Linear(d, 3 * d)
        self.o1, self.o2 = nn.Linear(d, d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def att(self, x, qkv, out):
        b, t, d = x.shape
        q, k, v = qkv(x).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d))

    def forward(self, x):                      # b, frames, places, d
        b, f, p, d = x.shape
        x = x + self.att(self.n1(x).reshape(b * f, p, d), self.q1, self.o1).view(b, f, p, d)
        y = self.n2(x).transpose(1, 2).reshape(b * p, f, d)
        x = x + self.att(y, self.q2, self.o2).view(b, p, f, d).transpose(1, 2)
        return x + self.mlp(self.n3(x))


class TrustNet(nn.Module):
    def __init__(self, d=128, depth=4, heads=4, mix=6, size=128, crop=32, tokens=8, light=0, judge=0):
        super().__init__()
        self.mix, places = mix, tokens**2
        self.side, self.p, self.big = tokens, crop // tokens, size // tokens     # tokens per side, their width in the clean maps and in the image
        self.patch, self.detail = nn.Linear(3 * self.p**2, d), nn.Linear(3 * self.big**2, d)
        self.place = nn.Parameter(torch.randn(1, 1, places + 1, d) * 0.02)
        self.time = nn.Parameter(torch.randn(1, 2, NMAX, 1, d) * 0.02)      # object / reference, frame number
        self.noise = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.summary = nn.Linear(4, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, 1, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.register_buffer("light", torch.arange(mix) < (mix - 1 if light else 0), persistent=False)    # which components are Gaussian (the widest stays heavy-tailed)
        self.judge = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1)) if judge else None    # direct answer to "is the estimate within TOL?"
        self.density = nn.Linear(2 * d, 3 * mix)
        self.map = nn.Linear(2 * d, 2 * self.big**2)                # full-resolution correction to the standard reconstruction
        nn.init.zeros_(self.map.weight); nn.init.zeros_(self.map.bias)
        nn.init.zeros_(self.density.weight)
        with torch.no_grad():                  # start as a broad mixture around the classical answer
            self.density.bias.copy_(torch.cat([torch.zeros(2 * mix), torch.linspace(-4.5, 1.0, mix)]))

    def forward(self, x, full, noise, classical, standard, p_ref):
        """x: b, 2n, 3, 32, 32 (n object, n reference frames), the clean low-resolution maps. full: b, 2n, 3, 128, 128, everything in the image. classical: the answer at this look.
        p_ref: b, how common bad references are assumed to be (0 to 1)."""
        b, f = x.shape[:2]
        n = f // 2
        t = F.pixel_unshuffle(x.flatten(0, 1), self.p).flatten(2).transpose(1, 2).view(b, f, -1, 3 * self.p**2)
        t = self.patch(t) + self.detail(F.pixel_unshuffle(full.flatten(0, 1), self.big).flatten(2).transpose(1, 2)).view(b, f, t.shape[2], -1)
        c = self.cls.expand(b, f, 1, -1) + self.summary(torch.stack(
            [torch.asinh(classical * 3), torch.sin(classical), torch.full_like(classical, math.log2(n) - 2),
             (p_ref + 1e-3).log10() + 1.5], -1))[:, None, None]
        t = torch.cat([c, t], 2) + self.place + self.time[:, :, :n].flatten(1, 2) + self.noise(noise[:, :, None, None] + 2)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)
        t = torch.cat([t[:, :n].mean(1), t[:, n:].mean(1)], -1)      # object and reference summaries
        logit, mean, logs = self.density(t[:, 0]).float().chunk(3, -1)
        z = F.pixel_shuffle(self.map(t[:, 1:]).transpose(1, 2).reshape(b, -1, self.side, self.side).float(), self.big) + standard
        return (logit.log_softmax(-1), torch.sinh(mean), logs.clamp(-6.5, 2.5), self.light, self.judge(t[:, 0]).float()[:, 0] if self.judge else None), z


def nll(dist, r):
    """Mixture of Student-t (3 dof) and, if switched on, Gaussian components."""
    w, m, s, light = dist[:4]
    u = (r[:, None] - m) * torch.exp(-s)
    const = math.lgamma(2.0) - math.lgamma(1.5) - 0.5 * math.log(3 * math.pi)
    return -torch.logsumexp(w - s + torch.where(light, -0.5 * u * u - 0.5 * math.log(2 * math.pi), const - 2 * torch.log1p(u * u / 3)), -1)


def cdf(dist, r):
    """r: b, k -> P(residual <= r)"""
    w, m, s, light = dist[:4]
    u = (r[..., None] - m[:, None]) * torch.exp(-s)[:, None]
    v = u / math.sqrt(3)
    return (w.exp()[:, None] * torch.where(light, 0.5 * (1 + torch.erf(u / math.sqrt(2))), 0.5 + (torch.atan(v) + v / (1 + v * v)) / math.pi)).sum(-1)


def best(dist):
    """Centre of the most probable +-TOL window, and its probability."""
    m = dist[1]
    cand = (m[:, :, None] + torch.linspace(-0.06, 0.06, 13, device=m.device)).flatten(1)
    prob, i = (cdf(dist, cand + TOL) - cdf(dist, cand - TOL)).max(1)
    return cand.gather(1, i[:, None])[:, 0], prob


def summarise(dist, steps=40):
    """Best estimate, its probability, and the central 95% interval with the median."""
    est, prob = best(dist)
    q = []
    for target in (0.025, 0.5, 0.975):
        lo, hi = torch.full_like(prob, -200.0), torch.full_like(prob, 200.0)
        for _ in range(steps):
            mid = (lo + hi) / 2
            below = cdf(dist, mid[:, None])[:, 0] < target
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        q.append((lo + hi) / 2)
    return est, prob, q[0], q[1], q[2]


def map_loss(z, target, x, n):
    """Squared error of the phasor map after the best global phase (the phase offset is arbitrary)."""
    a, b = torch.complex(z[:, 0], z[:, 1]), torch.complex(target[:, 0], target[:, 1])
    g = (b * a.conj()).sum((1, 2))
    g = g / g.abs().clamp_min(1e-6)
    return (a * g[:, None, None] - b).abs().square().mean((1, 2))
