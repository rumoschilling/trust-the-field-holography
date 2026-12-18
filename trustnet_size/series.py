"""Image model that gets every object and reference image separately, at full resolution ("series", BRIEF-series.md).
`inputs` turns the recorded frames into network input without losing anything: `rebuild` gets the raw images back from that input alone.
`Series`: the same small U-Net runs on every image; at every scale the images exchange features; they are combined only at the end, with learned weights per pixel.
  kind "series"  : as recorded. Nothing about drift is supplied.
  kind "shift"   : the same, but the network first predicts one shift per object image from its own features and moves the image back by it
  kind "shift2"  : "shift", and the rest of the network is also told the shift
  kind "aligned" : the object images arrive shifted back by the TRUE drift (control, impossible in practice)"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from trustnet_size import gpu
from trustnet_size.model import Block

TAU = 2 * math.pi
KINDS = ("series", "shift", "aligned")
OPTIONS = dict(post=1, fine=1, tell=0, reach=24.0, still=0, again=0)      # read when a network is built (train.build sets them): width factor of the U-Net after the combination; 0 = no exchange between images at full resolution
turn = lambda z: torch.polar(torch.ones_like(z.real), z.angle())
NUMBERS = ("object", "frame", "log mean", "log noise", "cos", "sin", "log contrast", "log scale wave", "log scale brightness", "row", "column", "log2 n", "log p_ref")


def partition(k, S):
    """Every Fourier coefficient belongs to the nearest of centre, +spot, -spot (as in gpu.features) -> share of +spot, share of the centre, far from all"""
    f = torch.fft.fftfreq(S, device=k.device) * S; wrap = lambda z: torch.remainder(z + S // 2, S) - S // 2
    dist = lambda s: torch.hypot(wrap(f[None, :, None] - s * k[:, 0, None, None]), wrap(f[None, None] - s * k[:, 1, None, None]))
    d0, dp, dm = dist(0), dist(1), dist(-1); half = torch.where(dp == dm, 0.5, 1.0)
    plus, minus = ((dp < d0) & (dp <= dm)) * half, ((dm < d0) & (dm <= dp)) * half
    return plus, 1 - plus - minus, torch.minimum(d0, torch.minimum(dp, dm)) > 18


def carrier(k, S):
    u = torch.arange(S, device=k.device) / S; a = TAU * (k[:, 0, None, None] * u[:, None] + k[:, 1, None, None] * u)
    return torch.polar(torch.ones_like(a), a)


def slide(z, s):
    """Move maps (..., S, S) by s (..., 2) pixels, exactly, in Fourier space. Real stays real."""
    f = torch.fft.fftfreq(z.shape[-1], device=z.device); a = -TAU * (s[..., 0, None, None] * f[:, None] + s[..., 1, None, None] * f)
    out = torch.fft.ifft2(torch.fft.fft2(z) * torch.polar(torch.ones_like(a), a)); return out if z.is_complex() else out.real


def inside(S, s):
    """1 where a map of width S that was moved back by s (..., 2) shows a recorded pixel, 0 where the opposite edge was wrapped around"""
    u = torch.arange(S, device=s.device); ok = lambda a: (a + 1).clamp(0, 1) * (S - a).clamp(0, 1)
    return ok(u + s[..., 0, None])[..., :, None] * ok(u + s[..., 1, None])[..., None, :]


def inputs(st, nominal, p_ref, move=None):
    """Frames (b, 2n, S, S) -> maps (b, 2n, 3, S, S): side band (real, imaginary) and brightness of every image; ref (b, 2, S, S): smooth reference phase that was
    divided out; valid (b, 2n, 1, S, S): 0 where an edge was wrapped around by `move`, else 1; num (b, 2n, 13): everything else that was divided out, and the settings. move (b, n, 2): true drift, only for "aligned"."""
    b, f, S = st.shape[:3]; n, dev = f // 2, st.device; G = torch.fft.fft2(st.float()); mean = G[:, :, 0, 0].real / S**2
    k = gpu.find_spot(G, nominal, 1); plus, mid, empty = partition(k, S)
    noise = ((G.abs()**2 * empty[:, None]).sum((2, 3)) / empty.sum((1, 2))[:, None]).sqrt() / S / mean           # rms per pixel, relative to the mean
    w = torch.fft.ifft2(G * plus[:, None]) * carrier(k, S).conj()[:, None] / mean[..., None, None]
    m = torch.fft.ifft2(G * mid[:, None]).real / mean[..., None, None] - 1
    q = torch.fft.fftfreq(S, device=dev) * S; d = torch.hypot(q[:, None], q); soft = torch.where(d <= 4, 1.0, torch.where(d < 8, 0.5 * (1 + torch.cos(math.pi * (d - 4) / 4)), 0.0))
    r = torch.fft.ifft2(torch.fft.fft2(w[:, n:]) * soft); a = r[:, 0]
    for _ in range(2): a = (r * turn((r * a.conj()[:, None]).sum((2, 3))).conj()[..., None, None]).mean(1)
    ref = turn(a); w = w * ref.conj()[:, None]; one = turn(w.sum((2, 3))); w = w * one.conj()[..., None, None]
    level = noise.square().mean(1); contrast = w[:, n:].mean((2, 3)).abs().mean(1)
    sw, sm = (contrast**2 + level * plus.mean((1, 2))).sqrt(), (0.04 + level * mid.mean((1, 2))).sqrt()
    valid = torch.ones(b, f, 1, S, S, device=dev)
    if move is not None: valid[:, :n, 0] = inside(S, move); w, m = (torch.cat([slide(z[:, :n], -move), z[:, n:]], 1) for z in (w, m))
    w, m = w / sw[:, None, None, None], m / sm[:, None, None, None]; e = lambda z: z[:, None].expand(b, f).float(); t = torch.arange(n, device=dev).repeat(2)
    num = torch.stack([(torch.arange(f, device=dev) < n).expand(b, f).float(), t.expand(b, f) / 16, mean.log() / 5, noise.log(), one.real, one.imag, e(contrast.clamp_min(1e-6).log()), e(sw.log()), e(sm.log()),
                       e(k[:, 0]) / 32, e(k[:, 1]) / 32, e(torch.full_like(p_ref, math.log2(n))) / 2, e((p_ref + 1e-3).log10()) + 1.5], 2)
    return dict(maps=torch.stack([w.real, w.imag, m], 2), ref=torch.stack([ref.real, ref.imag], 1), valid=valid, num=num)


def rebuild(x):
    """Raw images from the network input alone."""
    maps, ref, num = x["maps"], x["ref"], x["num"]; g = lambda i: num[:, :, i, None, None]
    w = torch.complex(maps[:, :, 0], maps[:, :, 1]) * g(7).exp() * torch.complex(g(4), g(5)) * torch.complex(ref[:, 0], ref[:, 1])[:, None]
    return (g(2) * 5).exp() * (1 + maps[:, :, 2] * g(8).exp() + 2 * (w * carrier((num[:, 0, 9:11] * 32).round(), maps.shape[-1])[:, None]).real)


class Res(nn.Module):
    """Two convolutions, scaled and shifted by the numbers of the image."""
    def __init__(self, c, e):
        super().__init__(); self.norm, self.film = nn.GroupNorm(4, c), nn.Linear(e, 2 * c); self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, x, e):
        s, t = self.film(e)[..., None, None].chunk(2, 1)
        return x + self.b(F.gelu(self.a(F.gelu(self.norm(x) * (1 + s) + t))))


class Share(nn.Module):
    """Exchange at the same place: every image sees the weighted mean over the object images, over the reference images, and image 0 (the truth belongs to its position)."""
    def __init__(self, c):
        super().__init__(); self.say, self.weight, self.out = nn.Conv2d(c, c, 1), nn.Conv2d(c, 1, 1), nn.Conv2d(4 * c, c, 1)

    def forward(self, x, f):
        y, w = (z.unflatten(0, (-1, f)) for z in (self.say(x), self.weight(x))); n = f // 2
        o, r = ((y[:, i] * w[:, i].softmax(1)).sum(1) for i in (slice(0, n), slice(n, f)))
        return x + self.out(torch.cat([x] + [z[:, None].expand(-1, f, -1, -1, -1).flatten(0, 1) for z in (o, r, y[:, 0])], 1))


class Pass(nn.Module):
    """No exchange"""
    def forward(self, x, f): return x


class Look(nn.Module):
    """Every place of every image can look at all places of image 0: needed to notice a shift."""
    def __init__(self, c, h):
        super().__init__(); self.h, self.n, self.q, self.kv, self.o = h, nn.LayerNorm(c), nn.Linear(c, c), nn.Linear(c, 2 * c), nn.Linear(c, c)

    def forward(self, x):                                    # b, f, places, c
        b, f, p, c = x.shape; y = self.n(x); s = lambda z: z.unflatten(-1, (self.h, -1)).transpose(1, 2)
        k, v = self.kv(y[:, 0]).chunk(2, -1)
        return x + self.o(F.scaled_dot_product_attention(s(self.q(y).flatten(1, 2)), s(k), s(v)).transpose(1, 2).flatten(2)).view(b, f, p, c)


class Shift(nn.Module):
    """One shift per object image, from the correlation of learned, smoothed features with those of image 0, then with the mean of the moved images. Never told the true drift."""
    def __init__(self, e, c=8, d=32, reach=14):
        super().__init__(); self.reach, side = reach, 2 * reach + 1
        self.line, self.bend = nn.Conv2d(3, c, 5, 2, 2), nn.Sequential(nn.Conv2d(3, 2 * c, 5, 2, 2), nn.GELU(), nn.Conv2d(2 * c, c, 3, padding=1))
        self.sharp = nn.Parameter(torch.tensor(0.0)); self.map, self.num, self.old = nn.Linear(side**2, d), nn.Linear(e, d), nn.Linear(2, d)
        self.mix = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True) for _ in range(2)); self.out = nn.Linear(d, 3)
        self.fine = nn.Linear(e, 1); nn.init.zeros_(self.fine.weight); nn.init.constant_(self.fine.bias, math.log(0.12))       # highest frequency used for comparing, per stack
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, e, n):                              # x: b*n, 3, S, S; e: b, n, e -> b, n, 2 (pixels; image 0 stays)
        with torch.autocast(x.device.type, enabled=False):
            g = (self.line(x.float()) + self.bend(x.float())).unflatten(0, (-1, n)); S = g.shape[-1]; K = self.reach
            taper = torch.hann_window(S, periodic=False, device=x.device).clamp_min(0).sqrt(); g = (g - g.mean((-1, -2), keepdim=True)) * taper[:, None] * taper
            s = torch.zeros(len(g), n, 2, device=x.device); d = torch.arange(-K, K + 1, device=x.device); yx = torch.stack(torch.meshgrid(d, d, indexing="ij"), -1).flatten(0, 1).float() * 2
            q = torch.fft.fftfreq(S, device=x.device); low = torch.exp(-(torch.hypot(q[:, None], q) / self.fine(e.float().mean(1)).exp()[..., None])**2)[:, None]
            for goal in range(2):
                h = slide(g, -s[:, :, None] / 2) if goal else g
                r = h.mean(1, keepdim=True) if goal else g[:, :1]
                c = torch.fft.ifft2((torch.fft.fft2(h) * torch.fft.fft2(r).conj()).sum(2) * low).real[:, :, d % S][..., d % S].flatten(2)
                c = (c - c.mean(2, keepdim=True)) / c.std(2, keepdim=True).clamp_min(1e-6)
                t = self.map(c) + self.num(e.float()) + self.old(s / 8)
                for m in self.mix: t = m(t)
                o = self.out(t); peak = (c * 3 * self.sharp.exp()).softmax(2) @ yx
                s = s + peak * (1 + o[..., 2:]) + o[..., :2] * 4; s = s - s[:, :1]
        return s


class Series(nn.Module):
    def __init__(self, width=16, depth=2, kind="series", mix=6, leak=0.0):
        """leak: share of the value loss's gradient that reaches the image part. It is 5 to 50 times larger than the image gradient and would drown it."""
        super().__init__(); self.leak = leak; c, e = (width, 2 * width, 3 * width, 4 * width), 4 * width; self.kind = kind
        self.num = nn.Sequential(nn.Linear(len(NUMBERS), e), nn.GELU(), nn.Linear(e, e)); self.frame = nn.Parameter(torch.randn(2, 16, e) * 0.02)
        self.shift = Shift(e) if kind in ("shift", "shift2") else None; self.tell = nn.Linear(2, e) if kind == "shift2" else None
        self.stem = nn.Conv2d(6, c[0], 3, padding=1); self.down = nn.ModuleList(nn.Conv2d(c[i], c[i + 1], 4, 2, 1) for i in range(3))
        self.enc, self.se = nn.ModuleList(Res(x, e) for x in c), nn.ModuleList(Share(x) for x in c)
        self.place = nn.Parameter(torch.randn(1, 1, 256, c[3]) * 0.02); self.deep, self.look = nn.ModuleList(Block(c[3], 4) for _ in range(depth)), nn.ModuleList(Look(c[3], 4) for _ in range(depth))
        self.up = nn.ModuleList(nn.Conv2d(c[i + 1] + c[i], c[i], 1) for i in range(3)); self.dec, self.sd = nn.ModuleList(Res(x, e) for x in c[:3]), nn.ModuleList(Share(x) for x in c[:3])
        # combination over images, then a U-Net on the combined features (runs once per stack)
        if not OPTIONS["fine"]: self.se[0] = self.sd[0] = Pass()
        w = tuple(OPTIONS["post"] * k * width for k in (2, 3, 4)); self.vote, self.join = nn.Conv2d(c[0], 4, 1), nn.Conv2d(2 * c[0] + 2, w[0], 1)
        self.down2, self.enc2 = nn.ModuleList(nn.Conv2d(w[i], w[i + 1], 4, 2, 1) for i in range(2)), nn.ModuleList(Res(x, e) for x in w)
        self.up2, self.dec2 = nn.ModuleList(nn.Conv2d(w[i + 1] + w[i], w[i], 1) for i in range(2)), nn.ModuleList(Res(x, e) for x in w[:2]); self.map = nn.Conv2d(w[0], 2, 3, padding=1)
        self.value = nn.Sequential(nn.Linear(2 * w[0] + c[3] + e + 4, e), nn.GELU(), nn.Linear(e, 3 * mix)); self.register_buffer("light", torch.zeros(mix, dtype=torch.bool), persistent=False)
        nn.init.zeros_(self.value[2].weight)
        with torch.no_grad(): self.value[2].bias.copy_(torch.cat([torch.zeros(2 * mix), torch.linspace(-4.5, 1.0, mix)]))
        self.value_ref = None                                # tell=1: the value head is told p_ref directly. Otherwise it only comes through `num`, which the image loss trains, and the image does not need p_ref
        if OPTIONS["tell"]: self.value_ref = nn.Sequential(nn.Linear(1, e), nn.GELU(), nn.Linear(e, e)); nn.init.zeros_(self.value_ref[2].weight); nn.init.zeros_(self.value_ref[2].bias)

    def forward(self, x, classical):
        """-> density of (true value - classical value), phasor map (b, 2, S, S). The classical value is only the zero point of the density."""
        maps, ref, num = x["maps"], x["ref"], x["num"]; b, f = maps.shape[:2]; n, S = f // 2, maps.shape[-1]
        side = (torch.arange(f, device=maps.device) >= n).long().expand(b, f); e = self.num(num) + self.frame[side, (num[:, :, 1] * 16).round().long()]; self.moved = None       # by frame number, not by place in memory
        x = torch.cat([maps, x["valid"], ref[:, None].expand(-1, f, -1, -1, -1)], 2)
        if self.shift is not None:                           # a moved image holds the same information as the recorded one
            s = self.moved = self.shift(maps[:, :n].flatten(0, 1), e[:, :n], n); o = slide(torch.complex(maps[:, :n, 0], maps[:, :n, 1]), -s)
            o = torch.cat([torch.stack([o.real, o.imag, slide(maps[:, :n, 2], -s), inside(S, s)], 2), x[:, :n, 4:]], 2); x = torch.cat([o, x[:, n:]], 1)
            if self.tell is not None: e = torch.cat([e[:, :n] + self.tell(s / 8), e[:, n:]], 1)
        x, e = x.flatten(0, 1).contiguous(memory_format=torch.channels_last), e.flatten(0, 1); skip = []
        with torch.autocast(x.device.type, enabled=False): x = self.stem(x.float())
        for i in range(4):
            if i: x = self.down[i - 1](x)
            x = self.se[i](self.enc[i](x, e), f); skip.append(x)
        t = x.flatten(2).transpose(1, 2).unflatten(0, (b, f)) + self.place
        for look, blk in zip(self.look, self.deep): t = blk(look(t))
        x = t.flatten(0, 1).transpose(1, 2).unflatten(2, (S // 8, S // 8)); deep = t[:, :n].mean((1, 2))
        grow = lambda conv, x, s: conv(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), s], 1))
        for i in (2, 1, 0): x = self.sd[i](self.dec[i](grow(self.up[i], x, skip[i]), e), f)
        y, w = x.unflatten(0, (b, f)).unflatten(2, (4, -1)), self.vote(x).unflatten(0, (b, f)).unsqueeze(3); g = e.unflatten(0, (b, f))[:, :n].mean(1)
        mix = lambda i: (y[:, i] * w[:, i].softmax(1)).sum(1).flatten(1, 2)
        a = self.enc2[0](self.join(torch.cat([mix(slice(0, n)), mix(slice(n, f)), ref], 1)), g); c = self.enc2[1](self.down2[0](a), g); x = self.enc2[2](self.down2[1](c), g)
        for i, s in ((1, c), (0, a)): x = self.dec2[i](grow(self.up2[i], x, s), g)
        with torch.autocast(x.device.type, enabled=False):
            x = x.float(); z = self.map(x); box = lambda v, l: v[..., 42:85, l:l + 32].mean((-1, -2))
            u = z.detach() / z.detach().norm(dim=1, keepdim=True).clamp_min(1e-6); R, L = (torch.complex(*box(u, l).unbind(1)) for l in (80, 16))
            v = torch.remainder((R * L.conj()).angle() - classical + math.pi, TAU) - math.pi          # the value read off the network's own image: mean phasors of the two boxes,
            own = gpu.measurement(gpu.unwrap2(torch.complex(u[:, 0], u[:, 1]).angle())) - classical     # and properly, as the scored value is defined: after unwrapping
            own = torch.where(own.abs() < 100, own, v); centre = own[:, None].repeat(1, self.value[2].out_features // 3); centre[:, 0] = 0     # one component stays at the classical value
            h = torch.cat([box(x, 80), box(x, 16), deep.float(), g.float(), torch.stack([torch.asinh(10 * v), torch.asinh(10 * own), R.abs(), L.abs()], 1)], 1); h = h.detach() + self.leak * (h - h.detach())
            logit, mean, logs = (self.value(h) if self.value_ref is None else self.value[2](F.gelu(self.value[0](h) + self.value_ref(num[:, 0, NUMBERS.index("log p_ref")][:, None].float())))).chunk(3, 1)
        return (logit.log_softmax(-1), torch.sinh(mean) + centre, logs.clamp(-6.5, 2.5), self.light, None), z


def step_error(z, t):
    """z turned by the best overall phase, then squared difference of neighbouring steps, |(a1 - a2) - (b1 - b2)|^2, mean over both directions (LOSS-NOTES, PLAN)."""
    a, b = torch.complex(z[:, 0], z[:, 1]), torch.complex(t[:, 0], t[:, 1]); g = (b * a.conj()).sum((1, 2)); d = a * (g / g.abs().clamp_min(1e-6))[:, None, None] - b
    return (d.diff(dim=1).abs().square().mean((1, 2)) + d.diff(dim=2).abs().square().mean((1, 2))) / 2
