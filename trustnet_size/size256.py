"""128 against 256 px (BRIEF-size256.md). Own file: train.py and series2.py are not touched, they are patched inside this process only.
  size256.py train ARGS          as train.py, with --arms B128,B256 (or A128,A256): both sizes side by side on the same images, net `Series2S`.
                                 B128 = central 128 tile of the 256 recording, B256 = all of it; the 256 arm is trained on the whole 256 image (truth known everywhere).
  size256.py judge CKPT[,CKPT2] N --view B [--ns 16,4] [--first 2050000] [--out FILE]
                                 every network of the checkpoints on N fresh 256 scenes, by every way of using it (see METHODS), plus the classical workflow.
  size256.py speed               time per training step at 128 and 256 (forward + backward, network only).
Ways of using a network on a 256 image (`use`): crop = central 128 only; tiles = overlapping 128 tiles, each aligned by itself, stitched with smooth weights;
tiles1 = the same tiles, all given the drift path that Align finds on the whole 256 image; direct = the whole image at once (place embedding interpolated
16 x 16 -> 32 x 32 unless trained at 256); *_true = given the true drift instead of Align's (reference, impossible in practice).
Scored: phase rmse and gradient rmse on the central 128 region (outer 8 px left out, as judge_series.py) and on the whole 256 image (outer 8 px left out)."""
import argparse, contextlib, copy, math, os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # as train.py, before torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from trustnet_size import gpu, scenes, series, series2, specimens, train
from trustnet_size.series2 import FRAME
from trustnet import classical as workflow
import trustnet.gpu as tgpu

turn = series.turn
T128 = 128


# ------------------------------------------------------------------ inputs at any size
def inputs(st, nom, pr, move=None, unit=1.0):
    """series.inputs for any image size. The carrier numbers (row, column) are given in cycles per 128 px, i.e. they keep meaning "stripe period in px";
    unit: the spot search ignores the centre out to 16 x unit bins (series.inputs: 16; 0.5 for wide stripes in a 128 tile)."""
    S = st.shape[-1]; orig = gpu.find_spot
    if unit != 1.0: gpu.find_spot = lambda G, side, u: orig(G, side, unit)
    try: x = series.inputs(st, nom, pr, move)
    finally: gpu.find_spot = orig
    if S != T128: x["num"] = x["num"].clone(); x["num"][..., 9:11] *= T128 / S
    return x


def grow(place, g):
    """place (1, 1, k*k, c) on a k x k grid -> (1, 1, g*g, c), bilinear"""
    c = place.shape[-1]; k = math.isqrt(place.shape[2]); p = place.reshape(1, k, k, c).permute(0, 3, 1, 2)
    return F.interpolate(p, size=(g, g), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(1, 1, g * g, c)


class Given(nn.Module):
    """Stands in for `Align`: the drift (b, n, 2) and its uncertainty (b, n) come from outside; the constant phase of each image (which makes the moved
    images agree) is found on this image exactly as Align does it for its chosen path (Align.strength with this one path, finest round)."""
    def __init__(self, align, s, wide):
        super().__init__(); object.__setattr__(self, "inner", align); self.s, self.wide = s, wide

    def forward(self, maps, num):
        al = self.inner
        with torch.autocast(maps.device.type, enabled=False):
            maps, num = maps.float(), num.float(); n, S = maps.shape[1], maps.shape[-1]; G = al.spectra(maps, num)
            t = num[:, :, FRAME]; t = t - t.amin(1, keepdim=True); hook = F.one_hot(t.argmin(1), n).to(G.dtype)
            say = al.read(num.mean(1)); rad = al.q.norm(dim=1); k = rad / rad[-1] * (al.KNOTS - 1); lo = k.long().clamp(max=al.KNOTS - 2)
            w = say[:, :-1].unflatten(1, (2, -1)); w = (w[..., lo] + (w[..., lo + 1] - w[..., lo]) * (k - lo)).exp() * torch.tensor([[1.0], [0.5]], device=k.device)
            m = int((rad <= al.ROUNDS[-1][2]).sum()); _, turns = al.strength(G[..., :m], w[..., :m], self.s[:, None].float(), al.q[:m] / S, hook, S)
            return self.s.float(), self.wide.float(), turns[:, 0]


class Series2S(series2.Series2):
    """Series2 for 128 and 256 px: a second place embedding for the 32 x 32 grid of a 256 image (`place2`, starts as the 16 x 16 one interpolated,
    no random numbers used, so a 128 network is bit-identical to Series2). Other sizes: `place` interpolated. `given`: (shift, uncertainty) from outside."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.place2 = nn.Parameter(grow(self.place.detach(), 32).clone()); self.given = None

    def forward(self, x, classical):
        g = x["maps"].shape[-1] // 8; keep_p, keep_a = self._parameters["place"], self._modules["align"]
        if g != 16: self._parameters["place"] = (self.place2 if g == 32 else grow(self.place2, g)) if self.trained256 else grow(keep_p, g)       # larger images: stretch the embedding the network was trained with
        if self.given is not None: self._modules["align"] = Given(keep_a, *self.given)
        try: return super().forward(x, classical)
        finally: self._parameters["place"], self._modules["align"] = keep_p, keep_a

    trained256 = True

    def load_state_dict(self, sd, *a, **k):                  # weights of a plain Series2 (--start): the 32 x 32 place embedding begins as the 16 x 16 one interpolated
        return super().load_state_dict(sd if "place2" in sd else {**sd, "place2": grow(sd["place"], 32)}, *a, **k)


def build(w):
    series.OPTIONS.update(post=w.post, fine=w.fine, tell=getattr(w, "tell", 0), reach=getattr(w, "reach", 24.0), still=getattr(w, "still", 0), again=getattr(w, "again", 0)); return Series2S(w.width, w.depth, leak=w.leak)


def locate(path):
    """The path itself, or, on Kaggle, the file of that name in a dataset under /kaggle/input"""
    if Path(path).exists(): return path
    found = sorted(Path("/kaggle/input").glob(f"**/{Path(path).name}")); assert found, f"{path} not found"; print("checkpoint", found[0], flush=True); return found[0]


def load(path, dev):
    """{name: (net, size it was trained at)} from a train.py checkpoint (with --models or with --arms)."""
    path = locate(path)
    c = torch.load(path, map_location=dev, weights_only=False); a = c["args"]; out = {}
    own = {m: dict(o.split("=") for o in r.split(",") if o) for m, _, r in (w.partition(":") for w in a["models"].split(";") if w)} if a.get("models") else {m: {} for m in a["arms"].split(",")}
    for m, o in own.items():
        w = argparse.Namespace(**{"leak": 0.0, "post": 1, "fine": 1, **a, **{k: type(a[k])(x) for k, x in o.items()}}); assert w.kind == "series2", w.kind
        net = build(w).to(dev).eval(); sd = c["model"][m]; size = gpu.VIEWS[a["arms"] if a.get("models") else m].size
        if "place2" not in sd: sd = {**sd, "place2": grow(sd["place"], 32)}
        net.load_state_dict(sd); net.trained256 = size == 256; out[m] = (net, size)
    return out


# ------------------------------------------------------------------ running a network on an image of any size
def amp():
    a = os.environ.get("SIZE256_AMP", "fp32")
    return contextlib.nullcontext() if a == "fp32" else torch.autocast("cuda" if torch.cuda.is_available() else "cpu", torch.float16 if a == "fp16" else torch.bfloat16)


@torch.no_grad()
def run(net, st, nom, given=None, chunk=8, unit=1.0):
    """frames (b, 2n, S, S) -> complex map (b, S, S), shift found (b, n, 2) (None if given). Runs `chunk` stacks of 128 px at a time (fewer at larger S)."""
    b, S = len(st), st.shape[-1]; per = max(1, chunk * T128**2 // S**2); zs, ss = [], []
    for i in range(0, b, per):
        j = slice(i, i + per); x = inputs(st[j], nom[j], torch.zeros(len(st[j]), device=st.device), unit=unit)
        net.given = None if given is None else tuple(g[j] for g in given)
        try:
            with amp(): _, z = net(x, torch.zeros(len(st[j]), device=st.device))
        finally: net.given = None
        zs.append(torch.complex(z[:, 0].float(), z[:, 1].float())); ss.append(net.moved.float())
    return torch.cat(zs), torch.cat(ss)


@torch.no_grad()
def align_whole(net, st, nom, unit=1.0):
    """Align of the network on the whole image: shift (b, n, 2), uncertainty (b, n)"""
    x = inputs(st, nom, torch.zeros(len(st), device=st.device), unit=unit); n = x["maps"].shape[1] // 2
    s, wide, _ = net.align(x["maps"][:, :n], x["num"][:, :n]); return s, wide


def places(S, T=T128, stride=64):
    k = math.ceil((S - T) / stride) + 1; p = np.round(np.linspace(0, S - T, k)).astype(int) if k > 1 else np.array([0]); return [(int(y), int(x)) for y in p for x in p]


def stitch(zs, pos, S, T=T128):
    """Tiles zs (k, b, T, T) complex at places pos -> (b, S, S). Weight sin^2 across each tile (sums to 1 where two tiles overlap by half); every tile is turned
    by one constant phase to agree with what is already laid, starting from the tile nearest the centre."""
    dev = zs.device; win = torch.sin(math.pi * (torch.arange(T, device=dev) + 0.5) / T).square(); W = win[:, None] * win
    acc = torch.zeros(zs.shape[1], S, S, dtype=zs.dtype, device=dev); wsum = torch.zeros(S, S, device=dev)
    for i in sorted(range(len(pos)), key=lambda i: (pos[i][0] + T / 2 - S / 2)**2 + (pos[i][1] + T / 2 - S / 2)**2):
        (y, x), z = pos[i], zs[i]
        if wsum.max() > 0: z = z * turn((z * acc[:, y:y + T, x:x + T].conj() * W).sum((1, 2))).conj()[:, None, None]
        acc[:, y:y + T, x:x + T] += z * W; wsum[y:y + T, x:x + T] += W
    return acc / wsum.clamp_min(1e-30)


def tiles(net, st, nom, given=None, chunk=8, unit=1.0, T=T128, stride=64):
    """(a) given=None: every tile aligned by itself; (b) given = (shift, uncertainty) of the whole image, passed to every tile"""
    S = st.shape[-1]; pos = places(S, T, stride); b = len(st)
    cut = torch.cat([st[..., y:y + T, x:x + T] for y, x in pos]); nm = nom.repeat(len(pos), 1)
    g = None if given is None else tuple(v.repeat(len(pos), *[1] * (v.dim() - 1)) for v in given)
    z, s = run(net, cut, nm, g, chunk, unit); return stitch(z.unflatten(0, (len(pos), b)), pos, S, T), s.unflatten(0, (len(pos), b))


# ------------------------------------------------------------------ scenes with the whole truth
def stacks(d, n, cam, dev, gen, p_ref, turn_=0, flip=False, off=(), drift=0.0, settings=None, signal=0.0, path=(), walk=0, mix=0.0, mix_seed=0, made=None):
    """made: (phase, amplitude, glow) on the canvas instead of the simulator's specimens. train.stacks with the same random numbers; returns the truth over the whole recorded image (train.stacks: only the judged field) as 7th value."""
    ph, am = scenes.raster(d, cam.size, cam.margin, dev, gen); glow = None
    if turn_: ph, am = torch.rot90(ph, turn_, (1, 2)), torch.rot90(am, turn_, (1, 2))
    if flip: ph, am = ph.flip(2), am.flip(2)
    if mix: ph, am, glow, _ = specimens.vary(ph, am, mix, torch.Generator(dev).manual_seed(mix_seed))
    if made is not None: ph, am, glow = made
    c = train.switch_off(gpu.draw(len(ph), n, d["px"].to(dev), dev, cam, gen, p_ref, walk=bool(walk)), off, cam)
    if drift: train.more_drift(c, drift, gen)
    if path: train.other_path(c, *path)
    if signal: c["counts"] = signal / c["visibility"]**2
    if settings is not None: settings.update(c, move=(torch.linalg.inv(c["back"])[:, None] @ c["shift"][..., None])[..., 0])
    r = cam.margin + cam.rim; t = ph[:, r:r + cam.field, r:r + cam.field]; whole = ph[:, cam.margin:cam.margin + cam.size, cam.margin:cam.margin + cam.size]
    if settings is not None: settings["canvas"], settings["log_am"] = ph, am.clamp_min(1e-6).log()
    return gpu.image(ph, am, c, cam, gen=gen, glow=glow), c["nominal"], gpu.measurement(t), t, c["shift"], train.ideal(c, am, cam, n), whole


def on_detector(z, c, cam):
    """A map on the canvas (b, n, n) as the camera sees it at the position of image 0: stretched by the stigmator exactly as gpu.image does it (b, size, size)"""
    m = slice(cam.margin, cam.margin + cam.size); r = torch.arange(cam.size, device=z.device) - (cam.size - 1) / 2
    pos = torch.einsum("bij,yxj->byxi", c["back"], torch.stack(torch.meshgrid(r, r, indexing="ij"), -1)) / (cam.canvas / 2)
    warped = F.grid_sample(z[:, None].float(), pos.flip(-1), mode="bicubic", align_corners=False)[:, 0]
    still = ((c["back"] - torch.eye(2, device=z.device)).abs().amax((1, 2)) < 1e-9)[:, None, None]; return torch.where(still, z[:, m, m], warped)


def large(b, cam, dev, gen, wide=(150.0, 200.0), dark=(0.3, 1.0)):
    """One object per scene, `wide` px across at its widest, wholly inside the image: polygon (3 to 8 uneven sides) or ellipse, with a bevelled, soft or domed edge, on a thin film.
    dark = range of the amplitude where the object is thickest. Phase 1 to 15 rad up or down, at most 0.6 rad/px; darkness independent of it; as specimens.vary, but with the width measured and set. -> phase, amplitude, glow, distance to the outline (px, negative inside)"""
    n = cam.canvas; U = lambda lo=0.0, hi=1.0: lo + (hi - lo) * torch.rand(b, device=dev, generator=gen); L = lambda lo, hi: torch.exp(U(math.log(lo), math.log(hi))); w = lambda v: v[:, None, None]
    sides, turn_, far = torch.randint(3, 9, (b,), device=dev, generator=gen), U(0, 2 * math.pi), [U(0.7, 1.2) for _ in range(8)]; c, ell = U(0.5, 1), U() < 0.4; goal = U(*wide); oy, ox = U(-1, 1), U(-1, 1)
    u = torch.arange(n, device=dev) - (n - 1) / 2; y, x = u[None, :, None], u[None, None, :]

    def outline(R, cy, cx):
        Y, X = y - w(cy), x - w(cx); out = torch.full((b, n, n), -torch.inf, device=dev)
        for s in range(8): t = turn_ + 2 * math.pi * s / sides; out = torch.where(w(s < sides), torch.maximum(out, X * w(t.cos()) + Y * w(t.sin()) - w(R * far[s])), out)
        a, e = X * w(turn_.cos()) + Y * w(turn_.sin()), -X * w(turn_.sin()) + Y * w(turn_.cos()); return torch.where(w(ell), (torch.hypot(a, e / w(c)) - w(R)) * w(c.sqrt()), out)

    def span(out, k):                                        # extent and middle of the object along direction k (rad)
        p = (y * math.sin(k) + x * math.cos(k)).expand(b, n, n); hi, lo = torch.where(out < 0, p, -torch.inf).amax((1, 2)), torch.where(out < 0, p, torch.inf).amin((1, 2)); return hi - lo + 1, (hi + lo) / 2
    R, zero = torch.full((b,), 35.0, device=dev), torch.zeros(b, device=dev); first = outline(R, zero, zero); size = torch.stack([span(first, math.pi * k / 16)[0] for k in range(16)]).amax(0); grow_ = goal / size
    (h, my), (v, mx) = span(first, math.pi / 2), span(first, 0.0); R = R * grow_; room = lambda q: ((cam.size - q * grow_) / 2 - 4).clamp_min(0)
    out = outline(R, oy * room(h) - my * grow_, ox * room(v) - mx * grow_); width = (R * L(0.1, 1)).clamp_min(5); t = (-out / w(width)).clamp(0, 1); form = torch.randint(0, 3, (b,), device=dev, generator=gen)
    t = torch.where(w(form == 0), t, torch.where(w(form == 1), t * t * (3 - 2 * t), 1 - (1 - t)**2)); most = 0.6 * width * c.sqrt() / torch.tensor([1.0, 1.5, 2.0], device=dev)[form]
    tex = scenes.blur_wrap(torch.randn(b, n, n, device=dev, generator=gen), U(1, 6)); ph = w(torch.minimum(L(1, 15), most)) * t + w(U(0, 0.1)) * tex / tex.std((1, 2), keepdim=True)
    am = torch.exp(w(L(*dark).log()) * (t * w(L(1, 4))).clamp(0, 1)) * w(U(0.75, 1)); ph = ph * w(torch.where(U() < 0.5, -1.0, 1.0)); true = am**w(1 - U(0, 0.6) * (U() < 0.7)); return ph, am, true**2 - am**2, out


# ------------------------------------------------------------------ classical workflow at 256
@contextlib.contextmanager
def classical_at(S, pad=0, again=0):
    """trustnet/classical.py is written for 128 px (module constants); here the constants are set for S. Lengths in bins stay as written (filter widths are refit).
    again=k: k more passes of the shift search on the images moved back by the shift found, cut with one window that all of them cover (the same correction as `again` in series2.Align: a window that stands still makes the paths too short)."""
    keep = workflow.S, workflow.PAD, tgpu.SIZE, workflow.taper.__defaults__; first = workflow.estimate_shift

    def more(o, *a, **k):
        s, info = first(o, *a, **k); at = torch.arange(S, device=o.device, dtype=torch.float32)
        for _ in range(again):
            y = torch.minimum(at + s.amin(1)[..., None] + 0.5, S - 0.5 - at - s.amax(1)[..., None]); w = (math.pi / 2 * (y / 20).clamp(0, 1)).sin().square() + 1e-6; w = (w[:, 0, :, None] * w[:, 1, None])[:, None].to(o.real.dtype)
            z = series.slide(o, -s.to(o.real.dtype)); m = (z * w).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True); s = s + first(m + (z - m) * w, *a, **k)[0].to(s.dtype)
        return s, info
    if again: workflow.estimate_shift = more
    workflow.S, workflow.PAD, tgpu.SIZE, workflow.taper.__defaults__ = S, pad or S * 160 // 128, S, (S, 0); workflow._P.clear()
    try: yield
    finally: workflow.estimate_shift = first; workflow.S, workflow.PAD, tgpu.SIZE, workflow.taper.__defaults__ = keep; workflow._P.clear()


def classical(st, nom, o, pad=0):
    """Phase map (b, S, S) complex unit, NaN rows for scenes where the workflow fails. pad: width of its padded grid; image + largest drift, else moved images wrap around"""
    with classical_at(st.shape[-1], pad):
        try: return torch.polar(torch.ones(1, device=st.device), workflow.reconstruct(st, nom, **o)["phase"].float())
        except Exception as e:
            print(f"classical failed on a block ({str(e)[:100]}); scene by scene", flush=True); out = []
            for j in range(len(st)):
                try: out.append(torch.polar(torch.ones(1, device=st.device), workflow.reconstruct(st[j:j + 1], nom[j:j + 1], **o)["phase"].float()))
                except Exception: out.append(torch.full((1, *st.shape[-2:]), complex(float("nan"), float("nan")), device=st.device))
            return torch.cat(out)


# ------------------------------------------------------------------ scoring
def errors(z, T, rim=8):
    """Complex maps (b, S, S) -> phase rmse (rad) and gradient rmse (rad/px) per scene, outer `rim` px left out; rim 8 = judge_series.errors"""
    e = z * T.conj(); e = e / e.abs().clamp_min(1e-9); S = e.shape[-1]; c = lambda a: a[..., rim:S - rim, rim:S - rim]
    g = c(e).sum((1, 2)); e = e * (g / g.abs().clamp_min(1e-9)).conj()[:, None, None]
    gy, gx = (e[:, 2:, 1:-1] * e[:, :-2, 1:-1].conj()).angle() / 2, (e[:, 1:-1, 2:] * e[:, 1:-1, :-2].conj()).angle() / 2
    k = max(rim - 1, 0); m = lambda a: a.square()[..., k:a.shape[-2] - k, k:a.shape[-1] - k].mean((1, 2))
    return c(e).angle().square().mean((1, 2)).sqrt(), (m(gy) + m(gx)).sqrt()


rms = lambda z, axis=None: np.sqrt(np.nanmean(np.square(z), axis))


def compare(a, b, reps=2000):
    """pooled rmse of a against b on the same scenes, % with 95 % bootstrap interval over scenes; scenes with NaN in either dropped"""
    ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
    if len(a) < 4: return "-"
    i = np.random.default_rng(0).integers(0, len(a), (reps, len(a))); lo, hi = np.percentile(rms(a[i], 1) / rms(b[i], 1), [2.5, 97.5])
    return f"{100*(rms(a)/rms(b)-1):+.1f} [{100*lo-100:+.1f}, {100*hi-100:+.1f}]"


# ------------------------------------------------------------------ judge
@torch.no_grad()
def judge(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"; nets = {}
    for p in a.ckpt.split(","):
        for m, v in load(p, dev).items(): assert m not in nets; nets[m] = v
    cam = gpu.CAMS[a.view]; S = cam.size; c0 = (S - T128) // 2; res = {}; t_start = time.time()
    fine = a.view == "A"                              # view A: stripes 7-12 px at 256; the 128 models also get the 2 x 2 binned image (their own setting)
    print(f"judge {a.ckpt}: nets {[(m, s) for m, (_, s) in nets.items()]}, view {a.view}, {a.n} scenes from {a.first}, pairs {a.ns}, amp {os.environ.get('SIZE256_AMP', 'fp32')}, device {dev}", flush=True)
    for n in map(int, a.ns.split(",")):
        col = {}; add = lambda k, x: col.setdefault(k, []).append(x.float().cpu())
        for i in range(0, a.n, a.block):
            t0 = time.time(); c = {}; gen = torch.Generator(dev).manual_seed(a.first + i * 100 + n)
            d = train.draw_scenes(range(a.first + i, a.first + min(i + a.block, a.n)), cam)
            st, nom, y, t, sh, _, whole = stacks(d, n, cam, dev, gen, 0.0, settings=c); b = len(st); move = c["move"]
            T = torch.polar(torch.ones_like(whole), whole); mid = lambda z: z[..., c0:c0 + T128, c0:c0 + T128]
            add("drift", move[:, -1].norm(dim=1)); add("signal", c["counts"] * c["visibility"]**2); add("kind", d["kind"]); add("seed", torch.arange(a.first + i, a.first + i + b))
            outs = {}
            for m, (net, size) in nets.items():
                unit = 0.5 if fine else 1.0
                if size == 128:
                    outs[m, "crop"], s = run(net, mid(st), nom, chunk=a.chunk, unit=unit); add((m, "crop", "shift error"), (s - move)[:, -1].norm(dim=1))
                    outs[m, "crop_true"], _ = run(net, mid(st), nom, (move, torch.zeros(move.shape[:2], device=dev)), a.chunk, unit)
                    outs[m, "tiles"], _ = tiles(net, st, nom, chunk=a.chunk, unit=unit)
                    sw, wide = align_whole(net, st, nom); add((m, "whole", "shift error"), (sw - move)[:, -1].norm(dim=1))
                    outs[m, "tiles1"], _ = tiles(net, st, nom, (sw, wide), a.chunk, unit)
                    outs[m, "tiles_true"], _ = tiles(net, st, nom, (move, torch.zeros_like(wide)), a.chunk, unit)
                    if fine:
                        sb = F.avg_pool2d(st, 2) * 4; up = lambda z: torch.view_as_complex(F.interpolate(torch.view_as_real(z).permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False).permute(0, 2, 3, 1).contiguous())
                        zb, s = run(net, sb, nom, chunk=a.chunk); outs[m, "binned"] = up(zb); add((m, "binned", "shift error"), (2 * s - move)[:, -1].norm(dim=1))
                outs[m, "direct"], s = run(net, st, nom, chunk=a.chunk); add((m, "direct", "shift error"), (s - move)[:, -1].norm(dim=1))
                outs[m, "direct_true"], _ = run(net, st, nom, (move, torch.zeros(move.shape[:2], device=dev)), a.chunk)
            for k, o in (("expert", workflow.EXPERT), ("best", workflow.BEST)):
                outs["classical " + k, "whole"] = classical(st, nom, o)
                if fine: sb = F.avg_pool2d(st, 2) * 4; zb = classical(sb, nom, o); outs["classical " + k, "binned"] = torch.view_as_complex(F.interpolate(torch.view_as_real(zb).permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False).permute(0, 2, 3, 1).contiguous())
                else: outs["classical " + k, "crop"] = classical(mid(st), nom, o)
            for (m, use), z in outs.items():
                for s_, e in zip(("phase", "grad"), errors(z if z.shape[-1] == T128 else mid(z), mid(T))): add((m, use, "central " + s_), e)
                if z.shape[-1] == T128: e0 = errors(z, mid(T), 0)[0]
                else:
                    e0 = errors(mid(z), mid(T), 0)[0]
                    for s_, e in zip(("phase", "grad"), errors(z, T)): add((m, use, "whole " + s_), e)
                add((m, use, "central phase rim0"), e0)
            el = time.time() - t_start; done = (i + b) / a.n
            print(f"[{n} pairs] scenes {i + b}/{a.n}, {time.time() - t0:.1f} s per block of {b}, ETA this n {el / max(done, 1e-9) * (1 - done) / 60:.1f} min", flush=True)
        res[n] = {k: torch.cat(z).numpy() for k, z in col.items()}; t_start = time.time(); report(res[n], n)
    out = a.out or a.ckpt.split(",")[-1].replace(".pt", f"_size256{a.view}.npz")
    np.savez_compressed(out, **{f"{n}|{k if isinstance(k, str) else '|'.join(k)}": z for n, r in res.items() for k, z in r.items()}); print("saved", out); print("JUDGE_DONE")


def groups(r):
    use = r["kind"] != 4; D, s = r["drift"], r["signal"]; th = np.quantile(s[use], (1 / 3, 2 / 3))
    g = {"objects": use, "drift 0-1": use & (D < 1), "drift 1-4": use & (D >= 1) & (D < 4), "drift >4": use & (D >= 4), "weak": use & (s < th[0]), "middle": use & (s >= th[0]) & (s < th[1]), "strong": use & (s >= th[1])}
    return {k: w for k, w in g.items() if w.sum() > 3}


def report(r, n, base=None):
    g = groups(r); keys = sorted({k[:2] for k in r if isinstance(k, tuple)}); print(f"\n{n} pairs; vacuum scenes left out; n per group: " + ", ".join(f"{k} {w.sum()}" for k, w in g.items()))
    print(f"drift (last image, recorded px): median {np.median(r['drift']):.2f}, 90 % {np.quantile(r['drift'], .9):.2f}, max {r['drift'].max():.2f}; over 12 px {int((r['drift'] > 12).sum())}, over 24 px {int((r['drift'] > 24).sum())}")
    for what in ("central phase", "central grad", "whole phase", "whole grad", "central phase rim0", "shift error"):
        rows = [(k, r[(*k, what)]) for k in keys if (*k, what) in r]
        if not rows: continue
        stat = np.nanmedian if what == "shift error" else rms
        print(f"\n{n} pairs, {what} ({'median' if what == 'shift error' else 'root mean square'} over scenes)\n{'':28s}" + "".join(f"{k:>11s}" for k in g))
        for k, z in rows: print(f"{' '.join(k[:2]):28s}" + "".join(f"{stat(z[w]):11.4f}" for w in g.values()))
    if base is None: base = next((k for k in keys if k[1] == "crop" and not k[0].startswith("classical")), None)
    if base is None: return
    for what in ("central phase", "central grad"):
        print(f"\n{n} pairs, {what}, against {' '.join(base)} in % (paired, 95 % bootstrap over scenes)")
        for k in keys:
            if k != base and (*k, what) in r: print(f"{' '.join(k):28s} " + "; ".join(f"{gn} {compare(r[(*k, what)][w], r[(*base, what)][w])}" for gn, w in g.items()))


def read(path):
    z = np.load(path); res = {}
    for k, v in z.items():
        n, *rest = k.split("|"); res.setdefault(int(n), {})[rest[0] if len(rest) == 1 else tuple(rest)] = v
    return res


def pairs(a):
    """size256.py pairs LABEL=FILE ... --cmp "s0:B256 direct-s0:B128 crop;..." [--what "central phase,..."]: paired comparisons across files (same scenes:
    checked on true drift and signal), by drift and signal group."""
    files = {w.split("=")[0]: read(w.split("=")[1]) for w in a.files}; first = next(iter(files.values()))
    for n in first:                                   # same scenes: true drift and signal identical (the classical workflow itself varies a little from run to run on the GPU)
        for lab, r in files.items():
            if n in r: print(f"{n} pairs, {lab}: same scenes as the first file: {np.array_equal(r[n]['drift'], first[n]['drift']) and np.array_equal(r[n]['signal'], first[n]['signal'])}")
    for n in first:
        g = groups(first[n]); print(f"\n{n} pairs; groups: " + ", ".join(f"{k} {w.sum()}" for k, w in g.items()))
        for what in a.what.split(","):
            print(f"\n{n} pairs, {what}: change of pooled rmse in %, paired, 95 % bootstrap over scenes\n{'':44s}" + "".join(f"{k:>26s}" for k in g))
            for spec in a.cmp.split(";"):
                x, y = spec.split("-"); (lx, mx), (ly, my) = x.split(":"), y.split(":")
                kx, ky = (*mx.split(" "), what), (*my.split(" "), what)
                if kx not in files[lx][n] or ky not in files[ly][n]: continue
                print(f"{spec:44s}" + "".join(f"{compare(files[lx][n][kx][w], files[ly][n][ky][w]):>26s}" for w in g.values()))
            print(f"{'rmse (all objects)':44s}" + "".join(f"{lab}:{' '.join(k[:2])} {rms(r[n][k][g['objects']]):.4f}  " for lab, r in files.items() for k in r[n] if isinstance(k, tuple) and k[2] == what and not k[0].startswith("classical expert")))


def table(a):
    """size256.py table FILE.npz [--base model,use]: the report again from a saved file"""
    z = np.load(a.file); res = {}
    for k, v in z.items():
        n, *rest = k.split("|"); res.setdefault(int(n), {})[rest[0] if len(rest) == 1 else tuple(rest)] = v
    for n, r in res.items(): report(r, n, tuple(a.base.split(",")) if a.base else None)


# ------------------------------------------------------------------ training: train.py patched in this process
def patch_train():
    """train.py with sizes: the 128 arm of a 256 recording gets its central tile (B128) or the 2 x 2 binned image (A128), the 256 arm all of it;
    the 256 arm is trained on its whole image (target = truth over the whole recording); its validation numbers are then over the whole image, the 128 arm's
    over the central tile: compare them with `judge`, not with the validation lines. Value head: unchanged (at 256 its boxes are not at the scored places;
    with leak 0 it does not touch the image part)."""
    amp_ctx = getattr(train, "amp_ctx", lambda dev: torch.autocast(dev, torch.bfloat16))
    train.build = build; train.stacks = stacks_train
    train.recorded = lambda t, c, cam: (on_detector(c["canvas"], c, cam) if cam.lab else t) + c["mismatch"]         # target=seen: over the whole recording; with --lab also stretched as in the images
    train.new_inputs = lambda kinds, st, nom, pr, move: {k: None if k == "old" else (st, nom, pr, move) for k in kinds}

    def forward(net, v, st, nom, pr, ready=None, new=None):
        if new is None: return orig_forward(net, v, st, nom, pr, ready, new)
        st, nom, pr, move = new; x = inputs(gpu.look(st, v), nom, pr, move if net.kind == "aligned" else None)
        per = len(st) if torch.is_grad_enabled() else max(1, 64 * 256**2 // (st.shape[1] * x["maps"].shape[-1]**2))        # validation: at most 64 images of 256 px at a time (16 scenes x 32 images do not fit)
        with amp_ctx(st.device.type): parts = [net({k: w[i:i + per] for k, w in x.items()}, ready[3][i:i + per]) for i in range(0, len(st), per)]
        if len(parts) == 1: dist, z = parts[0]
        else: dist, z = (*(torch.cat([d[k] for d, _ in parts]) for k in range(3)), parts[0][0][3], None), torch.cat([w for _, w in parts])
        return dist, z, ready[3], ready[4]
    orig_forward = train.forward; train.forward = forward
    orig_target, orig_errors = train.target, train.image_errors

    def fit(t, z_size, v):                            # truth over the whole recording -> what this view's network outputs
        if v.how == "bin": return t                   # A128: train.target pools it
        c = (t.shape[-1] - z_size) // 2; return t[..., c:c + z_size, c:c + z_size]
    train.target = lambda t, v: orig_target(fit(t, v.size if v.how != "bin" else t.shape[-1], v), v)
    train.image_errors = lambda z, t, v: orig_errors(z, fit(t, z.shape[-1] if v.how != "bin" else t.shape[-1], v), v)


def stacks_train(*a, **k):
    out = stacks(*a, **k); return (*out[:3], out[6], *out[4:6])     # the whole truth in place of the judged field


def speed(a):
    """forward + backward of the image loss, ms per step of 64 pairs (16 stacks of 4 pairs, and 4 of 16), at 128 and 256, view B scenes"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"; series.OPTIONS.update(post=1, fine=0); torch.manual_seed(0)
    net = Series2S(8, 2).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3); cam = gpu.CAMS["B"]
    amp_ctx = (lambda: torch.autocast(dev, torch.float16)) if os.environ.get("TRUST_AMP", "bf16") == "fp16" else (lambda: torch.autocast(dev, torch.bfloat16)) if os.environ.get("TRUST_AMP", "bf16") == "bf16" else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=os.environ.get("TRUST_AMP") == "fp16" and dev == "cuda")
    for n in (4, 16):
        b = 64 // n; d = train.draw_scenes(range(5_990_000_000, 5_990_000_000 + b), cam); gen = torch.Generator(dev).manual_seed(0)
        with torch.no_grad(): st, nom, y, t, sh, _, whole = stacks(d, n, cam, dev, gen, 0.0)
        for S in (128, 256):
            s = st if S == 256 else gpu.look(st, gpu.VIEWS["B128"]); tg = torch.stack([whole.cos(), whole.sin()], 1); c = (256 - S) // 2; tg = tg[..., c:c + S, c:c + S]
            x = inputs(s, nom, torch.zeros(b, device=dev)); times = []
            for k in range(a.reps + 2):
                if dev == "cuda": torch.cuda.synchronize()
                t0 = time.time()
                with amp_ctx(): _, z = net(x, torch.zeros(b, device=dev))
                l = ((z.float() - tg)**2).mean() + series.step_error(z.float(), tg).mean(); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); opt.zero_grad()
                if dev == "cuda": torch.cuda.synchronize()
                times.append(time.time() - t0)
            mem = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0
            print(f"{S} px, {n} pairs x {b} stacks: {1000 * np.median(times[2:]):.0f} ms per step (median of {a.reps}), peak memory so far {mem:.1f} GB", flush=True)
    print("SPEED_DONE")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        import re
        patch_train(); sys.argv = ["train.py", *(re.sub(r"(?<=start=)[^:,;]+", lambda m: str(locate(m[0])), w) for w in sys.argv[2:])]; train.main(); return
    q = argparse.ArgumentParser(); sub = q.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge"); j.add_argument("ckpt"); j.add_argument("n", type=int); j.add_argument("--view", default="B"); j.add_argument("--ns", default="16,4"); j.add_argument("--first", type=int, default=2_050_000)
    j.add_argument("--block", type=int, default=8); j.add_argument("--chunk", type=int, default=8); j.add_argument("--out", default="")
    t = sub.add_parser("table"); t.add_argument("file"); t.add_argument("--base", default="")
    s = sub.add_parser("speed"); s.add_argument("--reps", type=int, default=10)
    p = sub.add_parser("pairs"); p.add_argument("files", nargs="+"); p.add_argument("--cmp", required=True); p.add_argument("--what", default="central phase,central grad,whole phase,whole grad")
    a = q.parse_args(); assert getattr(a, "first", 0) + getattr(a, "n", 0) <= 3_000_000, "test seeds"
    dict(judge=judge, table=table, speed=speed, pairs=pairs)[a.cmd](a)


if __name__ == "__main__":
    main()
