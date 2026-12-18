"""Scenes with known truth and one common call for every method. Used by the notebook and by all scripts in demo/.

    from demo import methods as M
    s = M.scene(M.EVAL0)                       # one simulated series: 16 object + 16 reference images, truth kept apart
    r = M.run("network", M.first(s, 4), s.side)
    r.phase, r.value, r.half_width             # phase map (rad), scored value (rad), half of the method's own 95 % interval (nan = the method has none)

Every method gets recorded images and the rough stripe direction, never the truth. A scene is drawn once with 16 pairs; looking at n pairs means its first n pairs.
Simulation always runs on the CPU (the same seed gives other images on a GPU)."""
import functools, math, os, sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "starter" / "src"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import numpy as np
import torch
from holo_challenge import core as starter
from trustnet import classical
from trustnet_size import gpu, train
from trustnet_size import judge_series as judge
from trustnet_size.model import summarise

# The network. One place to change: file and name of the model in it.
CHECKPOINT, MODEL = ROOT / "models/long16.pt", "fix"
if os.environ.get("TTF_CKPT"): CHECKPOINT, MODEL = ROOT / os.environ["TTF_CKPT"], os.environ["TTF_MODEL"]     # for a test without editing this file

TOL, MAX_PAIRS, SIZE = 0.03, 16, 128
CAL0, EVAL0 = 2_600_000, 2_700_000            # scene seeds: choices and calibration / scoring. Not used anywhere else in the project (checked Dec 17). Test seeds are 3,000,000+
KINDS = ("particles", "vortex", "pn", "smooth", "vacuum")
CAM, VIEW = gpu.CAMS["T"], gpu.VIEWS["T"]
METHODS = ("starter", "expert", "classical", "network")


@dataclass
class Scene:
    seed: int
    stack: torch.Tensor                        # (32, 128, 128), counts; 16 object images first
    side: torch.Tensor                         # (2,) rough stripe direction (row, column)
    truth: np.ndarray                          # true phase (128, 128), rad. For scoring only
    value: float                               # true right-minus-left value, rad. For scoring only
    info: dict = field(default_factory=dict)   # settings of the simulator. For scoring only


@dataclass
class Result:
    phase: np.ndarray                          # unwrapped phase (128, 128), rad
    value: float
    half_width: float = math.nan               # of the method's own 95 % interval
    sigma: np.ndarray = None                   # per-pixel error bar, if the method has one
    extra: dict = field(default_factory=dict)


@torch.no_grad()
def scene(seed, p_ref=0.0, walk=False, path=None, off=()):
    """p_ref: chance of each kind of reference error (0 as in the project's other tests); walk: add a random walk of the specimen; path: "jump" / "walk" / "line" = drift of about 6 px of that kind."""
    assert seed < 3_000_000, "test seeds are not for this"
    gen = torch.Generator().manual_seed(int(seed)); c = {}; d = train.draw_scenes([int(seed)], CAM)
    st, nom, y, t, shift, _ = train.stacks(d, MAX_PAIRS, CAM, "cpu", gen, p_ref, off=off, settings=c, path=(path, int(seed)) if path else (), walk=int(walk))
    one = lambda k: float(c[k][0])
    info = dict(kind=KINDS[int(d["kind"][0])], counts=one("counts"), contrast=one("visibility"), signal=one("counts") * one("visibility")**2, astigmatism_nm=one("astig"), pixel_nm=one("pixel_nm"),
                shift=shift[0].numpy(), drift_px=float(shift[0, -1].norm()))
    return Scene(int(seed), st[0], nom[0].float(), t[0].numpy(), float(y[0]), info)


def first(s, n):
    """The first n pairs of a scene (or of a stack of 16 + 16 images): n object images, then n reference images"""
    st = s.stack if isinstance(s, Scene) else s; m = len(st) // 2; return torch.cat([st[:n], st[m:m + n]])


@functools.lru_cache(None)
def network(path=None, name=None, dev="cpu"):
    p = str(path or CHECKPOINT)
    if torch.load(p, map_location="cpu", weights_only=False)["args"].get("arms") in ("A256", "B256"):      # trained at 256 px (place2, reach): the loader of final/run_nets.py; at 128 px it runs through the same train.forward
        from trustnet_size import size256
        d = size256.load(p, dev); return (d[name or MODEL] if (name or MODEL) in d or len(d) > 1 else next(iter(d.values())))[0]      # a checkpoint with one model may be called by another name (e.g. "final"), so its rows do not mix with other "fix" models
    return judge.load(p, dev)[0][name or MODEL]


def spot(stack, side): return gpu.find_spot(torch.fft.fft2(stack[None].float()), side[None], 1)[0]


def starter_pairs(stack, side):
    """The starter's own method, pair by pair -> phases (n, 128, 128), visibilities (n). Its stripe frequency must be whole: the strongest spot in the references."""
    n = len(stack) // 2; k = tuple(int(v) for v in spot(stack, side)); x = stack.numpy()
    r = [starter.reconstruct(x[i], x[n + i], carrier=k) for i in range(n)]; return np.stack([q.phase for q in r]), [q.visibility for q in r]


def starter_result(phases, visibilities):
    """Mean of the single pairs, the starter's interval (Student t, 3 planned looks) and its decision"""
    e = starter.estimate(list(phases), list(visibilities)) if len(phases) > 1 else dict(estimate_rad=starter.measurement(phases[0]), half_width_rad=math.nan, visibility=visibilities[0], decision="acquire_more")
    m = np.mean(phases, 0); s = np.std(phases, axis=0, ddof=1) / math.sqrt(len(phases)) if len(phases) > 1 else None
    return Result(m, e["estimate_rad"], e["half_width_rad"], s, dict(decision=e["decision"], visibility=e["visibility"]))


@torch.no_grad()
def network_batch(stacks, sides, dev="cpu", net=None, p_ref=0.0):
    """stacks (b, 2n, 128, 128), all with the same n. -> list of Result; extra["dist"] = the density of (true value - extra["zero"])"""
    net = net or network(dev=dev); st, nom = stacks.to(dev).float(), sides.to(dev).float(); b = len(st); pr = torch.full((b,), float(p_ref), device=dev)
    ready = train.prepare(VIEW, st, nom); dist, z, zero, _ = train.forward(net, VIEW, st, nom, pr, ready, train.new_inputs({net.kind}, st, nom, pr, None)[net.kind])
    est, prob, lo, _, hi = summarise(dist); z = z.float(); w = torch.complex(z[:, 0], z[:, 1]); phase = gpu.unwrap2(w.angle()); out = []
    moved = net.moved
    for i in range(b):
        f = lambda v: float(v[i])
        out.append(Result(phase[i].cpu().numpy(), f(zero) + f(est), (f(hi) - f(lo)) / 2, None,
                          dict(prob=f(prob), lo=f(zero) + f(lo), hi=f(zero) + f(hi), own=float(gpu.measurement(phase[i])), length=w[i].abs().cpu().numpy(), zero=f(zero), dist=tuple(v[i].cpu() for v in dist[:3]),
                               shift=None if moved is None else moved[i].cpu().numpy())))
    return out


@torch.no_grad()
def run(method, stack, side):
    """stack (2n, 128, 128), object images first; n >= 2"""
    if method == "starter": return starter_result(*starter_pairs(stack, side))
    if method == "network": return network_batch(stack[None], side[None])[0]
    r = classical.reconstruct(stack[None], side[None], **dict(expert=classical.EXPERT, classical=classical.BEST, average=classical.STARTER)[method])
    g = lambda k: float(r[k][0]) if k in r else math.nan
    return Result(r["phase"][0].numpy(), g("value"), g("half_width"), None, dict(prob=g("prob"), shift=None if r["shift"] is None else r["shift"][0].numpy()))


def align(phase, truth):
    """phase minus the best overall offset, wrapped to within half a turn of the truth. For pictures and errors only"""
    e = np.angle(np.exp(1j * (phase - truth))); o = np.angle(np.exp(1j * e)[8:-8, 8:-8].mean()); return truth + np.angle(np.exp(1j * (e - o)))


def errors(phase, truth):
    """Phase rmse (rad) and gradient rmse (rad/px) in the starter's region (outer 8 px left out), one free overall phase, angles wrapped. Same definition as judge_series.errors"""
    u = lambda p: torch.polar(torch.ones(1, SIZE, SIZE, dtype=torch.float64), torch.as_tensor(np.asarray(p), dtype=torch.float64)[None]); a, b = judge.errors(u(phase), u(truth)); return float(a), float(b)
