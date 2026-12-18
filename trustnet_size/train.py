"""train.py OUT HOURS --arms A128[,A256] [options]: trains one network, or several side by side on the same images.
HOURS counts training only, not validation. Scenes are drawn on the GPU (scenes.py), every stack is a new one; batch i is the same for every
arm of a family with the same --seed. Validation: fixed scenes and noise, identical for both arms of a family. Reported weights: the final
running average, never a best-of. Crash-safe: OUT/last.pt holds everything needed to go on (the launcher just starts the same command again)."""
import argparse, json, math, os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F
from trustnet_size import gpu, scenes, series, series2, specimens
from trustnet_size.metrics import table
from trustnet_size.model import LOOKS, TOL, TrustNet, best, map_loss, nll, summarise

VAL0 = dict(T=2_010_000, A=2_020_000, B=2_030_000)
P_VAL, N_VAL = (0.0, 0.1, 0.5), (4, 16)
TRAIN0 = 5_000_000_000                       # training seeds: above everything used elsewhere
OFFSET = dict(T=0, A=300_000_000, B=600_000_000)


def draw_scenes(seeds, cam):
    return scenes.collate([scenes.params(*scenes.settings(s, cam.size, *cam.px), cam.size, cam.margin, np.random.default_rng([s, 1])) for s in seeds])


class Batches(torch.utils.data.Dataset):
    """Item i = the micro-batches of step i: everything the CPU has to draw."""
    def __init__(self, fam, seed, pairs, micro, first, repeat):
        self.cam, self.base, self.pairs, self.micro, self.first, self.repeat = gpu.CAMS[fam], TRAIN0 + 1_000_000_000 * seed + OFFSET[fam], pairs, micro, first, repeat

    def __len__(self): return 2_000_000 - self.first

    def __getitem__(self, i):
        i += self.first
        if self.repeat: i %= self.repeat
        rng = np.random.default_rng([self.base, i, 7])
        n = int(rng.choice(LOOKS, p=[.15, .25, .3, .3])); b = min(self.pairs // n, 128); m = max(1, self.micro // n); s0 = self.base + i * 128
        return dict(n=n, b=b, seed=self.base + i, turn=int(rng.integers(4)), flip=bool(rng.random() < .5),
                    parts=[draw_scenes(range(s0 + j, s0 + min(j + m, b)), self.cam) for j in range(0, b, m)])


def switch_off(c, off, cam):
    """Remove effects from drawn settings, everything else unchanged."""
    if "stretch" in off: c["back"] = torch.eye(2, device=c["back"].device).expand_as(c["back"]).clone(); c["carrier"] = c["nominal"]; c["astig"] = c["astig"] * 0
    if "drift" in off: c["shift"], c["smear"] = c["shift"] * 0, c["smear"] * 0
    if "pattern" in off: c["gain_error"] = c["gain_error"] * 0
    if "dose" in off: c["counts"] = torch.full_like(c["counts"], cam.counts[1])
    if "field stretch" in off: c["back"] = torch.eye(2, device=c["back"].device).expand_as(c["back"]).clone(); c["carrier"] = c["nominal"]
    if "astigmatism" in off: c["astig"] = c["astig"] * 0
    if "contrast" in off: c["visibility"] = torch.full_like(c["visibility"], 0.6)
    if "camera blur" in off: c["mtf"] = c["mtf"] * 0
    if "vibration" in off: c["factor"] = c["factor"] / c["factor"].abs().clamp_min(1e-6)
    return c


def ideal(c, am, cam, n):
    """Smallest possible standard error of the value from electron noise alone: object known except for the two box means, read noise as extra counts.
    -> with the reference known perfectly, and with the reference measured only inside the two boxes."""
    s = cam.field // 128; r = cam.margin + cam.rim; N, V = c["counts"], c["visibility"]
    f2 = (c["carrier"] / cam.size).square().sum(1); blur = torch.exp(-2 * (math.pi * c["mtf"])**2 * f2)
    extra = (gpu.READ / gpu.GAIN)**2
    M = lambda A2, fac: torch.where(c["linear"], N * V**2 * fac * A2 / 2 / ((1 + A2) / 2 + extra / N / blur**2), N * V**2 * fac * A2 / 2 / ((1 + A2) / 2) * blur**2) * 43 * 32 * s * s
    fac = c["factor"].abs().square(); fo, fr = fac[:, :n].sum(1), fac[:, n:].sum(1); one = torch.ones_like(N); vo = vr = 0
    for a, b in ((80, 112), (16, 48)):
        A2 = am[:, r + 42 * s:r + 85 * s, r + a * s:r + b * s].square().mean((1, 2))
        vo, vr = vo + 1 / M(A2, fo), vr + 1 / M(one, fr)
    return vo.sqrt(), (vo + vr).sqrt()


def more_drift(c, top, gen):
    """Replace the drift: straight line, random direction, length from image 0 to the last uniform in 0 to `top` px. For testing whether a model can align."""
    b, n = c["shift"].shape[:2]; dev = c["shift"].device; u, a = torch.rand(2, b, device=dev, generator=gen); a = a * 2 * math.pi
    way = (u * top)[:, None] * torch.stack([a.sin(), a.cos()], 1) / (n - 1)
    c["shift"], c["smear"] = torch.arange(n, device=dev)[None, :, None] * way[:, None], way[:, None].expand(b, n, 2) * gpu.EXPOSURE / (gpu.EXPOSURE + gpu.GAP)


def other_path(c, kind, seed):
    """Drift the simulator never makes, about 6 px in all: "walk" = independent steps from image to image, "jump" = still, then 6 px at once at a random image; "line" = 6 px at constant speed.
    Own random numbers, so that everything else (scene, noise) is the same for the three."""
    b, n = c["shift"].shape[:2]; dev = c["shift"].device; g = torch.Generator(dev).manual_seed(seed); a = torch.rand(b, device=dev, generator=g) * 2 * math.pi; way = 6 * torch.stack([a.sin(), a.cos()], 1)[:, None]
    i = torch.arange(n, device=dev)[None, :, None]; at = torch.randint(1, n, (b, 1, 1), device=dev, generator=g); steps = torch.randn(b, n, 2, device=dev, generator=g) * 6 / math.sqrt(2 * (n - 1)); steps[:, 0] = 0
    c["shift"] = dict(line=way * i / (n - 1), jump=way * (i >= at), walk=steps.cumsum(1).clamp(-18, 18))[kind]; c["smear"] = c["smear"] * 0


def stacks(d, n, cam, dev, gen, p_ref, turn=0, flip=False, off=(), drift=0.0, settings=None, signal=0.0, path=(), walk=0, mix=0.0, mix_seed=0):
    """-> frames, rough stripe direction, true value, true phase in the judged field, drift (b, n, 2). settings: a dict that receives everything drawn.
    walk: random walk of the specimen on top of the steady drift (gpu.add_walk); training batches only, validation and judge keep the old scenes.
    mix: share of scenes with other specimens (specimens.vary), own random numbers; 0 = none, as before."""
    ph, am = scenes.raster(d, cam.size, cam.margin, dev, gen); glow = None
    if turn: ph, am = torch.rot90(ph, turn, (1, 2)), torch.rot90(am, turn, (1, 2))
    if flip: ph, am = ph.flip(2), am.flip(2)
    if mix: ph, am, glow, _ = specimens.vary(ph, am, mix, torch.Generator(dev).manual_seed(mix_seed))
    c = switch_off(gpu.draw(len(ph), n, d["px"].to(dev), dev, cam, gen, p_ref, walk=bool(walk)), off, cam)
    if drift: more_drift(c, drift, gen)
    if path: other_path(c, *path)
    if signal: c["counts"] = signal / c["visibility"]**2              # fixed electrons x contrast^2
    if settings is not None: settings.update(c, move=(torch.linalg.inv(c["back"])[:, None] @ c["shift"][..., None])[..., 0])     # move: drift in pixels of the recorded image
    r = cam.margin + cam.rim; t = ph[:, r:r + cam.field, r:r + cam.field]
    return gpu.image(ph, am, c, cam, gen=gen, glow=glow), c["nominal"], gpu.measurement(t), t, c["shift"], ideal(c, am, cam, n)


def recorded(t, c, cam):
    """The phase as the images contain it: specimen plus what object and reference images do not share (slope, curvature; the constant is free in the loss anyway)"""
    return t + c["mismatch"][:, cam.rim:cam.rim + cam.field, cam.rim:cam.rim + cam.field]


def target(t, v):
    z = torch.stack([t.cos(), t.sin()], 1)
    return F.avg_pool2d(z, 2) if v.how == "bin" else z


def prepare(v, st, nominal): return gpu.features(gpu.look(st, v), nominal, v, full=True, find=True)


def forward(net, v, st, nominal, pr, ready=None, new=None):
    """new: input of a series model (series.inputs); without it the old model"""
    if new is not None:
        with torch.autocast(st.device.type, torch.bfloat16): dist, z = net(new, ready[3])
        return dist, z, ready[3], ready[4]
    x, full, noise, cl, std = ready or prepare(v, st, nominal)
    with torch.autocast(st.device.type, torch.bfloat16):
        dist, z = net(x, full, noise, cl, std, pr)
    return dist, v.judged(z), cl, v.judged(std)


unit = lambda z: z / z.norm(dim=1, keepdim=True).clamp_min(1e-6)


def build(w):
    series.OPTIONS.update(post=w.post, fine=w.fine, tell=getattr(w, "tell", 0), reach=getattr(w, "reach", 24.0), still=getattr(w, "still", 0), again=getattr(w, "again", 0))
    return series2.Series2(w.width, w.depth, leak=w.leak) if w.kind == "series2" else series.Series(w.width, w.depth, w.kind, leak=w.leak)


def new_inputs(kinds, st, nom, pr, move):
    """{kind: network input} for the series models among `kinds`; "shift" gets the same as "series"."""
    x = {k: series.inputs(st, nom, pr, move if k == "aligned" else None) for k in {"aligned" if k == "aligned" else "series" for k in kinds if k != "old"}}
    return {k: None if k == "old" else x["aligned" if k == "aligned" else "series"] for k in kinds}


def grad_error(z, target, rim=0):
    """Mean squared error of the phase step between neighbouring pixels, both directions: |u1 conj(b1) - u2 conj(b2)|^2 = 2 - 2 cos(step error).
    Angle only, independent of the overall phase. Definition from LOSS-NOTES.md."""
    if rim: z, target = z[..., rim:-rim, rim:-rim], target[..., rim:-rim, rim:-rim]
    z, target = unit(z.float()), unit(target.float())
    e = torch.complex(z[:, 0], z[:, 1]) * torch.complex(target[:, 0], -target[:, 1])
    return ((e[:, 1:] - e[:, :-1]).abs().square().mean((1, 2)) + (e[:, :, 1:] - e[:, :, :-1]).abs().square().mean((1, 2))) / 2


def image_errors(z, t, v):
    """As trained (length of the phasor = confidence), and for the phase alone; both on the coarse 128 grid. Family A also on the fine grid."""
    full = torch.stack([t.cos(), t.sin()], 1)
    if v.cam != "A":
        return map_loss(z, full, None, 1), map_loss(unit(z), full, None, 1), map_loss(unit(z), full, None, 1)
    co, fi = (z, F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)) if v.how == "bin" else (F.avg_pool2d(z, 2), z)
    tc = F.avg_pool2d(full, 2)
    return map_loss(co, tc, None, 1), map_loss(unit(co), unit(tc), None, 1), map_loss(unit(fi), full, None, 1)


@torch.no_grad()
def evaluate(nets, views, fam, scenes_n, dev, off=(), ps=P_VAL, drift=0.0, signal=0.0):
    """{arm: {(p, n): per-scene arrays}}. Scene and noise depend only on (family, p, n, block), not on the arm. Blocks are always 16 scenes."""
    cam = gpu.CAMS[fam]; out = {a: {} for a in nets}
    rows = [draw_scenes(range(VAL0[fam] + i, VAL0[fam] + i + 16), cam) for i in range(0, scenes_n, 16)]
    K = ("nll", "err", "classical_err", "prob", "judge", "inside", "width", "map", "phase", "phase_fine", "map_standard", "phase_standard", "phase_fine_standard", "drift", "est", "y", "ideal_known_ref", "ideal", "kind", "grad", "grad_standard")
    for p in ps:
        for n in N_VAL:
            col = {a: [] for a in nets}
            for j, d in enumerate(rows):
                gen = torch.Generator(dev).manual_seed(j * 1000 + int(p * 100) * 10 + (n == 16))
                more = {}; st, nom, y, t, sh, (i1, i2) = stacks(d, n, cam, dev, gen, p, off=off, drift=drift, settings=more, signal=signal)
                pr = torch.full((len(y),), p, device=dev)
                ready = {v: prepare(v, st, nom) for v in set(views.values())}
                kinds = {a: getattr(net, "kind", "old") for a, net in nets.items()}; new = new_inputs(set(kinds.values()), st, nom, pr, more["move"])
                for a, net in nets.items():
                    v = views[a]; dist, z, cl, std = forward(net, v, st, nom, pr, ready[v], new[kinds[a]]); r = y - cl
                    est, prob, lo, _, hi = summarise(dist); e, s = image_errors(z.float(), t, v), image_errors(std, t, v)
                    col[a].append(torch.stack([nll(dist, r), (est - r).abs(), r.abs(), prob, dist[4].sigmoid() if dist[4] is not None else prob * torch.nan, ((lo <= r) & (r <= hi)).float(), hi - lo,
                                               *e, *s, sh[:, -1].norm(dim=1) / (2 if fam == "A" else 1), est + cl, y, i1, i2, d["kind"].to(dev), grad_error(z, target(t, v), 8), grad_error(std, target(t, v), 8)]).float())
            for a in nets: out[a][p, n] = dict(zip(K, torch.cat(col[a], 1).cpu().numpy()))
    return out


pooled = lambda r: {k: np.concatenate([w[k] for w in r.values()]) for k in next(iter(r.values()))}
SHOW = ("nll", "err_med", "classical_med", "within", "cover95", "prob_ece", "accept95", "accept95_wrong", "prob_acc1", "prob_acc5", "prob_acc5_wrong", "judge_ece", "judge_acc1", "judge_acc5",
        "map", "map_standard", "phase", "phase_standard", "grad", "grad_standard")
show = lambda t: " ".join(f"{k} {t[k]:.3f}" for k in SHOW if k in t)


def main():
    q = argparse.ArgumentParser(); q.add_argument("out"); q.add_argument("hours", type=float); q.add_argument("--arms", required=True)
    for k, w in dict(seed=0, pairs=512, micro=128, d=128, depth=4, heads=4, lr=3e-4, warm=200, map_weight=10.0, wd=0.02, workers=4, vals=10, val_n=768, final_n=2048, steps=0, repeat=0,
                     flat=0, compile=0, light=0, judge=0, grad_weight=0.0, say=30.0, auto=0, autosize=0, kind="old", crash=0.0, width=16, leak=0.0, post=1, fine=1, step_weight=0.0, off="", drift=0.0, signal=0.0, pref=-1.0, val_p="", walk=0, mix=0.0, start="", target="", only="", tell=0, lab=0, reach=24.0, snaps=0, still=0, again=0, small=0.0).items():
        q.add_argument("--" + k, type=type(w), default=w)
    q.add_argument("--models", default="")     # several models on the same images: "name:d=64,depth=2;name2:grad_weight=20", options not given as for the run; --arms is then one view
    a = q.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "started").exists() or (out / "started").touch()
    if a.auto:                                # choices made by choose.py; HOURS 0 = planned length
        c = json.loads((out.parent / "choice.json").read_text()); a.lr, a.light, a.judge = c["lr"], c["light"], c["judge"]; a.hours = a.hours or c["hours"]
    if a.autosize:                            # model size chosen by `choose.py size`
        c = json.loads((out.parent / "choice.json").read_text()); a.d, a.depth = c.get("d", a.d), c.get("depth", a.depth)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    own = {m: dict(o.split("=") for o in r.split(",") if o) for m, _, r in (w.partition(":") for w in a.models.split(";") if w)}
    arms = list(own) or a.arms.split(","); views = {m: gpu.VIEWS[a.arms if own else m] for m in arms}
    allowed = ("d", "depth", "heads", "lr", "map_weight", "grad_weight", "light", "judge", "kind", "width", "step_weight", "leak", "post", "fine", "target", "start", "only", "tell"); assert all(k in allowed for o in own.values() for k in o), "unknown model option"
    P = {m: argparse.Namespace(**{**vars(a), **{k: type(getattr(a, k))(x) for k, x in own.get(m, {}).items()}}) for m in arms}; fam, = {v.cam for v in views.values()}
    assert not a.small or a.mix, "--small works inside specimens.vary: it needs --mix"; specimens.SMALL = a.small                                  # share of scenes with small weak features
    if a.lab: gpu.CAMS.update({k: gpu.lab(c) for k, c in gpu.CAMS.items()})        # training and validation with the physicist's drift and stigmator settings
    cam = gpu.CAMS[fam]
    torch.set_float32_matmul_precision("high")
    off, easy_p = tuple(x.replace("_", " ") for x in a.off.split(",") if x), a.pref     # easier data: effects switched off, more drift, fixed p_ref
    ps = tuple(float(x) for x in a.val_p.split(",")) if a.val_p else P_VAL
    mk = lambda v, w: build(w).to(dev) if w.kind != "old" else TrustNet(w.d, w.depth, w.heads, size=v.size, crop=v.crop, tokens=v.tokens, light=w.light, judge=w.judge).to(dev)
    nets, emas, opts = {}, {}, {}
    for m, v in views.items():
        torch.manual_seed(a.seed); nets[m], emas[m] = mk(v, P[m]), mk(v, P[m]).requires_grad_(False); emas[m].load_state_dict(nets[m].state_dict())
        for k, x in nets[m].named_parameters(): x.requires_grad_(k.startswith(P[m].only))                     # only=value.: the image part stays as it is
        opts[m] = torch.optim.AdamW(nets[m].parameters(), P[m].lr, weight_decay=a.wd, betas=(0.9, 0.98), fused=True)
    step, spent, seen, hist = 0, 0.0, 0, []
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        for m in arms: nets[m].load_state_dict(c["raw"][m]); emas[m].load_state_dict(c["model"][m]); opts[m].load_state_dict(c["opt"][m])
        step, spent, seen, hist = c["step"], c["spent"], c["seen"], c["hist"]; print(f"resumed at step {step}, {spent/3600:.2f} h", flush=True)
    else:
        for m in arms:                        # --start RUN/last.pt:MODEL: begin with the finished weights (running average) of an earlier model, fresh optimizer
            if P[m].start: f, _, k = P[m].start.rpartition(":"); w0 = torch.load(f, map_location=dev, weights_only=False)["model"][k]; miss = nets[m].load_state_dict(w0, strict=False); assert not miss.unexpected_keys and all(x.startswith("value_ref.") for x in miss.missing_keys), miss; emas[m].load_state_dict(nets[m].state_dict()); print(f"{m} starts from {P[m].start}", flush=True)
    resumed = step > 0
    run = {m: torch.compile(n) if a.compile else n for m, n in nets.items()}
    print({m: f"{sum(w.numel() for w in n.parameters())/1e6:.2f} M parameters" for m, n in nets.items()}, vars(a), flush=True)
    load = iter(torch.utils.data.DataLoader(Batches(fam, a.seed, a.pairs, a.micro, step, a.repeat), batch_size=None, num_workers=a.workers, prefetch_factor=8, worker_init_fn=nice, collate_fn=to_numpy))

    def save():
        torch.save(dict(model={m: e.state_dict() for m, e in emas.items()}, raw={m: n.state_dict() for m, n in nets.items()}, opt={m: o.state_dict() for m, o in opts.items()},
                        args=vars(a), step=step, spent=spent, seen=seen, hist=hist), out / "tmp.pt")
        os.replace(out / "tmp.pt", out / "last.pt")

    def validate(n, final=False):
        r = evaluate(emas, views, fam, n, dev, off, ps, a.drift, a.signal); row = dict(step=step, hours=spent / 3600, examples=seen, val={})
        for m in arms:
            row["val"][m] = {"all": table(pooled(r[m])), **{f"p={p} n={n_}": table(w) for (p, n_), w in r[m].items()}, **{f"p={p}": table(pooled({n_: r[m][p, n_] for n_ in N_VAL})) for p in ps}}
            print(f"   {m:6s} step {step} {spent/3600:.2f} h {seen} examples, p=0: {show(row['val'][m]['p=0.0'])}", flush=True)
            if final: np.savez_compressed(out / f"final_{m}.npz", **{f"{p}|{n_}|{k}": x for (p, n_), w in r[m].items() for k, x in w.items()})
        hist.append(row); (out / "history.json").write_text(json.dumps(hist, default=float))

    def snap():                               # --snaps 1: the network (running average) at every validation, for a curve over training time
        if a.snaps: torch.save(dict(model={m: e.state_dict() for m, e in emas.items()}, args=vars(a), step=step, spent=spent, seen=seen), out / f"snap{round(100 * frac()):03d}.pt")

    log, t_log, s_log, wait = [], time.time(), step, 0.0; mark = saved = time.time(); skipped = 0
    total = a.hours * 3600; frac = lambda: step / a.steps if a.steps else spent / total
    next_val = (math.floor(frac() * a.vals + 1e-9) + 1) / a.vals
    while frac() < 1:
        lr = a.lr * min(1, (step + 1) / a.warm) * (1 if a.flat else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac())))
        for m, o in opts.items(): o.param_groups[0]["lr"] = lr * P[m].lr / a.lr
        t0 = time.time(); it = next(load); wait += time.time() - t0
        n, b = it["n"], it["b"]; tot = torch.zeros(len(arms), 3, device=dev)
        for j, d in enumerate(it["parts"]):
            d = {k: torch.from_numpy(v) for k, v in d.items()}
            gen = torch.Generator(dev).manual_seed(it["seed"] * 16 + j); k = len(d["px"])
            u = torch.rand(k, device=dev, generator=gen); pr = torch.where(u < 0.2, 0.0, torch.exp(math.log(0.01) * torch.rand(k, device=dev, generator=gen)))
            if easy_p >= 0: pr = torch.full_like(pr, easy_p)
            more = {}
            with torch.no_grad(): st, nom, y, t, _, _ = stacks(d, n, cam, dev, gen, pr, it["turn"], it["flip"], off, a.drift, more, a.signal, walk=a.walk, mix=a.mix, mix_seed=it["seed"] * 16 + j + 2**50); new = new_inputs({w.kind for w in P.values()}, st, nom, pr, more["move"])
            ready = {v: prepare(v, st, nom) for v in set(views.values())}
            for i, m in enumerate(arms):
                w = P[m]; assert w.target in ("", "seen"); goal = target(recorded(t, more, cam) if w.target else t, views[m]); dist, z, cl, _ = forward(run[m], views[m], st, nom, pr, ready[views[m]], new[w.kind]); r = y - cl
                l1, l2 = nll(dist, r).sum() / b, map_loss(z, goal, None, n).sum() / b; l3 = l1 * 0
                if w.judge:
                    with torch.no_grad(): good = ((best(dist)[0] - r).abs() <= TOL).float()
                    l3 = F.binary_cross_entropy_with_logits(dist[4], good, reduction="sum") / b
                lg = grad_error(z, goal).sum() / b if w.grad_weight else 0.0
                if w.step_weight: ls = series.step_error(z, goal).sum() / b; lg = lg + ls * w.step_weight / max(w.grad_weight, 1e-9) if w.grad_weight else ls
                (l1 + w.map_weight * l2 + w.judge * l3 + (w.grad_weight or w.step_weight) * lg).backward(); tot[i] += torch.stack([l1, l2, l3]).detach()
        for m in arms:
            if P[m].kind == "old": g = torch.nn.utils.clip_grad_norm_(nets[m].parameters(), 1.0)
            else:                             # value head and image part are limited separately, so that neither drowns the other
                head = [w for k, w in nets[m].named_parameters() if k.startswith("value")]; body = [w for k, w in nets[m].named_parameters() if not k.startswith("value")]
                g = torch.nn.utils.clip_grad_norm_(body, 1.0) + torch.nn.utils.clip_grad_norm_(head, 1.0)
            if torch.isfinite(g): opts[m].step()
            else: skipped += 1
            opts[m].zero_grad(set_to_none=True)
            torch._foreach_lerp_(list(emas[m].parameters()), list(nets[m].parameters()), 1 - min(0.999, (step + 1) / (step + 101)))
        if a.crash and not resumed and frac() > a.crash: print("stopped on purpose, to test resuming", flush=True); os._exit(1)
        step += 1; seen += b; log.append(tot); now = time.time(); spent += now - mark; mark = now
        if now - t_log > a.say:
            L = torch.stack(log).nanmean(0).tolist(); r = (step - s_log) / (now - t_log)
            print(f"[{spent/3600:.2f} h, {100*frac():.0f} %] step {step} {r:.2f} it/s, {seen} examples, loss " + " ".join(f"{m} {x[0]:.3f}/{x[1]:.4f}/{x[2]:.3f}" for m, x in zip(arms, L)) +
                  f", lr {lr:.1e}, waiting for CPU {100*wait/(now-t_log):.0f} %, skipped {skipped}, GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB, ETA {spent*(1/max(frac(),1e-6)-1)/60:.0f} min", flush=True)
            log, t_log, s_log, wait = [], now, step, 0.0
        if frac() >= next_val and frac() < 1 and not a.repeat:
            validate(a.val_n); save(); snap(); next_val += 1 / a.vals; mark = saved = t_log = time.time(); s_log, wait, log = step, 0.0, []
        elif now - saved > 300: save(); mark = saved = time.time()
    if not a.repeat: validate(a.final_n, True)
    save(); print(f"TRAIN_DONE steps {step} examples {seen} training hours {spent/3600:.3f}", flush=True)


def nice(_): os.nice(5)


def to_numpy(it):           # plain arrays: thousands of small shared tensors would use up the open-file limit
    return {**it, "parts": [{k: v.numpy() for k, v in d.items()} for d in it["parts"]]}


if __name__ == "__main__":
    main()
