"""judge_series.py RUN/last.pt[,RUN2/last.pt] N [--off ... --drift 16 --ns 4,16 --probe 1]: every network of a checkpoint and the classical filters on the same validation scenes
(seeds 2,010,000+, p_ref 0). Phase rmse (angle only) and gradient rmse per scene in the starter region (outer 8 px left out), by drift, signal and scene type.
Numbers for phase and gradient are pooled over scenes (root of the mean square), as in trustnet/check_classical.py.
Classical: "expert" (usual workflow) and "best" (adaptive filter, smooth reference, drift correction) from trustnet/classical.py; and the average of the object waves with filter starter (4 to 8 bins), 1/3 and 1/2 of the carrier; as recorded, image 0 alone, moved back by the true drift.
Probe: a small phase bump is put into the second half of the object images only, at a place that moves with the specimen. A network that aligns shows it at the specimen's
place with about half its height; one that ignores later images shows nothing; a plain average smears it out. `at rest`: same bump at a fixed place of the image."""
import argparse, math, sys; sys.path.insert(0, ".")
import numpy as np
import torch
from trustnet_size import gpu, series, train
from trustnet import classical as workflow
from trustnet_size.model import TrustNet, nll, summarise

cx = lambda z: torch.complex(z[:, 0].float(), z[:, 1].float()); cut = lambda z: z[..., 8:-8, 8:-8]
NAMES = ("vacuum excluded", "particles", "vortex", "pn", "smooth")


def errors(a, t):
    """Complex maps -> phase rmse (rad) and gradient rmse (rad/px, central differences as in the starter, but wrapped) per scene"""
    e = a * t.conj(); e = e / e.abs().clamp_min(1e-9); g = cut(e).sum((1, 2)); e = e * (g / g.abs().clamp_min(1e-9)).conj()[:, None, None]
    gy, gx = (e[:, 2:, 1:-1] * e[:, :-2, 1:-1].conj()).angle() / 2, (e[:, 1:-1, 2:] * e[:, 1:-1, :-2].conj()).angle() / 2
    m = lambda z: z.square()[..., 7:-7, 7:-7].mean((1, 2)); return cut(e).angle().square().mean((1, 2)).sqrt(), (m(gy) + m(gx)).sqrt()


def classical(x, st, k, n, move):
    """{name: complex map} from the complete waves"""
    w = torch.complex(x["maps"][:, :, 0], x["maps"][:, :, 1]); S = w.shape[-1]; f = torch.fft.fftfreq(S, device=w.device) * S; d = torch.hypot(f[:, None], f); r = k.norm(dim=1)[:, None, None]
    soft = dict(starter=torch.where(d <= 4, 1.0, torch.where(d < 8, 0.5 * (1 + torch.cos(math.pi * (d - 4) / 4)), 0.0)).expand(len(w), S, S), third=((r / 3 - d) / (0.05 * r / 3) + 0.5).clamp(0, 1), half=((r / 2 - d) / (0.05 * r / 2) + 0.5).clamp(0, 1))

    def avg(v):
        m = v[:, 0]
        for _ in range(2): m = (v * series.turn((v * m.conj()[:, None]).sum((2, 3))).conj()[..., None, None]).mean(1)
        return m
    out = {}
    for q, s in soft.items():
        flt = lambda z: torch.fft.ifft2(torch.fft.fft2(z) * s[:, None]); R = avg(flt(w[:, n:])).conj()
        o = flt(w[:, :n]); out[f"plain {q}"] = avg(o) * R; out[f"true drift {q}"] = avg(flt(series.slide(w[:, :n] * series.turn(R)[:, None], -move))); out[f"image 0 {q}"] = o[:, 0] * R
    return out


def bump(x, n, at):
    """Adds 0.5 rad with a width of 3 px to object images n/2 ... n-1. at: (b, n, 2) places"""
    S = x["maps"].shape[-1]; u = torch.arange(S, device=at.device); p = 0.5 * torch.exp(-((u[:, None] - at[..., 0, None, None])**2 + (u - at[..., 1, None, None])**2) / 18); p[:, :n // 2] = 0
    w = torch.complex(x["maps"][:, :n, 0], x["maps"][:, :n, 1]) * torch.polar(torch.ones_like(p), p); m = x["maps"].clone(); m[:, :n, 0], m[:, :n, 1] = w.real, w.imag
    return {**x, "maps": m}


def respond(net, x, z, cl, n, at, place):
    """Height of the change of the output at `place` (b, 2), in units of the bump"""
    with torch.autocast(z.device.type, torch.bfloat16): y = net(bump(x, n, at), cl)[1]
    c = cx(y) * cx(z).conj(); c = (c * series.turn(c.sum((1, 2))).conj()[:, None, None]).angle(); u = torch.arange(c.shape[-1], device=c.device)
    b = torch.exp(-((u[:, None] - place[:, 0, None, None])**2 + (u - place[:, 1, None, None])**2) / 18); b = b - b.mean((1, 2), keepdim=True); return (c * b).sum((1, 2)) / (b * b).sum((1, 2)) / 0.5


rms = lambda z, axis=None: np.sqrt(np.square(z).mean(axis))


def compare(a, b, reps=2000):
    """Pooled rmse of a against b on the same scenes, in %, with a 95 % bootstrap interval over scenes"""
    i = np.random.default_rng(0).integers(0, len(a), (reps, len(a))); lo, hi = np.percentile(rms(a[i], 1) / rms(b[i], 1), [2.5, 97.5]); return f"{100*(rms(a)/rms(b)-1):+.1f} [{100*lo-100:+.1f}, {100*hi-100:+.1f}]"


def stored(name, i, n, c, dev):
    """Scenes i ... i+15 of the common image set made by trustnet/check_classical.py. For models whose settings are fixed, never for choosing."""
    from trustnet import check_classical
    st, k, t = check_classical.load(name, slice(i, i + 16), n); c.update({q: w.to(dev) for q, w in k.items()}); c["shift"] = c["shift"][:, :n]; t = t.to(dev)
    c["move"] = (torch.linalg.inv(c["back"].float())[:, None] @ c["shift"].float()[..., None])[..., 0]; return st.to(dev), c["nominal"].float(), gpu.measurement(t), t, c["shift"], c


def load(path, dev):
    c = torch.load(path, map_location=dev, weights_only=False); a = c["args"]; nets = {}
    for m, _, o in (w.partition(":") for w in a["models"].split(";") if w):
        w = {**a, **{k: type(a[k])(x) for k, x in (q.split("=") for q in o.split(",") if q)}}
        nets[m] = (train.build(argparse.Namespace(**{"leak": 0.0, "post": 1, "fine": 1, **w})) if w["kind"] != "old" else TrustNet(w["d"], w["depth"], w["heads"], light=w["light"], judge=w["judge"])).to(dev).eval(); nets[m].load_state_dict(c["model"][m])
    return nets, c["step"]


@torch.no_grad()
def main():
    q = argparse.ArgumentParser(); q.add_argument("ckpt"); q.add_argument("n", type=int); q.add_argument("--off", default=""); q.add_argument("--drift", type=float, default=0.0); q.add_argument("--signal", type=float, default=0.0); q.add_argument("--ns", default="4,16"); q.add_argument("--path", default=""); q.add_argument("--set", default=""); q.add_argument("--probe", type=int, default=0); q.add_argument("--pairs", default="")
    a = q.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; nets, step = {}, []
    for c in a.ckpt.split(","): more, k = load(c, dev); assert not set(more) & set(nets); nets.update(more); step.append(k)
    cam, v = gpu.CAMS["T"], gpu.VIEWS["T"]; off = tuple(x.replace("_", " ") for x in a.off.split(",") if x); res = {}
    print(f"{a.ckpt} step {step}", {m: f"{sum(w.numel() for w in z.parameters())/1e6:.2f} M" for m, z in nets.items()}, f"effects off: {off}, drift {a.drift or 'as in training data'}, signal {a.signal or 'as drawn'}")
    for n in map(int, a.ns.split(",")):
        col = {}; add = lambda k, x: col.setdefault(k, []).append(x.float().cpu())
        for i in range(0, a.n, 16):
            c = {}; gen = torch.Generator(dev).manual_seed(i * 100 + n); p = torch.zeros(16, device=dev)
            if a.set: st, nom, y, t, sh, d = stored(a.set, i, n, c, dev)
            else: d = train.draw_scenes(range(2_010_000 + i, 2_010_016 + i), cam); st, nom, y, t, sh, _ = train.stacks(d, n, cam, dev, gen, 0.0, off=off, drift=a.drift, settings=c, signal=a.signal, path=(a.path, i) if a.path else ())
            T = torch.polar(torch.ones_like(t), t); ready = train.prepare(v, st, nom)
            kinds = {m: getattr(net, "kind", "old") for m, net in nets.items()}; new = train.new_inputs({*kinds.values(), "series"}, st, nom, p, c["move"]); x = new["series"]
            for k, z in (("drift", sh[:, -1].norm(dim=1)), ("signal", c["counts"] * c["visibility"]**2), ("kind", d["kind"])): add(k, z)
            for k, z in classical(x, st, gpu.find_spot(torch.fft.fft2(st), nom, 1), n, c["move"]).items():
                for s, e in zip(("phase", "grad"), errors(z, T)): add((k, s), e)
            for k, o in (("expert", workflow.EXPERT), ("best", workflow.BEST)):
                w = workflow.reconstruct(st, nom, **o)
                for s, e in zip(("phase", "grad"), errors(torch.polar(torch.ones_like(t), w["phase"].float()), T)): add((k, s), e)
                add((k, "ok"), ((w["value"] - y).abs() <= 0.03).float())
            place = torch.tensor([64.0, 64.0], device=dev) + 24 * (torch.rand(16, 2, device=dev, generator=gen) - 0.5); rest = place[:, None].expand(16, n, 2)
            for m, net in nets.items():
                dist, z, cl, _ = train.forward(net, v, st, nom, p, ready, new[kinds[m]]); r = y - cl; est, *_ = summarise(dist)
                for s, e in zip(("phase", "grad"), errors(cx(z), T)): add((m, s), e)
                add((m, "nll"), nll(dist, r)); add((m, "ok"), ((est - r).abs() <= 0.03).float())
                if getattr(net, "moved", None) is not None: add((m, "shift error"), (net.moved - c["move"])[:, -1].norm(dim=1))
                if a.probe and kinds[m] != "old":
                    own = rest if kinds[m] == "aligned" else rest + c["move"]
                    add((m, "with specimen"), respond(net, new[kinds[m]], z, cl, n, own, place)); add((m, "at rest"), respond(net, new[kinds[m]], z, cl, n, rest, place))
        r = res[n] = {k: torch.cat(z).numpy() for k, z in col.items()}; use = r["kind"] != 4; D, s = r["drift"], r["signal"]; th = np.quantile(s[use], (1 / 3, 2 / 3))
        groups = {"all": use | True, "objects": use, "drift 0-1": use & (D < 1), "drift 1-4": use & (D >= 1) & (D < 4), "drift >4": use & (D >= 4), "weak": use & (s < th[0]), "middle": use & (s >= th[0]) & (s < th[1]), "strong": use & (s >= th[1]),
                  **{NAMES[j + 1]: r["kind"] == j for j in range(4)}}; groups = {g: w for g, w in groups.items() if w.sum() > 3}
        for what in ("phase", "grad", "nll", "ok", "shift error", "with specimen", "at rest"):
            rows = {k[0]: z for k, z in r.items() if isinstance(k, tuple) and k[1] == what}
            if not rows: continue
            stat = np.median if what in ("shift error", "with specimen", "at rest") else rms if what in ("phase", "grad") else np.mean
            print(f"\n{n} pairs, {what} ({stat.__name__.replace('<lambda>', 'root mean square')} over scenes, vacuum only in 'all')\n{'':20s}" + "".join(f"{g:>10s}" for g in groups) + f"\n{'n':20s}" + "".join(f"{w.sum():10d}" for w in groups.values()))
            for k, z in rows.items(): print(f"{k:20s}" + "".join(f"{stat(z[w]):10.4f}" for w in groups.values()))
        print(f"\n{n} pairs, phase, median scene"); [print(f"{k[0]:20s}" + "".join(f"{np.median(z[w]):10.4f}" for w in groups.values())) for k, z in r.items() if isinstance(k, tuple) and k[1] == "phase" and (k[0] in nets or k[0] == "best")]
        for A, B in (w.split("-") for w in a.pairs.split(",") if w):
            for what in ("phase", "grad"):
                print(f"{n} pairs, {what}, {A} against {B} in %, paired: " + ", ".join(f"{g} {compare(r[A, what][w], r[B, what][w])}" for g, w in groups.items()))
    np.savez_compressed(a.ckpt.split(",")[-1].replace(".pt", "_judge" + ("_easy" if a.off else "") + a.set + a.path + ".npz"), **{f"{n}|{k if isinstance(k, str) else '|'.join(k)}": z for n, r in res.items() for k, z in r.items()})
    print("\n check finished")


if __name__ == "__main__":
    main()
