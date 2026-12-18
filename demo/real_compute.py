"""Real magnetite series: the slow part. Reconstructs groups of images on a grid of crops and saves maps (local, demo/cache/real/) and small result files (demo/results/real_*).
    python -m demo.real_compute field                         whole-field waves, specimen track, per-image contrast and noise (1 min)
    python -m demo.real_compute maps starter expert classical network [--shard 0/2] [--every 1]     resumable; one line per crop
    python -m demo.real_compute looks classical network [--shard 0/2] [--every 1]                   the first n = 2 ... 16 pairs of every crop, for the replay
    python -m demo.real_compute bars [--every 3]               error bar per pixel of the network with the trained confidence head (when demo/weights/ has one)
    python -m demo.real_compute examples                      small crops of the raw images for the notebook, so that it runs without data/
    then: python -m demo.real_analyse
Network results are kept per model name (methods.MODEL), so another checkpoint does not overwrite them. Why and how: REAL-NOTES.md."""
import argparse, base64, json, math, os, pickle, time
import numpy as np
import torch; torch.set_num_threads(int(os.environ.get("THREADS", 2)))
from demo import methods as M, real_field as F, confidence as C
from trustnet import classical, real_data

CACHE, OUT = M.ROOT / "demo/cache/real", M.ROOT / "demo/results"; CACHE.mkdir(parents=True, exist_ok=True); OUT.mkdir(exist_ok=True)
START, STEP, SIDE_N = 24, 128, 9                                         # the grid: 9 x 9 crops that touch but do not overlap; 24 px from the border = room for the drift
GRID = [(START + STEP * i, START + STEP * j) for i in range(SIDE_N) for j in range(SIDE_N)]
R = lambda a, b, s=1: list(range(a, b, s))
GROUPS = dict(A=R(0, 8), B=R(8, 16), C=R(16, 24), E=R(0, 16, 2), O=R(1, 16, 2), Bstill=R(8, 16), S=R(0, 4), N=R(0, 16), D=R(8, 24))   # image numbers (object and reference). Bstill: crop does not follow the specimen
tag = lambda m: f"network-{M.MODEL}" if m == "network" else m


def stacks():
    """(object, reference), each (30, 1279, 1236) counts; None if the 3.4 GB of raw data are not there"""
    out = []                                                             # read from disk as needed: several processes share one copy in memory
    for w in ("obj", "ref"):
        p = CACHE / f"{w}.npy"
        if not p.exists():
            try: x = real_data.shrunk(w)
            except (FileNotFoundError, OSError, ImportError): return None
            t = p.with_name(f"{w}_{os.getpid()}.npy"); np.save(t, x); t.rename(p); del x
        out.append(np.load(p, mmap_mode="r"))
    return tuple(out)


def field(data=None):
    p = CACHE / "field.pkl"
    if p.exists(): return pickle.loads(p.read_bytes())
    obj, ref = data or stacks(); f = F.Field(obj, ref, real_data.carrier(ref.mean(0))[0]); f.k = real_data.carrier(ref.mean(0))[0]; p.write_bytes(pickle.dumps(f)); return f


def make_field():
    obj, ref = data = stacks(); t = time.time(); f = field(data); n, (a, b) = f.n, f.o.shape[1:]; h = lambda m: np.hanning(m)
    def part(rows, cols): w = np.zeros((a, b)); w[rows, cols] = np.outer(h(len(range(*rows.indices(a)))), h(len(range(*cols.indices(b))))); return w
    parts = dict(top=part(slice(0, a // 2), slice(None)), bottom=part(slice(a // 2, a), slice(None)), left=part(slice(None), slice(0, b // 2)), right=part(slice(None), slice(b // 2, b)), particle=part(slice(round(.35 * a), round(.60 * a)), slice(round(.37 * b), round(.61 * b))))
    track = {k: f.track(part=w).round(3).tolist() for k, w in parts.items()}; c = {w: np.abs(f._factors(x)) for w, x in (("obj", f.o), ("ref", f.r))}; cs = []
    for s, w in ((obj, f.o), (ref, f.r)):                                # stripe contrast = 2 x length of the wave / mean, median over the field; noise = power far from the spots / mean count
        F2 = [np.abs(np.fft.rfft2(x[:1200, :1200] - x[:1200, :1200].mean()))**2 / 1200**2 / x[:1200, :1200].mean() for x in s]; y, x = np.fft.fftfreq(1200)[:, None], np.fft.rfftfreq(1200)[None]
        far = (np.hypot(y, x) > .25) & (np.hypot(y - f.k[0], x - f.k[1]) > .1) & (np.hypot(y + f.k[0], x + f.k[1]) > .1)
        cs.append(dict(counts=s.mean((1, 2)).round(2).tolist(), contrast=(2 * np.median(np.abs(w), (1, 2)) * ref.mean() / s.mean((1, 2))).round(4).tolist(), noise=[round(float(v[far].mean()), 4) for v in F2]))
    json.dump(dict(shift=f.s.round(3).tolist(), shift_parts=track, object=cs[0], reference=cs[1], k=f.k.tolist(), pixel_nm=3 * real_data.PIXEL_NM), open(OUT / "real_images.json", "w")); print(f"field: {time.time() - t:.0f} s, last shift {f.s[-1].round(2)} px")


def origin(f, crop, frames, follow=True):
    """Corner of the crop for a group whose first image is frames[0]: it follows the specimen in whole pixels. -> corner, what is left (px)"""
    s = f.s[frames[0]] if follow else np.zeros(2); w = np.round(s).astype(int); return (crop[0] + w[0], crop[1] + w[1]), f.s[frames[0]] - w


def cut(data, corner, frames): r, c = corner; return torch.from_numpy(np.concatenate([s[frames, r:r + 128, c:c + 128] for s in data]).astype(np.float32))


@torch.no_grad()
def reconstruct(method, sts, side):
    """Several series of equal length at once -> list of methods.Result; the network's with its error bar per pixel"""
    if method == "network": return C.run_batch(torch.stack(sts), side[None].expand(len(sts), 2))
    if method == "starter": return [M.run(method, s, side) for s in sts]
    r = classical.reconstruct(torch.stack(sts), side[None].expand(len(sts), 2), **dict(expert=classical.EXPERT, classical=classical.BEST)[method]); g = lambda k, i: float(r[k][i]) if k in r else math.nan
    return [M.Result(r["phase"][i].numpy(), g("value", i), g("half_width", i), None, dict(prob=g("prob", i), shift=None if r["shift"] is None else r["shift"][i].numpy())) for i in range(len(sts))]


pack = lambda p: np.clip(np.round((p - np.median(p)) * 1000), -32767, 32767).astype(np.int16)                    # phase in mrad
def numbers(r): return dict(value=r.value, half=r.half_width, own=r.extra.get("own", r.value), prob=r.extra.get("prob"), shift=None if r.extra.get("shift") is None else np.round(r.extra["shift"], 3).tolist())


def units(a): i, n = map(int, a.shard.split("/")); return [g for j, g in enumerate(GRID[::a.every]) if j % n == i]


def maps(a):
    data, f = stacks(), field(); side = torch.tensor(f.k, dtype=torch.float32); todo = [(g, m) for g in units(a) for m in a.methods]; t = time.time(); done = 0
    for j, (g, m) in enumerate(todo):
        p = CACHE / f"maps_{tag(m)}_{g[0]}_{g[1]}.npz"
        if p.exists(): continue
        keep, row = {}, {}
        for n in sorted({len(v) for v in GROUPS.values()}):
            names = [k for k, v in GROUPS.items() if len(v) == n]; at = [origin(f, g, GROUPS[k], k != "Bstill") for k in names]; res = reconstruct(m, [cut(data, o, GROUPS[k]) for k, (o, _) in zip(names, at)], side)
            for k, r, (o, rest) in zip(names, res, at):
                keep[k] = pack(r.phase); row[k] = numbers(r) | dict(rest=rest.round(4).tolist())
                if r.sigma is not None: keep[k + "_sigma"] = r.sigma.astype(np.float16)
                if "grad95" in r.extra: keep[k + "_grad95"] = r.extra["grad95"].astype(np.float16)
        tmp = p.with_suffix(".tmp.npz"); np.savez_compressed(tmp, info=json.dumps(row), **keep); tmp.rename(p); done += 1
        print(f"maps {j + 1}/{len(todo)} {tag(m)} {g}: {(time.time() - t) / done:.1f} s each, {(time.time() - t) / done * (len(todo) - j - 1) / 60:.0f} min left", flush=True)
    print("DONE")


def bars(a):
    """Error bar per pixel of the network (confidence.py) for groups A, B, C, once a trained head exists; saved apart from the maps, per model and head"""
    head = C.load(); assert head is not None, "no trained confidence head yet (demo/weights/)"; name = head.info.get("name", "head"); data, f = stacks(), field(); side = torch.tensor(f.k, dtype=torch.float32); t = time.time(); todo = units(a); done = 0
    for j, g in enumerate(todo):
        p = CACHE / f"bars_{tag('network')}_{name}_{g[0]}_{g[1]}.npz"
        if p.exists(): continue
        at = [origin(f, g, GROUPS[k]) for k in "ABC"]; res = C.run_batch(torch.stack([cut(data, o, GROUPS[k]) for k, (o, _) in zip("ABC", at)]), side[None].expand(3, 2))
        np.savez_compressed(p, **{f"{k}_sigma": r.sigma.astype(np.float16) for k, r in zip("ABC", res)}, **{f"{k}_phase": pack(r.phase) for k, r in zip("ABC", res)}); done += 1
        print(f"bars {j + 1}/{len(todo)}: {(time.time() - t) / done:.1f} s each", flush=True)
    print("DONE")


def looks(a):
    data, f = stacks(), field(); side = torch.tensor(f.k, dtype=torch.float32); t = time.time(); todo = units(a); i = a.shard.replace("/", "of")
    for m in a.methods:
        have = {tuple(json.loads(l)["crop"]) for q in OUT.glob(f"real_looks_{tag(m)}_*.jsonl") for l in open(q)}; done = 0
        with open(OUT / f"real_looks_{tag(m)}_{i}.jsonl", "a") as out:
            for j, g in enumerate(todo):
                if g in have: continue
                full = cut(data, g, R(0, 16)); con = M.starter_pairs(full, side)[1]; rows = []
                for n in range(2, 17):
                    r = M.run(m, M.first(full, n), side); q = numbers(r); q.pop("shift"); rows.append(dict(n=n, value=q["value"], own=q["own"], spread=q["half"], prob=q["prob"], contrast=float(np.median(con[:n]))))
                out.write(json.dumps(dict(crop=g, looks=rows)) + "\n"); out.flush(); done += 1
                print(f"looks {tag(m)} {j + 1}/{len(todo)}: {(time.time() - t) / done:.1f} s each, {(time.time() - t) / done * (len(todo) - j - 1) / 60:.0f} min left", flush=True)
        t = time.time()
    print("DONE")


def examples():
    """Two crops by rule: the middle of the grid (there is the particle), and the corner crop farthest from it at the end of the list. 24 + 24 images with 8 px of rim, counts rounded to whole electrons -> 8 or 16 bit PNG"""
    from PIL import Image
    data, f = stacks(), field(); meta = {}
    for name, (r, c) in dict(particle=GRID[len(GRID) // 2], empty=GRID[-1]).items():
        for w, s in zip(("object", "reference"), data):
            x = np.round(s[:24, r - 8:r + 136, c - 8:c + 136]).clip(0, 255).astype(np.uint8); Image.fromarray(x.reshape(4, 6, 144, 144).swapaxes(1, 2).reshape(576, 864)).save(OUT / f"real_{name}_{w}.png", optimize=True)
        meta[name] = dict(crop=[r, c], above255=int((s[:24, r - 8:r + 136, c - 8:c + 136] > 255).sum()))
    json.dump(meta, open(OUT / "real_examples.json", "w")); print(meta)


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("step", choices=("field", "maps", "looks", "examples", "bars")); q.add_argument("methods", nargs="*"); q.add_argument("--shard", default="0/1"); q.add_argument("--every", type=int, default=1); a = q.parse_args()
    dict(field=make_field, examples=examples).get(a.step, lambda: dict(maps=maps, looks=looks, bars=bars)[a.step](a))()
