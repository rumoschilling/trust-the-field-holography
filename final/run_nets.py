"""Runs networks on fixed image sets and keeps their complete output, so that every later table and picture needs no second run.
    python final/run_nets.py CHECKPOINT:MODEL=NAME[,...] SET[,SET2] [--pairs 16,4] [--n 0] [--turns 0] [--workers 5]
-> final/out/nets/NAME/SET_PAIRS[_tT]_START.npz (blocks of 16 scenes, finished blocks are skipped; a changed checkpoint under the same NAME is refused)
   z = phasor map (b, 2, 128, 128) as float16; logit, mean, logs = density of (true value - zero); zero = the classical value used as zero point
--reach R: the first search for the drift goes to R px instead of 24 (no training needed); saved under NAME+R.
--again K: K more passes of the drift search with a window that moves with the specimen (series2.Align, no training needed); saved under NAME~K.
--duty 0.1: use the GPU for a tenth of the time only (when a training run shares it).
--turns T: variant T of the input, 1-7: all images together turned by T % 4 quarter turns and, from 4 on, mirrored first; the map is turned back before it is saved.
   Nothing is averaged or left out: every variant holds all pixels of all images.
Scoring images (`score`) are used ONCE: refused without --final, and every such run is written to final/score_looks.log."""
import argparse, hashlib, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, torch
from final import sets
from trustnet_size import gpu, series2, size256, train
OUT, VIEW, B = ROOT / "final/out/nets", gpu.VIEWS["T"], 16
tag = lambda t: f"_t{t}" if t else ""


def turn(x, t):
    """Images or maps (..., S, S): mirrored left-right if t >= 4, then t % 4 quarter turns"""
    return torch.rot90(x.flip(-1) if t >= 4 else x, t % 4, (-2, -1))
def back(x, t): x = torch.rot90(x, -(t % 4), (-2, -1)); return x.flip(-1) if t >= 4 else x
def turn_side(k, t):
    """The same for a direction (row, column). rot90 sends (row, column) to (-column, row)"""
    r, c = k[:, 0], -k[:, 1] if t >= 4 else k[:, 1]
    for _ in range(t % 4): r, c = -c, r
    return torch.stack([r, c], 1)


@torch.no_grad()
def run(net, st, side, p_ref=0.0, chunk=4):
    """-> phasor map (b, 2, S, S), density (logit, mean, logs), its zero point. At other sizes than 128 the density is not meaningful (the boxes are elsewhere)"""
    out = []
    for q in torch.arange(len(st)).split(max(1, chunk * 128**2 // st.shape[-1]**2)):
        s, k = st[q], side[q]; p = torch.full((len(s),), float(p_ref), device=st.device)
        if s.shape[-1] == 128: ready = train.prepare(VIEW, s, k); x = train.new_inputs({"series"}, s, k, p, None)["series"]; d, z, zero, _ = train.forward(net, VIEW, s, k, p, ready, x)
        else:
            x, zero = size256.inputs(s, k, p), torch.zeros(len(s), device=st.device)
            with torch.autocast(st.device.type, torch.bfloat16): d, z = net(x, zero)
        out.append([v.float().cpu() for v in (z, d[0], d[1], d[2], zero)])
    return [torch.cat(v) for v in zip(*out)]


def main():
    q = argparse.ArgumentParser(); q.add_argument("nets"); q.add_argument("sets"); q.add_argument("--pairs", default="16,4"); q.add_argument("--n", type=int, default=0); q.add_argument("--turns", default="0"); q.add_argument("--threads", type=int, default=2); q.add_argument("--workers", type=int, default=5); q.add_argument("--chunk", type=int, default=4); q.add_argument("--duty", type=float, default=1.0); q.add_argument("--reach", type=float, default=0.0); q.add_argument("--again", type=int, default=0); q.add_argument("--final", action="store_true"); a = q.parse_args()
    t0, todo = time.time(), []
    for spec in a.nets.split(","):
        path, _, rest = spec.partition(":"); model, _, name = rest.partition("="); name = (name or model) + (f"+{a.reach:.0f}" if a.reach else "") + (f"~{a.again}" if a.again else ""); sha = hashlib.md5(Path(path).read_bytes()).hexdigest()[:12]; d = OUT / name; d.mkdir(parents=True, exist_ok=True); f = d / "checkpoint.txt"
        line = f"{sha} {path}:{model}"
        if f.exists(): assert f.read_text().split()[0] == sha, f"{name} was run with another checkpoint ({f.read_text()}): choose a new name"
        f.write_text(line)
        for s in a.sets.split(","):
            if s in ("score", "score256"):
                assert a.final, "the scoring images are used once, after the coordinator has named the final checkpoint: add --final then"
                with open(ROOT / "final/score_looks.log", "a") as g: g.write(f"{time.strftime('%F %T')} {name} {line} pairs {a.pairs} turns {a.turns}\n")
            N = min(a.n or 10**9, sets.size(s))
            todo += [(name, s, n, t, i, path, model, a) for t in map(int, a.turns.split(",")) for n in map(int, a.pairs.split(",")) for i in range(0, N, B)]
    todo = [w for w in todo if not (OUT / w[0] / f"{w[1]}_{w[2]}{tag(w[3])}_{w[4]}.npz").exists()]; cost = sum(w[2] for w in todo); done = 0; said = time.time(); gpu_here = torch.cuda.is_available()
    with get_context("spawn").Pool(1 if gpu_here else a.workers) as p:                                      # several small processes: one with many threads stalls as soon as anything else runs on the laptop
        for name, s, n, t, i in p.imap(job, todo, chunksize=1):
            done += n
            if time.time() - said > 30: said = time.time(); print(f"{name} {s} {n} pairs variant {t} scene {i}: {100 * done / cost:.0f} %, {said - t0:.0f} s, rest about {(said - t0) * (cost - done) / done:.0f} s", flush=True)
    print(f"NETS_DONE {time.time() - t0:.0f} s", flush=True)


_NET = {}


def job(w):
    name, s, n, t, i, path, model, a = w; torch.set_num_threads(a.threads); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in _NET:
        _NET.clear(); net = _NET[name] = size256.load(path, dev)[model][0]
        if a.reach: net.align.grid0 = series2.disc(a.reach, 3.0).to(dev)
        if a.again: net.align.again = a.again
    st, side = sets.images(s, slice(i, i + B), n); x, k = turn(st, t).contiguous(), turn_side(side, t); t1 = time.time()
    if a.duty >= 1: z, *d = run(_NET[name], x.to(dev), k.to(dev), chunk=a.chunk)
    else:                                                             # beside a training run on the same GPU: work, then sleep, in small steps
        rows = []
        for q in range(0, len(x), a.chunk): t1 = time.time(); rows.append(run(_NET[name], x[q:q + a.chunk].to(dev), k[q:q + a.chunk].to(dev), chunk=a.chunk)); time.sleep((time.time() - t1) * (1 / a.duty - 1))
        z, *d = (torch.cat(v) for v in zip(*rows))
    f = OUT / name / f"{s}_{n}{tag(t)}_{i}.npz"; g = f.with_name("tmp_" + f.name); np.savez(g, z=back(z, t).numpy().astype(np.float16), **{k: v.numpy() for k, v in zip(("logit", "mean", "logs", "zero"), d)}); g.rename(f); return w[:5]


def stored(name, s, n, t=0, scenes=None):
    """Everything saved for one network on one set -> dict of arrays, z as complex64"""
    N = scenes or sets.size(s); rows = [np.load(OUT / name / f"{s}_{n}{tag(t)}_{i}.npz") for i in range(0, N, B)]; r = {k: np.concatenate([w[k] for w in rows])[:N] for k in ("z", "logit", "mean", "logs", "zero")}
    r["z"] = r["z"][:, 0].astype(np.float32) + 1j * r["z"][:, 1].astype(np.float32); return r


if __name__ == "__main__": main()
