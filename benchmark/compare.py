"""Compare a phase reconstruction method with ours and the classical ones on the public set.

    python -m benchmark my_method.py [--sizes 128,256] [--pairs 4,16] [--workers 2]
    python -m benchmark classical          an included method: average, default, classical, network

my_method.py must define  reconstruct(objects, references, info) -> phase (S, S) in rad, or a
complex map. Output: a table on the screen, results/NAME/result.json, table.md and picture.png.
Included methods write to reference/NAME/ instead; the comparison reads best classical and our
network from there.
"""
import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from benchmark import score  # noqa: E402
from benchmark.public import SIZES, PublicSet  # noqa: E402

INCLUDED = ("average", "default", "classical", "network")
NAMES = dict(average="plain average", default="published default", classical="best classical", network="our network")
FIELDS = ("phase2", "grad2", "height", "seconds")
_method, _sets = [], {}


def load_method(spec):
    """An included method by name, or a .py file that defines reconstruct() (FILE.py:FUNCTION for another name)"""
    if spec in INCLUDED:
        return importlib.import_module(f"benchmark.methods.{spec}").reconstruct
    spec, _, function = spec.partition(".py:")
    p = Path(spec if spec.endswith(".py") else spec + ".py").resolve()
    s = importlib.util.spec_from_file_location(p.stem, p)
    m = importlib.util.module_from_spec(s)
    sys.path.insert(0, str(p.parent))
    s.loader.exec_module(m)
    return getattr(m, function or "reconstruct")


def public(size):
    if size not in _sets:
        _sets[size] = PublicSet(size)
    return _sets[size]


def one_scene(task):
    """Run the method on scene i and its twin -> numbers of that scene, the map itself if asked"""
    size, pairs, i, feature, keep = task
    ps, run = public(size), _method[0]
    t0 = time.time()
    try:
        z = score.as_wave(run(*ps.scene(i, pairs)), size)
        seconds = time.time() - t0
        phase2, grad2 = score.errors(z, ps.truth[i], ps.ok[i])
        h = np.nan
        if feature:
            zt = score.as_wave(run(*ps.scene(i, pairs, twin=True)), size)
            h = score.height(z, zt, ps.feature[i], ps.ok[i])
    except Exception as e:                       # one bad scene must not stop the run; it counts as failed
        print(f"scene {i} ({size} px, {pairs} pairs) failed: {e!r}"[:300], flush=True)
        return i, (np.nan, np.nan, np.nan, np.nan), None
    return i, (phase2, grad2, h, seconds), (np.angle(z).astype(np.float16) if keep else None)


def start_worker(spec, threads):
    import torch
    torch.set_num_threads(threads)
    _method.append(load_method(spec))


def examples(ps):
    """Scenes shown in the picture: the first simulated one with a specimen at 2 px drift, the first iron one"""
    cell, kind = ps.info["cell"], ps.info["kind"]
    return [int(np.flatnonzero((cell == 1) & (kind != 4))[0]), int(np.flatnonzero(cell == 2)[0])]


def run_method(spec, sizes, pairs_list, workers, threads, feature=True, order=None, quiet=False):
    """-> {(size, pairs): {field: array over scenes}, ('maps', size, pairs): {scene: phase}}"""
    out, t0 = {}, time.time()
    tasks = []
    for size in sizes:
        ps = public(size)
        keep = set(examples(ps)) if size == max(sizes) else set()
        idx = list(range(ps.n)) if order is None else list(order)
        tasks += [(size, p, i, feature, i in keep) for p in pairs_list for i in idx]
        for p in pairs_list:
            out[size, p] = {k: np.full(ps.n, np.nan) for k in FIELDS}
            out["maps", size, p] = {}
    ctx = get_context("spawn")
    if workers > 1:
        pool = ctx.Pool(workers, start_worker, (spec, threads))
        results = pool.imap(one_scene, tasks, chunksize=1)
    else:
        start_worker(spec, threads)
        results = map(one_scene, tasks)
    said = time.time()
    for k, ((size, p, i, _, _), (j, row, z)) in enumerate(zip(tasks, results)):
        for f, v in zip(FIELDS, row):
            out[size, p][f][j] = v
        if z is not None:
            out["maps", size, p][j] = z
        if not quiet and (time.time() - said > 20 or k + 1 == len(tasks)):
            said = time.time()
            rest = (said - t0) / (k + 1) * (len(tasks) - k - 1)
            print(f"  {k + 1}/{len(tasks)} scenes, {said - t0:.0f} s, about {rest:.0f} s left", flush=True)
    if workers > 1:
        pool.close()
        pool.join()
    else:
        _method.clear()
    return out


def save(out, folder):
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, v in out.items():
        if key[0] == "maps":
            arrays.update({f"map_{key[1]}_{key[2]}_{i}": z for i, z in v.items()})
        else:
            arrays.update({f"{key[0]}_{key[1]}_{f}": a for f, a in v.items()})
    np.savez(folder / "scenes.npz", **arrays)


def read(folder):
    """scenes.npz -> the same structure as run_method"""
    f = folder / "scenes.npz"
    if not f.exists():
        return None
    z, out = np.load(f), {}
    for k in z.files:
        part = k.split("_")
        if part[0] == "map":
            out.setdefault(("maps", int(part[1]), int(part[2])), {})[int(part[3])] = z[k]
        else:
            out.setdefault((int(part[0]), int(part[1])), {})[part[2]] = z[k]
    return out


def tables(name, mine, refs, sizes, pairs_list):
    """Markdown tables and a dict for the JSON file"""
    lines, data = [], {}
    pct = lambda v: "—" if not np.isfinite(v[0]) else f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
    num = lambda v, d=3: "—" if not np.isfinite(v) else f"{v:.{d}f}"
    lines += ["## All methods, all scenes", "",
              "Phase and gradient error: rms over scenes (rad, rad/px). Small feature: mean share kept of a 0.5 rad bump.", "",
              "| size | pairs | method | n | failed | phase | gradient | small feature kept | s per scene |",
              "|---|---|---|---|---|---|---|---|---|"]
    every = {NAMES[k]: v for k, v in refs.items()}
    if name not in INCLUDED:
        every[name] = mine
    for size in sizes:
        for p in pairs_list:
            for who, r in every.items():
                if r is None or (size, p) not in r:
                    continue
                s = score.summary(r[size, p], np.ones(len(r[size, p]["phase2"]), bool))
                lines.append(f"| {size} | {p} | {who} | {s['n']} | {s['failed']} | {num(s['phase'])} | {num(s['grad'])} "
                             f"| {num(s['feature'], 2)} | {num(np.nanmedian(r[size, p]['seconds']), 2)} |")
    for size in sizes:
        groups = public(size).groups()
        for p in pairs_list:
            r = mine[size, p]
            lines += ["", f"## {name}: {size} px, {p} pairs", "",
                      "Differences in % of the rms error (negative = yours is better) and in points of the share kept "
                      "(positive = yours keeps more), paired by scene, 95 % bootstrap interval.", "",
                      "| group | n | phase | vs best classical | vs our network | gradient vs best classical | vs our network "
                      "| small feature kept | vs best classical | vs our network |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for g, mask in groups.items():
                s = score.summary(r, mask)
                vs = {k: score.compare(r, refs[k][size, p], mask) if refs.get(k) and (size, p) in refs[k] else None
                      for k in ("classical", "network")}
                cell = lambda k, q: pct(vs[k][q]) if vs[k] else "not run"
                lines.append(f"| {g} | {s['n']} | {num(s['phase'])} | {cell('classical', 'phase')} | {cell('network', 'phase')} "
                             f"| {cell('classical', 'grad')} | {cell('network', 'grad')} | {num(s['feature'], 2)} "
                             f"| {cell('classical', 'feature')} | {cell('network', 'feature')} |")
                data.setdefault(str(size), {}).setdefault(str(p), {})[g] = dict(
                    **s, **{f"vs_{k}": {q: list(v) for q, v in c.items()} for k, c in vs.items() if c})
    lines += ["", "Best classical is told the kind of drift (small or 2 px per image) and uses the version that was "
              "best on tuning scenes of that drift; our network is not told."]
    return "\n".join(lines), data


def picture(name, mine, refs, sizes, pairs_list, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    size, p = max(sizes), max(pairs_list)
    ps = public(size)
    shown = [("truth", None), *[(NAMES[k], refs[k]) for k in ("classical", "network") if refs.get(k)]]
    if name not in ("classical", "network"):
        shown.append((NAMES.get(name, name), mine))
    rows = examples(ps)
    fig, ax = plt.subplots(2 * len(rows), len(shown), figsize=(2.6 * len(shown), 5.2 * len(rows)), squeeze=False)
    for r, i in enumerate(rows):
        t, m = ps.truth[i], score.Q.inside(size) & ps.ok[i]
        for c, (who, res) in enumerate(shown):
            a, b = ax[2 * r, c], ax[2 * r + 1, c]
            if res is None:
                a.imshow(t - t[m].mean(), cmap="twilight_shifted")
                b.imshow(ps.images[i, 0].astype(np.float32), cmap="gray")
                a.set_title(f"truth, scene {i}", fontsize=9)
                b.set_title("object image 0", fontsize=9)
            else:
                ph = res.get(("maps", size, p), {}).get(i)
                if ph is None:
                    a.axis("off"); b.axis("off")
                    continue
                d, _ = score.Q.residual(np.exp(1j * ph.astype(np.float32))[None], t[None], ps.ok[i][None])
                a.imshow(t - t[m].mean() + d[0], cmap="twilight_shifted")
                b.imshow(np.where(m, d[0], np.nan), cmap="RdBu_r", vmin=-0.5, vmax=0.5)
                rms = np.sqrt(np.mean(d[0][m] ** 2))
                a.set_title(who, fontsize=9)
                b.set_title(f"error, rms {rms:.3f} rad", fontsize=9)
            a.axis("off"); b.axis("off")
    fig.suptitle(f"{size} px, {p} pairs. Error colour scale ±0.5 rad; grey = pixels that do not count", fontsize=10)
    fig.tight_layout()
    fig.savefig(file, dpi=110)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("method", help="path to a .py file with reconstruct(), or one of: " + ", ".join(INCLUDED))
    a.add_argument("--name", help="name in the table and folder (default: the file name)")
    a.add_argument("--sizes", default="128,256")
    a.add_argument("--pairs", default="4,16")
    a.add_argument("--workers", type=int, default=2, help="processes (each with --threads threads)")
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--no-feature", action="store_true", help="skip the twin scenes: half the time, no small-feature column")
    a.add_argument("--table-only", action="store_true", help="do not run, only redo the table from saved results")
    q = a.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(q.threads))
    sizes, pairs_list = [int(s) for s in q.sizes.split(",")], [int(p) for p in q.pairs.split(",")]
    assert set(sizes) <= set(SIZES) and set(pairs_list) <= set(range(1, 17))
    included = q.method in INCLUDED
    name = q.name or (q.method if included else Path(q.method.partition(".py:")[0]).stem)
    folder = HERE / ("reference" if included else "results") / name
    if q.table_only:
        mine = read(folder)
    else:
        print(f"{name}: {len(sizes)} sizes x {len(pairs_list)} pair counts x {sum(public(s).n for s in sizes)} scenes"
              f"{'' if q.no_feature else ', each twice (small feature)'}", flush=True)
        mine = run_method(q.method, sizes, pairs_list, q.workers, q.threads, feature=not q.no_feature)
        save(mine, folder)
    refs = {k: read(HERE / "reference" / k) for k in INCLUDED}
    text, data = tables(name, mine, refs, sizes, pairs_list)
    print("\n" + text)
    (folder / "table.md").write_text(text + "\n")
    with open(folder / "result.json", "w") as f:
        json.dump(dict(method=name, sizes=sizes, pairs=pairs_list, groups=data), f, indent=1, default=float)
    picture(name, mine, refs, sizes, pairs_list, folder / "picture.png")
    print(f"\nwritten: {folder.relative_to(HERE.parent)}/result.json, table.md, picture.png")


if __name__ == "__main__":
    main()
