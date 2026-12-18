"""The real magnetite (Fe3O4) series: a method against held-out images (optional, 3.4 GB download).

    python -m benchmark.real --download             once: the two image stacks from Zenodo into data/magnetite/
    python -m benchmark.real my_method.py           also: average, default, classical, network

There is no truth for real images. The method gets 8 object and 8 reference images of a 128 px
crop. From the other images of the series two independent plain averages B1 and B2 are made
(demo/real_field.py); the mean of (B1 - map) * (B2 - map) is an unbiased estimate of the squared
error of the map, because the noises of B1 and B2 are independent. What all images share (a wrong
reference, lens errors, detail finer than the averages' limit) is not seen.
One field of view with about 100 nm particles: the crops are neighbours and share images, so n crops
are not n independent tests. The images are binned 3 x 3, as in all our work on this series.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

RECORD = 21108532                      # zenodo.org/records/21108532, magnetite holograms
FILES = ("stack_obj_minus.dm4", "stack_ref_minus.dm4")
GROUPS = ("A", "C")                    # images 0-7 and 16-23 (demo/real_compute.py)


def download():
    """The two stacks into data/magnetite/, checked against Zenodo's md5"""
    target = ROOT / "data/magnetite"
    target.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}", timeout=60) as r:
        listing = {f["key"]: f for f in json.load(r)["files"]}
    for name in FILES:
        f, want = target / name, listing[name]["checksum"].removeprefix("md5:")
        if f.exists() and md5(f) == want:
            print(f"{name}: already there")
            continue
        print(f"{name}: {listing[name]['size'] / 1e9:.1f} GB ...", flush=True)
        part = f.with_suffix(".part")
        urllib.request.urlretrieve(f"https://zenodo.org/api/records/{RECORD}/files/{name}/content", part)
        assert md5(part) == want, f"{name}: md5 differs, download again"
        part.rename(f)
    print("data/magnetite complete")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def crops():
    """The crops of demo/real_models.py: 6 on particles, 4 on the film edge, 10 flat -> [(kind, (row, column))]"""
    kinds = {(c["r"], c["c"]): c["kind"] for c in json.load(open(ROOT / "demo/results/real_crops.json"))}
    from demo import real_compute as RC
    inside = lambda g: 90 < g[0] < 1020 and 90 < g[1] < 980
    part = [g for g in RC.GRID if kinds[g] == "particle"]
    edge = [g for g in RC.GRID if kinds[g] == "film edge" and inside(g)][:4]
    flat = [g for g in RC.GRID if kinds[g] == "flat" and inside(g)][::4]
    return [("particle", g) for g in part] + [("film edge", g) for g in edge] + [("flat", g) for g in flat]


def run(reconstruct, quiet=False, drift="small"):
    """-> list of rows (kind, crop, group, error^2, error^2 without the best plane)"""
    from benchmark import score
    from demo import real_compute as RC, real_field as F
    from trustnet import real_data
    data = RC.stacks()
    if data is None:
        raise SystemExit("data/magnetite is missing: run  python -m benchmark.real --download  first")
    obj, ref = data
    f = RC.field(data)
    IN, Y, X = F.IN, F.Y, F.X
    plane = np.stack([v[IN].ravel() for v in (np.ones_like(Y), Y, X)], 1)
    flatten = lambda d: d[IN].ravel() - plane @ np.linalg.lstsq(plane, d[IN].ravel(), rcond=None)[0]
    held = {}
    for k in GROUPS:
        other = [i for i in range(f.n) if i not in RC.GROUPS[k]]
        held[k] = (f.spectrum(other[::2]), f.spectrum(other[1::2]))
    info = dict(side=np.asarray(f.k) * 128, period_px=float(1 / np.hypot(*f.k)), pixel_nm=3 * real_data.PIXEL_NM,
                size=128, pairs=len(RC.GROUPS["A"]), drift=drift)
    rows, t0 = [], time.time()
    for kind, g in crops():
        for k in GROUPS:
            (r, c), rest = RC.origin(f, g, RC.GROUPS[k])
            frames = RC.GROUPS[k]
            o = obj[frames, r:r + 128, c:c + 128].astype(np.float32)
            rf = ref[frames, r:r + 128, c:c + 128].astype(np.float32)
            phase = np.angle(score.as_wave(reconstruct(o, rf, info), 128))
            b1, b2 = (f.crop(s, g[0] - rest[0], g[1] - rest[1]) for s in held[k])
            d1, d2 = F.difference(phase, b1)[0], F.difference(phase, b2)[0]
            rows.append((kind, g, k, float((d1 * d2)[IN].mean()), float((flatten(d1) * flatten(d2)).mean())))
        if not quiet:
            print(f"  {kind} {g}: {time.time() - t0:.0f} s", flush=True)
    return rows


def table(results):
    """results: {method: rows} -> markdown"""
    from final import metrics as Q
    kinds = ("particle", "film edge", "flat")
    out = ["| method | crop kind | n crops x groups | error (rad) | without plane (rad) | vs best classical (paired, %) |",
           "|---|---|---|---|---|---|"]
    best = results.get("best classical")
    for name, rows in results.items():
        for kind in kinds:
            e = np.array([r[3] for r in rows if r[0] == kind])
            flat = np.array([r[4] for r in rows if r[0] == kind])
            vs = "—"
            if best is not None and name != "best classical":
                b = np.array([r[3] for r in best if r[0] == kind])
                v = Q.ratio(np.clip(e, 1e-12, None), np.clip(b, 1e-12, None))
                vs = f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]"
            root = lambda a: np.sqrt(max(a.mean(), 0))
            out.append(f"| {name} | {kind} | {len(e)} | {root(e):.3f} | {root(flat):.3f} | {vs} |")
    out += ["", "Error = unbiased estimate against two averages of held-out images; squared errors can come out "
            "slightly negative per crop and are clipped at 0 only for the paired ratio. Crops share images: "
            "the intervals are too narrow."]
    return "\n".join(out)


def main():
    from benchmark import compare
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("method", nargs="?", help="a .py file with reconstruct(), or average, default, classical, network")
    a.add_argument("--download", action="store_true")
    a.add_argument("--threads", type=int, default=2)
    q = a.parse_args()
    if q.download:
        download()
    if not q.method:
        return
    import torch
    torch.set_num_threads(q.threads)
    name = q.method if q.method in compare.INCLUDED else Path(q.method.partition(".py:")[0]).stem
    cache = HERE / "reference" / "real"
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    for ref, label in (("classical", "best classical"), ("classical_2px", "best classical, 2 px version"),
                       ("network", "our network")):
        f = cache / f"{ref}.json"
        if f.exists() and not ref.startswith(q.method):
            results[label] = [tuple(r) for r in json.loads(f.read_text())]
    print(f"{name}: {len(crops())} crops x {len(GROUPS)} groups of 8 pairs", flush=True)
    rows = run(compare.load_method(q.method))
    if q.method in compare.INCLUDED:
        (cache / f"{q.method}.json").write_text(json.dumps(rows))
        name = compare.NAMES[q.method]
    results[name] = rows
    if q.method == "classical":                 # real data: both versions, quote the better
        print("best classical, version for 2 px per image", flush=True)
        rows = run(compare.load_method(q.method), drift="2px")
        (cache / "classical_2px.json").write_text(json.dumps(rows))
        results["best classical, 2 px version"] = rows
    text = table(results)
    folder = (cache if q.method in compare.INCLUDED else HERE / "results" / name)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ("real_table.md" if q.method not in compare.INCLUDED else f"{q.method}_table.md")).write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
