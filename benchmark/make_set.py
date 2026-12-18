"""Make the fixed public set from the simulator, deterministically.

    python -m benchmark.make_set [--workers 2] [--sizes 128,256] [--per-cell 25]
    python -m benchmark.make_set --check          compare the files with CHECKSUMS.txt

Per image size: 4 cells of 25 scenes, {simulated specimens, iron specimens} x {small drift, 2 px per image}.
Every scene has 16 object and 16 reference images (raw counts, float16). A method that uses n pairs
gets the first n of each. Every scene also has a twin: the same scene with a small 0.5 rad bump
added to the specimen (and its own noise), to measure how much of a small feature a method keeps.

Seeds: 4,000,000 + 100,000 * (size code) + 1,000 * (cell) + scene. Nothing else uses 4,000,000+.
"""
import argparse
import hashlib
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

DATA = Path(os.environ.get("BENCHMARK_DATA", HERE / "data"))     # the tests use a small set of their own
CHECKSUMS = HERE / "CHECKSUMS.txt"
FIRST_SEED = 4_000_000
SIZE_CODE = {128: 0, 256: 1}
CELLS = [("simulated", "small"), ("simulated", "2px"), ("iron", "small"), ("iron", "2px")]
PER_CELL = 25
BLOCK = 5                 # scenes simulated together (memory: about 1 GB per worker at 256 px)
PAIRS = 16
MARGIN = 64               # canvas margin in px; holds 30 px of drift over 16 images
BUMP_RAD, BUMP_SIGMA = 0.5, 3.0   # the small feature, as in final/bias.py ("feature all")
FIELDS = ("images", "twins", "truth", "ok", "feature")


def camera(size, drift):
    """The simulator's camera for this size; 2 px per image uses the physicist's settings (gpu.lab)"""
    from dataclasses import replace
    from trustnet_size import gpu
    base = replace(gpu.CAMS["T" if size == 128 else "B"], margin=MARGIN)
    return gpu.lab(base, speed=2.0) if drift == "2px" else base


def seed_of(size, cell, scene):
    return FIRST_SEED + 100_000 * SIZE_CODE[size] + 1_000 * cell + scene


def bump(b, cam, gen):
    """A Gaussian bump of BUMP_RAD near the middle of the canvas (b, canvas, canvas)"""
    spread = 12 * cam.size / 128
    at = cam.canvas / 2 - 0.5 + spread * (2 * torch.rand(b, 2, generator=gen) - 1)
    u = torch.arange(cam.canvas, dtype=torch.float32)
    r2 = (u[:, None] - at[:, 0, None, None]) ** 2 + (u - at[:, 1, None, None]) ** 2
    return BUMP_RAD * torch.exp(-r2 / (2 * BUMP_SIGMA**2))


def block(task):
    """Simulate scenes [start, start + count) of one cell -> dict of arrays"""
    size, cell, start, count = task
    from final import sets
    from trustnet_size import gpu, scenes, size256, train
    sets.DATA = DATA                        # the iron maps are cached here, not in final/data
    torch.set_num_threads(1)
    specimen, drift = CELLS[cell]
    cam = camera(size, drift)
    first = seed_of(size, cell, start)

    def gen(k):
        return torch.Generator().manual_seed(first + k * 10_000_000)

    if specimen == "iron":
        base = seed_of(size, cell, 0)
        parts = [sets.iron_crops(i, cam.canvas, base) for i in range(start, start + count, sets.B)]
        phase, amp, kind = (torch.cat(v)[:count] for v in zip(*parts))
        pixel_nm = torch.full((count,), sets.FE_PX)
    else:
        d = train.draw_scenes(range(first, first + count), cam)
        phase, amp = scenes.raster(d, cam.size, cam.margin, "cpu", gen(1))
        pixel_nm, kind = d["px"], d["kind"]
    phase, amp = phase.float(), amp.float()
    c = gpu.draw(count, PAIRS, pixel_nm, "cpu", cam, gen(3), 0.0)
    images = gpu.image(phase, amp, c, cam, gen=gen(5))
    feature = bump(count, cam, gen(4))
    twins = gpu.image(phase + feature, amp, c, cam, gen=gen(6))
    for x in (images, twins):
        assert torch.isfinite(x).all() and x.max() < 60000
    truth = size256.on_detector(phase, c, cam).numpy()
    on_image = size256.on_detector(feature, c, cam).numpy()
    if specimen == "iron":
        e = slice(cam.margin - 8, cam.margin + cam.size + 8)
        steps = torch.zeros(phase.shape)
        steps[:, e, e] = torch.from_numpy((~sets.steps_ok(phase[:, e, e])).astype(np.float32))
        ok = size256.on_detector(steps, c, cam).numpy() < 0.05
    else:
        ok = np.ones(truth.shape, bool)
    info = dict(
        seed=np.arange(first, first + count), cell=np.full(count, cell), kind=kind.numpy(),
        side=c["nominal"].numpy(), pixel_nm=pixel_nm.numpy(),
        signal=(c["counts"] * c["visibility"] ** 2).numpy(),
        drift_px=(c["shift"][:, -1] - c["shift"][:, 0]).norm(dim=1).numpy() / (PAIRS - 1),
        stretch=np.abs(c["back"].numpy() - np.eye(2)).max((1, 2)))
    return task, dict(images=images.numpy().astype(np.float16), twins=twins.numpy().astype(np.float16),
                      truth=truth.astype(np.float32), ok=ok, feature=on_image.astype(np.float32), info=info)


def path(size, field):
    return DATA / f"{field}_{size}.npy" if field != "info" else DATA / f"info_{size}.npz"


def make(size, per_cell, workers):
    t0 = time.time()
    DATA.mkdir(exist_ok=True)
    if not (DATA / "iron.npz").exists():           # once, before the workers start
        from final import sets
        sets.DATA = DATA
        sets.iron()
    tasks = [(size, cell, s, min(BLOCK, per_cell - s))
             for cell in range(len(CELLS)) for s in range(0, per_cell, BLOCK)]
    n = len(CELLS) * per_cell
    shapes = dict(images=((n, 2 * PAIRS, size, size), np.float16), twins=((n, 2 * PAIRS, size, size), np.float16),
                  truth=((n, size, size), np.float32), ok=((n, size, size), bool), feature=((n, size, size), np.float32))
    tmp = {k: path(size, k).with_suffix(".tmp.npy") for k in FIELDS}
    out = {k: np.lib.format.open_memmap(tmp[k], "w+", dtype=shapes[k][1], shape=shapes[k][0]) for k in FIELDS}
    info, done = [None] * len(tasks), 0
    with get_context("spawn").Pool(workers) as pool:
        for (sz, cell, start, count), r in pool.imap_unordered(block, tasks):
            row = cell * per_cell + start
            for k in FIELDS:
                out[k][row:row + count] = r[k]
            info[tasks.index((sz, cell, start, count))] = r["info"]
            done += 1
            print(f"{size} px: block {done}/{len(tasks)}, {time.time() - t0:.0f} s", flush=True)
    for k in FIELDS:
        out[k].flush()
        del out[k]
        tmp[k].rename(path(size, k))
    np.savez(path(size, "info"), **{k: np.concatenate([b[k] for b in info]) for k in info[0]})
    print(f"{size} px: {n} scenes in {time.time() - t0:.0f} s", flush=True)


def digest(f):
    """sha256 of the array values (not of the file, whose header may differ between numpy versions)"""
    h = hashlib.sha256()
    if f.suffix == ".npz":
        z = np.load(f)
        for k in sorted(z.files):
            h.update(k.encode())
            h.update(np.ascontiguousarray(z[k]).tobytes())
    else:
        x = np.load(f, mmap_mode="r")
        for i in range(0, len(x), 8):
            h.update(np.ascontiguousarray(x[i:i + 8]).tobytes())
    return h.hexdigest()


def files(sizes):
    return [path(s, k) for s in sizes for k in (*FIELDS, "info")]


def write_checksums(sizes):
    lines = [f"{digest(f)}  {f.name}" for f in files(sizes)]
    CHECKSUMS.write_text("\n".join(lines) + "\n")
    print(CHECKSUMS.read_text())


def check():
    want = dict(reversed(line.split()) for line in CHECKSUMS.read_text().splitlines() if line.strip())
    bad = [name for name, h in want.items() if not (DATA / name).exists() or digest(DATA / name) != h]
    for name in want:
        print(("DIFFERENT " if name in bad else "ok        ") + name)
    return not bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", default="128,256")
    p.add_argument("--per-cell", type=int, default=PER_CELL, help="scenes per cell (25; 2 for a quick try)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true", help="only compare the files with CHECKSUMS.txt")
    a = p.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    sizes = [int(s) for s in a.sizes.split(",")]
    for s in sizes:
        make(s, a.per_cell, a.workers)
    if a.per_cell == PER_CELL and sizes == [128, 256]:
        write_checksums(sizes)
    print("SET_DONE")


if __name__ == "__main__":
    main()
