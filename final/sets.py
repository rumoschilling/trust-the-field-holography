"""Fixed image sets, the same for every method.
    python final/sets.py make usual new drift2 fe fe_drift2 [--workers 6]      simulate on the CPU, once -> final/data/NAME_*.npy / .npz
    from final import sets;  s = sets.load("usual", slice(0, 16), pairs=4)     -> images, side (rough stripe direction), truth, ok (pixels that count), info
Sets
  usual     2,840,000+  512 scenes, the simulator's own specimens and settings, as in every judge so far (p_ref 0, no extra walk)
  new       2,842,000+  256 scenes, all with the specimens of specimens.py (large, dark, steep)
  drift2    2,844,000+  256 scenes, the simulator's own specimens, corrected simulator gpu.lab(speed=2): 2 px per image on average over the series (constant or slowing down),
                        stretch and astigmatism coupled (both in half of the scenes)
  tune2     2,843,000+  256 scenes like drift2, only for choosing the settings of the classical workflow at 2 px
  fe        2,846,000+  176 crops (11 places x 16) of the physicist's iron specimens (fe_holography/objects_fe.py, never used for training), usual settings
  fe_drift2 2,846,000+  the same crops with the physicist's example settings in every scene: straight 2 px per image, stretch 0.0349, 500 nm astigmatism
  tune256, score256, fast256, fe256      256 x 256 px images, for networks trained at that size (errors over the whole image; no value, its boxes belong to 128 px):
     tune256 2,841,000+ 128 scenes and score256 2,841,500+ 256 scenes: the simulator's own specimens, corrected drift and stigmator settings with the random walk, as in training; score256 is guarded like score
     fast256 2,845,000+ 128 scenes, 2 px per image      fe256 2,846,500+ 88 crops of the iron specimens, corrected settings
  tune, score           runs/compare_set (2,020,000+ / 2,030,000+), read only. `score` is guarded, see run_nets.py
Every series has 16 object and 16 reference images; n pairs means the first n of each, so drift2 has 6 / 14 / 30 px of drift at 4 / 8 / 16 pairs.
drift2 and the iron sets use a canvas with a 64 px margin (the usual 32 px cannot hold 30 px of drift).
Two truths for every set, `truth(name, i, view)`. "recorded": the phase as the camera sees it at image 0, bent by the stigmator's stretch (up to 4 %, half of the scenes), which no method can know from the images;
networks from Dec 17 afternoon on are trained for it. "specimen": without the stretch; what all scores and all networks before that used. Both are the same where there is no stretch.
    python final/sets.py recorded tune score      the recorded truth of runs/compare_set, from its stored canvas and settings (no network, no image)
`ok`: False within EDGE px of a place where the true phase jumps by more than 1 rad between neighbouring pixels (cube and bar edges, rim of the sphere). No method can resolve these; they are scored separately."""
import argparse, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from scipy import ndimage as ndi
from trustnet_size import gpu, scenes, size256, specimens, train
from trustnet import check_classical as K

DATA, B, N = ROOT / "final/data", 16, 16
WIDE = gpu.Cam(128, (3.5, 6.0), (1, 200), (0.15, 0.6), 128, margin=64)
FIRST = dict(usual=2_840_000, new=2_842_000, drift2=2_844_000, tune2=2_843_000, fe=2_846_000, fe_drift2=2_846_000, tune256=2_841_000, score256=2_841_500, fast256=2_845_000, fe256=2_846_500); COUNT = dict(usual=512, new=256, drift2=256, tune2=256, fe=176, fe_drift2=176, tune256=128, score256=256, fast256=128, fe256=88)
KINDS = ("particles", "vortex", "pn", "smooth", "vacuum")
EDGE, FE_PX = 6, 0.5
FE = {"sphere 40 nm, whole": ("small", (0, 0), (12, 12)), "sphere, middle": ("sphere", (0, 0), (20, 20)), "sphere, rim": ("sphere", "rim", (15, 15)),
      "cube, inside": ("cube", (0, 0), (110, 110)), "cube, edge": ("cube", (200, 0), (25, 110)), "cube, corner": ("cube", (200, 200), (25, 25)), "cube, outside": ("cube", (340, 0), (55, 150)),
      "bar, inside": ("bar", (0, 0), (10, 300)), "bar, side": ("bar", (100, 0), (25, 300)), "bar, end": ("bar", (0, 400), (40, 25)), "bar, outside": ("bar", (0, 540), (150, 50))}          # specimen, place of the crop's centre (rows, columns; px), random offset up to


def two_px(c, n, gen):
    """The physicist's example settings: 2 px per image, stretch 0.0349 and 500 nm astigmatism with one common axis"""
    b = len(c["counts"]); a = 2 * math.pi * torch.rand(b, generator=gen); way = torch.stack([a.sin(), a.cos()], 1)[:, None]
    c["shift"], c["smear"] = 2.0 * torch.arange(n)[None, :, None] * way, 2.0 * gpu.EXPOSURE / (gpu.EXPOSURE + gpu.GAP) * way.expand(b, n, 2)
    c["back"] = gpu.unstretch(torch.full((b,), 0.0349), c["angle"]); c["carrier"] = (c["back"].mT @ c["nominal"][:, :, None])[:, :, 0]; c["astig"] = torch.full((b,), 500.0)


def iron():
    """The physicist's maps once on a large canvas -> {name: (phase, amplitude)}"""
    f = DATA / "iron.npz"
    if not f.exists():
        sys.path.insert(0, str(ROOT / "fe_holography")); import objects_fe as O
        make = dict(small=lambda: O.sphere_vortex(1600, FE_PX, 40.0), sphere=lambda: O.sphere_vortex(1600, FE_PX), cube=lambda: O.cube_uniform(1600, FE_PX), bar=lambda: O.bar_dipole(1600, FE_PX)); out = {}
        for k, g in make.items(): s = O.scene(g(), FE_PX, 0); out[k + "_p"], out[k + "_a"] = (s.electric + s.magnetic).astype(np.float32), s.amplitude.astype(np.float32)
        np.savez(f, **out)
    return f


def iron_crops(i, size, first):
    z = np.load(iron()); ph, am, kind = [], [], []
    for j in range(i, i + B):
        k = j % len(FE); name, at, off = list(FE.values())[k]; rng = np.random.default_rng([first + j, 3]); p, a = z[name + "_p"], z[name + "_a"]
        if at == "rim": t = rng.uniform(0, 2 * np.pi); at = (100 * np.sin(t), 100 * np.cos(t))
        y, x = (int(round(800 + v + rng.uniform(-o, o))) - size // 2 for v, o in zip(at, off)); p, a = p[y:y + size, x:x + size], a[y:y + size, x:x + size]; assert p.shape == (size, size)
        q, m = int(rng.integers(4)), rng.random() < .5; p, a = (np.rot90(v, q) for v in (p, a)); p, a = (v[:, ::-1] if m else v for v in (p, a)); ph.append(p.copy() - np.median(p)); am.append(a.copy()); kind.append(k)
    return torch.from_numpy(np.stack(ph)), torch.from_numpy(np.stack(am)), torch.tensor(kind)


def steps_ok(t):
    """Pixels farther than EDGE px from a true phase step above 1 rad. t (b, 128 + 2 m, ...) may be larger than the image: edges just outside count too"""
    t = t.numpy(); bad = np.zeros(t.shape, bool); d = np.abs(np.diff(t, axis=1)) > 1; bad[:, 1:] |= d; bad[:, :-1] |= d; d = np.abs(np.diff(t, axis=2)) > 1; bad[:, :, 1:] |= d; bad[:, :, :-1] |= d
    return np.stack([ndi.distance_transform_edt(~v) > EDGE if v.any() else np.ones(v.shape, bool) for v in bad])


def job(a):
    name, i = a; torch.set_num_threads(1); first = FIRST[name] + i; assert 2_840_000 <= first < 2_849_000; g = lambda k: torch.Generator().manual_seed(first + k * 10_000_000)
    if name.endswith("256"): cam = gpu.lab(gpu.CAMS["B"], speed=2.0 if name == "fast256" else 0.0)
    else: cam = gpu.CAMS["T"] if name in ("usual", "new") else gpu.lab(gpu.CAMS["T"], speed=2.0) if name in ("drift2", "tune2") else WIDE; 
    glow = None; b = min(B, COUNT[name] - i)
    if name.startswith("fe"): ph, am, kind = (v[:b] for v in iron_crops(i, cam.canvas, FIRST[name])); px = torch.full((b,), FE_PX)
    else:
        d = train.draw_scenes(range(first, first + B), cam); ph, am = scenes.raster(d, cam.size, cam.margin, "cpu", g(1)); px, kind = d["px"], d["kind"]
        if name == "new": ph, am, glow, _ = specimens.vary(ph, am, 1.0, g(2))
    c = gpu.draw(b, N, px, "cpu", cam, g(3), 0.0, walk=name.endswith("256"))
    if name == "fe_drift2": two_px(c, N, g(4))
    st = gpu.image(ph, am, c, cam, gen=g(5), glow=glow); m = cam.margin; w = slice(m, m + cam.size); e = slice(m - 8, m + cam.size + 8); assert torch.isfinite(st).all() and st.max() < 60000
    ok = steps_ok(ph[:, e, e])[:, 8:-8, 8:-8] if name.startswith("fe") else np.ones((b, cam.size, cam.size), bool)
    plain = ph[:, w, w].numpy(); t = size256.on_detector(ph.float(), c, cam).numpy()
    if name.startswith("fe"): z = torch.zeros(ph.shape); z[:, e, e] = torch.from_numpy((~steps_ok(ph[:, e, e])).astype(np.float32)); ok = size256.on_detector(z, c, cam).numpy() < 0.05
    return st.numpy().astype(np.float16), t, plain, am[:, w, w].numpy(), ok, dict(kind=kind.numpy(), seed=np.arange(first, first + b), stretch=np.abs(c["back"].numpy() - np.eye(2)).max((1, 2)), **{k: c[k].numpy() for k in ("counts", "visibility", "nominal", "shift", "carrier", "astig", "linear")}, pixel_nm=px.numpy())


def make(name, workers):
    DATA.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if name.startswith("fe"): iron()
    with get_context("spawn").Pool(workers) as p: rows = p.map(job, [(name, i) for i in range(0, COUNT[name], B)], chunksize=1)
    for k, what in enumerate(("images", "truth", "specimen", "amplitude", "ok")): np.save(DATA / f"tmp_{name}.npy", np.concatenate([r[k] for r in rows])); (DATA / f"tmp_{name}.npy").rename(DATA / f"{name}_{what}.npy")
    np.savez(DATA / f"{name}_info.npz", **{k: np.concatenate([r[5][k] for r in rows]) for k in rows[0][5]}); print(f"{name}: {COUNT[name]} scenes, {time.time() - t0:.0f} s", flush=True)


def info(name):
    """Per-scene settings of the whole set"""
    if name in ("tune", "score"): z = dict(np.load(K.DIR / f"{name}_settings.npz")); return {k: z[k] for k in ("kind", "seed", "counts", "visibility", "nominal", "shift", "pixel_nm")}
    return dict(np.load(DATA / f"{name}_info.npz"))


def px(name): return 256 if name.endswith("256") else 128
def size(name): return len(info(name)["kind"])
def groups_of(name): return list(FE) if name.startswith("fe") else KINDS


def files(name, view="recorded"): return (K.DIR / f"{name}_images.npy", K.DIR / f"{name}_truth.npy" if view == "specimen" else DATA / f"{name}_truth.npy", None) if name in ("tune", "score") else tuple(DATA / f"{name}_{k}.npy" for k in ("images", "specimen" if view == "specimen" else "truth", "ok"))


def recorded(name):
    z = np.load(K.DIR / f"{name}_settings.npz"); ph = np.load(K.DIR / f"{name}_canvas_phase.npy", mmap_mode="r"); back = torch.from_numpy(z["back"]); cam = gpu.CAMS["T"]; assert ph.shape[1] == cam.canvas
    t = torch.cat([size256.on_detector(torch.from_numpy(ph[i:i + 64].copy()), dict(back=back[i:i + 64]), cam) for i in range(0, len(ph), 64)]).numpy(); DATA.mkdir(parents=True, exist_ok=True); np.save(DATA / f"{name}_truth.npy", t)
    d = t - np.load(K.DIR / f"{name}_truth.npy"); d = (d - np.median(d, (1, 2), keepdims=True))[:, 8:-8, 8:-8]; print(f"{name}: recorded truth of {len(t)} scenes; differs from the specimen by {np.sqrt((d**2).mean()):.4f} rad rms over all scenes, in {(np.abs(d).max((1, 2)) > 1e-5).mean():.0%} of them")


def images(name, i, pairs=16):
    """-> images (b, 2 pairs, 128, 128) float32, object images first; rough stripe direction (b, 2)"""
    x = np.load(files(name)[0], mmap_mode="r"); k = np.r_[0:pairs, 16:16 + pairs]; return torch.from_numpy(x[i][:, k].astype(np.float32)), torch.from_numpy(info(name)["nominal"][i]).float()


def truth(name, i=slice(None), view="recorded"):
    """-> true phase, pixels that count"""
    _, t, ok = files(name, view); t = torch.from_numpy(np.load(t, mmap_mode="r")[i].copy()).float(); return t, torch.ones(t.shape, dtype=torch.bool) if ok is None else torch.from_numpy(np.load(ok, mmap_mode="r")[i].copy())


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("what"); q.add_argument("names", nargs="+"); q.add_argument("--workers", type=int, default=6); a = q.parse_args()
    for n in a.names: recorded(n) if a.what == "recorded" else make(n, a.workers)
    print("SETS_DONE")
