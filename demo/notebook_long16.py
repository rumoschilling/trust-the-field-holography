"""Helpers for notebooks/trust_the_field_long16.ipynb (built from demo/notebook_long16_source.py by demo/build_notebook_long16.py).
Network long16 (series2, width 16, model "fix", trained 3 h at 128 px, one run), file models/long16.pt. Nothing is cached: every number is computed when called.
Same settings as demo/overlay_final.py (simulated scene rule; real region: 8 pairs, 416 px run, inner 384 kept, classical with scaled band, display-only sign flip);
the arithmetic of the real comparison follows overlay_final.analyse."""
import os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np, torch
from demo import methods as M
from trustnet import classical as W
from trustnet_size import size256 as S

CKPT, NAME = ROOT / "models/long16.pt", "fix"

# Simulated scene, rule written before looking (as in overlay_final.py): first seed >= 2,610,000 whose kind is "particles" and whose true right-minus-left value has |value| >= 0.3 rad.
SIM_FIRST, SIM_KIND, SIM_MIN_VALUE = 2_610_000, "particles", 0.3
# Real region (as in overlay_final.py)
CENTRE, N_PAIRS, SHOW, MARGIN = (600, 600), 8, 384, 16
RUN = SHOW + 2 * MARGIN
SIGN = -1        # DISPLAY ONLY: a specimen raises the phase (positive mean inner potential); our maps use the opposite sign convention (sideband choice).
PIXEL_NM = 3 * 0.1452267


NETWORKS = dict(long16=ROOT / "models/long16.pt", final256=ROOT / "models/final256.pt")      # both hold one model named "fix"


def load(which="long16"):
    global CKPT
    CKPT = NETWORKS[which]; return S.load(str(CKPT), "cpu")[NAME][0]


def pick_scene():
    seed = SIM_FIRST
    while True:
        s = M.scene(seed)
        if s.info["kind"] == SIM_KIND and abs(s.value) >= SIM_MIN_VALUE: return s
        seed += 1


def sim(net, s, n):
    """first n pairs of scene s -> dict(network=phase, classical=phase), rms phase error of each against the truth (M.errors: one free offset, outer 8 px left out)"""
    st = M.first(s, n); w, _ = S.run(net, st[None], s.side[None]); maps = dict(network=W.unwrap(w)[0].numpy(), classical=M.run("classical", st, s.side).phase)
    return maps, {k: M.errors(v, s.truth)[0] for k, v in maps.items()}


def data_present():
    return all((ROOT / f"data/magnetite/stack_{w}_minus.dm4").exists() for w in ("obj", "ref")) or all((ROOT / f"demo/cache/real/{w}.npy").exists() for w in ("obj", "ref"))


def rim_mask(size, rim=8):
    m = np.zeros((size, size), bool); m[rim:-rim, rim:-rim] = True; return m


def diff_to(phase, wave, ok):
    """phase map minus a wave: angle, one free overall phase and mean removed (the zero of a phase has no meaning)"""
    z = np.exp(1j * (phase - np.angle(wave))); z = z / np.abs(z); dd = np.angle(z * np.exp(-1j * np.angle(z[ok].sum()))); return dd - dd[ok].mean()


def real(net):
    """Real magnetite region: network and best classical on images 0-7, run at RUN px, inner SHOW px kept. -> dict per method: shown (display, SIGN applied, film = 0), diff (to the average
    of the 22 unseen pairs, SIGN applied), rms, rms_clean (without the noise of that average: product of the differences to two independent halves of the unseen pairs)"""
    from demo import real_compute as RC
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    f = RC.field(); obj, ref = RC.stacks(); side = torch.tensor(f.k, dtype=torch.float32); G = list(range(N_PAIRS)); size = RUN
    assert (f.s[G[0]] == 0).all(), "the region follows image 0"
    r0, c0 = CENTRE[0] - size // 2, CENTRE[1] - size // 2
    raw = np.stack([s[G, r0:r0 + size, c0:c0 + size].astype(np.float32) for s in (obj, ref)]); st = torch.from_numpy(raw.reshape(-1, size, size))
    t = time.time(); w, _ = S.run(net, st[None], side[None]); tn = time.time() - t
    others = [i for i in range(f.n) if i not in G]; crop = lambda fr: f.crop(f.spectrum(fr), r0, c0, size)
    with S.classical_at(size):
        t = time.time(); cl = W.reconstruct(st[None], side[None], **W.BEST, path=dict(band=round(10 * size / 128)))["phase"][0].numpy(); tc = time.time() - t
        net_u = W.unwrap(w)[0].numpy()
        held = crop(others); held_u = W.unwrap(torch.from_numpy(held.astype(np.complex64))[None])[0].numpy()
    d = dict(network=net_u, classical=cl, held=held, held_u=held_u, held1=crop(others[::2]), held2=crop(others[1::2]), raw1=raw[0, 0])
    m = MARGIN; d = {k: v[m:m + SHOW, m:m + SHOW] for k, v in d.items()}; size = SHOW
    yy, xx = np.mgrid[:size, :size]; film = np.hypot(yy - size / 2, xx - size / 2) > 0.37 * size; ok = rim_mask(size); res = dict(seconds=dict(network=tn, classical=tc), n_unseen=len(others), raw1=d["raw1"])
    for k in ("network", "classical"):
        e = d[k] - d["held_u"]; turn = np.round((e - np.median(e[ok])) / (2 * np.pi)) != 0
        diff = diff_to(d[k], d["held"], ok); d1, d2 = diff_to(d[k], d["held1"], ok), diff_to(d[k], d["held2"], ok)
        res[k] = dict(shown=SIGN * (d[k] - np.median(d[k][film & ~turn])), diff=SIGN * diff, rms=float(np.sqrt((diff[ok] ** 2).mean())),
                      rms_clean=float(np.sqrt(max((d1 * d2)[ok].mean(), 0))), fault_share=float((turn & ok).sum() / ok.sum()))
    return res


def stopping(s, tol=0.03):
    """The stopping rule on scene s, pair by pair, with acceptable error tol (rad). Uses the calibrated rule "network final + classical" (demo/decide.json):
    network final256, checked against best classical. -> list of Decision (demo/decide.py), the last one final"""
    from demo import decide as D
    net = M.network(str(NETWORKS["final256"]), "fix")
    run = lambda method, stack, side: M.network_batch(stack[None], side[None], net=net)[0] if method == "network" else M.run(method, stack, side)
    d, out = D.Decider("network+classical", model="final", tol=tol), []
    for n in range(2, M.MAX_PAIRS + 1):
        _, seen = D.look("network+classical", M.first(s, n), s.side, run); q = d.step(seen); out.append(q)
        if q.done: break
    return out


def confidence(net, s, n=16):
    """Per-pixel 95 % error bar of long16 on the first n pairs of scene s, from the small confidence head trained for long16 (demo/weights/confidence_long16.json,
    demo/train_confidence.py). -> phase (aligned to the truth), sigma (95 % half width, rad), |error| (rad), share of pixels (outer 8 px left out) with |error| <= sigma"""
    from demo import confidence as C
    head = C.load(ROOT / "demo/weights/confidence_long16.json")
    r = C.run_batch(M.first(s, n)[None], s.side[None], net=net, head=head)[0]
    ph = M.align(r.phase, s.truth); err = np.abs(np.angle(np.exp(1j * (ph - s.truth)))); ok = rim_mask(len(err))
    return ph, r.sigma, err, float((err <= r.sigma)[ok].mean())


def rule_summary():
    """The stopping rule's numbers on its 1,024 calibration scenes (demo/decide.json, 'network final + classical')"""
    import json
    d = json.loads((ROOT / "demo/decide.json").read_text())["network final + classical"]["on_calibration"]
    return dict(accepted=d["accepted"] / 1024, wrong=d["wrong"] / max(d["accepted"], 1), pairs=d["mean_pairs"])
