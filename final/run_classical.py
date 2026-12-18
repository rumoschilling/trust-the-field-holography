"""The workflows without a network on the same fixed image sets (final/sets.py).
    python final/run_classical.py SET[,SET2] [--pairs 16,4] [--methods best,expert2,expert] [--workers 4]
-> final/out/classical/METHOD/SET_PAIRS_START_CODE.npz: phase (the angle, float16), value, half (half of the 95 % interval, nan = the method has none), failed. CODE = version of the code; finished blocks are skipped
  best     trustnet/classical.py BEST, the final version of Dec 16. Searches for drift up to 14 px only: not fair on the sets with 2 px per image (final/score.py uses best_fast there)
  best_fast  BEST for large drift, settings of size256check/judge.py (CLASSICAL, tuned in size256check/tune_classical.py): search to 56 px, expected speed 2 px per image, small irregular steps allowed, padded grid 1.5 times the image (superseded by far / far_again)
  far, far_again, best_again   settings of Dec 17 evening: far = search to 56 px, expected speed 2 px per image, jitter 0.3; _again = two more passes of the shift search with a window that moves with the specimen (size256.classical_at)
  expert2  the fairer expert (EXPERT-CHECK.md, variant a): as `expert`, but one aperture radius per series, read off its spectrum with t = 2, the same for object and reference
  starter      trustnet/classical.py STARTER: our copy of the challenge starter's filter (radius 8 bins, cosine edge), all pairs combined as one stack, carrier estimated off-grid
  starter_own  the challenge starter's own code (starter/src/holo_challenge/core.py), unchanged: integer carrier from public.dominant_carrier on the mean reference image, one phase per pair, mean of the pair phases; value and 95 % interval from its estimate()
  expert   the published default: fixed aperture of 1/3 of the carrier, alignment by correlation"""
import argparse, hashlib, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "expert_check")); os.chdir(ROOT)
import numpy as np, torch
from final import sets
from trustnet import classical as C, gpu as tgpu
OUT, B, DEV = ROOT / "final/out/classical", 16, "cuda" if torch.cuda.is_available() else "cpu"
KW = dict(best=C.BEST, expert=C.EXPERT, starter=C.STARTER, best_fast={**C.BEST, "path": dict(reach=56, speed=2.0, jitter=0.15)})
FAR = {**C.BEST, "path": dict(reach=56, speed=2.0, jitter=0.3)}; WIDE = dict(best=(C.BEST, 0), far=(FAR, 0), far_again=(FAR, 2), best_again=(C.BEST, 2))      # settings, passes `again` of size256.classical_at
CHOICE = dict(drift2="far_again", fe_drift2="far_again", tune2="far_again", fast256="far_again", tune256="far_again", score256="far_again", fe256="far_again")      # "best classical" of a set = the strongest of the four on TUNING scenes of the same drift mix (classical_choice.py), never chosen per scene; all others: best
head = lambda s: CHOICE.get(s, "best")
SAY = dict(best="BEST of Dec 16 (search 14 px)", best_again="BEST + again=2", far="search 56 px", far_again="search 56 px + again=2")
NOTE = lambda s: f"Best classical here: {SAY[head(s)]}, the strongest of four versions on tuning scenes of this drift mix. Classical is thereby told the drift regime; the network is not."
CODE = hashlib.md5(b"".join((ROOT / f).read_bytes() for f in ("trustnet/classical.py", "trustnet/gpu.py", "expert_check/c_expert2.py", "expert_check/c_lib.py", "expert_check/c_align.py"))).hexdigest()[:8]
place = lambda m, s, n, i: OUT / m / f"{s}_{n}_{i}_{CODE}.npz"


def expert2(st, side):
    import c_expert2 as X                                             # its `prepare` also keeps the true shift for arms not used here: it gets zeros, as in f_real_expert2.py
    X.K.truth_help = lambda c, t, k, a, pairs: (dict(ref_phase=torch.zeros_like(t)),); b, n = len(st), st.shape[1] // 2
    P = X.prepare(st, dict(nominal=side, shift=torch.zeros(b, n, 2)), torch.zeros(b, 128, 128), n); w, s = X.run(P, **X.ARMS["a rule t=2, same mask on both"])
    ph = C.unwrap(w); return dict(phase=ph, wave=w, value=tgpu.measurement(ph))


def starter_own(st, side):
    sys.path.insert(0, str(ROOT / "starter/src")); from holo_challenge import core, public
    n = st.shape[1] // 2; out = []
    for x in st.cpu().numpy().astype(np.float64):
        k, _ = public.dominant_carrier(x[n:].mean(0)); r = [core.reconstruct(x[i], x[n + i], carrier=k) for i in range(n)]; ph = np.mean([w.phase for w in r], 0)
        e = core.estimate([w.phase for w in r], [w.visibility for w in r]) if n > 1 else dict(estimate_rad=core.measurement(ph), half_width_rad=np.nan)
        out.append((ph, e["estimate_rad"], e.get("half_width_rad", np.nan)))
    ph = torch.tensor(np.stack([o[0] for o in out]), dtype=torch.float32); return dict(phase=ph, wave=torch.polar(torch.ones_like(ph), ph), value=torch.tensor([o[1] for o in out]), half_width=torch.tensor([o[2] for o in out]))


def call(m, st, side):
    if m == "starter_own": return starter_own(st, side)
    S = st.shape[-1]
    if m in WIDE and (S != 128 or m != "best"):                                                     # `band` counts bins of the image: 10 at 128 px is the same frequency as 20 at 256 px. Not for best: at small drift and 256 px, 10 was better than 20 on tuning scenes (s256-tune)
        from trustnet_size import size256
        kw, again = WIDE[m]; kw = {**kw, "path": dict(kw.get("path", {}), band=10 if m == "best" else 10 * S // 128)}
        with size256.classical_at(S, S * 3 // 2, again=again): return C.reconstruct(st, side, **kw)
    assert S == 128, "at 256 px only the methods best, far, far_again, best_again"
    if m == "best_fast":
        from trustnet_size import size256
        with size256.classical_at(128, 192): return C.reconstruct(st, side, **KW[m])
    return expert2(st, side) if m == "expert2" else C.reconstruct(st, side, **KW[m])


@torch.no_grad()
def job(a):
    m, s, n, i = a; torch.set_num_threads(1); st, side = sets.images(s, slice(i, i + B), n); b = len(st); st, side = st.to(DEV), side.to(DEV); f = place(m, s, n, i); f.parent.mkdir(parents=True, exist_ok=True)
    try: step = B if st.shape[-1] == 128 else 4; out = [{k: v.cpu() for k, v in call(m, st[j:j + step], side[j:j + step]).items() if torch.is_tensor(v)} for j in range(0, b, step)]; size = [len(w["wave"]) for w in out]
    except Exception:                                                 # one bad scene must not cost the block
        out, size = [], [1] * b
        for j in range(b):
            try: out.append({k: v.cpu() for k, v in call(m, st[j:j + 1], side[j:j + 1]).items() if torch.is_tensor(v)})
            except Exception as e: print("FAILED", m, s, n, "scene", i + j, repr(e)[:120], flush=True); out.append(None)
    assert any(w is not None for w in out), "a whole block failed: an error in the code, not in the scenes"
    g = lambda k: torch.cat([w[k].float() if w is not None and k in w else torch.full((q,), float("nan")) for w, q in zip(out, size)]).numpy()
    phase = torch.cat([w["wave"].angle().float() if w is not None else torch.full((1, *st.shape[-2:]), float("nan")) for w in out]).numpy(); t = f.with_name("tmp_" + f.name)
    np.savez(t, phase=phase.astype(np.float16), value=g("value"), half=g("half_width"), failed=np.repeat([w is None for w in out], size)); t.rename(f); return a


def stored(m, s, n, scenes=None):
    """-> dict: z (unit complex map), value, half, failed"""
    N = scenes or sets.size(s); rows = [np.load(place(m, s, n, i)) for i in range(0, N, B)]; r = {k: np.concatenate([w[k] for w in rows])[:N] for k in ("phase", "value", "half", "failed")}
    r["z"] = np.exp(1j * r.pop("phase").astype(np.float32)).astype(np.complex64); return r


def main():
    q = argparse.ArgumentParser(); q.add_argument("sets"); q.add_argument("--pairs", default="16,4"); q.add_argument("--methods", default="head,expert2,expert"); q.add_argument("--workers", type=int, default=4); q.add_argument("--n", type=int, default=0); a = q.parse_args()
    todo = [(head(s) if m == "head" else m, s, n, i) for s in a.sets.split(",") for n in map(int, a.pairs.split(",")) for m in a.methods.split(",") for i in range(0, min(a.n or 10**9, sets.size(s)), B)]; todo = [w for w in todo if not place(*w).exists()]; t0 = said = time.time(); cost = sum(w[2] + 4 for w in todo); done = 0
    with get_context("spawn").Pool(1 if DEV == "cuda" else a.workers, maxtasksperchild=20) as p:
        for w in p.imap_unordered(job, todo, chunksize=1):
            done += w[2] + 4
            if time.time() - said > 30: said = time.time(); print(f"{w}: {100 * done / cost:.0f} %, {said - t0:.0f} s, rest about {(said - t0) * (cost - done) / done:.0f} s", flush=True)
    print(f"CLASSICAL_DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__": main()
