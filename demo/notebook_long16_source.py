# %% [markdown]
# # Trust the field: one phase map from many noisy holograms
#
# **Two networks to choose from** (first code cell, `NETWORK`): `long16` (trained on 128 px images, mostly small drift) and `final256` (trained on 256 px images with realistic drift). Each figure shows the chosen network beside best classical. On the reserved simulated scoring scenes: `long16` 0.090 rad against best classical 0.157 (128 px, small drift, 16 pairs); `final256` 0.064 against 0.091 (256 px, realistic drift).
#
# **The accept / acquire more / invalid rule** is in the last part, with an acceptable error you choose. **Per-pixel error bars** (a confidence overlay) are in Part 1, for `long16`.
#
# **What is shown.** A neural network (`series2`, width 16, about 0.93 M parameters; the one chosen in `NETWORK`) takes 2-16 noisy, drifting off-axis hologram pairs (specimen image + reference image) and returns one clean phase map.
# Beside it is our best classical workflow (no learning) on the same images. Part 1 uses simulated holograms, where the true phase is known. Part 2 uses real holograms of a magnetite particle, where it is not.
#
# **The phase map is the TOTAL phase** (electrostatic + magnetic). No magnetic field is claimed here: separating the two needs a second series with reversed magnetisation
# (the magnetic part changes sign, the electrostatic part does not; half the difference is magnetic, the mean is electrostatic). This notebook has only one series.
#
# Every number below is computed by this notebook when it runs (laptop CPU: under a minute once the raw images have been read and cached; the first run reads the 3.4 GB of raw images and takes longer). Phase errors are rms in rad, with one free overall offset (the zero of a phase has no meaning) and the outer 8 px left out.

# %%
import sys, time
from pathlib import Path
T0 = time.time()
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, torch
%matplotlib inline
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
torch.set_num_threads(4)
from demo import notebook_long16 as L, methods as M

CMAP_PHASE = LinearSegmentedColormap.from_list("phase", ["#f7fbff", "#9ecae1", "#2171b5", "#08306b"])     # one hue, light -> dark
CMAP_DIFF = LinearSegmentedColormap.from_list("diff", ["#1b6ca8", "#d8d8d8", "#d9620f"])                  # blue / grey / orange around 0
# Choose the network: "long16" (trained on 128 px images, mostly small drift: best on small, nearly still images)
# or "final256" (trained on 256 px images with realistic drift: best on large, drifting images). Best classical is always shown beside it.
NETWORK = "long16"
net = L.load(NETWORK)
print(f"network: {L.CKPT.relative_to(ROOT)}, model '{L.NAME}', {sum(p.numel() for p in net.parameters()):,} parameters")

# %% [markdown]
# ## Part 1: a simulated scene with known truth
# The scene is chosen by a rule written before looking (the same as for the project's overlay pictures): the first scene seed >= 2,610,000 whose kind is "particles" and whose
# true right-minus-left phase value is at least 0.3 rad in size. We look at its first 16 pairs and its first 4 pairs. All maps share one colour scale (truth's median = 0).

# %%
s = L.pick_scene()
print(f"scene {s.seed}: {s.info['kind']}, {s.info['counts']:.0f} electrons per pixel, stripe contrast {s.info['contrast']:.2f}, drift {s.info['drift_px']:.1f} px over 16 pairs")
res = {n: L.sim(net, s, n) for n in (16, 4)}
ref = np.median(s.truth); shown = lambda ph: M.align(ph, s.truth) - ref
lo, hi = (s.truth - ref).min(), (s.truth - ref).max()
fig, ax = plt.subplots(2, 3, figsize=(12, 8.4), constrained_layout=True)
for i, n in enumerate((16, 4)):
    maps, err = res[n]
    panels = [("true phase (simulation)", s.truth - ref), (f"network, {n} pairs\nrms {err['network']:.3f} rad from truth", shown(maps["network"])), (f"best classical, {n} pairs\nrms {err['classical']:.3f} rad from truth", shown(maps["classical"]))]
    for a, (title, img) in zip(ax[i], panels):
        im = a.imshow(img, cmap=CMAP_PHASE, vmin=lo, vmax=hi); a.set_title(title, fontsize=12, loc="left"); a.set_xticks([]); a.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.6, label="phase (rad)")
fig.suptitle(f"Simulated scene {s.seed}, 128 x 128 px", fontsize=14, x=0.02, ha="left")
plt.show()
print("rms phase error against the truth (rad):")
for n in (16, 4): print(f"  {n:2d} pairs: network {res[n][1]['network']:.3f}, best classical {res[n][1]['classical']:.3f}")

# %% [markdown]
# This is one scene, so it shows what the maps look like, not which method is better in general. For context, the same errors after 2, 4, 8, 12 and 16 pairs on this one scene.
# On this scene best classical gets worse, not better, with more pairs; that is a property of this scene and is shown as it comes out, not a general result.

# %%
for n in (2, 4, 8, 12, 16):
    e = res[n][1] if n in res else L.sim(net, s, n)[1]
    print(f"  {n:2d} pairs: network {e['network']:.3f}, best classical {e['classical']:.3f} rad")

# %% [markdown]
# **Gradient errors.** The fields come from the phase gradient, so its error matters too (rad per pixel, same scene):

# %%
for n in (16, 4):
    g = {k: M.errors(v, s.truth)[1] for k, v in res[n][0].items()}
    print(f"  {n:2d} pairs: network {g['network']:.4f}, best classical {g['classical']:.4f} rad/px")

# %% [markdown]
# ### Confidence overlay: an error bar for every pixel
# A small extra network (the "confidence head", `demo/confidence.py`) reads the frozen `long16` network's last features and predicts, for every pixel, how large its error may be:
# the half width of a 95 % interval. It was trained for `long16` only, on separate simulated scenes (`demo/train_confidence.py`). Left: the network's map. Middle: its predicted 95 % error bar.
# Right: its actual error against the truth. Where the right panel is brighter than the middle one, the error bar was too small; in about 95 % of pixels it should not be.
# Checked on 300 fresh simulated scenes it never saw: 94.2 % [93.3, 95.0] of pixels lie inside their 95 % error bar (slightly too narrow), 66.9 % inside the 68 % one; it finds the pixels with an error above 0.1 rad with an AUC of 0.90 (simple per-scene guesses: 0.83).

# %%
if NETWORK != "long16":
    print("The confidence head exists for long16 only: set NETWORK = \"long16\" in the first code cell to see this part.")
else:
    ph, sig, err, inside = L.confidence(net, s, 16)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    im0 = ax[0].imshow(ph - ref, cmap=CMAP_PHASE, vmin=lo, vmax=hi); ax[0].set_title("network, 16 pairs (rad)")
    top = float(np.quantile(np.r_[sig.ravel(), err.ravel()], 0.99))
    im1 = ax[1].imshow(sig, cmap="magma", vmin=0, vmax=top); ax[1].set_title("predicted 95 % error bar (rad)")
    ax[2].imshow(err, cmap="magma", vmin=0, vmax=top); ax[2].set_title("actual |error| (rad)")
    for a in ax: a.axis("off")
    fig.colorbar(im0, ax=ax[0], shrink=0.8); fig.colorbar(im1, ax=ax[1:], shrink=0.8); plt.show()
    print(f"pixels whose actual error is inside the predicted 95 % error bar: {100 * inside:.1f} % (target 95 %; one scene, so it varies)")

# %% [markdown]
# ## Part 2: real holograms of a magnetite particle
# Real data have no known truth. The same region and settings as the project's overlay picture: images 0-7 (8 pairs), a 416 x 416 px region around the particle run through
# the network in one pass, the inner 384 x 384 px kept (the network has an edge band of about 10 px). Best classical runs on the same images with its search band scaled to the region size.
# The check: each map minus the plain average of the 22 pairs that neither method saw (drift moved back). That average is itself noisy, so a second number removes its noise
# (product of the differences to two independent halves of the 22 pairs).
#
# **Sign (display only):** a specimen raises the phase (positive mean inner potential), but our maps come out with the opposite sign convention (which of the two sidebands is used decides the sign), so the shown maps are multiplied by -1.

# %%
if not L.data_present():
    print("The magnetite data are not here (data/magnetite/stack_obj_minus.dm4, stack_ref_minus.dm4).\n"
          "Get them with:  python -m benchmark.real --download   (from the repository folder; 3.4 GB from Zenodo, into data/magnetite/), then run this notebook again.")
    real = None
else:
    real = L.real(net)
    a = {k: real[k] for k in ("network", "classical")}; names = dict(network="network", classical="best classical")
    plo = np.floor(min(a[k]["shown"].min() for k in a)); phi = np.ceil(max(a[k]["shown"].max() for k in a)); dlim = 0.3
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.6), constrained_layout=True)
    r1 = real["raw1"]; q0, q1 = np.percentile(r1, [0.5, 99.5]); ax[0, 0].imshow(r1, cmap="gray", vmin=q0, vmax=q1); ax[0, 0].set_title("one recorded image (specimen)", fontsize=12, loc="left")
    L_nm = 50 / L.PIXEL_NM; ax[0, 0].plot([20, 20 + L_nm], [360, 360], color="white", lw=4); ax[0, 0].text(20 + L_nm / 2, 345, "50 nm", color="white", ha="center", va="bottom", fontsize=11, bbox=dict(boxstyle="round,pad=0.15", fc=(0, 0, 0, 0.6), ec="none"))
    ax[1, 0].axis("off"); ax[1, 0].text(0, 0.95, f"Bottom row: each map minus the plain\naverage of the {real['n_unseen']} pairs that neither\nmethod saw (drift moved back).\nReal data have no known truth,\nso this is a difference, not an error.", transform=ax[1, 0].transAxes, va="top", fontsize=12, linespacing=1.4)
    for j, k in enumerate(("network", "classical")):
        im = ax[0, j + 1].imshow(a[k]["shown"], cmap=CMAP_PHASE, vmin=plo, vmax=phi); ax[0, j + 1].set_title(f"{names[k]}, 8 pairs: total phase", fontsize=12, loc="left")
        dm = ax[1, j + 1].imshow(a[k]["diff"], cmap=CMAP_DIFF, vmin=-dlim, vmax=dlim)
        ax[1, j + 1].set_title(f"{names[k]} minus unseen average\nrms {a[k]['rms']:.3f} rad ({a[k]['rms_clean']:.3f} without its noise)", fontsize=12, loc="left")
    for x in ax.flat: x.set_xticks([]); x.set_yticks([])
    fig.colorbar(im, ax=ax[0, 1:], shrink=0.85, label="phase (rad), film about 0, sign flipped for display")
    fig.colorbar(dm, ax=ax[1, 1:], shrink=0.85, label="difference (rad)")
    fig.suptitle(f"Real magnetite particle: inner {L.SHOW} x {L.SHOW} px ({L.SHOW * L.PIXEL_NM:.0f} nm) of a {L.RUN} px region", fontsize=14, x=0.02, ha="left")
    plt.show()
    print(f"rms difference to the average of the {real['n_unseen']} unseen pairs (rad):")
    for k in ("network", "classical"): print(f"  {names[k]:15s} {a[k]['rms']:.3f}   without the noise of that average {a[k]['rms_clean']:.3f}   pixels with a whole-turn (unwrapping) difference: {100 * a[k]['fault_share']:.2f} %")
    print(f"time: network {real['seconds']['network']:.0f} s, best classical {real['seconds']['classical']:.0f} s")

# %% [markdown]
# **How to read Part 2.** This is one particle, one group of 8 pairs, one network training run. A difference to the average of unseen pairs is not an error against a truth:
# a method that is biased the same way on every image would not show up in it. Small differences between the two numbers mean "about equal", not "better".
# These numbers are for this one 384 px region and differ from the summary's (0.049 against 0.053), which are means over 20 smaller crops of the same field.
#
# **Not in this notebook:** per-pixel error bars on the real data, and any magnetic field (see the top).


# %% [markdown]
# ## Part 3: when to stop recording: choose how much error is acceptable
# Images arrive pair by pair. After each pair the rule says **accept** (the measured value, the phase difference between the two regions, is within `TOLERANCE` of the truth with about 95 % probability), **acquire more**, or **invalid** (more images will not get there).
# It uses the 256 px network checked against best classical, on the simulated scene of Part 1. Its numbers were fitted on 1,024 simulated calibration scenes at 0.03 rad; other tolerances keep the same confidence level but were not calibrated separately.
# On this scene the range grows again after 4 pairs: the rule also checks the network against best classical, and best classical gets worse here with more pairs (see Part 1). So the rule never becomes sure enough at 0.03 rad, although the value is close to the truth from 6 pairs on.

# %%
TOLERANCE = 0.03     # rad: try 0.01 (strict, needs more images) or 0.1 (loose, stops early)
for q in L.stopping(s, TOLERANCE):
    print(f"{q.n:2d} pairs: value {q.value:+.3f} rad, 95 % range [{q.lo:+.3f}, {q.hi:+.3f}], P(error <= {TOLERANCE} rad) = {100 * q.prob:3.0f} %  -> {q.action}")
print(f"true value {s.value:+.3f} rad; error of the last value {abs(q.value - s.value):.3f} rad")
print(f"frames used: {2 * q.n} (object + reference images), against a fixed series of 32")
k = L.rule_summary()
print(f"on its 1,024 calibration scenes (tolerance 0.03 rad): accepts {100 * k['accepted']:.1f} %, of those {100 * k['wrong']:.1f} % wrong; "
      f"stops after {k['pairs']:.1f} pairs on average = {2 * k['pairs']:.0f} frames, against 32 for a fixed series of 16 pairs")

# %%
print(f"notebook ran in {time.time() - T0:.0f} s")
