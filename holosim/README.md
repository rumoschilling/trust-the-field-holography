# holosim: hologram stacks with known ground truth

```python
from holosim import Config, SPLITS, sample_config, simulate
objects, references, truth = simulate(seed, Config(size=512, frames=16, thermal_drift_nm_per_s=0.01))
seed = SPLITS["train"][0]
objects, references, truth = simulate(seed, sample_config(seed, size=512, frames=2))   # random settings
```

`objects`, `references`: float32, frames × size × size. `truth`: `electric`, `magnetic`, `phase` (their sum), `amplitude`,
`reference_mismatch`, `specimen_shift_px`, fringe phase and contrast per frame, `carrier` (FFT bins, usable in the starter's
`reconstruct`), `config`. The truth shows the specimen at its position in object frame 0.

| Effect | Knob (0 = off) | Averages away with frames? |
|---|---|---|
| Shot noise | `shot_noise`, `counts` | yes, 1/√n |
| Fringe vibration | `vibration_rad`, `vibration_hz` | yes after aligning each frame's phase; costs contrast |
| Thermal specimen drift, one direction | `thermal_drift_nm_per_s`, `thermal_decay_s` | no, grows unless registered |
| Bad reference | `ref_offset_rad`, `ref_gradient_rad`, `ref_curvature_rad` | no, plateau |
| Fixed detector pattern | `gain_error` | no, plateau |
| Detector | `detector`, `mtf_sigma_px`, `readout_adu` | noise part yes |
| Stigmator: elliptical stretch of object and fringes | `ellipticity`, `stigmator_deg` | no, plateau |
| Stigmator: twofold astigmatism, blurs the object only | `astigmatism_nm`, `stigmator_deg` | no, plateau |
| Random walks (McLeod 2013, section 4.3) | `specimen_walk_nm2_per_s`, `fringe_walk_rad2_per_s`, `fringe_trend_rad_per_s` | as drift / vibration |

`Config(**MAGNETITE)` uses strengths measured on one real data set (`data/magnetite`, K2 counting, 30 + 30 frames of 2 s):

| Measured with `measure_real.py` | Value |
|---|---|
| Counts | 8.7 e/px per frame (reference) |
| Contrast | mean 0.283, 0.218 to 0.305 over the reference frames |
| Specimen drift | 0.19 nm per frame, nearly straight, 0.1 nm scatter per axis around the line |
| Fringe phase | changes by about 0.7 rad from frame to frame, wanders over several rad |
| Fixed detector pattern | 2.9 % rms per pixel, shared by object and reference frames |
| Noise | close to Poisson and white (0.92 to 1.02 x counts) |

One specimen on one microscope. The time between frames is not in the file, so rates per second are upper ends. For the
fringes, slow + fast vibration and a random walk fit about equally well. A bad reference cannot be separated from real
stray field here; within the reference stack the phase plane moved by only about 0.02 rad, so 0.3 rad is an assumption.
The ranges in `sample_config` are assumed but contain these values, except the fringe spacing (15.65 px; sampled 4 to 9).

Seeds: train 1,000,000+, validation 2,000,000+, test 3,000,000+; the starter's seeds are not used.
Same seed with other strengths keeps the same object. With a stretch, `truth.phase` stays undistorted, `truth.phase_on_detector` is the stretched version and `carrier` is the
recorded one. Stigmator strengths are assumed. Its setting is the same in object and reference frames; a change between
them would look like a bad reference (`ref_gradient_rad`). Too much drift for the canvas margin (size/8, at least 32 px; `margin_px`) raises an error.

Not modelled: Fresnel fringes of the biprism, lens aberrations other than twofold astigmatism, barrel or
pincushion distortion, diffraction contrast, stray field reaching the
reference wave, beam damage, charging, fringe distortion within the field changing over time.
Mean inner potentials and the attenuation length are approximate values from memory.

Run from `trust-the-field/`:
tests `uv run --no-project --with numpy --with scipy --with pytest python -m pytest -q tests/test_holosim.py`,
figures `uv run --no-project --with numpy --with scipy --with matplotlib python -m holosim.make_plots`.

`python -m holosim.baseline_failures` runs the starter's quality gate on these stacks and counts wrong accepts per effect
(results: `plots/holosim_baseline.csv`, 120 validation scenes per effect).
