# Benchmark: phase from a series of off-axis electron holograms

Compare your reconstruction method with ours ("trust the field", a network) and with classical
workflows, on the same simulated images, with the same error definitions. About 10 minutes on a
laptop CPU for a method that takes about a second per image series. Licence: to be decided.

## Install and run

From the repository folder (Python 3.13):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r benchmark/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m benchmark.make_set                       # the public set, 1-3 min, 1.2 GB in benchmark/data/
python -m benchmark.make_set --check               # same images as everybody else? (CHECKSUMS.txt)
python -m pytest -q benchmark/test_benchmark.py    # under a minute
python -m benchmark benchmark/example_method.py    # a small example method, numpy only
python -m benchmark my_method.py                   # yours
```

Options: `--sizes 128` (only the small images), `--pairs 16`, `--workers 4`, `--no-feature`
(half the time, without the small-feature column). Results go to `benchmark/results/NAME/`:
`table.md`, `result.json` (every number of the table) and `picture.png` (two scenes: truth, best
classical, our network, yours, and the error maps).

## The interface

```python
# my_method.py
def reconstruct(objects, references, info):
    # objects, references: (n, S, S) float32 raw counts, n = 4 or 16, S = 128 or 256.
    #   The specimen drifts between object images; object image 0 is the position that is scored.
    # info: "side" = rough stripe frequency (row, column) in cycles per image width (only the
    #   direction is reliable), "period_px", "pixel_nm", "size", "pairs", "drift" ("small" / "2px").
    return phase    # (S, S) in rad, or a complex map (only its angle counts); overall offset is free
```

One scene per call. A method that fails on a scene (exception or wrong shape) is counted as failed
for that scene; failures are listed in the table. `my_method.py:function` uses another function name.

## What is measured

The public set: 100 scenes at 128 px and 100 at 256 px, each 16 object and 16 reference images
(a method with 4 pairs gets the first 4 of each). In both sizes four cells of 25 scenes:
simulated specimens of the simulator or iron specimens of a physicist (sphere with a vortex, cube,
bar; `fe_holography/objects_fe.py`, never used for training), each with small drift (median
0.16 px per image) or 2 px per image (with the coupled stigmator stretch). Counts 1 to 200 per
pixel, stripe contrast 0.05 to 0.6, the detector effects of the simulator (`holosim/README.md`).
Images are stored as float16 (relative precision 0.05 %, far below the counting noise); nothing is
averaged, filtered or left out. Seeds 4,000,000+, used nowhere else.

- **Phase error**: rms of the wrapped difference to the true phase as the camera sees it at
  object image 0, one free overall phase per scene, outer 8 px left out. On iron specimens the
  pixels within 6 px of a true step above 1 rad between neighbouring pixels are left out (no
  method can resolve them). `final/metrics.py`, the same code as all our tables.
- **Gradient error**: rms of the error of central differences, same pixels.
- **Small feature kept**: every scene has a twin with a 0.5 rad bump (3 px wide) added to the
  specimen near the middle, with its own noise. The difference of your maps of the two is projected
  on the bump: 1 = kept whole, 0 = smoothed away. Noisy per scene; the mean over 25+ scenes is not.
- **Groups**: all; drift small / 2 px per image; signal low / high (counts x contrast², split at
  the median); specimen simulated / iron.
- **Comparisons**: paired by scene. Phase and gradient: ratio of the pooled rms errors in %,
  negative = yours is better. Small feature: difference of the mean share in points. 95 % interval
  by a bootstrap over scenes (2,000 draws). n is in every row.
- **Methods included** (`benchmark/methods/`): plain average (the challenge starter's workflow),
  published default (filter of a third of the carrier, alignment by correlation), best classical
  (our strongest classical workflow; **it is told the kind of drift** and uses the version that
  was best on tuning scenes of that drift; the network is not told), our network (checkpoint path:
  `BENCHMARK_CHECKPOINT`). Their results are stored in `benchmark/reference/`; rerun one with
  `python -m benchmark classical`. HoloDenoiser is not included: its repository has no licence.
  An adapter is about ten lines: load its model, call it on the averaged object wave, return the phase.

## Real images (optional)

```bash
python -m benchmark.real --download          # 3.4 GB from Zenodo (record 21108532), once
python -m benchmark.real my_method.py
```

A magnetite (Fe3O4) series, 30 + 30 images. 20 crops of 128 px (particles, film edge, flat film),
two groups of 8 pairs each. No truth: the error is estimated against two independent averages of
the images the method did not see (unbiased, `demo/real_field.py`). Errors that all images share
(a wrong reference, lens errors) are not seen. The crops are neighbours in one field of view and
share images: the intervals are too narrow.

## What it does not show

- Simulated images, from our own simulator: a method that copies its assumptions has an advantage.
  Our network was trained on this simulator (other seeds and, except iron, the same kinds of
  specimens); the classical workflows and yours were not. Read the iron rows and the real images
  with this in mind.
- One random start of our network; the intervals show the spread between scenes only.
- No reference errors, no aberrations beyond twofold astigmatism, no Fresnel fringes of the
  biprism (see `holosim/README.md`, "Not modelled").
- The scored region is the whole image without 8 px; methods that are good only in the middle
  look worse here than in a crop.
- Speed is printed (seconds per scene) but not compared: different machines.
