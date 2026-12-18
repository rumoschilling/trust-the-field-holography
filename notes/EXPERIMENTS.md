# What we tried, and what we learned

All numbers: rms phase error in rad on simulated scenes unless said otherwise; one random start per network unless said otherwise. Details and full tables: `../REPORT.md`, `../benchmark/`.

## Worked
- **A series network (`series2`) that sees every image, instead of one averaged image.** First small test (0.22 M parameters, 15 min): 7 % [4, 10] less phase error and 14 % less gradient error than best classical. Final network (0.93 M, 3 h): 43 % less error than best classical at 16 pairs on 1,024 untouched scenes.
- **A built-in drift search before the network** (many smooth drift paths tried, all images vote, exact Fourier shift). Robust, loses nothing, and does nothing when the signal is too weak to find a path.
- **Gradient (step) loss weight 80** (best of 0 / 20 / 80; 80 was the largest tried, so larger may be better).
- **Repairing the simulator after the first real-data test** (the biggest win of the project):
  1. The training target removed weak phase slopes from bad references, so the network learned to flatten *every* weak slope, also real ones (wedge-shaped films, fields). Fix: slopes stay in the target.
  2. Simulated particles were almost transparent; the real one is dark with a steep phase edge. Fix: half the training scenes have new specimens, including dark ones with steep edges.
  Effect on the real magnetite particle: 0.115 → 0.050 rad (best classical 0.053); on the usual simulated scenes unchanged (0.103 → 0.106).
- **Independent test specimens** (iron particles made by the physicist, never used in training): the lead over classical held (−33 % at 16 pairs, small drift).
- **A stopping rule from the network's own uncertainty**, checked against best classical: accepts 24 % of calibration series at 0.03 rad with 2.1 % of them wrong; classical's own error bar allows 1 %. (Fitted in-sample on the calibration scenes, so slightly optimistic.)

## Did not work, or did not help
- **One averaged image in, correction out** (our first model): it could not correct drift. Images were compared only at the same place, and the content was squeezed through a 16 × 16 bottleneck.
- **Letting the network learn alignment by itself** (`series`): it simply used image 0 and ignored the others. Explicit shift layers (`shift`, `aligned`) did align (drift found to 0.3 px) but were not better than `series2` with the built-in drift search on normal data. **The alignment in our final network is mostly built in, not learned.**
- **Random-walk drift**: with irregular (random walk) drift the lead over classical disappeared in the first small test (all about 0.22-0.23). With 2 px drift per image on the iron specimens, `long16` is no better than classical (+1 % [−6, +9]). The 256 px network trained with realistic drift is better there (−30 % on 256 px scenes).
- **Ensembling** (mean of several networks, or of flipped and turned copies of one series): no gain, even 3-5 % worse. The members' errors are mostly shared (they differ by 0.03 rad while the error is 0.10 rad).
- **Longer training on the flawed simulator made real-data results worse** while the simulated score improved. A good simulated score is not enough.
- **Training with a share of small objects** (`--small 0.5`): rejected by a rule written before the result (gain 0.036 rad, below the 0.05 we required).
- **Training only at 256 px** (`final256`): better on large, drifting images (0.064 vs 0.091 classical), but worse than the 128 px network on small, nearly still images (0.113 vs 0.090 at 128 px). Training size and drift mix were changed together, so we cannot say which of the two caused which effect.

## Pitfalls we fell into (check for these)
- **Gradient clipping switched the image loss off.** The value (NLL) loss had a gradient 5-50 × that of the image loss; with one common clipping the image part barely learned. Fix: the value head's gradient does not reach the image part, and the two are clipped separately. Size and loss tests made before this fix are doubtful.
- **A weak baseline.** The challenge starter's fixed filter is easy to beat; the strong classical workflow (drift from all images, a filter adapted to the noise, tuned per kind of drift) is 40 % better. Always compare against the strongest classical method you can build, and give it the same images.
- **Comparing against the wrong numbers.** An early, untuned "best classical" on other scenes made the network look better than it was. Compare only on the same scenes, paired scene by scene.
- **Error bars too narrow with a bad reference image**: the network's "95 %" range held the truth only 84 % of the time there (fine, rather too wide, with a good reference).
- **Real-data referee**: we judge real results against the average of images the method did not see. For consecutive images this referee fails its own noise test (it sees 1.2 × the expected noise), because neighbouring images share errors. Images spread over the series pass it. Use spread-out held-out images.
- **Sign of the phase on real data**: a specimen raises the phase (positive mean inner potential), but our maps come out with the opposite sign convention (sideband choice). The notebook flips the sign for display; check the sign convention when comparing with other software.
- **Neighbouring crops of one image are not independent**: intervals from 20 crops of one field of view are too narrow.

## Where classical is still better or equal
- Small faint details: a 0.5 rad feature 7 px wide keeps 46 % of its height with the network, 72 % with classical. The network smooths small weak detail.
- Smooth fields beside and inside thick specimens; empty space on the GaAs wire (+18 % error); inside the GaAs wire equal; at its edge the network is better (−20 %).
