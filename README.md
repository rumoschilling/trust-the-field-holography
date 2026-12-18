# Trust the field: one clean phase map from many noisy, drifting holograms

Off-axis electron holography, problem 3.20 of the ML for Microscopy Hackathon 3 (Bonn / Jülich, December 2026).
A small network (0.93 million parameters) takes a series of noisy hologram pairs (specimen and reference images, the specimen drifting between them) and returns one phase map, a measured phase difference with a 95 % range, and a verdict: accept, take more images, or invalid. It was trained only on simulated holograms.

![Method](pictures/slide_method.png)

## Results
Simulated scoring scenes were set aside and used **once**, after the networks were fixed. Rms phase error in rad, lower is better; one training run per network.

| | our network | best classical* | challenge starter | published default |
|---|---|---|---|---|
| simulated, small drift, 16 / 4 pairs (n = 1,024) | **0.090 / 0.133** | 0.157 / 0.206 | 0.252 / 0.340 | 0.271 / 0.432 |
| simulated, 256 px, realistic drift, 16 / 4 pairs (n = 256)† | **0.064 / 0.094** | 0.091 / 0.133 | – | – |
| iron specimens, never trained on, 16 / 4 pairs (n = 176) | **0.078 / 0.152** | 0.116 / 0.184 | 0.130 / 0.257 | 0.221 / 0.435 |
| real magnetite particle, 8 pairs‡ | 0.048 | 0.053 | – | – |

- **Simulation:** 43 % less error than best classical (16 pairs, 95 % interval 39-46 %), 36 % at 4 pairs; better in about 90 % of the scenes. 61-64 % less than the starter, better in every scene.
- **Real data:** slightly better on the magnetite particle (0.048 against 0.053), one particle only. On a GaAs nanowire we never looked at before, about 20 % lower error at the wire's edge, equal inside, classical slightly better in empty space.
- **Trust:** besides the map, the network gives a measured phase difference with a 95 % range and a verdict (accept / take more images / invalid). On simulated calibration scenes it accepts 24 % of the series, of which 2 % are wrong; classical alone accepts 1 %.

<p style="font-size:8pt; line-height:1.2; color:#444">* Our strongest workflow from published ingredients (joint drift, noise-adapted filter, smoothed reference), tuned on its own scenes, given the best setting for each kind of drift.<br>† A second network trained on 256 px images with realistic drift; the other rows use the 128 px network <code>long16</code>. It halves <code>long16</code>'s error on large drifting images but is worse on small, nearly still ones.<br>‡ No truth: compared with the average of 22 further pairs no method saw.</p>


![Real magnetite particle: raw hologram, network, best classical](pictures/overlay_real.png)

**Where classical is better:** small faint details (the network keeps 46 % of a small 0.5 rad feature's height, classical 72 %) and smooth fields beside thick specimens. Full write-up, with what went wrong and how we found it: [`REPORT.md`](REPORT.md).

## Contents
- `notes/`: **start here if you want to continue the project**: what we tried, what did not work, pitfalls, next steps.
- `holosim/`: the hologram simulator with known truth (see its README); `trustnet_size/`: the GPU simulator, the network (`series2.py`, `size256.py`) and its training (`train.py`).
- `trustnet/classical.py`: the classical workflows (best classical, published default, starter filter).
- `final/`: the fixed image sets and the metrics used for every number above.
- `models/long16.pt` (trained on 128 px images, small drift) and `models/final256.pt` (256 px, realistic drift).
- `notebooks/trust_the_field_long16.ipynb`: the network beside best classical on a simulated scene and on the real magnetite series.
- `benchmark/`: compare your own method (below).
- `fe_holography/objects_fe.py`: the iron specimens used as an independent test; `starter/`: the parts of the challenge's starter code we use (MIT licence, notice kept).

## Compare your own method (about 10 minutes on a laptop CPU)
```bash
pip install -r benchmark/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m benchmark.make_set          # the public set, made deterministically, checked by checksums
python -m benchmark my_method.py      # my_method.py: def reconstruct(objects, references, info) -> phase
```
You get a table against best classical and our network, by drift, signal and specimen, paired by scene with 95 % intervals. The public set uses its own seeds (4,000,000+); the numbers in the table above come from our reserved scoring scenes. Details: `benchmark/README.md`.

Data: the challenge's public data is on Zenodo (records 21108532, 15222400, 22226804).

Licence: to be decided by the team (the starter code keeps its MIT licence).
