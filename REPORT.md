# Trust the field: one clean phase map from many noisy, drifting holograms

**Challenge 3.20, ML for Microscopy Hackathon 3.**

## 1. Problem
Off-axis electron holography measures the electric and magnetic field of a specimen at the nanometre scale. An electron wave passes through the specimen, a second wave passes beside it, and the two make a pattern of stripes (a **hologram**). The field shifts the stripes. This shift is the **phase** of the wave, measured in radians (rad; 6.28 rad is one whole stripe). Gentle imaging means few electrons, so each hologram is noisy. People record a series, but the specimen drifts between the images, the stripes shake, and the empty **reference** image (taken without specimen, to remove the faults of the microscope) is never perfect. The usual way is to align, average and filter. Filter strongly and fine detail is lost. Filter weakly and the noise stays.

We do not have enough real images to train with classic ML methods, and also, we do not have ground truth there. Thus, the project had 2 parts. First, build a strong simulator, and then train a good network architecture on it.
## 2. A simulator for whole image series
. We built a simulator that makes **series** of holograms with known truth, and we trained only on its output. Every training scene is new.

| Effect | What the simulator does |
|---|---|
| Specimens | spheres, discs, polyhedra, p-n junctions, magnetic vortex discs, smooth random fields, carbon film, vacuum; dark particles with steep phase edges |
| Counting noise | 1 to 200 electrons per pixel and image |
| Stripes | contrast 0.05 to 0.6, spacing 3.5 to 6 px, any angle; they shake from image to image |
| Drift | the specimen wanders from image to image, in 3 of 4 scenes about 1.5 px per image (95 % below 5.4 px), in the rest small; a smooth path plus random wander; ranges as the physicist suggested |
| Lens distortion | stretch below 4 % together with a matching blur from the lens corrector (the stigmator) |
| Detector | blur, counting or readout noise, fixed pattern of up to 4 % |
| Reference | errors in the empty reference image: offset, slope and curvature of the phase |

A physicist of our team checked the physics and set the drift and distortion to values seen in practice. We also checked the simulator against a **real** series of one magnetite particle. Our first networks were very good on simulated images and two to three times worse than classical on the real particle. The reason lay in the simulator: its particles were almost transparent, while the real one is dark with a steep edge, and our "right answer" removed weak phase slopes that can be real. We added dark particles with steep edges and kept the slopes in the answer. After that the network matched classical on the real particle. Training longer had made both habits worse, while the simulated score still improved. A good simulated score alone was not enough.

## 3. Pipeline
1. **In:** 2 to 16 holograms of the specimen and as many references, raw.
2. **Find the stripes:** the strongest peak in the spectrum of the references gives the stripe direction and spacing.
3. **Prepare each image separately:** split it into the stripe part (which carries the phase) and the brightness. Nothing is averaged, cut out or filtered. The raw images can be rebuilt from what the network gets.
4. **Align:** find the drift of the whole series and move every image back (Section 4).
5. **Network:** clean all images, merge their feature maps, return the results.
6. **Out:** one phase map; one measured value (the phase difference between two regions) with a 95 % range; and a verdict: accept, take more images, or invalid.

## 4. Architecture
![Architecture: Align, then the same U-Net for every image (left down, right up, with skips), merge with learned weights, one small U-Net for the series, two outputs. n = image pairs, f = 2n images, S = image side in px.](pictures/architecture.png)

The network has 0.93 million parameters. 

- **Align:** all images vote together on one smooth drift path; each image is moved back exactly (Fourier shift).
- **Shared U-Net over all images:** every image runs through the same weights, and the images talk to each other: at the coarser scales each sees the mean of all images at the same place, at the coarsest through attention.
- **Merge:** a learned weighted mean of the feature maps, per pixel.
- **Series U-Net:** turns the merged maps into the phase map and the measured value with its range.

Details: `ARCHITECTURE-DETAILS.md` in the code.

**Loss** = 10 × error of the phase map + 80 × error of the differences between neighbouring pixels (the gradient, which gives the field) + NLL of the true measured value. 

## 5. Results
Same images for all methods; the simulated scoring scenes were set aside and used **once**, after both networks were fixed. Error: rms phase error in rad (lower is better). One training run per network.

| | our network | best classical‡ | challenge starter§ | published default† |
|---|---|---|---|---|
| simulated, 128 px, small drift, 16 pairs (n = 1,024) | **0.090** | 0.157 | 0.252 | 0.271 |
| same, 4 pairs | **0.133** | 0.206 | 0.340 | 0.432 |
| simulated, 256 px, realistic drift, 16 pairs (n = 256)¶ | **0.064** | 0.091 | – | – |
| same, 4 pairs¶ | **0.094** | 0.133 | – | – |
| iron specimens, never trained on, 16 pairs (n = 176) | **0.078** | 0.116 | 0.130 | 0.221 |
| same, 4 pairs | **0.152** | 0.184 | 0.257 | 0.435 |
| real magnetite particle, 8 pairs* | 0.048 | 0.053 | – | – |

On the scoring scenes the network has **43 % [39, 46] less error than best classical at 16 pairs and 36 % [31, 41] at 4 pairs**, and wins in about 90 % of the scenes; against the starter it is 61-64 % lower and wins in every scene. The gradient, which gives the field, improves even more: 54 % / 47 % against best classical.

**Two networks.** `long16` was trained on 128 px images with mostly small drift; the second network on 256 px images with the realistic drift our microscopist suggested (about 2 px per image). Which one counts where was fixed before scoring: the second network halves the error of `long16` on large drifting images (0.064 against 0.142) and is 28-31 % better than classical there, but it is worse than `long16` on small, nearly still images (0.113 against 0.090). Both are equal on the real particle. One network trained on both is the obvious next step.

\* No truth exists: we compare with the average of 22 further pairs that no method has seen. One particle, which we looked at while repairing the simulator: **slightly better** (0.048 against 0.053), not clearly better.

§ Our copy of the starter's reconstruction (one aperture, no drift correction). The starter's own code unchanged scores worse (0.70 rad on the simulated scenes), so we report the stronger copy.

¶ The second network (see below); the other rows use `long16`.

† A fixed aperture of 1/3 of the stripe frequency with the series aligned by correlation and averaged, a typical published setting. Tool defaults range from 1/6 to 1/2 (HoloSpy: 1/2).

‡ Our automated workflow from published ingredients: drift found from all images together, a noise-adapted (Wiener) filter per series (Linck 2010; Kern et al. 2020), a smoothed reference. These steps are known but not the default in common tools. It beats the tools' defaults and a literature recipe we built; we did not compare with newer denoisers or with hand-tuning by an expert.


**Independent real test (GaAs nanowire, never used for training or tuning):** better than classical at the wire edge (0.80 and 0.83 times its error), no clear difference inside the wire, classical slightly better in empty space (0.012 against 0.015 rad). One specimen.

## 6. Using it on real holograms (magnetite)
Record n specimen holograms and n references; run the region with a 16 px margin and keep the inside. Magnetite: 8 of 30 pairs, 384 px kept, 12 s on a laptop CPU. 

After every new pair a rule decides from the network's own spread, the number of pairs and the stripe contrast: **accept** if the value is within 0.03 rad with probability of at least about 95 %, **take more images** if more pairs can still get there, otherwise **invalid**. The rule is fitted on simulated scenes only (1,024 calibration scenes, second network checked against classical): 24 % of the scenes are accepted, 2.1 % [0.9, 4.7] of those are wrong; the 95 % range holds in 95-97 %. Classical alone accepts only 1 %.

## 7. Limits
- **Evidence:** two real specimens (magnetite we looked at while repairing the simulator; GaAs is independent); one training run per network (except 128 against 256).
- **Where classical is better or equal:** small faint details (a 0.5 rad feature 7 px wide keeps 46 % of its height, classical 72 %) and smooth fields beside and inside thick specimens.
- **Drift:** alignment assumes a smooth path; better classical or neural method could improve alignment with jumpsis
- **Classical baseline:** "best classical" is the strongest workflow we could build and tune, not a proven optimum. Tonight we still found and fixed two flaws in it (its drift search and its filter width at larger images); an expert may do better.
- **Physics not simulated:** Fresnel fringes, diffraction contrast, beam damage, charging.

## 8. Conclusion
A proof of concept: a small network trained only on simulated holograms can compete with the classical workflow. While it already wins on the simulator, the sim-to-real gap exists so on the real data we have it is only slightly better. Further exploration could show whether improvement to both simulator and model, it could perhaps be made clearly better. We also provided the overlay asked for in the challenge
## Try it
Notebook: notebooks/trust_the_field_long16.ipynb (network `long16`, the one for small images). It runs on a laptop CPU: one simulated scene and the real magnetite region, network beside best classical.




