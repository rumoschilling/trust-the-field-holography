# Why the method looks the way it does

Short reasons for the main choices. Numbers: [EXPERIMENTS.md](EXPERIMENTS.md); the network part by part: [../ARCHITECTURE-DETAILS.md](../ARCHITECTURE-DETAILS.md).

## Nothing is averaged before the network
The classical workflow averages the images first. That throws information away: the specimen drifts between images, the stripe (fringe) phase moves by about 0.7 rad from one image to the next, and some images are simply worse than others. The network gets every image as recorded, only split into the stripe part (which carries the phase) and the brightness. The raw images can be rebuilt from what it gets, so it decides itself what to trust.

## The stripe signal is prepared classically
Finding the stripe direction and spacing from the strongest peak of the references, and separating the stripe part, is standard, cheap and reliable. Learning it brings nothing, and starting from complex waves lets the network spend its capacity on noise and drift.

## Drift: one smooth path, found by all images together, then an exact shift
- All images vote on one smooth drift path, instead of each image being matched against the first: with weak signal a single image cannot be matched, but many together can.
- When no path stands out (very weak signal), the images stay where they are instead of being moved by noise.
- The shift is an exact Fourier shift: no blurring, any sub-pixel distance.
- We tried to let the network learn alignment by itself; it simply used the first image and ignored the others. Explicit shift layers did align, but were not better. So the drift search is built in, and learned alignment is an open direction (see [NEXT-STEPS.md](NEXT-STEPS.md)).

## One shared U-Net for every image, with exchange between images
- The same weights for every image: the network works for any number of image pairs (2 to 16) and learns cleaning once, not per position in the series.
- Cleaning is mostly local (a few pixels), which a U-Net does well; wider convolutions did not help much.
- At the coarser scales every image sees the mean of all images at the same place, and at the coarsest scale attention lets places and images talk. So the images help each other before they are combined, where the noise is low enough to compare them.

## Combining with a learned weight per pixel
Images differ in quality from place to place (smear from drift, edges, dark regions). A plain mean weights a bad image as much as a good one; a learned per-pixel weight does not.

## Outputs
- The phase map is predicted as cos and sin, so it never jumps at 2π.
- The measured value (phase difference between two regions) is predicted as a distribution, not a number, so it comes with a range. The stopping rule uses that range, checked against best classical, to say accept / take more images / invalid.

## Loss
- Phase map error: the main target.
- Error of the differences between neighbouring pixels (the gradient), weight 80: the electric and magnetic fields come from the gradient, so it must be right, not only the phase. 80 was the best of 0 / 20 / 80 tried.
- Likelihood (NLL) of the true value under the predicted distribution: this makes the range honest.
- The value part's gradient does not reach the image part, and the two are clipped separately: with one common clipping the value loss (5-50 × larger gradients) switched the image loss off.

## Small network, two sizes of training images
- 0.93 M parameters: it runs on a laptop CPU in seconds and could be trained in the hackathon's time. Bigger is likely better (see NEXT-STEPS).
- Two networks: one trained on 128 px images (best on small, nearly still images), one on 256 px images with realistic drift (best on large, drifting images). Each is used for its own kind of images; the rule for which is which was fixed before the final scoring.

## Simulator
The biggest lesson: our first networks beat classical clearly in simulation but were two to three times worse on the real particle. The simulator was the cause: its particles were nearly transparent, and its training target removed weak phase slopes that can be real. After fixing both, the network matched or slightly beat classical on the real particle. Training longer on the flawed simulator made this worse while the simulated score improved: **a good simulated score is not enough.**
