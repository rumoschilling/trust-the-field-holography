# Architecture details (for the code documentation)

Final network: `trustnet_size/series2.py`, width 16, depth 2, 0.93 M parameters, `fine=0` (no exchange at full resolution), `post=1`. Two trained networks with this architecture: `models/long16.pt` (128 px images, small drift) and `models/final256.pt` (256 px images, realistic drift). Diagram: `pictures/architecture.png`.

| Part | What it does | Why |
| --- | --- | --- |
| Align | tries about 200 smooth drift paths, moves all images back along each, and scores how clearly their sum stands out from the noise. Takes the probability-weighted mean path, with a preference for "no shift". Then moves each image back along that path with an exact Fourier shift; the shift and its uncertainty are also passed on | all images vote on one path, not each image against the first. With weak signal no path stands out, and the images stay put instead of being moved by noise. The exact shift loses nothing and moves fine detail by any distance |
| Encoder (U-Net way down) | the same small convolutions for every image, at four scales (S, S/2, S/4, S/8 for an image of S px) | cleaning is mostly local, wider conv did not help much |
| Exchange | at the three coarser scales every image sees the learned mean of all object images and of all references at the same place; at the coarsest scale, attention lets places inside an image and images at the same place talk | images help each other before they are merged |
| Merge | a learned, per-pixel weighted mean of the feature maps, over all specimen images and separately over all references | |
| Decoder | a small U-Net on the merged result | |
| Outputs | phase map (as cos and sin, so it never jumps at 6.28 rad); the density of the measured value | the value gets a range, not only a number |


## Loss
Loss = 1 x value NLL + 10 x phase map error + 80 x error of neighbouring differences. Map and step terms are measured after the best overall phase. Step weight 80: best of 0 / 20 / 80 in one short test (width 8, 1,800 steps, one run): gradient error 0.0734 / 0.0722 / 0.0695, phase error 0.1504 / 0.1498 / 0.1479 rad; 80 was the largest value tried. Value head: its gradient does not reach the image part (`leak=0`), and head and image part are clipped separately.
