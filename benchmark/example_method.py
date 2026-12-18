"""A small example of the interface, in numpy only: every hologram reconstructed by itself
(side band cut out with a round window of a third of the stripe frequency), divided by the
averaged reference wave, then all object waves averaged, each turned to the overall phase of the
first (the stripes move between images). No drift correction and no filter adapted to the noise:
at very low counts it returns mostly noise. On the public set about as good as the published default.

    python -m benchmark benchmark/example_method.py
"""
import numpy as np


def carrier(references, side):
    """The strongest spot of the references' summed spectrum near the rough stripe frequency (bin)"""
    S = references.shape[-1]
    power = sum(np.abs(np.fft.fft2(r - r.mean())) ** 2 for r in references)
    f = np.fft.fftfreq(S) * S                          # cycles per image
    near = np.hypot(f[:, None] - side[0], f[None] - side[1]) < 0.3 * np.hypot(*side)
    return np.unravel_index(np.argmax(power * near), power.shape)


def side_band(image, peak):
    """Complex wave of one hologram: the side band around `peak`, moved to the middle"""
    S = image.shape[-1]
    f = np.fft.fftfreq(S) * S
    k = (f[peak[0]], f[peak[1]])
    window = np.hypot(f[:, None] - k[0], f[None] - k[1]) < np.hypot(*k) / 3
    F = np.fft.fft2(image / image.mean() - 1)
    return np.fft.ifft2(np.roll(F * window, (-peak[0], -peak[1]), (0, 1)))


def reconstruct(objects, references, info):
    """objects, references: (n, S, S) raw counts. Returns a complex map; only its angle counts."""
    peak = carrier(references, info["side"])           # the same for all images
    refs = [side_band(r, peak) for r in references]
    ref = sum(r * np.exp(1j * np.angle(np.vdot(r, refs[0]))) for r in refs)   # stripes move between images
    waves = [side_band(o, peak) * np.conj(ref) / np.abs(ref).clip(1e-9) for o in objects]
    return sum(w * np.exp(1j * np.angle(np.vdot(w, waves[0]))) for w in waves)
