"""A fixed Fourier aperture and independent object/reference frame pairs.

Coordinates are (row, column); carrier frequencies are FFT bins. Positive
sideband reconstruction follows I = A * (1 + V*cos(k.r + phase)).
"""

from dataclasses import dataclass
import numpy as np
from scipy.stats import t


@dataclass(frozen=True)
class Reconstruction:
    phase: np.ndarray
    visibility: float


def _image(array):
    array = np.asarray(array, dtype=float)
    if array.ndim != 2 or min(array.shape) < 16 or not np.isfinite(array).all():
        raise ValueError("Expected a finite 2-D hologram of at least 16 x 16 pixels")
    if array.mean() <= 0:
        raise ValueError("Hologram mean intensity must be positive")
    return array


def sideband_wave(image, carrier=(0, 28), radius=8):
    """Demodulate an integer carrier and apply the same cosine Fourier aperture."""
    image = _image(image)
    h, w = image.shape
    cy, cx = carrier
    if not all(float(v).is_integer() for v in carrier):
        raise ValueError("The baseline supports integer FFT-bin carriers only")
    separation = np.hypot(cy, cx)
    if not (
        radius > 1
        and separation > 2 * radius
        and abs(cy) + radius < h / 2
        and abs(cx) + radius < w / 2
    ):
        raise ValueError("Carrier/aperture overlap DC, conjugate sideband, or Nyquist")
    y, x = np.indices(image.shape)
    demodulated = image * np.exp(-2j * np.pi * (cy * y / h + cx * x / w))
    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    distance = np.hypot(fy[:, None], fx[None, :])
    # Flat interior and cosine taper avoid a sharp ringing boundary.
    aperture = np.where(
        distance <= radius / 2,
        1.0,
        np.where(
            distance < radius,
            0.5 * (1 + np.cos(np.pi * (distance - radius / 2) / (radius / 2))),
            0.0,
        ),
    )
    wave = np.fft.ifft2(np.fft.fft2(demodulated) * aperture)
    visibility = float(2 * np.mean(np.abs(wave)) / image.mean())
    return wave, visibility


def reconstruct(object_hologram, reference_hologram, carrier=(0, 28), radius=8):
    """Return reference-corrected phase. Simple unwrap assumes smooth phase.

    This is a teaching baseline: no registration, residue-aware unwrapping,
    carrier refinement, or correction for nonstationary reference drift.
    """
    obj, ref = _image(object_hologram), _image(reference_hologram)
    if obj.shape != ref.shape:
        raise ValueError("Object and reference shapes must match")
    ow, ov = sideband_wave(obj, carrier, radius)
    rw, rv = sideband_wave(ref, carrier, radius)
    phase = np.unwrap(np.unwrap(np.angle(ow * np.conj(rw)), axis=0), axis=1)
    phase -= phase.mean()  # one global gauge only; no plane subtraction
    return Reconstruction(phase, min(ov, rv))


def measurement(phase):
    """Right-minus-left mean phase in two fixed central rectangles, in radians."""
    h, w = phase.shape
    return float(
        phase[h // 3 : 2 * h // 3, 5 * w // 8 : 7 * w // 8].mean()
        - phase[h // 3 : 2 * h // 3, w // 8 : 3 * w // 8].mean()
    )


def metrics(predicted, truth):
    """Same pixel grid/aperture for all methods; only a global phase gauge removed."""
    error = predicted - truth
    error -= error.mean()
    py, px = np.gradient(predicted)
    ty, tx = np.gradient(truth)
    interior = (slice(8, -8), slice(8, -8))
    return {
        "phase_rmse_rad": float(np.sqrt(np.mean(error[interior] ** 2))),
        "gradient_rmse_rad_per_pixel": float(
            np.sqrt(np.mean(((px - tx) ** 2 + (py - ty) ** 2)[interior]))
        ),
        "measurement_error_rad": float(
            abs(measurement(predicted) - measurement(truth))
        ),
    }


def estimate(
    phases,
    visibilities,
    *,
    tolerance=0.03,
    min_visibility=0.08,
    alpha=0.05,
    planned_looks=3,
):
    """Truth-free scalar uncertainty and stopping rule.

    Independent pair measurements include reference shot noise. Bonferroni
    alpha/planned_looks protects scheduled looks under the Student-t model,
    but does NOT remove reconstruction bias or establish experimental coverage.
    """
    if len(phases) < 2 or len(phases) != len(visibilities):
        raise ValueError("At least two matched phase/visibility observations required")
    if not 0 < alpha < 1 or planned_looks < 1 or tolerance <= 0:
        raise ValueError("Invalid interval or tolerance configuration")
    values = np.array([measurement(p) for p in phases])
    half_width = float(
        t.ppf(1 - alpha / (2 * planned_looks), len(values) - 1)
        * values.std(ddof=1)
        / np.sqrt(len(values))
    )
    value = float(values.mean())
    visibility = float(np.median(visibilities))
    decision = (
        "invalid"
        if visibility < min_visibility
        else "accept"
        if half_width <= tolerance
        else "acquire_more"
    )
    return {
        "estimate_rad": value,
        "half_width_rad": half_width,
        "lower_rad": value - half_width,
        "upper_rad": value + half_width,
        "visibility": visibility,
        "decision": decision,
        "object_frames": len(values),
        "reference_frames": len(values),
        "total_frames": 2 * len(values),
    }


class Replay:
    """Sequential pair access. Truth is kept in a separate evaluator dictionary.

    This documents information flow; it is not a secure hidden-test server.
    """

    def __init__(self, object_frames, reference_frames):
        if len(object_frames) != len(reference_frames) or len(object_frames) == 0:
            raise ValueError("Matched nonempty object/reference stacks required")
        self._object = object_frames
        self._reference = reference_frames
        self.used = 0

    def next_pair(self):
        if self.used == len(self._object):
            raise StopIteration("No recorded pairs remain")
        i = self.used
        self.used += 1
        return self._object[i].copy(), self._reference[i].copy()
