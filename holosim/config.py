"""Settings of the generator. Every nuisance has its own strength knob; 0 switches it off.

MAGNETITE holds strengths measured with measure_real.py on one real data set; the ranges in `sample_config`
are ASSUMED, widened so that they contain the measured values (fringe spacing excepted).
Angles in radians, lengths in nm, times in s, image positions in pixels (row, column).
"""
from dataclasses import dataclass, asdict, replace
import numpy as np

SCENES = ("particles", "vortex", "pn", "smooth", "vacuum")

# Disjoint from each other and from the starter's seeds (validation 100+, test 10000+).
SPLITS = {
    "train": range(1_000_000, 2_000_000),
    "validation": range(2_000_000, 2_100_000),
    "test": range(3_000_000, 3_100_000),
}


@dataclass(frozen=True)
class Config:
    # imaging
    size: int = 512
    frames: int = 16                  # object frames, and equally many reference frames
    scene: str = "particles"
    counts: float = 30.0              # mean electrons per pixel and frame in vacuum
    visibility: float = 0.35          # fringe contrast before vibration blur and detector MTF
    fringe_px: float = 5.0            # fringe spacing in pixels
    carrier_deg: float = 0.0          # direction of the carrier; 0 = along columns (vertical fringes)
    margin_px: int = 0                # hidden rim that drift can bring into view; 0 = max(32, size / 8)
    snap_carrier: bool = True         # round to whole FFT bins, which the starter's demodulation needs
    pixel_nm: float = 0.4
    voltage_kv: float = 300.0
    shot_noise: float = 1.0           # 1 = Poisson; 0 = none; between = noise scaled by this factor
    phase_scale: float = 1.0          # multiplies the object phase
    absorption: float = 1.0           # 1 = amplitude exp(-t / 2 mfp); 0 = pure phase object
    common_phase_rad: float = 0.0     # smooth aberration shared by object and reference (cancels)
    # timing: object frames first, then the reference frames
    exposure_s: float = 1.0
    gap_s: float = 0.2
    reference_delay_s: float = 30.0
    # specimen drift: thermal, one fixed direction. Moves the object, not the fringes.
    thermal_drift_nm_per_s: float = 0.0
    thermal_direction_deg: float | None = None   # None = random
    thermal_decay_s: float = 0.0      # 0 = constant speed, else speed ~ exp(-t / decay)
    # fringe drift: vibration. Moves the fringes, not the object; one scalar for the whole field.
    vibration_rad: float | tuple = 0.0   # fringe phase amplitude: one number shared equally, or one per frequency
    vibration_hz: tuple = (0.7, 50.0)  # slow part shifts whole frames, fast part only lowers contrast
    # optional extras from McLeod's thesis (2013) section 4.3, off by default.
    # Variance added per second and axis. His microscope: 0.0008 nm^2/s (=2 D_i), 0.003 rad^2/s (=D_phi).
    specimen_walk_nm2_per_s: float = 0.0
    fringe_trend_rad_per_s: float = 0.0
    fringe_walk_rad2_per_s: float = 0.0
    # bad reference: smooth phase in the object frames only, constant over the stack
    ref_offset_rad: float = 0.0
    ref_gradient_rad: float = 0.0     # peak-to-valley across the field, random direction
    ref_curvature_rad: float = 0.0    # peak-to-valley, random astigmatic quadratic
    # stigmator, constant over the stack and equal in object and reference frames
    ellipticity: float = 0.0          # whole hologram stretched by 1 + e/2 along one axis, 1 - e/2 across it
    astigmatism_nm: float = 0.0       # focus +a along the axis and -a across it; blurs the object, not the fringes
    stigmator_deg: float | None = None   # direction of the axis, for both effects; None = random
    # detector
    detector: str = "counting"        # "counting" or "linear"
    mtf_sigma_px: float = 0.0         # Gaussian point spread
    gain_adu: float = 36.4            # linear mode, HoloDenoiser paper
    readout_adu: float = 18.0         # linear mode, HoloDenoiser paper
    gain_error: float = 0.0           # relative rms of a fixed pixel pattern, same in all frames

    def __post_init__(self):
        if self.scene not in SCENES:
            raise ValueError(f"scene must be one of {SCENES}")
        if self.detector not in ("counting", "linear"):
            raise ValueError("detector must be 'counting' or 'linear'")
        if self.size < 64 or self.frames < 1 or self.counts <= 0 or not 0 <= self.visibility <= 1:
            raise ValueError("need size >= 64, frames >= 1, counts > 0, visibility in [0, 1]")
        if self.fringe_px <= 2 or self.pixel_nm <= 0 or self.exposure_s <= 0 or self.gap_s < 0:
            raise ValueError("need fringe_px > 2, pixel_nm > 0, exposure_s > 0, gap_s >= 0")
        strengths = ("shot_noise", "absorption", "thermal_drift_nm_per_s", "thermal_decay_s", "vibration_rad",
                     "specimen_walk_nm2_per_s", "fringe_walk_rad2_per_s", "mtf_sigma_px", "readout_adu", "gain_error",
                     "ellipticity", "astigmatism_nm")
        if isinstance(self.vibration_rad, tuple) and len(self.vibration_rad) != len(self.vibration_hz):
            raise ValueError("give one vibration amplitude per frequency")
        if any(np.min(getattr(self, s)) < 0 for s in strengths):
            raise ValueError("strengths cannot be negative")

    @property
    def carrier(self):
        """(row, column) frequency in FFT bins."""
        a = np.deg2rad(self.carrier_deg)
        f = self.size / self.fringe_px
        c = (f * np.sin(a), f * np.cos(a))
        return tuple(int(round(v)) for v in c) if self.snap_carrier else c

    @property
    def vibration_amplitudes(self):
        a = self.vibration_rad
        return a if isinstance(a, tuple) else (a / max(1, len(self.vibration_hz)),) * len(self.vibration_hz)

    def without_nuisances(self):
        """Same object and imaging, shot noise only."""
        return replace(self, thermal_drift_nm_per_s=0.0, vibration_rad=0.0, specimen_walk_nm2_per_s=0.0,
                       fringe_trend_rad_per_s=0.0, fringe_walk_rad2_per_s=0.0, ref_offset_rad=0.0,
                       ref_gradient_rad=0.0, ref_curvature_rad=0.0, ellipticity=0.0, astigmatism_nm=0.0,
                       mtf_sigma_px=0.0, gain_error=0.0,
                       detector="counting")

    asdict = asdict


# Measured on data/magnetite (zenodo 21108532): K2 counting, 300 kV, 30 + 30 frames of 2 s, one specimen.
# The time between frames is not in the file (2 to 6.7 s); gap 0 is ASSUMED, so "per second" values are upper ends
# while "per frame" values are measured. Vibration is a fit; a random walk of 0.5 rad^2/s fits equally well.
MAGNETITE = dict(
    counts=8.7, visibility=0.317, fringe_px=15.65, carrier_deg=54.7, pixel_nm=0.145, exposure_s=2.0, gap_s=0.0,
    reference_delay_s=140.0,
    thermal_drift_nm_per_s=0.095,                           # 0.19 nm per frame, nearly straight
    vibration_rad=(3.0, 0.7), vibration_hz=(0.02, 0.33),    # slow sway of whole frames + blur within a frame
    gain_error=0.029,                                       # white fixed pattern, shared by object and reference
)


def split_of(seed):
    return next((name for name, r in SPLITS.items() if seed in r), None)


def sample_config(seed, **fixed):
    """Random settings for one seed. Keyword arguments override the drawn values."""
    rng = np.random.default_rng([seed, 0])

    def log(lo, hi):
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    def maybe(p, value):   # always draws, so overrides don't change the other settings
        return value if rng.random() < p else 0.0

    drawn = dict(
        scene=str(rng.choice(SCENES, p=[0.4, 0.15, 0.15, 0.2, 0.1])),
        counts=log(1, 200),                     # range of the HoloDenoiser vacuum data
        visibility=float(rng.uniform(0.05, 0.6)),
        fringe_px=float(rng.uniform(4, 9)),     # paper: 6.3 and 6.9
        carrier_deg=float(rng.uniform(-90, 90)),
        pixel_nm=log(0.15, 0.6),                # paper: 0.21 and 0.36
        common_phase_rad=float(rng.uniform(0, 1.5)),
        thermal_drift_nm_per_s=maybe(0.7, log(0.003, 0.1)),
        thermal_decay_s=maybe(0.5, log(20, 300)),
        vibration_rad=(maybe(0.7, log(0.2, 4)), maybe(0.7, log(0.05, 1))),
        vibration_hz=(log(0.005, 0.3), log(0.3, 120)),
        ref_offset_rad=float(rng.uniform(-np.pi, np.pi)),
        ref_gradient_rad=maybe(0.5, log(0.02, 1.0)),
        ref_curvature_rad=maybe(0.5, log(0.02, 0.5)),
        detector=str(rng.choice(["counting", "linear"])),
        mtf_sigma_px=float(rng.uniform(0, 0.8)),
        gain_error=maybe(0.5, log(0.001, 0.04)),
        ellipticity=maybe(0.5, log(0.002, 0.04)),
        astigmatism_nm=maybe(0.5, log(100, 5000)),
    )
    return Config(**{**drawn, **fixed})
