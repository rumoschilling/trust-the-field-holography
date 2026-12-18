"""simulate(seed, config) -> object frames, reference frames, truth.

Expected counts: object     N [(1 + A^2)/2 + V A cos(carrier + common + mismatch + phase + fringe(t))]
                 reference  N [1 + V cos(carrier + common + fringe(t))]
averaged over each exposure, then detected. Order for the object wave: astigmatism, drift, stretch. Random streams are separate per effect, so switching one
effect on or off keeps the same object and the same random draws of the other effects.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, spline_filter
from .config import Config
from .objects import Scene, make_scene, wavelength_nm

SUBSTEPS = 16    # time samples per exposure for slow motion


@dataclass(frozen=True)
class Truth:
    """Evaluator only. Maps are cropped to the field, at the specimen position of object frame 0.

    They show the undistorted specimen; `phase_on_detector` is the same phase with the stigmator's stretch."""
    electric: np.ndarray
    magnetic: np.ndarray
    amplitude: np.ndarray
    common_phase: np.ndarray
    reference_mismatch: np.ndarray      # error that no number of frames removes
    specimen_shift_px: np.ndarray       # (frames, 2) mean row, column shift relative to frame 0
    fringe_phase_object: np.ndarray     # (frames,) effective fringe phase in rad
    fringe_phase_reference: np.ndarray
    contrast_object: np.ndarray         # (frames,) visibility factor left by fringe motion
    contrast_reference: np.ndarray
    phase_on_detector: np.ndarray
    stigmator_rad: float
    carrier: tuple                      # as recorded, so including the stretch
    seed: int
    config: Config
    scene_info: dict

    @property
    def phase(self):
        return self.electric + self.magnetic


def _walk(rng, variance_rate, times, dims):
    """Brownian path at the given increasing times; always draws, so the streams stay aligned."""
    steps = np.diff(times, prepend=times[0])
    return np.cumsum(np.sqrt(variance_rate * steps)[:, None] * rng.standard_normal((len(times), dims)), axis=0)


def _frame_times(config, samples):
    """(2 * frames, samples) times, object frames first."""
    start = np.arange(2.0 * config.frames) * (config.exposure_s + config.gap_s)
    start[config.frames:] += config.reference_delay_s
    return start[:, None] + (np.arange(samples) + 0.5) / samples * config.exposure_s


def specimen_path(config, rng):
    """(frames, SUBSTEPS, 2) shifts in pixels, (row, column), relative to the middle of frame 0."""
    t = _frame_times(config, SUBSTEPS)[:config.frames]
    a = rng.uniform(0, 2 * np.pi)
    if config.thermal_direction_deg is not None:
        a = np.deg2rad(config.thermal_direction_deg)
    tau = config.thermal_decay_s
    distance = config.thermal_drift_nm_per_s * (tau * (1 - np.exp(-t / tau)) if tau else t)
    path = distance[..., None] * np.array([np.sin(a), np.cos(a)])
    path = path + _walk(rng, config.specimen_walk_nm2_per_s, t.ravel(), 2).reshape(*t.shape, 2)
    path -= path[0].mean(axis=0)
    return path / config.pixel_nm


def fringe_factor(config, rng):
    """(2 * frames,) complex mean of exp(i fringe phase) over each exposure: angle = shift, modulus = contrast."""
    slow = _frame_times(config, SUBSTEPS)
    walk = _walk(rng, config.fringe_walk_rad2_per_s, slow.ravel(), 1).reshape(slow.shape)
    phi0 = rng.uniform(0, 2 * np.pi, len(config.vibration_hz))
    fine = SUBSTEPS * int(np.ceil(max(1, max(config.vibration_hz, default=0) * config.exposure_s)))
    t = _frame_times(config, fine)
    phase = config.fringe_trend_rad_per_s * t + np.repeat(walk, fine // SUBSTEPS, axis=1)
    for a, f, p in zip(config.vibration_amplitudes, config.vibration_hz, phi0):
        phase = phase + a * np.sin(2 * np.pi * f * t + p)
    return np.exp(1j * phase).mean(axis=1)


def _smooth_maps(config, rng):
    """Common aberration, and the object/reference mismatch."""
    u = np.linspace(-0.5, 0.5, config.size)
    y, x = u[:, None], u[None, :]
    p = rng.uniform(0, 2 * np.pi, 4)
    common = config.common_phase_rad / 2 * (np.cos(2 * np.pi * y + p[0]) + 0.6 * np.sin(2 * np.pi * x + p[1]))
    g = x * np.cos(p[2]) + y * np.sin(p[2])
    ratio = rng.uniform(-1, 1)
    a, b = x * np.cos(p[3]) + y * np.sin(p[3]), -x * np.sin(p[3]) + y * np.cos(p[3])
    q = a**2 + ratio * b**2
    return common, config.ref_offset_rad + config.ref_gradient_rad * g / np.ptp(g) + config.ref_curvature_rad * q / np.ptp(q)


def unstretch(ellipticity, angle):
    """Matrix from recorded to undistorted (row, column) coordinates about the field centre."""
    axis = np.array([np.sin(angle), np.cos(angle)])
    along = np.outer(axis, axis)
    return along / (1 + ellipticity / 2) + (np.eye(2) - along) / (1 - ellipticity / 2)


def astigmatic(wave, config, angle):
    """Multiply the spectrum by exp(-i pi lambda a q^2 cos 2(direction - angle))."""
    qy, qx = (np.fft.fftfreq(k, config.pixel_nm) for k in wave.shape)
    q2cos = (qx[None, :]**2 - qy[:, None]**2) * np.cos(2 * angle) + 2 * qx[None, :] * qy[:, None] * np.sin(2 * angle)
    chi = np.pi * wavelength_nm(config.voltage_kv) * config.astigmatism_nm * q2cos
    return np.fft.ifft2(np.fft.fft2(wave) * np.exp(-1j * chi))


def _detect(expected, config, rng, pattern):
    if config.detector == "counting":     # each electron lands in one, possibly displaced, pixel
        if config.mtf_sigma_px:
            expected = gaussian_filter(expected, config.mtf_sigma_px, mode="nearest")
        out = _poisson(expected, config, rng)
    else:                                 # the charge cloud spreads, so neighbouring noise is correlated
        out = _poisson(expected, config, rng)
        if config.mtf_sigma_px:
            out = gaussian_filter(out, config.mtf_sigma_px, mode="nearest")
        out = config.gain_adu * out + config.readout_adu * rng.standard_normal(out.shape)
    return (out * pattern).astype(np.float32)


def _poisson(expected, config, rng):
    if config.shot_noise == 0:
        return expected
    counts = rng.poisson(expected)
    return counts if config.shot_noise == 1 else expected + config.shot_noise * (counts - expected)


def simulate(seed, config=Config(), scene=None):
    """Object frames, reference frames (float32, frames x size x size) and Truth. `scene` overrides the object."""
    streams = [np.random.default_rng([seed, k]) for k in range(1, 8)]
    r_scene, r_specimen, r_fringe, r_maps, r_detector, r_noise, r_stigmator = streams
    size = config.size
    scene = scene or make_scene(config, r_scene, config.margin_px or max(32, size // 8))
    m = scene.margin
    if scene.electric.shape != (size + 2 * m,) * 2:
        raise ValueError("scene maps must have shape size + 2 * margin")
    path = specimen_path(config, r_specimen)
    moving = np.abs(path).max() > 1e-6
    stretched = config.ellipticity > 0
    angle = r_stigmator.uniform(0, np.pi) if config.stigmator_deg is None else np.deg2rad(config.stigmator_deg)
    back = unstretch(config.ellipticity, angle)
    middle = (size - 1) / 2
    reach = np.abs(path).max() + (np.abs(back - np.eye(2)).sum(1).max() * middle if stretched else 0)
    if (moving or stretched) and reach > m - 4:
        raise ValueError(f"drift and stretch reach {reach:.1f} px outside the field, the canvas margin is {m} px")
    factor = fringe_factor(config, r_fringe)
    common, mismatch = _smooth_maps(config, r_maps)
    carrier = config.carrier
    if stretched:
        carrier = tuple(float(v) for v in back.T @ np.array(carrier))
        carrier = tuple(int(round(v)) for v in carrier) if config.snap_carrier else carrier
    cy, cx = carrier
    u = np.arange(size) / size
    vacuum_fringe = np.exp(1j * (2 * np.pi * (cy * u[:, None] + cx * u[None, :]) + common))
    object_fringe = vacuum_fringe * np.exp(1j * mismatch)
    wave = scene.amplitude * np.exp(1j * (scene.electric + scene.magnetic))
    if config.astigmatism_nm:
        wave = astigmatic(wave, config, angle)
    crop = (slice(m, m + size),) * 2
    if moving or stretched:
        coef = [spline_filter(part, order=3) for part in (wave.real, wave.imag)]

    def sample(p, d):      # canvas position of recorded pixel r: margin + centre + back @ (r - centre) - drift
        offset = m - np.asarray(d, float)
        matrix = [1, 1]
        if stretched:
            matrix, offset = back, offset + middle - back @ np.full(2, middle)
        return affine_transform(p, matrix, offset=offset, output_shape=(size, size), order=3, prefilter=False)

    def shifted(d):
        return sample(coef[0], d) + 1j * sample(coef[1], d)

    pattern = 1 + config.gain_error * r_detector.standard_normal((size, size))
    pattern = np.clip(pattern, 0, None)
    n, v = config.counts, config.visibility
    objects = np.empty((config.frames, size, size), np.float32)
    references = np.empty_like(objects)
    still = shifted((0, 0)) if stretched and not moving else wave[crop]
    still_power = np.abs(still)**2
    for k in range(config.frames):
        if moving:
            blur = np.ptp(path[k], axis=0).max()
            picks = [path[k].mean(axis=0)] if blur < 0.1 else \
                path[k][np.unique(np.linspace(0, SUBSTEPS - 1, int(np.clip(np.ceil(4 * blur), 2, SUBSTEPS))).astype(int))]
            waves = [shifted(d) for d in picks]
            mean, power = sum(waves) / len(waves), sum(np.abs(w)**2 for w in waves) / len(waves)
        else:
            mean, power = still, still_power
        expected = n * ((1 + power) / 2 + v * (factor[k] * mean * object_fringe).real)
        objects[k] = _detect(np.clip(expected, 0, None), config, r_noise, pattern)
        expected = n * (1 + v * (factor[config.frames + k] * vacuum_fringe).real)
        references[k] = _detect(expected, config, r_noise, pattern)

    f = config.frames
    phase = scene.electric + scene.magnetic
    recorded = sample(spline_filter(phase, order=3), (0, 0)) if stretched else phase[crop]
    truth = Truth(scene.electric[crop], scene.magnetic[crop], scene.amplitude[crop], common, mismatch,
                  path.mean(axis=1), np.angle(factor[:f]), np.angle(factor[f:]), np.abs(factor[:f]),
                  np.abs(factor[f:]), recorded, angle, carrier, seed, config, scene.info)
    return objects, references, truth
