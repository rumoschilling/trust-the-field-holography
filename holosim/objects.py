"""Random specimens: thickness -> electric phase and absorption, magnetisation -> magnetic phase.

Electric phase = C_E * V0 * thickness. The magnetic phase is the long-range 2-D convolution of the
projected magnetisation with r / (2 pi r^2); for a sphere it reproduces the closed form.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.constants import c, e, h, hbar, m_e
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter

E_HBAR = e / hbar * 1e-18    # rad / (T nm^2)
V_MAGNETITE, V_CARBON, V_GAAS = 17.0, 9.0, 14.0   # mean inner potentials in V, approximate
B_MAGNETITE = 0.6            # saturation induction in T
MFP_NM = 120.0               # attenuation length, ASSUMED


def wavelength_nm(voltage_kv):
    ev, rest = voltage_kv * 1e3 * e, m_e * c**2
    return h * c / np.sqrt(ev * (ev + 2 * rest)) * 1e9


def c_e(voltage_kv):
    """Electric phase per volt and nm."""
    ev, rest = voltage_kv * 1e3 * e, m_e * c**2
    wavelength = h * c / np.sqrt(ev * (ev + 2 * rest))
    return 2 * np.pi / wavelength * (ev + rest) / (ev * (ev + 2 * rest)) * e * 1e-9


@dataclass
class Scene:
    """Maps on a canvas that is `margin` pixels larger than the field on every side."""
    electric: np.ndarray
    magnetic: np.ndarray
    amplitude: np.ndarray
    margin: int = 0
    info: dict = field(default_factory=dict)


def magnetic_phase(mx, my, pixel_nm):
    """Phase of a projected in-plane magnetisation (T nm) for an infinite plane: no periodic images."""
    n, m = mx.shape
    y, x = np.arange(-(n - 1), n) * pixel_nm, np.arange(-(m - 1), m) * pixel_nm
    r2 = y[:, None]**2 + x[None, :]**2
    r2[n - 1, m - 1] = np.inf    # kernel is odd, so its central pixel averages to 0
    shape = [next_fast_len(3 * k - 2, real=True) for k in (n, m)]

    def conv(a, kernel):
        return irfft2(rfft2(a, shape) * rfft2(kernel, shape), shape)[n - 1:2 * n - 1, m - 1:2 * m - 1]

    return -E_HBAR * pixel_nm**2 / (2 * np.pi) * (conv(mx, y[:, None] / r2) - conv(my, x[None, :] / r2))


def sphere(x, y, a):
    return 2 * np.sqrt(np.clip(a**2 - x**2 - y**2, 0, None))


def polyhedron(x, y, a, rng):
    """Projected thickness of a randomly rotated cube, octahedron or cuboctahedron-like cut."""
    q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    cube = np.vstack([np.eye(3), -np.eye(3)]) @ q
    octa = np.array([[i, j, k] for i in (1, -1) for j in (1, -1) for k in (1, -1)]) / np.sqrt(3) @ q
    kind = rng.integers(3)
    planes = [(cube, 0.7)] if kind == 0 else [(octa, 0.7)] if kind == 1 else [(cube, 0.85), (octa, 0.85)]
    top, bottom = np.full(x.shape, np.inf), np.full(x.shape, -np.inf)
    for normals, d in planes:
        for nx, ny, nz in normals:
            z = (a * d - nx * x - ny * y) / nz
            if nz > 0:
                np.minimum(top, z, out=top)
            else:
                np.maximum(bottom, z, out=bottom)
    return np.clip(top - bottom, 0, None)


def carbon(shape, rng, pixel_nm, x, y, span):
    """Rough amorphous film, in half of the cases ending in vacuum along a wavy line."""
    rough = gaussian_filter(rng.standard_normal(shape), rng.uniform(0.8, 3) / pixel_nm, mode="wrap")
    t = rng.uniform(3, 20) + rng.uniform(0.2, 1.5) * rough / rough.std()
    a, w1, w2 = rng.uniform(0, 2 * np.pi), rng.uniform(5, 15), rng.uniform(2, 6)
    u, v = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
    edge = rng.uniform(0, 0.35) * span + 0.02 * span * (np.sin(v * w1 / span) + np.sin(v * w2 / span + 1))
    has_edge = rng.random() < 0.5
    return np.clip(t, 0, None) * (np.clip((edge - u) / 2 + 0.5, 0, 1) if has_edge else 1)


def place(rng, count, span, lo, hi):
    """Non-overlapping (x, y, radius) in nm, centre of the field = 0."""
    spots = []
    for _ in range(40 * count):
        r = rng.uniform(lo, hi)
        cx, cy = rng.uniform(-0.45, 0.45, 2) * span
        if all(np.hypot(cx - a, cy - b) > 1.05 * (r + s) for a, b, s in spots):
            spots.append((cx, cy, r))
        if len(spots) == count:
            break
    return spots


def make_scene(config, rng, margin):
    n, px = config.size + 2 * margin, config.pixel_nm
    span = config.size * px
    axis = (np.arange(n) - (n - 1) / 2) * px
    y, x = np.meshgrid(axis, axis, indexing="ij")
    zero = np.zeros((n, n))
    potential, thick, mx, my = zero.copy(), zero.copy(), zero.copy(), zero.copy()   # V nm, nm, T nm, T nm
    extra, info, kind = 0.0, {"scene": config.scene}, config.scene

    if kind in ("particles", "vortex"):
        film = carbon((n, n), rng, px, x, y, span)
        potential += V_CARBON * film
        thick += film
        info["objects"] = []
        for cx, cy, r in place(rng, int(rng.integers(1, 7)), span, 0.05 * span, min(0.2 * span, 60)):
            dx, dy = x - cx, y - cy
            rho = np.hypot(dx, dy)
            if kind == "vortex":
                shape, t = "vortex", rng.uniform(5, 30) * np.clip((r - rho) / px + 0.5, 0, 1)
                turn = rng.choice([-1, 1]) * B_MAGNETITE / np.hypot(rho, min(5.0, 0.2 * r))
                mx += -turn * dy * t
                my += turn * dx * t
            else:
                shape = str(rng.choice(["sphere", "disk", "polyhedron"]))
                if shape == "sphere":
                    t = sphere(dx, dy, r)
                elif shape == "disk":
                    t = rng.uniform(0.3, 1.2) * r * np.clip((r - rho) / px + 0.5, 0, 1)
                else:
                    t = polyhedron(dx, dy, r, rng)
                a, tilt = rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi / 2)   # beam sees cos(tilt)
                mx += B_MAGNETITE * np.cos(tilt) * np.cos(a) * t
                my += B_MAGNETITE * np.cos(tilt) * np.sin(a) * t
            potential += V_MAGNETITE * t
            thick += t
            info["objects"].append({"shape": shape, "x_nm": cx, "y_nm": cy, "radius_nm": r})
    elif kind == "pn":
        a, t = rng.uniform(0, 2 * np.pi), rng.uniform(80, 300)
        u, v = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
        u = u - rng.uniform(-0.2, 0.2) * span - rng.uniform(-0.1, 0.1) * span * (2 * v / span)**2
        width = rng.uniform(0.02, 0.2) * span
        s = np.clip(u / width, -1, 1)       # depletion approximation: parabola on each side
        step = rng.uniform(0.6, 1.4)        # built-in potential in V
        thick += t * (1 + rng.uniform(0, 0.02) * v / span)      # slight wedge
        potential += thick * step * 0.5 * (s * (2 - np.abs(s))) + V_GAAS * (thick - t)
        info.update(step_rad=c_e(config.voltage_kv) * step * t, width_nm=2 * width, thickness_nm=t)
    elif kind == "smooth":
        for _ in range(int(rng.integers(1, 4))):
            f = gaussian_filter(rng.standard_normal((n, n)), rng.uniform(0.03, 0.15) * config.size, mode="wrap")
            extra = extra + rng.uniform(0.1, 2.0) * f / f.std()
        f = gaussian_filter(rng.standard_normal((n, n)), 0.1 * config.size, mode="wrap")
        thick += 10 * (1 + np.tanh(f / f.std()))
    magnetic = magnetic_phase(mx, my, px) if mx.any() or my.any() else zero
    electric = c_e(config.voltage_kv) * potential + extra
    return Scene(config.phase_scale * electric, config.phase_scale * magnetic,
                 np.exp(-config.absorption * thick / (2 * MFP_NM)), margin, info)
