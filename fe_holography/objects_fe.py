"""Pure-Fe specimens for holosim: thickness and projected magnetisation -> electric phase, magnetic phase, amplitude.

Electric phase  phi_E = C_E * V0 * t.
Magnetic phase  phi_M from the projected in-plane magnetisation (T nm) with holosim's real-space kernel, so stray
fields outside the specimen are included.
Amplitude       A = exp(-t / (2 * MFP_NM)).

Flipping the specimen over = rotating it by 180 deg about the vertical in-plane axis (image rows direction):
(x, y, z) -> (-x, y, -z). The image is mirrored left-right and, because M is an axial vector, (Mx, My) -> (-Mx, My).
Result: phi_E,flip(x, y) = phi_E(-x, y) and phi_M,flip(x, y) = -phi_M(-x, y).
"""
from dataclasses import dataclass
import numpy as np
from holosim import Scene
from holosim.objects import c_e, magnetic_phase, sphere

VOLTAGE_KV = 300.0
V0_FE = 22.0       # mean inner potential of Fe in V, ASSUMED (literature and calculations roughly 20-30 V)
BS_FE = 2.15       # saturation induction mu0 Ms of Fe in T, room temperature
MFP_NM = 100.0     # effective attenuation length for the amplitude, ASSUMED
CORE_NM = 10.0     # vortex core radius: in-plane magnetisation falls off inside it


@dataclass
class Specimen:
    thickness: np.ndarray   # nm
    mx: np.ndarray          # projected magnetisation, T nm
    my: np.ndarray


def _grid(n, pixel_nm):
    axis = (np.arange(n) - (n - 1) / 2) * pixel_nm
    return np.meshgrid(axis, axis, indexing="ij")     # y (rows), x (columns), canvas centre = 0


def _box(x, y, length_x, width_y, pixel_nm):
    """1 inside a rectangle centred at 0, linear antialiasing over one pixel at the edges."""
    return np.clip((length_x / 2 - np.abs(x)) / pixel_nm + 0.5, 0, 1) * np.clip((width_y / 2 - np.abs(y)) / pixel_nm + 0.5, 0, 1)


def sphere_vortex(n, pixel_nm, diameter_nm=100.0):
    """Fe sphere with a magnetic vortex, axis along the beam, counter-clockwise in the image."""
    y, x = _grid(n, pixel_nm)
    t = sphere(x, y, diameter_nm / 2)
    turn = BS_FE / np.hypot(np.hypot(x, y), CORE_NM)
    return Specimen(t, -turn * y * t, turn * x * t)


def cube_uniform(n, pixel_nm, edge_nm=200.0):
    """Fe cube, faces normal to the beam, single domain magnetised along +x (columns)."""
    y, x = _grid(n, pixel_nm)
    t = edge_nm * _box(x, y, edge_nm, edge_nm, pixel_nm)
    return Specimen(t, BS_FE * t, np.zeros_like(t))


def bar_dipole(n, pixel_nm, length_nm=400.0, width_nm=100.0, thickness_nm=50.0):
    """Fe bar, long axis along x, magnetised uniformly along +x: a dipole with stray field at the ends."""
    y, x = _grid(n, pixel_nm)
    t = thickness_nm * _box(x, y, length_nm, width_nm, pixel_nm)
    return Specimen(t, BS_FE * t, np.zeros_like(t))


SPECIMENS = {"sphere_vortex": sphere_vortex, "cube_uniform": cube_uniform, "bar_dipole": bar_dipole}


def flipped(s):
    """The specimen turned over about the vertical in-plane axis."""
    return Specimen(s.thickness[:, ::-1], -s.mx[:, ::-1], s.my[:, ::-1])


def scene(s, pixel_nm, margin):
    """holosim Scene; the maps must be field size + 2 * margin on each side."""
    electric = c_e(VOLTAGE_KV) * V0_FE * s.thickness
    magnetic = magnetic_phase(s.mx, s.my, pixel_nm)
    amplitude = np.exp(-s.thickness / (2 * MFP_NM))
    return Scene(electric, magnetic, amplitude, margin)
