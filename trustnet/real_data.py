"""Real hologram files -> stacks the model can read.

  from trustnet import real_data
  stack, side, info = real_data.magnetite(frames=range(8), crop=(600, 500))   # torch (1, 16, 128, 128), (1, 2)

Magnetite (data/magnetite/stack_{obj,ref}_minus.dm4, 30 + 30 frames, 3838 x 3710, 0.1452 nm, stripes 15.6 px):
  * Shrunk 3x by SUMMING 3 x 3 pixels (electron counts are kept: mean counts x 9, Poisson statistics stay Poisson). Stripes become
    about 5.2 px, pixel 0.436 nm. A 3 x 3 sum is a box filter, so there is no aliasing of the stripe (0.064 cycles/px -> 0.19, far from
    the Nyquist limit 0.5), only a loss of stripe contrast by sinc(3 * 0.064) = 0.94 for object and reference alike.
    The leftover rows/columns (3838 = 3 * 1279 + 1, 3710 = 3 * 1236 + 2) are dropped at the bottom/right edge.
  * Cached as float32 .npz in data/cache/ (the 1.7 GB files are read once, frame by frame through a memmap).
  * Object and reference use the SAME crop (same detector position) and the same frame numbers (frame k of each stack). The two stacks
    were taken one after the other, so frame k of obj and frame k of ref are not simultaneous.
  * `side` = (row, column) direction of the carrier in cycles/pixel, measured on the shrunken reference mean. It only chooses between the
    two mirror spots (column > 0); the model finds the spot itself (gpu.find_spot).

Vacuum (data/holodenoiser/Extracted, one 512 x 512 obj/ref pair per exposure): see `vacuum`; there is no honest n >= 2 stack, so it
raises unless you ask for the explicit alternative.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MAG = ROOT / "data/magnetite"
VAC = ROOT / "data/holodenoiser/Extracted"
CACHE = ROOT / "data/cache"
SIZE = 128
PIXEL_NM = 0.1452267   # from the dm4 tags (holosim.measure_real)


def open_dm4(path):
    """memmap of a dm4 stack (frames, rows, columns); nothing is loaded."""
    from ncempy.io import dm
    with dm.fileDM(str(path), on_memory=False) as d:
        dtype = {2: "<f4", 7: "<i4", 1: "<i2", 10: "<u2", 11: "<u4"}[int(d.dataType[1])]
        shape = (int(d.zSize[1]), int(d.ySize[1]), int(d.xSize[1]))
        return np.memmap(path, dtype, "r", int(d.dataOffset[1]), shape)


def bin_sum(frame, f):
    h, w = frame.shape[0] // f * f, frame.shape[1] // f * f
    return frame[:h, :w].astype(np.float32).reshape(h // f, f, w // f, f).sum((1, 3))


def carrier(image):
    """(row, column) carrier of the stripes in cycles/pixel (column >= 0) and the spacing in pixels, from the Hann-windowed spectrum
    with a parabolic refinement of the peak. Ignores everything below 0.02 cycles/px of the centre."""
    h, w = image.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    S = np.abs(np.fft.rfft2((image - image.mean()) * win))
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    S[np.hypot(fy, fx) < 0.02] = 0
    S[:, 0] = 0
    iy, ix = np.unravel_index(S.argmax(), S.shape)
    L = np.log(S + 1e-30)

    def refine(m, p):   # parabola through three log-magnitudes: offset of the peak in bins
        d = m - 2 * L[iy, ix] + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d

    dy = refine(L[(iy - 1) % h, ix], L[(iy + 1) % h, ix])
    dx = refine(L[iy, ix - 1], L[iy, ix + 1]) if 0 < ix < S.shape[1] - 1 else 0.0
    ky, kx = (np.fft.fftfreq(h)[iy] + dy / h), (ix + dx) / w
    return np.array([ky, kx]), 1 / np.hypot(ky, kx)


def shrunk(which, factor=3):
    """Cached shrunken stack of data/magnetite/stack_{obj|ref}_minus.dm4: float32 (frames, rows/f, cols/f)."""
    cache = CACHE / f"magnetite_{which}_minus_bin{factor}.npz"
    if cache.exists():
        return np.load(cache, allow_pickle=False)["frames"]
    stack = open_dm4(MAG / f"stack_{which}_minus.dm4")
    out = np.stack([bin_sum(np.asarray(stack[k]), factor) for k in range(len(stack))])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache, frames=out)
    return out


def magnetite(frames=range(8), crop=(0, 0), factor=3, size=SIZE):
    """Stack of the given frames (same numbers for object and reference), crop = (row, column) of the top-left corner in SHRUNKEN pixels
    (rows 0..1278-128, columns 0..1235-128 for factor 3). Returns torch (stack (1, 2n, 128, 128) object frames first, side (1, 2), info)."""
    import torch
    frames = [int(k) for k in frames]
    r, c = int(crop[0]), int(crop[1])
    obj, ref = shrunk("obj", factor), shrunk("ref", factor)
    if not (0 <= r <= obj.shape[1] - size and 0 <= c <= obj.shape[2] - size):
        raise ValueError(f"crop {crop} outside {obj.shape[1:]} - {size}")
    stack = np.concatenate([obj[frames, r:r + size, c:c + size], ref[frames, r:r + size, c:c + size]])[None]
    k, spacing = carrier(ref[frames].mean(0))
    info = dict(frames=frames, crop=(r, c), factor=factor, pixel_nm=PIXEL_NM * factor, stripe_px=float(spacing), carrier_cycles_per_px=k,
                mean_obj=float(stack[0, :len(frames)].mean()), mean_ref=float(stack[0, len(frames):].mean()))
    return torch.from_numpy(np.ascontiguousarray(stack, np.float32)), torch.from_numpy(k[None].astype(np.float32)), info


def vacuum(*args, **kwargs):
    raise NotImplementedError(
        "Each vacuum file set is ONE object + ONE reference image per exposure time (different exposures have different mean counts and are "
        "separate acquisitions). Cutting one image into patches gives different places, not repeats of the same field, and duplicating "
        "frames would invent data. So no honest n >= 2 stack exists; use vacuum_pair for a single pair (not for the model).")


def vacuum_pair(path_obj, shrink=True):
    """One vacuum obj/ref pair as float arrays (512, 512), not model input. shrink=False keeps the native 6.89 px stripes."""
    import tifffile
    po = Path(path_obj)
    pr = po.with_name(po.name.replace("_obj", "_ref").replace("-obj", "-ref").replace("-ob ", "-re "))
    return tifffile.imread(po).astype(np.float32), tifffile.imread(pr).astype(np.float32)
