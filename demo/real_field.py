"""Real (or simulated) image series without truth: where the specimen is in each image, and an unbiased estimate of the error of a phase map from images the method never saw.

The referee. A method makes a phase map from some images. From the OTHER images we form two plain averages, B1 and B2 (specimen moved back, nothing smoothed beyond the resolution limit, nothing learned).
Each is the noise-free wave + its own noise. With d1 = B1 - map and d2 = B2 - map:   mean(d1 * d2) = mean((true average - map)^2),   because the two noises are independent and average to zero.
So habits of a method (smoothing, learned structure) do count as errors. Not seen: what all images share, e.g. a wrong reference, lens errors, a drift error of the tracker, detail finer than the limit.
Known-answer test: check_real_field.py."""
import math
import numpy as np
from scipy import fft, ndimage as ndi

TAU = 2 * math.pi
unit = lambda z: z / np.maximum(np.abs(z), 1e-12)


def cosine(d, full, zero): return np.where(d <= full, 1.0, np.where(d < zero, 0.5 * (1 + np.cos(np.pi * (d - full) / (zero - full))), 0.0))


class Field:
    """obj, ref: (n, rows, columns) counts of the whole field; k: stripe frequency (row, column), cycles/px. Keeps only the side band up to half the stripe frequency: small arrays."""
    def __init__(self, obj, ref, k, shifts=None, limit=0.5):
        self.shape = H, W = obj.shape[1:]; k = np.asarray(k, float); r = np.hypot(*k); self.limit = limit * r; self.n = len(obj)
        m = [2 * math.ceil(self.limit * s) + 2 for s in (H, W)]; self.small = m; self.k0 = [round(k[0] * H), round(k[1] * W)]           # nearest whole frequency; the rest is the same in object and reference
        self.iy, self.ix = [np.arange(-(v // 2), v - v // 2) for v in m]; self.fy, self.fx = self.iy / H, self.ix / W                        # cycles/px
        self.d = np.hypot(self.fy[:, None], self.fx[None]); self.taper = cosine(self.d, 0.9 * self.limit, self.limit)
        mean = ref.mean(dtype=np.float64); self.o, self.r = [np.stack([self._band(f, mean) for f in s]) for s in (obj, ref)]                 # waves on the small grid
        c = self._factors(self.r); self.vacuum = np.abs(c).mean()                                                                          # length of the wave in empty space
        self.s = self.track() if shifts is None else np.asarray(shifts, float)

    def _band(self, f, mean):
        F = fft.fft2(f.astype(np.float32) / mean - 1, workers=2); H, W = self.shape
        return self._back(F[np.ix_((self.iy + self.k0[0]) % H, (self.ix + self.k0[1]) % W)] * self.taper / (H * W))

    _back = lambda self, F: fft.ifft2(fft.ifftshift(F, axes=(-2, -1))) * F.shape[-1] * F.shape[-2]                   # spectrum, zero in the middle -> wave on the small grid
    _forw = lambda self, w: fft.fftshift(fft.fft2(w), axes=(-2, -1)) / (w.shape[-1] * w.shape[-2])
    turn = lambda self, s: np.exp(1j * TAU * (self.fy[:, None] * s[0] + self.fx[None] * s[1]))                          # moves the content by -s

    def _factors(self, w):
        """Stripe position and contrast of every image (complex), relative to their common picture of mean length 1"""
        m = w[0]
        for _ in range(4): c = np.einsum("nyx,yx->n", w, m.conj()); m = np.einsum("n,nyx->yx", c.conj(), w) / (np.abs(c)**2).sum()
        c = np.einsum("nyx,yx->n", w, m.conj()) / (np.abs(m)**2).sum(); return c * np.sqrt((np.abs(m)**2).mean())

    def reference(self, frames):
        """Phase of the averaged reference, smoothed to a third of the limit: there is no specimen in it"""
        w = self.r[frames]; c = self._factors(w); m = np.einsum("n,nyx->yx", c.conj(), w); return np.angle(self._back(self._forw(m) * cosine(self.d, self.limit / 3, 2 * self.limit / 3)))

    def spectrum(self, frames, first=None):
        """Average of the object waves of `frames`, moved to the position of image 0, reference removed -> spectrum on the small grid"""
        o = self.o[frames] * np.exp(-1j * self.reference(frames)); F = self._forw(o) * np.stack([self.turn(self.s[i]) for i in frames]); w = self._back(F); c = self._factors(w)
        return np.einsum("n,nyx->yx", c.conj(), F) / (np.abs(c)**2).sum() * np.sqrt((np.abs(c)**2).mean())

    def crop(self, spec, r, c, size=128):
        """The wave on size x size pixels of the original grid with upper left corner (r, c), which need not be whole numbers; exact, since the wave has no finer detail"""
        y, x = r + np.arange(size), c + np.arange(size); return np.exp(1j * TAU * np.outer(y, self.fy)) @ spec @ np.exp(1j * TAU * np.outer(self.fx, x))

    def track(self, part=None, rounds=4):
        """Shift of the specimen in every image against image 0 (n, 2) in px, from the whole field at once (it moves as one piece). part: window on the small grid, to use only a part.
        Template = the average of all images where it shows structure; it moves with the specimen, so what stands still (illumination, reference) does not pull the answer towards zero"""
        smooth = lambda z, s: ndi.gaussian_filter(z.real, s) + 1j * ndi.gaussian_filter(z.imag, s); o = self.o * np.exp(-1j * self.reference(range(self.n))); o = np.stack([z - smooth(z, 6) for z in o])
        edge = [np.clip(np.minimum(np.arange(m), np.arange(m)[::-1]) / (0.05 * m), 0, 1) for m in o.shape[1:]]; win = np.outer(*edge) if part is None else part; o = o * np.outer(*edge); F = self._forw(o); s = np.zeros((self.n, 2)); M = o[0]
        for k in range(rounds):
            e = ndi.gaussian_filter(np.abs(M)**2, 3); q = (e / (10 * np.median(e)))**2; T = self._forw(M * win * q / (1 + q)).conj()        # weight near 0 where there is only noise, else the detector's fixed pattern (which does not move) counts
            for i in range(self.n): s[i] = self._best(F[i] * T, s[i])
            al = np.stack([F[i] * self.turn(s[i]) for i in range(self.n)]); c = unit(np.einsum("nyx,yx->n", al, T)); M = self._back(np.einsum("n,nyx->yx", c.conj(), al) / self.n)
        return s - s[0]

    def _best(self, X, s):
        like = lambda s: abs(np.einsum("y,yx,x->", np.exp(1j * TAU * self.fy * s[0]), X, np.exp(1j * TAU * self.fx * s[1]))); best = like(s); s = np.array(s, float); step = 4.0
        while step > 0.01:
            new = [(like(s + step * np.array(d)), d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]; top = max(new)
            if top[0] > best: best = top[0]; s = s + step * np.array(top[1])
            else: step /= 2
        return s


IN = (slice(8, -8), slice(8, -8))                        # the starter's region
BOX = np.zeros((128, 128)); BOX[42:85, 80:112] = 1; BOX[42:85, 16:48] = -1; BOX /= BOX.clip(0).sum()
Y, X = np.mgrid[0:128, 0:128] / 127 - 0.5


def plane(d, ok):
    A = np.stack([np.ones(ok.sum()), Y[ok], X[ok]], 1); q = np.linalg.lstsq(A, d[ok], rcond=None)[0]; return q[0] + q[1] * Y + q[2] * X, q[1:]


def difference(a, b, ok=None, cut=IN):
    """Phase map a (or wave) minus wave b: angle, free overall phase removed. ok: pixels that count"""
    z = np.exp(1j * a) * unit(b).conj(); m = np.zeros(z.shape, bool); m[cut] = True; m = m if ok is None else m & ok
    d = np.angle(z * np.exp(-1j * np.angle(z[m].sum()))); return d - d[m].mean(), m


def slopes(d): return [np.angle(np.exp(1j * (np.roll(d, -1, i) - np.roll(d, 1, i)))) / 2 for i in (0, 1)]


def lowpass(z, cutoff):
    """Complex map (128, 128) without detail finer than `cutoff` cycles/px (cosine edge from 0.7 x cutoff); mirrored to 256 first, so the crop's edges do not wrap around"""
    m = np.block([[z, z[:, ::-1]], [z[::-1], z[::-1, ::-1]]]); f = np.hypot(np.fft.fftfreq(256)[:, None], np.fft.fftfreq(256)[None]); return np.fft.ifft2(np.fft.fft2(m) * cosine(f, 0.7 * cutoff, cutoff))[:128, :128]


def referee(phase, b1, b2, floor=0.0, cut=IN, coarse=None):
    """phase (128, 128) against two independent averages -> dict: unbiased squared error of phase, of phase without a tilt, of gradient; error of the scored value (two estimates); pixels used; tilt of the error (rad across the crop, rows / columns).
    floor: pixels where the averages are shorter than this do not count (too dark or stripes too weak for a phase). coarse: compare at this resolution (cycles/px) only"""
    if coarse: w = lowpass(np.exp(1j * phase), coarse); phase, b1, b2 = np.angle(w), lowpass(b1, coarse), lowpass(b2, coarse)     # all at the same coarser resolution
    ok = (np.abs(b1) + np.abs(b2)) / 2 > floor; (d1, m), (d2, _) = difference(phase, b1, ok, cut), difference(phase, b2, ok, cut); (p1, q1), (p2, q2) = plane(d1, m), plane(d2, m)
    inner = ndi.binary_erosion(m); g = sum(x * y for x, y in zip(slopes(d1), slopes(d2))); e = lambda a, b: float((a * b)[m].mean()); whole = (ok | (BOX == 0)).all()
    return dict(phase2=e(d1, d2), flat2=e(d1 - p1, d2 - p2), grad2=float(g[inner].mean()), value1=float((d1 * BOX).sum()) if whole else math.nan, value2=float((d2 * BOX).sum()) if whole else math.nan, used=float(m.sum() / m[cut].size), tilt_row=float(q1[0] + q2[0]) / 2, tilt_col=float(q1[1] + q2[1]) / 2), (d1 + d2) / 2, m


def compare(a, b, s=(0, 0), ok=None, cut=IN):
    """Two phase maps of the same place -> dict of rms differences: phase (free offset), phase without tilt, tilt (rad across the field), gradient, value. s: map b shows everything moved by s px against a; it is moved back"""
    if np.any(np.abs(s) > 1e-6): b = ndi.shift(b, [-v for v in s], order=5, mode="nearest")
    d, m = difference(a, np.exp(1j * b), ok, cut); p, q = plane(d, m); inner = ndi.binary_erosion(m); r = lambda z: float(np.sqrt((z[m]**2).mean()))
    return dict(phase=r(d), flat=r(d - p), tilt=float(np.hypot(*q)), grad=float(np.sqrt(sum(g**2 for g in slopes(d))[inner].mean())), value=float((d * BOX).sum())), d, m
