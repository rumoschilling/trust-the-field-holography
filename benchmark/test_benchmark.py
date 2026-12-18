"""Checks of the scoring, on a small set of its own (4 scenes at 128 px, made in a few seconds).

    python -m pytest -q benchmark/test_benchmark.py

A perfect method must score 0 and keep the whole small feature; zero phase, a wrong sign and a
shifted map must score badly; the order of the scenes must not matter.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "BENCHMARK_DATA" not in os.environ:                 # before benchmark.make_set is imported
    os.environ["BENCHMARK_DATA"] = str(Path(tempfile.gettempdir()) / "benchmark_test_set")
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

THIS = str(Path(__file__).resolve())
_truth = {}


def answer(objects, twin_too=True):
    """The true phase of the scene these images belong to (found by its first image)"""
    from benchmark.public import PublicSet
    if not _truth:
        ps = PublicSet(128)
        for i in range(ps.n):
            _truth[ps.images[i, 0].tobytes()] = ps.truth[i]
            _truth[ps.twins[i, 0].tobytes()] = ps.truth[i] + ps.feature[i]
    return _truth[objects[0].astype(np.float16).tobytes()]


def perfect(objects, references, info): return answer(objects) + 1.234          # the overall offset is free
def zero(objects, references, info): return np.zeros(objects.shape[1:])
def wrong_sign(objects, references, info): return -answer(objects)
def shifted(objects, references, info): return np.roll(answer(objects), 3, axis=1)


@pytest.fixture(scope="module")
def small_set():
    data = Path(os.environ["BENCHMARK_DATA"])
    if not (data / "images_128.npy").exists():
        subprocess.run([sys.executable, "-m", "benchmark.make_set", "--sizes", "128", "--per-cell", "1",
                        "--workers", "1"], check=True, cwd=HERE.parent, env=os.environ.copy())
    return data


def score_of(function, order=None):
    from benchmark import compare
    out = compare.run_method(f"{THIS}:{function}", [128], [4], workers=1, threads=1, order=order, quiet=True)
    return out[128, 4]


def test_perfect_scores_zero(small_set):
    r = score_of("perfect")
    assert np.all(r["phase2"] < 1e-8) and np.all(r["grad2"] < 1e-8)
    assert np.allclose(r["height"][np.isfinite(r["height"])], 1, atol=1e-3)


@pytest.mark.parametrize("function", ["zero", "wrong_sign", "shifted"])
def test_bad_methods_score_badly(small_set, function):
    r = score_of(function)
    has_specimen = np.array([np.ptp(answer_of(i)) > 0.5 for i in range(len(r["phase2"]))])
    floor = 0.05 if function == "shifted" else 0.1            # rad; a perfect method scores 0
    assert np.all(np.sqrt(r["phase2"][has_specimen]) > floor), np.sqrt(r["phase2"])
    assert np.all(r["grad2"][has_specimen] > 1e-4), r["grad2"]
    if function == "zero":
        assert np.allclose(r["height"][np.isfinite(r["height"])], 0, atol=1e-6)


def answer_of(i):
    from benchmark.public import PublicSet
    return PublicSet(128).truth[i]


def test_order_does_not_matter(small_set):
    a = score_of("example_method_reconstruct")
    b = score_of("example_method_reconstruct", order=[3, 1, 0, 2])
    for k in ("phase2", "grad2", "height"):
        assert np.array_equal(a[k], b[k], equal_nan=True)


def example_method_reconstruct(objects, references, info):
    from benchmark import example_method
    return example_method.reconstruct(objects, references, info)


def test_answer_may_be_phase_or_complex(small_set):
    from benchmark import score
    t = answer_of(0)
    a, b = score.as_wave(t, 128), score.as_wave(3.0 * np.exp(1j * t), 128)
    assert np.allclose(a, b, atol=1e-5)
    with pytest.raises(ValueError):
        score.as_wave(np.zeros((64, 64)), 128)
