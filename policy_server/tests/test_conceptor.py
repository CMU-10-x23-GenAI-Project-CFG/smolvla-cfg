import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "results/pi05_probe"))

import conceptor  # noqa: E402


def moment(rng, basis, weights, n=4000):
    x = (rng.normal(size=(n, len(weights))) * weights) @ basis[: len(weights)]
    return x.T @ x


def test_eigenvalues_lie_between_zero_and_one():
    rng = np.random.default_rng(0)
    c = conceptor.conceptor(moment(rng, np.eye(8), np.arange(1, 9)), 1.0)
    values = np.linalg.eigvalsh(c)
    assert values.min() > 0 and values.max() < 1


def test_a_wider_aperture_keeps_more():
    rng = np.random.default_rng(0)
    r = moment(rng, np.eye(8), np.arange(1, 9))
    assert conceptor.quota(conceptor.conceptor(r, 4.0)) > conceptor.quota(conceptor.conceptor(r, 0.5))


def test_boolean_rules():
    rng = np.random.default_rng(1)
    a = conceptor.conceptor(moment(rng, np.eye(6), np.arange(1, 7)), 1.0)
    b = conceptor.conceptor(moment(rng, np.linalg.qr(rng.normal(size=(6, 6)))[0], np.arange(1, 7)), 1.0)
    assert np.allclose(conceptor.negate(conceptor.negate(a)), a)
    assert np.allclose(conceptor.both(a, b), conceptor.both(b, a), atol=1e-8)
    assert np.allclose(conceptor.both(a, np.eye(6)), a, atol=1e-6)
    assert np.linalg.eigvalsh(conceptor.both(a, b)).max() <= np.linalg.eigvalsh(a).max() + 1e-9


def test_success_and_not_failure_keeps_the_success_only_direction():
    rng = np.random.default_rng(2)
    basis = np.eye(5)
    good = moment(rng, basis[[0, 1]], np.array([1.0, 1.0]))
    bad = moment(rng, basis[[1, 2]], np.array([1.0, 1.0]))
    steer = conceptor.both(conceptor.conceptor(good + 1e-6 * np.eye(5), 4.0), conceptor.negate(conceptor.conceptor(bad + 1e-6 * np.eye(5), 4.0)))
    only_good, shared, only_bad = np.outer(basis[0], basis[0]), np.outer(basis[1], basis[1]), np.outer(basis[2], basis[2])
    assert conceptor.kept(steer, only_good) > 0.5
    assert conceptor.kept(steer, shared) < 0.2
    assert conceptor.kept(steer, only_bad) < 0.01


def test_overlap_of_a_conceptor_with_itself_is_one():
    rng = np.random.default_rng(3)
    a = conceptor.conceptor(moment(rng, np.eye(6), np.arange(1, 7)), 1.0)
    assert abs(conceptor.overlap(a, a) - 1.0) < 1e-9
