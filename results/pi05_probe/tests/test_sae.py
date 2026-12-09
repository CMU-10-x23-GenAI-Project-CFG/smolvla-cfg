import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="module")
def sae():
    pytest.importorskip("jax")
    pytest.importorskip("optax")
    import sae

    return sae


def test_generality_statistics_on_a_hand_made_feature(sae):
    acts = np.zeros((20, 3), dtype=np.float32)
    episode = np.repeat([0, 1], 10)
    acts[[1, 2, 5], 0] = [0.5, 0.05, 0.4]
    acts[10:20, 1] = 0.3
    stats = sae.generality(acts, episode)
    assert stats["coverage"].tolist() == [0.5, 0.5, 0.0]
    assert stats["onsets"][0] == 2 and stats["onsets"][1] == 1
    assert stats["magnitude"][0] == pytest.approx(0.5) and stats["magnitude"][1] == pytest.approx(0.3)
    assert stats["run"][0] == pytest.approx(1.5 / 10) and stats["run"][1] == pytest.approx(1.0)
    assert not stats["alive"][2]


def test_published_classifier_example(sae):
    logit = sae.COEF["bias"] + 1.80 * 0.732 + 1.89 * 1.0 + 0.52 * 0.037 - 0.36 * 0.127
    assert 1 / (1 + np.exp(-logit)) < 0.5


def test_top_only_keeps_k_values(sae):
    import jax.numpy as jnp

    values = jnp.asarray(np.random.default_rng(0).normal(size=(4, 32)).astype(np.float32))
    kept = np.asarray(sae.top_only(values, 5))
    assert ((kept > 0).sum(1) <= 5).all()
    assert np.allclose(kept.max(1), np.asarray(values).max(1))


def test_training_recovers_a_planted_dictionary(sae):
    rng = np.random.default_rng(0)
    width, features, k = 64, 64, 4
    dictionary = rng.normal(size=(features, width))
    dictionary /= np.linalg.norm(dictionary, axis=1, keepdims=True)
    codes = np.zeros((20000, features), dtype=np.float32)
    for row in codes:
        row[rng.choice(features, k, replace=False)] = rng.uniform(1, 2, k)
    x = (codes @ dictionary).astype(np.float32)
    params, history = sae.train(x, features=features, k=k, k_aux=16, epochs=150, batch=1000, lr=3e-3, log=lambda *a, **b: None)
    assert history[-1, 1] < 0.25
    assert np.allclose(np.linalg.norm(params["dec"], axis=0), 1.0, atol=1e-4)
    acts = sae.activations(params, x[:1000], k)
    assert ((acts > 0).sum(1) <= k).all()
