"""Checks of the shared per-step sampler on pi0.5 (run on a GPU box in the openpi-cf venv).

  1. method=none reproduces openpi's own sample_actions for the same noise
  2. per-step CFG at w=1 reproduces the baseline                       (proposal, Sec. 4)
  3. with a single Euler step, per-step CFG equals CAG's end-of-sampling mix   (proposal, Sec. 4)
  4. CAG at w=1 reproduces the baseline; CFG++ at lambda=0 equals the unconditional sampler
  5. early-only with k=10 equals constant; table schedule of all-w equals constant
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from openpi.models import model as _model

from cfgvla.spec import parse
from pi05_cf.guided import static_part
from pi05_cf.serve import Pi05

ATOL = 2e-2  # bf16 model; batch-1 vs batch-2 kernels differ in the last bits


@pytest.fixture(scope="module")
def pi():
    return Pi05()


@pytest.fixture(scope="module")
def obs():
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8).astype(np.float32),
        "prompt": "pick up the cream cheese and place it in the basket",
        "suite": "libero_cf_object",
        "task_id": 0,
    }


def sample(pi, obs, text, seed=3):
    spec = parse(text)
    key = jax.random.key(seed)
    noise_key, rng = jax.random.split(key)
    noise = jax.random.normal(noise_key, (1, pi.model.action_horizon, pi.model.action_dim))
    cond = pi.inputs(obs)
    neg = pi.negative_inputs(obs, spec, cond) if spec.needs_negative else cond
    ws = jnp.asarray(spec.weights() if spec.method != "cag" else (spec.w,) * spec.num_steps, dtype=jnp.float32)
    x = pi.sample(rng, _model.Observation.from_dict(cond), _model.Observation.from_dict(neg), noise, ws,
                  spec=static_part(spec))
    return np.asarray(x[0, :, :7], dtype=np.float32), noise


def test_none_matches_openpi(pi, obs):
    ours, noise = sample(pi, obs, "method=none")
    ref = pi.policy._sample_actions(jax.random.key(0), _model.Observation.from_dict(pi.inputs(obs)), noise=noise)
    np.testing.assert_allclose(ours, np.asarray(ref[0, :, :7]), atol=ATOL)


@pytest.mark.parametrize("neg", ["mask", "train", "empty"])
def test_cfg_w1_is_baseline(pi, obs, neg):
    base, _ = sample(pi, obs, "method=none")
    guided, _ = sample(pi, obs, f"method=cfg,neg={neg},w=1")
    np.testing.assert_allclose(guided, base, atol=ATOL)


@pytest.mark.parametrize("w", [1.5, 3.0])
def test_one_step_cfg_is_cag(pi, obs, w):
    cfg, _ = sample(pi, obs, f"method=cfg,neg=mask,w={w},num_steps=1")
    cag, _ = sample(pi, obs, f"method=cag,neg=mask,w={w},num_steps=1")
    np.testing.assert_allclose(cfg, cag, atol=ATOL)


def test_cag_w1_is_baseline(pi, obs):
    base, _ = sample(pi, obs, "method=none")
    cag, _ = sample(pi, obs, "method=cag,neg=mask,w=1")
    np.testing.assert_allclose(cag, base, atol=ATOL)


def test_cfgpp_lambda0_is_unconditional(pi, obs):
    uncond, _ = sample(pi, obs, "method=cfg,neg=train,w=0")
    pp, _ = sample(pi, obs, "method=cfgpp,neg=train,w=0")
    np.testing.assert_allclose(pp, uncond, atol=ATOL)


def test_schedules_reduce_to_constant(pi, obs):
    const, _ = sample(pi, obs, "method=cfg,neg=train,w=2")
    early, _ = sample(pi, obs, "method=cfg,neg=train,w=2,sched=early,k=10")
    table, _ = sample(pi, obs, "method=cfg,neg=train,sched=table,table=" + ":".join(["2"] * 10))
    np.testing.assert_allclose(early, const, atol=1e-5)
    np.testing.assert_allclose(table, const, atol=1e-5)


def test_guidance_changes_actions(pi, obs):
    base, _ = sample(pi, obs, "method=none")
    for text in ["method=cfg,neg=train,w=3", "method=cfgpp,neg=train,w=1", "method=acfg,neg=cond,w=3",
                 "method=rcfgpp,neg=train,w=3"]:
        x, _ = sample(pi, obs, text)
        assert np.isfinite(x).all()
        assert np.abs(x - base).max() > 1e-3, text
