import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
STEPS = 10
DT = -1.0 / STEPS
TIMES = [1.0 + i * DT for i in range(STEPS)]


@pytest.fixture(scope="module")
def cfgpp():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_cfgpp

    return serve_cfgpp


@pytest.fixture()
def state():
    rng = np.random.default_rng(0)
    return (rng.normal(size=(1, 10, 32)) for _ in range(3))


@pytest.mark.parametrize("time", TIMES)
@pytest.mark.parametrize("lam", [0.0, 0.4, 1.0])
def test_step_is_euler_with_effective_scale(cfgpp, state, time, lam):
    x, v_c, v_n = state
    w = cfgpp.effective_scale(lam, time, DT)
    euler = x + DT * (v_n + w * (v_c - v_n))
    assert np.allclose(cfgpp.cfgpp_step(x, time, DT, v_c, v_n, lam), euler, atol=1e-12)


@pytest.mark.parametrize("time", TIMES)
def test_lambda_zero_is_null_branch_euler(cfgpp, state, time):
    x, v_c, v_n = state
    assert np.allclose(cfgpp.cfgpp_step(x, time, DT, v_c, v_n, 0.0), x + DT * v_n, atol=1e-12)


@pytest.mark.parametrize("time", TIMES)
def test_equal_branches_ignore_lambda(cfgpp, state, time):
    x, v, _ = state
    assert np.allclose(cfgpp.cfgpp_step(x, time, DT, v, v, 0.7), x + DT * v, atol=1e-12)


def test_guided_velocity_noise_gives_plain_cfg(cfgpp, state):
    x, v_c, v_n = state
    time, lam = 0.6, 0.5
    v_g = v_n + lam * (v_c - v_n)
    a_lam = x - time * v_g
    eps_g = x + (1.0 - time) * v_g
    assert np.allclose((time + DT) * eps_g + (1.0 - time - DT) * a_lam, x + DT * v_g, atol=1e-12)


def test_last_step_returns_denoised_estimate(cfgpp, state):
    x, v_c, v_n = state
    time, lam = TIMES[-1], 0.8
    a_lam = x - time * (v_n + lam * (v_c - v_n))
    assert np.allclose(cfgpp.cfgpp_step(x, time, DT, v_c, v_n, lam), a_lam, atol=1e-12)


def test_effective_scale_profile(cfgpp):
    w = [cfgpp.effective_scale(1.0, t, DT) for t in TIMES]
    assert np.allclose(w, [1.0, 1.8, 2.4, 2.8, 3.0, 3.0, 2.8, 2.4, 1.8, 1.0])
    assert np.isclose(np.mean(w), 2.2)


@pytest.fixture(scope="module")
def policy(cfgpp):
    return cfgpp.Pi05Cfgpp()


@pytest.fixture(scope="module")
def obs():
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8).astype(np.float32),
        "prompt": "pick up the cream cheese and place it in the basket",
    }


def run(policy, null, scale, obs):
    import jax

    policy.rng = jax.random.key(7)
    return np.asarray(policy.infer(obs, null, scale)["actions"])


@pytest.mark.model
def test_lambda_zero_matches_per_step_w0(policy, obs):
    a = run(policy, "negative-cfgpp", 0.0, obs)
    b = run(policy, "negative-step", 0.0, obs)
    c = run(policy, "negative-step", 1.0, obs)
    assert np.abs(a - b).max() < np.abs(b - c).max() / 10


@pytest.mark.model
def test_lambda_moves_actions(policy, obs):
    a = run(policy, "negative-cfgpp", 0.0, obs)
    b = run(policy, "negative-cfgpp", 1.0, obs)
    assert np.abs(a - b).max() > 1e-3


@pytest.mark.model
def test_other_nulls_fall_through(policy, obs):
    import jax
    from serve_step import Pi05Step

    a = run(policy, "negative-step", 2.0, obs)
    policy.rng = jax.random.key(7)
    b = np.asarray(Pi05Step.infer(policy, obs, "negative-step", 2.0)["actions"])
    assert np.array_equal(a, b)
