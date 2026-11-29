import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
PROMPT = "pick up the cream cheese and place it in the basket"
pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def tools():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    sys.path.insert(0, str(ROOT / "results/pi05_probe"))
    import resid
    import serve_multi

    policy = serve_multi.Pi05Multi()
    return policy, resid.Resid(policy)


def make_obs(seed=0, prompt=PROMPT):
    rng = np.random.default_rng(seed)
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8).astype(np.float32),
        "prompt": prompt,
    }


def floats(x):
    import jax.numpy as jnp

    return np.asarray(jnp.asarray(x).astype(jnp.float32))


def gap(a, b):
    a, b = floats(a), floats(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def test_layer_loop_matches_the_prefix_pass(tools):
    policy, tool = tools
    inputs = policy.prepare(make_obs())
    normal = policy.cache(inputs)
    manual, _ = tool.states(tool.prefix([inputs]))
    assert np.array_equal(np.asarray(normal["mask"]), np.asarray(manual["mask"]))
    assert int(normal["len"][0]) == int(manual["len"][0])
    assert gap(normal["k"], manual["k"]) < 0.02
    assert gap(normal["v"], manual["v"]) < 0.02


def test_taps_have_the_residual_shape(tools):
    policy, tool = tools
    prefix = tool.prefix([policy.prepare(make_obs())])
    _, states = tool.states(prefix, taps=(5, 11), stop=11)
    assert set(states) == {5, 11}
    assert states[5].shape == (1, prefix[0].shape[1], tool.width)


def test_steering_changes_only_later_layers(tools):
    policy, tool = tools
    prefix = tool.prefix([policy.prepare(make_obs())])
    plain, _ = tool.states(prefix)
    delta = np.random.default_rng(1).normal(size=(1, prefix[0].shape[1], tool.width)).astype(np.float32) * 20
    steered, _ = tool.states(prefix, delta=delta, layer=5)
    still, _ = tool.states(prefix, delta=np.zeros_like(delta), layer=5)
    assert np.array_equal(floats(plain["k"])[:6], floats(steered["k"])[:6])
    assert gap(plain["k"][6:], steered["k"][6:]) > 0.05
    assert np.array_equal(floats(plain["k"]), floats(still["k"]))
    assert np.array_equal(floats(plain["v"]), floats(still["v"]))


def test_a_different_prompt_changes_the_image_tokens_after_layer_five(tools):
    policy, tool = tools
    obs = make_obs()
    first = tool.prefix([policy.prepare(obs)])
    second = tool.prefix([policy.prepare({**obs, "prompt": "pick up the milk and place it in the basket"})])
    _, a = tool.states(first, taps=(5,), stop=5)
    _, b = tool.states(second, taps=(5,), stop=5)
    assert gap(a[5][:, :256], b[5][:, :256]) > 1e-3
