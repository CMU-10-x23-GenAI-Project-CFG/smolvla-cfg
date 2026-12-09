import json
import pathlib
import sys
import types

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
STUCK_KEY = "libero_cf_object/02-pick_up_the_butter_and_place_it_in_the_basket"
SAME_KEY = "libero_cf_object/04-pick_up_the_salad_dressing_and_place_it_in_the_basket"


@pytest.fixture(scope="module")
def steer():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_steer

    return serve_steer


@pytest.fixture(scope="module")
def policy(steer):
    return steer.Pi05Steer()


def make_obs(key, grip=0.0387, seed=0, episode=0):
    rng = np.random.default_rng(seed)
    state = rng.normal(size=8).astype(np.float32) * 0.01
    state[6:] = [grip, -grip]
    return {"observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
            "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
            "observation/state": state, "prompt": V2["tasks"][key]["prompt"], "task_key": key, "episode": episode,
            "t": 10, "instructed": ""}


def floats(x):
    import jax.numpy as jnp

    return np.asarray(jnp.asarray(x).astype(jnp.float32))


def test_grammar(steer):
    assert steer.parse("s.neg.L11") == steer.Spec("neg", 11, None, False, None)
    assert steer.parse("s.gen.L8.k1.gate") == steer.Spec("gen", 8, "k1", True, None)
    assert steer.parse("s.neg.L11.hyb150").hybrid == 1.5
    for bad in ("s.neg", "s.foo.L11", "s.neg.L18", "s.neg.L11.k3", "neg.L11", "s.neg.11"):
        with pytest.raises(ValueError):
            steer.parse(bad)


def test_occupant_of_the_trained_spot(steer):
    stub = types.SimpleNamespace(target_name=lambda obs: V2["tasks"][obs["task_key"]]["instructed"])
    assert steer.Pi05Steer.occupant(stub, {"task_key": STUCK_KEY}) == "alphabet soup"
    assert steer.Pi05Steer.occupant(stub, {"task_key": SAME_KEY}) == V2["tasks"][SAME_KEY]["scene_target"]


def test_heading_names_the_object_in_the_plan_direction(steer):
    positions = V2["tasks"][STUCK_KEY]["positions"]
    eef = np.array([0.31, 0.37])
    obs = {"task_key": STUCK_KEY, "observation/state": np.concatenate([eef, np.zeros(6)])}
    for name, xy in positions.items():
        plans = np.tile((np.array(xy) - eef) * 0.1, (4, 1))
        assert steer.Pi05Steer.heading(None, obs, plans) == name


@pytest.mark.model
def test_double_negative_equals_single_when_the_occupant_is_the_scene_target(policy, steer):
    obs = make_obs(SAME_KEY)
    _, one, _ = policy.plan(obs, steer.parse("s.neg.L11"), 1.0, {})
    _, two, _ = policy.plan(obs, steer.parse("s.neg2.L11"), 1.0, {})
    assert np.array_equal(floats(one[0]["k"]), floats(two[0]["k"]))


@pytest.mark.model
def test_double_negative_differs_when_a_third_object_holds_the_spot(policy, steer):
    obs = make_obs(STUCK_KEY)
    _, one, _ = policy.plan(obs, steer.parse("s.neg.L11"), 1.0, {})
    _, two, _ = policy.plan(obs, steer.parse("s.neg2.L11"), 1.0, {})
    assert not np.array_equal(floats(one[0]["k"]), floats(two[0]["k"]))
    assert np.array_equal(floats(one[0]["k"])[:12], floats(two[0]["k"])[:12])


@pytest.mark.model
def test_identity_filter_changes_nothing(policy, steer):
    import jax.numpy as jnp

    obs = make_obs(STUCK_KEY)
    saved = dict(policy.filters)
    policy.filters["k1"] = jnp.eye(policy.tool.width, dtype=jnp.float32)
    try:
        _, plain, _ = policy.plan(obs, steer.parse("s.neg.L11"), 1.0, {})
        _, kept, _ = policy.plan(obs, steer.parse("s.neg.L11.k1"), 1.0, {})
    finally:
        policy.filters = saved
    a, b = floats(plain[0]["k"]), floats(kept[0]["k"])
    assert np.linalg.norm(a - b) / np.linalg.norm(a) < 0.01


@pytest.mark.model
def test_closed_gate_is_the_baseline(policy):
    import jax

    obs = make_obs(STUCK_KEY, grip=0.01, episode=3)
    policy.rng = jax.random.key(7)
    gated = policy.infer(obs, "s.neg.L11.gate", 1.0)["actions"]
    policy.rng = jax.random.key(7)
    plain = policy.infer(obs, "none", 1.0)["actions"]
    assert np.array_equal(np.asarray(gated), np.asarray(plain))


@pytest.mark.model
def test_hybrid_uses_two_branches_and_weights_that_sum_to_one(policy, steer):
    obs = make_obs(STUCK_KEY)
    _, caches, coef = policy.plan(obs, steer.parse("s.neg.L11.hyb150"), 1.0, {})
    assert len(caches) == 2 and np.allclose(np.asarray(coef).sum(1), 1.0) and np.allclose(np.asarray(coef)[:, 0], 1.5)


@pytest.mark.model
def test_self_selected_negative_is_latched_per_episode(policy, steer):
    obs = make_obs(STUCK_KEY, episode=5)
    memo = {}
    policy.plan(obs, steer.parse("s.self.L11"), 1.0, memo)
    assert memo["habit"] in V2["tasks"][STUCK_KEY]["positions"]
    first = memo["habit"]
    policy.plan(make_obs(STUCK_KEY, seed=1, episode=5), steer.parse("s.self.L11"), 1.0, memo)
    assert memo["habit"] == first
