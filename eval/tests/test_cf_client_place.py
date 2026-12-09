import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "third_party" / "libero-cf" / "eval"))

import cf_client  # noqa: E402
import cf_client_place  # noqa: E402
import main_cf  # noqa: E402
from libero.libero import benchmark  # noqa: E402

TASK = 7


@pytest.fixture(scope="module")
def scene():
    suite = benchmark.get_benchmark_dict()["libero_cf_object"]()
    env, _ = main_cf._get_libero_env(suite.get_task(TASK), main_cf.LIBERO_ENV_RESOLUTION, 7)
    yield env, suite.get_task_init_states(TASK)
    env.close()


def settle(env, state, moves, swaps):
    env.reset()
    env.set_init_state(state)
    names = cf_client.movable(env)
    before = {name: cf_client_place.where(env, name) for name in names}
    cf_client_place.apply(env, moves, swaps)
    for _ in range(10):
        env.step(main_cf.LIBERO_DUMMY_ACTION)
    return before, {name: cf_client_place.where(env, name) for name in names}


def test_arguments_are_split_from_the_client_arguments():
    moves, swaps, rest = cf_client_place.parse(["--task-id", "7", "--place", "cream_cheese_1:0.1,-0.2", "--swap", "milk:butter"])
    assert moves == {"cream_cheese_1": [0.1, -0.2]}
    assert swaps == [("milk_1", "butter_1")]
    assert rest == ["--task-id", "7"]


def test_place_moves_only_the_named_object(scene):
    env, states = scene
    before, after = settle(env, states[0], {"cream_cheese_1": [-0.02, 0.03]}, [])
    assert np.linalg.norm(after["cream_cheese_1"] - np.array([-0.02, 0.03])) < 0.015
    for name in before:
        if name != "cream_cheese_1":
            assert np.linalg.norm(after[name] - before[name]) < 0.01, name


def test_swap_exchanges_two_objects(scene):
    env, states = scene
    before, after = settle(env, states[0], {}, [("tomato_sauce_1", "orange_juice_1")])
    assert np.linalg.norm(after["tomato_sauce_1"] - before["orange_juice_1"]) < 0.015
    assert np.linalg.norm(after["orange_juice_1"] - before["tomato_sauce_1"]) < 0.015
    for name in before:
        if name not in ("tomato_sauce_1", "orange_juice_1"):
            assert np.linalg.norm(after[name] - before[name]) < 0.01, name


def test_nothing_to_place_leaves_the_state_bit_identical(scene):
    env, states = scene
    env.reset()
    env.set_init_state(states[1])
    plain = np.array(env.get_sim_state())
    env.reset()
    env.set_init_state(states[1])
    cf_client_place.apply(env, {}, [])
    assert np.array_equal(plain, np.array(env.get_sim_state()))


def test_the_wrapped_environment_places_on_every_reset(scene, monkeypatch):
    env, states = scene
    monkeypatch.setattr(main_cf, "_get_libero_env", lambda *args, **kwargs: (env, "prompt"))
    original = env.set_init_state
    wrapped, _ = cf_client_place.placing({"cream_cheese_1": [-0.02, 0.03]}, [])()
    try:
        for state in states[:2]:
            wrapped.reset()
            wrapped.set_init_state(state)
            assert np.linalg.norm(cf_client_place.where(wrapped, "cream_cheese_1") - np.array([-0.02, 0.03])) < 1e-6
    finally:
        env.set_init_state = original
