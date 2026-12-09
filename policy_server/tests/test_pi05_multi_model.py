import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
V2 = json.loads((ROOT / "policy_server/pi05_cf/controls_v2.json").read_text())
PROMPT = "pick up the cream cheese and place it in the basket"
CF_KEY = "libero_cf_object/01-pick_up_the_cream_cheese_and_place_it_in_the_basket"
SPATIAL_KEY = "libero_cf_spatial/14-pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate"
pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def multi():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_multi

    return serve_multi


@pytest.fixture(scope="module")
def policy(multi):
    return multi.Pi05Multi()


def make_obs(grip=0.0387, seed=0, prompt=PROMPT):
    rng = np.random.default_rng(seed)
    state = rng.normal(size=8).astype(np.float32)
    state[6:] = [grip, -grip]
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": state,
        "prompt": prompt,
    }


@pytest.fixture(scope="module")
def obs():
    return make_obs()


def run(policy, obs, null, scale, cls=None):
    import jax

    policy.rng = jax.random.key(7)
    fn = policy.infer if cls is None else (lambda *a: cls.infer(policy, *a))
    return np.asarray(fn(obs, null, scale)["actions"])


@pytest.fixture(scope="module")
def floor(policy, obs):
    return np.abs(run(policy, obs, "none", 1.0) - run(policy, obs, "generic-step", 1.0)).max()


def decode(inputs):
    from openpi.models.tokenizer import PaligemmaTokenizer

    tokens = np.asarray(inputs["tokenized_prompt"])[np.asarray(inputs["tokenized_prompt_mask"]).astype(bool)]
    return PaligemmaTokenizer(200)._tokenizer.decode([int(t) for t in tokens]).strip()


def test_baseline_is_bit_exact(policy, obs):
    from serve_base import Pi05

    assert np.array_equal(run(policy, obs, "none", 1.0), run(policy, obs, "none", 1.0, Pi05))


@pytest.mark.parametrize("null,scale", [("mask", 1.5), ("negative", 2.0), ("negative-step", 2.0),
                                        ("negative-step4", 3.0), ("absent", 2.0), ("negative-cfgpp", 1.0),
                                        ("paraphrase", 2.0)])
def test_old_configs_are_bit_exact(policy, obs, null, scale):
    from serve_all import Pi05All

    assert np.array_equal(run(policy, obs, null, scale), run(policy, obs, null, scale, Pi05All))


def test_gate_open_is_per_step_and_closed_is_baseline(policy, multi):
    opened, closed = make_obs(0.0387), make_obs(0.02)
    policy.episodes.clear()
    assert np.array_equal(run(policy, opened, "negative-gate", 3.0), run(policy, opened, "negative-step", 3.0))
    policy.episodes.clear()
    assert np.array_equal(run(policy, closed, "negative-gate", 3.0), run(policy, closed, "none", 1.0))
    assert np.array_equal(run(policy, opened, "negative-gate", 3.0), run(policy, opened, "none", 1.0))
    assert not np.array_equal(run(policy, opened, "negative-step", 3.0), run(policy, opened, "none", 1.0))


def test_combo_matches_the_per_step_sampler(policy, multi, obs):
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model

    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(1), (1, model.action_horizon, model.action_dim))
    rng = jax.random.key(2)
    inputs = policy.prepare(obs)
    null = policy.null_inputs(obs, inputs, "negative")
    pair = jax.tree.map(lambda c, n: jnp.stack([jnp.asarray(c), jnp.asarray(n)]), inputs, null)

    def guided(scale, guided_steps, num_steps):
        return np.asarray(policy.guided(rng, _model.Observation.from_dict(dict(pair)), noise, jnp.float32(scale),
                                        jnp.int32(guided_steps), num_steps=num_steps))[0]

    def combo(coef):
        return np.asarray(policy.combo(rng, policy.batch([inputs, null]), noise, jnp.asarray(coef)))[0]

    cond_only = combo(np.array([[1.0, 0.0]], dtype=np.float32))
    null_only = combo(np.array([[0.0, 1.0]], dtype=np.float32))
    for scale in (1.0, 2.0, 3.0):
        mixed = scale * cond_only + (1.0 - scale) * null_only
        assert np.abs(combo(multi.cfg_coef(scale, steps=1)) - mixed).max() < 1e-4, scale
    single = np.asarray(policy.combo(rng, policy.batch([inputs]), noise, jnp.ones((1, 1), dtype=jnp.float32)))[0]
    floor = np.abs(single - cond_only).max()
    for scale in (1.0, 2.0, 3.0):
        gap = np.abs(combo(multi.cfg_coef(scale, steps=1)) - guided(scale, 1, 1)).max()
        assert gap <= scale * 4 * floor + 1e-4, f"one step, w={scale}: combo vs guided {gap:.2e}, floor {floor:.2e}"
    effect = np.abs(guided(2.0, 10, 10) - guided(1.0, 10, 10)).max()
    for coef, reference in ((multi.cfg_coef(2.0), guided(2.0, 10, 10)), (multi.cfg_coef(3.0, guided=4), guided(3.0, 4, 10))):
        gap = np.abs(combo(coef) - reference).max()
        assert gap < 0.5 * effect, f"ten steps: combo vs guided {gap:.2e}, guidance effect {effect:.2e}"


def test_combo_step_count_follows_the_coef(policy, multi, obs):
    import jax
    import jax.numpy as jnp

    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(1), (1, model.action_horizon, model.action_dim))
    inputs = policy.prepare(obs)
    twenty = np.asarray(policy.combo(jax.random.key(2), policy.batch([inputs]), noise,
                                     jnp.ones((20, 1), dtype=jnp.float32)))
    reference = np.asarray(policy.policy._sample_actions(jax.random.key(2), policy.batch([inputs]), noise=noise,
                                                         num_steps=20))
    ten = np.asarray(policy.policy._sample_actions(jax.random.key(2), policy.batch([inputs]), noise=noise))
    assert np.abs(twenty - reference).max() < 0.1 * np.abs(reference - ten).max()


def test_baseline20_uses_twenty_steps(policy, obs):
    import jax

    twenty = run(policy, obs, "baseline20", 1.0)
    policy.rng = jax.random.key(7)
    noise, rng = policy.draw()
    inputs = policy.prepare(obs)
    manual = policy.policy._sample_actions(rng, policy.batch([inputs]), noise=noise, num_steps=20)
    assert np.array_equal(twenty, np.asarray(policy.output(inputs, manual[0])["actions"]))
    assert not np.array_equal(twenty, run(policy, obs, "none", 1.0))


def test_did_with_the_same_scene_is_the_conditional_sample(policy, obs, floor):
    same = {**obs, "observation/empty_image": obs["observation/image"],
            "observation/empty_wrist_image": obs["observation/wrist_image"]}
    gap = np.abs(run(policy, same, "did-step", 2.0) - run(policy, obs, "generic-step", 1.0)).max()
    assert gap <= 4 * floor, f"DiD with o_empty = o vs per-step w=1 {gap:.2e}, floor {floor:.2e}"
    empty = make_obs(seed=5)
    moved = {**obs, "observation/empty_image": empty["observation/image"],
             "observation/empty_wrist_image": empty["observation/wrist_image"]}
    assert np.abs(run(policy, moved, "did-step", 2.0) - run(policy, obs, "none", 1.0)).max() > 10 * floor


def test_objev_with_the_same_scene_is_the_conditional_sample(policy, obs, floor):
    same = {**obs, "observation/empty_image": obs["observation/image"],
            "observation/empty_wrist_image": obs["observation/wrist_image"]}
    assert np.abs(run(policy, same, "objev-step", 2.0) - run(policy, obs, "none", 1.0)).max() <= 2 * floor


def test_actions_do_not_depend_on_the_state(policy, obs):
    other = {**obs, "observation/state": np.asarray(obs["observation/state"]) + 0.3}
    for null, scale in (("none", 1.0), ("negative-step", 2.0), ("mask", 2.0)):
        assert np.array_equal(run(policy, obs, null, scale), run(policy, other, null, scale))
    inputs, shifted = policy.prepare(obs), policy.prepare(other)
    assert np.array_equal(inputs["tokenized_prompt"], shifted["tokenized_prompt"])
    assert decode(inputs) == PROMPT


@pytest.mark.parametrize("null", ["absentsame1", "absentsame2", "absentother1", "absentother2", "oov"])
def test_prompt_nulls_decode_to_the_table_text(policy, obs, null):
    inputs = policy.prepare(obs)
    assert decode(policy.null_inputs(obs, inputs, null)) == V2["prompts"][null][PROMPT]
    assert decode(policy.null_inputs({**obs, "task_key": CF_KEY}, inputs, null)) == V2["prompts"][null][PROMPT]


def test_task_key_selects_the_scene_negative(policy, obs):
    matrix = {**obs, "prompt": "pick up the salad dressing and place it in the basket", "task_key": CF_KEY}
    inputs = policy.prepare(matrix)
    assert decode(inputs) == matrix["prompt"]
    assert decode(policy.null_inputs(matrix, inputs, "negative")) == "pick up the alphabet soup and place it in the basket"
    spatial = {**obs, "prompt": V2["tasks"][SPATIAL_KEY]["prompt"], "task_key": SPATIAL_KEY}
    expected = "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate"
    assert decode(policy.null_inputs(spatial, policy.prepare(spatial), "negative")) == expected
    assert decode(policy.null_inputs(obs, policy.prepare(obs), "negative")) == V2["tasks"][CF_KEY]["nulls"]["negative"]


@pytest.mark.parametrize("null", ["negation", "swapsame1", "swapother2"])
def test_prompt_only_configs_replace_the_conditional_prompt(policy, null, monkeypatch):
    prompt = PROMPT if null == "negation" else "pick up the alphabet soup and place it in the basket"
    obs = make_obs(prompt=prompt)
    seen = []
    original = policy.sample

    def record(inputs, noise, rng):
        seen.append(decode(inputs))
        return original(inputs, noise, rng)

    monkeypatch.setattr(policy, "sample", record)
    swapped = run(policy, obs, null, 1.0)
    assert seen == [V2["prompts"][null][prompt]]
    monkeypatch.undo()
    assert np.array_equal(swapped, run(policy, {**obs, "prompt": V2["prompts"][null][prompt]}, "none", 1.0))
    assert not np.array_equal(swapped, run(policy, obs, "none", 1.0))


def test_extra_client_keys_do_not_change_the_baseline(policy, obs):
    keyed = {**obs, "task_key": CF_KEY, "episode": 3, "t": 15, "instructed": "cream cheese"}
    assert np.array_equal(run(policy, keyed, "none", 1.0), run(policy, obs, "none", 1.0))
    assert np.array_equal(run(policy, keyed, "negative-step", 2.0), run(policy, obs, "negative-step", 2.0))


def test_opg_gamma_zero_is_the_baseline(policy, obs, floor):
    assert np.abs(run(policy, obs, "opgmask", 0.0) - run(policy, obs, "none", 1.0)).max() <= 2 * floor
    assert np.abs(run(policy, obs, "opgmask", 2.0) - run(policy, obs, "none", 1.0)).max() > 10 * floor


def test_selfneg_is_a_no_op_when_the_habit_is_the_instruction(policy, obs, monkeypatch):
    calls = []
    monkeypatch.setattr(policy, "habit", lambda o: calls.append(1) or str(o["prompt"]))
    policy.episodes.clear()
    keyed = {**obs, "task_key": CF_KEY, "episode": 0}
    assert np.array_equal(run(policy, keyed, "selfneg-step", 2.0), run(policy, obs, "none", 1.0))
    run(policy, keyed, "selfneg-step", 2.0)
    assert len(calls) == 1
    run(policy, {**keyed, "episode": 1}, "selfneg-step", 2.0)
    assert len(calls) == 2


def test_selfneg_guides_with_the_habit(policy, obs, monkeypatch):
    negative = V2["tasks"][CF_KEY]["nulls"]["negative"]
    monkeypatch.setattr(policy, "habit", lambda o: negative)
    policy.episodes.clear()
    keyed = {**obs, "task_key": CF_KEY, "episode": 0}
    assert np.array_equal(run(policy, keyed, "selfneg-step", 2.0), run(policy, obs, "negative-step", 2.0))


def test_habit_picks_a_training_instruction_without_using_the_rng(policy, obs):
    import jax

    policy.rng = jax.random.key(7)
    before = jax.random.key_data(policy.rng)
    habit = policy.habit({**obs, "task_key": CF_KEY})
    assert habit in V2["candidates"]["libero_object"]
    assert np.array_equal(jax.random.key_data(policy.rng), before)
    assert policy.habit({**obs, "task_key": CF_KEY}) == habit


def test_spotmean_at_scale_one_is_the_baseline(policy, obs, floor):
    assert np.abs(run(policy, obs, "spotmean-step", 1.0) - run(policy, obs, "none", 1.0)).max() <= 6 * floor
    assert np.abs(run(policy, obs, "spotmean-step", 2.0) - run(policy, obs, "none", 1.0)).max() > 2 * floor
    assert len(policy.mates(obs)) == 5 and PROMPT not in policy.mates(obs)


def test_spotcentroid_and_patch_masks_run(policy, obs, floor):
    base = run(policy, obs, "none", 1.0)
    assert np.abs(run(policy, obs, "spotcentroid-step", 2.0) - base).max() > floor
    assert np.isfinite(run(policy, obs, "bindmask-step", 2.0)).all()
    patches = np.zeros((16, 16), dtype=bool)
    unmasked = run(policy, {**obs, "observation/instructed_patches": patches}, "segmask-step", 2.0)
    assert np.abs(unmasked - base).max() <= 2 * floor
    patches[4:8, 4:8] = True
    masked = run(policy, {**obs, "observation/instructed_patches": patches}, "segmask-step", 2.0)
    assert np.isfinite(masked).all() and not np.array_equal(masked, unmasked)


@pytest.fixture(scope="module")
def with_va(policy, multi):
    if not (pathlib.Path(multi.VA_DIR) / "params").exists():
        pytest.skip(f"no VA checkpoint at {multi.VA_DIR}")
    policy.va = policy.load_va()
    return policy


def test_va_mix_equals_a_manual_mix(with_va, obs):
    import jax

    policy = with_va
    mixed = run(policy, obs, "va", 1.5)
    policy.rng = jax.random.key(7)
    noise, rng = policy.draw()
    inputs = policy.prepare(obs)
    cond = policy.sample(inputs, noise, rng)
    va = policy.sample_va(obs, noise, rng)
    assert np.array_equal(mixed, np.asarray(policy.output(inputs, va + 1.5 * (cond - va))["actions"]))
    assert np.array_equal(va, policy.sample_va({**obs, "prompt": "pick up the milk and place it in the basket"}, noise, rng))
    assert np.abs(va - cond).max() > 1e-3
    assert np.allclose(run(policy, obs, "va", 1.0), run(policy, obs, "none", 1.0), atol=1e-5)
