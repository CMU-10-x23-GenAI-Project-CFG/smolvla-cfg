import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
OLD_CONFIGS = [
    "baseline", "mask_w1.5", "mask_w2", "mask_w3", "negative_w1.5", "negative_w2", "negative_w3",
    "mask-step_w2", "mask-step_w3", "negative-step_w2", "negative-step_w3", "negative-step2_w3",
    "negative-step4_w3", "empty_w2", "wrong_w2", "paraphrase_w2", "paraphrase_w3", "generic_w2", "absent_w2",
    "negative-cfgpp_w0.4", "negative-cfgpp_w0.6", "negative-cfgpp_w0.8", "negative-cfgpp_w1.0",
]
NEW_CONFIGS = {
    "absentsame1-step_w2": ("step", "absentsame1", None), "absentsame2-step_w2": ("step", "absentsame2", None),
    "absentother1-step_w2": ("step", "absentother1", None), "absentother2-step_w2": ("step", "absentother2", None),
    "oov-step_w2": ("step", "oov", None), "oov-step4_w2": ("step", "oov", 4),
    "swapsame1_w1": ("prompt", "swapsame1", None), "swapsame2_w1": ("prompt", "swapsame2", None),
    "swapother1_w1": ("prompt", "swapother1", None), "swapother2_w1": ("prompt", "swapother2", None),
    "negation_w1": ("prompt", "negation", None), "baseline20_w1": ("baseline20", None, None),
    "negative-gate_w3": ("gate", "negative", None), "absentsame1-gate_w2": ("gate", "absentsame1", None),
    "opgmask_w2": ("opg", "mask", None), "opgnegative_w2": ("opg", "negative", None),
    "va_w1.5": ("va", None, None), "selfneg-step_w2": ("selfneg", "selfneg", None),
    "did-step_w2": ("did", "did", None), "objev-step_w2": ("objev", "objev", None),
    "routeimg-step_w2": ("routeimg", "routeimg", None), "routetxt-step_w2": ("routetxt", "routetxt", None),
    "bindmask-step_w2": ("bindmask", "bindmask", None), "segmask-step_w2": ("segmask", "segmask", None),
    "spotmean-step_w2": ("spotmean", "spotmean", None), "spotcentroid-step_w2": ("spotcentroid", "spotcentroid", None),
}


@pytest.fixture(scope="module")
def multi():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_multi

    return serve_multi


@pytest.fixture()
def v():
    rng = np.random.default_rng(0)
    return rng.normal(size=(6, 10, 32))


def runner_job(config):
    if config == "baseline":
        return "none", "1"
    cut = config.rfind("_w")
    return (config, config) if cut < 0 else (config[:cut], config[cut + 2:])


@pytest.mark.parametrize("config", OLD_CONFIGS)
def test_old_configs_map_identically(multi, config):
    null, scale = runner_job(config)
    assert multi.job_of(config) == (null, float(scale))
    assert multi.parse(null, float(scale)) == ("old", null, None)


@pytest.mark.parametrize("config", sorted(NEW_CONFIGS))
def test_new_configs_parse(multi, config):
    null, scale = runner_job(config)
    assert multi.job_of(config) == (null, float(scale))
    assert multi.parse(null, float(scale)) == NEW_CONFIGS[config]


@pytest.mark.parametrize("config", ["baseline20", "negation", "swapsame1", "va"])
def test_configs_without_scale_are_rejected(multi, config):
    with pytest.raises(ValueError):
        multi.job_of(config)
    null, scale = runner_job(config)
    with pytest.raises(ValueError):
        float(scale)


@pytest.mark.parametrize("null,scale", [("baseline20", 2.0), ("negation", 2.0), ("swapother1", 1.5),
                                        ("bogus", 1.0), ("bogus-step", 2.0), ("did", 2.0), ("did-step3", 2.0),
                                        ("selfneg-gate", 2.0), ("opgdid", 2.0)])
def test_bad_jobs_are_rejected(multi, null, scale):
    with pytest.raises(ValueError):
        multi.parse(null, scale)


def test_null_names_are_safe_for_the_runner(multi):
    for null in [*multi.NEW_NULLS, *multi.ALL_NULLS]:
        assert "_w" not in null and ":" not in null and "-step" not in null, null


@pytest.mark.parametrize("coef", ["cfg", "window", "did", "mean", "cfgpp"])
def test_coef_rows_sum_to_one(multi, coef):
    table = {"cfg": multi.cfg_coef(2.0), "window": multi.cfg_coef(3.0, guided=4), "did": multi.did_coef(2.0),
             "mean": multi.mean_coef(2.0, 4), "cfgpp": multi.cfgpp_coef(1.0)}[coef]
    assert table.dtype == np.float32 and table.shape[0] == 10
    assert np.allclose(table.sum(axis=1), 1.0, atol=1e-6)


def test_check_coef_rejects_rows_that_do_not_sum_to_one(multi):
    with pytest.raises(AssertionError):
        multi.check_coef(np.array([[2.0, -1.0], [2.0, -0.5]]))


def test_cfg_coef_is_classifier_free_guidance(multi, v):
    v_c, v_n = v[0], v[1]
    for row in multi.cfg_coef(2.0):
        assert np.allclose(multi.combine(row, v[:2]), v_n + 2.0 * (v_c - v_n), atol=1e-5)


def test_window_guides_only_the_first_steps(multi, v):
    coef = multi.cfg_coef(3.0, guided=4)
    assert np.allclose(coef[:4], [3.0, -2.0]) and np.allclose(coef[4:], [1.0, 0.0])
    assert np.allclose(multi.combine(coef[7], v[:2]), v[0])


def test_did_algebra(multi, v):
    v_co, v_no, v_ce, v_ne = v[:4]
    row = multi.did_coef(2.0)[0]
    expected = v_co + 2.0 * ((v_co - v_no) - (v_ce - v_ne))
    assert np.allclose(multi.combine(row, v[:4]), expected, atol=1e-5)
    same_scene = np.stack([v_co, v_no, v_co, v_no])
    assert np.allclose(multi.combine(row, same_scene), v_co, atol=1e-5)


def test_centroid_algebra(multi, v):
    row = multi.mean_coef(2.0, 4)[0]
    centroid = v[1:5].mean(axis=0)
    assert np.allclose(multi.combine(row, v[:5]), centroid + 2.0 * (v[0] - centroid), atol=1e-5)
    one = multi.mean_coef(2.0, 1)
    assert np.allclose(one, multi.cfg_coef(2.0))


def test_cfgpp_coef_reproduces_the_cfgpp_step(multi, v):
    import serve_cfgpp

    x, v_c, v_n = v[0], v[1], v[2]
    dt = -0.1
    for i, row in enumerate(multi.cfgpp_coef(0.8).astype(np.float64)):
        time = 1.0 + i * dt
        euler = x + dt * multi.combine(row, np.stack([v_c, v_n]))
        assert np.allclose(serve_cfgpp.cfgpp_step(x, time, dt, v_c, v_n, 0.8), euler, atol=1e-5)


def test_opg_direction_is_orthogonal_to_the_null_on_real_dims(multi, v):
    v_c, v_n = v[0], v[1]
    perp = multi.opg_velocity(v_c, v_n, 1.0) - v_c
    assert abs((perp[:, :7] * v_n[:, :7]).sum()) < 1e-6
    assert np.abs(perp[:, :7]).max() > 0.1
    assert np.array_equal(perp[:, 7:], np.zeros_like(perp[:, 7:]))


def test_opg_gamma_zero_is_identity(multi, v):
    assert np.array_equal(multi.opg_velocity(v[0], v[1], 0.0), v[0])


def test_opg_ignores_padded_dims(multi, v):
    v_c, v_n = v[0].copy(), v[1].copy()
    base = multi.opg_velocity(v_c, v_n, 2.0)
    v_c[:, 7:] = v_n[:, 7:] = 50.0
    padded = multi.opg_velocity(v_c, v_n, 2.0)
    assert np.allclose(padded[:, :7], base[:, :7])
    naive = (v_c * v_n).sum() / (v_n * v_n).sum()
    real = (v_c[:, :7] * v_n[:, :7]).sum() / (v_n[:, :7] * v_n[:, :7]).sum()
    assert abs(naive - 1.0) < 0.01 and abs(real - 1.0) > 0.5
    cfg = v_c + 2.0 * (v_c - v_n)
    assert np.abs(padded[:, :7] - cfg[:, :7]).max() > 0.1


def test_opg_of_parallel_velocities_adds_nothing(multi, v):
    assert np.allclose(multi.opg_velocity(3.0 * v[1], v[1], 2.0)[:, :7], 3.0 * v[1][:, :7], atol=1e-9)


def state(eef, grip):
    return {"observation/state": np.array([*eef, 0.0, 0.0, 0.0, grip, -grip])}


def test_gate_latches_closed(multi):
    memo = {}
    readings = [0.0387, 0.0398, 0.0351, 0.0349, 0.0398, 0.0212, 0.0398]
    seen = [multi.gate_is_open(memo, state((0, 0, 0), g)["observation/state"]) for g in readings]
    assert seen == [True, True, True, False, False, False, False]


def test_gate_threshold_sits_between_open_and_widest_grasp(multi):
    assert 0.0323 < multi.GATE_OPENING < 0.0380


def test_episodes_are_found_from_the_reset_pose(multi):
    tracker = multi.Episodes()
    home = (-0.151, 0.0, 0.258)
    stream = [
        (home, 0.03872), ((-0.14, 0.0, 0.25), 0.0389), ((-0.05, -0.1, 0.1), 0.0398), ((0.05, -0.1, 0.02), 0.02),
        ((0.0, 0.25, 0.2), 0.0398), ((-0.16, 0.01, 0.27), 0.03872), ((-0.15, 0.0, 0.25), 0.0389),
        ((-0.15, 0.0, 0.26), 0.03872), ((-0.1, -0.2, 0.05), 0.0398), ((-0.14, 0.02, 0.24), 0.03872),
    ]
    counts = []
    for eef, grip in stream:
        tracker.step(state(eef, grip))
        counts.append(tracker.count)
    assert counts == [1, 1, 1, 1, 1, 2, 2, 2, 2, 3]


def test_episode_memo_resets_and_gate_reopens(multi):
    tracker = multi.Episodes()
    home = (-0.151, 0.0, 0.258)
    memo = tracker.step(state(home, 0.03872))
    assert multi.gate_is_open(memo, state(home, 0.03872)["observation/state"])
    closed = state((0.05, -0.1, 0.02), 0.02)
    memo = tracker.step(closed)
    assert not multi.gate_is_open(memo, closed["observation/state"])
    reopened = state((0.0, 0.25, 0.2), 0.0398)
    assert not multi.gate_is_open(tracker.step(reopened), reopened["observation/state"])
    again = state(home, 0.03872)
    memo = tracker.step(again)
    assert memo == {} and multi.gate_is_open(memo, again["observation/state"])


def test_episode_key_from_the_client_wins(multi):
    tracker = multi.Episodes()
    home = (-0.151, 0.0, 0.258)
    counts = []
    for episode in (0, 0, 0, 1, 1, 2):
        memo = tracker.step({**state(home, 0.03872), "episode": episode, "task_key": "k"})
        memo["seen"] = True
        counts.append(tracker.count)
    assert counts == [1, 1, 1, 2, 2, 3]


def test_nearest_uses_real_dims_and_the_requested_steps(multi, v):
    reference = v[0]
    far = reference.copy()
    far[:, 7:] += 100.0
    near = reference.copy()
    near[:, :7] += 0.5
    late = reference.copy()
    late[5:, :7] += 9.0
    assert multi.nearest(reference, [near, far], 10)[0] == 1
    assert multi.nearest(reference, [near, late], 5)[0] == 1
    assert multi.nearest(reference, [near, late], 10)[0] == 0


class StubLLM:
    def __call__(self, tokens, mask, positions, kv_cache, adarms_cond):
        return (None, tokens[1]), None


class StubModel:
    action_horizon = 10

    def __init__(self, slope, offset):
        import flax.nnx as nnx

        self.PaliGemma = nnx.Dict(llm=StubLLM())
        self.slope, self.offset = slope, offset

    def embed_suffix(self, observation, x, time):
        import jax.numpy as jnp

        return x, jnp.ones(x.shape[:2], dtype=bool), jnp.array([True] + [False] * 9), None

    def action_out_proj(self, x):
        return self.slope[:, None, None] * x + self.offset


@pytest.mark.parametrize("steps", [1, 4, 10, 20])
def test_loop_runs_one_euler_step_per_coef_row(multi, steps):
    import jax.numpy as jnp
    import kv_tools

    rng = np.random.default_rng(steps)
    slope = rng.normal(size=3).astype(np.float32)
    offset = rng.normal(size=(3, 10, 32)).astype(np.float32)
    noise = rng.normal(size=(1, 10, 32)).astype(np.float32)
    coef = rng.normal(size=(steps, 3)).astype(np.float32)
    coef[:, 0] += 1.0 - coef.sum(axis=1)
    cache = {"mask": jnp.ones((3, 4), dtype=bool), "len": jnp.full((3,), 4), "k": jnp.zeros((1, 3, 4, 1, 2)),
             "v": jnp.zeros((1, 3, 4, 1, 2))}
    out = np.asarray(kv_tools.cache_loop(StubModel(jnp.asarray(slope), jnp.asarray(offset)), None, cache,
                                         jnp.asarray(noise), jnp.asarray(multi.check_coef(coef))))
    x = noise.astype(np.float64)
    for i in range(steps):
        velocity = slope[:, None, None] * x + offset
        x = x - (coef[i][:, None, None] * velocity).sum(0)[None] / steps
    assert out.shape == (1, 10, 32)
    assert np.allclose(out, x, atol=1e-4)


def test_grouped_loop_matches_separate_loops(multi):
    import jax.numpy as jnp
    import kv_tools

    rng = np.random.default_rng(3)
    slope = rng.normal(size=5).astype(np.float32)
    offset = rng.normal(size=(5, 10, 32)).astype(np.float32)
    noise = rng.normal(size=(2, 10, 32)).astype(np.float32)
    first, second = multi.cfg_coef(2.0, steps=6), multi.did_coef(2.0, steps=6)[:, :3] * 0 + [[1.5, -1.0, 0.5]]
    weights = np.concatenate([first, second], axis=1).astype(np.float32)
    owner = np.array([0, 0, 1, 1, 1])

    def cache(index):
        n = len(index)
        return {"mask": jnp.ones((n, 4), dtype=bool), "len": jnp.full((n,), 4), "k": jnp.zeros((1, n, 4, 1, 2)),
                "v": jnp.zeros((1, n, 4, 1, 2))}

    grouped = np.asarray(kv_tools.grouped_loop(StubModel(jnp.asarray(slope), jnp.asarray(offset)), None, cache(owner),
                                               jnp.asarray(noise), jnp.asarray(weights), jnp.asarray(owner)))
    for group, (index, coef) in enumerate((([0, 1], first), ([2, 3, 4], second))):
        alone = np.asarray(kv_tools.cache_loop(StubModel(jnp.asarray(slope[index]), jnp.asarray(offset[index])), None,
                                               cache(index), jnp.asarray(noise[group:group + 1]),
                                               jnp.asarray(coef.astype(np.float32))))
        assert np.allclose(grouped[group], alone[0], atol=1e-5)
