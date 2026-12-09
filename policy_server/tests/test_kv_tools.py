import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
NEGATIVE = "pick up the alphabet soup and place it in the basket"
SHORT = "pick up the ketchup and place it in the basket"


@pytest.fixture(scope="module")
def kv():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import kv_tools

    return kv_tools


def fake(seed, text=12, tokens=40, layers=3):
    rng = np.random.default_rng(seed)
    mask = np.zeros((1, tokens), dtype=bool)
    mask[0, :16] = True
    mask[0, 24:24 + text] = True
    return {"mask": mask, "len": np.array([16 + text]), "k": rng.normal(size=(layers, 1, tokens, 1, 4)).astype(np.float32),
            "v": rng.normal(size=(layers, 1, tokens, 1, 4)).astype(np.float32)}


def equal(a, b):
    return all(np.array_equal(np.asarray(a[key]), np.asarray(b[key])) for key in ("mask", "len", "k", "v"))


def test_splice_with_itself_is_identity(kv):
    a = fake(0)
    out = kv.splice(a, a, kv.token_mask(range(24, 40), 40), kv.layer_mask(range(3), 3))
    assert equal(out, a)


def test_full_splice_returns_the_other_cache(kv):
    a, b = fake(0), fake(1, text=9)
    out = kv.splice(a, b, np.ones(40, dtype=bool), np.ones(3, dtype=bool))
    assert equal(out, b)


@pytest.mark.parametrize("part", ["K", "V", "KV"])
def test_splice_touches_only_its_slice(kv, part):
    a, b = fake(0), fake(1)
    tokens = kv.token_mask([26, 27], 40)
    layers = kv.layer_mask([1], 3)
    out = kv.splice(a, b, tokens, layers, part)
    for key in ("k", "v"):
        got, changed = np.asarray(out[key]), key.upper() in part
        assert np.array_equal(got[1, :, 26:28], (b if changed else a)[key][1, :, 26:28])
        rest = np.ones(got.shape, dtype=bool)
        rest[1, :, 26:28] = False
        assert np.array_equal(got[rest], a[key][rest])
    assert np.array_equal(np.asarray(out["mask"]), a["mask"]) and int(out["len"][0]) == int(a["len"][0])


def test_text_splice_takes_the_text_mask_and_length(kv):
    a, b = fake(0, text=12), fake(1, text=9)
    out = kv.splice(a, b, kv.token_mask(range(24, 40), 40), np.ones(3, dtype=bool))
    assert np.array_equal(np.asarray(out["mask"]), b["mask"])
    assert int(out["len"][0]) == 16 + 9
    assert np.array_equal(np.asarray(out["k"])[:, :, :24], a["k"][:, :, :24])
    assert np.array_equal(np.asarray(out["k"])[:, :, 24:], b["k"][:, :, 24:])


def test_mean_of_identical_caches_is_identity(kv):
    a = fake(0)
    out = kv.mean_cache([a, a, a])
    assert np.array_equal(np.asarray(out["mask"]), a["mask"]) and int(out["len"][0]) == int(a["len"][0])
    assert np.allclose(np.asarray(out["k"]), a["k"], rtol=1e-6) and np.allclose(np.asarray(out["v"]), a["v"], rtol=1e-6)


def test_mean_cache_averages_and_rejects_mixed_layouts(kv):
    a, b = fake(0), fake(1)
    out = kv.mean_cache([a, b])
    assert np.allclose(np.asarray(out["k"]), (a["k"] + b["k"]) / 2)
    with pytest.raises(AssertionError):
        kv.mean_cache([a, fake(2, text=9)])


def test_mask_patches_zero_is_a_no_op(kv):
    scores = np.random.default_rng(0).random(256)
    assert kv.mask_patches(scores, 0).all() and kv.mask_patches(scores, 0).shape == (1, 968)


def test_mask_patches_drops_the_top_scores_of_one_camera(kv):
    scores = np.zeros(256)
    scores[[5, 77, 200]] = [3.0, 2.0, 1.0]
    keep = kv.mask_patches(scores, 2)
    assert np.flatnonzero(~keep[0]).tolist() == [5, 77]
    assert np.flatnonzero(~kv.mask_patches(scores, 2, camera=1)[0]).tolist() == [256 + 5, 256 + 77]


def test_keep_from_patches(kv):
    patches = np.zeros((16, 16), dtype=bool)
    patches[2, 3] = patches[15, 15] = True
    assert np.flatnonzero(~kv.keep_from_patches(patches)[0]).tolist() == [2 * 16 + 3, 255]


def test_patch_grid_follows_the_resize(kv):
    mask = np.zeros((256, 256))
    mask[0:16, 0:16] = 1
    mask[128:, 128:] = 1
    grid = kv.patch_grid(mask)
    assert grid.shape == (16, 16)
    assert grid[0, 0] == 1 and grid[0, 2] == 0 and np.all(grid[9:, 9:] == 1) and np.all(grid[:7, 8:] == 0)


def test_binding_map_is_zero_for_equal_caches_and_local_otherwise(kv):
    a = {"k": np.zeros((3, 1, 968, 1, 4), dtype=np.float32)}
    b = {"k": a["k"].copy()}
    assert np.array_equal(kv.binding_map(a, b), np.zeros(256))
    b["k"][1, 0, 37] = 2.0
    b["k"][2, 0, 300] = 5.0
    scores = kv.binding_map(a, b)
    assert scores.argmax() == 37 and np.count_nonzero(scores) == 1
    assert kv.binding_map(a, b, camera=1).argmax() == 300 - 256
    assert np.count_nonzero(kv.binding_map(a, b, layers=[0])) == 0


def test_token_layout(kv):
    layout = kv.token_layout()
    assert layout["text"][0] == 768 and layout["text"][-1] == 967 and len(layout["image"]) == 768
    assert layout["wrist"][0] == 256 and layout["pad"][0] == 512


def test_find_span(kv):
    assert kv.find_span([2, 9, 4, 7, 7, 5], [4, 7]).tolist() == [2, 3]
    with pytest.raises(AssertionError):
        kv.find_span([1, 2, 1, 2], [1, 2])


@pytest.fixture(scope="module")
def policy(kv):
    import serve_multi

    return serve_multi.Pi05Multi()


@pytest.fixture(scope="module")
def obs():
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8).astype(np.float32),
        "prompt": "pick up the cream cheese and place it in the basket",
    }


def tokenizer():
    from openpi.models.tokenizer import PaligemmaTokenizer

    return PaligemmaTokenizer(200)._tokenizer


@pytest.mark.model
def test_text_span_starts_at_768(kv, policy, obs):
    inputs = policy.prepare(obs)
    cache = policy.cache(inputs)
    mask = np.asarray(cache["mask"])[0]
    count = int(np.asarray(inputs["tokenized_prompt_mask"]).sum())
    assert mask.shape == (968,) and mask[:512].all() and not mask[512:768].any()
    assert mask[768:768 + count].all() and not mask[768 + count:].any()
    assert int(cache["len"][0]) == 512 + count
    assert np.asarray(cache["k"]).shape[:3] == (18, 1, 968)


@pytest.mark.model
@pytest.mark.parametrize("name", ["cream cheese", "ketchup", "alphabet soup", "milk"])
def test_name_span_decodes_back_to_the_name(kv, policy, obs, name):
    sp = tokenizer()
    prompt = f"pick up the {name} and place it in the basket"
    span = kv.name_tokens(sp, prompt, name)
    tokens = np.asarray(policy.prepare(obs, prompt)["tokenized_prompt"])
    assert span[0] == 4 and len(span) == len(name.split())
    assert sp.decode([int(t) for t in tokens[span]]).strip() == name




@pytest.mark.model
def test_sample_from_caches_matches_combo_sample(kv, policy, obs):
    import jax
    import jax.numpy as jnp
    import serve_multi

    inputs = policy.prepare(obs)
    null = policy.prepare(obs, NEGATIVE)
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(1), (1, model.action_horizon, model.action_dim))
    rng = jax.random.key(2)
    caches = kv.stack_caches([policy.cache(inputs), policy.cache(null)])

    def combo(branches, coef):
        return np.asarray(policy.combo(rng, policy.batch(branches), noise, jnp.asarray(coef, dtype=jnp.float32)))

    def cached(coef):
        return np.asarray(policy.from_caches(rng, policy.batch([inputs, inputs]), caches, noise,
                                             jnp.asarray(coef, dtype=jnp.float32)))

    one = serve_multi.cfg_coef(2.0, steps=1)
    floor = np.abs(combo([inputs], np.ones((1, 1))) - combo([inputs, null], serve_multi.cfg_coef(1.0, steps=1))).max()
    gap = np.abs(cached(one) - combo([inputs, null], one)).max()
    effect = np.abs(combo([inputs, null], one) - combo([inputs, null], serve_multi.cfg_coef(1.0, steps=1))).max()
    assert gap <= 4 * floor + 1e-4, f"one step: caches vs combo {gap:.2e}, batch-1 vs batch-2 {floor:.2e}"
    assert effect > 5 * gap, f"one step: guidance effect {effect:.2e}, caches vs combo {gap:.2e}"
    ten = serve_multi.cfg_coef(2.0)
    gap10 = np.abs(cached(ten) - combo([inputs, null], ten)).max()
    effect10 = np.abs(combo([inputs, null], ten) - combo([inputs, null], serve_multi.cfg_coef(1.0))).max()
    assert gap10 < 0.5 * effect10, f"ten steps: caches vs combo {gap10:.2e}, guidance effect {effect10:.2e}"


@pytest.mark.model
def test_full_splice_gives_the_other_cache_bit_for_bit(kv, policy, obs):
    import jax
    import jax.numpy as jnp
    import serve_multi

    inputs = policy.prepare(obs)
    model = policy.policy._model
    noise = jax.random.normal(jax.random.key(1), (1, model.action_horizon, model.action_dim))
    coef = jnp.asarray(serve_multi.cfg_coef(2.0))
    cond = policy.cache(inputs)
    for negative in (NEGATIVE, SHORT):
        other = policy.cache(policy.prepare(obs, negative))
        spliced = kv.splice(cond, other, np.ones(968, dtype=bool), np.ones(18, dtype=bool))
        for key in ("mask", "len", "k", "v"):
            assert np.array_equal(np.asarray(spliced[key]).astype(np.float32), np.asarray(other[key]).astype(np.float32))
        a = np.asarray(policy.from_caches(jax.random.key(2), policy.batch([inputs, inputs]),
                                          kv.stack_caches([cond, spliced]), noise, coef))
        b = np.asarray(policy.from_caches(jax.random.key(2), policy.batch([inputs, inputs]),
                                          kv.stack_caches([cond, other]), noise, coef))
        assert np.array_equal(a, b)


@pytest.mark.model
def test_keep_all_tokens_is_a_no_op(kv, policy, obs):
    inputs = policy.prepare(obs)
    a = policy.cache(inputs)
    b = policy.cache(inputs, kv.mask_patches(np.zeros(256), 0))
    c = policy.cache(inputs, kv.mask_patches(np.arange(256), 8))
    assert np.array_equal(np.asarray(a["mask"]), np.asarray(b["mask"]))
    assert np.abs(np.asarray(a["k"]).astype(np.float32) - np.asarray(b["k"]).astype(np.float32)).max() == 0
    assert int(np.asarray(c["mask"]).sum()) == int(np.asarray(a["mask"]).sum()) - 8
    assert int(c["len"][0]) == int(a["len"][0])


@pytest.mark.model
@pytest.mark.parametrize("negative", [NEGATIVE, SHORT])
def test_route_with_a_full_splice_is_plain_per_step(kv, policy, obs, negative, monkeypatch):
    import jax
    import serve_multi

    monkeypatch.setattr(policy, "null_prompt", lambda obs, null: negative)
    monkeypatch.setattr(serve_multi.kv_tools, "token_layout",
                        lambda n: {"image": np.arange(n), "text": np.arange(n)})
    keyed = {**obs, "task_key": "libero_cf_object/01-pick_up_the_cream_cheese_and_place_it_in_the_basket"}
    policy.rng = jax.random.key(7)
    routed = np.asarray(policy.infer(keyed, "routeimg-step", 2.0)["actions"])
    policy.rng = jax.random.key(7)
    plain = np.asarray(policy.infer(keyed, "negative-step", 2.0)["actions"])
    policy.rng = jax.random.key(7)
    base = np.asarray(policy.infer(keyed, "none", 1.0)["actions"])
    policy.rng = jax.random.key(7)
    one = np.asarray(policy.infer(keyed, "negative-step", 1.0)["actions"])
    effect = np.abs(plain - one).max()
    gap = np.abs(routed - plain).max()
    assert gap < 0.5 * effect, f"full splice vs per-step {gap:.2e}, guidance effect {effect:.2e}"
    assert np.abs(base - one).max() < effect


@pytest.mark.model
def test_route_splices_change_the_action(kv, policy, obs):
    import jax

    keyed = {**obs, "task_key": "libero_cf_object/01-pick_up_the_cream_cheese_and_place_it_in_the_basket"}
    out = {}
    for null in ("none", "routeimg-step", "routetxt-step", "negative-step"):
        policy.rng = jax.random.key(7)
        out[null] = np.asarray(policy.infer(keyed, null, 1.0 if null == "none" else 2.0)["actions"])
    assert np.abs(out["routeimg-step"] - out["routetxt-step"]).max() > 1e-4
    assert np.abs(out["routetxt-step"] - out["none"]).max() > 1e-4
