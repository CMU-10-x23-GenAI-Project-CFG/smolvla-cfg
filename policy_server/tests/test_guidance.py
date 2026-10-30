"""CPU tests: wrapper matches LeRobot inference, and CAG reduces to its branches at w=1 / w=0.

    CUDA_VISIBLE_DEVICES="" pytest policy_server/tests -s
"""
import numpy as np
import pytest
import torch

from smolvla_cf.policy import GuidanceConfig, GuidedSmolVLA

PROMPT = "pick up the cream cheese and place it in the basket"


@pytest.fixture(scope="module")
def model():
    return GuidedSmolVLA(GuidanceConfig(), device="cpu")


@pytest.fixture(scope="module")
def obs():
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8).astype(np.float32),
        "prompt": PROMPT,
    }


def run(model, obs, **guidance):
    model.guidance = GuidanceConfig(**guidance)
    model.return_branches = True
    return model.infer(obs)


def test_matches_lerobot_predict_action_chunk(model, obs):
    ours = run(model, obs, mode="none")["actions"]
    cfg = model.config
    noise = model.noise_for(obs)
    batch = model._to_batch(obs)
    ref = model.policy.predict_action_chunk(batch, noise=noise)[0].numpy()
    assert ours.shape == (cfg.chunk_size, 7)
    np.testing.assert_allclose(ours, ref, atol=1e-6)


@pytest.mark.parametrize("null", ["mask", "empty"])
def test_cag_reduces_to_branches(model, obs, null):
    base = run(model, obs, mode="none")["actions"]
    w1 = run(model, obs, mode="cag-action", scale=1.0, null=null)
    w0 = run(model, obs, mode="cag-action", scale=0.0, null=null)
    np.testing.assert_allclose(w1["actions"], base, atol=1e-5)
    np.testing.assert_allclose(w1["actions_cond"], base, atol=1e-6)
    np.testing.assert_allclose(w0["actions"], w0["actions_null"], atol=1e-5)
    # language actually matters: the null branch differs from the conditional one
    diff = np.abs(w1["actions_cond"] - w1["actions_null"]).max()
    print(f"null={null}: max |a_cond - a_null| = {diff:.4f}")
    assert diff > 1e-3


def test_cag_extrapolates_linearly(model, obs):
    out = run(model, obs, mode="cag-action", scale=2.0)
    expected = 2 * out["actions_cond"] - out["actions_null"]
    # mixing happens before unnormalization (affine), so the identity holds after it too
    np.testing.assert_allclose(out["actions"], expected, atol=1e-5)


def test_noise_depends_only_on_seed_and_observation(model, obs):
    first = run(model, obs, mode="none")["actions"]
    other = {**obs, "observation/state": obs["observation/state"] + 1.0}
    run(model, other, mode="none")  # advance any hidden state
    np.testing.assert_array_equal(run(model, obs, mode="none")["actions"], first)
    # the prompt does not change the noise; the observation and the seed do
    assert torch.equal(model.noise_for(obs), model.noise_for({**obs, "prompt": "something else"}))
    assert not torch.equal(model.noise_for(obs), model.noise_for(other))
    model.seed += 1
    try:
        reseeded = model.noise_for(obs)
    finally:
        model.seed -= 1
    assert not torch.equal(reseeded, model.noise_for(obs))
