import numpy as np
import pytest
import torch

from smolvla_cf.guided_sampling import compose, contrast, perp_neg
from smolvla_cf.policy import GuidanceConfig, GuidedSmolVLA


def velocities():
    torch.manual_seed(0)
    return {name: torch.randn(1, 50, 32) for name in ("cond", "null", "neg")}


def test_contrast_at_one_is_cond():
    v = velocities()
    assert torch.allclose(contrast(1.0)(v), v["cond"], atol=1e-5)


def test_compose_without_negative_is_cfg():
    v = velocities()
    assert torch.allclose(compose(2.0, 0.0)(v), v["null"] + 2.0 * (v["cond"] - v["null"]), atol=1e-5)


def test_perp_neg_removes_only_the_orthogonal_part():
    v = velocities()
    v["neg"] = v["null"] + 3.0 * (v["cond"] - v["null"])
    assert torch.allclose(perp_neg(1.0, 1.0, 32)(v), v["cond"], atol=1e-5)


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
        "prompt": "pick up the cream cheese and place it in the basket",
    }


def run(model, obs, **guidance):
    model.guidance = GuidanceConfig(**guidance)
    return model.infer(obs)["actions"]


def test_velocity_guidance_at_one_matches_baseline(model, obs):
    base = run(model, obs, mode="none")
    np.testing.assert_allclose(run(model, obs, mode="cfg-velocity", scale=1.0), base, atol=1e-5)
    np.testing.assert_allclose(run(model, obs, mode="cfg-velocity", scale=1.0, null="cf"), base, atol=1e-5)


def test_empty_schedule_matches_baseline(model, obs):
    base = run(model, obs, mode="none")
    np.testing.assert_allclose(run(model, obs, mode="cfg-velocity", scale=3.0, t_lo=2.0, t_hi=3.0), base, atol=1e-5)


def test_guidance_changes_actions_and_negatives_differ(model, obs):
    masked = run(model, obs, mode="cfg-velocity", scale=2.0, null="mask")
    negative = run(model, obs, mode="cfg-velocity", scale=2.0, null="cf")
    assert np.abs(masked - run(model, obs, mode="none")).max() > 1e-3
    assert np.abs(masked - negative).max() > 1e-3
