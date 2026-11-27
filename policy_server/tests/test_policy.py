"""Checks of the shared per-step sampler on SmolVLA (same checks as test_pi05_guided.py)."""

import json
import pathlib

import numpy as np
import pytest
import torch

from cfgvla.spec import parse
from cfgvla.tasks import suite_tasks
from smolvla_cf.guided import guided_sample
from smolvla_cf.policy import SmolVLA

ATOL = 2e-2  # bf16 VLM; batch-1 vs batch-2 kernels differ in the last bits (observed max 5e-3)
CONDITIONS = pathlib.Path(__file__).parents[2] / "third_party/libero-cf/libero/libero/conditions/libero_cf_object.json"
NEGATIVES = json.loads((pathlib.Path(__file__).parents[1] / "smolvla_cf/negatives.json").read_text())


@pytest.fixture(scope="module")
def model():
    return SmolVLA()


@pytest.fixture(scope="module")
def obs():
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8).astype(np.float32),
        "prompt": "pick up the cream cheese and place it in the basket",
        "suite": "libero_cf_object",
        "task_id": 0,
    }


@torch.no_grad()
def run(model, obs, text, seed=3):
    spec = parse(text)
    noise, gen = model.noise(seed)
    x = guided_sample(model.policy.model, *model.prepare(obs, spec), noise, spec, generator=gen)
    return x[0, :, :7].cpu().numpy(), noise


@torch.no_grad()
def test_none_matches_lerobot(model, obs):
    ours, noise = run(model, obs, "method=none")
    batch = model.policy._prepare_batch(model.to_batch(obs))
    images, masks = model.policy.prepare_images(batch)
    ref = model.policy.model.sample_actions(images, masks, *model.policy.prepare_language(batch),
                                            model.policy.prepare_state(batch), noise=noise.clone())
    np.testing.assert_allclose(ours, ref[0, :, :7].cpu().numpy(), atol=ATOL)


@pytest.mark.parametrize("neg", ["mask", "train", "empty"])
def test_cfg_w1_is_baseline(model, obs, neg):
    # Exact identity v0 + 1 (vc - v0) = vc, checked against the batch-2 conditional (both branches = instruction),
    # so bf16 batch-size numerics cancel.
    ref = run(model, obs, "method=cfg,neg=cond,w=1")[0]
    np.testing.assert_allclose(run(model, obs, f"method=cfg,neg={neg},w=1")[0], ref, atol=ATOL)


def test_batch2_numerics_are_small(model, obs):
    # Encoding both branches as a batch of 2 changes bf16 kernels; measured max 0.06 / mean 0.01 in normalized action
    # units, vs. mean 0.27+ for actual guidance at w=1.5.
    d = np.abs(run(model, obs, "method=cfg,neg=cond,w=1")[0] - run(model, obs, "method=none")[0])
    g = np.abs(run(model, obs, "method=cfg,neg=mask,w=1.5")[0] - run(model, obs, "method=none")[0])
    assert d.max() < 0.1 and d.mean() < 0.02 and g.mean() > 10 * d.mean()


@pytest.mark.parametrize("w", [1.5, 3.0])
def test_one_step_cfg_is_cag(model, obs, w):
    np.testing.assert_allclose(run(model, obs, f"method=cfg,neg=mask,w={w},num_steps=1")[0],
                               run(model, obs, f"method=cag,neg=mask,w={w},num_steps=1")[0], atol=ATOL)


def test_cfgpp_lambda0_is_unconditional(model, obs):
    np.testing.assert_allclose(run(model, obs, "method=cfgpp,neg=train,w=0")[0],
                               run(model, obs, "method=cfg,neg=train,w=0")[0], atol=ATOL)


def test_guidance_changes_actions(model, obs):
    base = run(model, obs, "method=none")[0]
    for text in ["method=cfg,neg=train,w=3", "method=cfgpp,neg=train,w=1", "method=acfg,neg=cond,w=3",
                 "method=rcfgpp,neg=train,w=3", "method=cag,neg=mask,w=2"]:
        x = run(model, obs, text)[0]
        assert np.isfinite(x).all() and np.abs(x - base).max() > 1e-3, text


def test_train_negative_matches_hand_table():
    """cfgvla.tasks derives DeLock's negative from the init-file hash; it must agree with the hand-written table."""
    for t in suite_tasks("libero_cf_object"):
        assert NEGATIVES[t["language"]] == t["negatives"]["train"]
    conditions = json.loads(CONDITIONS.read_text())
    for t in suite_tasks("libero_cf_object"):
        assert conditions[t["bddl"]] == [f"in {t['instructed']} basket_1_contain_region",
                                         f"in {t['distractor']} basket_1_contain_region"]
