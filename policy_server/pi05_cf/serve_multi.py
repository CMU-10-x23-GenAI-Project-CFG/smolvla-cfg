import argparse
import asyncio
import hashlib
import json
import os
import pathlib
import types

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.shared import nnx_utils
from openpi.training import config as _config

import kv_tools
from serve_base import serve
from serve_all import ALL_NULLS, Pi05All, base_null
from serve_cfgpp import effective_scale

HERE = pathlib.Path(__file__).parent
V2 = json.loads((HERE / "controls_v2.json").read_text())
TASKS = V2["tasks"]
PROMPTS = V2["prompts"]
CF_BY_PROMPT = {e["prompt"]: e for e in TASKS.values() if e["suite"] == "libero_cf_object"}
PROMPT_ONLY = ["negation", "swapsame1", "swapsame2", "swapother1", "swapother2"]
PROMPT_NULLS = ["absentsame1", "absentsame2", "absentother1", "absentother2", "oov"]
STEP_NULLS = ["selfneg", "objev"]
COMBO_NULLS = ["did", "spotmean"]
CACHE_NULLS = ["routeimg", "routetxt", "bindmask", "segmask", "spotcentroid"]
NEW_NULLS = [*PROMPT_ONLY, *PROMPT_NULLS, *STEP_NULLS, *COMBO_NULLS, *CACHE_NULLS, "baseline20", "va"]
REAL_DIMS = 7
GATE_OPENING = 0.035
HOME_RADIUS = 0.06
AWAY_RADIUS = 0.08
OPEN_TOLERANCE = 3e-4
SELFNEG = {"reference": "mask", "steps": 10}
BIND_PATCHES = 8
VA_DIR = os.environ.get("PI05_VA_DIR", str(pathlib.Path.home() / ".cache/openpi/VLA-CF/pi05-libero-VA"))


def job_of(config):
    if config == "baseline":
        return "none", 1.0
    null, sep, scale = config.rpartition("_w")
    if not sep or not null:
        raise ValueError(f"config {config!r} has no _w<scale>")
    return null, float(scale)


def parse(null, scale):
    if null == "none" or base_null(null) in ALL_NULLS:
        return "old", null, None
    if null == "baseline20" or null in PROMPT_ONLY:
        if scale != 1:
            raise ValueError(f"{null} takes no guidance scale, use {null}_w1")
        return ("baseline20", None, None) if null == "baseline20" else ("prompt", null, None)
    if null == "va":
        return "va", None, None
    if null.startswith("opg") and null[3:] in [*ALL_NULLS, *PROMPT_NULLS]:
        return "opg", null[3:], None
    if null.endswith("-gate") and null[: -len("-gate")] in [*ALL_NULLS, *PROMPT_NULLS]:
        return "gate", null[: -len("-gate")], None
    base, step, k = null.partition("-step")
    if step and base in PROMPT_NULLS:
        return "step", base, int(k) if k else None
    if step and not k and base in [*STEP_NULLS, *COMBO_NULLS, *CACHE_NULLS]:
        return base, base, None
    raise ValueError(f"unknown null {null!r}")


def check_coef(coef):
    coef = np.asarray(coef, dtype=np.float32)
    assert coef.ndim == 2 and coef.shape[0] >= 1, coef.shape
    assert np.allclose(coef.sum(axis=1), 1.0, atol=1e-5), coef.sum(axis=1)
    return coef


def cfg_coef(scale, steps=10, guided=None):
    w = np.where(np.arange(steps) < (steps if guided is None else guided), float(scale), 1.0)
    return check_coef(np.stack([w, 1.0 - w], axis=1))


def did_coef(scale, steps=10):
    return check_coef(np.tile([1.0 + scale, -scale, -scale, scale], (steps, 1)))


def mean_coef(scale, branches, steps=10):
    row = [float(scale), *[(1.0 - scale) / branches] * branches]
    return check_coef(np.tile(row, (steps, 1)))


def cfgpp_coef(lam, steps=10):
    dt = -1.0 / steps
    w = np.array([effective_scale(lam, 1.0 + i * dt, dt) for i in range(steps)])
    return check_coef(np.stack([w, 1.0 - w], axis=1))


def combine(coef_row, v):
    return (coef_row[:, None, None] * v).sum(0)


def opg_velocity(v_c, v_n, gamma, dims=REAL_DIMS, eps=1e-8):
    real = np.arange(v_c.shape[-1]) < dims
    c, n = v_c * real, v_n * real
    perp = c - (c * n).sum() / ((n * n).sum() + eps) * n
    return v_c + gamma * perp


def opening(state):
    state = np.asarray(state, dtype=np.float64)
    return (abs(state[6]) + abs(state[7])) / 2


class Episodes:
    def __init__(self):
        self.count = 0
        self.key = None
        self.home = None
        self.away = False
        self.memo = {}

    def step(self, obs):
        state = np.asarray(obs["observation/state"], dtype=np.float64)
        if "episode" in obs:
            key = (str(obs.get("task_key", "")), int(obs["episode"]))
            new, self.key = key != self.key, key
        elif self.home is None:
            new, self.home = True, state.copy()
        else:
            gap = np.linalg.norm(state[:3] - self.home[:3])
            at_rest = abs(opening(state) - opening(self.home)) < OPEN_TOLERANCE
            new = self.away and gap < HOME_RADIUS and at_rest
            if gap > AWAY_RADIUS or opening(state) < GATE_OPENING:
                self.away = True
        if new:
            self.count += 1
            self.away = False
            self.memo = {}
            print(f"episode {self.count} starts", flush=True)
        return self.memo


def gate_is_open(memo, state, threshold=GATE_OPENING):
    if opening(state) < threshold:
        memo["closed"] = True
    return not memo.get("closed", False)


def empty_obs(obs):
    return {**obs, "observation/image": obs["observation/empty_image"],
            "observation/wrist_image": obs["observation/empty_wrist_image"]}


def nearest(reference, candidates, steps, dims=REAL_DIMS):
    gaps = [float(np.linalg.norm((c - reference)[:steps, :dims])) for c in candidates]
    return int(np.argmin(gaps)), gaps


def opg_sample_actions(self, rng, observation, noise, gamma, num_steps=10):
    keep = jnp.ones((observation.state.shape[0], 1), dtype=bool)
    cache = kv_tools.prefix_cache(self, observation, keep)
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    real = jnp.arange(self.action_dim) < REAL_DIMS

    def step(carry):
        x_t, time = carry
        v = kv_tools.velocity_from_caches(self, observation, cache, jnp.broadcast_to(x_t, (2, *x_t.shape[1:])), time)
        c, n = v[:1] * real, v[1:] * real
        perp = c - (c * n).sum() / ((n * n).sum() + 1e-8) * n
        return x_t + dt * (v[:1] + gamma * perp), time + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0


class Pi05Multi(Pi05All):
    def __init__(self, va=False):
        super().__init__()
        model = self.policy._model
        self.combo = nnx_utils.module_jit(types.MethodType(kv_tools.combo_sample_actions, model))
        self.opg = nnx_utils.module_jit(types.MethodType(opg_sample_actions, model))
        self.prefix = nnx_utils.module_jit(types.MethodType(kv_tools.prefix_cache, model))
        self.from_caches = nnx_utils.module_jit(types.MethodType(kv_tools.sample_from_caches, model))
        self.episodes = {}
        self.va = self.load_va() if va else None

    def load_va(self):
        from openpi.shared import download

        ours = download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero") / "assets"
        stats = [hashlib.md5(next(pathlib.Path(root).rglob("norm_stats.json")).read_bytes()).hexdigest()
                 for root in (ours, pathlib.Path(VA_DIR) / "assets")]
        print(f"norm_stats md5 pi05_libero={stats[0]} va={stats[1]} match={stats[0] == stats[1]}", flush=True)
        return policy_config.create_trained_policy(_config.get_config("pi05_libero_unconditioned"), VA_DIR)

    def track(self, obs, null):
        return self.episodes.setdefault(null, Episodes()).step(obs)

    def scene(self, obs):
        if "task_key" in obs:
            return TASKS[str(obs["task_key"])]
        return CF_BY_PROMPT[str(obs["prompt"])]

    def null_prompt(self, obs, null):
        if "task_key" in obs:
            return TASKS[str(obs["task_key"])]["nulls"][null]
        return PROMPTS[null][str(obs["prompt"])]

    def null_inputs(self, obs, inputs, null):
        if null == "selfneg":
            return self.prepare(obs, self.episodes["selfneg"].memo["habit"])
        if null == "objev":
            return self.prepare(empty_obs(obs))
        if null in PROMPT_NULLS or (null in ("negative", "generic") and "task_key" in obs):
            return self.prepare(obs, self.null_prompt(obs, null))
        return super().null_inputs(obs, inputs, null)

    def output(self, inputs, actions):
        return self.policy._output_transform({"state": np.asarray(inputs["state"]), "actions": np.asarray(actions)})

    def batch(self, branches):
        stacked = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *branches)
        return _model.Observation.from_dict(stacked)

    def infer_combo(self, branches, coef):
        noise, rng = self.draw()
        actions = self.combo(rng, self.batch(branches), noise, jnp.asarray(check_coef(coef)))
        return self.output(branches[0], actions[0])

    def infer_caches(self, inputs, caches, coef):
        noise, rng = self.draw()
        cache = kv_tools.stack_caches(caches)
        actions = self.from_caches(rng, self.batch([inputs] * len(caches)), cache, noise, jnp.asarray(check_coef(coef)))
        return self.output(inputs, actions[0])

    def cache(self, inputs, keep=None):
        keep = np.ones((1, 1), dtype=bool) if keep is None else keep
        return self.prefix(self.batch([inputs]), jnp.asarray(keep))

    def infer_baseline20(self, obs):
        noise, rng = self.draw()
        inputs = self.prepare(obs)
        actions = self.policy._sample_actions(rng, self.batch([inputs]), noise=noise, num_steps=20)
        return self.output(inputs, actions[0])

    def infer_opg(self, obs, base, gamma):
        noise, rng = self.draw()
        inputs = self.prepare(obs)
        pair = self.batch([inputs, self.null_inputs(obs, inputs, base)])
        return self.output(inputs, self.opg(rng, pair, noise, jnp.float32(gamma))[0])

    def infer_va(self, obs, scale):
        noise, rng = self.draw()
        inputs = self.prepare(obs)
        actions = self.sample(inputs, noise, rng)
        va_actions = self.sample_va(obs, noise, rng)
        return self.output(inputs, va_actions + scale * (actions - va_actions))

    def sample_va(self, obs, noise, rng):
        inputs = self.va._input_transform(dict(obs))
        inputs = {**inputs, "tokenized_prompt": np.zeros_like(inputs["tokenized_prompt"]),
                  "tokenized_prompt_mask": np.zeros_like(inputs["tokenized_prompt_mask"])}
        actions = self.va._sample_actions(rng, self.batch([inputs]), **{**self.va._sample_kwargs, "noise": noise})
        return np.asarray(actions[0])

    def habit(self, obs):
        scene = self.scene(obs)
        suite = scene["suite"].replace("libero_cf_", "libero_")
        candidates = V2["candidates"][suite]
        inputs = self.prepare(obs)
        reference = (super().null_inputs(obs, inputs, "mask") if SELFNEG["reference"] == "mask"
                     else self.prepare(obs, scene["nulls"]["generic"]))
        branches = [reference, *[self.prepare(obs, c) for c in candidates]]
        model = self.policy._model
        noise = jax.random.normal(jax.random.key(11), (1, model.action_horizon, model.action_dim))
        chunks = np.asarray(self.policy._sample_actions(
            jax.random.key(0), self.batch(branches), noise=jnp.repeat(noise, len(branches), axis=0)))
        index, gaps = nearest(chunks[0], chunks[1:], SELFNEG["steps"])
        print(f"selfneg habit: {candidates[index]!r} gap {gaps[index]:.3f} for {obs['prompt']!r}", flush=True)
        return candidates[index]

    def infer_selfneg(self, obs, scale):
        memo = self.track(obs, "selfneg")
        if "habit" not in memo:
            memo["habit"] = self.habit(obs)
        if memo["habit"] == str(obs["prompt"]):
            return super().infer(obs, "none", 1.0)
        return super().infer(obs, "selfneg-step", scale)

    def infer_did(self, obs, scale):
        generic = self.scene(obs)["nulls"]["generic"]
        empty = empty_obs(obs)
        branches = [self.prepare(obs), self.prepare(obs, generic), self.prepare(empty), self.prepare(empty, generic)]
        return self.infer_combo(branches, did_coef(scale))

    def mates(self, obs):
        scene = self.scene(obs)
        prompts = [f"pick up the {o} and place it in the basket" for o in scene["spot_mates"]]
        return [p for p in prompts if p != str(obs["prompt"])]

    def infer_spotmean(self, obs, scale):
        mates = self.mates(obs)
        branches = [self.prepare(obs), *[self.prepare(obs, p) for p in mates]]
        return self.infer_combo(branches, mean_coef(scale, len(mates)))

    def infer_spotcentroid(self, obs, scale):
        inputs = self.prepare(obs)
        caches = [self.cache(self.prepare(obs, p)) for p in self.mates(obs)]
        lengths = [int(c["len"][0]) for c in caches]
        mode = max(sorted(set(lengths)), key=lengths.count)
        centroid = kv_tools.mean_cache([c for c, n in zip(caches, lengths) if n == mode])
        return self.infer_caches(inputs, [self.cache(inputs), centroid], cfg_coef(scale))

    def infer_route(self, obs, route, scale):
        inputs = self.prepare(obs)
        cond = self.cache(inputs)
        negative = self.cache(self.null_inputs(obs, inputs, "negative"))
        layout = kv_tools.token_layout(cond["mask"].shape[1])
        tokens = kv_tools.token_mask(layout["image" if route == "routeimg" else "text"], cond["mask"].shape[1])
        null = kv_tools.splice(cond, negative, tokens, np.ones(cond["k"].shape[0], dtype=bool))
        return self.infer_caches(inputs, [cond, null], cfg_coef(scale))

    def infer_patchmask(self, obs, kind, scale):
        inputs = self.prepare(obs)
        cond = self.cache(inputs)
        if kind == "segmask":
            keep = kv_tools.keep_from_patches(obs["observation/instructed_patches"], num_tokens=cond["mask"].shape[1])
        else:
            generic = self.cache(self.prepare(obs, self.scene(obs)["nulls"]["generic"]))
            keep = kv_tools.mask_patches(kv_tools.binding_map(cond, generic), BIND_PATCHES,
                                         num_tokens=cond["mask"].shape[1])
        return self.infer_caches(inputs, [cond, self.cache(inputs, keep)], cfg_coef(scale))

    def infer(self, obs, null, scale):
        kind, base, k = parse(null, scale)
        if kind == "old":
            return super().infer(obs, null, scale)
        if kind == "prompt":
            return super().infer({**obs, "prompt": self.null_prompt(obs, base)}, "none", 1.0)
        if kind == "baseline20":
            return self.infer_baseline20(obs)
        if kind == "va":
            return self.infer_va(obs, scale)
        if kind == "opg":
            return self.infer_opg(obs, base, scale)
        if kind == "gate":
            if gate_is_open(self.track(obs, null), obs["observation/state"]):
                return super().infer(obs, f"{base}-step", scale)
            return super().infer(obs, "none", 1.0)
        if kind == "step":
            return super().infer(obs, null, scale)
        if kind == "objev":
            return super().infer(obs, "objev-step", scale)
        if kind == "selfneg":
            return self.infer_selfneg(obs, scale)
        if kind == "did":
            return self.infer_did(obs, scale)
        if kind == "spotmean":
            return self.infer_spotmean(obs, scale)
        if kind == "spotcentroid":
            return self.infer_spotcentroid(obs, scale)
        if kind in ("routeimg", "routetxt"):
            return self.infer_route(obs, kind, scale)
        return self.infer_patchmask(obs, kind, scale)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True,
                        help="port:null:scale; old nulls as in serve_all.py, new nulls: "
                             f"{'/'.join(PROMPT_ONLY)} and baseline20 (scale 1), <n>-step[<k>] and <n>-gate and "
                             f"opg<n> with <n> in {'/'.join(PROMPT_NULLS)} or an old null, va, and "
                             f"<n>-step with <n> in {'/'.join([*STEP_NULLS, *COMBO_NULLS, *CACHE_NULLS])}")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, scale in jobs:
        parse(null, scale)
    asyncio.run(serve(Pi05Multi(va=any(null == "va" for _, null, _ in jobs)), jobs))


if __name__ == "__main__":
    main()
