import argparse
import asyncio
import collections
import os
import re
import types

import jax
import jax.numpy as jnp
import numpy as np
from openpi.shared import nnx_utils

import kv_tools
import samplers_cache
import steer_ops
from serve_combo import GATES, VELOCITY_NEGATIVES, Pi05Combo, steering_on, strengths
from serve_multi import (BIND_PATCHES, CACHE_NULLS, COMBO_NULLS, PROMPTS, STEP_NULLS, cfg_coef, cfgpp_coef,
                         empty_obs, gate_is_open)
from serve_pool import serve
from serve_step import CONTROLS
from serve_steer import BASES, FILTERS, IMAGE_TOKENS, SPOTS, STEPS, TRAINED, instruction

import resid  # noqa: E402
import resid_fast  # noqa: E402
import resid_more  # noqa: E402

NEW_BASES = ("mask", "empty", "did", "objev", "own", "negown", "genown", "absame", "spotc", "selfspot", "negation",
             "para", "wrong", "abother", "rand", "shuf")
TOKEN_SETS = ("base", "wrist", "imgtxt")
TABLE_SAMPLERS = ("pp", "int")
VELOCITY_KINDS = ("negative", "generic", "negation", "paraphrase", "wrong", "empty", "absentsame1", "absentother1",
                  "oov", "mask", "segmask", "bindmask", "objev")
VELOCITY_SAMPLERS = ("cfg", "pp", *samplers_cache.METHODS)
GATED_OLD = (*STEP_NULLS, *COMBO_NULLS, *CACHE_NULLS)
Spec = collections.namedtuple("Spec", "base layer filt gate arg hybrid table negative norm stage stage_layer tokens top "
                                      "patches orth fast")
Velocity = collections.namedtuple("Velocity", "kind sampler gate")


def parse(null):
    parts = null.split(".")
    if len(parts) < 3 or parts[0] != "s" or parts[1] not in (*BASES, *NEW_BASES) or not re.fullmatch(r"L\d+", parts[2]):
        raise ValueError(f"unknown steering config {null!r}")
    layer = int(parts[2][1:])
    if layer >= resid.DEPTH:
        raise ValueError(f"layer {layer} out of range in {null!r}")
    f = dict(base=parts[1], layer=layer, filt=None, gate=None, arg=None, hybrid=None, table="const", negative="target",
             norm=False, stage=None, stage_layer=None, tokens="image", top=None, patches=None, orth=False, fast=False)
    for part in parts[3:]:
        timed = re.fullmatch(r"(rel|first)(\d+)", part)
        mixed = re.fullmatch(r"hyb(pp|int|rpp|acfg|opg)?(\d+)", part)
        staged = re.fullmatch(r"(two|ml)(\d+)", part)
        top = re.fullmatch(r"top(\d+)", part)
        bind = re.fullmatch(r"bind(\d+)", part)
        if part in FILTERS:
            f["filt"] = part
        elif part in GATES:
            f["gate"] = part
        elif timed:
            f["gate"], f["arg"] = timed.group(1), int(timed.group(2))
        elif mixed:
            f["hybrid"], f["table"] = int(mixed.group(2)) / 100, mixed.group(1) or "const"
        elif part in VELOCITY_NEGATIVES:
            f["negative"] = part
        elif part == "np":
            f["norm"] = True
        elif staged:
            f["stage"], f["stage_layer"] = staged.group(1), int(staged.group(2))
        elif part in TOKEN_SETS:
            f["tokens"] = part
        elif top and 0 < int(top.group(1)) <= 100:
            f["top"] = int(top.group(1)) / 100
        elif bind and int(bind.group(1)) > 0:
            f["patches"] = ("bind", int(bind.group(1)))
        elif part == "seg":
            f["patches"] = ("seg", None)
        elif part == "orth":
            f["orth"] = True
        elif part == "fast":
            f["fast"] = True
        else:
            raise ValueError(f"unknown option {part!r} in {null!r}")
    if f["negative"] != "target" and f["hybrid"] is None:
        raise ValueError(f"{f['negative']} needs a hyb option in {null!r}")
    if f["stage"] and not f["stage_layer"] < layer:
        raise ValueError(f"the first stage must sit below layer {layer} in {null!r}")
    if f["base"] in ("did", "objev", "rand", "shuf") and (f["stage"] or f["orth"]):
        raise ValueError(f"{f['base']} does not take stages or orth in {null!r}")
    if f["patches"] and f["tokens"] != "image":
        raise ValueError(f"patches and a token set cannot be combined in {null!r}")
    return Spec(**f)


def parse_velocity(null):
    parts = null.split(".")
    if len(parts) not in (3, 4) or parts[0] != "v" or parts[1] not in VELOCITY_KINDS or parts[2] not in VELOCITY_SAMPLERS:
        raise ValueError(f"unknown velocity config {null!r}")
    if len(parts) == 4 and parts[3] != "gate":
        raise ValueError(f"unknown option {parts[3]!r} in {null!r}")
    return Velocity(parts[1], parts[2], len(parts) == 4)


def gated_old(null):
    base, sep, rest = null.partition("-gate")
    return base if sep and not rest and base in GATED_OLD else None


def check(null):
    if null.startswith("s."):
        return parse(null)
    if null.startswith("v."):
        return parse_velocity(null)
    return None


class Pi05Tier2(Pi05Combo):
    def __init__(self):
        super().__init__()
        model = self.policy._model
        self.verified = os.environ.get("STEER_FAST") == "1"
        self.fast = self.fast or resid_fast.Fast(self.tool)
        self.more = resid_more.More(self.tool, self.fast)
        self.sampler = nnx_utils.module_jit(types.MethodType(samplers_cache.guided_from_caches, model),
                                            static_argnames=("method", "gamma", "draws", "ratio", "num_steps"))
        self.direction = None
        self.shuffle = None

    def scene_entry(self, obs):
        return self.scene(obs)

    def prompt_of(self, obs, kind):
        prompt = str(obs["prompt"])
        if kind == "negation":
            return PROMPTS["negation"][prompt]
        if kind in ("paraphrase", "wrong", "empty"):
            return CONTROLS[prompt][kind]
        return self.other_prompt(obs, kind)

    def spot_prompts(self, obs, names):
        return [instruction(name) for name in names] or [self.other_prompt(obs, "generic")]

    def habit_spot(self, obs, inputs, prefix, memo):
        if "habit" not in memo:
            plain, _ = self.tool.states(prefix)
            memo["habit"] = self.heading(obs, self.plans(inputs, [plain])[0])
            print(f"habit {memo['habit']} for {self.target_name(obs)}", flush=True)
        positions = self.scene_entry(obs)["positions"]
        return steer_ops.nearest_spot(SPOTS, positions[memo["habit"]]), memo["habit"]

    def contrast_inputs(self, obs, inputs, spec, memo, prefix):
        base, name = spec.base, self.target_name(obs)
        if base in BASES:
            return [self.prepare(obs, p) for p in self.others(obs, inputs, spec, memo, prefix)]
        if base == "mask":
            return [self.null_inputs(obs, inputs, "mask")]
        if base == "empty":
            return [self.prepare(obs, "")]
        scene = self.scene_entry(obs)
        own = steer_ops.own_names(TRAINED, name, scene.get("objects", {}))
        if base == "own":
            prompts = self.spot_prompts(obs, own)
        elif base == "negown":
            prompts = [self.other_prompt(obs, "negative"), *[instruction(n) for n in own]]
        elif base == "genown":
            prompts = [self.other_prompt(obs, "generic"), *[instruction(n) for n in own]]
        elif base == "absame":
            prompts = [self.other_prompt(obs, "absentsame1")]
        elif base == "abother":
            prompts = [self.other_prompt(obs, "absentother1")]
        elif base == "spotc":
            prompts = self.spot_prompts(obs, [n for n in scene["spot_mates"] if n != name])
        elif base == "selfspot":
            spot, habit = self.habit_spot(obs, inputs, prefix, memo)
            names = [] if habit == name else steer_ops.spot_names(TRAINED, spot, {name})
            prompts = self.spot_prompts(obs, names)
        elif base in ("negation", "para", "wrong"):
            prompts = [self.prompt_of(obs, {"para": "paraphrase"}.get(base, base))]
        else:
            raise ValueError(base)
        return [self.prepare(obs, p) for p in prompts]

    def state_at(self, inputs, layer):
        return self.fast.lower(self.tool.prefix([inputs]), layer)["state"].astype(jnp.float32)

    def raw_gap(self, obs, inputs, prefix, mine, spec, memo, layer):
        own = mine["state"].astype(jnp.float32)
        if spec.base == "did":
            generic = self.other_prompt(obs, "generic")
            empty = empty_obs(obs)
            gap = (own - self.state_at(self.prepare(obs, generic), layer)) - (
                self.state_at(self.prepare(empty), layer) - self.state_at(self.prepare(empty, generic), layer))
            return gap, None
        if spec.base == "objev":
            return own - self.state_at(self.prepare(empty_obs(obs)), layer), None
        if spec.base in ("rand", "shuf"):
            gap = own - self.state_at(self.prepare(obs, self.other_prompt(obs, "negative")), layer)
            if spec.base == "rand":
                if self.direction is None:
                    self.direction = jax.random.normal(jax.random.key(0), gap.shape, dtype=jnp.float32)
                return steer_ops.match_norms(self.direction, gap), None
            if self.shuffle is None:
                self.shuffle = jnp.asarray(steer_ops.camera_permutation(gap.shape[1]))
            return gap[:, self.shuffle], None
        theirs = [self.state_at(x, layer) for x in self.contrast_inputs(obs, inputs, spec, memo, prefix)]
        reference = sum(theirs) / len(theirs)
        return own - reference, reference

    def tokens(self, obs, inputs, spec, gap):
        count = gap.shape[1]
        allowed = steer_ops.token_set(spec.tokens, count) if spec.tokens != "image" else np.arange(count) < IMAGE_TOKENS
        if spec.patches and spec.patches[0] == "seg":
            allowed = ~kv_tools.keep_from_patches(obs["observation/instructed_patches"], num_tokens=count)[0]
        elif spec.patches:
            cond = self.cache(inputs)
            generic = self.cache(self.prepare(obs, self.other_prompt(obs, "generic")))
            allowed = ~kv_tools.mask_patches(kv_tools.binding_map(cond, generic), spec.patches[1], num_tokens=count)[0]
        if spec.top:
            allowed = steer_ops.top_tokens(gap, allowed, spec.top)
        return allowed

    def delta(self, obs, inputs, prefix, mine, spec, scale, memo, layer):
        gap, reference = self.raw_gap(obs, inputs, prefix, mine, spec, memo, layer)
        gap = self.filtered(obs, gap, spec)
        allowed = self.tokens(obs, inputs, spec, gap)
        delta = scale * gap * jnp.asarray(allowed, dtype=jnp.float32)[None, :, None]
        if spec.orth:
            delta = steer_ops.orthogonal(delta, reference) * jnp.asarray(allowed, dtype=jnp.float32)[None, :, None]
        return delta, allowed

    def moved(self, state, delta, allowed, spec):
        out = state + delta.astype(state.dtype)
        return steer_ops.renorm(state, out, allowed) if spec.norm else out

    def needs_fast(self, spec):
        return self.verified or spec.fast or spec.norm or spec.stage is not None

    def steered(self, obs, inputs, prefix, spec, scale, memo, sign=1.0):
        mine = self.fast.lower(prefix, spec.layer)
        if spec.stage is None:
            delta, allowed = self.delta(obs, inputs, prefix, mine, spec, sign * scale, memo, spec.layer)
            if not self.needs_fast(spec):
                return self.tool.states(prefix, delta=delta, layer=spec.layer)[0]
            return self.more.finish(prefix, [mine], self.moved(mine["state"], delta, allowed, spec), spec.layer)
        first = self.fast.lower(prefix, spec.stage_layer)
        part = 0.5 if spec.stage == "ml" else 1.0
        delta_first, allowed_first = self.delta(obs, inputs, prefix, first, spec, sign * scale * part, memo,
                                                spec.stage_layer)
        if spec.stage == "ml":
            delta_second, allowed_second = self.delta(obs, inputs, prefix, mine, spec, sign * scale * part, memo,
                                                      spec.layer)

            def second(state):
                return self.moved(state, delta_second, allowed_second, spec)
        else:
            def second(state):
                fresh, allowed = self.delta(obs, inputs, prefix, {"state": state}, spec, sign * scale, memo,
                                            spec.layer)
                return self.moved(state, fresh, allowed, spec)
        start = self.moved(first["state"], delta_first, allowed_first, spec) - first["state"]
        return self.more.two_layers(prefix, first, spec.stage_layer, spec.layer, start, second)

    def plain(self, prefix, spec):
        if not self.needs_fast(spec):
            return self.tool.states(prefix)[0]
        lower = self.fast.lower(prefix, spec.layer)
        return self.more.finish(prefix, [lower], lower["state"], spec.layer)

    def velocity_negative_cache(self, obs, inputs, prefix, spec, scale, memo):
        if spec.negative == "vplain":
            return self.plain(prefix, spec)
        if spec.negative == "vanti":
            return self.steered(obs, inputs, prefix, spec, scale, memo, sign=-1.0)
        return self.cache(self.prepare(obs, self.other_prompt(obs, "generic" if spec.negative == "vgen" else "negative")))

    def scaled(self, obs, inputs, prefix, spec, scale, memo):
        if spec.base != "adapt":
            return scale
        gap, _ = self.raw_gap(obs, inputs, prefix, self.fast.lower(prefix, spec.layer), spec, memo, spec.layer)
        return scale * self.level(obs, inputs, prefix, self.filtered(obs, gap, spec), spec, scale, memo)

    def run_spec(self, obs, spec, scale, memo):
        inputs = self.prepare(obs)
        prefix = self.tool.prefix([inputs])
        scale = self.scaled(obs, inputs, prefix, spec, scale, memo)
        cache = self.steered(obs, inputs, prefix, spec, scale, memo)
        if spec.hybrid is None:
            return self.infer_caches(inputs, [cache], np.ones((STEPS, 1), dtype=np.float32))
        negative = self.velocity_negative_cache(obs, inputs, prefix, spec, scale, memo)
        if spec.table in samplers_cache.METHODS:
            return self.infer_sampler(inputs, [cache, negative], spec.hybrid, spec.table)
        return self.infer_caches(inputs, [cache, negative], strengths(spec.table, spec.hybrid))

    def infer_sampler(self, inputs, caches, w, method):
        noise, rng = self.draw()
        x = self.sampler(rng, self.batch([inputs]), kv_tools.stack_caches(caches), noise,
                         jnp.full((STEPS,), w, dtype=jnp.float32), method=method)
        return self.output(inputs, x[0])

    def velocity_cache(self, obs, inputs, kind):
        if kind == "mask":
            return self.cache(self.null_inputs(obs, inputs, "mask"))
        if kind == "objev":
            return self.cache(self.prepare(empty_obs(obs)))
        if kind in ("segmask", "bindmask"):
            cond = self.cache(inputs)
            count = cond["mask"].shape[1]
            if kind == "segmask":
                keep = kv_tools.keep_from_patches(obs["observation/instructed_patches"], num_tokens=count)
            else:
                generic = self.cache(self.prepare(obs, self.other_prompt(obs, "generic")))
                keep = kv_tools.mask_patches(kv_tools.binding_map(cond, generic), BIND_PATCHES, num_tokens=count)
            return self.cache(inputs, keep)
        return self.cache(self.prepare(obs, self.prompt_of(obs, kind)))

    def run_velocity(self, obs, spec, scale):
        inputs = self.prepare(obs)
        caches = [self.cache(inputs), self.velocity_cache(obs, inputs, spec.kind)]
        if spec.sampler == "cfg":
            return self.infer_caches(inputs, caches, cfg_coef(scale))
        if spec.sampler == "pp":
            return self.infer_caches(inputs, caches, cfgpp_coef(scale))
        return self.infer_sampler(inputs, caches, scale, spec.sampler)

    def infer(self, obs, null, scale):
        old = gated_old(null)
        if old:
            if gate_is_open(self.track(obs, null), obs["observation/state"]):
                return super().infer(obs, f"{old}-step", scale)
            return super().infer(obs, "none", 1.0)
        if null.startswith("v."):
            spec = parse_velocity(null)
            if spec.gate and not gate_is_open(self.track(obs, null), obs["observation/state"]):
                return super().infer(obs, "none", 1.0)
            return self.run_velocity(obs, spec, scale)
        if not null.startswith("s."):
            return super().infer(obs, null, scale)
        spec = parse(null)
        memo = self.track(obs, null)
        if not steering_on(spec, memo, obs["observation/state"]):
            return super().infer(obs, "none", 1.0)
        return self.run_spec(obs, spec, scale, memo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True,
                        help="port:null:scale; as serve_combo.py plus the bases "
                             f"{'/'.join(NEW_BASES)}, the options np, two<L>, ml<L>, top<pct>, bind<k>, seg, orth, "
                             f"{'/'.join(TOKEN_SETS)}, hybrpp/hybacfg/hybopg<pct>; v.<kind>.<sampler>[.gate]; "
                             "<old step null>-gate")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        check(null)
    asyncio.run(serve(Pi05Tier2(), jobs, args.host))


if __name__ == "__main__":
    main()
