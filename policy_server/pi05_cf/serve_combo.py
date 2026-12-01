import argparse
import asyncio
import collections
import os
import re

import jax.numpy as jnp
import numpy as np

import serve_steer
import resid_fast
from serve_cfgpp import effective_scale
from serve_multi import GATE_OPENING, check_coef, gate_is_open, opening
from serve_pool import Pi05Pool, serve
from serve_steer import FILTERS, IMAGE_TOKENS, STEPS

GATES = ("gate", "open")
VELOCITY_NEGATIVES = ("vplain", "vgen", "vanti")
TABLES = ("const", "pp", "int")
Combo = collections.namedtuple("Combo", "base layer filt gate arg hybrid table negative")


def parse(null):
    parts = null.split(".")
    core = serve_steer.parse(".".join(parts[:3] + [part for part in parts[3:] if part in FILTERS]))
    gate, arg, hybrid, table, negative = None, None, None, "const", "target"
    for part in parts[3:]:
        timed = re.fullmatch(r"(rel|first)(\d+)", part)
        mixed = re.fullmatch(r"hyb(pp|int)?(\d+)", part)
        if part in FILTERS:
            continue
        if part in GATES:
            gate = part
        elif timed:
            gate, arg = timed.group(1), int(timed.group(2))
        elif mixed:
            hybrid, table = int(mixed.group(2)) / 100, mixed.group(1) or "const"
        elif part in VELOCITY_NEGATIVES:
            negative = part
        else:
            raise ValueError(f"unknown option {part!r} in {null!r}")
    if negative != "target" and hybrid is None:
        raise ValueError(f"{negative} needs a hyb option in {null!r}")
    return Combo(core.base, core.layer, core.filt, gate, arg, hybrid, table, negative)


def strengths(table, value, steps=STEPS):
    index = np.arange(steps)
    if table == "const":
        w = np.full(steps, float(value))
    elif table == "pp":
        w = np.array([effective_scale(value, 1.0 - i / steps, -1.0 / steps) for i in index])
    elif table == "int":
        w = np.where((index > 0) & (index < steps - 1), float(value), 1.0)
    else:
        raise ValueError(f"unknown strength table {table!r}")
    return check_coef(np.stack([w, 1.0 - w], axis=1))


def steering_on(spec, memo, state):
    state = np.asarray(state, dtype=np.float64)
    if spec.gate is None:
        return True
    if spec.gate == "gate":
        return gate_is_open(memo, state)
    if spec.gate == "open":
        return opening(state) >= GATE_OPENING
    memo["calls"] = memo.get("calls", 0) + 1
    late = state[2] < spec.arg / 100 if spec.gate == "rel" else memo["calls"] > spec.arg
    if late or opening(state) < GATE_OPENING:
        memo["released"] = True
    return not memo.get("released", False)


class Pi05Combo(Pi05Pool):
    def __init__(self):
        super().__init__()
        self.fast = resid_fast.Fast(self.tool) if os.environ.get("STEER_FAST") == "1" else None
        print(f"fast path {'on' if self.fast else 'off'}", flush=True)

    def lowers(self, obs, prompts, layer):
        return {prompt: (prefix, self.fast.lower(prefix, layer))
                for prompt in prompts for prefix in [self.tool.prefix([self.prepare(obs, prompt)])]}

    def fast_gap(self, mine, theirs, layer):
        total = sum(lower["state"].astype(jnp.float32) for _, lower in theirs.values())
        gap = mine["state"].astype(jnp.float32) - total / len(theirs)
        mask = jnp.zeros((1, gap.shape[1], 1), dtype=jnp.float32).at[:, :IMAGE_TOKENS].set(1.0)
        return gap * mask

    def velocity_negative(self, obs, spec, prefix, gap, scale, mine=None, theirs=None):
        if spec.negative == "vplain":
            return self.fast.cache(prefix, mine, spec.layer) if self.fast else self.tool.states(prefix)[0]
        if spec.negative == "vanti":
            if self.fast:
                return self.fast.cache(prefix, mine, spec.layer, -scale * gap)
            return self.tool.states(prefix, delta=-scale * gap, layer=spec.layer)[0]
        prompt = self.other_prompt(obs, "generic" if spec.negative == "vgen" else "negative")
        if theirs and prompt in theirs:
            return self.fast.cache(*theirs[prompt], spec.layer)
        return self.cache(self.prepare(obs, prompt))

    def plan(self, obs, spec, scale, memo):
        inputs = self.prepare(obs)
        prefix = self.tool.prefix([inputs])
        prompts = self.others(obs, inputs, spec, memo, prefix)
        mine, theirs = None, None
        if self.fast:
            mine, theirs = self.fast.lower(prefix, spec.layer), self.lowers(obs, prompts, spec.layer)
            gap = self.filtered(obs, self.fast_gap(mine, theirs, spec.layer), spec)
        else:
            gap = self.filtered(obs, self.gap(obs, prefix, prompts, spec.layer), spec)
        if spec.base == "adapt":
            scale = scale * self.level(obs, inputs, prefix, gap, spec, scale, memo)
        if self.fast:
            cache = self.fast.cache(prefix, mine, spec.layer, scale * gap)
        else:
            cache, _ = self.tool.states(prefix, delta=scale * gap, layer=spec.layer)
        if spec.hybrid is None:
            return inputs, [cache], np.ones((STEPS, 1), dtype=np.float32)
        negative = self.velocity_negative(obs, spec, prefix, gap, scale, mine, theirs)
        return inputs, [cache, negative], strengths(spec.table, spec.hybrid)

    def infer(self, obs, null, scale):
        if not null.startswith("s."):
            return super().infer(obs, null, scale)
        spec = parse(null)
        memo = self.track(obs, null)
        if not steering_on(spec, memo, obs["observation/state"]):
            return super().infer(obs, "none", 1.0)
        inputs, caches, coef = self.plan(obs, spec, scale, memo)
        return self.infer_caches(inputs, caches, coef)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True,
                        help="port:null:scale; as serve_steer.py, plus the options open, rel<cm>, first<calls>, "
                             "hyb<percent>, hybpp<percent>, hybint<percent>, vplain, vgen, vanti")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        if null.startswith("s."):
            parse(null)
    asyncio.run(serve(Pi05Combo(), jobs, args.host))


if __name__ == "__main__":
    main()
