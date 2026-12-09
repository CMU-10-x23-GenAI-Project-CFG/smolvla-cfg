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
import serve_tier2
from serve_cfgpp import effective_scale
from serve_multi import check_coef, gate_is_open
from serve_pool import serve
from serve_steer import STEPS

TRANSLATION = 3
SCHEDULES = ("const", "int", "ramp", "bell")
Extra = collections.namedtuple("Extra", "unsure trans table table_arg decay")
VelocityPlus = collections.namedtuple("VelocityPlus", "kind sampler gate schedule last first steps trans gamma draws ratio")


def schedule(name, w, steps=STEPS, gamma=1.0, last=None, first=None):
    index = np.arange(steps)
    time = 1.0 - index / steps
    if name == "const":
        out = np.full(steps, float(w))
    elif name == "int":
        out = np.where((index > 0) & (index < steps - 1), float(w), 1.0)
    elif name == "ramp":
        out = 1.0 + float(w) * (1.0 - time) ** gamma
    elif name == "bell":
        out = np.array([effective_scale(w, t, -1.0 / steps) for t in time])
    else:
        raise ValueError(f"unknown schedule {name!r}")
    if last is not None:
        out = np.where(index >= steps - last, out, 1.0)
    if first is not None:
        out = np.where(index < first, out, 1.0)
    return out


def coef_of(weights):
    return check_coef(np.stack([weights, 1.0 - weights], axis=1))


def parse_steer(null):
    parts = null.split(".")
    keep, extra = [], dict(unsure=False, trans=False, table=None, table_arg=None, decay=None)
    for part in parts:
        table = re.fullmatch(r"t(first|last)(\d+)", part)
        decay = re.fullmatch(r"decay(\d+)", part)
        if part == "unsure":
            extra["unsure"] = True
        elif part == "trans":
            extra["trans"] = True
        elif part == "tramp":
            extra["table"] = "ramp"
        elif table:
            extra["table"], extra["table_arg"] = table.group(1), int(table.group(2))
        elif decay and int(decay.group(1)) > 0:
            extra["decay"] = int(decay.group(1))
        else:
            keep.append(part)
    spec = serve_tier2.parse(".".join(keep))
    if (extra["trans"] or extra["table"]) and spec.hybrid is None:
        raise ValueError(f"trans and t-tables need a hyb option in {null!r}")
    if (extra["trans"] or extra["table"]) and spec.table != "const":
        raise ValueError(f"trans and t-tables replace the hybrid table in {null!r}")
    if extra["trans"] and extra["table"]:
        raise ValueError(f"trans and a t-table cannot be combined in {null!r}")
    return spec, Extra(**extra)


def parse_velocity(null):
    parts = null.split(".")
    if len(parts) < 3 or parts[0] != "v" or parts[1] not in (*serve_tier2.VELOCITY_KINDS, "same"):
        raise ValueError(f"unknown velocity config {null!r}")
    if parts[2] not in serve_tier2.VELOCITY_SAMPLERS:
        raise ValueError(f"unknown sampler in {null!r}")
    f = dict(kind=parts[1], sampler=parts[2], gate=False, schedule="const", last=None, first=None, steps=STEPS,
             trans=False, gamma=1.0, draws=4, ratio=0.3)
    for part in parts[3:]:
        number = re.fullmatch(r"(last|first|n|g|k|r)(\d+)", part)
        if part == "gate":
            f["gate"] = True
        elif part in SCHEDULES:
            f["schedule"] = part
        elif part == "trans":
            f["trans"] = True
        elif number:
            key, value = number.group(1), int(number.group(2))
            if key in ("last", "first"):
                f[key] = value
            elif key == "n":
                f["steps"] = value
            elif key == "g":
                f["gamma"] = value / 10
            elif key == "k":
                f["draws"] = value
            else:
                f["ratio"] = value / 100
        else:
            raise ValueError(f"unknown option {part!r} in {null!r}")
    shaped = f["schedule"] != "const" or f["last"] or f["first"] or f["trans"]
    if shaped and f["sampler"] != "cfg":
        raise ValueError(f"schedules, last/first and trans are for the cfg sampler in {null!r}")
    if f["kind"] == "same" and f["sampler"] != "acfg":
        raise ValueError(f"the same-prompt negative only makes sense with acfg in {null!r}")
    return VelocityPlus(**f)


def masked_cfg(self, rng, observation, cache, noise, ws, dims):
    from openpi.models import model as _model

    observation = _model.preprocess_observation(None, observation, train=False)
    steps = ws.shape[0]
    dt = -1.0 / steps
    mask = (jnp.arange(noise.shape[-1]) < dims)[None, None, :]
    x = noise.astype(jnp.float32)
    for i in range(steps):
        time = 1.0 - i / steps
        v = samplers_cache.velocity(self, observation, cache, jnp.concatenate([x, x], axis=0), time)
        vc, vn = v[:1], v[1:]
        x = x + dt * (vc + (ws[i] - 1.0) * (vc - vn) * mask)
    return x


def check(null):
    if null.startswith("s."):
        return parse_steer(null)
    if null.startswith("v."):
        return parse_velocity(null)
    return serve_tier2.check(null)


class Pi05Tier3(serve_tier2.Pi05Tier2):
    def __init__(self):
        super().__init__()
        seed = os.environ.get("POLICY_SEED")
        if seed:
            self.rng = jax.random.key(int(seed))
        print(f"policy seed {seed or 7}", flush=True)
        model = self.policy._model
        self.masked = nnx_utils.module_jit(types.MethodType(masked_cfg, model), static_argnames=("dims",))

    def infer_masked(self, inputs, caches, weights):
        noise, rng = self.draw()
        x = self.masked(rng, self.batch([inputs]), kv_tools.stack_caches(caches), noise,
                        jnp.asarray(weights, dtype=jnp.float32), dims=TRANSLATION)
        return self.output(inputs, x[0])

    def infer_sampler_plus(self, inputs, caches, w, spec):
        noise, rng = self.draw()
        x = self.sampler(rng, self.batch([inputs]), kv_tools.stack_caches(caches), noise,
                         jnp.full((spec.steps,), w, dtype=jnp.float32), method=spec.sampler, gamma=spec.gamma,
                         draws=spec.draws, ratio=spec.ratio, num_steps=spec.steps)
        return self.output(inputs, x[0])

    def run_velocity_plus(self, obs, spec, scale):
        inputs = self.prepare(obs)
        cond = self.cache(inputs)
        negative = cond if spec.kind == "same" else self.velocity_cache(obs, inputs, spec.kind)
        caches = [cond, negative]
        if spec.sampler in ("cfg", "pp"):
            name = "bell" if spec.sampler == "pp" else spec.schedule
            weights = schedule(name, scale, spec.steps, spec.gamma, spec.last, spec.first)
            if spec.trans:
                return self.infer_masked(inputs, caches, weights)
            return self.infer_caches(inputs, caches, coef_of(weights))
        return self.infer_sampler_plus(inputs, caches, scale, spec)

    def unsure(self, obs, inputs, prefix):
        plain, _ = self.tool.states(prefix)
        heading = self.heading(obs, self.plans(inputs, [plain])[0])
        return heading != self.target_name(obs), plain

    def run_steer_plus(self, obs, spec, extra, scale, memo):
        inputs = self.prepare(obs)
        prefix = self.tool.prefix([inputs])
        if extra.unsure:
            needed, plain = self.unsure(obs, inputs, prefix)
            if not needed:
                return self.infer_caches(inputs, [plain], np.ones((STEPS, 1), dtype=np.float32))
        if extra.decay:
            memo["calls"] = memo.get("calls", 0) + 1
            scale = scale * max(0.0, 1.0 - (memo["calls"] - 1) / extra.decay)
        scale = self.scaled(obs, inputs, prefix, spec, scale, memo)
        cache = self.steered(obs, inputs, prefix, spec, scale, memo)
        if spec.hybrid is None:
            return self.infer_caches(inputs, [cache], np.ones((STEPS, 1), dtype=np.float32))
        negative = self.velocity_negative_cache(obs, inputs, prefix, spec, scale, memo)
        if extra.trans:
            return self.infer_masked(inputs, [cache, negative], schedule("const", spec.hybrid))
        if extra.table == "ramp":
            return self.infer_caches(inputs, [cache, negative], coef_of(schedule("ramp", spec.hybrid - 1.0)))
        if extra.table:
            key = "last" if extra.table == "last" else "first"
            weights = schedule("const", spec.hybrid, **{key: extra.table_arg})
            return self.infer_caches(inputs, [cache, negative], coef_of(weights))
        if spec.table in samplers_cache.METHODS:
            return self.infer_sampler(inputs, [cache, negative], spec.hybrid, spec.table)
        return self.infer_caches(inputs, [cache, negative], serve_tier2.strengths(spec.table, spec.hybrid))

    def infer(self, obs, null, scale):
        if null.startswith("v."):
            spec = parse_velocity(null)
            if spec.gate and not gate_is_open(self.track(obs, null), obs["observation/state"]):
                return serve_tier2.Pi05Combo.infer(self, obs, "none", 1.0)
            return self.run_velocity_plus(obs, spec, scale)
        if null.startswith("s."):
            spec, extra = parse_steer(null)
            memo = self.track(obs, null)
            if not serve_tier2.steering_on(spec, memo, obs["observation/state"]):
                return serve_tier2.Pi05Combo.infer(self, obs, "none", 1.0)
            return self.run_steer_plus(obs, spec, extra, scale, memo)
        return super().infer(obs, null, scale)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True,
                        help="port:null:scale; as serve_tier2.py plus steering options unsure, trans, tramp, "
                             "tfirst<k>, tlast<k>, decay<calls>; velocity arms v.<kind|same>.<sampler>[.gate]"
                             "[.int|.ramp|.bell][.last<k>][.first<k>][.n<steps>][.trans][.g<10*gamma>][.k<draws>]"
                             "[.r<pct>]; POLICY_SEED sets the noise seed")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        check(null)
    asyncio.run(serve(Pi05Tier3(), jobs, args.host))


if __name__ == "__main__":
    main()
