import argparse
import asyncio
import collections
import pathlib
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "pi05_probe"))

import kv_tools  # noqa: E402
import resid  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402
from serve import serve  # noqa: E402
from serve_multi import TASKS, V2, Pi05Multi, cfg_coef, gate_is_open  # noqa: E402
from serve_step import CONTROLS  # noqa: E402

SPOTS = {name: np.array(xy) for name, xy in V2["spots"].items()}
TRAINED = V2["trained_spot"]
CONCEPTORS = ROOT / "results" / "pi05_probe" / "steer2" / "conceptors.npz"
BASES = ("neg", "gen", "occ", "neg2", "self", "adapt")
FILTERS = ("k1", "k2")
IMAGE_TOKENS = 768
STEPS = 10
PROBE_SEEDS = 4
LEVELS = (1.0, 2.0, 3.0)
Spec = collections.namedtuple("Spec", "base layer filt gate hybrid")


def parse(null):
    parts = null.split(".")
    if len(parts) < 3 or parts[0] != "s" or parts[1] not in BASES or not parts[2][1:].isdigit() or parts[2][0] != "L":
        raise ValueError(f"unknown steering config {null!r}")
    filt, gate, hybrid = None, False, None
    for part in parts[3:]:
        if part in FILTERS:
            filt = part
        elif part == "gate":
            gate = True
        elif part.startswith("hyb") and part[3:].isdigit():
            hybrid = int(part[3:]) / 100
        else:
            raise ValueError(f"unknown option {part!r} in {null!r}")
    layer = int(parts[2][1:])
    if layer >= resid.DEPTH:
        raise ValueError(f"layer {layer} out of range in {null!r}")
    return Spec(parts[1], layer, filt, gate, hybrid)


def instruction(obj):
    return f"pick up the {obj} and place it in the basket"


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Pi05Steer(Pi05Multi):
    def __init__(self):
        super().__init__()
        model = self.policy._model
        self.tool = resid.Resid(self)
        self.groups = nnx_utils.module_jit(types.MethodType(kv_tools.sample_groups, model))
        self.filters = {}
        if CONCEPTORS.exists():
            stored = np.load(CONCEPTORS)
            self.filters = {name: jnp.asarray(stored[name]) for name in FILTERS}
        self.probe_noise = jax.random.normal(jax.random.key(11), (PROBE_SEEDS, model.action_horizon, model.action_dim))

    def other_prompt(self, obs, kind):
        nulls = TASKS.get(str(obs.get("task_key", "")), {}).get("nulls", {})
        return nulls[kind] if kind in nulls else CONTROLS[str(obs["prompt"])][kind]

    def target_name(self, obs):
        return str(obs.get("instructed") or "") or TASKS[str(obs["task_key"])]["instructed"]

    def occupant(self, obs):
        positions = TASKS[str(obs["task_key"])]["positions"]
        spot = SPOTS[TRAINED[self.target_name(obs)]]
        return min(positions, key=lambda name: np.linalg.norm(np.array(positions[name]) - spot))

    def plans(self, inputs, caches):
        count = len(caches)
        index = np.repeat(np.arange(count), PROBE_SEEDS)
        cache = kv_tools.take_caches(kv_tools.stack_caches(caches), index)
        weights = jnp.ones((STEPS, len(index)), dtype=jnp.float32)
        chunks = np.asarray(self.groups(self.batch([inputs]), cache, jnp.tile(self.probe_noise, (count, 1, 1)), weights,
                                        jnp.arange(len(index))))
        raw = np.stack([np.asarray(self.output(inputs, chunk)["actions"]) for chunk in chunks])
        return raw[:, :STEPS, :2].sum(1).reshape(count, PROBE_SEEDS, 2)

    def heading(self, obs, plans):
        positions = TASKS[str(obs["task_key"])]["positions"]
        names = list(positions)
        eef = np.asarray(obs["observation/state"], dtype=np.float64)[:2]
        toward = unit(np.array([positions[name] for name in names]) - eef)
        return names[int((unit(plans) @ toward.T).mean(0).argmax())]

    def others(self, obs, inputs, spec, memo, prefix):
        if spec.base in ("neg", "adapt"):
            return [self.other_prompt(obs, "negative")]
        if spec.base == "gen":
            return [self.other_prompt(obs, "generic")]
        name = self.target_name(obs)
        if spec.base in ("occ", "neg2"):
            negative, occupant = self.other_prompt(obs, "negative"), self.occupant(obs)
            if occupant == name or instruction(occupant) == negative:
                return [negative]
            return [instruction(occupant)] if spec.base == "occ" else [negative, instruction(occupant)]
        if "habit" not in memo:
            plain, _ = self.tool.states(prefix)
            memo["habit"] = self.heading(obs, self.plans(inputs, [plain])[0])
            print(f"habit {memo['habit']} for {name}", flush=True)
        return [self.other_prompt(obs, "generic") if memo["habit"] == name else instruction(memo["habit"])]

    def gap(self, obs, prefix, prompts, layer):
        _, mine = self.tool.states(prefix, taps=(layer,), stop=layer)
        total = None
        for prompt in prompts:
            _, theirs = self.tool.states(self.tool.prefix([self.prepare(obs, prompt)]), taps=(layer,), stop=layer)
            state = theirs[layer].astype(jnp.float32)
            total = state if total is None else total + state
        gap = mine[layer].astype(jnp.float32) - total / len(prompts)
        mask = jnp.zeros((1, gap.shape[1], 1), dtype=jnp.float32).at[:, :IMAGE_TOKENS].set(1.0)
        return gap * mask

    def filtered(self, obs, gap, spec):
        if spec.filt is None:
            return gap
        matrix = self.filters[spec.filt]
        if spec.filt == "k2":
            entry = TASKS.get(str(obs.get("task_key", "")), {})
            matrix = matrix[entry["task_id"] if entry.get("suite") == "libero_cf_object" else -1]
        out = gap @ matrix
        return out * jnp.linalg.norm(gap) / jnp.maximum(jnp.linalg.norm(out), 1e-6)

    def level(self, obs, inputs, prefix, gap, spec, scale, memo):
        if "level" not in memo:
            plain, _ = self.tool.states(prefix)
            caches = [plain] + [self.tool.states(prefix, delta=scale * level * gap, layer=spec.layer)[0] for level in LEVELS]
            plans = self.plans(inputs, caches)
            habit = self.heading(obs, plans[0])
            turned = [level for level, plan in zip(LEVELS, plans[1:]) if self.heading(obs, plan) != habit]
            memo["level"] = LEVELS[0] if habit == self.target_name(obs) else turned[0] if turned else LEVELS[-1]
            print(f"level {memo['level']} habit {habit}", flush=True)
        return memo["level"]

    def plan(self, obs, spec, scale, memo):
        inputs = self.prepare(obs)
        prefix = self.tool.prefix([inputs])
        gap = self.filtered(obs, self.gap(obs, prefix, self.others(obs, inputs, spec, memo, prefix), spec.layer), spec)
        if spec.base == "adapt":
            scale = scale * self.level(obs, inputs, prefix, gap, spec, scale, memo)
        cache, _ = self.tool.states(prefix, delta=scale * gap, layer=spec.layer)
        if spec.hybrid is None:
            return inputs, [cache], np.ones((STEPS, 1), dtype=np.float32)
        negative = self.cache(self.prepare(obs, self.other_prompt(obs, "negative")))
        return inputs, [cache, negative], cfg_coef(spec.hybrid)

    def infer(self, obs, null, scale):
        if not null.startswith("s."):
            return super().infer(obs, null, scale)
        spec = parse(null)
        memo = self.track(obs, null)
        if spec.gate and not gate_is_open(memo, obs["observation/state"]):
            return super().infer(obs, "none", 1.0)
        inputs, caches, coef = self.plan(obs, spec, scale, memo)
        return self.infer_caches(inputs, caches, coef)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True,
                        help="port:null:scale; null is s.<base>.L<layer>[.k1|.k2][.gate][.hyb<percent>] with base in "
                             f"{'/'.join(BASES)}, or any null of serve_multi.py")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        if null.startswith("s."):
            parse(null)
    asyncio.run(serve(Pi05Steer(), jobs))


if __name__ == "__main__":
    main()
