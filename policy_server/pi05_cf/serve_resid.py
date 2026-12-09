import argparse
import asyncio
import pathlib
import sys

import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results" / "pi05_probe"))

import resid  # noqa: E402
from serve import serve  # noqa: E402
from serve_multi import Pi05Multi  # noqa: E402

ARMS = {"residneg": "negative", "residgen": "generic", "residsae": None}
DIRECTIONS = ROOT / "results" / "pi05_probe" / "resid" / "directions.npz"
IMAGE_TOKENS = 768
STEPS = 10


def parse(null):
    for arm in ARMS:
        layer = null[len(arm):]
        if null.startswith(arm) and layer.isdigit() and int(layer) < resid.DEPTH:
            return arm, int(layer)
    raise ValueError(f"unknown steering arm {null!r}")


class Pi05Resid(Pi05Multi):
    def __init__(self):
        super().__init__()
        self.tool = resid.Resid(self)
        self.vectors = dict(np.load(DIRECTIONS)) if DIRECTIONS.exists() else None

    def delta(self, obs, inputs, prefix, arm, layer, scale):
        if arm == "residsae":
            objects = [str(o) for o in self.vectors["objects"]]
            name = str(obs.get("instructed") or "") or self.scene(obs)["instructed"]
            direction = self.vectors[f"seen_dir{layer}"][objects.index(name)]
            return scale * float(self.vectors[f"norm{layer}"]) * direction.reshape(1, 1, -1)
        other = self.tool.prefix([self.null_inputs(obs, inputs, ARMS[arm])])
        _, mine = self.tool.states(prefix, taps=(layer,), stop=layer)
        _, theirs = self.tool.states(other, taps=(layer,), stop=layer)
        gap = np.array(mine[layer].astype(jnp.float32) - theirs[layer].astype(jnp.float32))
        gap[:, IMAGE_TOKENS:] = 0.0
        return scale * gap

    def infer(self, obs, null, scale):
        if null == "none":
            return super().infer(obs, null, scale)
        arm, layer = parse(null)
        inputs = self.prepare(obs)
        prefix = self.tool.prefix([inputs])
        cache, _ = self.tool.states(prefix, delta=self.delta(obs, inputs, prefix, arm, layer, scale), layer=layer)
        return self.infer_caches(inputs, [cache], np.ones((STEPS, 1), dtype=np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True, help="port:arm<layer>:scale, arm in residneg/residgen/residsae")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        if null != "none":
            parse(null)
    asyncio.run(serve(Pi05Resid(), jobs))


if __name__ == "__main__":
    main()
