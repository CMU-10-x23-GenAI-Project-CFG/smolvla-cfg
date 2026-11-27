"""Serve pi0.5 (pi05_libero) with a configurable guided sampler, one guidance spec per port.

    python -m pi05_cf.serve --jobs 8001@method=none 8002@method=cfg,neg=train,w=2

Run from policy_server/ with openpi-cf's venv and PYTHONPATH=<repo>:<repo>/policy_server:<openpi-cf>/src.

Each request may carry, besides the usual LIBERO observation keys:
  suite, task_id  -> used to look up negative prompts (cfgvla.tasks)
  noise_seed      -> initial noise (and A-CFG draws) are a pure function of it, so every method sees the same noise
"""

import argparse
import asyncio
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np
import websockets.asyncio.server as ws_server
from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import config as _config
from openpi_client import msgpack_numpy

from cfgvla import spec as _spec
from cfgvla import tasks as _tasks
from pi05_cf.guided import guided_sample, jit_bound, static_part

OBS_KEYS = ("observation/image", "observation/wrist_image", "observation/state", "prompt")


class Pi05:
    def __init__(self, checkpoint="gs://openpi-assets/checkpoints/pi05_libero"):
        self.policy = policy_config.create_trained_policy(_config.get_config("pi05_libero"), checkpoint)
        self.model = self.policy._model
        self.sample = jit_bound(self.model, guided_sample, static_argnames=("spec",))
        self.fallback_seed = 0

    def inputs(self, obs, prompt=None):
        data = {k: obs[k] for k in OBS_KEYS}
        if prompt is not None:
            data["prompt"] = prompt
        inputs = self.policy._input_transform(data)
        return jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

    def negative_inputs(self, obs, spec, cond_inputs):
        if spec.neg in ("mask",):
            return {**cond_inputs,
                    "tokenized_prompt": jnp.zeros_like(cond_inputs["tokenized_prompt"]),
                    "tokenized_prompt_mask": jnp.zeros_like(cond_inputs["tokenized_prompt_mask"])}
        if spec.neg == "cond":
            return cond_inputs
        prompt = _tasks.negative_prompt(str(obs["suite"]), int(obs["task_id"]), spec.neg)
        return self.inputs(obs, prompt)

    def infer(self, obs, spec):
        start = time.monotonic()
        if "noise_seed" in obs:
            seed = int(obs["noise_seed"])
        else:
            seed, self.fallback_seed = self.fallback_seed, self.fallback_seed + 1
        key = jax.random.key(seed)
        noise_key, rng = jax.random.split(key)
        noise = jax.random.normal(noise_key, (1, self.model.action_horizon, self.model.action_dim))
        cond = self.inputs(obs)
        neg = self.negative_inputs(obs, spec, cond) if spec.needs_negative else cond
        ws = jnp.asarray(spec.weights() if spec.method != "cag" else (spec.w,) * spec.num_steps, dtype=jnp.float32)
        x0 = self.sample(rng, _model.Observation.from_dict(cond), _model.Observation.from_dict(neg), noise, ws,
                         spec=static_part(spec))
        x0 = np.asarray(x0[0])
        out = self.policy._output_transform({"state": np.asarray(cond["state"][0]), "actions": x0})
        return {"actions": out["actions"], "infer_ms": (time.monotonic() - start) * 1000.0}


async def serve(policy, jobs):
    def handler_for(spec):
        async def handler(websocket):
            packer = msgpack_numpy.Packer()
            await websocket.send(packer.pack({"spec": spec.name()}))
            async for message in websocket:
                try:
                    result = policy.infer(msgpack_numpy.unpackb(message), spec)
                except Exception as e:  # report instead of silently killing the episode
                    logging.exception("inference failed")
                    result = {"error": repr(e)}
                await websocket.send(packer.pack(result))

        return handler

    servers = []
    for port, spec in jobs:
        servers.append(await ws_server.serve(handler_for(spec), "0.0.0.0", port, compression=None, max_size=None))
        logging.info("port %d -> %s", port, spec.name())
    await asyncio.gather(*(s.serve_forever() for s in servers))


def parse_jobs(items):
    jobs = []
    for item in items:
        port, text = item.split("@", 1)
        jobs.append((int(port), _spec.parse(text)))
    return jobs


def main():
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", nargs="+", required=True, help="PORT@SPEC")
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    args = parser.parse_args()
    asyncio.run(serve(Pi05(args.checkpoint), parse_jobs(args.jobs)))


if __name__ == "__main__":
    main()
