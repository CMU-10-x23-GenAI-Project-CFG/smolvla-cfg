import argparse
import asyncio
import types

import einops
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.shared import nnx_utils

from serve_base import serve
from serve_step import NULLS, Pi05Step

SUFFIX = "-cfgpp"


def cfgpp_step(x_t, time, dt, v_c, v_n, lam):
    a_lam = x_t - time * (v_n + lam * (v_c - v_n))
    eps_n = x_t + (1.0 - time) * v_n
    time_next = time + dt
    return time_next * eps_n + (1.0 - time_next) * a_lam


def effective_scale(lam, time, dt):
    return lam * time * (1.0 - time - dt) / (-dt)


def cfgpp_sample_actions(self, rng, observation, noise, lam, num_steps=10):
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(
        observation, mask_language_tokens=self.mask_language_tokens, mask_vision_tokens=self.mask_vision_tokens
    )
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def velocity(x_t, time):
        x_b = jnp.broadcast_to(x_t, (batch_size, *x_t.shape[1:]))
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_b, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        return self.action_out_proj(suffix_out[:, -self.action_horizon :])

    def step(carry):
        x_t, time = carry
        v = velocity(x_t, time)
        return cfgpp_step(x_t, time, dt, v[:1], v[1:], lam), time + dt

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0


class Pi05Cfgpp(Pi05Step):
    def __init__(self):
        super().__init__()
        self.cfgpp = nnx_utils.module_jit(types.MethodType(cfgpp_sample_actions, self.policy._model))

    def infer_cfgpp(self, obs, null, lam):
        noise, rng = self.draw()
        inputs = self.prepare(obs)
        null_inputs = self.null_inputs(obs, inputs, null)
        pair = jax.tree.map(lambda c, n: jnp.stack([jnp.asarray(c), jnp.asarray(n)]), inputs, null_inputs)
        actions = self.cfgpp(rng, _model.Observation.from_dict(pair), noise, jnp.float32(lam),
                             **self.policy._sample_kwargs)
        return self.policy._output_transform({"state": np.asarray(inputs["state"]), "actions": np.asarray(actions[0])})

    def infer(self, obs, null, scale):
        if null.endswith(SUFFIX):
            return self.infer_cfgpp(obs, null[: -len(SUFFIX)], scale)
        return super().infer(obs, null, scale)


def main():
    parser = argparse.ArgumentParser()
    nulls = "/".join(NULLS)
    parser.add_argument("--jobs", nargs="+", required=True,
                        help=f"port:null:scale; <n>{SUFFIX} runs CFG++ with scale as lambda, <n> in {nulls}; "
                             "other nulls behave as in serve_step.py")
    args = parser.parse_args()
    jobs = [(int(port), null, float(scale)) for port, null, scale in (job.split(":") for job in args.jobs)]
    for _, null, _ in jobs:
        base = null[: -len(SUFFIX)] if null.endswith(SUFFIX) else null.partition("-step")[0]
        assert null == "none" or base in NULLS, null
    asyncio.run(serve(Pi05Cfgpp(), jobs))


if __name__ == "__main__":
    main()
