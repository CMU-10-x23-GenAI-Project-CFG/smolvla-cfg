import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import gemma

import resid


def resume(block, layers, state, attn, positions, start):
    x = state
    mask = attn[:, None, :, :]
    keys, values = [], []
    for layer in range(start, resid.DEPTH):
        params = jax.tree.map(lambda a: a[layer], layers)
        (x, _), (k, v) = block.apply({"params": params}, [x, None], None, positions, mask, [None, None], True)
        keys.append(k)
        values.append(v)
    return jnp.stack(keys), jnp.stack(values)


def steered(state, delta):
    return state + delta.astype(state.dtype)


class Fast:
    def __init__(self, tool):
        self.tool = tool
        module = tool.policy.policy._model.PaliGemma.llm.module
        block = gemma.Block(configs=tuple(module.configs))

        def run(layers, state, attn, positions, start):
            return resume(block, layers, state, attn, positions, start)

        self.run = jax.jit(run, static_argnames=("start",))
        self.add = jax.jit(steered)

    def lower(self, prefix, layer):
        tokens, mask, attn, positions, length = prefix
        zero = jnp.zeros((1, 1, tokens.shape[-1]), dtype=jnp.float32)
        gain = jnp.asarray(np.zeros(resid.DEPTH, dtype=np.float32))
        k, v, states = self.tool.run(self.tool.layers, tokens, attn, positions, zero, gain, taps=(layer,), stop=layer)
        return {"k": k, "v": v, "state": states[0]}

    def cache(self, prefix, lower, layer, delta=None):
        tokens, mask, attn, positions, length = prefix
        state = lower["state"] if delta is None else self.add(lower["state"], jnp.asarray(delta, dtype=jnp.float32))
        k, v = self.run(self.tool.layers, state, attn, positions, start=layer + 1)
        return {"mask": mask, "len": length, "k": jnp.concatenate([lower["k"], k]),
                "v": jnp.concatenate([lower["v"], v])}
