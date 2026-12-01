import jax
import jax.numpy as jnp
from openpi.models import gemma

import resid


def span(block, layers, state, attn, positions, start, stop):
    x = state
    mask = attn[:, None, :, :]
    keys, values = [], []
    for layer in range(start, stop + 1):
        params = jax.tree.map(lambda a: a[layer], layers)
        (x, _), (k, v) = block.apply({"params": params}, [x, None], None, positions, mask, [None, None], True)
        keys.append(k)
        values.append(v)
    return jnp.stack(keys), jnp.stack(values), x


class More:
    def __init__(self, tool, fast):
        self.tool = tool
        self.fast = fast
        module = tool.policy.policy._model.PaliGemma.llm.module
        block = gemma.Block(configs=tuple(module.configs))

        def run(layers, state, attn, positions, start, stop):
            return span(block, layers, state, attn, positions, start, stop)

        self.run = jax.jit(run, static_argnames=("start", "stop"))

    def finish(self, prefix, parts, state, layer):
        tokens, mask, attn, positions, length = prefix
        k, v = self.fast.run(self.tool.layers, state, attn, positions, start=layer + 1)
        return {"mask": mask, "len": length, "k": jnp.concatenate([*[p["k"] for p in parts], k]),
                "v": jnp.concatenate([*[p["v"] for p in parts], v])}

    def advance(self, prefix, state, start, stop):
        tokens, mask, attn, positions, length = prefix
        k, v, out = self.run(self.tool.layers, state, attn, positions, start=start, stop=stop)
        return {"k": k, "v": v, "state": out}

    def two_layers(self, prefix, lower, first, second, delta_first, second_delta):
        assert first < second < resid.DEPTH, (first, second)
        state = lower["state"] + jnp.asarray(delta_first, dtype=jnp.float32).astype(lower["state"].dtype)
        middle = self.advance(prefix, state, first + 1, second)
        moved = second_delta(middle["state"])
        return self.finish(prefix, [lower, middle], moved, second)
