import types

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi.models import gemma
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.shared import nnx_utils

DEPTH = 18
BASE = slice(0, 256)


def embed_prefix(self, observation, keep):
    observation = _model.preprocess_observation(None, observation, train=False)
    tokens, mask, ar_mask = self.embed_prefix(
        observation, mask_language_tokens=self.mask_language_tokens, mask_vision_tokens=self.mask_vision_tokens
    )
    positions = jnp.cumsum(mask, axis=1) - 1
    length = jnp.sum(mask, axis=-1)
    mask = jnp.logical_and(mask, keep)
    return tokens, mask, make_attn_mask(mask, ar_mask), positions, length


def find(tree, key):
    if not isinstance(tree, dict):
        return None
    if key in tree:
        return tree[key]
    for value in tree.values():
        found = find(value, key)
        if found is not None:
            return found
    return None


def forward(block, dtype, layers, tokens, attn, positions, delta, gain, taps, stop):
    x = tokens.astype(dtype)
    mask = attn[:, None, :, :]
    keys, values, states = [], [], []
    for layer in range(stop + 1):
        params = jax.tree.map(lambda a: a[layer], layers)
        (x, _), (k, v) = block.apply({"params": params}, [x, None], None, positions, mask, [None, None], True)
        x = x + (gain[layer] * delta).astype(x.dtype)
        if layer in taps:
            states.append(x)
        keys.append(k)
        values.append(v)
    return jnp.stack(keys), jnp.stack(values), tuple(states)


def pooled(state, mask):
    weight = mask[..., None].astype(jnp.float32)
    return (state.astype(jnp.float32) * weight).sum(1) / jnp.maximum(weight.sum(1), 1.0)


class Resid:
    def __init__(self, policy):
        self.policy = policy
        model = policy.policy._model
        llm = model.PaliGemma.llm
        module = llm.module
        self.width = module.configs[0].width
        self.layers = find(nnx.state(llm).to_pure_dict(), "layers")
        assert self.layers is not None and "attn" in self.layers, list(nnx.state(llm).to_pure_dict())
        block = gemma.Block(configs=tuple(module.configs))
        dtype = module.embed_dtype

        def run(layers, tokens, attn, positions, delta, gain, taps, stop):
            return forward(block, dtype, layers, tokens, attn, positions, delta, gain, taps, stop)

        self.embed = nnx_utils.module_jit(types.MethodType(embed_prefix, model))
        self.run = jax.jit(run, static_argnames=("taps", "stop"))
        self.pool = jax.jit(pooled)

    def prefix(self, inputs, keep=None):
        keep = np.ones((len(inputs), 1), dtype=bool) if keep is None else keep
        return self.embed(self.policy.batch(inputs), jnp.asarray(keep))

    def states(self, prefix, taps=(), delta=None, layer=None, stop=DEPTH - 1):
        tokens, mask, attn, positions, length = prefix
        gain = np.zeros(DEPTH, dtype=np.float32)
        if layer is not None:
            gain[layer] = 1.0
        if delta is None:
            delta = jnp.zeros((1, 1, tokens.shape[-1]), dtype=jnp.float32)
        k, v, states = self.run(self.layers, tokens, attn, positions, jnp.asarray(delta, dtype=jnp.float32),
                                jnp.asarray(gain), taps=tuple(taps), stop=stop)
        cache = {"mask": mask, "len": length, "k": k, "v": v} if stop == DEPTH - 1 else None
        return cache, dict(zip(taps, states))
