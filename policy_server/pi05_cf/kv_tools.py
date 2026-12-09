import einops
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask

IMAGE_TOKENS = 256
GRID = 16
REAL_DIMS = 7


def token_layout(num_tokens=968, cameras=("base", "wrist", "pad")):
    layout = {name: np.arange(i * IMAGE_TOKENS, (i + 1) * IMAGE_TOKENS) for i, name in enumerate(cameras)}
    layout["image"] = np.arange(0, IMAGE_TOKENS * len(cameras))
    layout["text"] = np.arange(IMAGE_TOKENS * len(cameras), num_tokens)
    return layout


def token_mask(indices, num_tokens=968):
    mask = np.zeros(num_tokens, dtype=bool)
    mask[np.asarray(indices, dtype=int)] = True
    return mask


def layer_mask(layers, depth=18):
    mask = np.zeros(depth, dtype=bool)
    mask[np.asarray(list(layers), dtype=int)] = True
    return mask


def prefix_cache(self, observation, keep):
    observation = _model.preprocess_observation(None, observation, train=False)
    tokens, mask, ar_mask = self.embed_prefix(
        observation, mask_language_tokens=self.mask_language_tokens, mask_vision_tokens=self.mask_vision_tokens
    )
    positions = jnp.cumsum(mask, axis=1) - 1
    length = jnp.sum(mask, axis=-1)
    mask = jnp.logical_and(mask, keep)
    _, (k, v) = self.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar_mask), positions=positions)
    return {"mask": mask, "len": length, "k": k, "v": v}


def suffix_velocity(self, observation, cache, x_b, time):
    batch_size = cache["mask"].shape[0]
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
        observation, x_b, jnp.broadcast_to(time, batch_size)
    )
    suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
    prefix_attn = einops.repeat(cache["mask"], "b p -> b s p", s=suffix_tokens.shape[1])
    full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
    positions = cache["len"][:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (_, suffix_out), _ = self.PaliGemma.llm(
        [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=(cache["k"], cache["v"]),
        adarms_cond=[None, adarms_cond],
    )
    return self.action_out_proj(suffix_out[:, -self.action_horizon :])


def cache_loop(self, observation, cache, noise, coef):
    num_steps = coef.shape[0]
    dt = -1.0 / num_steps
    batch_size = cache["mask"].shape[0]

    def step(carry):
        x_t, time, i = carry
        v = suffix_velocity(self, observation, cache, jnp.broadcast_to(x_t, (batch_size, *x_t.shape[1:])), time)
        v_g = (coef[i][:, None, None] * v.astype(jnp.float32)).sum(0)
        return x_t + dt * v_g[None], time + dt, i + 1

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _, _ = jax.lax.while_loop(cond, step, (noise, 1.0, 0))
    return x_0


def grouped_loop(self, observation, cache, noise, weights, owner):
    num_steps = weights.shape[0]
    dt = -1.0 / num_steps
    groups = noise.shape[0]

    def step(carry):
        x_t, time, i = carry
        v = suffix_velocity(self, observation, cache, x_t[owner], time).astype(jnp.float32)
        v_g = jax.ops.segment_sum(weights[i][:, None, None] * v, owner, num_segments=groups)
        return x_t + dt * v_g, time + dt, i + 1

    def cond(carry):
        return carry[1] >= -dt / 2

    x_0, _, _ = jax.lax.while_loop(cond, step, (noise, 1.0, 0))
    return x_0


def combo_sample_actions(self, rng, observation, noise, coef):
    keep = jnp.ones((observation.state.shape[0], 1), dtype=bool)
    cache = prefix_cache(self, observation, keep)
    observation = _model.preprocess_observation(None, observation, train=False)
    return cache_loop(self, observation, cache, noise, coef)


def sample_from_caches(self, rng, observation, cache, noise, coef):
    observation = _model.preprocess_observation(None, observation, train=False)
    return cache_loop(self, observation, cache, noise, coef)


def sample_groups(self, observation, cache, noise, weights, owner):
    observation = _model.preprocess_observation(None, observation, train=False)
    return grouped_loop(self, observation, cache, noise, weights, owner)


def velocity_from_caches(self, observation, cache, x_t, time):
    observation = _model.preprocess_observation(None, observation, train=False)
    return suffix_velocity(self, observation, cache, x_t, time).astype(jnp.float32)


def take_caches(cache, index):
    index = jnp.asarray(index)
    return {"mask": cache["mask"][index], "len": cache["len"][index], "k": cache["k"][:, index],
            "v": cache["v"][:, index]}


def splice(a, b, tokens, layers, part="KV"):
    assert part in ("K", "V", "KV"), part
    tokens = jnp.asarray(tokens, dtype=bool)
    select = jnp.asarray(layers, dtype=bool)[:, None, None, None, None] & tokens[None, None, :, None, None]
    out = dict(a)
    if "K" in part:
        out["k"] = jnp.where(select, b["k"], a["k"])
    if "V" in part:
        out["v"] = jnp.where(select, b["v"], a["v"])
    out["mask"] = jnp.where(tokens[None], b["mask"], a["mask"])
    moved = jnp.sum(jnp.logical_and(b["mask"], tokens[None]), -1) - jnp.sum(jnp.logical_and(a["mask"], tokens[None]), -1)
    out["len"] = a["len"] + moved
    return out


def same_layout(a, b):
    return bool(np.array_equal(np.asarray(a["mask"]), np.asarray(b["mask"])))


def mean_cache(caches):
    first = caches[0]
    assert all(same_layout(first, c) for c in caches[1:]), "caches must share one token layout"
    out = dict(first)
    for part in ("k", "v"):
        stacked = jnp.stack([jnp.asarray(c[part]).astype(jnp.float32) for c in caches])
        out[part] = jnp.mean(stacked, axis=0).astype(first[part].dtype)
    return out


def stack_caches(caches):
    return {
        "mask": jnp.concatenate([jnp.asarray(c["mask"]) for c in caches], axis=0),
        "len": jnp.concatenate([jnp.asarray(c["len"]) for c in caches], axis=0),
        "k": jnp.concatenate([jnp.asarray(c["k"]) for c in caches], axis=1),
        "v": jnp.concatenate([jnp.asarray(c["v"]) for c in caches], axis=1),
    }


def repeat_cache(cache, n):
    return {
        "mask": jnp.repeat(jnp.asarray(cache["mask"]), n, axis=0),
        "len": jnp.repeat(jnp.asarray(cache["len"]), n, axis=0),
        "k": jnp.repeat(jnp.asarray(cache["k"]), n, axis=1),
        "v": jnp.repeat(jnp.asarray(cache["v"]), n, axis=1),
    }


def mask_patches(scores, k, camera=0, num_tokens=968):
    keep = np.ones((1, num_tokens), dtype=bool)
    if k > 0:
        top = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")[:k]
        keep[0, camera * IMAGE_TOKENS + top] = False
    return keep


def keep_from_patches(patches, camera=0, num_tokens=968):
    keep = np.ones((1, num_tokens), dtype=bool)
    keep[0, camera * IMAGE_TOKENS + np.flatnonzero(np.asarray(patches).reshape(-1))] = False
    return keep


def binding_map(a, b, part="k", layers=None, camera=0):
    x = np.asarray(jnp.asarray(a[part]).astype(jnp.float32))[:, 0, :, 0, :]
    y = np.asarray(jnp.asarray(b[part]).astype(jnp.float32))[:, 0, :, 0, :]
    if layers is not None:
        x, y = x[np.asarray(list(layers))], y[np.asarray(list(layers))]
    span = slice(camera * IMAGE_TOKENS, (camera + 1) * IMAGE_TOKENS)
    return np.sqrt(np.square(x[:, span] - y[:, span]).sum(axis=(0, 2)))


def patch_grid(mask, size=224):
    mask = np.asarray(mask, dtype=np.float32)
    assert mask.ndim == 2 and mask.shape[0] == mask.shape[1], mask.shape
    idx = ((np.arange(size) + 0.5) * mask.shape[0] / size).astype(int)
    resized = mask[idx][:, idx]
    cell = size // GRID
    return resized.reshape(GRID, cell, GRID, cell).mean(axis=(1, 3))


def object_patches(cover, floor=0.25):
    cover = np.asarray(cover, dtype=np.float32)
    top = float(cover.max())
    return cover >= min(floor, 0.5 * top) if top > 0 else np.zeros(cover.shape, dtype=bool)


def find_span(tokens, part):
    tokens, part = [int(t) for t in tokens], [int(t) for t in part]
    starts = [i for i in range(len(tokens) - len(part) + 1) if tokens[i:i + len(part)] == part]
    assert len(starts) == 1, (tokens, part)
    return np.arange(starts[0], starts[0] + len(part))


def name_tokens(tokenizer, prompt, name):
    prefix, _, _ = prompt.partition(name)
    start = len(tokenizer.encode(prefix.rstrip(), add_bos=True))
    return np.arange(start, len(tokenizer.encode((prefix + name).rstrip(), add_bos=True)))
