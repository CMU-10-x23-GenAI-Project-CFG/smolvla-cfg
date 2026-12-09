import jax.numpy as jnp
import numpy as np

CAMERA = 256
SPANS = {"image": (0, 3 * CAMERA), "base": (0, CAMERA), "wrist": (CAMERA, 2 * CAMERA)}


def token_set(name, num_tokens):
    out = np.zeros(num_tokens, dtype=bool)
    if name == "imgtxt":
        out[:] = True
    else:
        lo, hi = SPANS[name]
        out[lo:hi] = True
    return out


def top_tokens(gap, allowed, fraction):
    norms = np.linalg.norm(np.asarray(gap, dtype=np.float32)[0], axis=-1)
    index = np.flatnonzero(allowed)
    count = max(1, int(round(fraction * len(index))))
    out = np.zeros_like(allowed)
    out[index[np.argsort(-norms[index], kind="stable")[:count]]] = True
    return out


def renorm(original, steered, tokens):
    a, b = original.astype(jnp.float32), steered.astype(jnp.float32)
    size = jnp.linalg.norm(a, axis=-1, keepdims=True) / jnp.maximum(jnp.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
    return jnp.where(jnp.asarray(tokens)[None, :, None], b * size, b).astype(steered.dtype)


def orthogonal(delta, reference):
    d, r = delta.astype(jnp.float32), reference.astype(jnp.float32)
    return d - (d * r).sum(-1, keepdims=True) / jnp.maximum((r * r).sum(-1, keepdims=True), 1e-6) * r


def match_norms(direction, gap):
    d, g = direction.astype(jnp.float32), gap.astype(jnp.float32)
    return d / jnp.maximum(jnp.linalg.norm(d, axis=-1, keepdims=True), 1e-6) * jnp.linalg.norm(g, axis=-1, keepdims=True)


def camera_permutation(num_tokens, seed=0):
    rng = np.random.default_rng(seed)
    out = np.arange(num_tokens)
    for name in ("base", "wrist"):
        lo, hi = SPANS[name]
        out[lo:hi] = lo + rng.permutation(hi - lo)
    return out


def spot_names(trained, spot, exclude=()):
    return sorted(name for name, where in trained.items() if where == spot and name not in set(exclude))


def nearest_spot(spots, xy):
    return min(spots, key=lambda name: float(np.linalg.norm(np.asarray(spots[name]) - np.asarray(xy))))


def own_names(trained, instructed, present):
    return spot_names(trained, trained[instructed], {instructed, *present})
