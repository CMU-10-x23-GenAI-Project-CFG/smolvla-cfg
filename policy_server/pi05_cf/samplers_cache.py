import jax
import jax.numpy as jnp
from openpi.models import model as _model

import kv_tools

REAL_DIMS = 7
METHODS = ("rpp", "acfg", "opg")


def repeat_obs(observation, n):
    return jax.tree.map(lambda a: jnp.repeat(a, n, axis=0), observation)


def velocity(self, observation, cache, x, time):
    return kv_tools.suffix_velocity(self, repeat_obs(observation, x.shape[0]), cache, x, time).astype(jnp.float32)


def guided_from_caches(self, rng, observation, cache, noise, ws, method, gamma=1.0, draws=4, ratio=0.3,
                       num_steps=10):
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    cond = kv_tools.take_caches(cache, jnp.array([0]))
    neg = kv_tools.take_caches(cache, jnp.array([1]))
    real = (jnp.arange(noise.shape[-1]) < REAL_DIMS)[None, None, :]
    x = noise.astype(jnp.float32)

    def pair(x, time):
        v = velocity(self, observation, cache, jnp.concatenate([x, x], axis=0), time)
        return v[:1], v[1:]

    for i in range(num_steps):
        time = 1.0 - i / num_steps
        w = ws[i]
        if method == "rpp":
            vc = velocity(self, observation, cond, x, time)
            middle = x + 0.5 * dt * vc
            vc_mid, vn_mid = pair(middle, time + 0.5 * dt)
            x = x + dt * (vc + w * (1.0 - time) ** gamma * (vc_mid - vn_mid))
        elif method == "acfg":
            rng, draw_rng, neg_rng = jax.random.split(rng, 3)
            vc = velocity(self, observation, cond, x, time)
            guess = x - time * vc
            noisy = time * jax.random.normal(draw_rng, (draws, *x.shape[1:])) + (1.0 - time) * guess
            spread_v = velocity(self, observation, kv_tools.take_caches(cache, jnp.zeros(draws, dtype=jnp.int32)),
                                noisy, time)
            spread = jnp.var((noisy - time * spread_v)[..., :REAL_DIMS], axis=0).sum(-1)
            count = max(1, int(round(ratio * x.shape[1])))
            chosen = (spread >= jnp.sort(spread)[-count])[None, :, None]
            renoised = time * jax.random.normal(neg_rng, x.shape) + (1.0 - time) * guess
            vn = velocity(self, observation, neg, jnp.where(chosen, renoised, x), time)
            x = x + dt * (vn + w * (vc - vn))
        elif method == "opg":
            vc, vn = pair(x, time)
            c, n = vc * real, vn * real
            x = x + dt * (vc + w * (c - (c * n).sum() / ((n * n).sum() + 1e-8) * n))
        else:
            raise ValueError(f"unknown sampler {method!r}")
    return x
