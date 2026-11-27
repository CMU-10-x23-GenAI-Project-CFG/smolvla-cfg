"""Per-step guided flow-matching sampler for openpi's pi0.5 (JAX).

Convention (openpi): tau = 1 is noise, tau = 0 is data, x_tau = tau * eps + (1 - tau) * a, v = eps - a.
Euler: x <- x + dt * v with dt = -1/N. At any step: a_hat = x - tau * v, eps_hat = x + (1 - tau) * v.

The prefix (images + language) is encoded once per branch into a KV cache; the conditional and negative branches are
batched together (batch 2), so one guided Euler step costs one action-expert call on a batch of 2.
"""

import dataclasses
import functools

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp

from cfgvla.spec import Spec
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask

VALID_DIMS = 7  # LIBERO actions; the remaining model dims are padding
PADDED_IMAGES = ("right_wrist_0_rgb",)


def _concat(a, b):
    return jax.tree.map(lambda x, y: jnp.concatenate([x, y], axis=0), a, b)


def _tile_kv(kv, n):
    # KV cache leaves are [layers, batch, seq, heads, head_dim]
    return jax.tree.map(lambda c: jnp.repeat(c, n, axis=1), kv)


def _slice_kv(kv, i):
    return jax.tree.map(lambda c: c[:, i : i + 1], kv)


def encode_prefix(model, obs):
    # LiberoInputs always pads the missing right-wrist camera with zeros and image_mask=False. Masked tokens are
    # excluded from attention (as keys) and from positions (cumsum of the mask), so dropping them is exact and saves
    # a third of the prefix compute.
    images = {k: v for k, v in obs.images.items() if k not in PADDED_IMAGES}
    masks = {k: v for k, v in obs.image_masks.items() if k not in PADDED_IMAGES}
    obs = dataclasses.replace(obs, images=images, image_masks=masks)
    tokens, mask, ar = model.embed_prefix(obs)
    attn = make_attn_mask(mask, ar)
    positions = jnp.cumsum(mask, axis=1) - 1
    _, kv = model.PaliGemma.llm([tokens, None], mask=attn, positions=positions)
    return kv, mask


def velocity(model, obs, kv, prefix_mask, x, tau):
    """v_theta(x, tau; prefix) for a batch whose size matches kv / prefix_mask."""
    b = x.shape[0]
    suffix_tokens, suffix_mask, suffix_ar, adarms = model.embed_suffix(obs, x, jnp.broadcast_to(tau, (b,)))
    suffix_attn = make_attn_mask(suffix_mask, suffix_ar)
    prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
    full_attn = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (_, out), _ = model.PaliGemma.llm(
        [None, suffix_tokens], mask=full_attn, positions=positions, kv_cache=kv, adarms_cond=[None, adarms]
    )
    return model.action_out_proj(out[:, -model.action_horizon :])


def static_part(spec: Spec) -> Spec:
    """The fields that change the computation graph. Strengths, schedules and negatives enter as data (`ws`, inputs),
    so all specs sharing a method share one compiled sampler."""
    return Spec(method=spec.method, num_steps=spec.num_steps, draws=spec.draws, ratio=spec.ratio, gamma=spec.gamma)


def guided_sample(model, rng, obs_c, obs_n, noise, ws, spec: Spec):
    """Returns x_0 of shape [1, H, D] (normalized action space). ws[i] = strength at Euler step i (traced)."""
    obs_c = _model.preprocess_observation(None, obs_c, train=False)
    n = spec.num_steps
    dt = -1.0 / n
    taus = [1.0 - i / n for i in range(n)]
    x = noise

    if spec.method == "none":
        kv_c, pm_c = encode_prefix(model, obs_c)
        for tau in taus:
            x = x + dt * velocity(model, obs_c, kv_c, pm_c, x, tau)
        return x

    obs_n = _model.preprocess_observation(None, obs_n, train=False)
    obs2 = _concat(obs_c, obs_n)
    kv2, pm2 = encode_prefix(model, obs2)
    kv_c, pm_c = _slice_kv(kv2, 0), pm2[:1]
    kv_n, pm_n = _slice_kv(kv2, 1), pm2[1:]

    def pair(x, tau):
        v = velocity(model, obs2, kv2, pm2, jnp.concatenate([x, x], axis=0), tau)
        return v[:1], v[1:]

    if spec.method == "cag":
        x2 = jnp.concatenate([x, x], axis=0)
        for tau in taus:
            x2 = x2 + dt * velocity(model, obs2, kv2, pm2, x2, tau)
        return x2[1:] + ws[0] * (x2[:1] - x2[1:])

    for i, tau in enumerate(taus):
        w = ws[i]
        if spec.method == "cfg":
            vc, vn = pair(x, tau)
            x = x + dt * (vn + w * (vc - vn))
        elif spec.method == "cfgpp":
            vc, vn = pair(x, tau)
            a_hat = x - tau * (vn + w * (vc - vn))
            eps_hat = x + (1.0 - tau) * vn
            x = (tau + dt) * eps_hat + (1.0 - tau - dt) * a_hat
        elif spec.method == "rcfgpp":
            vc = velocity(model, obs_c, kv_c, pm_c, x, tau)
            x_mid = x + 0.5 * dt * vc
            vc_mid, vn_mid = pair(x_mid, tau + 0.5 * dt)
            alpha = w * (1.0 - tau) ** spec.gamma
            x = x + dt * (vc + alpha * (vc_mid - vn_mid))
        elif spec.method == "acfg":
            rng, k_draw, k_neg = jax.random.split(rng, 3)
            vc = velocity(model, obs_c, kv_c, pm_c, x, tau)
            a_hat = x - tau * vc
            k = spec.draws
            eps = jax.random.normal(k_draw, (k, *x.shape[1:]))
            xk = tau * eps + (1.0 - tau) * a_hat
            obs_k = jax.tree.map(lambda a: jnp.repeat(a, k, axis=0), obs_c)
            vk = velocity(model, obs_k, _tile_kv(kv_c, k), jnp.repeat(pm_c, k, axis=0), xk, tau)
            ak = xk - tau * vk
            spread = jnp.var(ak[..., :VALID_DIMS], axis=0).sum(-1)  # [H]
            m = max(1, int(round(spec.ratio * x.shape[1])))
            thresh = jnp.sort(spread)[-m]
            sel = (spread >= thresh)[None, :, None]
            renoised = tau * jax.random.normal(k_neg, x.shape) + (1.0 - tau) * a_hat
            x_neg = jnp.where(sel, renoised, x)
            vn = velocity(model, obs_n, kv_n, pm_n, x_neg, tau)
            x = x + dt * (vn + w * (vc - vn))
        else:
            raise ValueError(spec.method)
    return x


def pair_velocities(model, obs_c, obs_n, x, tau):
    """(v_c, v_n) at given noisy chunks x [B,H,D] and times tau [B] -- used to fit the guidance schedule (Eq. 2)."""
    obs_c = _model.preprocess_observation(None, obs_c, train=False)
    obs_n = _model.preprocess_observation(None, obs_n, train=False)
    b = x.shape[0]
    obs2 = _concat(obs_c, obs_n)
    kv2, pm2 = encode_prefix(model, obs2)
    v = velocity(model, obs2, kv2, pm2, jnp.concatenate([x, x], axis=0), jnp.concatenate([tau, tau], axis=0))
    return v[:b], v[b:]


def pair_velocities_multi(model, obs_c, obs_n, xs, taus):
    """(v_c, v_n) for every (tau_t, x_t): xs [T,B,H,D], taus [T]. The prefix is encoded once and reused for all T."""
    obs_c = _model.preprocess_observation(None, obs_c, train=False)
    obs_n = _model.preprocess_observation(None, obs_n, train=False)
    b = xs.shape[1]
    obs2 = _concat(obs_c, obs_n)
    kv2, pm2 = encode_prefix(model, obs2)

    def one(args):
        x, tau = args
        v = velocity(model, obs2, kv2, pm2, jnp.concatenate([x, x], axis=0), tau)
        return v[:b], v[b:]

    return jax.lax.map(one, (xs, taus))


def jit_bound(model, fn, **jit_kwargs):
    """Like openpi's nnx_utils.module_jit, for a free function taking the model as first argument."""
    graphdef, state = nnx.split(model)

    def inner(state, *args, **kwargs):
        return fn(nnx.merge(graphdef, state), *args, **kwargs)

    jitted = jax.jit(inner, **jit_kwargs)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return jitted(state, *args, **kwargs)

    return wrapper
