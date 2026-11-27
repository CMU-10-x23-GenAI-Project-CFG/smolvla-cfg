"""Per-step guided flow-matching sampler for LeRobot's SmolVLA (torch). Mirrors pi05_cf/guided.py line by line.

Convention (LeRobot, same as openpi): tau = 1 is noise, tau = 0 is data, v = eps - a, Euler x <- x + dt v, dt = -1/N.
"""

import torch

from cfgvla.spec import Spec
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

VALID_DIMS = 7


def encode_prefix(model, images, img_masks, tokens, masks, state):
    embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks, state=state)
    att2d = make_att_2d_masks(pad, att)
    pos = torch.cumsum(pad, dim=1) - 1
    _, kv = model.vlm_with_expert.forward(
        attention_mask=att2d, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None],
        use_cache=True, fill_kv_cache=True,
    )
    return kv, pad


def _map_kv(kv, fn):
    return {layer: {name: fn(t) for name, t in d.items()} for layer, d in kv.items()}


def velocity(model, kv, pad, x, tau):
    t = tau if torch.is_tensor(tau) and tau.ndim == 1 else torch.full((x.shape[0],), float(tau), device=x.device)
    return model.denoise_step(pad, kv, x, t)


def guided_sample(model, images, img_masks, state, lang_c, lang_n, noise, spec: Spec, generator=None):
    """images/img_masks/state are for a single observation (batch 1). lang_* = (tokens, masks), batch 1 each and
    padded to the same length. Returns x_0 [1, H, D] in normalized action space."""
    n = spec.num_steps
    dt = -1.0 / n
    taus = [1.0 - i / n for i in range(n)]
    ws = spec.weights()
    x = noise.clone()

    if spec.method == "none":
        kv_c, pad_c = encode_prefix(model, images, img_masks, *lang_c, state)
        for tau in taus:
            x = x + dt * velocity(model, kv_c, pad_c, x, tau)
        return x

    images2 = [torch.cat([im, im]) for im in images]
    masks2 = [torch.cat([m, m]) for m in img_masks]
    tokens2 = torch.cat([lang_c[0], lang_n[0]])
    lmask2 = torch.cat([lang_c[1], lang_n[1]])
    kv2, pad2 = encode_prefix(model, images2, masks2, tokens2, lmask2, torch.cat([state, state]))
    kv_c, pad_c = _map_kv(kv2, lambda t: t[:1]), pad2[:1]
    kv_n, pad_n = _map_kv(kv2, lambda t: t[1:]), pad2[1:]

    def pair(x, tau):
        v = velocity(model, kv2, pad2, torch.cat([x, x]), tau)
        return v[:1], v[1:]

    if spec.method == "cag":
        x2 = torch.cat([x, x])
        for tau in taus:
            x2 = x2 + dt * velocity(model, kv2, pad2, x2, tau)
        return x2[1:] + spec.w * (x2[:1] - x2[1:])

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
            vc = velocity(model, kv_c, pad_c, x, tau)
            x_mid = x + 0.5 * dt * vc
            vc_mid, vn_mid = pair(x_mid, tau + 0.5 * dt)
            alpha = w * (1.0 - tau) ** spec.gamma
            x = x + dt * (vc + alpha * (vc_mid - vn_mid))
        elif spec.method == "acfg":
            vc = velocity(model, kv_c, pad_c, x, tau)
            a_hat = x - tau * vc
            k = spec.draws
            eps = torch.randn((k, *x.shape[1:]), generator=generator, device=x.device)
            xk = tau * eps + (1.0 - tau) * a_hat
            vk = velocity(model, _map_kv(kv_c, lambda t: t.repeat_interleave(k, 0)), pad_c.repeat_interleave(k, 0), xk, tau)
            ak = xk - tau * vk
            spread = ak[..., :VALID_DIMS].var(0, unbiased=False).sum(-1)  # [H]
            m = max(1, int(round(spec.ratio * x.shape[1])))
            thresh = torch.sort(spread).values[-m]
            sel = (spread >= thresh)[None, :, None]
            renoised = tau * torch.randn(x.shape, generator=generator, device=x.device) + (1.0 - tau) * a_hat
            x_neg = torch.where(sel, renoised, x)
            vn = velocity(model, kv_n, pad_n, x_neg, tau)
            x = x + dt * (vn + w * (vc - vn))
        else:
            raise ValueError(spec.method)
    return x


def pair_velocities(model, images, img_masks, state, lang_c, lang_n, x, tau):
    """(v_c, v_n) for a batch of observations, noisy chunks x [B,H,D] and times tau [B]."""
    b = x.shape[0]
    images2 = [torch.cat([im, im]) for im in images]
    masks2 = [torch.cat([m, m]) for m in img_masks]
    kv2, pad2 = encode_prefix(model, images2, masks2, torch.cat([lang_c[0], lang_n[0]]),
                              torch.cat([lang_c[1], lang_n[1]]), torch.cat([state, state]))
    v = velocity(model, kv2, pad2, torch.cat([x, x]), torch.cat([tau, tau]))
    return v[:b], v[b:]
