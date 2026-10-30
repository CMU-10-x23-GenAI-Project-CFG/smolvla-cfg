import dataclasses

import torch
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks


@dataclasses.dataclass
class Schedule:
    t_lo: float = 0.0
    t_hi: float = 1.0

    def active(self, t: float) -> bool:
        return self.t_lo <= t <= self.t_hi


def _branch_cache(model, images, img_masks, state, tokens, masks):
    prefix_embs, pad_masks, att_masks = model.embed_prefix(images, img_masks, tokens, masks, state=state)
    att_2d = make_att_2d_masks(pad_masks, att_masks)
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    _, cache = model.vlm_with_expert.forward(
        attention_mask=att_2d,
        position_ids=position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=model.config.use_cache,
        fill_kv_cache=True,
    )
    return pad_masks, cache


def sample_velocity_guided(model, images, img_masks, state, noise, branches, combine, schedule=None):
    schedule = schedule or Schedule()
    caches = {name: _branch_cache(model, images, img_masks, state, *lang) for name, lang in branches.items()}
    dt = torch.tensor(-1.0 / model.config.num_steps, dtype=torch.float32, device=noise.device)
    time = torch.tensor(1.0, dtype=torch.float32, device=noise.device)
    x_t = noise.clone()
    while time >= -dt / 2:
        expanded = time.expand(x_t.shape[0])
        v = {
            name: model.denoise_step(pad_masks, cache, x_t, expanded)
            for name, (pad_masks, cache) in caches.items()
        }
        x_t = x_t + dt * (combine(v) if schedule.active(time.item()) else v["cond"])
        time = time + dt
    return x_t


def contrast(scale):
    def combine(v):
        return v["cond"] + (scale - 1.0) * (v["cond"] - v["neg"])

    return combine


def compose(scale_cond, scale_neg):
    def combine(v):
        return v["null"] + scale_cond * (v["cond"] - v["null"]) - scale_neg * (v["neg"] - v["null"])

    return combine


def perp_neg(scale_cond, scale_neg, action_dim):
    def combine(v):
        delta_c = v["cond"] - v["null"]
        delta_n = v["neg"] - v["null"]
        active_c, active_n = delta_c[:, :, :action_dim], delta_n[:, :, :action_dim]
        dot = (active_n * active_c).sum(dim=(1, 2), keepdim=True)
        norm = (active_c * active_c).sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        return v["null"] + scale_cond * delta_c - scale_neg * (delta_n - dot / norm * delta_c)

    return combine
