import sys

import numpy as np
import torch
from lerobot.constants import ACTION

from smolvla_cf.policy_perstep import SmolVLA

data = np.load(sys.argv[1])
out = sys.argv[2]
smol = SmolVLA()
policy, model = smol.policy, smol.policy.model
config = policy.config
captured = []
original_attention = model.vlm_with_expert.eager_attention_forward


def recording_attention(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
    if query_states.shape[1] == config.chunk_size and captured is not None:
        q = query_states.float().transpose(1, 2)
        groups = model.vlm_with_expert.num_attention_heads // model.vlm_with_expert.num_key_value_heads
        k = key_states.float().repeat_interleave(groups, dim=2).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(2, 3)) * head_dim**-0.5
        scores = torch.where(attention_mask[:, None], scores, torch.finfo(scores.dtype).min)
        captured.append(scores.softmax(-1).mean(dim=(0, 1, 2)).cpu())
    return original_attention(attention_mask, batch_size, head_dim, query_states, key_states, value_states)


model.vlm_with_expert.eager_attention_forward = recording_attention


@torch.no_grad()
def predict(image, wrist, state, prompt, seed=0):
    batch = policy._prepare_batch(smol.to_batch({"observation/image": image, "observation/wrist_image": wrist,
                                                 "observation/state": state, "prompt": prompt}))
    images, image_masks = policy.prepare_images(batch)
    tokens, masks = policy.prepare_language(batch)
    noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=smol.device,
                        generator=torch.Generator(smol.device).manual_seed(seed))
    actions = model.sample_actions(images, image_masks, tokens, masks, policy.prepare_state(batch), noise=noise)
    actions = policy.unnormalize_outputs({ACTION: actions[:, :, : config.action_feature.shape[0]]})[ACTION]
    assert tokens.shape[1] == 48
    return actions[0].cpu().numpy(), int(masks.sum()), model.vlm_with_expert.embed_image(images[0]).shape[1]


def heading(actions):
    return actions[:, :3].sum(0)


n = len(data["task"])
results = []
attention_rows = []
for i in range(n):
    image, wrist, state, prompt = data["image"][i], data["wrist"][i], data["state"][i], str(data["prompt"][i])
    peers = [j for j in range(n) if data["phase"][j] == data["phase"][i] and data["task"][j] != data["task"][i]]
    captured.clear()
    base, lang_len, n_image = predict(image, wrist, state, prompt)
    prefix = 2 * n_image + 49
    mass = torch.stack([l[:prefix] for l in captured]).mean(0)
    attention_rows.append({
        "agentview": float(mass[:n_image].sum()), "wrist": float(mass[n_image: 2 * n_image].sum()),
        "language": float(mass[2 * n_image: 2 * n_image + 48].sum()), "state": float(mass[2 * n_image + 48]),
        "prefix_total": float(mass[: 2 * n_image + 49].sum()), "agentview_map": mass[:n_image].numpy(),
        "n_image": n_image, "lang_len": lang_len,
    })
    captured = None
    noise_runs = [heading(predict(image, wrist, state, prompt, seed=s)[0]) for s in range(1, 5)]
    swaps = {
        "language": [heading(predict(image, wrist, state, str(data["prompt"][j]))[0]) for j in peers],
        "agentview": [heading(predict(data["image"][j], wrist, state, prompt)[0]) for j in peers],
        "wrist": [heading(predict(image, data["wrist"][j], state, prompt)[0]) for j in peers],
        "state": [heading(predict(image, wrist, data["state"][j], prompt)[0]) for j in peers],
        "both_images_gray": [heading(predict(np.full_like(image, 128), np.full_like(wrist, 128), state, prompt)[0])],
    }
    captured = []
    h = heading(base)
    row = {"task": int(data["task"][i]), "phase": str(data["phase"][i]),
           "noise": float(np.mean([np.linalg.norm(x - h) for x in noise_runs]))}
    row.update({k: float(np.mean([np.linalg.norm(x - h) for x in v])) for k, v in swaps.items()})
    results.append(row)
    print(row, {k: round(v, 3) for k, v in attention_rows[-1].items() if not k.endswith("map")}, flush=True)

np.savez(out, results=np.array(results, dtype=object), attention=np.array(attention_rows, dtype=object))
