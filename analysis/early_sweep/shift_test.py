import sys

import numpy as np
import torch
from lerobot.constants import ACTION

from smolvla_cf.policy_perstep import SmolVLA

data = np.load(sys.argv[1])
smol = SmolVLA()
policy, model, config = smol.policy, smol.policy.model, smol.policy.config


@torch.no_grad()
def heading(image, wrist, state, prompt, seed):
    batch = policy._prepare_batch(smol.to_batch({"observation/image": image, "observation/wrist_image": wrist,
                                                 "observation/state": state, "prompt": prompt}))
    images, image_masks = policy.prepare_images(batch)
    tokens, masks = policy.prepare_language(batch)
    noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=smol.device,
                        generator=torch.Generator(smol.device).manual_seed(seed))
    actions = model.sample_actions(images, image_masks, tokens, masks, policy.prepare_state(batch), noise=noise)
    actions = policy.unnormalize_outputs({ACTION: actions[:, :, : config.action_feature.shape[0]]})[ACTION]
    return actions[0, :, :3].sum(0).cpu().numpy()


def shift(image, dx, dy):
    out = np.roll(image, (dy, dx), axis=(0, 1))
    if dx > 0:
        out[:, :dx] = image[:, :1]
    if dx < 0:
        out[:, dx:] = image[:, -1:]
    if dy > 0:
        out[:dy] = image[:1]
    if dy < 0:
        out[dy:] = image[-1:]
    return out


def mean_heading(image, wrist, state, prompt):
    return np.mean([heading(image, wrist, state, prompt, s) for s in range(3)], axis=0)


rows = {}
for i in np.where(data["phase"] == "start")[0]:
    image, wrist, state, prompt = data["image"][i], data["wrist"][i], data["state"][i], str(data["prompt"][i])
    base = mean_heading(image, wrist, state, prompt)
    noise = np.linalg.norm(heading(image, wrist, state, prompt, 10) - heading(image, wrist, state, prompt, 11))
    result = {"noise": noise}
    for name, (dx, dy) in {"image_x": (24, 0), "image_y": (0, 24)}.items():
        plus = mean_heading(shift(image, dx, dy), wrist, state, prompt) - base
        minus = mean_heading(shift(image, -dx, -dy), wrist, state, prompt) - base
        result[name] = (np.linalg.norm(plus) + np.linalg.norm(minus)) / 2
        result[name + "_mirror"] = float(plus[:2] @ minus[:2] / (np.linalg.norm(plus[:2]) * np.linalg.norm(minus[:2]) + 1e-9))
    for axis, name in [(0, "state_x"), (1, "state_y")]:
        moved = [state.copy(), state.copy()]
        moved[0][axis] += 0.05
        moved[1][axis] -= 0.05
        plus = mean_heading(image, wrist, moved[0], prompt) - base
        minus = mean_heading(image, wrist, moved[1], prompt) - base
        result[name] = (np.linalg.norm(plus) + np.linalg.norm(minus)) / 2
        result[name + "_mirror"] = float(plus[:2] @ minus[:2] / (np.linalg.norm(plus[:2]) * np.linalg.norm(minus[:2]) + 1e-9))
        result[name + "_compensates"] = float(-plus[axis] / 0.05 / np.abs(base[:2]).sum() * np.linalg.norm(base[:2]))
    rows[int(data["task"][i])] = result
    print(int(data["task"][i]), {k: round(float(v), 2) for k, v in result.items()}, flush=True)

keys = list(next(iter(rows.values())))
print("MEAN", {k: round(float(np.mean([r[k] for r in rows.values()])), 2) for k in keys})
