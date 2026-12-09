import json
import sys

import numpy as np
import torch
from lerobot.constants import ACTION

from smolvla_cf.policy_perstep import NEGATIVES, SmolVLA

data = np.load(sys.argv[1])
positions = json.load(open(sys.argv[2]))
conditions = json.load(open(sys.argv[3]))
SPOT = {1: "salad_dressing_1", 2: "alphabet_soup_1", 3: "salad_dressing_1", 4: "bbq_sauce_1", 5: "ketchup_1",
        6: "tomato_sauce_1", 7: "butter_1", 8: "cream_cheese_1", 9: "chocolate_pudding_1", 10: "butter_1"}
smol = SmolVLA()
policy, model, config = smol.policy, smol.policy.model, smol.policy.config


@torch.no_grad()
def headings(image, wrist, state, prompt, seed):
    batch = policy._prepare_batch(smol.to_batch({"observation/image": image, "observation/wrist_image": wrist,
                                                 "observation/state": state, "prompt": prompt}))
    images, image_masks = policy.prepare_images(batch)
    robot = policy.prepare_state(batch)
    tokens, masks = policy.prepare_language(batch)
    negative = policy.prepare_language({**batch, "task": NEGATIVES[batch["task"]]})
    noise = torch.randn(1, config.chunk_size, config.max_action_dim, device=smol.device,
                        generator=torch.Generator(smol.device).manual_seed(seed))
    result = {}
    for name, (t, m) in {"cond": (tokens, masks), "negative": negative,
                         "mask": (torch.zeros_like(tokens), torch.zeros_like(masks))}.items():
        actions = model.sample_actions(images, image_masks, t, m, robot, noise=noise.clone())
        actions = policy.unnormalize_outputs({ACTION: actions[:, :, : config.action_feature.shape[0]]})[ACTION]
        result[name] = actions[0, :, :3].sum(0).cpu().numpy()
    return result


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


rows = []
for i in range(len(data["task"])):
    task = int(data["task"][i])
    key = [k for k in conditions if f"/{task:02d}-" in k][0]
    instructed, distractor = [c.split()[1] for c in conditions[key]][:2]
    runs = [headings(data["image"][i], data["wrist"][i], data["state"][i], str(data["prompt"][i]), s) for s in range(4)]
    mean = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
    noise = np.mean([np.linalg.norm(runs[a]["cond"] - runs[b]["cond"]) for a in range(4) for b in range(a + 1, 4)])
    eef = data["state"][i][:2]
    to = {n: np.array(positions[str(task)][n]) - eef for n in (instructed, distractor, SPOT[task])}
    row = {"task": task, "phase": str(data["phase"][i]), "same_spot": SPOT[task] == distractor,
           "noise": float(noise),
           "cond_vs_negative": float(np.linalg.norm(mean["cond"] - mean["negative"])),
           "cond_vs_mask": float(np.linalg.norm(mean["cond"] - mean["mask"])),
           "cond_heads_to_spot": cos(mean["cond"][:2], to[SPOT[task]]),
           "neg_push_to_instructed": cos((mean["cond"] - mean["negative"])[:2], to[instructed]),
           "mask_push_to_instructed": cos((mean["cond"] - mean["mask"])[:2], to[instructed]),
           "neg_push_to_spot": cos((mean["cond"] - mean["negative"])[:2], to[SPOT[task]]),
           "mask_push_to_spot": cos((mean["cond"] - mean["mask"])[:2], to[SPOT[task]]),
           "instructed_dist_cm": float(np.linalg.norm(to[instructed]) * 100)}
    rows.append(row)
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

json.dump(rows, open(sys.argv[4], "w"), indent=1)
for phase in ["start", "approach", "pre-grasp"]:
    for same in [True, False]:
        sel = [r for r in rows if r["phase"] == phase and r["same_spot"] == same]
        print(phase, "distractor at instructed spot" if same else "third object at instructed spot",
              {k: round(float(np.mean([r[k] for r in sel])), 2) for k in
               ["noise", "cond_vs_negative", "cond_vs_mask", "cond_heads_to_spot", "neg_push_to_instructed", "mask_push_to_instructed", "neg_push_to_spot", "mask_push_to_spot"]})
