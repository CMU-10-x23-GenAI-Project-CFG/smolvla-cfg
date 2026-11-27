import time

import numpy as np
import torch
from lerobot.constants import ACTION, OBS_STATE
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from cfgvla import tasks as _tasks
from cfgvla.spec import Spec
from smolvla_cf.guided import guided_sample

DEFAULT_CHECKPOINT = "k1000dai/smolvla_libero_finetune"


class SmolVLA:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device=None):
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint).eval()
        if device is not None:
            self.policy.to(device)
            self.policy.config.device = device
        self.device = next(self.policy.parameters()).device
        self.fallback_seed = 0

    def to_batch(self, obs):
        return {
            OBS_STATE: torch.tensor(np.array(obs["observation/state"]), dtype=torch.float32, device=self.device)[None],
            "observation.images.image": self.to_image(obs["observation/image"]),
            "observation.images.wrist_image": self.to_image(obs["observation/wrist_image"]),
            "task": str(obs["prompt"]),
        }

    def to_image(self, image):
        return torch.from_numpy(np.array(image)).to(self.device).permute(2, 0, 1)[None].float() / 255.0

    def prepare(self, obs, spec: Spec):
        """Normalized model inputs for the conditional and the negative branch."""
        batch = self.policy._prepare_batch(self.to_batch(obs))
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        prompt = batch["task"]
        if spec.method == "none" or spec.neg in ("mask", "cond"):
            tokens, masks = self.policy.prepare_language(batch)
            lang_c = (tokens, masks)
            if spec.method == "none" or spec.neg == "cond":
                lang_n = lang_c
            else:
                lang_n = (torch.zeros_like(tokens), torch.zeros_like(masks))
        else:
            negative = _tasks.negative_prompt(str(obs["suite"]), int(obs["task_id"]), spec.neg)
            # tokenize both prompts together so they are padded to the same length
            tokens, masks = self.policy.prepare_language({**batch, OBS_STATE: batch[OBS_STATE].repeat(2, 1),
                                                          "task": [prompt, negative]})
            lang_c, lang_n = (tokens[:1], masks[:1]), (tokens[1:], masks[1:])
        return images, img_masks, state, lang_c, lang_n

    def noise(self, seed):
        cfg = self.policy.config
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=gen).to(self.device)
        return noise, torch.Generator(device=self.device).manual_seed(seed + 1)

    @torch.no_grad()
    def infer(self, obs, spec: Spec):
        start = time.monotonic()
        if "noise_seed" in obs:
            seed = int(obs["noise_seed"])
        else:
            seed, self.fallback_seed = self.fallback_seed, self.fallback_seed + 1
        noise, gen = self.noise(seed)
        images, img_masks, state, lang_c, lang_n = self.prepare(obs, spec)
        x0 = guided_sample(self.policy.model, images, img_masks, state, lang_c, lang_n, noise, spec, generator=gen)
        actions = x0[:, :, : self.policy.config.action_feature.shape[0]]
        actions = self.policy.unnormalize_outputs({ACTION: actions})[ACTION]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {"actions": actions[0].cpu().numpy(), "infer_ms": (time.monotonic() - start) * 1000.0}
