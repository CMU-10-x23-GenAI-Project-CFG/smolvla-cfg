"""SmolVLA wrapper that serves openpi-style LIBERO observations with optional contrastive guidance.

Phase 1 reimplements training-free CAG from libero-cf (openpi-cf/scripts/serve_policy_TF.py):
two sampling passes from the *same* initial noise, one with the instruction and one language-ablated,
mixed on the final action chunk in normalized action space:

    a = a_null + w * (a_cond - a_null)

`null="mask"` zeroes the language tokens and their attention mask (upstream default);
`null="empty"` re-tokenizes an empty prompt (upstream `--uncond_empty_prompt`).
"""

import dataclasses
import hashlib
import json
import pathlib
from typing import Literal

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.constants import ACTION, OBS_STATE
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from smolvla_cf.guided_sampling import Schedule, compose, contrast, perp_neg, sample_velocity_guided

DEFAULT_CHECKPOINT = "k1000dai/smolvla_libero_finetune"

# openpi LIBERO client keys -> SmolVLA checkpoint feature keys
IMAGE_KEYS = {
    "observation/image": "observation.images.image",
    "observation/wrist_image": "observation.images.wrist_image",
}


@dataclasses.dataclass
class GuidanceConfig:
    mode: Literal["none", "cag-action", "cfg-velocity", "compose", "perp-neg"] = "none"
    scale: float = 1.0
    scale_neg: float = 0.0
    null: Literal["mask", "empty", "cf"] = "mask"
    t_lo: float = 0.0
    t_hi: float = 1.0


class GuidedSmolVLA:
    def __init__(
        self,
        guidance: GuidanceConfig,
        checkpoint: str = DEFAULT_CHECKPOINT,
        device: str | None = None,
        seed: int = 0,
        return_branches: bool = False,
    ):
        self.guidance = guidance
        self.return_branches = return_branches
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(cfg.device)
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint, config=cfg).eval()
        self.config = self.policy.config
        self.seed = seed
        self.negatives = {}
        path = pathlib.Path(__file__).resolve().parents[2] / "configs/cf_negatives.json"
        if path.exists():
            for table in json.loads(path.read_text()).values():
                self.negatives.update(table)

    @property
    def metadata(self) -> dict:
        return {
            "policy": "smolvla",
            "guidance": dataclasses.asdict(self.guidance),
            "chunk_size": self.config.chunk_size,
            "action_dim": self.config.action_feature.shape[0],
        }

    def _to_batch(self, obs: dict) -> dict:
        batch = {OBS_STATE: torch.tensor(np.array(obs["observation/state"]), dtype=torch.float32)[None]}
        for src, dst in IMAGE_KEYS.items():
            img = torch.from_numpy(np.array(obs[src]))  # HWC uint8, copied (msgpack buffers are read-only)
            batch[dst] = img.permute(2, 0, 1)[None].float() / 255.0
        batch = {k: v.to(self.device) for k, v in batch.items()}
        batch["task"] = str(obs["prompt"])
        return batch

    def noise_for(self, obs: dict) -> torch.Tensor:
        """Initial flow-matching noise as a function of (seed, observation) only.

        Independent of call order, so sharded and sequential evaluations match, and every guidance mode sees
        the same noise whenever it reaches the same state. The prompt is excluded so that runs differing only
        in instruction are noise-matched too. Drawn on CPU so it is identical across devices.
        """
        h = hashlib.blake2b(self.seed.to_bytes(8, "little", signed=True), digest_size=8)
        for key in ("observation/state", *IMAGE_KEYS):
            h.update(np.ascontiguousarray(obs[key]).tobytes())
        generator = torch.Generator().manual_seed(int.from_bytes(h.digest(), "little") & (2**63 - 1))
        shape = (1, self.config.chunk_size, self.config.max_action_dim)
        return torch.randn(shape, generator=generator).to(self.device)

    def _null_language(self, batch: dict, lang_tokens: torch.Tensor, lang_masks: torch.Tensor):
        if self.guidance.null == "mask":
            return torch.zeros_like(lang_tokens), torch.zeros_like(lang_masks)
        if self.guidance.null == "empty":
            return self.policy.prepare_language({**batch, "task": ""})
        return self._counterfactual_language(batch, lang_tokens, lang_masks)

    def _counterfactual_language(self, batch: dict, lang_tokens: torch.Tensor, lang_masks: torch.Tensor):
        negative = self.negatives.get(batch["task"])
        if negative is None:
            return torch.zeros_like(lang_tokens), torch.zeros_like(lang_masks)
        return self.policy.prepare_language({**batch, "task": negative})

    @torch.no_grad()
    def infer(self, obs: dict) -> dict:
        batch = self.policy._prepare_batch(self._to_batch(obs))  # normalizes state
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        lang_tokens, lang_masks = self.policy.prepare_language(batch)

        noise = self.noise_for(obs)

        def sample(tokens, masks):
            # sample_actions integrates in place, so each branch gets its own copy of the shared noise.
            return self.policy.model.sample_actions(images, img_masks, tokens, masks, state, noise=noise.clone())

        a_cond = sample(lang_tokens, lang_masks)
        out = {}
        if self.guidance.mode == "none":
            actions = a_cond
        elif self.guidance.mode == "cag-action":
            a_null = sample(*self._null_language(batch, lang_tokens, lang_masks))
            actions = a_null + self.guidance.scale * (a_cond - a_null)
            if self.return_branches:
                out["actions_cond"] = self._unnormalize(a_cond)
                out["actions_null"] = self._unnormalize(a_null)
        elif self.guidance.mode in ("cfg-velocity", "compose", "perp-neg"):
            actions = self._velocity_guided(batch, images, img_masks, state, noise, lang_tokens, lang_masks)
        else:
            raise ValueError(f"unknown guidance mode {self.guidance.mode!r}")

        out["actions"] = self._unnormalize(actions)
        return out

    def _velocity_guided(self, batch, images, img_masks, state, noise, lang_tokens, lang_masks):
        g = self.guidance
        cond = (lang_tokens, lang_masks)
        null = (torch.zeros_like(lang_tokens), torch.zeros_like(lang_masks))
        if g.mode == "cfg-velocity":
            branches = {"cond": cond, "neg": self._null_language(batch, lang_tokens, lang_masks)}
            combine = contrast(g.scale)
        else:
            branches = {"cond": cond, "null": null, "neg": self._counterfactual_language(batch, lang_tokens, lang_masks)}
            action_dim = self.config.action_feature.shape[0]
            combine = compose(g.scale, g.scale_neg) if g.mode == "compose" else perp_neg(g.scale, g.scale_neg, action_dim)
        schedule = Schedule(g.t_lo, g.t_hi)
        return sample_velocity_guided(self.policy.model, images, img_masks, state, noise, branches, combine, schedule)

    def _unnormalize(self, actions: torch.Tensor) -> np.ndarray:
        actions = actions[:, :, : self.config.action_feature.shape[0]]
        actions = self.policy.unnormalize_outputs({ACTION: actions})[ACTION]
        return actions[0].float().cpu().numpy()
