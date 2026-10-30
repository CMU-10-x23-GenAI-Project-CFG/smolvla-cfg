"""Policy-env smoke test: load the SmolVLA LIBERO checkpoint on CPU and run one chunk prediction.

    CUDA_VISIBLE_DEVICES="" python tests/policy_load_smoke.py
"""
import time

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

CKPT = "k1000dai/smolvla_libero_finetune"


def main():
    cfg = PreTrainedConfig.from_pretrained(CKPT)
    cfg.device = "cpu"
    t0 = time.time()
    policy = SmolVLAPolicy.from_pretrained(CKPT, config=cfg).eval()
    print(f"loaded in {time.time() - t0:.1f}s, params={sum(p.numel() for p in policy.parameters()) / 1e6:.0f}M")

    for name, buf in policy.named_buffers():
        if "buffer_" in name:
            print(f"  {name}: {tuple(buf.shape)} finite={bool(torch.isfinite(buf).all())}")

    torch.manual_seed(0)
    batch = {
        "observation.images.image": torch.rand(1, 3, 256, 256),
        "observation.images.wrist_image": torch.rand(1, 3, 256, 256),
        "observation.state": torch.zeros(1, 8),
        "task": "pick up the cream cheese and place it in the basket",
    }
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim)
    t0 = time.time()
    a1 = policy.predict_action_chunk(dict(batch), noise=noise.clone())
    print(f"chunk {tuple(a1.shape)} in {time.time() - t0:.1f}s (CPU)")
    a2 = policy.predict_action_chunk(dict(batch), noise=noise.clone())
    print(f"deterministic given noise: {torch.allclose(a1, a2)}  first action: {a1[0, 0].numpy().round(3)}")
    print("POLICY SMOKE OK")


if __name__ == "__main__":
    main()
