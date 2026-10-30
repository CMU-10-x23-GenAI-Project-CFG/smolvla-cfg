# Setup

Two Python environments, run as two processes that talk over a WebSocket:

| Env | Python | What | Path |
|---|---|---|---|
| sim | 3.8 | LIBERO-CF simulator + upstream evaluator (`third_party/libero-cf`, unmodified) | `envs/sim/.venv` |
| policy | 3.10 | SmolVLA (LeRobot 0.3.3) + our guidance server (`policy_server/`) | `envs/policy/.venv` |

They are separate because the upstream sim stack is pinned to Python 3.8 (numpy 1.22, mujoco 3.2.3, robosuite 1.4.1) and LeRobot needs ≥3.10.

## Requirements

- Ubuntu 22.04/24.04, `git`, `curl`, [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (`pip install --user uv` works)
- NVIDIA GPU for real experiments (SmolVLA is ~0.5B params; both guidance branches fit in a few GB). CPU-only works for tests and a slow smoke test.
- Rendering libs: `sudo apt install libegl1 libgl1-mesa-dri libosmesa6` (EGL = GPU rendering, OSMesa = CPU rendering)
- ~15 GB disk (two envs, checkpoint, VLM backbone)

## Install

```bash
git clone --recursive <repo-url> GenAI && cd GenAI
scripts/setup_sim.sh       # ~5 min; also writes .libero/config.yaml
scripts/setup_policy.sh    # ~5 min; downloads the checkpoint
```

If you cloned without `--recursive`: `git submodule update --init --recursive`.

## Check it works

```bash
# CPU only, no GPU touched (~5-10 min for one episode)
scripts/smoke_test.sh

# Unit tests for the guidance math (CPU, ~1 min)
CUDA_VISIBLE_DEVICES="" envs/policy/.venv/bin/python -m pytest policy_server/tests -q

# On GPU
DEVICE=cuda MUJOCO_GL=egl scripts/smoke_test.sh
```

Knobs for `smoke_test.sh`: `SUITE`, `TASK` (0-indexed; `TASK=0` is file `01-...`), `MODE` (`none` | `cag-action`), `SCALE`, `PORT`, `DEVICE`, `MUJOCO_GL`.

## Running manually

```bash
source scripts/env.sh

# terminal 1: policy server
$POLICY_PY -m smolvla_cf.serve --port 8000 --mode cag-action --scale 2.0 --null mask

# terminal 2: upstream evaluator (resize_size 256 = the checkpoint's training resolution)
mkdir -p results/manual && cd results/manual
$SIM_PY $CF/eval/main_cf.py --args.task_suite_name libero_cf_object --args.port 8000 --args.resize_size 256
```

The evaluator writes `rollouts/<suite>-<timestamp>/` (videos, trajectories, log) in its working directory.

## Pinned versions (2026-10-30)

| Component | Version |
|---|---|
| libero-cf | `8460457bfca6e0ef2e856bc104e2c60b023ef2a7` |
| Checkpoint | `k1000dai/smolvla_libero_finetune` (Aug 2025; trained on `k1000dai/libero`, 40 LIBERO tasks, openpi-format obs) |
| LeRobot | 0.3.3 (loads this checkpoint natively; 0.4+ would need a normalization-stats migration) |
| torch / transformers | 2.7.1 / 4.51.3 |
| sim | Python 3.8.20, torch 1.11.0+cu113, mujoco 3.2.3, robosuite 1.4.1 |

## Troubleshooting

- **`ModuleNotFoundError: libero`**: `source scripts/env.sh` (puts `third_party/libero-cf` on `PYTHONPATH`, as upstream does).
- **LIBERO asks "Do you want to specify a custom path..."**: `LIBERO_CONFIG_PATH` isn't set; `source scripts/env.sh`.
- **EGL errors on headless machines**: try `MUJOCO_GL=osmesa` (slower, CPU).
- **Old NVIDIA driver** (torch 2.7.1 wheels need CUDA 12.x drivers, ≥ 525): update the driver, or ask before changing the torch index in `policy_server/pyproject.toml`.
