# Classifier-free guidance and prompt-contrast steering for VLAs

Code for our 10-423 course project. We test classifier-free guidance (CFG) variants and prompt-contrast steering on two
flow-matching vision-language-action policies, π0.5 and SmolVLA, on
[LIBERO-CF](https://github.com/yuffish/libero-cf) ([paper](https://arxiv.org/abs/2602.17659)). In LIBERO-CF the
instruction names one object while another object stands where the policy learned to grasp during training.

## Layout

| Path | Contents |
|---|---|
| `setup/` | Environment setup: `bootstrap_box.sh` (everything), `setup_sim.sh`, `setup_policy.sh`, `fetch_third_party.sh`, `env.sh` |
| `cfgvla/` | Guidance spec (`method=cfg,neg=train,w=2,sched=early,k=3`) and per-task metadata shared by both models |
| `policy_server/pi05_cf/` | π0.5 servers and samplers (table below) |
| `policy_server/smolvla_cf/` | SmolVLA servers and samplers (table below) |
| `policy_server/tests/` | Sampler and server tests |
| `eval/` | Evaluators: `run_cf.py` (paired, seeded rollouts), `cf_client.py` and `cf_client_place.py` (first grasp, held-out trials, moved objects) |
| `experiments/replication/` | Rerunning the paper's π0.5 baseline and CAG and comparing with its Table III |
| `experiments/runners/` | Job planner and per-box runner, pooled cell runners, the shared GPU queue, the first SmolVLA sweep |
| `experiments/stages/` | Run chains for each round of π0.5 experiments (`b0` to `g`, `t`) |
| `experiments/cluster/` | Launchers for NCSA Delta (Slurm), vast.ai and Modal |
| `experiments/jobs/` | Job files written by `plan.py` |
| `training/` | Scripted and swapped-identity demonstrations, dataset merge, SmolVLA fine-tune |
| `analysis/` | Tables, confidence intervals and paired tests, schedule fits, shortcut diagnostics, first-grasp counts |
| `analysis/pi05/` | Reports for the π0.5 steering and placement experiments |
| `analysis/early_sweep/` | First-grasp tracking, object positions and input-reliance checks from the first sweeps |
| `probes/` | π0.5 internals: residual-stream directions, sparse autoencoders, KV routes, base-checkpoint transplant, latency |
| `figures/` | Report and poster figures |
| `third_party/` | libero-cf @ 8460457 and LeRobot 0.3.3 @ b883328, fetched by `setup/fetch_third_party.sh` (not committed) |

### Policy servers

| File | What it does |
|---|---|
| `pi05_cf/guided.py`, `serve.py`, `../common_serve.py` | Shared per-step sampler for π0.5: none / CAG / CFG / CFG++ / R-CFG++ / A-CFG, one spec per port |
| `pi05_cf/serve_base.py` | First π0.5 server: final-chunk CAG with a mask or negative-prompt branch |
| `pi05_cf/serve_step.py`, `serve_cfgpp.py`, `serve_multi.py`, `serve_all.py` | Per-step guidance, CFG++, several negatives at once, control prompts |
| `pi05_cf/serve_resid.py`, `serve_steer.py`, `steer_ops.py` | Residual-stream steering at a chosen layer |
| `pi05_cf/serve_pool.py`, `serve_combo.py` | Pooled steering server, steering combined with velocity guidance |
| `pi05_cf/serve_tier2.py`, `serve_tier3.py`, `samplers_cache.py`, `kv_tools.py` | Final servers: gates, CFG only when unsure, cached lower layers, velocity schedules |
| `pi05_cf/make_controls*.py`, `make_place.py` | Control prompts and moved-object placements (`controls*.json`, `place_v1.json`) |
| `smolvla_cf/guided.py`, `policy.py`, `serve.py` | The π0.5 per-step sampler in torch |
| `smolvla_cf/guidance.py`, `policy_perstep.py`, `serve_perstep.py` | Per-step CFG with strength schedules (constant, early-k, fitted) and the original final-chunk CAG |

## Setup (Ubuntu + NVIDIA GPU)

```bash
setup/bootstrap_box.sh   # apt deps, uv, clones third_party/, builds envs/sim (py3.8), envs/policy (py3.10), openpi-cf (py3.11)
source setup/env.sh      # in every terminal
```

Allow about 40 GB of disk. Checkpoints download on first use. Without EGL, run `export MUJOCO_GL=osmesa` before
sourcing `env.sh`.

## π0.5 steering and guidance

`run_pool_cells_args.sh` starts one server with a port per config, runs the evaluator for every task and config, and
writes `results/<root>/<config>/`. A config is `<negative>_w<scale>`. The best method in the report (steering, plus
CFG only when the policy is unsure) on the held-out trials:

```bash
SERVER=serve_tier3.py FIRST_TRIAL=10 TRIALS=40 \
  experiments/runners/run_pool_cells_args.sh pi05_heldout baseline,s.neg.L11.gate.unsure.hyb200_w2
python3 analysis/pi05/report_pooled.py pi05_heldout --trials 10-49
```

For many runs, put lines in a queue file and start one worker per GPU with `experiments/runners/queue_local.sh` (one
host) or `experiments/cluster/vast_tier2.sh` (rented hosts). Each line is
`label|root|configs|suite|first_trial|trials|tasks|client_args|env`.

The paper replication runs `experiments/replication/paper_queue.sh` against two servers on ports 8000 and 8001, and
`paper_compare.py` puts the result next to the paper's numbers.

## Paired sampler comparison

```bash
python3 experiments/runners/plan.py p1-screen --boxes cfg-b:2 cfg-d:2          # writes experiments/jobs/p1-screen_<box>.json
python3 experiments/runners/runner.py experiments/jobs/p1-screen_cfg-b.json    # on that box; re-run to resume
python3 experiments/runners/plan.py custom --specs best=method=cfgpp,neg=train,w=1 --trials 10 50 --boxes cfg-d:2 --tag=-confirm
```

Each unit is 10 trials of one task for one spec. Every request carries a `noise_seed` that depends only on
(suite, task, trial, chunk), so all methods see the same initial noise and comparisons are paired.

Negatives (see `cfgvla/spec.py`): `mask` (CAG's language mask), `empty`, `train` (the scene's training instruction),
`generic` ("the bottle"), `other` (another object in the scene), `absent` (an object not in the scene), `cond` (A-CFG:
same prompt, re-noised uncertain chunk steps).

## SmolVLA per-step guidance

```bash
$POLICY_PY -m smolvla_cf.serve_perstep --port 8000 --null negative --scale 2.0 --schedule early --early-k 4
mkdir -p results/early_k4 && cd results/early_k4
$SIM_PY $CF/eval/main_cf.py --args.task_suite_name libero_cf_object --args.port 8000 --args.resize_size 256 --args.num_trials_per_task 10
```

Without `--schedule` the server mixes only the final action chunk, as CAG does. `python analysis/first_grasp.py
results/early_k4` counts first grasps and placements. `analysis/fit_schedule_perstep.py` fits w*(τ) from saved
velocities (run with `PYTHONPATH=policy_server`).

## SmolVLA fine-tune on swapped identities

```bash
$SIM_PY training/demos/scripted.py --scene 0 --episodes 20 --out data/scripted     # every non-target object; CF pairs held out
$SIM_PY training/demos/swap_replay.py --hdf5-dir <LIBERO hdf5>/libero_object --scene 0 --out data/swap
envs/policy/.venv/bin/python training/demos/to_lerobot.py --base <k1000dai/libero> --demos data/scripted data/swap --out data/libero_swapped
training/train_smolvla.sh data/libero_swapped runs/swapped 8000           # treatment
training/train_smolvla.sh <k1000dai/libero> runs/control 8000             # control: same steps, original data only
```

## Results and figures

```bash
uv run --no-project --with matplotlib --with numpy python analysis/collate.py   # -> results/report/RESULTS.md
python3 figures/make_figures.py                                                 # -> results/figures/
```

## Tests

```bash
cd policy_server
CUDA_VISIBLE_DEVICES= PYTHONPATH=..:. ../envs/policy/.venv/bin/python -m pytest \
  tests/test_policy.py tests/test_policy_perstep.py tests/test_guidance.py tests/test_policy_guidance.py
OPENPI=../third_party/libero-cf/openpi-cf
JAX_PLATFORMS=cpu PYTHONPATH=..:.:$OPENPI/src:pi05_cf $OPENPI/.venv/bin/python -m pytest tests -m "not model" \
  --ignore=tests/test_policy.py --ignore=tests/test_policy_perstep.py --ignore=tests/test_guidance.py --ignore=tests/test_policy_guidance.py
```

Tests marked `model` load the π0.5 checkpoint and need a GPU.
