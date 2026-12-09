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
| `smolvla_cf/guided.py`, `policy.py`, `serve.py` | Per-step guided SmolVLA sampler (torch port of `pi05_cf/guided.py`), its policy wrapper and server |
| `smolvla_cf/guidance.py`, `policy_perstep.py`, `serve_perstep.py` | Per-step CFG with strength schedules (constant, early-k, fitted) and the original final-chunk CAG |

## Which code ran which experiment

| Report part | Code |
|---|---|
| Replication | `experiments/replication/` (first runs against the paper's baseline and CAG servers), then `run_pi05_cells.sh` with `serve_all.py` on Delta (`experiments/cluster/delta_*`) for the 50-trial runs |
| Pilot on SmolVLA | `experiments/runners/run_sweep.py` with `smolvla_cf/serve_perstep.py`, then `analysis/early_sweep/` (first grasps, object positions, input swaps, guidance direction) |
| Velocity guidance, negatives, schedules, A-CFG | π0.5: `serve_step.py` and `serve_cfgpp.py`, run on Modal (`experiments/cluster/modal_cf.py`) and Delta. Paired comparison: `cfgvla/`, `pi05_cf/guided.py`, `serve.py`, `plan.py`, `runner.py`, `eval/run_cf.py`, `analysis/collate.py`, `analysis/fit_schedule.py`. SmolVLA schedules: `smolvla_cf/guidance.py`, `analysis/first_grasp.py`, `analysis/fit_schedule_perstep.py` |
| Why the training prompt works | `serve_multi.py` and `make_controls*.py`, run by `stages/b1_batch.sh`, `b2_rollouts.sh` and `b3_matrix.sh` through `run_pi05_cells.sh` and `run_cells_v2.sh` |
| Probes that did not work (research log) | `probes/`, run by `stages/b2_probes.sh` (KV routes), `d_probe.sh` (residual stream, sparse autoencoders, binding) and `t_transplant.sh` (keys from the base checkpoint) |
| Steering inside the model | `serve_resid.py`, `serve_steer.py` and `steer_ops.py`, screened offline by `stages/e_steer.sh` and run through the cell runners with `SERVER=serve_resid.py` or `serve_steer.py` |
| Main results | `serve_pool.py` (`stages/f_local.sh`), `serve_combo.py` (`stages/g_local.sh`, tier 1), `serve_tier2.py` and `serve_tier3.py` (tiers 2 to 4 through the queue runners), reported with `analysis/pi05/report_pooled.py` and `stats.py` |
| Error analysis, moved objects | `make_place.py`, `stages/d_place.sh`, `run_place_cells.sh`, `eval/cf_client_place.py`, `analysis/pi05/report_place.py`, `positions.py` |
| Hardware and timing | `probes/latency.py` |
| SmolVLA fine-tune | `training/` |
| Figures | `figures/make_figures.py`, `analysis/pi05/figures.py` |

### Cell runners (`experiments/runners/`)

| Script | Use |
|---|---|
| `run_pi05_cells.sh` | One server per batch of cells, upstream LIBERO-CF evaluator. Modal and Delta runs (`delta_cells.slurm`) |
| `run_cells_v2.sh` | Same, with `eval/cf_client.py` (first grasp, trial ranges). Stage b runs |
| `run_place_cells.sh` | Moved-object placements with `eval/cf_client_place.py` |
| `run_pool_cells.sh` | One pooled server and several evaluator workers per GPU. Stages f and g |
| `run_pool_cells_args.sh` | Same, plus per-line client arguments. Used by the queue runners |
| `run_sweep.py`, `sweep_watchdog.py`, `queue_screen.sh` | First SmolVLA and π0.5 sweeps. The watchdog stops runs when memory or temperature limits are hit |
| `resume_local.sh` | Restarts the local stage chains after a reboot |
| `export_results.py` | Packs per-episode results into CSV files for sharing |

### Stage scripts (`experiments/stages/`)

Each round of π0.5 experiments has a chain script. They run in order and write under `results/`.

| Script | What it ran |
|---|---|
| `b0_checks.sh`, `b0_va.sh`, `aa_check.py` | Checks on a new host: tests, two identical runs compared step by step (`aa_check.py`), and the CAG-VA checkpoint |
| `b1_batch.sh` | First control and negative-prompt runs on CF-Object and standard LIBERO-Object |
| `b2_probes.sh`, `b2_rollouts.sh` | KV-route probes, and CF-Spatial runs |
| `b3_matrix.sh` | Every (scene, object) pair, for the support analysis |
| `d_checks.sh`, `d_probe.sh`, `d_place.sh` | Tests, residual-stream and sparse-autoencoder probes, and moved-object runs |
| `e_steer.sh` | Conceptor steering probes and screen |
| `f_local.sh` | Pooled steering screens and confirmations |
| `g_local.sh` | Steering combined with velocity guidance (tier 1) |
| `t_transplant.sh` | Key transplant from the base checkpoint |

### Notes

- Scripts in `analysis/` that import `cfgvla`, `smolvla_cf` or `pi05_cf` need `PYTHONPATH=.:policy_server`, plus
  `third_party/libero-cf/openpi-cf/src` for π0.5 code.
- `experiments/cluster/delta_cells.slurm` sources `~/GenAI/delta_env.sh` on Delta, which sets `REPO` and the checkpoint
  cache (`OPENPI_DATA_HOME`). The Slurm account is the course allocation. `VAST_SSH_KEY`, `MODAL_PROFILE` and
  `PRANEET_RESULTS` override machine-specific defaults.
- The shell runners use `set -uo pipefail` without `-e` so that one failed cell does not stop a batch.
- `experiments/jobs/*.json`, `policy_server/uv.lock`, `pi05_cf/controls*.json`, `pi05_cf/place_v1.json` and
  `analysis/pi05/*.json` are generated data, not code.

## Setup (Ubuntu + NVIDIA GPU)

```bash
setup/bootstrap_box.sh   # apt deps, uv, clones third_party/, builds envs/sim (py3.8), envs/policy (py3.10), openpi-cf (py3.11)
source setup/env.sh      # in every terminal
```

Allow about 40 GB of disk. Checkpoints download on first use. Without EGL, run `export MUJOCO_GL=osmesa` before
sourcing `env.sh`.

## π0.5 steering and guidance

`run_pool_cells_args.sh` starts one server with a port per config, runs the evaluator for every task and config, and
writes `results/<root>/<config>/`. A config is `<negative>_w<scale>`. Trials run from `FIRST_TRIAL` up to, not
including, `TRIALS`, and cells that already finished are skipped, so rerunning a command only redoes failed cells. The best method in the report (steering, plus
CFG only when the policy is unsure) on the held-out trials:

```bash
SERVER=serve_tier3.py FIRST_TRIAL=10 TRIALS=50 \
  experiments/runners/run_pool_cells_args.sh pi05_heldout baseline,s.neg.L11.gate.unsure.hyb200_w2
python3 analysis/pi05/report_pooled.py pi05_heldout --trials 10-49
```

For many runs, put lines in a queue file. Each line is
`label|root|configs|suite|first_trial|trials|tasks|client_args|env`.

- `experiments/runners/queue_worker.sh` takes lines from `results/local_logs/queue_vast.txt` and runs them on one GPU.
  `experiments/cluster/vast_tier2.sh` starts one worker per GPU on a rented host. Only this worker reads the `env` field.
- `experiments/runners/queue_local.sh` is a single runner for one local GPU. It reads `results/local_logs/queue.txt`
  and ignores the `env` field.
- `experiments/runners/queue_push.sh` puts lines at the top of a queue under its lock.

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
