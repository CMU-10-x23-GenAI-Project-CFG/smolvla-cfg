# smolvla-cfg

Classifier-free guidance variants for flow-matching VLAs (π0.5, SmolVLA) on
[LIBERO-CF](https://github.com/yuffish/libero-cf) ([paper](https://arxiv.org/abs/2602.17659)).

- **Part 1 (π0.5, inference only).** One shared per-step guided sampler, varied along three axes: what the negative
  branch contrasts against, how much and when guidance acts (w(τ)), and how the update enters the sampler (CFG vs.
  CFG++ / Rectified-CFG++). It also replicates the paper's π0.5 baseline and CAG numbers.
- **Part 2 (SmolVLA).** Break SmolVLA's name→table-spot shortcut by fine-tuning its action expert on swapped-identity
  demonstrations, then rerun the guidance comparison against a fine-tuned control.

## Layout

| Path | Contents |
|---|---|
| `cfgvla/spec.py` | Guidance spec (`method=cfg,neg=train,w=2,sched=early,k=3`), shared by both models |
| `cfgvla/tasks.py` | Per-task metadata: instructed object, distractor (from init-file hashes), negative prompts |
| `policy_server/pi05_cf/guided.py` | JAX guided sampler for π0.5: none / CAG / CFG / CFG++ / R-CFG++ / A-CFG |
| `policy_server/smolvla_cf/guided.py` | The same sampler in torch for SmolVLA |
| `policy_server/*/serve.py`, `common_serve.py` | Websocket servers, one spec per port, warm-up compiles, threaded inference |
| `policy_server/tests/` | Sampler checks: w=1 ≡ baseline, 1 step CFG ≡ CAG, CFG++ λ=0 ≡ unconditional, parity with upstream |
| `eval/run_cf.py` | Evaluator (upstream `main_cf.py` rollout + first grasp, attempted object, trial ranges, CRN noise seeds, capture) |
| `infra/runner.py`, `infra/plan.py` | Per-box server + evaluator pool (resumable); experiment plan → job files |
| `demos/scripted.py` | Scripted pick-and-place demos (Plan B / main plan) |
| `demos/swap_replay.py` | Swapped-identity replay of human demos (Plan A) |
| `demos/to_lerobot.py` | Original LeRobot dataset + new demos → merged LeRobot v2.1 dataset |
| `scripts/train_smolvla.sh` | Action-expert fine-tune (identical for treatment and control) |
| `analysis/fit_schedule.py` | Closed-form fitted schedule w*(τ) (Eq. 2); `combine_fits.py` adds shards |
| `analysis/shortcut.py` | Shortcut diagnostics: instruction/image/noise effects, guidance direction cosines |
| `analysis/summarize.py`, `analysis/collate.py` | Tables (Wilson CIs, paired McNemar vs. baseline) and figures |

## Setup (Ubuntu + NVIDIA GPU)

```bash
scripts/bootstrap_box.sh   # apt deps, uv, clones third_party/, builds envs/sim (py3.8), envs/policy (py3.10), openpi-cf (py3.11)
```

`third_party/` holds the pinned upstream code (libero-cf @ 8460457, LeRobot 0.3.3 @ b883328), fetched by
`scripts/fetch_third_party.sh`.

## Running experiments

```bash
python3 infra/plan.py p1-screen --boxes cfg-b:2 cfg-d:2          # writes jobs/p1-screen_<box>.json
python3 infra/runner.py jobs/p1-screen_cfg-b.json                 # on that box; re-run to resume
python3 infra/plan.py custom --specs best=method=cfgpp,neg=train,w=1 --trials 10 50 --boxes cfg-d:2 --tag=-confirm
```

Each unit is 10 trials of one task for one spec. Every request carries a `noise_seed` that depends only on
(suite, task, trial, chunk), so all methods see the same initial noise, and comparisons are paired.

Guidance specs: see `cfgvla/spec.py`. Negatives: `mask` (CAG's language mask), `empty`, `train` (the scene's training
instruction, DeLock), `generic` ("the bottle"), `other` (another object in the scene), `absent` (an object not in the
scene), `cond` (A-CFG: same prompt, re-noised uncertain chunk steps).

## Part 2 data

```bash
$SIM_PY demos/scripted.py --scene 0 --episodes 20 --out data/scripted     # every non-target object; CF pairs held out
$SIM_PY demos/swap_replay.py --hdf5-dir <LIBERO hdf5>/libero_object --scene 0 --out data/swap
envs/policy/.venv/bin/python demos/to_lerobot.py --base <k1000dai/libero> --demos data/scripted data/swap --out data/libero_swapped
scripts/train_smolvla.sh data/libero_swapped runs/swapped 8000           # treatment
scripts/train_smolvla.sh <k1000dai/libero> runs/control 8000             # control: same steps, original data only
```

## Results

```bash
uv run --no-project --with matplotlib --with numpy python analysis/collate.py   # -> results/report/RESULTS.md
```

## Tests

```bash
cd policy_server
PYTHONPATH=..:. ../envs/policy/.venv/bin/python -m pytest tests/test_policy.py
PYTHONPATH=..:.:../third_party/libero-cf/openpi-cf/src ../third_party/libero-cf/openpi-cf/.venv/bin/python -m pytest tests/test_pi05_guided.py
```
