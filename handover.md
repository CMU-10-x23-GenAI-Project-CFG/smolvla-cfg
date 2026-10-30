# Project Handover — Adaptive, Reliability-Constrained Guidance for Vision–Language–Action Models

**Prepared:** 2026-10-24  
**Owner:** Akshit Raizada and two teammates, Carnegie Mellon University 10-423/623/723 Generative AI course (Fall 2026)  
**Status:** Research direction selected; no repository has been cloned, code modified, or experiment run by the assistant. All commands below are an initial setup plan, not verified execution logs.

## 0. Instructions to the next agent

You are helping a three-person student team **implement, benchmark, and write up** a course research project in roughly six weeks. The team has chosen **adaptive classifier-free/contrastive guidance for VLAs**, extending an existing published method. Start with the smallest executable baseline. Check upstream README, licenses, environment versions, open issues, GPU limits, and exact APIs before changing or running code. Do not claim novelty without a fresh literature check.

**First conversation with Akshit:** Ask what GPU/VRAM and compute host they have (local workstation vs CMU GPU cluster), whether they already cloned either repository, and whether they want you to directly implement setup in their current environment. Then work incrementally: install, smoke test, reproduce a paper result, instrument telemetry, build adaptive method, evaluate. If they lack GPUs, propose a remote inference server or smaller baseline. Do not assume physical robots.

**Priority:** Get a single baseline LIBERO-CF rollout to run, followed by a fixed-guidance comparison, before implementing adaptive guidance.

## 1. Research problem and proposed contribution

### Working title

**State-Adaptive and Reliability-Constrained Guidance for Vision–Language–Action Policies**

### One-paragraph pitch

Vision–language–action (VLA) policies often struggle when the visual scene includes competing objects or when language grounding is ambiguous. Contrastive Action Guidance (CAG), inspired by classifier-free guidance (CFG), improves language grounding by extrapolating from an unconditional action toward the conditional action. However, a large **fixed** guidance scale can oversteer actions and degrade physical task success. The proposed project investigates whether guidance can be varied **online** based on the state of a manipulation episode and the disagreement between the two action predictions, while constraining excessive action corrections. The intended contribution is a controlled study and (if supported by results) an inexpensive adaptive guide that improves the grounding-versus-success tradeoff without retraining the underlying VLA.

### Core mechanism

For a pretrained VLA with conditional and language-ablated/unconditional predictions,

```text
a_c = policy(obs, instruction)         # conditional predicted action/chunk
a_u = policy(obs, null_condition)      # unconditional predicted action/chunk
d   = a_c - a_u                        # semantic/conditional direction
a_g = a_u + omega * d                  # existing fixed-scale guidance
```

**Proposed change:** replace fixed `omega` with state-conditioned `omega_t = g_phi(z_t)`, and optionally bound the guidance correction using a meaningful normalized action-space metric. **Important:** this is schematic; consult the actual `serve_policy_TF.py` code to learn *where* CAG combines actions/flow-matching outputs, exact tensor shapes, clipping, null-conditioning, inference caching, etc. Do not assume the final action chunk is the combination point.

Input features `z_t` could include normalized conditional/unconditional disagreement by action component; trajectory/task progress; gripper state; end-effector/object distance if simulator privileged state is intentionally permitted; simple predictive uncertainty; short-term progress/failure heuristics. Start with deployable observation-derived features to avoid relying on ground truth unavailable on a real robot. Simulator-only features can be an oracle upper bound, **not** the main policy unless clearly labeled.

### Questions the experiments must answer

1. Is fixed CAG overguidance actually observable and reproducible on our exact base checkpoint and task subset?
2. Can phase/state-dependent scaling outperform **the best tuned fixed scale**, not just an arbitrary default?
3. Can a small learned controller outperform a well-designed heuristic schedule?
4. Does a bounded correction preserve object grounding while reducing motion execution failures?
5. Does it generalize to held-out instructions, distractors, object configurations, or task suites?
6. What is the latency/memory overhead of two VLA forward paths and adaptive gating?

### The key novelty caveat

**CFG for VLAs already exists. Dynamic/adaptive guidance in broader generative modeling also exists.** The project is not “introduce CFG to VLAs.” The genuine hypothesis is about a *state-aware, embodiment-aware, and reliability-constrained* control signal, with careful failure taxonomy, honest ablations, and held-out success-grounding tradeoff. A heuristic `omega = 2.0 when near object else 1.0` by itself is unlikely to be sufficiently novel for a research paper, though it is a useful course-project baseline.

## 2. Required prior work and source links

Read these **before** calling a technique novel or modifying internals:

1. **CAG / LIBERO-CF original project:** https://github.com/yuffish/libero-cf
2. **Contrastive Action Guidance paper:** https://arxiv.org/html/2602.17659v2
3. **CAG project website:** https://vla-cf.github.io/
4. **Physical Intelligence openpi:** https://github.com/Physical-Intelligence/openpi
5. **Official CMU course:** https://www.mlcourse.org/10423
6. **Project instructions:** https://www.mlcourse.org/10423/project
7. **Project proposal guidelines:** https://www.mlcourse.org/10423/project-proposal

Nearby/overlapping papers to inspect: **Stable Language Guidance for VLAs** (ACL 2026), **Failing Forward: Adaptive Failure-Informed Learning** (2026), **Habilis-β** (2026), **Align-then-Steer** (ICLR 2026), **CAST / counterfactual language-data VLA work**. Some may already cover parts of adaptive guidance, failure-aware steering, or action constraints. Research novelty must be positioned narrowly, with citations and comparisons.

## 3. Course constraints, milestones, and scope

- Course: CMU 10-423/623/723 Generative AI, Fall 2026; exactly **three team members**.
- Previous investigation of course pages established tentative milestones (verify official site in case of changes): **proposal November 6**, **midway check-in November 20**, **poster December 2**, **presentation December 4**, **final report December 10, 2026**.
- Need practical experiments and a defensible connection to **generative modeling**: discuss flow-matching policy inference and classifier-free/contrastive guidance. A purely robotics heuristic project without generative analysis is a weaker course fit.
- Time/compute constrained. **Do not** plan to train a foundation VLA from scratch, build a new simulator, collect physical data, or recreate OpenPI architecture.
- Teammates are comfortable with VLM/video and RL fine-tuning but have less robotics experience. Akshit has deep robotics control, perception, sim-to-real and real-time system experience, including a previous internship evaluating GR00T, π₀ and other VLA checkpoints on robots.
- Publication prospects are uncertain. Treat the main target as a solid course project; claim research-paper quality only if results and new findings warrant it.

## 4. Repo and compute setup

### Machine assumptions

- Preferred: Linux/Ubuntu host with NVIDIA CUDA GPU, substantial disk space for model checkpoints, and access to MuJoCo rendering.
- 24–48 GB VRAM is a pragmatic target for friction-free experiments, **not a verified hard minimum**; OpenPI inference can fit lower in some settings, but dual-branch CAG, JAX compilation, and concurrency affect peak memory. Check exact hardware, GPU drivers, CUDA, JAX/XLA dependencies, and upstream docs.
- Avoid combining the simulator and policy environments: LIBERO-CF's evaluation environment and the `openpi-cf` VLA server have different Python/dependency constraints.
- Separate GPU server and CPU/simulator jobs if necessary. Confirm network reachability and port mappings.

### Phase A — LIBERO-CF simulator/evaluation environment

Commands proposed from the source README, **re-verify upstream before executing**:

```bash
git clone https://github.com/yuffish/libero-cf.git
cd libero-cf
uv venv --python 3.8 --prompt libero_cf .venv
source .venv/bin/activate
uv pip sync requirements.txt requirements_libero.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy=unsafe-best-match
uv pip install -e packages/openpi-client
uv pip install -e .
```

Read the repo README for the **specific `openpi-cf` fork URL and exact revision** and clone that separately; do not mistakenly substitute upstream `openpi` if CAG relies on modified server scripts. Record `git rev-parse HEAD` for both repos.

### Phase B — Policy inference server

From the correct `openpi-cf` repository/environment, inspect its installation instructions, then run the original baseline (upstream example):

```bash
uv run scripts/serve_policy.py \
  policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
```

And training-free CAG (upstream example):

```bash
CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
uv run scripts/serve_policy_TF.py \
  --port 8000 \
  --guidance_scale 2.0 \
  policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=gs://openpi-assets/checkpoints/pi05_libero
```

**Important:** These are examples taken from upstream documentation in the previous conversation; no working run has been verified. Set port flags consistently for baseline and CAG; discover effective defaults and readiness checks. Model download may require Google Cloud Storage access. Log first checkpoint loading time, first rollout warm-up, compilation, latency, and memory.

### Phase C — Evaluate one task

In another terminal from the LIBERO-CF simulator repo:

```bash
source .venv/bin/activate
export PYTHONPATH="$PYTHONPATH:$PWD"
export LIBERO_CONFIG_PATH="$PWD/.libero"
python eval/main_cf.py \
  --args.task_suite_name libero_cf_spatial \
  --args.port 8000
```

Before the initial test, inspect `python eval/main_cf.py --help` and/or its CLI/config code. The above may execute the **entire task suite**, so identify the actual supported flags for **one task, one seed, a few rollouts**. For headless GPU-rendering problems, inspect documented EGL settings (`MUJOCO_GL=egl`) rather than blindly changing render dependencies.

### Deliverables for setup

- Both repositories cloned at recorded commits; reproducible environment spec or script.
- `setup.md` with host/GPU, Python, CUDA, installed versions, required credentials/endpoints, and commands that actually worked.
- One successful baseline policy rollout and a fixed CAG rollout on the **same** task/seed.
- Saved videos, action traces and metrics from both.
- Document failure causes and fixes, especially network/CUDA/JAX/rendering/version issues.

## 5. What robotics knowledge is needed

The benchmark is **simulated robotic manipulation**, not VLM QA. The robotics-specific work centers on faithfully analyzing and constraining actions.

### 5.1 Robot action semantics

- Identify exact simulator action format for the chosen policy, often a 7-dimensional end-effector incremental pose plus gripper command, schematically `[Δx,Δy,Δz,Δr_x,Δr_y,Δr_z,gripper]`. **Verify rather than assume** that this checkpoint uses this mapping.
- Inspect controller mode (`OSC_POSE` or another controller), reference frame (world/base/end-effector), translational and rotational units/scaling, gripper convention and action normalization/denormalization in OpenPI and LIBERO-CF.
- Do not clip arbitrary normalized policy vectors at a guessed constant and describe that as robot safety. Corrections should account for component-wise scales and valid command bounds.
- Verify action chunk length, which actions are committed before new observations, replanning/inference frequency, and whether CAG guides every step or the full chunk.

### 5.2 Manipulation phase and task progress

Suggested initial phases: **target disambiguation → approach → grasp → transport → placement/release**. First define robust, inspectable phase heuristics using end-effector distance, gripper state, object motion, contact, and (if needed for oracle analysis) simulator ground-truth object poses.

Distinguish input availability:

- **Deployment-compatible:** camera inputs, proprioception, action predictions, gripper command/history, instruction text.
- **Privileged simulator-only:** object ground-truth identities/poses, contact state not observable to policy, evaluator task completion labels. Use these for evaluation/oracle gates and explicitly mark any method trained on them.

### 5.3 Failure taxonomy and metrics

Record failure *type*, not merely binary success:

1. **Language grounding error:** selects/touches the wrong object or distractor.
2. **Approach/alignment error:** correct target but poor pre-grasp pose.
3. **Grasp failure:** misses, slips, or incorrectly opens/closes gripper.
4. **Transport/collision issue:** object lost, bad trajectory, collision or unstable movement.
5. **Placement/completion error:** reaches target area but fails the precise task.
6. **Compounding/recovery issue:** initial error leads to poor subsequent choices; cannot regain task progress.

Useful logged fields: object touched, completed, task length, phase, conditional/unconditional actions, guidance scale, Euclidean and per-component disagreement, guided action, gripper state, end-effector pose, object pose when available, action magnitudes, jerk/smoothness proxies, collisions where available, policy response latency, model GPU memory. Avoid claiming calibrated physical safety from simulator alone.

### 5.4 Experimental validity

- Compare methods under identical object states, random seeds, task and instruction, simulator parameters, evaluation budget, action postprocessing, and chunking/replanning frequencies.
- Keep full per-task and per-seed logs; report variation/confidence intervals, not only aggregate averages.
- Especially note inference latency and synchronization: Akshit saw a scheduler issue severely reduce VLA success during a previous internship, and hardware control timing matters to rollout behavior.
- Distinguish privileged-information experiments from observation-only experiments, and do not contaminate held-out tasks while tuning.

**Not necessary:** ROS/ROS2, MoveIt, IK solvers, physical Franka arms, sensors/calibration, or a custom robot controller unless the project scope explicitly expands beyond LIBERO simulation.

## 6. Datasets / benchmarks and baselines

Use available `LIBERO-CF` variants (verify exact config/task counts in checked-out repo):

| Suite | Previously identified size | Motivation |
| --- | ---: | --- |
| `libero_cf_spatial` | 15 tasks | Distractors / spatial language grounding |
| `libero_cf_spatial_focused` | 15 tasks | Focused spatial grounding |
| `libero_cf_object` | 10 tasks | Object selection |
| `libero_cf_long` | 10 tasks | Multi-stage and long-horizon behavior |
| `libero_cf_ood` | 15 tasks | Distribution shift / generalization |

Sizes are from prior upstream reading and may evolve. Consider a small standard `LIBERO` suite for non-CF success regression if time permits.

**Mandatory baselines:**

| ID | Method | Why |
| --- | --- | --- |
| B0 | Original pretrained π₀.₅, no CAG (`omega=1` if mathematically equivalent) | Base performance |
| B1 | Fixed CAG, tuned on validation; sweep e.g. `omega ∈ {1,1.5,2,2.5}` | Essential strong comparator |
| B2 | Phase-dependent hand-designed adaptive CAG | Tests whether easy heuristic already solves problem |
| M1 | Small learned state-dependent guidance controller | Main candidate contribution |
| M2 | Learned controller + normalized trust-region/correction limit | Tests additional reliability mechanism |

If possible also compare disagreement-only rule or uncertainty-only rule. **A learned gate must beat a tuned B1, not just vanilla policy.** If resource-limited, prioritize B0, B1, B2 and one clearly defined M1. More methods with weak evaluation are worse than fewer methods with repeatable results.

## 7. Implementation work packages — in order

### WP0 — Reproduce before innovation (1–3 days if compute works)

1. Check upstream project layout, evaluation architecture, checkpoints, and actual guidance mechanism.
2. Run a few episodes from one suite for B0 and B1 with identical seeds.
3. Record success, intended-object touch rate, latencies, checkpoint identifiers, plots/videos.
4. Confirm that scale `1` exactly matches the unmodified policy *in this code path*; if not, find normalization, random generation, or implementation discrepancies.
5. Deliver a reproducible command log and one short example video/trajectory comparison.

**Exit criterion:** Reproducible fixed-CAG result. Do not proceed while simulator/model behavior is opaque.

### WP1 — Diagnostics and instrumentation (1–3 days)

- Trace conditional and unconditional actions or internal guidance vectors, and identify the narrowest interface where `omega` can vary **per observation/chunk**.
- Add a lightweight config interface to a scheduler (`fixed`, `phase`, `learned`) with test cases ensuring fixed mode reproduces unmodified CAG output.
- Add per-step/chunk structured logging of guidance, disagreement, gripper, robot/object state and outcome. Avoid large image dumps by default.
- Make a script to aggregate metrics per task, seed and failure class; optionally save videos for qualitative diagnostics.

**Exit criterion:** One plot of failure/touch rate versus fixed guidance scale and a few labeled contrasting rollouts.

### WP2 — Hand-crafted adaptive baseline (2–4 days)

Simplest policies:

- Phase schedule: larger guidance when choosing/approaching an ambiguous target, smaller near grasp, during transport and placement.
- Disagreement schedule: use normalized ‖`a_c-a_u`‖ and/or a moving average to adapt `omega`.
- Correction limiter: constrain excess `a_g-a_c = (omega-1)(a_c-a_u)` by normalized translational/rotational/gripper component, especially near contact.

Sweep a few thresholds and guidance levels on **training/validation tasks only**. Verify that phase schedule does not accidentally read simulator ground truth in the main deployable variant.

**Exit criterion:** Reasonable heuristic B2 baseline to make learned model evaluation meaningful.

### WP3 — Learned gating (4–8 days)

Start with a very small MLP, contextual bandit, or constrained regression model `omega_t=g_phi(z_t)`. Potential features:

```text
z_t = [
  ||a_c - a_u|| by translation/rotation/gripper groups,
  norm(a_c), norm(a_u),
  recent action/gripper history,
  task-relative progress or a learned phase proxy,
  uncertainty/difference across action chunks,
  optional frozen visual/text embedding
]
```

Predict a bounded scalar scale, or at most a *small* number of group-specific scales if a scalar demonstrably fails. Do **not** jump to a large vision encoder/world model or end-to-end VLA training.

**Training challenge:** Episode-level binary success is a noisy, delayed label for a particular step's optimal guidance. Do not naively label each frame of a successful trajectory `high guidance` and failed trajectory `low guidance`; the causality is invalid. Options, from simpler to harder:

1. Fit against an explicit phase / disagreement heuristic as imitation, then improve via rollout-level tuning; honest about its limits.
2. Train a contextual bandit / simple policy with sparse episode rewards plus a penalty on large corrections. Requires enough rollouts.
3. If simulator supports save/restore, branch from exactly matched states into candidate guidance settings to generate paired local counterfactual outcomes. Verify full state restoration, randomness and action-chunk comparability. This is stronger but nontrivial.

Define scalar objective on *task success* and *language grounding* and correction cost; prefer transparent multi-metric reporting to a single arbitrary score. Always specify how the gate learned its labels/rewards.

### WP4 — Controlled evaluation and paper (5–8 days)

- Multiple tasks and held-out seeds; feasible run count dictated by GPU budget.
- Hold out some scenes/task categories or instruction variations for generalization if benchmark architecture allows it.
- Ablations: fixed/phase/learned scale; with/without correction bound; action disagreement vs gripper/phase features; oracle vs observation-only if useful.
- Report task success, correct-target/touch rate, negative side effects (motion failures, jerk/collisions), latency, sampling variance.
- Figure ideas: grounding-versus-success Pareto scatter; success vs fixed scale curve; guidance scale vs time aligned to task phase; exemplar failure/recovery clips.
- Write up negative results candidly: if state adaptation fails, quantify why (weak features, causal credit assignment, disagreement not uncertainty, shift in control frequency).

## 8. Division of responsibilities

**Akshit — robotics/simulation lead**

- Understand LIBERO/robosuite robot, gripper, control mode, pose/action parameterization and task evaluator.
- Own simulator rollout integrity, phase/failure definitions, physical action correction and behavior diagnostics.
- Analyze grounding failure vs control/actuation failure and latency effects.

**Teammate A — generative model / guidance lead**

- Read CAG and prior related guidance work; trace and modify the conditional/unconditional dual-path inference interface.
- Implement configurable fixed and adaptive guidance plus reliable logging; preserve fixed baseline semantics.

**Teammate B — learning/experiments lead**

- Build feature extraction/training for learned gate; consider bandit or lightweight RL only after working baseline.
- Own reproducible metrics and experiments, statistical summaries, visualizations and experiment tracking.

**Everyone:** Read the key papers, run at least one experiment, write proposal and report together. Separate ownership by modules and integrate early; avoid waiting for independent components until the last week.

## 9. Suggested calendar (starting Oct 24, 2026)

| Dates | Target |
| --- | --- |
| Oct 24–27 | Confirm compute; clone & install; run one B0/B1 matched-seed smoke test |
| Oct 28–Nov 6 | Fixed guidance sweep, failure taxonomy, first heuristic B2, proposal by Nov 6 |
| Nov 7–20 | Learned gate M1 and bounded variant M2 if feasible; midway results by Nov 20 |
| Nov 21–Dec 2 | Held-out tasks, repeated seeds, analysis, figures, poster by Dec 2 |
| Dec 3–4 | Final slide/demo polish and presentation |
| Dec 5–10 | Final report, code cleanup, reproducibility and submission |

Be willing to **cut M2** if setup/debugging eats into November. Preserve strong experimental comparison and writing deadlines.

## 10. Engineering practices and critical pitfalls

- **No code has been written yet** in this handover. No repository contents were inspected in this session. Revalidate flags against the current checkout.
- Log commit hash, checkpoint ID, Python/uv/PyTorch/JAX/MuJoCo/CUDA versions, GPU, seed, task ID and exact guidance config for every run.
- Be careful about differentiating *CFG*, *CAG*, *flow-matching velocity guidance*, and *final action interpolation*. Change the correct inference point.
- `omega=1` is supposed to reproduce the conditional prediction in the algebra, but may differ in system behavior if inference pathways differ. Test numerically and statistically.
- Don't let adaptation exploit privileged task-success information at test time.
- Don't normalize all action channels together without considering translation/rotation/gripper scales; clipping only after action denormalization may have different semantics than clipping before it.
- Prefer a small number of matched-seed rollouts for development, then adequately powered comparisons for publication claims.
- Do not count correct-target touch as full task success.
- Run-time overhead matters: dual forward passes may alter effective control frequency, so report total latency and chunk scheduling.
- Episode trajectories are highly correlated. Use **episode** and **task** as analysis units; avoid presenting frame counts as independent samples.
- Existing work may already include adaptive steering. The incremental novelty must be explicitly demonstrated and not just renamed.

## 11. Initial TODO checklist

- [ ] Ask Akshit for GPU model/VRAM/OS, cloud or cluster access, available time/budget.
- [ ] Ask which repo/environment they want the agent to work in and whether direct implementation is authorized.
- [ ] Read latest course project rubric and the upstream CAG code and paper.
- [ ] Verify `openpi-cf` fork URL/commit, model environment, and `pi05_libero` checkpoint requirements.
- [ ] Install simulator and policy server in separate, pinned environments.
- [ ] Run exactly 1–3 evaluation rollouts and save logs/video.
- [ ] Reproduce baseline vs fixed CAG; identify scale sweep cost.
- [ ] Inspect action tensors and how/where CAG applies its guidance.
- [ ] Add instrumentation without changing unmodified baseline outputs.
- [ ] Implement fixed-schedule and phase-adaptive guidance.
- [ ] Run first matched-seed success/grounding tradeoff analysis.
- [ ] Decide feature set/training signals for learned controller using measured failures.
- [ ] Train learned guide, test held-out suites, write figures and report.

## 12. The very next action

Ask:

> "What GPU machine do you have access to (GPU type, VRAM, Ubuntu/CUDA version), and have you already cloned `libero-cf` and the companion `openpi-cf` repo? If you want me to implement, give me the current repository/workspace path. I'll first reproduce one baseline episode, then instrument CAG before implementing adaptive guidance."

If Akshit says the first setup fails, obtain the **exact executed command and full traceback**, then diagnose the earliest failure. Avoid restarting the entire plan when only one dependency, model download, inference connection, or headless rendering issue is broken.
