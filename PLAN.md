# Negative-Condition Guidance for Small VLAs on LIBERO-CF — Project Plan

CMU 10-423/623/723 (Fall 2026), 3-person team. Last updated 2026-10-29. Supersedes the π0.5 / learned-gate plan in `handover.md`.

## 1. Question

VLAs often follow the *scene* rather than the *instruction*: told "pick up the cream cheese" in a layout where they were trained to pick up the alphabet soup, they grab the soup. Counterfactual Action Guidance (CAG) fixes some of this by extrapolating away from a language-free prediction. We ask:

- **RQ1** Does SmolVLA (0.5B) show the same vision-over-language failures on LIBERO-CF as the larger VLAs in the CAG paper?
- **RQ2** Does CAG transfer to SmolVLA, and where does over-guidance start (success vs. `w` curve)?
- **RQ3** Does *what we contrast against* matter? Null / empty prompt vs. a **counterfactual prompt naming the distractor** ("pick up the alphabet soup") vs. a deployable negative that doesn't use benchmark labels.
- **RQ4** Is guiding the flow-matching **velocity at every step** better than mixing **final action chunks** (what upstream CAG does)? Do projection/clipping fixes from image diffusion (Perp-Neg, APG) reduce over-guidance at high `w`?
- **RQ5 (stretch)** Do time-scheduled or agreement-gated guidance weights help?

## 2. Related work and positioning

| Work | What it does | Relation to us |
|---|---|---|
| CAG / LIBERO-CF (arXiv 2602.17659) | `a = a_u + w(a_c − a_u)`, null-language branch; π0, π0.5, OpenVLA-OFT, X-VLA. Code mixes **final chunks** in normalized space, shared noise | Benchmark + baseline we replicate |
| Stable Language Guidance (ACL 2026, 2601.04052) | Null-text CFG for VLAs, γ≈1.25–1.5 | Same family as CAG |
| DeLock (2604.23121, Bohg lab) | Per-step velocity CFG with **old instruction as negative prompt** on π0.5, post-training lock-in | **Closest prior work.** Negative-instruction guidance for VLAs is *not* new |
| TAG (2603.24584) | Negative branch = image with objects erased | Visual negative instead of text negative |
| ACG (2510.22201) | Negative branch = degraded attention; notes swapping the language condition can be unstable | Alternative negative |
| Composable Diffusion, Perp-Neg, Dynamic Negative Guidance, APG, CFG-Zero*, guidance interval | Image-diffusion negation, projection, clipping, schedules | Sources for our formulations |

**Our claimed contribution (narrow, defensible):** a controlled study of *negative-condition design* for counterfactual failures — distractor-named negatives vs. null/empty, action-level vs. velocity-level mixing, and over-guidance fixes — on a small open VLA, on LIBERO-CF. Re-check for new related work before the proposal and the final report.

## 3. Formulation

SmolVLA (LeRobot) samples a 50×7 action chunk by Euler-integrating a flow from noise at `t=1` to actions at `t=0` in 10 steps. With `x_t = t·ε + (1−t)·a`, the model predicts `v(x_t, t, c) ≈ ε − a`, and the implied clean action is `â(x_t, c) = x_t − t·v`. Language `c` enters through the cached prefix (images + tokens + state), so each extra condition costs one prefix pass plus one expert pass per step; we batch the branches.

Conditions: `c` = instruction, `∅` = language masked (upstream default) or empty string, `n` = negative prompt.

| ID | Phase | Mode | Rule | Inspired by |
|---|---|---|---|---|
| B0 | 1 | none | `v = v_c` | — |
| B1 | 1 | cag-action | `a = a_∅ + w(a_c − a_∅)`, two full rollouts of the ODE, **shared noise** | CAG code (replication) |
| M2a | 2 | neg-action | B1 with `∅ → n` | negative prompting |
| M1 | 2 | cfg-velocity | `v = v_∅ + w(v_c − v_∅)` at every step | standard CFG, Stable Lang. Guidance |
| M2b | 2 | neg-velocity | M1 with `∅ → n` | DeLock |
| S1 | 2 | schedules | `w(t)` constant / interval `[t_lo, t_hi]` / early-only | Guidance interval, CFG schedulers |
| M3 | 2 | compose | `v = v_∅ + w_c(v_c − v_∅) − w_n(v_n − v_∅)` (3 branches) | Composable Diffusion |
| M4 | 3 | perp-neg | `Δ_c = v_c − v_∅`, `Δ_n = v_n − v_∅`; `v = v_∅ + w_c·Δ_c − w_n·perp(Δ_n, Δ_c)` on the flattened chunk | Perp-Neg |
| M5 | 3 | apg-clip | on `â`: `Δ = â_c − â_n`, keep `Δ⊥ + η·Δ∥`, cap `‖Δ‖ ≤ r` (normalized units); `â_g = â_c + (w−1)Δ`, `v_g = (x_t − â_g)/t` | APG, CFG-Zero* |
| S2 | 3 | agreement-gated | `w_n(t) = w_0 · clip(1 − ‖â_c − â_n‖/τ, 0, 1)` — push hardest when instruction and counterfactual predict the *same* action (the vision-overrides-language signature) | Dynamic Negative Guidance |

Why M2 is a different object from B1: with shared noise, final-action mixing equals velocity CFG where each branch follows its **own unguided path**; the two agree for one Euler step and diverge through trajectory feedback. If both branches already commit to the distractor, `a_c − a_∅ ≈ 0` and action mixing cannot recover, whereas per-step guidance can change which object is chosen during the early, high-noise steps. This is the generative-modeling core of the report.

**Negative prompt sources (RQ3):**
- `null` — language tokens masked (upstream default); `empty` — `""` prompt.
- `cf-oracle` — instruction rewritten with the distractor from LIBERO-CF's condition file (e.g. `cream_cheese → alphabet_soup`). Uses benchmark labels ⇒ reported as an **upper bound**, never as deployable.
- `cf-deploy` — no benchmark labels: e.g. a VLM lists other graspable objects in the first frame and we average their negatives, or a generic negative. Decide after RQ3 oracle results.

Note: SmolVLA was not trained with language dropout, so `∅` is out of distribution — same as CAG's training-free variant. Report it, don't hide it.

## 4. Repository and environments

Own repo; `libero-cf` is a pinned, **unmodified** git submodule (MIT). Reasons: its patched `libero` package (conditions, touch tracking, CF suites) is the benchmark and must stay identical to upstream's for comparable numbers; the sim side is pinned to Python 3.8 while LeRobot needs ≥3.10, so policy and sim live in separate envs and talk over upstream's openpi WebSocket protocol anyway.

```
GenAI/
  third_party/libero-cf/      submodule @ 8460457 (do not edit)
  policy_server/              env "policy": Python 3.10+, LeRobot (pinned), torch
    guidance.py               all modes in §3, one config dataclass
    serve_smolvla.py          openpi_client-compatible WebSocket server
  eval/run_cf.py              wraps upstream main_cf.py: 256px images, negative prompts,
                              seed list, per-episode JSONL + per-step npz logs
  analysis/                   aggregate → tables/plots, bootstrap CIs
  configs/experiments/*.yaml  one file per run; filename = experiment ID
  scripts/                    setup_sim.sh, setup_policy.sh, smoke_test.sh, run_experiment.sh
  docker/                     fallback image (sim + policy) for teammates
  results/                    gitignored; synced to shared storage
  PLAN.md, SETUP.md
```

**Teammate setup target:** Ubuntu 22.04/24.04 + NVIDIA GPU + `uv`. `git clone --recursive`, `scripts/setup_sim.sh`, `scripts/setup_policy.sh`, `scripts/smoke_test.sh` (one episode, prints success + latency). Both envs locked with `uv.lock`; checkpoint auto-downloads from Hugging Face (`k1000dai/smolvla_libero_finetune`). Headless rendering via `MUJOCO_GL=egl`. Docker fallback for anyone whose machine fights MuJoCo. Every run logs git SHA, submodule SHA, checkpoint revision, package versions, GPU, seed, and full guidance config.

## 5. Experimental protocol

- **Suites:** `libero_cf_object` (10 tasks) and `libero_cf_spatial` (15) are primary; `libero_cf_ood` (15) is held out — hyperparameters frozen before it is run. Standard `libero_spatial`/`libero_object` used as a sanity check (baseline quality) and a regression check (guidance must not break normal tasks).
- **Matched comparisons:** same init states, seeds, replan horizon and action post-processing across all methods; shared initial noise across branches.
- **Budgets:** dev = 10 trials/task; reported = 50 trials/task (upstream default). Finalize after measuring episode wall-clock.
- **Metrics:** success and touch rate per condition (instructed object vs. counterfactual), overall success, action-chunk jerk, per-step latency, GPU memory. Episode and task are the units of analysis; report bootstrap CIs.
- **Tuning discipline:** `w` and other knobs chosen on `libero_cf_spatial` dev runs only.

## 6. Phases and timeline

Each phase must hit its exit criterion before the next one's results are trusted. Code for a later phase can be written early; its *experiments* wait.

### Phase 1 — Reimplement LIBERO-CF / CAG on SmolVLA (Oct 30 – Nov 6)

Goal: reproduce what upstream does, on our backbone, with our infrastructure.

| Step | Work | Exit criterion |
|---|---|---|
| 1.0 Setup (CPU-only) | Repo skeleton, submodule, both envs, checkpoint loads + one CPU forward pass, server↔client round-trip with a dummy policy | `smoke_test.sh` passes on CPU |
| 1.1 Baseline B0 (GPU) | SmolVLA on standard LIBERO spatial/object (10 trials/task), then all LIBERO-CF suites | Standard LIBERO ≥ ~70%; else debug obs/normalization before anything else |
| 1.2 CAG B1 | Port `serve_policy_TF.py` logic: two branches, shared noise, mix final chunks in normalized space; `∅` = masked tokens (default) and empty prompt | `w=1` reproduces B0 exactly |
| 1.3 Guidance-scale replication | `w ∈ {1, 1.5, 2}` (paper 1.5, README 2.0) on `libero_cf_object` + `libero_cf_spatial` | Touch/success per condition vs. B0; numbers in proposal |
| 1.4 (optional) VA variant | Upstream's second variant uses a separately trained language-unconditioned policy. For us this means fine-tuning SmolVLA on `k1000dai/libero` with empty prompts — GPU-days, so only if a GPU is free for long stretches | Unconditioned checkpoint + B1 with it |

**Proposal due Nov 6** uses Phase 1 results.

### Phase 2 — Assigned tasks + easy literature additions (Nov 7 – Nov 20)

Goal: the task list — stronger language guidance and better negatives — plus cheap, easily verified ideas from the literature.

| Step | Work | Exit criterion |
|---|---|---|
| 2.1 Push guidance harder | Extend sweep to `w ∈ {3, 4, 6}`; find where over-guidance starts | Success-vs-`w` curve with CIs, both suites |
| 2.2 Better negative ("bottle vs. phone") | M2a: instructed "pick up the phone", negative "pick up the bottle" (`cf-oracle`, from LIBERO-CF condition files) vs. null vs. empty | Null / empty / cf-oracle table at matched `w` |
| 2.3 Velocity vs. action (lit, easy) | M1, M2b: same rules applied per Euler step | 2×2 table: {null, cf-oracle} × {action, velocity} |
| 2.4 Schedules (lit, easy) | S1: guidance on early steps only / interval / constant | One table row per schedule at best `w` |
| 2.5 Compose (lit, easy) | M3: separate weights for "follow instruction" and "avoid distractor" | Result at a small `(w_c, w_n)` grid |

**Midway check-in Nov 20** uses Phase 2 results. Reported numbers at 50 trials/task.

### Phase 3 — Novel ideas from the literature (Nov 21 – Nov 28)

Goal: things not done for VLAs; each is an add-on to Phase 2 code and is cut cleanly if it doesn't work.

| Step | Work |
|---|---|
| 3.1 M4 Perp-Neg | Subtract only the part of the distractor direction orthogonal to the instruction direction (both prompts share "reach and grasp") |
| 3.2 M5 APG-clip | Guide the denoised action estimate, drop/scale the parallel component, cap the correction norm — action-space analogue of over-saturation fixes |
| 3.3 S2 agreement-gated | Push hardest when instruction and distractor branches agree (vision overriding language) |
| 3.4 cf-deploy | Negatives without benchmark labels, e.g. VLM lists other objects in the first frame |
| 3.5 Held-out evaluation | Freeze all hyperparameters, run `libero_cf_ood` + standard-LIBERO regression for the best Phase 1/2/3 methods |

Final result tables frozen **Nov 28**.

### Write-up

| Dates | Deliverable |
|---|---|
| Nov 29 – Dec 2 | Poster (Dec 2) |
| Dec 3 – 4 | Presentation (Dec 4) |
| Dec 5 – 10 | Final report, code cleanup, teammate reruns one result from a clean clone (Dec 10) |

Cut order if behind: 1.4 → 3.3 → 3.2 → 3.4 → 2.5. Never cut: Phase 1.1–1.3, 2.1–2.3 with matched seeds and CIs.

## 7. Ownership (confirmed 2026-10-30)

- **Akshit:** Phase 1 (SmolVLA baseline, CAG port, `w` replication); Phase 2.2 counterfactual negatives; rollout integrity, failure taxonomy.
- **Teammate A:** Phase 2.1, 2.3–2.5 guidance modes in `guidance.py`; Phase 3.1–3.3; unit tests that `w=1` ≡ B0.
- **Teammate B:** experiment runner, analysis/plots/CIs, results storage; Phase 3.4 cf-deploy; Phase 3.5 held-out runs.

## 8. GPU protocol (shared RTX 4090 on the dev box)

No GPU work while another job is on the card. All setup and tests run on CPU first; when a GPU slot is needed, ask for the card to be cleared and run a batch of queued experiments. Teammates with their own GPUs run disjoint experiment configs and push result JSONL to shared storage.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Community checkpoint is weak or obs preprocessing mismatches (flip, 256px, state layout) | P1 sanity check on standard LIBERO before any CF run; compare to SmolVLA paper's LIBERO numbers |
| Old checkpoint format vs. LeRobot ≥0.4 processor pipeline | Resolved: pinned LeRobot 0.3.3 |
| `∅` branch is out of distribution for SmolVLA | Report; compare masked vs. empty; negatives (`n`) are in distribution by construction |
| Rollout cost limits trial counts | Measure in P1; batch branches; run dev at 10 trials/task |
| Concurrent related work | Literature re-check at proposal and final report |

## 10. Open decisions

1. Shared results storage (Google Drive / HF dataset / W&B).
2. Repo hosting (GitHub org/private repo) for teammates.

Resolved: LeRobot pinned to 0.3.3 (loads the Aug-2025 checkpoint natively; 0.4+ needs a stats migration). Ownership per §7.
