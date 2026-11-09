# doomJepa: planning Doom in a learned latent space on the Neural Engine (proposal, 2026-11-09)

## Question

Can a small action-conditioned latent world model, trained without pixels as a target and running on the Apple Neural
Engine, predict the consequences of actions and choose moves well enough to steer an agent through Freedoom?

A companion project asks whether a model can *render* the game. This asks whether a model can
*plan* in it: the engine still draws every frame, and the model only has to know where an action leads. Prediction
happens in an embedding, so the model spends no capacity on texture detail, which is where the diffusion model's error
lives.

## What the literature suggests (to be checked before the pre-registration)

- **V-JEPA 2-AC** (Meta, 2025): a frozen self-supervised video encoder plus an action-conditioned predictor trained on
  about 60 hours of unlabelled robot video, planning by sampling action sequences (CEM) toward a goal image's
  embedding. Zero-shot pick-and-place on real arms.
- **DINO-WM** (2024): frozen DINOv2 patch features, a ViT predictor, MPC toward a goal image; beats pixel-space world
  models on navigation and manipulation benchmarks from offline data.
- **PLDM** (Sobal et al., 2025): JEPA-style latent dynamics trained from scratch on reward-free, low-quality offline
  data plans better than model-free offline RL when the data is random or suboptimal, and generalises better to new
  layouts. That is our data: half momentum-random, half replayed agent games.

Gap: none of these runs the planner on a phone-class accelerator, and none is a first-person shooter with
discontinuities (doors, lifts, teleports, monsters).

## Data (shared, nothing re-recorded)

The 1M frames recorded for a companion project: 128x96, 35 tics/s, MAP01–03, half random and half exact agent replays, each
with its 8-channel actions and (x, y, angle, health) per tic. They move to `/Volumes/Scratch/doom/data` and are read
through `ext/data` read-only. Same test split (last 10 % per source, part a for selection, part b for the final
reading).

**Added:** about 170k random frames each on development maps **MAP04 and MAP06**, never trained on, as the
cross-map test. This tests generalisation to unseen layouts without touching a held-out map.

## Model

- **Encoder, two arms:**
  - **A (frozen):** DINOv2 ViT-S/14 (21M, local weights) on 224x168 upsampled frames, giving 16x12 patch tokens.
  - **B (from scratch):** a ~10M conv encoder trained jointly with the predictor. The target encoder is an EMA copy,
    with variance and covariance regularisation against collapse (the PLDM recipe).
  - Arm A is the strong default; arm B is the one that fits the ANE budget best.
- **Predictor:** a ~20M transformer over the latent tokens of 4 context frames plus the action sequence (AdaLN on
  actions). It predicts the next frame's latent and is trained with teacher forcing plus a multi-step rollout loss
  (8 steps).
- **Planner:** CEM or MPPI over 8–16-tic action sequences, with the cost being the distance to a goal frame's latent.
  It replans every 4 tics, and everything except sampling runs as Core ML graphs on CPU_AND_NE through
  `coreml_cache`.

## Experiments

- **J1, does the latent know where you are and where you will be?**
  - **Probe:** linear probes from the frozen latent to (x, y, angle, health), trained on the training split.
  - **Prediction:** the probe read on the *predicted* latent 1, 8 and 35 tics ahead, on part b and on MAP04/06.
  - **Baselines:** copy-last latent (assume nothing moves), dead reckoning from the actions alone, and the probe on
    the true future latent (ceiling).
  - **Draft line:** at 35 tics, position error at most half of copy-last; shuffled actions worse by a clear margin.
- **J2, does it fit the ANE?**
  - **Measured:** encoder, predictor-step and full planning latency, median and p95.
  - **Draft line:** one planning call (3 CEM iterations x 64 samples x 16 steps) within 250 ms. That is the doomANE
    agent's decision rate of about 2 per second, and leaves the agent's own ANE use.
- **J3, goal reaching.**
  - **Task:** in the engine with `-nomonsters`, start from a part-b replay state and get a goal frame from the same
    replay 2–5 s later. The planner then drives the real engine for up to 10 s.
  - **Success:** within 64 units and 30 degrees of the goal pose.
  - **Baselines:** the random policy; the recorded action sequence replayed open loop; and engine-oracle CEM
    (rollouts in the real game from save states, the upper bound).
  - **Draft line:** success at least twice random and above open-loop replay, on MAP01–03 and reported separately
    for MAP04/06.
- **J4, help the agent (optional, offline).**
  - **Task:** doomANE's movement decisions at the 7,056 rollout-labelled fight states. These have outcomes for all
    four movements (`results/doom_heads/fight-rollouts-v1.jsonl`).
  - **Method:** score each movement by the planner's predicted latent outcome.
  - **Compared with:** regret against Laya's head (2.24), the outcome-trained head (1.92) and the recorded choices
    (2.15).
  - **Needs:** the frames at those states. Use only if the saved states can be reloaded, and only on development maps.

## Stages and stop rule

1. **Arm A and the J1 probes**, about 1 day. If even the true latent cannot localise the player (position error above
   copy-last over 1 s), stop: the representation, not the planner, is the problem.
2. **Predictor training, J1 and J2.** Arm B starts only if A passes J1, or fails J2 on latency.
3. **J3 goal reaching**, then J4.
4. **Stop:** two failed runs on a stage end the project with the negative result written up, as in a companion project.

## Rules (as a companion project and doomANE)

- **Maps:** development maps only. Held-out maps are never recorded, trained on or looked at.
- **Models:** no hosted model anywhere. Local pretrained weights (DINOv2, LPIPS) are fine.
- **Core ML:** loaded only through `coreml_cache`.
- **Pre-registration:** pass lines go in `docs/PREREG.md` before each run, and changes made after seeing results are
  logged in `docs/LAB_NOTEBOOK.md`.
- **Hardware:** every number comes from the one Mac Studio (M5 Max, 64 GB). Latency is reported as median and p95,
  always beside the trivial baselines.

## Open questions for the author

1. **J3 or J4 first:** J3 (a clean navigation result) or J4 (direct use to the doomANE agent)?
2. **Arm A:** is DINOv2 acceptable as a local pretrained encoder? It was trained on natural images, not Doom.
3. **Monsters:** should J3 include monsters later, or stay navigation-only?
