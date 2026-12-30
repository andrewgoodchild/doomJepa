# Lab notebook

Newest last. Anything changed after seeing a result is logged here as such. "The assistant" is Claude, the AI
model that did most of the experiments (registrations, code, jobs and write-ups); "I" in later entries is the
same. The author steered and made the decisions (see the note at the top of `docs/PREREG.md`).

## 2026-11-10

- **Environment:** venv created at `/Volumes/Scratch/doomJepa/venv` (torch 2.7.0, torchvision 0.22.0, coremltools
  9.0, vizdoom 1.3.2, numpy 2.2.6, lpips 0.1.4).
- **DINOv2 weights not fetched yet:** `torch.hub.load('facebookresearch/dinov2', ...)` runs code downloaded from
  GitHub and was blocked by the session's permission rules. `jepa/model.py` has a ViT-S/14 with DINOv2's shape
  written here, which is enough for latency. Loading the pretrained weights into it (a state-dict file only, no
  repo code) is still to do and needs the author's go-ahead for the download.
- **Smoke test seen before the J2a pre-registration** (not a reading; a companion project's training run may have been
  starting on the GPU): unrolled rollout graph, 12 tokens per frame, 4 steps of 4 tics, 64 samples, plain layout,
  an earlier 29M predictor. One rollout call: CPU_AND_NE 75 ms, CPU_AND_GPU 16 ms, CPU_ONLY 172 ms, with all 1,273
  operations placed on the Neural Engine. Consequence: the grid in `docs/PREREG.md` includes an ANE-layout variant,
  and the predictor's AdaLN layers were narrowed to bring it to 23.4M (the proposal says about 20M).
- **Proposal revised before any result** (review of 2026-11-10): J1 probes displacement in the player's frame
  rather than absolute position; J3 renders start and goal by warping in the no-monsters engine and treats
  open-loop replay as a ceiling; J2 is measured first with untrained weights. See the revision note at the top of
  `docs/PROPOSAL.md`.
- **J2a dry run, to validate the script (not a reading: a companion project's training run was on the GPU beside it):**
  planning call on CPU_AND_NE at the smallest configuration (12 tokens, 4-tic steps), unrolled: plain layout 228 ms
  median, ANE layout 259 ms, all operations on the Neural Engine. Engine baseline: the real engine steps the same
  3,072 tics in about 130 ms. The registered grid was then started in the background (`ext/runs/j2a/grid.log`); it
  waits for any training run to end before each measurement.
- **J3 warp check (feasibility, MAP01, no monsters):** 200 part-b poses from each of the replay and random sources
  reproduced by `warp` plus delta turns: position error median 0.6 units, max 1.3; angle error max 0.5 degrees. So
  start and goal frames can be rendered from recorded poses as the revised proposal says. Whether every goal is
  reachable in 10 s from its start (closed doors) is what the engine-oracle ceiling will show.
- **J1 model-free baselines on test part a** (`jepa/probe.py`, `results/j1_baselines.json`): displacement error at 35
  tics is about 100 units for copy-last on the random sources and 130–160 on the replays; dead reckoning from the
  action history gets the replays down to 44–85 units but barely improves the random sources (91–95).
- **Found while checking that: the random source has the player stuck a lot.** In MAP01–03 random, about 25 % of
  frames with a movement key held show exactly zero motion (0.2–0.4 % in the replays), and 8–11 % of all random
  frames belong to episodes that never leave a 16-unit box: the warp put the player somewhere it cannot move from.
  The shared data is left as it is (read-only here, and a companion project trained on it). For this repo it means: the
  recorder should reject stuck warps before MAP04/06 are recorded, and J1 on the random sources should be read with
  the stuck episodes split out.
- **Recorder changed before MAP04/06 are recorded:** `jepa/record.py` now cuts a random episode after 35 tics of a
  held movement key with no motion and drops episodes that never got anywhere; it writes to `ext/data_jepa` by
  default, refuses `ext/data` and refuses to overwrite a recording. On a 6,000-frame MAP04 test (deleted) the
  zero-motion share of movement frames fell from about 25 % to 9 %.
- **Chip bake-off, taken beside a companion project's training run on the GPU** (`ext/runs/j2a/beside_training.jsonl`;
  not the registered J2a reading, which is still queued for a quiet machine). One planning call (3 x 64 samples x
  16 tics), unrolled graph, plain layout, 23.4M predictor, median ms (p95):

  | Tokens per frame, step | Neural Engine (Core ML) | GPU (Core ML) | GPU (PyTorch MPS, fp16) | NE compile |
  |---|---|---|---|---|
  | 12, 4 tics | 227 (229) | 120 (207) | 259 (283) | under 1 min |
  | 48, 4 tics | 1,086 (1,088) | 372 (423) | 565 (603) | 5 min |
  | 48, 1 tic | 4,328 (4,331) | 1,399 (1,455) | 2,147 (2,231) | 19 min |
  | 192, 4 tics | not run | not run | 2,941 (3,064) | |

  Real engine stepping the same 3,072 tics: 127 ms. Every operation was placed on the Neural Engine in the NE
  runs, so this is the chip's speed on this graph, not a fallback.
- **Decision (delegated by the author): the planner moves to the GPU through
  Core ML (CPU_AND_GPU).** The training run beside the measurements can only have slowed the GPU, and it still won
  by 2–3x, with the gap growing with size; Neural Engine compiles of 5–19 minutes per graph would also slow every
  iteration of the predictor. The Neural Engine stays free for the doomANE agent. This was decided before the clean
  registered grid ran; that grid still runs as registered and is the J2a reading.
- **What the switch does not fix:** on the GPU only the 12-token configuration is under the 250 ms line; 48 tokens
  with 4-tic steps is at 372 ms contended. A 23M predictor with 64 samples is too heavy for 192 tokens on either
  chip, so the predictor size and the planner's budget are the next things to settle, on clean numbers.
- **Predictor size on the GPU, also beside the training run** (`ext/runs/j2a/gpu_sizes_beside_training.jsonl`;
  exploration after the bake-off, not in the registered grid). Planning call, Core ML GPU, 4-tic steps, median ms
  (p95): 48 tokens with 6 blocks x 384 wide (11.9M) 184 (267); 8 x 256 (7.4M) 162 (233); 4 x 256 (3.8M) 84 (135);
  192 tokens with 4 x 256 (4.0M) 303 (359). So a GPU planner inside 250 ms looks reachable at 48 tokens per frame
  with a 7–12M predictor, not at 192 tokens. To be repeated on a quiet machine before J1's predictor size is fixed.
- **J2a registered reading (clean grid, no training run beside any measurement; `results/j2a_latency.json`).**
  Planning call, median ms, 23.4M predictor:

  | Tokens per frame, step | Neural Engine | GPU (Core ML) | CPU | Graph, layout of the best NE / GPU |
  |---|---|---|---|---|
  | 12, 4 tics | 227 | 79 | 553 | unrolled plain / unrolled ane |
  | 12, 1 tic | 894 | 220 | 2,079 | unrolled plain / step plain |
  | 48, 4 tics | 1,038 | 162 | 2,325 | unrolled ane / unrolled plain |
  | 48, 1 tic | 4,334 | 630 | 8,829 | unrolled plain / unrolled plain |
  | 192, 4 tics | 8,111 | 736 | 13,352 | unrolled plain / unrolled plain |
  | 192, 1 tic | 32,866 | 2,939 | 51,319 | step plain / unrolled plain |

  Engine baseline 127 ms. **Reading against the pre-registered line (250 ms on CPU_AND_NE): "pass with a smaller
  model of the world", and only just:** the two plain-layout graphs at 12 tokens and 4-tic steps pass (227 and
  243 ms); the ANE layout at the same size does not (258 ms); nothing larger is within a factor of 3. On the GPU
  the line is met at 12 tokens (either step) and at 48 tokens with 4-tic steps (162 ms) with the full 23.4M
  predictor. The GPU's lead grows from 1.6–3x at the smallest size to 7–11x at 48 and 192 tokens, which confirms
  the chip decision taken earlier on the contended numbers.
- **Failed, recorded as registered:** the ANE-layout unrolled graph at 48 tokens x 1 tic, 192 x 4 tics and 192 x
  1 tic timed out (20 min) on all three compute units, so it never reached a chip; the plain unrolled graph at
  192 x 1 tic timed out on the Neural Engine only. The ANE layout did not help the Neural Engine at any size it
  ran, and helped the GPU only at 12 tokens.
- **Consequence for J1:** train the predictor at 48 tokens per frame (8x6, DINOv2 tokens pooled 2x2) with 4-tic
  steps on the GPU; the proposed size fits with about 90 ms to spare.

## 2026-11-11

- **DINOv2 weights fetched with the author's go-ahead:** the ViT-S/14 state-dict file alone, to
  `ext/cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth` (88 MB, sha256 b938bf1b…f60cd9), loaded with
  `weights_only=True` into the ViT written here (`jepa.model.load_dinov2`). Every tensor matched by name and shape;
  the position embedding is resized from 37x37 to 12x16. The output has not been compared against Meta's own
  code (which is what was blocked), so agreement with reference DINOv2 features is assumed, not verified.
- **Encoder sanity check, seven MAP01 replay frames:** token norm about 47; mean patch cosine to a frame falls from
  0.90 one tic later to 0.85 at 4 and 35 tics and 0.44 at 175 tics; the first principal component of one frame's
  tokens splits floor from walls and sky. Nothing here was compared with pose.
- **MAP04 and MAP06 random recorded** (170,000 frames each, `ext/data_jepa`) with the stuck-episode cut. All frames
  were then encoded to 48-token latents (`jepa/encode.py`, `ext/runs/latents/dinov2s14_p2`, float16, about 50 GB
  on Scratch).
- **J1a pre-registered before any probe was trained** (`docs/PREREG.md`). One departure from the proposal, made
  before any result: the reading uses a small nonlinear readout on the latent pair rather than a linear probe,
  because a linear map of two latents cannot turn a displacement into the player's heading; the linear probe is
  reported beside it.
- **J1a registered reading** (`results/j1a_stage1.json`, part a for MAP01–03, all frames for MAP04/06).
  - **Cost check: pass.** Agreement of latent distance with pose distance is 0.68–0.72 on all six MAP01–03 sources
    (line 0.65), average 0.695 against 0.623 for pixel error; near band 0.67–0.75; rank correlation 0.40–0.51
    against 0.04–0.44 for pixels. MAP04 0.69 and MAP06 0.70, so it holds on maps never seen.
  - **Displacement probe: weak** (between the pass and stop lines). At 35 tics the registered head's position
    error is 92–122 units against 108–157 for copy-last (ratio 0.68–0.95, line 0.5), and its angle error equals
    copy-last (35–59 degrees against 34–61). No source is at or above copy-last on position, so the stop line is
    not met. The head is worse than dead reckoning on every source, and at 1 tic it is no better than copy-last
    on position (3.4–4.8 against 3.9–5.3). The linear probe is worse than copy-last everywhere, as expected.
    MAP04/06 look the same as the MAP01–03 random sources (105–106 against 109–112), so what little it reads is
    not map-bound.
  - **Caveat on the instrument:** the head's training loss was still falling at 6,000 steps, and a head that joins
    the two frames position by position cannot match content that has moved across the image, which is what a turn
    does. So the weak reading may be the readout, not the latent.
- **Exploration after that reading (not registered):** the same probe with a two-layer attention readout over both
  frames' tokens, 15,000 steps (`python -m jepa.stage1 --explore`, `results/j1a_explore_attn.json`), to separate
  the two explanations before deciding whether to continue.
- **Result of the exploration (attention readout on true latent pairs; not the registered reading):**
  - **8 tics:** position error 10–15 units on MAP01–03 against 31–42 for copy-last (0.27–0.50 of it) and below
    dead reckoning on every source; angle error 3–7 degrees against 11–19. MAP04 16.4 and MAP06 19.4 against 31
    (0.52 and 0.64).
  - **35 tics:** position error 65–95 units against 108–157 for copy-last (0.48–0.83; only the MAP02 and MAP03
    replays reach about half), level with dead reckoning on the random sources and worse than it on the MAP02/03
    replays; angle error 22–51 degrees against 34–61. On MAP04/06 it is 97–100 against 110–112, worse than dead
    reckoning (91–92).
  - **1 tic:** 2.4–3.7 units against 3.9–5.3; better than copy-last, worse than the physics dead reckoner.
  - **Reading of it (the assistant's):** the registered head's weakness at 8 tics was the readout. At 35 tics a better
    readout still cannot recover displacement from two true frames, so a pair of frames a second apart is not a
    usable instrument at that horizon: after a second of the random policy the mean turn is about 60 degrees and
    the two views share little. This says the 35-tic pair probe is a poor measure, not that the latent is poor; the
    cost check, which is what the planner uses over those distances, passed.
  - **Consequence proposed for J1 proper (to be pre-registered before the predictor is trained, the author to
    confirm):** read the probe on predicted latents one step (4 tics) and two steps (8 tics) ahead, and get the
    35-tic displacement by composing the 4-tic readings along the rollout, beside dead reckoning composed the same
    way; keep the registered J1a reading ("weak") as it stands.
- **The author's go-ahead** after the J1a report. Work is on branch `stage1-gpu-planner`.
- **Seen before the J1 pre-registration** (1,500 MAP01 replay training frames): in per-channel normalised latent
  space the mean squared distance between a frame and the one k tics later is 0.54 at 1 tic, 1.37 at 4, 1.59 at 8,
  1.40 at 16, 1.71 at 20 and 1.91 at 40, where 2.0 is two unrelated frames. So the tokens decorrelate within a few
  tics, and there is a dip at 16 tics that looks periodic (view or weapon bob is my guess; not checked). The
  predictor's one-step target is therefore already far from its input, and copy-last is a weak latent baseline.
- **Training speed test** (300 steps, discarded): 0.93 s a step in float32, 0.66 s with half precision; `pred1`
  uses half precision and 20,000 steps (about 4 hours).
- **`pred1` launched** after the J1 pre-registration was committed (`ext/runs/pred1/train.log`).
- **Dry run of the J1 script on part a, step-2,000 checkpoint** (`results/j1_pred1_step2000_part_a.json`; a test of
  the script, not the registered reading, and part b untouched). The script runs and its ceilings match the J1a
  exploration (8-tic readout on true pairs 11–17 units against 30–42 for copy-last). At step 2,000 the predictor is
  at 0.90 of copy-last at 8 tics, below physics dead reckoning on 0 of 6 sources, shuffled-action ratio 1.18: it
  barely uses the actions yet. Its turn error is 8–13 degrees although the turn is a fixed function of the action.
- **`pred1` is getting worse as it trains (seen at step 12,000, part a, while the run continues):** latent error at
  step one 0.63 at 2,000 steps, 0.67, 0.68, 0.69, 0.71, then 0.81 at 12,000; the training loss rises with it
  (0.73 over steps 2,000–4,000 to 0.83 over 10,000–12,000), so this is the optimiser, not overfitting. The gap to
  shuffled actions shrinks from 0.04 to 0.01. 1.0 is predicting the mean, so the model sits most of the way to the
  mean prediction. No steps were skipped as non-finite. The run is left to finish, because the registered reading
  is on the last checkpoint; the expectation, written here before the reading, is weak or fail.
- **Cause found while the run continues (training-split windows only):** on 256 MAP01 replay training windows the
  step-12,000 checkpoint gives 0.86 in float32 and NaN in half precision; the step-2,000 checkpoint gives 0.66 in
  both. The weights have grown (AdaLN 20.6 to 35.9, action embedding 12.6 to 19.7, position embedding 13.9 to
  21.0), so activations now overflow float16 on some windows. Training runs in half precision with no gradient
  scaling, so `pred1` has been training on a saturating forward pass; its own log shows no skipped steps, so the
  overflow is partial, not every batch. Half-precision gradients at step 2,000 were still fine (cosine 0.97 to
  float32). This is a fault in my training set-up, not a property of the latent.
- **Change to the J1 script before the registered reading (part b not yet read):** `jepa/j1.py` rolled the predictor
  in half precision; it now uses float32, because half precision would put NaNs in the reading. The dry run at
  step 2,000 is unaffected (both precisions agree there).
- **J1 registered reading, `pred1`, last checkpoint (step 20,000), part b, float32 (`results/j1_pred1.json`): FAIL.**
  - **8 tics:** position error 1.005 of copy-last on the MAP01–03 average (line: at most 0.65; fail line: at or
    above 1.0); below physics dead reckoning on 0 of 6 sources (line: 4).
  - **16 tics chained:** 0.97 of copy-last (line 0.75) and 1.49 of physics dead reckoning (line 1.0).
  - **Actions:** shuffled-action ratio 1.07 (line 1.5; fail line below 1.1).
  - **MAP04/06:** 1.05, 0/2, 0.98, 1.22, 1.05: fail as well.
  - **Ceiling beside it:** the readouts on true latent pairs give 12–21 units at 8 tics against 26–44 for
    copy-last, so the instrument works and the failure is the predictor's.
  - **Training curve to the end (part a, step-one latent error):** 0.63, 0.67, 0.68, 0.69, 0.71, 0.81, 0.79, 0.78,
    0.77, 0.76 at steps 2,000 to 20,000; it never got back to its step-2,000 value.
  - **Status under the stop rule:** this is failed run one of two on this stage. The run was damaged by the
    float16 overflow above, but the registration says the last checkpoint is read, so it is recorded as failed and
    not excused; whether a set-up fault should count is the author's ruling. Note that even the undamaged step-2,000
    checkpoint was only "weak" on part a (0.90 of copy-last, shuffled ratio 1.18).
- **Exploration launched after the failed reading (not a registered run, part a only, part b not read):**
  `ext/runs/explore_f32`, the `pred1` set-up and schedule in float32, stopped at step 6,000, to see whether the
  part-a curve keeps falling where `pred1` turned up after step 2,000. It decides what a second registered run
  would change; it is not itself a run under the stop rule.
- **Result of the float32 exploration (`ext/runs/explore_f32`, stopped at step 6,000; part a; not a registered
  reading; `results/j1_explore_f32_part_a.json`):**
  - **Training curve:** step-one latent error on part a 0.69, 0.57, 0.53, 0.51, 0.50, 0.49 at steps 1,000 to
    6,000, still falling, where `pred1` rose from 0.63 at step 2,000. The gap to shuffled actions grows to 0.10 at
    step one and 0.16 at step four. So the float16 overflow was the main damage to `pred1`.
  - **J1 script on part a, MAP01–03:** 8 tics 0.61 of copy-last (line 0.65), below physics dead reckoning on 4 of
    6 sources (line 4; the two misses are the MAP01 and MAP02 replays), 16 tics chained 0.66 of copy-last (line 0.75)
    and 1.03 of physics dead reckoning (line 1.0, missed), shuffled-action ratio 1.69 (line 1.5). Four of five
    lines met after 6,000 of 20,000 steps. Turn error 4–6 degrees at 8 tics against 11–19 for copy-last.
  - **MAP04/06:** 0.78 of copy-last at 8 tics, 2 of 2 below physics, 0.79 at 16 tics, 0.98 of physics, shuffled
    ratio 1.28: weaker than on the training maps, mainly because the readout's own ceiling is worse there.
  - **Where it loses to dead reckoning:** on the replay sources, where the player mostly runs forward and dead
    reckoning is at 13–24 units at 8 tics; the readout's ceiling on true latents (11–15) leaves little room.
- **The author agreed** to: `pred1` counts as failed run one, the J1 lines stay as written, launch `pred2`
  as drafted. `pred2` launched after the pre-registration was committed (`ext/runs/pred2/train.log`); it uses the
  same two frozen readouts as `pred1` (copied into its run directory).

## 2026-11-12

- **J1 registered reading, `pred2` (float32), last checkpoint (step 20,000), part b (`results/j1_pred2.json`): PASS
  on MAP01–03; weak on MAP04/06.**
  - **8 tics:** position error 0.57 of copy-last on the MAP01–03 average (line 0.65); below physics dead reckoning
    on 5 of 6 sources (line 4; the miss is the MAP02 replay, 25.6 against 25.1). Turn error 3–5 degrees against
    14–20 for copy-last.
  - **16 tics chained:** 0.575 of copy-last (line 0.75) and 0.88 of physics dead reckoning (line 1.0).
  - **Actions:** shuffled-action ratio 1.73 (line 1.5).
  - **MAP04/06 (never trained on):** 0.74 of copy-last at 8 tics, 2 of 2 below physics, 0.74 at 16 tics, 0.92 of
    physics, shuffled ratio 1.34. The first line (0.65) and the shuffled line (1.5) are missed, so "generalises"
    is not earned: the predictor is better than every baseline there but by less.
  - **Ceiling beside it:** the readouts on true latent pairs give 12–21 units at 8 tics; the predictor is at
    14–26, so most of the remaining error on the training maps is the instrument's.
  - **Training curve (part a, step-one latent error):** fell at every evaluation, 0.57 at step 2,000 to 0.44 at
    20,000, no skipped steps. The gap to shuffled actions at step four grew from 0.09 to 0.26.
  - **Caveats:** part b of MAP01–03 was read once before, by the failed `pred1` reading; the lines were not
    changed between the two. The only change was float32. Stage tally: one failed run, one pass.
- **J2 with trained weights, first measurement (`results/j2_pred2_beside_other_gpu_work.json`): fidelity passes;
  latency contended, to be repeated when quiet.**
  - **Fidelity (not affected by load): pass.** fp16 Core ML on the GPU: every cost finite on 200 part-a windows,
    median rank correlation with float32 torch 0.9999 (minimum 0.999), 7.96 of the 8 lowest-cost sequences shared;
    encoder tokens within 0.4 %. So `pred2` does not overflow float16 at inference. The Neural Engine also agrees
    (0.9991, 7.87 of 8).
  - **Latency: 275 ms median (p95 281) for fp16 on the GPU, over the 250 ms line; fp32 719 ms; Neural Engine
    1,043 ms.** But the machine was not idle: another project's self-play loop with its own GPU server and training
    (another of the author's projects) was running. J2a measured this same graph at 162 ms (rollout 53 ms against 90 now),
    and weights do not change latency. Under J2a's stated conditions a measurement beside heavy work is marked and
    repeated, so no reading is taken from this number.
  - **Reported, not gated:** the recorded action sequence is among the 8 lowest-cost of 64 on 83.5 % of windows
    (chance 12.5 %), when the goal is the true frame 16 tics ahead. The cost can pick out the right actions at the
    planner's horizon.
- **Literature check (2026-11-12, web search; numbers are the authors' claims, several read only as abstracts):**
  DINO-WM (arXiv 2411.04983), V-JEPA 2 (2506.09985), the JEPA-WM ablation study (2512.24497), LeWorldModel
  (2603.19312), hierarchical planning on latent world models (2604.03208), trajectory reachability metrics
  (2605.22164), monotone planning costs for image-goal navigation (2608.09073), Temporal-Distance JEPA (2607.25337).
  Angles taken from it: a learned cost beside raw latent distance (J3 arm B), a coarser second level if the horizon
  is the limit, and a shallower predictor if latency is. The author asked for J3 to be registered and for code readings
  of facebookresearch/jepa-wms, kevinghst/HWM_PLDM and LeWorldModel (read only; none of their code is run here).
- **J3 pre-registered (the assistant's lines)** in `docs/PREREG.md`, before any planner code was run.
- **Code readings (read only, nothing run; three subagent reports, 2026-11-12):**
  - **facebookresearch/jepa-wms (commit 13cf1d9):** CEM 300 samples x 30 iterations, 10 elites, horizon 6 steps at
    frameskip 5, mean kept as a sample, the mean returned, no warm start. Cost is the final frame's token MSE on raw
    unpooled DINO tokens (256), plus position/velocity at weight 0.1 on Maze and Wall. Predictor 6 blocks x 384,
    AdaLN, predicts the next latent directly, context 2 at planning, one-step loss plus one detached extra step.
    Maze/Wall episodes are a single 30-step open-loop plan and dataset goals lie within the horizon: nothing handles
    goals beyond it. Success is read at the final step.
  - **kevinghst/HWM_PLDM (commit e197375):** one top-down maze environment, no stored results or timings. High level
    is a small predictor on the low level's own frozen latent, fixed stride of 10 low-level steps, an MLP squeezing
    the action chunk to 8 numbers (no KL), trained with a 6-step rollout, planned over 35–47 steps with 2,000–4,000
    MPPI samples; its first predicted latent is the low level's goal; a flat planner takes over near the goal.
  - **LeWorldModel (paper v3, lucas-maes/le-wm commit 8edfeb3):** ViT-Tiny from scratch, one 192-number latent per
    frame, 6-block predictor, one-step teacher forcing plus SIGReg, no rollout loss. 300 x 30 CEM in 0.98 s against
    47 s for DINO-WM (hardware not stated). It loses to DINO-WM on its one 3D task (74 against 86, random 48) and
    on its one navigation task (87 against 100), and its latent loses orientation there (yaw linear r 0.12 against
    0.83 for DINO). No first-person environment and no unseen-layout test.
  - **Reading (the assistant's):** nothing published plans to goals beyond the horizon in a first-person view, so J3 as
    registered is the new part, not a replication. Arm B (cost) and the ceilings stay as registered. One amendment
    made before any planner code ran: the best sequence so far is kept among the samples. LeWorldModel is not a
    good second arm for Doom on this evidence; a 6-block predictor on the current latent is the cheaper speed-up.

## 2026-11-13

- **J2 with trained weights, repeated with the GPU free (`results/j2_pred2.json`): PASS.**
  - **Latency:** one planning call 162 ms median (p95 162) for fp16 Core ML on CPU_AND_GPU, against the 250 ms line
    and the engine baseline of 127 ms; rollout call 53 ms, encoder 1.6 ms. It matches J2a's 162 ms for the same
    graph with random weights. Beside it: fp32 on the GPU 580 ms, fp16 on the Neural Engine 1,026 ms.
  - **Fidelity:** as in the first measurement (rank correlation 0.9999, 7.96 of 8 lowest-cost shared, all finite).
  - **Conditions:** another project's GPU server and training were gone; two of its CPU game servers were running at
    about 100 % of a core each, the same kind of load as during J2a's reading. The first measurement (275 ms beside
    GPU work) stays in `results/j2_pred2_beside_other_gpu_work.json` and shows the budget is lost when the GPU is
    shared.
- **The author's go-ahead** to the request to build the J3 planner, engine wrapper and cost head and to confirm the J3 lines
  (25 % success, read at the last tic). The assistant read this as both; if only the build was meant, the lines are still
  the assistant's.
- **J3 build (`jepa/j3.py`, `jepa/costhead.py`), development only (pairs from the training split of MAP01–03,
  `results/j3_pairs_dev.json`; no part-b or MAP04/06 pair drawn yet):**
  - **Engine restores:** ViZDoom's `load` does not return the saved state as is: it repeats the last action for
    two tics and then ignores movement keys that were held across it. With an idle tic before each load the restore
    is exact and repeatable (same rollout three times, 9 ms for a restore and 16 tics). Cost: two idle tics per
    restore, written into the pre-registration as an amendment.
  - **Smoke tests (within the registered limit of 20 development episodes per arm):** random floor 0 of 20 at the
    last tic (3 of 20 ever within range); open-loop replay 13 of 20; pose oracle 6 of 6 (44 s an episode); arm A
    2 of 10, planning call 286 ms while the cost head was training on the same GPU (not a latency reading).
    These are checks that the code runs, not results.
- **Arm B gate (`results/j3_costhead_gate.json`): pass.** Agreement with pose distance on part-a triplets: head
  0.838 on the MAP01–03 average against 0.695 for latent distance (line 0.75), above latent distance on every
  source (0.76–0.90 against 0.68–0.72). MAP04/06: 0.742 against 0.692. The head is much better on the replay
  sources (0.87–0.90) than the random ones (0.76–0.82).
- **Arm B export:** Core ML could not convert `nn.TransformerEncoder`; the head's forward pass is rewritten in plain
  operations with the same weights (asserted equal to the trained head). Its fp16 Core ML graph against torch on 20
  training windows: rank correlation 0.9999, 7.95 of the 8 lowest-cost shared.
- **Arm B smoke test (10 development episodes):** 2 of 10 at the last tic, 3 of 10 ever; planning call 169 ms.
- **Registered J3 run launched** (`ext/runs/j3/run.log`): test pairs drawn (`results/j3_pairs_test.json`), then arm
  A and arm B alone on the GPU, then the random floor, the replay and both oracle ceilings in parallel.
- **Registered J3 run, first pass: two crashes, fixed after seeing results (2026-11-13).** Arm A stopped at episode
  470 of 500 and the latent oracle before its tenth episode, both with the engine returning no frame. Cause: a use
  press on an exit switch ends the engine's episode, and the code did not handle it. The assistant's earlier status
  message that arm A had finished was wrong: it had crashed with 30 MAP06 pairs to go.
  - **Change, made after the first pass:** an episode in which the agent leaves the level ends there and counts as a
    failure (`left_level` in the rows); in the oracles a simulated sequence that leaves the level gets infinite cost
    and a new episode is started before the saved state is loaded. `--resume` continues an arm from its file.
  - **What was rerun:** arm A's last 30 pairs (resumed; episodes are independent and seeded per pair), the random
    floor, the replay ceiling and both oracles. Arm B was not rerun: it reads a frame every tic and completed, so
    it never left the level. The first pass is kept in `ext/runs/j3/first/`.
  - **Check on the rerun:** random and replay match the first pass on every row; arm A's first 470 rows are
    unchanged. The level was left in 2 of A's 500 episodes and 1 of random's 500, all on MAP06. The MAP01–03
    reading does not depend on the change (no MAP01–03 episode of A, B or random left the level).
- **J3 registered reading (`results/j3_test_summary.json`): pass on MAP01–03, weak on MAP04/06.** Success = within
  64 units and 30° of the goal at the last tic.
  - **MAP01–03 (300 part-b pairs):** arm A 0.330, arm B 0.330, random 0.023. A minus random 0.307 (paired 95 %
    interval 0.250 to 0.363); B minus A 0.000 (−0.060 to 0.063). Ever within range: A 0.460, B 0.507, random 0.227.
    Lines: at least 0.25, at least twice random, interval above zero: all met.
  - **Ceilings on the oracle subset (120 pairs):** pose oracle 0.892, latent oracle 0.400, A 0.325, B 0.300,
    random 0.033. Open-loop replay (150 pairs) 0.753.
  - **What limits it:** the cost. With the engine as the simulator and the same 16-tic horizon, the latent cost
    reaches 0.40 and the pose cost 0.89; the predictor in place of the engine loses 0.075 of the 0.40. The horizon
    is not the main limit (pose oracle 0.67 beyond 512 units, 0.96 under 256).
  - **By start distance (A / B):** under 256 units 0.457 / 0.421; 256–512 0.239 / 0.283; over 512 0.045 / 0.091.
  - **Arm B:** the cost head passed its gate (0.84 agreement against 0.70) but gives no more success in closed loop.
  - **MAP04/06 (200 pairs):** A 0.210, B 0.170, random 0.025; A minus random 0.185 (0.125 to 0.245); B minus A
    −0.040 (−0.100 to 0.020). Pose oracle 0.85, latent oracle 0.25 (40 pairs), replay 0.605.
  - **Planning call:** 168 ms median and p95 for both arms, alone on the GPU.
  - **Rerun check:** the pose oracle's rerun matches the first pass on all 160 rows; no oracle episode left the level.
- **2026-11-14. The author agreed** to registering a new stage aimed at a better cost. J4 is written in
  `docs/PREREG.md` before any of its code; the design and lines are the assistant's. Noted while writing it: the shared
  recordings were made with monsters on, so arm B's head was trained on frames unlike J3's no-monsters goal frames.
- **J4 build (`jepa/j4.py`).** What-if set made in the engine: 12,000 training situations (2,000 per source,
  training split), 600 validation (part a), 200 on MAP04/06; about 12 minutes to make and 25 to encode. Arm C's
  head trained as registered (30,000 steps, 23 minutes; ranking loss 0.71 to 0.51, regression 0.89 to 0.06).
  - **Departure from the registered text, made while coding and before any reading:** a branch starts from a
    restored state, which is the saved state plus two idle tics, so the context frames are taken at 2, 6 and 10
    tics before the save and at the restored state. Every lead-in therefore ends in two idle tics.
- **J4 gate (`results/j4_gate.json`): fail. This is J4's first failed run; the closed-loop run was not made.**
  Rank correlation of cost with true pose distance across a situation's 16 branches, part a of MAP01–03, on the
  predictor's final latents: A 0.143, B 0.232, C 0.212. C minus A +0.069 (0.033 to 0.105); C minus B −0.020
  (−0.054 to 0.013). The gate needed both intervals above zero.
  - **Lowest-cost branch among the 4 truly nearest (chance 0.25):** A 0.395, B 0.445, C 0.403.
  - **On true final latents:** A 0.161, B 0.304, C 0.233. So the predictor's error costs every cost a little, and
    training on the predictor's outputs (the "wrong inputs" guess) did not help.
  - **By how far the goal is at the start of the branch (predicted latents; A / B / C):** within the success test
    (22 situations) 0.54 / 0.60 / 0.64; 1 to 4 units of pose distance (278) 0.20 / 0.33 / 0.33; beyond 4, that is
    over 256 map units or 120° (300) 0.06 / 0.12 / 0.08. No cost ranks the branches when the goal is far.
  - **MAP04/06 (200):** A 0.225, B 0.242, C 0.242; neither head is ahead of latent distance there (C minus A
    +0.017, −0.042 to 0.074). B and C agree to three decimals on all three measures; the per-distance rows differ
    and sum to those figures, so it is a coincidence, not a shared computation.
  - **Reading (the assistant's):** both guesses in the registration were wrong or minor. The planner's question is hard
    for any cost that sees only the candidate frame and a far goal frame; B, trained on 900,000 recorded frames,
    does it as well as C trained on 192,000 branch ends made for the purpose.
- **2026-11-15. The author chose subgoals** (of the two options: subgoals, or stop and write up). J4's second design is
  registered in `docs/PREREG.md` before any of its code: a pose-labelled memory of each map supplies a near frame
  to plan towards. The design and lines are the assistant's.
- **J4 second design, build and development (2026-11-15; no test pair used).**
  - **Memory (`jepa/memory.py`):** 35,400–36,100 nodes per map on MAP01–03 (no warp missed), about 35,000 recorded
    steps and 200,000–216,000 near edges each; 21,250 nodes each on MAP04 and MAP06. From a random goal node a
    median of 88–96 % of nodes have a route, but some goal nodes are reachable from under 1 %.
  - **Finding a place (part-a goal frames of the what-if set, 100 per source):** within 64 units and 30° on
    0.62–0.68 of the random sources and 0.85–0.97 of the replay sources; within 128 units on 0.72–0.75 and
    0.88–0.99. Lookup 36 ms. The right node is among the 50 nearest on 0.84–1.00, but reranking those with B's or
    C's head did not help (C's hurt), so the lookup stays latent distance.
  - **Development pairs:** 120 new pairs from part a (`results/j3_pairs_deva.json`). Arm A on them: 0.342.
  - **Sweep 1 (subgoal 24 tics ahead, no hold):** cost A 0.333, B 0.342, C 0.242; ever within range 0.64, 0.68,
    0.62 against A's 0.47. With B, starts of 256 units or more 0.271 against 0.125, nearer starts 0.389 against
    0.486. Goal place found on 0.75 of pairs; of those 0.81 arrive at some tic and 0.43 are there at the end.
  - **Hold rule added** (amendment in `docs/PREREG.md`, made after sweep 1 and before any test episode).
  - **Sweep 2 (hold):** B, 24 ahead, hold 8: **0.475**; B, 40 ahead, hold 8: 0.417; B, 24, hold 16: 0.325 and
    A, 24, hold 8: 0.388, both on the first 80 pairs only (see below).
  - **Memory incident:** the four processes of sweep 2 grew to about 34 GB each and the machine ran low on memory.
    The two trailing settings were stopped at 80 pairs; a cache release per episode was added (4.6 GB a process
    afterwards). Sweep 2's planning times (about 760 ms) are with four processes on the GPU and are not readings.
  - **Sweep 3:** B, 24, hold 4: 0.408; B, 16, hold 8: 0.400; B, 24, hold 8, radius 96: 0.450.
  - **Frozen (`results/j4_subgoal_config.json`):** B's head, subgoal 24 tics ahead, hold within 8 tics, tracking
    radius 192, jump at 0.7. Ten settings were tried, each in one pass; the chosen one is the best of ten on 120
    pairs, so 0.475 is an optimistic estimate and is below the 0.50 line.
- **J4 second design, registered reading (`results/j4_test_summary.json`): weak.** Arm D (subgoals from the
  memory, frozen settings) on J3's test pairs, alone on the GPU; no episode left the level.
  - **MAP01–03 (300 pairs):** D 0.420 against A 0.330 and B 0.330; D minus A +0.090 (paired 95 % interval 0.023 to
    0.157). The line was 0.50 with the interval above zero: the interval clears zero, the level does not.
  - **By start distance (D / A):** under 256 units 0.457 / 0.457; 256–512 0.402 / 0.239; over 512 0.318 / 0.045.
    The whole gain is on far starts, as predicted.
  - **Where D loses episodes:** the goal's place was found on 0.763 of pairs (success 0.524 when found, 0.085 when
    not); 77 of 300 episodes came within the success test and were not there at the last tic (ever within 0.677).
  - **By source:** 0.42–0.48 except MAP03 random 0.28.
  - **MAP04/06 (200 pairs, memory from those maps' own recordings without the pair's episode):** D 0.145 against A
    0.210; D minus A −0.065 (−0.130 to 0.005). The goal's place was found on 0.605 of pairs and success when found
    was only 0.198. The memory does not help on maps the predictor and head were not trained on.
  - **Planning call:** 204 ms median, 205 p95 on MAP01–03 (192 on MAP04/06), memory lookup included; under 250 ms.
  - **Development against test:** the chosen setting scored 0.475 on the 120 part-a pairs and 0.420 on test, the
    drop expected from picking the best of ten.
  - **Stop rule:** J4 has one failed run (the gate of the first design) and one weak reading. Weak is not a fail,
    so the rule does not end the stage by itself; whether to go on is the author's call.
- **The author chose to run one more registered design;** the assistant had recommended writing up. J4's third design is
  registered before any of its code: arrival decided by comparing the current frame with the goal frame, several
  candidates for the goal's place, and new test pairs because the old ones have informed the design.
- **J4 third design, development (2026-11-15; 120 part-a pairs; no new test pair drawn yet).**
  - **Traces of frozen arm D:** the goal's true place is the first candidate on 0.75 of pairs, among the first two
    on 0.81 and the first five on 0.83. At replans where the agent was within the success test the place estimate
    was right on 0.91 and the route hold fired on 0.78; B's head separates "at the goal" from "not" with AUC 0.932
    (latent distance 0.895, route length 0.917). A simulated permanent stop on B's head gave at best 0.525.
  - **Departure from the registration, logged before the test run:** a new head was trained for arrival
    (`jepa/arrive.py`: B's network, 15,000 steps on pairs of MAP01–03 memory nodes within 320 units, 8 minutes).
    The registration spoke of rules and thresholds, not a new trained comparator. Its AUC on a second traced pass:
    0.944 (0.893 against near misses, B's head 0.879).
  - **Sweep 4:** comparator as the planning cost with hold 0.408, with hold and a latched stop at 0.40 0.375, with
    no hold 0.283 (all worse than D's 0.475: the comparator is not used as the cost); B's cost with the latched
    stop 0.442. The latched stop lost 11 episodes D had won: the agent coasted 70–100 units past the goal and
    stayed stopped although the comparator then read 0.7–0.9.
  - **Sweep 5 (release threshold added):** stop 0.40 / release 0.55: **0.508** (won 6, lost 2 against D); 0.40 /
    0.45: 0.483; 0.45 / 0.60: 0.492.
  - **Frozen (`results/j4_arrive_config.json`):** D's settings plus stop at 0.40 and release at 0.55 on the arrival
    comparator. **Goal candidates: one.** The second registered addition was not built: the traces put its ceiling
    at 6 points of place finding and it needed a verify-on-arrival step. Nine of the twelve allowed settings were
    used, counting the two traced passes. The gain on development pairs is 0.033 (4 episodes of 120), within noise.
- **J4 third design, registered reading (`results/j4_test2_summary.json`): weak.** Arm E (D's settings plus the
  arrival stop) on 500 new test pairs (`results/j3_pairs_test2.json`), alone on the GPU; arms A and D then ran
  together on the same pairs. No traceback in any log.
  - **MAP01–03 (300 pairs):** E 0.437, D 0.443, A 0.293. E minus A +0.143 (paired 95 % interval 0.073 to 0.213);
    the line was 0.50 with the interval above zero: the interval clears zero, the level does not. **E minus D
    −0.007 (−0.037 to 0.023): the arrival stop adds nothing.** The development gain of 0.033 was noise.
  - **By start distance (E / D / A):** under 256 units 0.483 / 0.465 / 0.407; 256–512 0.411 / 0.453 / 0.168; over
    512 0.273 / 0.303 / 0.061.
  - **Where E loses episodes:** the goal's place was found on 0.75 of pairs (success 0.507 when found, 0.227 when
    not); 127 episodes stopped and 0.693 of those succeeded; 57 arrived and were not there at the last tic (D 60;
    ever within E 0.627, D 0.643).
  - **MAP04/06 (200 pairs):** E 0.170, D 0.160, A 0.245; E minus A −0.075 (−0.145 to 0.000), D minus A −0.085
    (−0.160 to −0.010). As on the old pairs, the memory hurts on maps the predictor and head were not trained on;
    the place was found on 0.585 of pairs and success when found was 0.239.
  - **Old pairs against new (MAP01–03):** A 0.330 then 0.293; D 0.420 then 0.443; D minus A +0.090 then +0.150.
    The subgoal gain of the second design replicates on pairs that did not inform it.
  - **Planning call:** E 205 ms median, 206 p95 on MAP01–03 (192 / 193 on MAP04/06), alone on the GPU. A's and D's
    times (283 and 403 ms) were taken with two arms sharing the GPU and are not latency figures.
  - **Stop rule:** this was registered as J4's last run. J4 ends with one failed run (the what-if cost) and two
    weak readings (subgoals, arrival). The stage is written up next.
- **J4 written up:** `docs/J4_WRITEUP.md`. The stage is closed.

## 2026-11-17

- **Project parked (the author's decision).** README rewritten with the result, `docs/WRITEUP.md` added for J1 to J4,
  the branch merged into `main`. Follow-on work with reward and value is in a separate project.
- **Reopened the same day.** The author chose to push the hierarchy as far as it would go; the assistant had
  advised that the oracle arms put the limit in the cost, not the horizon. J5 is registered on branch `j5-hjepa`
  (design and lines the assistant's, not yet seen by the author): a two-level planner that may use only learned networks while it plays, developed
  in gates on part a, then one registered test on new pairs.
- **Housekeeping:** six orphaned ViZDoom processes from this repo, two days old (left by the two sweep processes
  stopped during the memory incident of 2026-11-15), were force-stopped at the author's request. No other project's
  processes were touched.
- **J5 gate 1 built (`jepa/j5.py`):** the engine as the model of both levels, 16-tic macro steps (7 turns x 6
  moves), 64 samples x 3 iterations, first step executed, then replan. Frames are encoded in batches in torch on
  the GPU (105 s an episode against 220 s one frame at a time through Core ML).
  - **Smoke tests on 2 pairs, before any gate run:** with the pose cost read at the last step both episodes failed
    at the last tic although both had been at the goal; with the mean over the steps both succeeded. The mean was
    added to the registration as an amendment before the gate runs were launched.
  - **Seven runs launched together** on the first 10 pairs of each source (60 pairs), `ext/runs/j5/gate1.sh`.
- **Encoder check (registered in J5's entry; `jepa/bakeoff.py`, `results/j5_encoders.json`).**
  - **Download:** `vjepa2_1_vitb_dist_vitG_384.pt` from Meta's public file host to `ext/cache/vjepa2/`,
    1,664,223,428 bytes, sha256 `848a77c3…c2959ddf4d`. The author approved the download.
    DINOv3's files returned 401 (gated); the access request is the author's, so DINOv3 is not in this check.
  - **Port (`jepa/vjepa21.py`):** the encoder was written here from a reading of Meta's source; none of Meta's
    code was run. Every weight loads with no missing or unexpected key. **Not compared number-for-number with
    Meta's code.** The position encoding has no weights, so an error there would not show at load time and would
    lower V-JEPA's figures below.
  - **Reading (standardised features; DINOv2 reproduces its registered 0.695 as 0.700):**

    | Encoder | Cost agreement | Near | Far (both ≥ 4) | Place recall |
    |---|---|---|---|---|
    | DINOv2 ViT-S/14 (in use) | 0.700 | 0.728 | 0.564 | 0.216 |
    | V-JEPA 2.1 ViT-B/16, single frame at 192×256 | 0.703 | 0.772 | 0.517 | 0.539 |
    | V-JEPA 2.1, clip of four frames | 0.701 | 0.763 | 0.512 | 0.405 |
    | V-JEPA 2.1, single frame at 96×128 | 0.691 | 0.759 | 0.516 | 0.483 |

  - **Against the line:** cost agreement +0.003 (line +0.05): not met. Place recall +0.32 (line +0.10): met, on
    all three maps (0.52 to 0.56 against 0.20 to 0.23).
  - **What it means:** V-JEPA 2.1 is far better at recognising a place and no better as a cost. In the far band,
    where every cost has failed, it is slightly worse (0.52 against 0.56). The clip is worse than the single
    frame. A new encoder would therefore help a memory or a top level that has to recognise places, and would
    not by itself fix the planner's cost.
  - **Decision (the assistant's, after seeing these numbers):** the line allows a retrain; it is not started now. The
    GPU is taken by gate 1, re-encoding 1M frames is about 2 hours at 96×128 or 5 at 192×256, and gate 1 decides
    which part of arm H would use the features. Revisited when gate 1 is read.
- **J5 gate 1 read (`results/j5_gate1.json`; 60 development pairs, the engine as the model of both levels).**

  | Cost, reading, steps | At goal | Ever within | <256 | 256–512 | >512 (9 pairs) |
  |---|---|---|---|---|---|
  | Pose, mean, 8 (ceiling of the search) | 0.833 | 0.933 | 0.853 | 0.824 | 0.778 |
  | Head B, mean, 8 | 0.583 | 0.750 | 0.647 | 0.706 | 0.111 |
  | Head B, lowest, 8 | 0.567 | 0.883 | 0.500 | 0.647 | 0.667 |
  | Arrival head, mean, 8 | 0.517 | 0.683 | 0.676 | 0.412 | 0.111 |
  | Head B, mean, 2 | 0.417 | 0.650 | 0.618 | 0.235 | 0.000 |
  | Head B, last, 8 | 0.283 | 0.700 | 0.265 | 0.353 | 0.222 |
  | Latent distance, mean, 8 | 0.267 | 0.350 | 0.353 | 0.235 | 0.000 |
  | Arm D on the same pairs (learned predictor, memory) | 0.433 | 0.617 | 0.500 | 0.471 | 0.111 |
  | Arm A on the same pairs (learned predictor) | 0.300 | 0.400 | 0.441 | 0.176 | 0.000 |

  - **Against the thresholds:** the best learned cost at 8 steps is 0.583: between 0.50 and 0.60, so the call
    is the assistant's.
  - **Paired differences (bootstrap 95 %):** head B at 8 steps minus at 2 steps +0.167 (0.033 to 0.300); minus
    arm A +0.283 (0.100 to 0.450); minus arm D +0.150 (−0.017 to 0.317); pose minus head B +0.250 (0.117 to
    0.383).
  - **What it shows:** the horizon is a limit for head B (not for raw latent distance, which gains nothing from
    8 steps). The cost is still the larger limit: 0.25 below the pose cost. With the lowest-over-steps reading
    the agent comes within reach of 0.88 of goals, 6 of the 9 beyond 512 units, but often does not stay.
  - **Call:** the horizon branch is taken. Reasons: the 2-to-8-step gain has an interval above zero, the
    ceiling is 0.28 above arm A, and 0.583 is one episode short of 0.60. The range cost is not dropped: the
    head test on V-JEPA 2.1 features, already registered, is its first step.
  - **Seconds an episode** (230 to 250 for the 8-step learned-cost runs) were taken with seven runs sharing the
    machine and are not timing figures.
- **Head test registered and started** (the author's choice, the cheap test first; `jepa/headtest.py`).
- **Gate 2 registered** (the existing predictor rolled 32 steps as the top model; `jepa/j5.py model`). Its
  two-pair smoke test did not finish: after 12 minutes it was still waiting on the GPU. The machine had 19 of
  20 GB of swap in use, with two other projects' jobs holding about 40 GB (an evaluation at 24 GB and
  a companion project's training at 16 GB) against 3.3 GB for the head test. The smoke test was stopped; no other
  project's process was touched. Gate 2's code is therefore untested and its runs wait for memory.
- **Head test read (`results/j5_headtest.json`): line not met.** Same cost head, same 100,000 training pairs,
  three seeds an encoder, 1,780 far-band triplets.

  | Features | Cost agreement | Far band | Seeds, far band |
  |---|---|---|---|
  | DINOv2 ViT-S/14 | 0.741 | 0.561 | 0.562, 0.566, 0.555 |
  | V-JEPA 2.1 ViT-B/16 at 96×128 | 0.737 | 0.556 | 0.560, 0.555, 0.554 |
  | J3's head B (DINOv2, 15 million fresh pairs), for scale | 0.836 | 0.649 | |

  - **Reading:** far-band difference −0.005 against a line of +0.05. By the registration arm H is built on
    DINOv2 alone and the encoder question is closed for J5.
  - **Limit of the test:** both heads fit their 100,000 pairs closely (loss about 0.014) and both score well
    below head B, which saw 150 times as many pairs. The test shows V-JEPA features are no better when pairs are
    few; it does not show what a head would do on V-JEPA features of all 1M frames. That would need the full
    re-encoding the test was meant to avoid, and nothing here argues for it.
  - **Also learned:** the number of training pairs matters more than the encoder (0.56 to 0.65 in the far band).
  - **Cache:** 24 GB of features in `ext/runs/j5/headtest/` on the Scratch volume, kept. *(Deleted 2026-12-28.)*
- **J5 gate 2 read (`results/j5_gate2.json`): the existing predictor does not hold over 32 steps.** Same 60
  pairs and search as gate 1, head B on predicted latents. The rollout runs as one fp16 Core ML graph (in torch
  on the GPU a predictor step took about 100 ms); it matches torch to within 0.012 on the cost.

  | Head B | Learned predictor | Engine (gate 1) |
  |---|---|---|
  | Mean, 8 macro steps (32 predictor steps) | 0.150 | 0.583 |
  | Lowest, 8 macro steps | 0.217 | 0.567 |
  | Mean, 2 macro steps (8 predictor steps) | 0.317 | 0.417 |
  | Arm A, same pairs (4 predictor steps) | 0.300 | |

  - **Against the line:** 0.150 is under 0.35. A top predictor with a 16-tic step is trained next and the gate
    repeated, as registered.
  - **What it shows:** the longer the learned rollout, the worse the planner: 0.30 at 4 steps, 0.32 at 8,
    0.15 at 32, while the engine's rollouts gain from the same horizon. Nothing beyond 512 units is reached.
  - **Planning call:** 2.9 s median beside a companion project's training; not a latency figure, and far over 250 ms.
- **Gate 3 registered; top predictor `ext/runs/top1` training** (16-tic step, rolled 8 steps, 12,000 steps of
  batch 64, float32 as `pred2`). A first launch in half precision was stopped after three minutes and restarted
  in float32, before any evaluation row beyond step 0: `pred2` was trained in float32 because the first
  predictor overflowed in float16, and the registration says "otherwise `pred2`'s settings". The gate-3 path was
  run once on the untrained step-0 checkpoint to check that the code runs (1 pair, result discarded).

## 2026-11-18

- **Top predictor trained (`ext/runs/top1`):** 12,000 steps in 406 minutes beside a companion project's training, no
  skipped steps. Part-a error at 16 to 128 tics ahead: 0.72 to 0.78, against 0.80 to 0.92 with shuffled
  actions and 1.29 to 1.86 for copy-last. Training loss ended at 0.66.
- **J5 gate 3 read (`results/j5_gate3.json`): 0.050, under arm A's 0.300.** Same 60 pairs, head B on the top
  predictor's latents, 8 steps of 16 tics.

  | Head B, 8 macro steps | Engine | `pred2` (32 steps of 4 tics) | `top1` (8 steps of 16 tics) |
  |---|---|---|---|
  | Mean | 0.583 | 0.150 | 0.050 |
  | Lowest | 0.567 | 0.217 | 0.050 |

  Arm A on these pairs is 0.300, arm D 0.433, random actions about 0.02. A planning call took 632 ms median
  (not a latency figure; another project shared the GPU).
- **Diagnostic after seeing gate 3, not registered (`results/j5_action_check.json`):** is the result a bug? From
  60 development starts one random macro action was executed in the engine and each predictor was asked which
  of the 42 it was, by the error of its predicted latent to the true next latent.

  | | True action ranked first (chance 0.024) | In the first five | Right turn picked (chance 0.14) | Error with the true action | Copy-last |
  |---|---|---|---|---|---|
  | `pred2`, four steps | 0.117 | 0.467 | 0.333 | 1.11 | 1.38 |
  | `top1`, one step | 0.100 | 0.300 | 0.267 | 1.13 | 1.38 |

  Both predictors respond to the action, both weakly, and `top1`'s predictions vary less across actions (spread
  0.19 against 0.47). The pipeline is doing what it was built to do; the model is weak, not miswired. The error
  here (1.1) is well above the part-a figure (0.72) because a start after 48 idle tics followed by one held
  action is unlike the recordings.
- **J5 ends by its stop rule, without a registered run.** Gate 3's line was written before the predictor was
  trained: at or under arm A, no arm H that plans over the long horizon with a learned model beats arm A.
  - **What J5 found:** a long horizon helps when the model is the engine (head B 0.417 at 32 tics, 0.583 at
    128), and hurts when the model is learned (0.300 at 16 tics, 0.317 at 32, 0.150 and 0.050 at 128).
    The limit of the hierarchy is the long-range model, on top of the cost limit already known (the pose cost
    reaches 0.833 with the same search).
  - **Not tried:** a top level that picks subgoal latents for the low level; a top predictor trained on held
    macro actions; more than one seed or a longer training run of `top1`. Arm D already covers the subgoal idea
    with a memory in place of a model.
  - **Encoders:** V-JEPA 2.1 ViT-B was no better as a cost, raw or under a trained head; much better at place
    recall. DINOv3 was not tested (gated files).
- **J6 registered (the author asked for a pose-probe cost as a closing measurement) and J7 registered (the author
  asked to reopen the project and queue some exploration).** Branch `j6-pose-probe`.
  - **J3's identical 0.330 for arms A and B is a coincidence:** each succeeded on 99 of 300 pairs, 54 in
    common, 45 unique to each; final positions differ on 295 of 300 episodes.
  - **Encoder fidelity not checked:** loading Meta's DINOv2 code through `torch.hub` was denied by the session's
    permission rules. `jepa/fidelity.py` is written and not run.
  - **Pose probe trained (`results/j6_probe.json`), before any J6 run:** on part a the median position error
    is 112 units and the angle error 8 degrees; 0.33 of frames are within 64 units and 30 degrees (replay
    sources 0.31 to 0.61, random-action sources 0.08 to 0.22). It is weak; the runs go ahead as registered.
  - **Smoke tests, results discarded:** the hand-off runner on one pair with the engine and with `top1` as the
    top level; six training steps with the inverse-dynamics loss.
  - **Published since J5 was designed:** H-JEPA (arXiv 2610.06805, October 2026) and HWM (arXiv 2604.03208)
    report gains from hierarchies whose top level hands subgoal latents to the level below, on AntMaze, PushT
    and robot arms. J5 did not build that hand-off; E1 and E3 do.
- **J6 read (11:35, `results/j6_summary.json`), 120 pairs:**
  - **Probe cost on the engine's rollouts: 0.200.** That is at most 0.50, so by the registered line the frozen
    features, as read by this probe, are the limit. It is below the latent cost on the same rollouts (0.400;
    difference −0.200, interval −0.292 to −0.108) and far below the true pose cost (0.892).
  - **Probe cost on `pred2`'s predictions: 0.158,** below arm A (0.325; difference −0.167, interval −0.267 to
    −0.067) and arm B (0.300). No line was set for this run.
  - **Not gated:** both probe runs pass within the success radius at some point more often than the latent
    cost does (0.525 and 0.542 against 0.450) and do not hold it.
  - **What the reading does not cover:** one probe design, trained on these recordings. A pose error of 112
    units at the median says the probe is the weak part; it does not show that no reader of these latents
    could do better.
- **J7 E1 read (14:10, `results/j7_handoff.json`), 60 development pairs:**
  - **Hand-off with the engine as the top level: 0.150 at k = 2 (32 tics) and 0.317 at k = 4 (64 tics).** Both
    are at most 0.35, so by the registered line the hand-off loses the gain. The same engine plan executed
    directly scored 0.583 (gate 1); arm A on these pairs is 0.300 and arm D 0.433.
  - **Hand-off with `top1` as the top level, k = 2 (part of E3): 0.050,** the same as `top1` at gate 3.
  - **Reading:** the low-level planner does not reliably reach a subgoal latent even when the subgoal is a
    true frame 32 tics away, and a nearer subgoal is worse than a farther one.
  - **`top2` (E2) is still training:** step 8,000 of 12,000 at 460 minutes; part-a error 0.74 to 0.78 against
    0.81 to 0.90 with shuffled actions, a wider gap than `top1`'s.
- **Permission to fetch the public repos and DINOv2's code:** given by the author that evening. Cloned at depth 1 into `ext/cache/repos/` on Scratch, nothing installed: `stable-worldmodel`
  21446f1, `le-wm` 8edfeb3, `H-JEPA` 97054ec, `jepa-wms` 13cf1d9, `eb_jepa` 966e61e, `dinov2` 7764ea0, and the
  `pyjepa` 0.3.0 wheel. Only DINOv2's model code has been run.
- **Encoder fidelity checked (`results/j6_fidelity.json`), 32 frames a source, same weights file, on the CPU:**
  - **With Meta's position-embedding offset set to 0, the two models agree exactly** (largest absolute
    difference 0.0 on all six sources).
  - **At Meta's default offset of 0.1 they differ a little:** mean absolute difference 0.10 against a mean
    token magnitude of 1.8, mean cosine 0.998, and a few tokens as low as 0.68.
  - **Reading:** the port in `jepa/model.py` is the same network. The one difference is that it resizes the
    position embedding to the 12×16 grid without Meta's 0.1 offset, so the project's latents are DINOv2's
    with a slightly different position embedding, not the reference output token for token. Nothing was
    re-encoded and no result changes.
- **J8 registered and started (on the author's go-ahead).**
  - **Code review before registration:** three read-only passes over the six codebases. What differs from this
    project: LeWM and H-JEPA train the encoder (one 192-number latent a frame, SIGReg against collapse);
    H-JEPA's upper levels plan in their own latent space with learned latent actions and a gradient planner
    on continuous actions; EB-JEPA's ablation loses almost everything without its inverse-dynamics loss
    (97 % to 1 % on Two Rooms); LeWM and jepa-wms search with 300 samples and 30 iterations; all count success
    as "ever within range". None reports a first-person result.
  - **Environment:** Python 3.11 venv at `ext/venv_hjepa` (uv, caches on Scratch) with H-JEPA's core and
    training dependencies, without `decord` and the `env` extra. Working copy of H-JEPA 97054ec at
    `ext/runs/j8/H-JEPA`; its diff and the three Doom configs are in `docs/j8/`.
  - **Changes to H-JEPA's code, all for the Mac or the image shape:** a non-square image size is passed as a
    list; position-embedding interpolation is skipped for the non-square model; one logging metric made
    contiguous for MPS; forked data workers; the inverse-dynamics loss can target the raw joined action
    (T3). `accelerator: mps`, `precision: 32-true`.
  - **Predictor size:** H-JEPA's bundled LeWM configs use a smaller predictor (depth 4, 8 heads) than LeWM's
    own release (depth 6, 16 heads, MLP 2048). The registration says "as published", so the Doom config uses
    LeWM's own. 17.9 million parameters.
  - **Data:** `jepa/j8_data.py` wrote 856,600 training frames in 682 episodes (32 GB) and 47,900 part-a frames
    to `ext/runs/j8/home/`.
  - **T1 smoke (one pair, discarded):** 118 s an episode on `pred2`, a median of 736 distinct sequences rolled
    a plan out of the 9,600 sampled.
  - **T2 and T3 budget, fixed before training:** a 300-step measurement gave 0.74 steps a second with the GPU
    shared (6,612 steps an epoch at batch 128). Budget: **6 epochs each** (39,672 steps; H-JEPA's own sim
    configs use 5 to 10), about 15 hours each at that rate. The two run side by side.
  - **Memory incident (21:15), my doing:** swap rose from 18 GB to 53 GB within four minutes of starting T2
    and T3 side by side. Each used about 20 GB (float32, 192 patches a frame, batch of 512 frames), beside the
    J7 predictor `top2` at 50 GB. I stopped both J8 runs at about step 100; nothing of theirs is kept. They
    now run one after the other, starting when `top2` finishes (`ext/runs/j8/chain.sh`). The 6-epoch budget is
    unchanged.

## 2026-11-19

- **J7 queue finished (23:19 on the 18th). E2 and E3 read; both miss.**
  - **`top2` (inverse-dynamics weight 1.0), 12,000 steps, 656 minutes:** part-a error 0.72 to 0.78 against 0.80
    to 0.93 with shuffled actions, a wider gap than `top1`'s. The inverse-dynamics loss fell to 0.0004, so the
    predicted frame carries the action in a form the reader can pick out; that did not make the prediction
    more accurate for the true action.
  - **Action diagnostic (`results/j7_action_check.json`):** the true macro action ranks first on 0.067 of
    starts for `top2`, against 0.100 for `top1` and 0.117 for `pred2` (chance 0.024). No better.
  - **E2, `top2` as the model for the 128-tic plan (`results/j7_top2.json`): 0.050.** The line was 0.30; the
    top-level question stays closed.
  - **E3, hand-off with `top2`, k = 2 (`results/j7_handoff.json`): 0.050,** as with `top1`. Neither learned
    hand-off beats arm A (0.300), so no arm H is frozen and J5's registered test is not run.
  - **J7 as a whole:** the subgoal hand-off loses the long horizon's gain even with a perfect top level
    (0.150 and 0.317 against 0.583), and an inverse-dynamics loss on this repo's 16-tic predictor does not
    make it usable for planning.
- **J8 T1, the two `pred2` arms read (`results/j8_t1.json`), 60 development pairs:**
  - **Latent cost at the last step, 320 × 30: 0.417** against arm A's 0.300 on the same pairs; difference
    +0.117, interval −0.017 to +0.250. The interval includes zero, so by the registered reading this is not
    shown to be under-searching, though it leans that way. A median of 811 distinct sequences a plan.
  - **Mean of the latent cost over the four steps, 320 × 30: 0.067** (difference −0.233, interval −0.367 to
    −0.100). Summing the cost over steps, as EB-JEPA and jepa-wms can, is clearly worse here: the agent passes
    the goal about as often (ever within 0.383) and does not stop there.
  - **Engine arm:** the smoke episode took 714 s, under the 15-minute limit, so it runs with 30 iterations as
    registered (started 03:05, about 12 hours).
- **T2 training started 03:01** after an idle gap; T3 follows it.

### J8 T1 engine arm read (2026-11-19, 18:30)

- **Result:** the real engine's rollouts with the last-step latent cost at 320 samples × 30 iterations reach
  0.333 on the 60 pairs (ever within 0.383), against 0.367 for the 64 × 3 search on the same pairs. Difference
  −0.033, interval −0.133 to +0.067. Median 855 distinct sequences a plan. The run took 47,591 s.
- **Reading (as registered):** the interval is not above zero, so the engine ceiling of J3 was not set by
  under-searching. With `pred2` the larger search leaned positive (0.417 against 0.300, interval −0.017 to +0.250)
  and did not clear zero either. T1 reads: the search budget is not the limit.
- **T2 training finished** at 12:16 (6 epochs, exit 0, no traceback). T3 is at epoch 5 of 6. T2's frames are
  being embedded now for the registered measure.

### J8 T2 read: LeWM trained end to end on Doom, as a cost (2026-11-19, 19:20)

- **Embedding:** two false starts of `jepa/j8_embed.py` (a relative path through the `ext` symlink, then the
  H-JEPA folder missing from the import path). It now runs with an absolute script path and `PYTHONPATH=..:.`.
- **Result (`results/j8_encoders.json`, part a, never trained on):**

| Encoder | Agreement | Near | Far | Spearman | Place recall |
|---|---|---|---|---|---|
| LeWM ViT-tiny, 192 numbers, 6 epochs on MAP01–03 | 0.760 | 0.772 | 0.651 | 0.576 | 0.319 |
| DINOv2 ViT-S/14, frozen, 48 × 384 (J5's check) | 0.700 | 0.728 | 0.564 | 0.479 | 0.216 |

- **Reading (as registered):** the line was far-band agreement ≥ 0.65, standardised. 0.651 meets it, by 0.001.
  The far band is above DINOv2's on five of the six sources (0.61 to 0.71 against 0.44 to 0.61; MAP02 replay is
  level). So T4 runs for T2.
- **Caution:** a pass by 0.001 on about 1,800 far triplets is inside the noise of the line itself. The solid part
  is the gap to DINOv2 (+0.087 far, +0.060 overall), from one vector of 192 numbers against 18,432.

### J8 T4 planner built and smoke-tested (2026-11-19, 19:55)

- **Export (`jepa/j8_export.py`):** the trained LeWM's encoder and a 4-step rollout are traced to TorchScript so
  this repo's planner can load them without H-JEPA's packages. Traced and loaded copies agree exactly. They run
  on the CPU: the traced graph failed on the GPU ("Placeholder storage has not been allocated on MPS device").
- **Check on part a (512 one-step predictions, T2):** error 0.0262 with the true action, 0.0301 with a shuffled
  action, 0.0282 copying the last latent, against a latent variance of 0.956. The predictor uses the action, but
  one 4-tic step moves the latent very little, so the spread a planner sees over actions is small.
- **Planner (`jepa.j8 lewm`):** `j3.Cem` (64 × 3) or `BigCem` (320 × 30) over the 13 primitives, 4 steps, 2
  executed; context of 3 frames 4 tics apart with the 2 action chunks executed between them; cost is the mean
  squared difference of the last predicted latent to the goal's.
- **Smoke test:** two development pairs with the small search, to check that it runs: 177 ms a plan, 8 s an
  episode. Neither ended at the goal. No reading is taken from two episodes.
- **Waiting for T3** before the T4 run, because the registration uses the better of T2 and T3 by far-band agreement.

### J8 T3 read: LeWM with an inverse-dynamics loss (2026-11-19, 22:00)

- **Training:** finished 21:34 (6 epochs, exit 0, no traceback).
- **Result (`results/j8_encoders.json`, part a):** agreement 0.717, near 0.753, far 0.588, Spearman 0.493, place
  recall 0.300. The far band misses the 0.65 line; it is above DINOv2's 0.564 and below T2's 0.651.
- **Action use (`check.json`, 512 one-step predictions):** error 0.058 with the true action, 0.141 shuffled,
  0.100 copying the last latent. T2's were 0.0262, 0.0301 and 0.0282. The inverse-dynamics loss made the latent
  carry the action strongly and made it a somewhat worse cost.
- **T4 as registered:** runs on T2 (the better far band), with the 64 × 3 and 320 × 30 searches.
- **Added after seeing these numbers, logged as such:** the same two T4 runs on T3, as an unregistered arm with
  no line. Reason: T3 is the only model in this project whose prediction clearly depends on the action, which
  is what the planner needs, and each run costs minutes.

### J8 T4 read, and J8 ends (2026-11-20, 00:10)

| Model, search (60 development pairs) | At goal | Ever within | Minus arm A (interval) |
|---|---|---|---|
| T2 LeWM, 64 × 3 | 0.033 | 0.150 | −0.267 (−0.383 to −0.167) |
| T2 LeWM, 320 × 30 | 0.033 | 0.167 | −0.267 (−0.383 to −0.150) |
| T3 LeWM + inverse dynamics, 64 × 3 (unregistered) | 0.083 | 0.233 | −0.217 (−0.333 to −0.100) |
| T3 LeWM + inverse dynamics, 320 × 30 (unregistered) | 0.067 | 0.217 | −0.233 (−0.350 to −0.117) |
| Arm A | 0.300 | 0.400 | |

- **Reading (as registered):** T4's line was success above arm A with the interval above zero. Both searches
  on T2 are far below arm A with intervals wholly under zero. T4 misses, so T5 (the published hierarchy) does
  not run, and J8 ends.
- **What it says:** T2's latent orders frames by distance better than DINOv2's (far band 0.651 against 0.564),
  and plans much worse. A single 192-number latent moves about 3 % of its variance in a 4-tic step, and the
  predictor's use of the action is a tenth of that, so the planner's choice among sequences is close to noise.
  T3 uses the action strongly and is still far below arm A. A larger search changed nothing for either.
- **Limits:** one seed and six epochs of each model; the LeWM planner wiring is mine (context of 3 frames 4 tics
  apart, this repo's discrete CEM) and was checked only by the one-step test and the traced-copy test; LeWM's
  own gradient or continuous-action solver was not used, as registered.

## 2026-11-20: J9, the project reopened for the published H-JEPA planner

- **Decision:** asked whether H-JEPA had been pushed as far as it would go, the assistant answered no: T5 was
  never run, the solver was this repo's, and each model had one small training run. The author chose to reopen
  the project and run it. This overrides J8's stop rule. Branch `j9-hjepa`.
- **Before this:** an adversarial review for publication was done on `main` (two commits; their hashes changed in the later history rewrites).
  Publication waits for J9.
- **Scratch:** J8's training file was deleted in the clean-up on 2026-11-20 and is being rebuilt with
  `jepa/j8_data.py`.
- **Read before registering (code only, nothing run):** H-JEPA's `hierarchical_solver.py`, the bundled
  `GradientSolver` and `WorldModelPolicy`, and the four-room training and evaluation configs. Their flat
  planner looks 23 action blocks ahead and optimises continuous actions by gradient; J8's T4 looked 4 blocks
  ahead with a discrete search. Their flat LeWM trains for 10 epochs on 1 million transitions, so J8's six
  epochs on 857,000 frames was not far from the published budget.
- **J9 registered** in `docs/PREREG.md` before any J9 training or planning.

## 2026-11-20 (evening): J9, the planner's speed, a restart, and tuning trial 1 logged before it runs

- **Smoke episodes (not readings).** H-JEPA's flat `GradientSolver` runs on Doom through `jepa/j9.py`. At the
  four-room settings (200 samples, 90 gradient steps, horizon 22) one solver call took 19–22 s beside training,
  about 17 minutes an episode. Two trial episodes both failed; their files were deleted.
- **Where the time goes.** A profile shows the cost is the rollout itself: 22 sequential predictor calls and the
  backward pass through them, about 0.3 s a gradient step at 50 samples and 1.2 s at 200 on one CPU thread. The
  GPU is no faster for this size of model (43–53 s for 90 steps with training paused).
- **Training was lost twice.** The first `doom_hjepa_l2` run slowed from 0.6 to about 0.03 steps a second during
  the day (cause not found) and was killed at step 3,150 of epoch 1 when the Mac restarted at 20:19. Resumed from
  the step-2,000 checkpoint at 20:28, it ran at 1 step a second until I paused it with SIGSTOP to time the planner
  alone; after SIGCONT it hung in a copy to the GPU. Killed and resumed again from step 2,000 at 21:11. Planner
  tests on the GPU beside training also cut training to 0.25 steps a second. From here the planner stays on the CPU
  while training runs, and the training job is never paused.
- **How the runs are made affordable (decided before any reading).** Episodes run as six single-thread CPU
  processes, each taking every sixth pair (`--shard`), merged afterwards. This changes speed, not the planner.
  Sample and step counts are planner settings and fall under the registered tuning allowance.
- **Flat tuning trial 1 of 10 (logged before it runs).** Model `doom_lewm_idm` (chosen for tuning because its
  latent responds more to the action; the frozen settings then apply to both flat models), the 30 tuning pairs,
  samples 50, steps 30, everything else at the four-room values.
- **The training slowdown explained (22:00).** The two-level training fills memory with GPU buffers: 56 GB of
  footprint after about 900 steps, 53 GB of it graphics memory, then swap, which is the fall from 0.6 to 0.03 steps
  a second seen all day (so the hang at 21:05 was probably the same thing and not my pause). The flat models never
  showed it; the likely difference is that the two-level model encodes a different number of frames each step.
  `train9.sh` now sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.75` and `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6` (0.35
  was too low: out of memory in the first minute). Resumed from step 2,000 at 22:09: footprint steady at 32 GB,
  about 0.85 steps a second. No change to H-JEPA's code or the model's settings.
- **Flat tuning trial 1, read.** Success 0.100 (3 of 30), ever within 0.333, median 8.7 s a solver call
  (`results/j9_tune_flat1.json`).
- **Flat tuning trial 2 of 10 (logged before it runs).** The four-room settings unchanged (samples 200, steps 90),
  same model and pairs, to see what the cut in trial 1 cost.

## 2026-11-21 (early hours): J9, the two-level training's memory failure found and fixed

- **Corrections to the 22:00 note.** The memory cap did not fix it: the run died out of GPU memory at step 2,850
  (23:04), and so did four more attempts, each about 800 steps after its process started. Three guesses were wrong
  and are withdrawn: cached GPU buffers (releasing them every 4 steps changed nothing), the varying number of frames
  encoded a step (encoding all 7 every step died at the same point), and my pause of the job.
- **The cause.** A census of GPU tensors showed whole input batches staying alive: 2 copies at step 300, 8 at 700,
  18 at 760. They sit in reference cycles, which only Python's cycle collector frees, and its full sweeps become
  rarer as the process ages. The flat models, trained through the same code, did not show it.
- **The fix.** `hjepa_forward` now calls `gc.collect()` every 20 training steps when the model has more than one
  level. H-JEPA's encoding path is as published. Resumed from step 2,000 at 02:22: live GPU memory 0.38 GB at 500,
  1,000 and 1,500 steps, about 0.9 steps a second. The launcher keeps the memory cap (0.75 / 0.6) so a recurrence
  fails fast instead of swapping. The working copy's full diff from commit 97054ec is `docs/j9/hjepa_mac.diff`.
- **Cost.** About 21 hours of training time lost; the only checkpoint until tonight was step 2,000. Each restart
  resumed mid-epoch from that checkpoint, with a dataloader that does not resume its order, so the first epoch has
  seen some batches more than once.
- **Flat tuning trial 2, read (04:06).** The four-room settings: success 0.067 (2 of 30), ever within 0.333, median
  69 s a solver call beside training (`results/j9_tune_flat2.json`). No better than trial 1's 0.100 at a seventh of
  the cost, so later trials keep samples 50 and steps 30.
- **Flat tuning trials 3 and 4 of 10 (logged before they run, run side by side).** In trial 1 a third of episodes
  came within range at some point but only a tenth ended there. Trial 3: horizon 8 blocks (32 tics) instead of 22,
  for a nearer-sighted plan. Trial 4: learning rate 0.3 instead of 0.1, since 30 steps at 0.1 may move the plan
  little. Everything else as trial 1.
- **Flat tuning trials 3 and 4, read (05:00).** Trial 3 (horizon 8): success 0.067, ever within 0.400. Trial 4
  (learning rate 0.3): success 0.033, ever within 0.333. Four trials span 1 to 3 successes in 30, which is within
  noise of each other (`results/j9_tune_flat3.json`, `results/j9_tune_flat4.json`).
- **Two-level planner smoke test (not a reading).** `HierarchicalSolver` ran a whole episode on the epoch-1
  checkpoint of `doom_hjepa_l2` at the first attempt, 179 s on four CPU threads at reduced sample counts. The
  result file was deleted. Two-level tuning waits for the 7-epoch model.
- **Flat tuning trials 5 and 6 of 10 (logged before they run, side by side).** Trial 5: `action_clip_sigma` 2, so
  the optimiser cannot push actions more than two standard deviations from the recordings' mean (unset until now).
  Trial 6: cost on the last predicted state only (`cost_last_n` 1). Everything else as trial 1.
- **Flat tuning trials 5 and 6, read (06:03).** Trial 5 (action clip at 2 sigma): success 0.000, ever within 0.267.
  Trial 6 (cost on the last state only): success 0.033, ever within 0.233. Trial 1 (0.100) remains the best of six.
- **Cost to training.** With twelve planner processes beside it, training fell to about 0.16 steps a second
  (700 steps in 73 minutes). From here at most four planner processes run beside training.
- **Flat tuning trials 7 and 8 of 10 (logged before they run, one after the other, four processes).** Trial 7:
  horizon 4 blocks (16 tics, the horizon of this repo's own planner). Trial 8: button threshold 0.3 instead of 0.5,
  so a button the plan half-presses is pressed. Everything else as trial 1.
- **Flat tuning trials 7 and 8, read (07:15).** Trial 7 (horizon 4): success 0.067, ever within 0.300. Trial 8
  (button threshold 0.3): success 0.067, ever within 0.333.

## 2026-11-21 07:20: J9, flat planner settings frozen (before any run on the 60 development pairs)

Eight of the ten allowed flat tuning trials were run, all with `doom_lewm_idm` on the 30 tuning pairs:

| Trial | Change from the four-room settings | Success | Ever within |
|---|---|---|---|
| 1 | samples 50, steps 30 | 0.100 | 0.333 |
| 2 | none (samples 200, steps 90) | 0.067 | 0.333 |
| 3 | trial 1 + horizon 8 | 0.067 | 0.400 |
| 4 | trial 1 + learning rate 0.3 | 0.033 | 0.333 |
| 5 | trial 1 + action clip 2 sigma | 0.000 | 0.267 |
| 6 | trial 1 + cost on the last state only | 0.033 | 0.233 |
| 7 | trial 1 + horizon 4 | 0.067 | 0.300 |
| 8 | trial 1 + button threshold 0.3 | 0.067 | 0.333 |

No trial stands out from the others (0 to 3 successes in 30), so the choice is by the highest count and, among
near-equals, the settings closest to the published ones at an affordable cost: **trial 1** (horizon 22, samples 50,
steps 30, learning rate 0.1, cost on the last 2 states, no action clip, threshold 0.5). The two unused trials are
given up. Registered runs 1 (`doom_lewm`) and 2 (`doom_lewm_idm`) and the flat arm of run 4 use these settings.
Runs 1 and 2 start now, four CPU processes each, one after the other.

## 2026-11-21 11:05: J9, registered runs 1 and 2 read (flat planner, 60 development pairs)

- **Run 1, flat `doom_lewm`:** success 0.083 (5 of 60), ever within 0.233 (`results/j9_reg_flat_lewm.json`).
- **Run 2, flat `doom_lewm_idm`:** success 0.017 (1 of 60), ever within 0.200 (`results/j9_reg_flat_lewm_idm.json`).
- Arm A on the same pairs is 0.300. Paired intervals come with `summary` once runs 3 and 4 are in.
- The model used for tuning (`doom_lewm_idm`) did worse here than on the tuning pairs (0.100) and worse than the
  plain model; with counts this small that is within noise, and no setting is changed.
- **Jobs.** From here every doomJepa job goes through `pueue`, group `doomjepa`, one at a time (the author's
  request: the machine is shared with other projects' runs and was at load 61 on 18 cores).

## 2026-11-21 21:25: J9, the two-level model trained; two-level tuning trial 1 logged before it runs

- **`doom_hjepa_l2` finished** its 7 epochs at 21:20 (exit 0), 19 hours after the restart with the fix; live GPU
  memory was 0.38 GB to the end. No reserve training run has been used.
- **Two-level tuning trial 1 of 10 (logged before it runs).** The four-room two-level settings unchanged: level 2
  horizon 12, 800 samples, learning rate 0.1; level 1 horizon 2, 100 samples, learning rate 0.08; 90 steps. The
  30 tuning pairs, six CPU processes, one pueue task.
- **Two-level tuning trial 1, read (2026-11-22 00:36).** The four-room two-level settings: success 0.033 (1 of
  30), ever within 0.200, median 41 s a solver call, about 35 minutes an episode (`results/j9_tune_two1.json`).
- **Two-level tuning trials 2, 3 and 4 of 10 (logged before they run, queued one after another in pueue).**
  Trial 2: level 2 samples 200, level 1 samples 50, steps 30, the same cut as the flat planner's. Trial 3: trial 2
  with level 2 horizon 6 instead of 12. Trial 4: trial 2 with level 1 horizon 4 instead of 2, so the low level has
  16 tics to reach each subgoal.
- **Two-level tuning trials 2 to 4, read (02:32).** Trial 2 (reduced samples and steps): success 0.033, ever within
  0.267. Trial 3 (level 2 horizon 6): 0.000, 0.167. Trial 4 (level 1 horizon 4): 0.000, 0.133.
- **Two-level tuning trials 5, 6 and 7 of 10 (logged before they run, queued in pueue).** Each is trial 2 with one
  change. Trial 5: learning rates tripled (level 2 0.3, level 1 0.24). Trial 6: action clip at 2 sigma. Trial 7:
  button threshold 0.3.
- **Two-level tuning trials 5 to 7, read (04:32).** Trial 5 (tripled learning rates): success 0.067, ever within
  0.200. Trial 6 (action clip 2 sigma): 0.000, 0.100. Trial 7 (button threshold 0.3): 0.000, 0.200.

## 2026-11-22 04:35: J9, two-level planner settings frozen (before runs 3 and 4 on the 60 development pairs)

Seven of the ten allowed two-level tuning trials were run, all with `doom_hjepa_l2` on the 30 tuning pairs. The
successes run from 0 to 2 in 30 and no trial stands out, so as for the flat planner the choice is the highest
count: **trial 5** (level 2: horizon 12, 200 samples, learning rate 0.3; level 1: horizon 2, 50 samples, learning
rate 0.24; 30 steps; cost on the last 2 states; no action clip; threshold 0.5). The three unused trials are given
up. Run 3 uses these settings. Run 4 (level 1 of `doom_hjepa_l2` planned flat) uses the flat settings frozen on
2026-11-21 07:20. Both are queued in pueue, run 3 first.

## 2026-11-22 07:35: J9 read, and ended

On the 60 development pairs (`results/j9.json`; arm A 0.300, ever within 0.400):

| Run | Success | Ever within | Minus arm A (95 % interval) |
|---|---|---|---|
| 1. flat, `doom_lewm` | 0.083 | 0.233 | −0.217 (−0.350 to −0.100) |
| 2. flat, `doom_lewm_idm` | 0.017 | 0.200 | −0.283 (−0.400 to −0.183) |
| 3. two-level, `doom_hjepa_l2` | 0.067 | 0.133 | −0.233 (−0.367 to −0.117) |
| 4. level 1 of `doom_hjepa_l2`, flat | 0.050 | 0.100 | −0.250 (−0.383 to −0.133) |

- **Main line: missed** (run 3 is 0.067 against 0.300). **Hierarchy helps: not shown** (run 3 minus run 4 is
  +0.017, interval −0.050 to +0.084). No confirmation run on the test pairs, as registered.
- Run 1 minus run 2 is +0.067 (interval +0.017 to +0.133), an unregistered comparison of two weak arms.
- By the stop rule J9 ends here. No reserve training run was used; 8 of 10 flat and 7 of 10 two-level tuning
  trials were used. Write-up: `docs/WRITEUP.md` (J9) and `README.md`.

## 2026-11-22: line of sight for the J3 pairs (a reading added after the close, at the author's question)

Not registered, and made with every result known. `jepa/sight.py` reads each map's sectors from the engine and
checks the straight line from start to goal against one-sided lines (walls), two-sided lines with no opening
(closed doors) and openings the eye line misses (ledges). Doors are as at the level's start, which is the state
each J3 episode runs in. On the 300 test pairs of MAP01–03 (`results/j3_sight.json`): clear 234 (arm A 0.402),
wall 41 (0.098), closed door 14 (0.000), ledge 11 (0.091). With a clear line arm A scores 0.507 under 256 units
and 0.233 beyond. The goal was within the 90° view at the start in 35 % of pairs. So about a fifth of the pairs
had the goal out of sight, and most failures (140 of 201) had a clear line. Sanity checks: every line has one or
two owning sectors; the clear share falls with distance (0.97 under 128 units to 0.43 over 512).

## 2026-11-22: J10 registered, the project reopened for due diligence (the author's decision)

The author expects no change to the result and wants the record to show the published methods had a fair run.
J10 is in `docs/PREREG.md`: (A) reproduce H-JEPA's four-room numbers on this Mac, from its published checkpoints
and from a run trained here; (B) a second seed of the Doom models; (C) LeWM from its own repository at its own
recipe; (D) the trained encoders as the cost with the real engine; (E) a draft note to the authors. Found while
scoping: H-JEPA's own configs train 5 to 9 epochs, so J9's 7 matched its recipe, while LeWM's own repository
trains 100 epochs at 224 pixels, which J8 did not. Downloads agreed by the author: the four-room dataset, tasks
and checkpoints (about 6 GB), and LeWM's public data and checkpoints as needed.

## 2026-11-22 (evening): J10 queued; two changes to H-JEPA's evaluation code, logged before the reruns

- **Queued in pueue (`doomjepa`):** the part A download (done, checksums passed by the script), the six
  published-checkpoint evaluations (A1), seed-43 training of `doom_lewm` and `doom_hjepa_l2` with their planner
  runs (B), four-room training from scratch (A2), and the three encoder tests with the real engine (D). Part C
  is not built yet.
- **A1 failed at first, all six, before any task was played:** `planning_eval.py` moves the model to `cuda`
  unconditionally, and the gradient solver passes float64 state tensors to the device, which the Mac GPU does
  not support. Two changes, both only reached on a machine without CUDA: the model goes to `mps` when CUDA is
  absent, and float64 tensors are cast to float32 when the solver's device is `mps`. The full diff is
  `docs/j10/hjepa_mac.diff`. A two-task smoke test then ran end to end (not a reading; its output was deleted),
  at about 4.7 minutes a task beside training, so about 4 hours a checkpoint.
- **Part D smoke test (not a reading):** one engine-arm episode with the `doom_lewm` encoder ran in 98 s;
  `jepa/j10.py` holds the arm, which reuses `j3.run_oracle` with only the encoder changed.

## 2026-11-22 (night): J10 part C set-up, and a disagreement between LeWM's config and its paper

- **Set-up (no reading):** `lucas-maes/le-wm` at commit 8edfeb3 needs the released `stable-worldmodel` (0.1.1)
  and `stable-pretraining` (0.1.8), which H-JEPA's bundled copy is not, so it has its own environment on Scratch
  (`venv_lewm`, Python 3.11). `hdf5plugin` had to be added before the package would read HDF5 files. No file
  of the repository is edited; one data config is added (`docs/j10/lewm_doom_data.yaml`: the J8 Doom file, one
  row a tic, `frameskip: 4` as in J8, so a sample is 4 frames 4 tics apart with 4 blocks of 4 tics' actions).
- **Overrides to `lewm.yaml`, all forced by the machine:** `trainer.accelerator=mps`; `trainer.precision=32-true`
  in place of `bf16`, which the Mac GPU does not support; `wandb.enabled=false`.
- **Frame shape:** the recordings are 96 × 128. The repository resizes the shorter side to `img_size`, so "224"
  here means 224 × 299 (16 × 21 patches of 14), not a square crop. Nothing is cropped.
- **Smoke test (not a reading):** 20 batches ran end to end, taking 63 minutes beside the seed-43 training, which
  says nothing about speed. **My mistake:** `stable-pretraining` wrote its run folder (414 MB) to `~/.cache` on
  the main disk, against the storage rule. Deleted, and `SPT_CACHE_DIR` now points at Scratch in `env.sh`.
- **Timing test queued** (pueue 1301, next after the running training, alone on the GPU): 40 batches at 224 and
  40 at 96 × 128, 14 minutes each at most.
- **Config against paper, found while working out the step count:** `lewm.yaml` says `max_epochs: 100`; the
  paper (arXiv 2603.19312, appendix) says each world model is trained for 10 epochs, on a Push-T set of 20,000
  episodes of 196 steps on average. That is about 3.5 million windows, 24,900 batches an epoch at 128 after the
  0.9 split: about 249,000 steps for 10 epochs and 2.49 million for 100. On the Doom data (about 5,950 batches
  an epoch) those are 42 and 418 epochs. The registration says 100 epochs' worth of steps capped at 5 days; it
  was written from the config before I read the appendix. Not changed here: the choice is the author's and is
  put to them before the run is queued.

## 2026-11-23: part C training length changed to the paper's (the author's decision, before any part C result)

Put to the author with both step counts; the answer was to follow the paper. Part C trains for the steps of 10
Push-T epochs (about 249,000), which is 42 epochs of the Doom data, in place of the config's 100 epochs' worth
capped at 5 days. Logged in `docs/PREREG.md` under part C. The timing test had not yet run and no part C model
exists. The cap and the resolution rule are unchanged.

## 2026-11-23 (afternoon): part C timing read, resolution and length fixed before the run; first A1 number

- **Timing test (alone on the GPU, 40 batches each, start-up included):** 224 pixels (224 × 299): 298 s, about
  7.5 s a batch. 96 × 128: 13.7 s, about 0.34 s a batch.
- **What that fixes, by the registered rules:** at 224 the 5-day cap gives about 58,000 steps, under 10 epochs of
  the Doom data and under the 20 the rule needs, and the paper's 249,000 steps would take about three weeks. So
  the run is at **96 × 128, 42 epochs, about 250,000 steps, about one day expected; the cap does not apply.**
  `img_size=96` leaves the recorded frame unresized (6 × 9 patches of 14, as the encoder floors the edge).
  The comparison with LeWM's recipe is therefore at its training length and settings but not its resolution.
- **Queued:** pueue 1304 (training, `ext/runs/j10/train_c.sh`) and 1305 after it (planner run, six CPU shards,
  merge and pairing with arm A), behind the remaining A1 evaluations.
- **Planner hook smoke test (not a reading; output deleted):** `jepa/j10c.py` ran one episode with the
  40-batch timing checkpoint: 18 plans of about 5 s each on two CPU threads, 94 s an episode. le-wm's model
  file is named `jepa.py` like this repo's package, so the script loads it under another name.
- **A1, published LeWM checkpoint, seed 42:** success 36.0 on the 50 four-room tasks (published mean of three
  seeds: 40.7 ± 6.8). The evaluation took 7.8 hours, not the 4 estimated, so the five still queued need about
  39 hours. The line is read when all three seeds are in.

## 2026-11-23 (evening): J11 registered (the author's question: would more pixels help?)

The author asked how many pixels the models see (128 × 96) and whether to test nearer what players saw; the
answer to the proposal was "Go". J11 is in `docs/PREREG.md`: J3's engine arm at 320 × 240 beside the same arm at
J3's 128 × 96, through one code path, no training. Two small code changes make it possible, both with the old
value as the default: `record.make_game(resolution=...)` and `model.load_dinov2(size=...)`. Before any episode:
one frame was encoded in each arm to time it (0.022 s and 0.054 s on one CPU thread; not a reading).
After registration, one high-arm episode was run to time it (329 s; its output was deleted and the pair is
replayed in the run, with the same seed). Queued as pueue task `j11-resolution`, next after the evaluation now
running: about 2.5 hours for the high arm and less for the low, on six CPU threads.

## 2026-11-24: J11 hung twice before any episode; the cause and the fix. More A1 numbers

- **What happened:** the J11 job started at 00:10 and played nothing for 7.7 hours; a restart with staggered
  shard starts hung the same way. Sampling the engine process showed it blocked opening a folder inside
  `DLoadSaveMenu::ReadSaveStrings`: after every save the engine lists its save folder, which by default is
  under `~/Documents`, and opening `~/Documents` was blocking on this Mac this morning (a shell glob of it
  hung too). The timing episode on 2026-11-23 did not hit it. I did not look into why that folder blocks.
- **Fix:** `j3.Env` and `j11.Env` now pass `-savedir ext/runs/j3` (Scratch) to the engine, so it lists that
  folder. It changes where the engine looks for save files and nothing in the game. Part D's jobs use the same
  `Env` and would have hung the same way.
- **Cost:** about 8 hours of queue time, no data. No J11 episode had been played before the fix.
- **A slip in the restart:** my clean-up of the hung processes also killed shard 0 of the new job. It was
  started again by hand, outside pueue (one CPU thread); the job's own merge may run before it ends, in which
  case the merge and summary are rerun by hand.
- **A1 so far:** published LeWM seed 42: 36.0, seed 43: 50.0; published two-level seed 42: 88.0.

## 2026-11-24 (evening): reading notes, four papers the author sent (no experiment; nothing here is a result of ours)

Read from arXiv: abstracts of all four, the full text of OpTTA. The demo and code links were not read.

- **AdaJEPA (arXiv 2606.32026):** fine-tunes the world model inside the planning loop, using each observed
  transition as the training signal. Repairs prediction error.
- **JEPA-TTT (arXiv 2610.00722):** keeps training the predictor across test episodes under changed dynamics;
  encoder frozen. Repairs prediction error.
- **Counterfactual World Models (arXiv 2611.24778):** estimates what another action would have done under the
  same hidden disturbance. Our episodes have no hidden disturbance.
- **OpTTA (arXiv 2610.35636), read in full:**
  - Method: AdaJEPA's loop with a second term in the update, the mean goal distance of CEM's final-iteration
    candidate rollouts, weighted so its gradient is a scheduled fraction of the prediction gradient. The model
    is reset after each task. The goal term is differentiated through predictor parameters only; with the
    encoder also adapted, the encoder moves through the prediction loss alone. The latent distance used as the
    cost is never changed.
  - Reported: higher final success than AdaJEPA in 14 of 15 shifted settings (abstract: +13.5 points over
    frozen against +6.9). In distribution, LeWM Push-T 80.0 to 92.0; DINO-WM Push-T (frozen DINOv2 encoder)
    76.7 to 81.3.
  - **Navigation is its exception:** LeWM TwoRoom frozen 93.6, AdaJEPA 93.2, OpTTA 91.2; under visual
    corruptions 61.0, 57.6, 57.2. Listed by the authors as an open limitation.
  - Some numbers (mostly the joint encoder-and-predictor panel) were lost in the HTML conversion and are not
    noted here.
- **Bearing on this project:** three of the four repair the predictor. J3 found the predictor was not the limit
  (real engine with the latent cost 0.400, with the pose cost 0.892), so none is expected to lift that ceiling.
  OpTTA's own navigation result points the same way. Use: a citation for the README's section on JEPA's future.
  Not proposed as an experiment.
- **Correction to what I first told the author from the abstract:** I said OpTTA was the only one touching the
  cost and the encoder. The full text shows it does not change the cost and applies the goal term to the
  predictor only.
- **Also sent:** Tolman (1948), cognitive maps, the idea behind J5's map memory; Held and Hein (1963), not
  checked against a source.

## 2026-11-25: J11 read — a miss; resolution ruled out at this size

Both arms finished at 02:13 (the queue's workers ran at about a quarter of the speed of a hand-started one).
The job's summary step crashed on a wrong call signature in my script (`summary()` given an argument); fixed and
rerun on the stored episodes. Shard 0 of the high arm, restarted by hand, had finished before the merge.

- **High (320 × 240) 0.381, low (128 × 96) 0.406 on the 160 pairs: −0.025 (−0.087 to +0.037). Line missed.**
- By group, all intervals include zero: MAP01-03 0.400 against 0.442; MAP04/06 0.325 against 0.300; starts
  under 256 units 0.51 against 0.52; 256 or more 0.167 against 0.217.
- **Code-path check:** low 0.406 against J3's stored 0.362, +0.044 (0.000 to +0.087). At the edge; said as
  registered. The same pairs, search and seeds; the encoder is torch at 32 bits here and Core ML at 16 in J3,
  and the engine's tie-breaks in CEM can differ from that alone. The high arm is read against low.
- **What follows, as registered:** nothing. Re-recording and retraining at the larger size is not proposed.

## 2026-11-25: reading notes, InJePA and Temporal-Distance JEPA (full text; no experiment)

Found by a web search for work since mid-2026 on the planning cost and on first-person navigation. Both read in
full from arXiv's HTML; their code was not opened.

- **InJePA (arXiv 2610.23896), image-goal navigation in Habitat MP3D, first person.**
  - Method: not a search over actions scored by distance to the goal picture. A goal-conditioned model proposes
    the next desired latent state, an inverse model turns it into one of four actions (forward, left, right,
    stop), a forward model predicts the result, which feeds the next proposal. 8 candidates, 4 steps. Frozen
    V-JEPA 2.1, DINOv3 or CroCo encoder; trained on expert shortest-path trajectories from 50 buildings on
    four RTX 4090s.
  - Result on 150 tasks in 11 unseen buildings: 65.3 % (V-JEPA), 61.8 % (CroCo), 53.1 % (DINOv3); the strongest
    baseline, LWM with CroCo, 70.2 %; a goal-conditioned diffusion policy 28.2 %; a CEM-with-goal-feature
    world model 13.3 %. Lookahead beyond 4 steps hurt.
  - **How its tasks were chosen:** 5 to 10 m to the goal, within 1 m to succeed, 200 steps. Paths nearly
    straight (geodesic over Euclidean at most 1.3, total turning at most 120°). **The goal point must lie in
    the first view with an unobstructed line of sight.** Tasks with "uninformative close views" were removed
    by hand.
- **Temporal-Distance JEPA (arXiv 2607.25337).**
  - Method: LeWM's backbone plus a head giving a directed (asymmetric) cost between two latents, regressed to
    the number of steps between frames of the same demonstration, with pairs from different demonstrations
    pushed above a margin, and a rollout-consistency term. CEM ranks by that head in place of latent distance.
  - Result: TwoRoom 100.0 against LeWM's 97.4; Reacher 97.0 against 96.0. On Push-T and Cube the learned cost
    is worse than latent distance when deployed (69 against 86; 77 against 82) although it ranks time gaps
    better; there it helps only as a training signal. A symmetric version of the head fell from 85 to 57 on
    Push-T: the asymmetric form mattered more than the labels.
  - Needs demonstrations (step order along expert trajectories is the label).
- **Bearing on this project:**
  - The nearest published first-person task excludes by construction the cases where ours fails (goal out of
    view, behind a wall or door, round a corner), and its best methods are not picture-distance planners.
    A CEM planner scored on goal features, the kind tested here, is its weakest baseline at 13 %.
  - A steps-to-goal head has not been tried here. J3's head B and J4's design 1 were trained heads on the
    frame pair, and J6 read pose; none was regressed to time between frames with a directed form. The
    recordings here are random walks and replays, not expert routes, so time between frames is a loose
    proxy for distance; that is a real difference from the paper's setting.
  - The gain it reports on navigation is 2.6 points on a task LeWM already nearly solves.

## 2026-11-25: tidying before publication (the author's request)

- "Mac Studio" changed to "Mac" where it remained: two documents, `jepa/latency.py`, and the `machine` label
  in the three J2a latency result files. Only that label changed in the result files; no number did.
- README: reproduction notes for J10 and J11 added.
- `j10-diligence` merged into `main` and pushed (the remote is private). J10 is still running; its section
  in the write-up waits for it.
- Left for the author: whether the registrations' per-entry authorship lines stay (settled 2026-12-05), the two history backups on
  Scratch, and the repository's private setting.

## 2026-11-25: J12 registered and queued (Temporal-Distance-JEPA on Doom; the author's go-ahead)

- **How it came about:** the author asked whether any of the newer repositories was worth digging into; this
  one was, because it replaces the cost and is a fork of the repository part C already runs. After I read the
  code I tried a three-batch test; the permission system refused to run the freshly cloned code and I stopped
  and asked. The author said to run it.
- **The repository:** `HKBU-KnowComp/Temporal-Distance-JEPA`, commit b4c17ca (2026-07-29), MIT, cloned to
  `ext/cache/repos/tdjepa`. No file edited; `config/train/data/doom.yaml` added, a copy of part C's
  (`docs/j10/lewm_doom_data.yaml`).
- **Smoke tests before registration (throwaway model of 3 batches of 8 on the CPU; outputs deleted; not
  readings):** its `train.py` with `variant=td_jepa` ran on the Doom data and reported its distance losses;
  `jepa/j10c.py` played one episode under each cost; `jepa/j12.py` played one engine-arm episode under each
  cost (74 s and 63 s).
- **Code:** `jepa/j10c.py` takes the repository from `J10C_REPO` and the cost from `--cost`; `j3.run_oracle`
  has a `model` cost kind that asks the model for the cost between two of its latents (the other kinds are
  unchanged); `jepa/j12.py` holds the engine arm and both summaries.
- **Registered** in `docs/PREREG.md` (J12) before any training. **Queued:** pueue 1325 (training) and 1326
  (both runs), after part C's training and run. Training time is not measured; part C's is about a day and
  this loads twice the frames a sample, so about two days is the guess. If it looks like passing the 5-day
  cap, that is logged and the epochs cut before it does, as registered.

## 2026-11-25: J10 part A1 read — a pass for both published models

- **What ran:** H-JEPA's `eval.py` on the published four-room checkpoints, seeds 42, 43 and 44, 50 fixed tasks
  each, on this Mac.
- **LeWM (flat):** 36.0, 50.0, 44.0. Mean 43.3. Published 40.7 ± 6.8; the registered band is 30.7 to 50.7.
  **Pass.**
- **H-JEPA two-level:** 88.0, 70.0, 82.0. Mean 80.0. Published 81.3 ± 6.7; the registered band is 71.3 to 91.3.
  **Pass.**
- **Reading:** this set-up (the Mac, the device change, the saved diff) reproduces the published evaluation of
  the published weights. It says nothing yet about training here; that is A2, still queued.
- **Spread:** single seeds range over 14 points (LeWM) and 18 points (two-level) on 50 tasks, so one seed alone
  would not have settled it.
- **Next in the queue:** part C's training started at 14:42 when the last evaluation finished.

## 2026-11-26: J10 part C read — a miss; LeWM from its own repository does not beat arm A

- **Training:** `le-wm`'s `train.py`, 96 × 128, 42 epochs, as registered. 20.9 hours (14:42 on the 25th to
  11:36 on the 26th), well inside the 5-day cap.
- **Run:** 60 development pairs, its CEM (300 samples, 30 iterations, top 30, horizon 5), J9's action rule, no
  tuning. One hour on six CPU shards; a plan takes 18.4 s at the median.
- **Result:** success **0.083** (5 of 60), ever within the goal 0.233. Arm A on the same pairs: 0.300.
  Difference −0.217 (−0.350 to −0.083). **Miss.**
- **Beside J9:** LeWM trained through H-JEPA's repository scored 0.083 on the same pairs with the same action
  rule. Two repositories, two planners, the same number.
- **Reading:** the low Doom numbers of J8 and J9 were not caused by training through H-JEPA's code instead of
  LeWM's own. With A1 (the published weights reproduce here), what is left is the task: pixel-trained LeWM
  with its own planner, untuned, on these recordings and these goals.
- **Not tested:** 224 pixels (the timing test ruled it out: 7.5 s a batch), tuning of the planner, expert
  recordings.
- **Queue:** J12's training (pueue 1325) started at 12:36.

## 2026-11-26: J12 training timed — inside the cap, no change

- Epoch 1 ended at 14:01 and epoch 2 at 15:27: about 85 minutes an epoch (11,748 steps an epoch at 2.5 a
  second; its variant's batch is half part C's). 42 epochs is then about 60 hours, against the 5-day cap. The
  run continues as registered and should end early on the 29th.

## 2026-11-27: a navigator as teacher — reading, a probe and a draft (J13 not registered)

- **The author's question:** does JEPA need a better teacher, as doomANE had, and could pictures of doomANE
  playing be the training data.
- **Already the case, in part:** half of the MAP01–03 frames are replays of doomANE's games (500,000 frames, 107
  long games with monsters). Every model here, J12's included, trains on them. In conversation I had said the
  recordings were all random walks; that was wrong, and the documents (which say "random walks and replays")
  were right.
- **What is missing:** many short purposeful walks between varied places with no monsters. doomANE's
  route-finder is doomLaya's `Navigator` (`ext/doomLaya-dev/doomlib/navigation.py` in doomANE; the checkout carries an Apache 2.0 licence file):
  `observe(state, tick)` then `steer(state, tick, goal_xy)` returns forward, back, left, right, turn, attack,
  use, the order of this repo's buttons. It does not press USE; doomANE's executor does that.
- **Probe (not a result; nothing in doomANE written or changed; run from the scratch folder in doomLaya's
  venv):** 12 random pairs on MAP01, no monsters, USE pressed when pushing forward without moving. 9 arrived
  in 24 to 364 tics; 3 never left the start region (cause not looked into). Script kept at
  `ext/runs/j13/probe.py`.
- **Draft:** `docs/J13_DRAFT.md` (a draft, removed once J13 was registered). Not binding and not in `docs/PREREG.md`; it waits for J12's reading and the
  author's answers to its four open points.

## 2026-11-28: J13 probe failures looked into (the author's go-ahead; still not registered)

- **Why 3 of 12 failed in the first probe:** one player death (the probe had no god mode) and two walks pushing
  against something the navigator's grid does not hold. doomANE's executor handles the second by blocking the
  grid edge and planning again; with that rule and god mode MAP01 gives 29 of 30.
- **MAP02 and MAP03 needed more:** the probe drew starts and goals before telling the navigator which doors
  were locked, so many were unreachable. Excluding them left MAP03 with 14 % of its cells. Giving all keys
  raised that to 35 % but only 17 of 30 arrived (one-way drops, switches).
- **Rule that works:** start anywhere walkable, goal anywhere the navigator can reach from that start, all keys
  given. 27, 30 and 29 of 30 arrive on MAP01, MAP02 and MAP03. MAP03 is then covered as several separate areas.
- **Draft updated** (`docs/J13_DRAFT.md`) with these rules. They were chosen by looking at arrival counts of the
  teacher, not at any model. No frames were recorded.

## 2026-11-30: J12 training paused for two days and now slow — the cap is in sight

- **Pause (the author needed the machine):** the queue was paused at 04:25 on the 28th, in epoch 28, and resumed
  at 07:00 on the 30th. The process was frozen, not restarted; no step was lost.
- **Pace since:** epochs 29 and 30 took 5.8 and 5.5 hours against 1.4 to 1.7 before the pause. Other projects'
  jobs are using the machine (not looked into further; not this repo's to stop).
- **The cap:** 5 days of training. I count time the process was running, not the pause: 39.8 hours before it
  and 12.2 since, 52 hours at 19:15 on the 30th. Twelve epochs remain. At the old pace that is 18 more hours;
  at today's it is about 68, which lands on the cap (120 hours).
- **Not changed yet.** As registered, the epochs are cut before the cap is passed, and that is logged first.
  The point of decision is when the remaining epochs at the pace of the day no longer fit in the hours left.

## 2026-12-02: J12 read — three misses; the learned cost does not help on Doom

- **Training:** ended 10:54 on 2 December, exit 0, 42 epochs. Running time about 92 hours (39.8 before the
  pause, 51.9 after), inside the 120-hour cap as counted on 30 November. No restart.
- **Planner, 60 pairs:** `td_jepa` 0.117, `mse` 0.117, part C's LeWM 0.083, arm A 0.300. `td_jepa` minus part
  C +0.033 (−0.067 to +0.133): "helps on Doom" **missed**. Minus arm A −0.183 (−0.317 to −0.067): "beats the
  first planner" **missed**. A plan took 225 s at the median on the loaded machine.
- **Engine arm, 160 pairs:** `td_jepa` 0.338, `mse` 0.425, DINOv2 (J11 low) 0.406, pose 0.881. `td_jepa` minus
  DINOv2 −0.069 (−0.150 to +0.013): "lifts the ceiling" **missed**.
- **No-line readings:** `td_jepa` minus `mse` on the engine arm −0.087 (−0.163 to −0.013), so the head is worse
  than the distance it replaces; on MAP04/06 0.150 against 0.325. `mse` minus DINOv2 +0.019 (−0.062 to +0.100).
- **After the fact, not registered:** the split by start distance. From 256 units the three picture costs
  score 0.183, 0.200 and 0.217.
- Written up in `docs/WRITEUP.md` and the README.

## 2026-12-03: J13 built and registered (the author's go-ahead of 28 November)

- **Environment:** `shapely` 2.1.2 added to `ext/venv`; doomLaya's `doomlib` imports there from doomANE's
  folder, with this repo's ViZDoom 1.3.2.
- **Recorder (`jepa/j13_record.py`), smoke runs into a scratch folder, all deleted:**
  - First version (USE every 12 tics while stalled, block the edge after 36): the walker stood pushing for 11 %,
    27 % and 48 % of the kept frames on MAP01, MAP02 and MAP03. Every cluster of stalled tics was at a door.
  - Cause, mine: a second USE on a door that is opening shuts it, and the edge was blocked before a door could
    finish opening. New rule: USE after 6 stalled tics, not again for 70; block after 140. Stalled share 11 %,
    6 % and 18 %.
  - Added: an episode with more than 210 stalled tics is dropped. Stalled share 7 %, 7 % and 16 %; 18 of 111,
    1 of 95 and 25 of 136 episodes dropped; median walk 131, 131 and 69 tics. What is left is mostly waiting for
    doors to open.
- **Code for the runs:** `jepa/j12.py` takes the stage from `J12_STAGE` (file names and two more comparisons
  for J13); `jepa/j10c.py` reads the action normaliser from `J10C_DATA`. J12's two summaries were rebuilt with
  the changed code and came out byte-identical.
- **Registered** in `docs/PREREG.md` (J13); `docs/J13_DRAFT.md` removed. The rules differ from the draft in the
  door rule and the stalled-episode drop, both from the smoke runs above.
- **Also in today:** J10 part D's first two engine tests finished (`results/j10_oracle_doom_lewm*.json`); read
  with the third.

## 2026-12-03: J13 recorded; J10 part D read for three encoders

- **J13 recording** (`jepa/j13_record.py`, 04:38 to 05:32 with the data files): 170,000, 165,000 and 165,000
  frames on MAP01, MAP02 and MAP03. Episodes kept 924, 1,031 and 1,194; dropped 133, 23 and 152; median walk
  161, 145 and 72 tics; stalled share 6.4 %, 8.4 % and 15.6 %. `doom13_train.h5` holds 856,406 frames in 3,424
  episodes. Training (pueue 1444) started 05:32.
- **J10 part D, engine arm with each trained encoder's latent distance as the cost** (`results/j10_oracle.json`):

  | Cost | MAP01–03 (120) | MAP04/06 (40) |
  |---|---|---|
  | DINOv2 latent (J3) | 0.400 | 0.250 |
  | `doom_lewm` | 0.425 | 0.300 |
  | `doom_hjepa_l2`, level 1 | 0.358 | 0.250 |
  | `doom_lewm_idm` | 0.283 | 0.200 |
  | pose | 0.892 | 0.850 |

  Minus DINOv2 on MAP01–03: `doom_lewm` +0.025 (−0.067 to +0.117), `doom_hjepa_l2` −0.042 (−0.125 to +0.042),
  `doom_lewm_idm` −0.117 (−0.208 to −0.025). **Line ("could support a better planner"): missed by all three.**
  The inverse-dynamics encoder is worse than DINOv2 as a cost.
- **Still owed in part D:** part C's encoder. Queued as pueue 1446 after the J13 runs: `jepa.j12 oracle` with
  `J12_STAGE=j10d`, the le-wm repo and plain squared distance, the same code path as J12's `mse` arm. One smoke
  episode ran in 65 s and was deleted.
- **Part E drafted:** `docs/j10/NOTE_DRAFT.md` (taken out of the repository on 2026-12-06, until it is sent), a note to the H-JEPA and LeWM authors. Not posted; for the
  author to edit and send. Lines waiting on parts B and A2 are marked pending.

## 2026-12-05: a reader's four suggestions; the cost-along-a-path diagnostic

The author passed on four suggestions from a read of the README.

- **Finish only what the note needs; limits at the top of the note:** the queue holds only J13 and J10's
  remaining parts, so nothing was dropped. `docs/j10/NOTE_DRAFT.md` now opens with the three limits (one run
  each, 96 × 128 against 224, untuned or cut-down settings).
- **One diagnostic:** registered in `docs/PREREG.md` before it was computed, then run (`jepa/costpath.py`, CPU,
  300 walks). Median relative cost 0.995 at 512 units or more, 0.920 at 256–320, 0.835 at 128–192, 0.715 at
  64–128 and 0.365 inside 64. Last at 0.9 of its start at a median of 174 units. Median within-walk Spearman
  0.29. My expectation (within 10 % until about 128 units) was close; the slow fall starts a little earlier.
  Written into `docs/WRITEUP.md` and the README with the figure. `matplotlib` added to `ext/venv`.
- **Replay ceiling (0.75):** not taken up. The replay arm warps to a recorded mid-episode pose in a
  no-monsters game and plays the recorded buttons; it is inexact because the game is not in the recorded state.
  Replaying each source episode from its own start with its seed would be exact, and would then score 1.00 by
  construction, which says nothing about a planner. The README's wording of the row was made plainer. Not
  checked: which part of the state (speed, doors, monsters) accounts for the misses.
- **Publish:** the author's decision; the repository is still private.

## 2026-12-05: a clip for the README (illustration, not a reading)

- **What:** `jepa/demo.py` reruns six of J3's test episodes of arm A on MAP01–03 with the frames kept, and draws
  them side by side with the goal picture and a map (`docs/media/planner.gif`, 7.3 MB, and `planner.mp4`).
- **How the six were picked:** two a map; a success and a failure starting 64 to 256 units away, a success and
  a failure from 256 to 512, two failures beyond 512. Each slot takes the first test pair with that recorded
  outcome. Chosen to show about 1 in 3, so the clip is not evidence of the rate.
- **Reruns do not always repeat:** in a first cut (all MAP01) one recorded success failed on the rerun, and in
  the final cut the first MAP03 candidate did too, so the next was used. 6 of 7 reruns matched the recorded
  outcome in the final cut. The planner runs on the GPU, which was shared with J13's training.

## 2026-12-05: documents tidied for release (wording only, after all results to date)

At the author's request, before the repository is made public. No number, pass line, reading or "seen before
writing" statement was changed; `git diff` of this commit shows every edit.

- **Registrations:** each entry's status line said it was drafted by Claude and not yet confirmed by the author.
  That is now said once, in a note at the top of `docs/PREREG.md`, which also records that the author adopted
  the entries as written on this date (that sentence was replaced on 2026-12-06 and 2026-12-07; see below). "Claude's" became "the assistant's" throughout.
- **Quoted chat messages** from the author in the registrations and this notebook were replaced by plain
  statements of the decision ("the author agreed", "the author's go-ahead").
- **Kept as they were:** every record of a mistake, a failed run or a changed plan.
- **README:** the section "Does JEPA have a future?" is retitled "What this says about JEPA, and what it does
  not" and now opens with the size of the evidence behind it.
- **Not done:** the commit history still carries a Claude co-author line on each commit. Removing it would mean
  rewriting and force-pushing all history.

## 2026-12-06: J13 read — all four lines missed

- **Training:** ended 2026-12-05 18:13, exit 0, 61 hours of running time (cap: 5 days). It ran beside the
  author's other GPU jobs at 1.2 to 4 iterations a second.
- **Runs:** J12's two, started as registered with nothing changed, ended 2026-12-06 08:31. Planner configs in
  the result files match J12's except for the checkpoint.
- **Planner (60 pairs):** learned cost 0.000, plain distance 0.033; J12 scored 0.117 on both. Learned cost
  minus J12's −0.117 (−0.200 to −0.050); minus arm A −0.300 (−0.417 to −0.183). Both lines missed.
- **Engine arm (160 pairs):** learned cost 0.331, plain distance 0.481; J12 0.338 and 0.425; DINOv2 0.406.
  Learned cost minus DINOv2 −0.075 (−0.163 to +0.006); minus J12's −0.006 (−0.087 to +0.075). Both lines missed.
- **Seen and not claimed:** plain distance on J13's encoder is the highest picture cost so far in the engine
  arm (0.481; 0.317 from 256 units or more against about 0.2 for the others). No line was set on it, both
  intervals against DINOv2 and J12 reach zero, one seed.
- **Not investigated:** why the planner fell to zero while the engine arm held. No follow-up run was made.
- **Stop rule now applies:** J12 and J13 have both missed; no further cost or data variant without the
  author's decision.
- **Queue:** part C's encoder test (pueue 1446) started when J13's runs ended; J10 parts B and A2 follow.

## 2026-12-06: author's decisions after J13

- **Queue:** J10 part B (second seed) stays; A2 (four-room training, pueue 1291) is stashed, not deleted.
- **Publishing:** not before the kept jobs are done.
- **Draft note (part E):** `docs/j10/NOTE_DRAFT.md` is taken out of the repository and git-ignored until it is
  sent. It stays on disk, and in the commits before this one.
- **README:** "Reproducing it" now says what cannot be rerun without the two projects that are not public.
- **Co-author lines** on commits stay.
- **Who wrote what:** the author chose the plainer sentence for the top of `docs/PREREG.md` ("did not review
  each entry line by line") in place of "adopted the entries as written".
- **J14:** the author decided to check the one unregistered observation from J13 (plain distance on its
  encoder, 0.481 in the engine arm) on the 340 unused test pairs. Registered before any episode.
- **Authorship wording, again:** the author asked that it say plainly that most of the experiments were done by
  Claude on long tasks, trying research papers, with the author steering. `docs/PREREG.md`, this notebook's
  header and the README now say so.
- **Authorship wording, tightened:** it now also says that Claude proposed most of the next steps, that the
  author set the rules and approved, redirected or stopped them, and, in the author's words, that after weak
  first results this was a back-burner project kept going to see where it went.

## 2026-12-06: J10 part D, fourth encoder (part C's LeWM) read

- **Result** (`results/j10_oracle_lewm_c.json`, `results/j10_oracle.json` rerun): as the engine arm's cost,
  0.367 on MAP01–03 (120 pairs) against DINOv2's 0.400: −0.033 (−0.125 to +0.058). On MAP04/06 (40 pairs)
  0.175 against 0.250: −0.075 (−0.200 to +0.050). Line missed, as for the other three encoders.
- **How it ran:** through `jepa.j12 oracle --cost mse` with `J12_STAGE=j10d`, because the checkpoint is le-wm's
  format; the merged file was copied to the part D name.
- **J14** started when this ended (pueue 1516).

## 2026-12-07: J14 interrupted by a system restart and resumed

- **What happened:** the Mac had system problems and was rebooted. J14 (pueue 1516) stopped at about 19:42 on
  2026-12-06 with 198 of 340 episodes of its first arm (J13's encoder) saved; the other two arms had not started.
- **Resumed** 2026-12-07 06:21 as pueue 1524, the same script. Saved episodes are kept and the rest run; each
  episode's search is seeded by its pair, so the order and the restart do not enter the result. No episode
  was rerun and none was looked at for a reading in between.
- **Queue:** part B still queued behind it, A2 still stashed.

## 2026-12-07: J14 read — both lines missed, thread closed

- **Ran:** J13's encoder arm ended 06:53, DINOv2 10:50, J12's encoder 12:11; 340 episodes each.
- **Result:** 0.379 / 0.403 / 0.376 (J13's encoder / J12's / DINOv2). J13 minus DINOv2 +0.003 (−0.050 to
  +0.056); J13 minus J12 −0.024 (−0.071 to +0.026). Both lines missed. No split shows a difference.
- **Pooled 500 pairs (no line):** 0.412 / 0.410 / 0.386.
- **As registered:** the thread closes; no second seed of J13 is proposed. J13's stop rule stands.
- **Queue:** J10 part B started (pueue 1287) when J14 ended.

## 2026-12-08: J10 part B read; J10 written up; the queue is empty

- **Training:** `doom_hjepa_l2` seed 43 ended 04:11, exit 0, 7 epochs. `doom_lewm` seed 43 had been trained
  earlier.
- **Runs (60 development pairs, J9's settings; checked equal to seed 42's in the result files):** run 1
  0.050 (seed 42: 0.083), run 3 0.067 (0.067), run 4 0.067 (0.050). Each minus arm A: −0.23 to −0.25 with
  the interval under zero. No line was set.
- **Summary file:** `results/j10_b.json` was computed with a short script in the session (paired bootstrap,
  10,000 draws, seed 0, as elsewhere), not by a module in `jepa/`.
- **Write-up:** `docs/WRITEUP.md` now has a J10 section (parts A1, B, C, D; A2 not run; E not sent).
- **State:** no doomJepa job is running or queued. A2 (pueue 1291) remains stashed.

## 2026-12-08: review of the documents before release (wording and housekeeping, after all results)

Two independent read-throughs, one checking every quoted number against `results/` and one reading every
tracked document. No result, pass line or reading was changed.

- **Numbers:** every rate, difference, interval and pair count in the README and write-up matched its file.
- **Brought up to date with J10 to J14:** the write-up's title, summary, "What the project shows" and "Limits";
  the README's statement that a steps-to-goal cost was "not tried"; "one seed of each network"; "none of the
  published results was reproduced"; the order of the stage table. "Six and a half times the pixels" (J11)
  corrected to six and a quarter. The cost-along-a-path sentence no longer says the cost falls by 60 % "inside
  the last 128 units": it is 0.835 at 128 to 192 units and 0.365 only inside the success radius.
- **Wording:** two remaining quoted messages from the author replaced by plain statements; "I" in the
  cost-along-a-path registration and its write-up changed to "the assistant"; a home-directory path to
  doomLaya replaced by "a local checkout", and `jepa/j13_record.py` now reads the path from `DOOMLAYA` (same
  default).
- **Added:** `jepa.j10 seeds`, which regenerates `results/j10_b.json` (checked identical to the file made in
  the session); the licence notices of Freedoom, le-wm and Temporal-Distance-JEPA beside the files that need
  them; the missing packages in `requirements.txt`; an authorship line on `docs/PROPOSAL.md`.
- **History:** the draft note to the H-JEPA and LeWM authors was removed from every commit that held it, which
  rewrote the commits from 2026-12-03 onward (new hashes, same dates and content otherwise). Everything else
  in the history is as it was, including earlier wordings of these documents. A bundle of the repository
  before the rewrite is kept on Scratch.
- **Left as they are:** the records of mistakes and corrections; the dated "private" and "not yet published"
  lines above, which were true when written; branch names that no longer exist.

## 2026-12-10: J15 registered and queued (does more time help?)

- **Decision:** the author asked whether 10 seconds was enough to find the goal and chose to test it.
- **Registered** in `docs/PREREG.md` before any episode: arms A, D and random at 1,050 tics on 120 test pairs
  of MAP01–03, read at tics 350, 700 and 1,050 of the same episodes.
- **Smoke test (not a reading):** one episode of each arm ran end to end, 35 to 47 seconds for the two
  planners; its output was deleted.
- **Queued** at the end of the `gpu` pueue group, behind the author's other jobs.

## 2026-12-10: an outside review, a correction, and the shift-tolerant cost checked offline

- **Review:** the author pasted in a review of the repository and then the reviewer's reply to my checks. Its
  code-level points were checked against the files; most were accurate.
- **A correction to my reply:** I said the predictor barely uses the action. Those numbers (0.72 to 0.78
  against 0.80 to 0.92 shuffled) are the 16-tic top predictor's (`top1`, J5). The 4-tic predictor's error
  rises 1.73 times with shuffled actions (`results/j1_pred2.json`). The sentence in `docs/WRITEUP.md` now
  names `top1`.
- **Shift-tolerant cost, registered before it was computed, then run (`results/shiftcost.json`, 40 seconds,
  CPU):** 1,548 goals kept, 252 dropped for having no candidate inside the success test.
  - **Choosing half (774 goals):** pick success 0.607 plain; 0.774, 0.748, 0.685, 0.623, 0.607 for λ of 0,
    0.02, 0.05, 0.1, 0.2. Chosen: λ = 0, the pure shift.
  - **Reading half (774 goals):** 0.774 against 0.535 plain, a difference of +0.239 (0.205 to 0.273). **The
    line is passed: "worth an engine-arm run".** Median rank correlation with pose distance 0.543 against
    0.472. Within 64 units, cost relative to unrelated frames at a heading error of 0 to 15 degrees: 0.644
    against 0.841.
  - **My prediction was wrong:** I expected under 0.03 either way.
  - **The reviewer's graded form did worse than the pure shift here:** every λ above zero lowered pick success.
- **Checks made after seeing the result (not registered):**
  - On single cases the shift does what was claimed: a 6-degree turn is matched best one column over (0.41
    against 0.64), a 36-degree turn three columns over (0.97 against 1.30).
  - Over all candidates the chosen shift does not follow the signed heading error (correlation −0.04 within
    60 degrees; −0.02 for candidates within 16 units), and the two largest shifts are chosen about twice as
    often as any other. So the gain is real on this measure, but I have not shown that it comes from undoing
    turns.
  - Controls on the reading half: shifts of at most one column 0.575; the four centre columns with no shift
    0.523; row shifts of up to two 0.537. The gain needs the wide column shifts and is not from comparing
    fewer cells.
- **Not done:** no engine-arm run is registered or queued. That is the author's decision; J15 is still queued.

## 2026-12-10: J16 registered and queued (the shift-tolerant cost in the engine arm)

- **Decision:** the author said to queue the engine-arm run that the offline check justified.
- **Registered** in `docs/PREREG.md` before any episode: J11's arm "low" with the pure column shift of up to
  three as the cost, on J11's 160 pairs, against J11's stored 0.406.
- **Smoke test (not a reading):** the cost is zero for a grid against a copy of itself moved two columns; one
  episode cut to 24 tics ran end to end in 21 seconds; its output was deleted.
- **Queued** in the `cpu` pueue group, not `gpu`: the engine arm uses no GPU (six single-thread processes), so
  it does not need to wait behind J15 or hold up GPU jobs. About six hours, going by J11.

## 2026-12-11: J16 read (the shift-tolerant cost in the engine arm)

- **Ran** 2026-12-10 21:35 to 2026-12-11 00:20 in the `cpu` group, six shards, no interruption; 160 episodes.
- **Result (`results/j16.json`):** 0.431 against 0.406 for the plain cost, +0.025 (−0.025 to 0.075). **The
  line is missed.** MAP01–03 0.442 against 0.442; MAP04/06 0.400 against 0.300, +0.100 (0.000 to 0.225), on
  40 pairs; under 256 units 0.56 against 0.52; 256 or more 0.217 against 0.217. Ever within range 0.450
  against 0.438. Ending within 64 units but over 30 degrees off: 0.025 against 0.037.
- **By the stop rule** the cost is dropped; no run on the learned predictor is registered.
- **Reading:** the offline measure overstated the gain about tenfold. Its candidates are recorded frames near
  in time; the planner's candidates are end states of its own searches. The second is what matters.
- **Written up** in `docs/WRITEUP.md` and `README.md`. J15 is still queued in the `gpu` group.

## 2026-12-11: J15 moved and read (does more time help?)

- **Moved:** J15 had waited a day in the `gpu` group behind the author's other jobs. With the author's
  agreement it ran in the `cpu` group instead (03:35 to 05:48), still on the GPU planner as registered. The
  old queue entry was turned into a placeholder that waits for it, because another of the author's jobs
  depends on that entry.
- **Result (`results/j15.json`), 120 pairs, success at tics 350 / 700 / 1,050:** arm A 0.300 / 0.267 / 0.283;
  arm D 0.442 / 0.517 / 0.550; random 0.033 / 0.000 / 0.008. Ever within range: A 0.433 / 0.475 / 0.483; D
  0.667 / 0.742 / 0.742; random 0.233 / 0.308 / 0.375.
- **Lines:** A's success gain −0.017 (−0.083 to 0.050), **missed**. A's ever-within gain minus random's
  −0.092 (−0.167 to −0.017), **missed, and below zero**. D's success gain +0.108 (0.050 to 0.175), **passed**.
- **No line:** D minus A at tic 1,050 +0.267 (0.158 to 0.375); D's gain minus A's +0.125 (0.033 to 0.217).
  Repeat check at tic 350: same outcome as the stored runs on 0.875 (A), 0.925 (D) and 1.000 (random) of pairs.
- **Predictions:** right that A stays flat and D gains; wrong that ever-within rises equally for A and random
  (random rose more) and that D's gain would be mostly on far goals (0.111 near, 0.104 far).
- **Written up** in `docs/WRITEUP.md` and `README.md`. No job is running or queued for this project.

## 2026-12-11: J17 registered and queued (a stopping rule for the first planner)

- **Decision:** the author chose the stopping-rule test from three options.
- **Found before writing it:** a stopping rule was already tested on the map memory (J4's third design, arm E)
  and did not help. J17 applies the same rule and thresholds to arm A, where it has not been tried.
- **Registered** in `docs/PREREG.md` before any episode. **Smoke test (not a reading):** two episodes ran end to
  end, 12 seconds each; output deleted.
- **Queued** at the end of the `gpu` pueue group.

## 2026-12-11: a defect in the stored latents (found while building J19)

- **How it was found:** J19 (a goal-conditioned proposer, not yet registered) needs DINOv2 latents of the
  navigator walks. Before training I compared my batched GPU encoding of eight frames with the Core ML encoder
  the agent uses. They differed by 78 % (mean absolute difference over mean absolute value).
- **The cause:** `VitEncoder.forward` in `jepa/model.py` pools the 16 × 12 tokens 2 × 2 with `avg_pool2d` on a
  transposed view. With torch 2.7 on MPS this returns wrong tokens whenever the batch holds more than one
  frame. Measured on the same 16 frames: unpooled tokens on MPS match the CPU to 0.001 %; pooled, one frame at
  a time, they match; pooled in a batch they differ by 78 %; with `.contiguous()` before the reshape they
  match to 0.001 %. The CPU, a single frame on MPS, and Core ML agree with each other (0.4 %).
- **The stored latents have it.** `ext/runs/latents/dinov2s14_p2` (made 2026-11-11 by `jepa/encode.py`, batches
  of 256 on MPS) differs from a correct encoding of the same frames by 40 to 98 %, in a way that depends on
  the frame's place in its batch: tokens are moved along the grid and mixed with the neighbouring frames'.
- **What it did to the predictor (`pred2`), 150 held-out windows of MAP01_random, error against copy-last:**

  | Latents | Step 1 | Step 2 | Step 3 | Step 4 |
  |---|---|---|---|---|
  | Stored (what it was trained and gated on) | 0.37 | 0.35 | 0.38 | 0.46 |
  | Correctly encoded (what the agent sees) | 1.21 | 1.12 | 0.87 | 0.58 |

  On correct latents it is worse than copying the last frame for the first two steps. The planner's cost reads
  only the fourth step, which is probably why arm A still worked at all.
- **In doubt, by which code read the stored latents or batch-encoded on MPS (not yet re-verified one by one):**
  the predictors `pred1`, `pred2`, `top1`, `top2` and so the learned planner's scores (arms A, B, D, E; J3,
  J4, J5, J7, J15); the cost head B (trained on stored latents, used as the cost in arms B, D and E); the
  stage-1 and J1 probes and gates; J6's probe; J5's engine arm (`jepa/j5.py` encodes its rollouts in batches
  of 256 on MPS); `jepa/j8_embed.py`; the offline part of the shift-cost check (which may be why the chosen
  shift did not follow the heading there).
- **Not affected:** engine arms that encode through Core ML or on the CPU (J3's two oracle arms, J11, J14's
  DINOv2 arm, J16), so the 0.4 ceiling of a picture cost and 0.88 for pose; the memory's pictures and the
  arrival comparator (Core ML); the cost along a path (CPU); everything trained from pixels by the published
  code (J9, J10, J12, J13 and their engine arms).
- **Done now:** `.contiguous()` added to `jepa/model.py`; a notice at the top of the README's status; J17 and
  J18, which run on the affected predictor and head, stashed in the queue (not removed). `jepa/j19.py` is
  committed unregistered and unrun. Nothing re-encoded or retrained yet; that is the author's decision.
- **What a repair would take:** re-encode 1.36 million frames (about an hour on the GPU), retrain `pred2`
  and head B, then repeat arm A, B and D on the test pairs. J5 and J7 would be separate reruns.

## 2026-12-11: the rebuild after the latent defect (R1) set up and queued; J19 registered

- **Decision (the author):** repair the main line, repeat J5 and J7 as well, and allow publication with the
  defect notice as long as a correction notice follows when the rebuild is read.
- **Checked before queueing, which narrows the scope written above:**
  - *J8's embedder (`jepa/j8_embed.py`) is clean.* LeWM's encoder in a batch of 512 on MPS against the CPU:
    relative squared error 4e-13; the stored file against the CPU: 4e-8. J8 stands.
  - *The V-JEPA 2.1 side of J5's encoder check is clean* (batch of 32 on MPS against the CPU: 7e-5). Its DINOv2
    row read the stored latents and is repeated.
  - *The fault does not show on random tensors.* The same pooling line on a random batch gives identical
    output on MPS and the CPU. It appears only inside the encoder, after the transformer blocks. So "the
    non-contiguous reshape" is where `.contiguous()` cures it, not a full account of the cause, and reading
    code cannot clear another encoder: each was measured against the CPU.
  - *The latent statistics barely moved.* The mean and standard deviation in the old `pred2` checkpoint
    (384 channels, from scrambled latents) against 4,200 correctly encoded frames: mean within 0.04 standard
    deviations, scale 0.91 to 1.00. The rebuilt predictors keep the old numbers (`jepa/train.py --stats-from`)
    so the stored memory pictures, the arrival comparator and the engine arms already reported stay on the
    same scale.
- **Guard added:** `jepa/encode.py` (and J19's encoding) now compares 64 rows of each file with single-frame
  CPU encoding and refuses to keep a file over 1e-4. On a fresh batch-256 encoding it reads 4.5e-8; on the old
  stored file 1.49.
- **Old artifacts kept, renamed:** `ext/runs/latents/dinov2s14_p2_scrambled_20261111`; `ext/runs/pred2_scrambled`,
  `top1_scrambled`, `top2_scrambled`; `predicted_scrambled.npy` in J4's branch sets; 50 result files moved to
  `results/scrambled/`. The new `ext/runs/pred2` starts with copies of the Core ML encoder and the arrival
  head, which were not affected. `pred1` and the exploration runs are left as they were and are not rebuilt.
- **Registered:** R1 (the rebuild) and J19 (the proposer with an inverse model) in `docs/PREREG.md`.
- **Change to J17 and J18 after their registration, before any episode:** both now compare against the rebuilt
  arms A and D, not the stored 0.33 and 0.42. Their entries are otherwise unchanged.
- **Queue (pueue group `gpu`, at the end, each after the one before):** 1610 encoding and stage 1; 1611
  `pred2`, its gate, J1, J2, head B, J4's head C; 1612 the two tests, line of sight, shift cost, J5's head test
  and encoder row; 1613 J5 with `top1`; 1614 J6 and J7 with `top2`; 1615 J15; 1616 J17; 1617 J18; 1618 J19.
  Scripts and logs in `ext/runs/r1/`. From the old logs this is about 45 to 55 hours of this project's time on
  the GPU, after the other projects' jobs ahead of it.
- **Mistake while queueing:** the first four entries were added without their dependencies (a shell quoting
  error). They were removed within a minute, before any could start, and added again.

## 2026-12-13: speed-ups proposed by an outside reader, before any R1 job started

Five changes were proposed to shorten the queued rebuild. R1 promises that one thing changes (the encoding), so
only changes that give identical numbers were taken, and each was checked. Nothing of R1 had started.

- **Taken:**
  - *`jepa/j4.py encode` keeps the stored `latents.npy` of J4's branch sets* and only rolls the predictor
    again. Those latents were made one frame at a time through Core ML (checked: within 3e-5 of single-frame
    CPU encoding). Run with the old model on one set, the new path reproduces the old predictions exactly and
    leaves the latent file untouched. Saves about 25 minutes. My first edit had the condition inverted; the
    check caught it.
  - *`jepa/j18.py` converts the pictures to float32 once per graph,* not once per block. The MAP01 graph is
    identical edge for edge (223,669 entries); a build takes 7 s against 10 s.
  - *`jepa/j19.py encode` skips a map whose checked file exists,* so a restart does not encode it again.
- **Not taken, with the measured reason:**
  - *Reuse of context-frame encodings and one `env.frame()` a chunk:* identical in principle, but the encoder
    takes 1.6 ms a frame against 162 ms for a plan, so it saves about 2 % and touches the episode loop of
    every arm.
  - *A rewritten nearest-picture distance (norms and a matrix product):* the lookup is about 36 ms of arm D's
    204 ms a replan, so it could save up to 15 % of the memory arms, but the numbers differ in rounding and a
    different nearest picture changes an episode. Not during a correction.
  - *No search while the agent holds or is stopped:* arm D holds on about 10 of 44 replans, so it would save
    time, but it changes the random stream after a release, so old and new would differ by more than the
    encoding.
  - *Prefetch threads for the small trainings:* the heads and probes take minutes; only J19's training
    (about two hours) would gain, and it was left as registered.
- **Where the time is:** about half of the rebuild is the three predictor trainings (5, 7 and 11 hours), which
  none of the proposals touch, and most of the wait is the other projects' jobs ahead in the queue.

## 2026-12-14: process rules proposed by an outside reader; eight taken

A reader proposed rules against three weaknesses: many stages inside one bounded framing, silent numerical
defects, and slips in porting, quoting and refactoring. No code was changed, so the queued R1 jobs (none
started) run what was registered.

- **Taken, as "Checks before a run" in the working instructions (a local file, not tracked):** each stage names the gap it attacks and its upper bound; a
  cheap measurement on existing data before a training run of more than 4 hours; cached features checked on
  real frames before the file is renamed (already in `jepa/encode.py` and `jepa/j19.py`); an assertion that
  planning feeds the model what training did; 20 steps on one fixed batch; an interface table and an action
  round trip for ported code; numbers read from their files; identical output before a refactor is committed.
- **Left to the author:** a budget for a whole framing (the proposal was three attempts to lift an oracle's
  ceiling by 0.10, then change the task or the objective) and a review by a fresh context every three stages.
  Both decide the direction of the research, not how a run is checked, and the proposed numbers have no
  measurement behind them.
- **Not checked:** the reader's figures (150 GPU hours for J12 and J13; a one-frame context mismatch in J9 and
  J10c) were not verified. The notebook records a context of three frames for the LeWM planner and I found no
  entry on a mismatch. The rules above do not depend on either.
- **Applies from the next registered stage.** R1, J17, J18 and J19 were registered before these rules.


## 2026-12-15: R1 started; the predictor training was killed from outside near the end and is queued again

- **Encoding (task 1610) ran 02:54 to 03:27 and passed.** All eight files: worst relative squared error of 64
  rows against single-frame CPU encoding between 4.45e-8 and 4.54e-8 (the line is 1e-4).
- **Predictor training (task 1611) was killed at 08:11:41,** 285 minutes in, after the step-18,000 checkpoint of
  20,000. pueue records "killed by system or user"; it was not killed by this project's scripts or by me, and I
  do not know by whom. The seven jobs after it stopped as dependency failures.
- **The registered gate was not read,** because training did not finish. For the record only, the training log
  at step 18,000 had the model at 0.420, 0.488, 0.534 and 0.572 against copy-last 0.722, 0.963, 1.115 and
  1.207 on its own sample of 3,000 windows. Nothing is concluded from it.
- **No resume:** the checkpoint holds no optimiser state, and R1 registers a 20,000-step run, so the training
  starts again from step 0 with the same command and seed. The partial run is kept in
  `ext/runs/pred2/killed_20261215`.
- **Queued again** at the end of the `gpu` group, each after the one before: 1665 predictor, 1666 test arms,
  1667 J5, 1668 J7, 1669 J15, 1670 J17, 1671 J18, 1672 J19. Scripts unchanged.

## 2026-12-15: why the predictor training was killed

- **Cause found:** a session of another project on this Mac ran `pkill -9 -f "vizdoom.*-iwad" -P 1` at the end
  of a smoke test that finished at 08:11:41, the second task 1611 died. macOS `pkill` stops reading options at
  the first pattern, so `-P` and `1` were taken as two more patterns, and every process of this user with a
  `1` anywhere in its command line was sent SIGKILL. The job's script path contains `r1`.
- **Checked without killing anything:** `pgrep` with the same arguments matches 72 processes now, and 0 with
  the options before the pattern. The system log has no memory-pressure kill at that time.
- **So:** not a fault of R1, of the training or of the machine. The entry above ("I do not know by whom") is
  answered. The rerun (1665 to 1672) stands as queued; the priority of 20 on the first set had been given by
  the author through another session, and the new set is left at 0 on the author's word.

## 2026-12-16: R1's predictor gate passed; the rebuild continues

- **Training (task 1665) ran 23:21 to 07:11,** 469 minutes for 20,000 steps against 300 minutes on 2026-11-11.
  Same command and seed; I have not looked into why it was slower.
- **The registered gate, on the 3,000 part-a windows:** `pred2`'s error is 0.582, 0.507, 0.478 and 0.473 of
  copy-last at steps one to four, so below copy-last at all four. **Passed**; the chain goes on to J2, J1's
  probe, head B and J4's head.
- **Against my prediction (0.5 to 0.8 at step four):** 0.473, just outside on the good side.
- **Actions matter:** with shuffled actions the error is 1.38 to 1.55 times the model's.
- **Beside the old run, from the two training logs' own samples:** the model's error is 0.420, 0.488, 0.533 and
  0.571 now against 0.445, 0.508, 0.554 and 0.592 on the scrambled latents, so a little lower. Copy-last is
  0.72 to 1.21 now against 1.26 to 1.51 then: the scrambling had made neighbouring frames look further apart,
  so the old ratios flattered the model and are not comparable with the new ones.

## 2026-12-16: R1's second job read — every gate reads as it did; the numbers barely move

Task 1665 ended at 11:49. Old numbers are from `results/scrambled/`, new from `results/`.

| Gate | Old | New | Reading |
|---|---|---|---|
| J1 probe on predictions, MAP01–03: 8 tics, ratio to copy-last | 0.573 | 0.535 | pass, as before |
| J1, MAP01–03: 16 tics, ratio to copy-last / to physics | 0.575 / 0.879 | 0.633 / 0.968 | (inside the pass) |
| J1, MAP04/06: 8 tics, ratio to copy-last | 0.742 | 0.716 | weak, as before |
| J2 fidelity, fp16 GPU: median rank agreement with torch | 0.9999 | 0.9999 | pass, as before |
| J2 plan latency, fp16 GPU: median / p95 | 162 / 162 ms | 177 / 243 ms | line met, as before |
| Head B gate, MAP01–03: head / latent agreement | 0.838 / 0.695 | 0.834 / 0.716 | pass, as before |
| Head B gate, MAP04/06: head / latent agreement | 0.742 / 0.692 | 0.724 / 0.691 | |
| J4 gate, MAP01–03, on predictions: rank correlation A / B / C | 0.143 / 0.232 / 0.212 | 0.138 / 0.216 / 0.213 | fail, as before |
| J4 gate: C minus B (interval) | −0.020 (−0.054 to 0.013) | −0.002 (−0.035 to 0.031) | |

- **Nothing changes its reading.** Five gates, five same outcomes.
- **The latent cost itself is a little better on correct latents** (0.716 against 0.695 agreement on MAP01–03,
  and from 0.67–0.69 to 0.81 on the three replay sets' near triplets), but the trained head ends in the same
  place, and the what-if ranking on predictions is the same to within its interval.
- **The 16-tic probe is worse than before** (0.633 against 0.575 of copy-last; 0.968 against 0.879 of physics).
  I have no explanation and have not looked for one.
- **J2's latency was measured beside heavy processes** (the file lists one at 304 % and one at 244 % of a
  core), so the p95 of 243 ms is not a clean number. The line is still met on the median. It is not measured
  again here; if latency is quoted in the correction, it needs a quiet run.
- **What this suggests for the arms, written before any arm is read:** the costs rank what-if branches as they
  did, so I now expect arms A, B and D near their old values, not the gains of my registered ranges' upper
  halves. The registered predictions stand as written.

## 2026-12-16: R1's test job failed on arm B (two exports of one file); arms A and D finished and are read

- **What failed:** task 1666 started arms A, B and D together, as the script of 2026-11 did. Arms B and D both
  need the head-B rollout package, which did not exist yet under the new predictor, so both exported it to the
  same path at 11:55. Arm B then failed to load it ("Error in reading the MIL network") and wrote no results.
  In November the package already existed when the arms started. Arms A and D ran to the end (14:27).
- **Fix, a change made during R1:** `jepa/j2.py export` now exports under a file lock to a temporary name and
  renames it into place; a second process waits and reuses it. Checked: two processes exporting at once give
  one package, whose costs on a fixed input equal the package on disk exactly (maximum difference 0.0). The
  conversion itself is unchanged.
- **Is arm D's file sound?** D loaded the head model during the collision. A wrong model should fail to load,
  not give other numbers, but that is an argument, not a measurement. So the resumed job first runs D's first
  20 pairs again and stops unless all 20 equal the kept file. **Arm D's numbers below are provisional until
  that check has run.**
- **Queued again** at the end of the `gpu` group: 1688 (D's check, arm B alone, then the rest of the test
  script unchanged), 1689 J5, 1690 J7, 1691 J15, 1692 J17, 1693 J18, 1694 J19. Arm B runs alone where it ran
  beside A and D before; that changes its latency, not its episodes.
- **Arms A and D, old against new on the same 500 pairs** (paired bootstrap, 10,000 draws, seed 0):

  | Arm | Old | New | Difference (95 %) | MAP01–03: old → new | MAP04/06: old → new |
  |---|---|---|---|---|---|
  | A | 0.282 | 0.352 | +0.070 (0.032 to 0.110) | 0.330 → 0.383 | 0.210 → 0.305 |
  | D (provisional) | 0.310 | 0.350 | +0.040 (−0.004 to 0.084) | 0.420 → 0.473 | 0.145 → 0.165 |

- **Against the registered predictions:** A at 0.383 on MAP01–03 is inside 0.34–0.40; D at 0.473 is inside
  0.44–0.52. **Against what I wrote this morning after the gates** (arms near their old values): wrong for A,
  whose gain is clear of zero. The gates measured ranking on recorded branches; play gained more than they
  showed.
- **Not read yet:** the registered lines of J3 and J4 (they need arm B and the summaries), the second test, and
  everything after. Plan latency in these files (median 289 ms for A against 168 ms before) was taken with
  three arms and other work on the machine and is not a clean number.

## 2026-12-16: R1's first test complete — arm D's check passed; arm B did not move

- **Arm D's check:** 20 of 20 episodes identical to the kept file, so arm D's numbers of the entry above are no
  longer provisional.
- **Arm B, old against new on the same 500 pairs:** 0.266 → 0.270, difference +0.004 (−0.040 to 0.050). MAP01–03:
  0.330 → 0.310, −0.020 (−0.080 to 0.040). MAP04/06: 0.170 → 0.210, +0.040 (−0.025 to 0.105).
- **Against my registered prediction** (B rises more than A, to 0.36–0.45 on MAP01–03): **missed**; 0.310.
- **What has changed between the arms on MAP01–03:** A 0.383, B 0.310, D 0.473, where it was 0.330, 0.330 and
  0.420. The trained head no longer ties with the plain latent cost; it is now below it. The registered lines
  of J3 and J4 are read in full when the test job has ended, with paired intervals between arms.

## 2026-12-16: R1's test job ended — the second test and the offline readings, old against new

Task 1688 ended at 20:33; J5 (1689) started. Paired bootstrap, 10,000 draws, seed 0. This is the first reading
of the numbers; the registered lines of J3 and J4 are re-read one by one when the rebuild is complete.

**Old against new, 500 pairs each**

| Test | Arm | Old | New | Difference (95 %) |
|---|---|---|---|---|
| first | A | 0.282 | 0.352 | +0.070 (0.032 to 0.110) |
| first | B | 0.266 | 0.270 | +0.004 (−0.040 to 0.050) |
| first | D | 0.310 | 0.350 | +0.040 (−0.004 to 0.084) |
| second | A | 0.274 | 0.344 | +0.070 (0.030 to 0.110) |
| second | D | 0.330 | 0.340 | +0.010 (−0.036 to 0.058) |
| second | E | 0.330 | 0.362 | +0.032 (−0.012 to 0.078) |

**Between arms, MAP01–03 (300 pairs)**

| Test | Difference | Old | New |
|---|---|---|---|
| first | B − A | 0.000 (−0.060 to 0.063) | −0.073 (−0.133 to −0.017) |
| first | D − A | +0.090 (0.023 to 0.157) | +0.090 (0.023 to 0.157) |
| first | D − B | +0.090 (0.023 to 0.157) | +0.163 (0.097 to 0.230) |
| second | D − A | +0.150 (0.080 to 0.220) | +0.037 (−0.027 to 0.100) |
| second | E − A | +0.143 (0.073 to 0.213) | +0.077 (0.010 to 0.143) |
| second | E − D | −0.007 (−0.037 to 0.023) | +0.040 (0.003 to 0.077) |

- **Arm A gains 0.07 on both tests,** and the two intervals are clear of zero. This is the one firm effect of the
  fix so far.
- **The trained head (arm B) is now below the plain latent cost** on MAP01–03 and on MAP04/06 (−0.095, −0.165 to
  −0.030), where the two tied before. The head did not get worse; arm A got better and B did not.
- **The map memory's lead over arm A holds on the first test and not on the second.** On the second test it was
  +0.150 and is +0.037 with an interval that includes zero. The memory itself is unchanged (its pictures were
  never scrambled); arm A rose under it. On MAP04/06 arm D is below arm A on both tests, as before.
- **The arrival rule (E against D)** was no gain and is now a small one, +0.040 (0.003 to 0.077).
- **Shift-tolerant cost, offline (`results/shiftcost.json`):** the plain cost's pick success rises from 0.535 to
  0.792, and the shift-tolerant cost's gain over it falls from +0.239 (0.205 to 0.273) to +0.026 (0.012 to
  0.041). The script still prints "worth an engine-arm run", but most of the gain that prompted J16 was the
  defect. J16 itself ran on frames encoded one at a time and is not affected.
- **J5 head test:** line not met, as before (far difference −0.021 against −0.005).
- **Sight split (`results/j3_sight.json`):** arm A on clear-sight pairs 0.402 → 0.436; behind a wall 0.098 → 0.171.

## 2026-12-17: R1's J5 read — its conclusion stands; the ceilings are higher than they were

Task 1689 ended about 14:26; J7 (1690) started. 60 development pairs, as registered; no intervals at this size
in the gate files, so differences of a few episodes are not read.

| Gate | Run | Old | New | Registered reading |
|---|---|---|---|---|
| 1, engine as the model | latent cost, mean of 8 steps | 0.267 | 0.433 | |
| 1 | head B, mean of 8 steps | 0.583 | 0.683 | at least 0.60: "the horizon was a limit" (it was between the lines) |
| 1 | head B, lowest of 8 steps | 0.567 | 0.450 | |
| 1 | head B, mean of 2 steps | 0.417 | 0.483 | |
| 1 | arrival head, mean of 8 steps | 0.517 | 0.667 | |
| 1 | pose (no latents) | 0.833 | 0.833 | identical, as it must be |
| 2, `pred2` rolled 32 steps | head B, mean of 8 steps | 0.150 | 0.233 | at most 0.35: the model does not hold, as before |
| 2 | head B, mean of 2 steps | 0.317 | 0.267 | |
| 3, `top1` (16-tic step) | head B, mean of 8 steps | 0.050 | 0.050 | at most 0.30: a learned model does not keep the gain, as before |

- **J5's conclusion survives,** as I gave two-to-one before the run: with the engine as the model a long horizon
  helps (now clearly, 0.683), and neither learned model keeps it (0.233 and 0.050).
- **Why gate 1 moved although it uses no predictor:** its costs are read on frames that J5 encodes in batches
  during play, which the defect scrambled. Only the pose run is untouched, and it is identical.
- **The action check (`results/j5_action_check.json`) moved a great deal:** `pred2` ranks the true action first
  among 42 in 0.450 of states against 0.117, with a median rank of 1 against 5; `top1` 0.183 against 0.100.
  The short-step model now does tell actions apart; the 16-tic model mostly still does not.
- **`top1` training:** error 0.71 to 0.79 against copy-last 1.20 to 1.55 on its own sample at step 12,000
  (before: 0.72 to 0.78 against 1.29 to 1.86). 674 minutes against 406; again slower, cause not looked into.
- **Stale cells in the gate files:** the "arm A / arm D on the same pairs" rows (0.300 and 0.433) are the old
  development-pair runs, copied in by the script, and were not run again in R1. They are not to be quoted
  beside the new numbers; this goes in the correction.

## 2026-12-17: R1's J7 stopped partway when Homebrew's Python 3.13 was removed; J6 read; resumed

**What happened.** Task 1690 failed at 20:20:58 at its first `handoffs` summary with "no such file or
directory: ext/venv/bin/python". The environment's interpreter is a link to
`/opt/homebrew/opt/python@3.13/bin/python3.13`, and Homebrew had removed python@3.13 (3.13.16) and openssl@3 at
about 20:02–20:03, the minute the Codex cask was upgraded to 0.178.0 (Homebrew's cleanup of packages it takes
to be unused; python@3.13 had come in as a dependency). No session's transcript shows a brew command at that
time. Tasks 1691–1694 failed on their dependency.

- **Nothing was lost.** J6 had finished at 17:07 and the three handoff runs at 20:20; only the summary step
  could not start. The `top2` training the job had started (pid 7375, since 17:07) kept running on the
  interpreter it already had in memory.
- **Repair, with the author's yes:** `brew install python@3.13`, which gives 3.13.18 at the same path (and
  openssl@3; ca-certificates, sqlite and xz upgraded). The environment loads torch 2.7.0, numpy 2.2.6,
  coremltools 9.0 and vizdoom 1.3.2 as before. Installed by name, it is no longer removed as unused.
- **A change inside R1, logged as such:** the rest of the rebuild runs on Python 3.13.18, the first part ran
  on 3.13.16. The packages in the environment are the same files. I do not expect any number to move for
  this, and have not tested that.
- **Resumed** as tasks 1715–1719 (`runs/r1/e2_j7.sh`, then J15, J17, J18, J19 as before). The script waits for
  the surviving `top2` training, retrains only if it did not reach step 12,000, then runs the rest of
  `e_j7.sh` unchanged. The old `top2` took 656 minutes, so this is not expected before early morning.

**J6 (120 test pairs), old against new.** Its line is read as before: the engine run with the probe's pose cost
is 0.192 (was 0.200), at most 0.50, "the frozen features (as read by this probe) are the limit".

| | Old | New |
|---|---|---|
| Probe, median position error (map units) | 111.7 | 107.8 |
| Probe, within 64 units and 30 degrees | 0.327 | 0.336 |
| Probe cost, engine as the model | 0.200 | 0.192 |
| Probe cost, `pred2` as the model | 0.158 | 0.217 |
| Arm A on the same 120 pairs | 0.325 | 0.400 |
| Arm B on the same 120 pairs | 0.300 | 0.350 |
| Probe with `pred2` minus arm A | −0.167 (−0.267 to −0.067) | −0.183 (−0.283 to −0.083) |
| Probe with `pred2` minus arm B | −0.142 (−0.233 to −0.050) | −0.133 (−0.242 to −0.033) |
| Probe: engine minus `pred2` | +0.042 (−0.050 to 0.133) | −0.025 (−0.117 to 0.067) |

- **The probe barely changed,** which fits: a per-frame probe on scrambled latents could still learn most of
  what it learns now.
- **An open check for the full read:** the "latent cost, engine as the model" row (0.400) and the pose row
  (0.892) in `results/j6_summary.json` come from `results/j3_test_oracle_latent.json` and
  `j3_test_oracle_pose.json` of 17 November, which R1 does not repeat. The pose row cannot have been affected.
  Whether the latent row encoded its frames in batches on the GPU, and so was, I have not checked. Until it is
  checked, "probe engine minus latent engine" (−0.208, −0.317 to −0.100) is a new number against a possibly
  faulty one. Note also that arm A on these pairs now equals that row, 0.400.

**J7's handoffs so far (60 development pairs; not read until `top2` is in).** Engine top with 2 subgoal steps
0.150 → 0.300, with 4 steps 0.317 → 0.200, `top1` top 0.050 → 0.033. The arm A and arm D rows in
`results/j7_handoff.json` are the stale development-pair runs noted on 2026-12-17 above.

## 2026-12-18: R1's J7 read — all three lines as before; the J15 rerun did nothing and is queued again

Task 1715 ended 05:41. The surviving `top2` training reached step 12,000 (728 minutes against 656 before; error
0.71 to 0.78 against shuffled actions 0.81 to 0.96 on its own sample), so nothing was retrained. 60 development
pairs, as registered.

| | Run | Old | New | Registered reading |
|---|---|---|---|---|
| E1 | engine top level, hand-off 2 steps ahead | 0.150 | 0.300 | at most 0.35: "the hand-off itself loses the gain", as before |
| E1 | engine top level, hand-off 4 steps ahead | 0.317 | 0.200 | at most 0.35, as before |
| E2 | `top2`, gate 3 repeated (head B, mean of 8 steps) | 0.050 | 0.133 | under 0.30: the inverse-dynamics loss alone does not make the model plannable, as before |
| E2 | `top2`, true action ranked first of 42 | 0.067 | 0.183 | (`top1` 0.183, `pred2` 0.450) |
| E3 | `top1` as top level, 2 steps ahead | 0.050 | 0.033 | no arm H, as before |
| E3 | `top2` as top level, 2 steps ahead | 0.050 | 0.017 | no arm H, as before |

- **E1 against its ceiling:** the engine top level acting directly is now 0.683 (was 0.583), so the hand-off
  loses more than it did: 0.300 and 0.200 against 0.683.
- **E3's comparison arm is stale:** the line compares with arm A on these 60 pairs, and that row (0.300) is the
  old development-pair run, not repeated in R1. At 0.033 and 0.017 no value of arm A changes the reading, but
  the paired interval in the file is against the old arm and is not to be quoted.
- **The two step counts swapped order** (2 steps ahead 0.150 → 0.300, 4 steps 0.317 → 0.200). At 60 pairs I do
  not read that.

**J15 was not rerun.** Task 1716 took 3 seconds. `jepa/j15.py` resumes from `ext/runs/j15/<arm>.json`, and the
old files, complete at 120 episodes, were still there, so it ran no episode and copied the old numbers into
`results/`. I caught it because the new files were byte-identical to `results/scrambled/`. My fault: R1's
preparation moved the old results in `results/` and the old models, and missed this run directory.

- **Repair:** the old run files are renamed with `_scrambled`, the three copied result files removed, and J15
  queued again as task 1728 behind J19.
- **Checked for the same fault elsewhere:** no other file in `results/` is byte-identical to its copy in
  `results/scrambled/`; the run directories of J17, J18 and J19 held only their scripts before they started.
- **J17, J18 and J19 are not affected by the order:** none reads J15's files.

## 2026-12-18: J17 read — a miss; the stopping rule does not help the first planner

Task 1717 ended 06:45. 500 test pairs, 350 tics, against the rebuilt arm A (R1) on the same pairs.

| | With the rule | Arm A | Difference (95 %) |
|---|---|---|---|
| MAP01–03, 300 pairs (the line) | 0.370 | 0.383 | −0.013 (−0.043 to 0.017) |
| MAP04/06, 200 pairs | 0.305 | 0.305 | 0.000 (−0.035 to 0.035) |
| MAP01–03, start under 256 units (164) | 0.518 | 0.524 | −0.006 (−0.055 to 0.043) |
| MAP01–03, start 256 units or more (136) | 0.191 | 0.213 | −0.022 (−0.051 to 0.000) |

- **Line:** the difference on MAP01–03 is not above zero. A miss. I said +0.02 to +0.06; that was wrong.
- **Why there was little to gain:** on these pairs the rebuilt arm A arrives and then leaves in 0.073 of
  episodes on MAP01–03 (0.100 on MAP04/06). The stage was registered on J15's old figures (within range in
  0.483, ending there in 0.283, at 1,050 tics on 120 pairs), which came from the faulty models and a longer
  episode.
- **What the rule cost:** the agent ends stopped and outside the success test in 0.087 of episodes on MAP01–03
  and 0.135 on MAP04/06, and it arrives then leaves about as often as without the rule (0.077 against 0.073).
  It is stopped at 0.271 of replans.
- **Stop rule kept:** one run, no threshold search.

## 2026-12-18: J18 read — both lines missed; without pose labels the memory is worse than no memory

Task 1718 ended 08:10. Setting chosen on the 60 development pairs: percentile 25 (0.267, against 0.017 at 15 and
0.050 at 10), frozen in `results/j18_config.json` before the test. 300 MAP01–03 test pairs, 350 tics, against
the rebuilt arms A and D.

| | Picture memory | Arm D | Arm A | Minus A (95 %) | Minus D (95 %) |
|---|---|---|---|---|---|
| All 300 | 0.293 | 0.473 | 0.383 | −0.090 (−0.153 to −0.027) | −0.180 (−0.247 to −0.113) |
| Start under 256 units (164) | 0.335 | 0.488 | 0.524 | −0.189 (−0.280 to −0.104) | −0.152 (−0.244 to −0.055) |
| Start 256 units or more (136) | 0.243 | 0.456 | 0.213 | +0.029 (−0.059 to 0.118) | −0.213 (−0.301 to −0.125) |

- **Lines:** "the memory works without pose labels" is missed: it is below arm A, with the interval below
  zero. "Dropping the labels costs nothing measurable" is missed with it. I said 0.36 to 0.40 and gave the
  first line an even chance; both wrong.
- **Where it loses:** on near goals, where arm A alone scores 0.524 and the picture memory 0.335. On far goals
  it is level with arm A and far below arm D. It passes within range more often than A (0.563 against 0.457)
  and ends there less often.
- **Not the goal look-up:** the goal's place is found in 0.763 of episodes in both memory arms (the same
  look-up). The loss is in the edges and the "near the last place" test, the two things changed.
- **The development grid was steep,** 0.267 at the loosest setting and near zero at the two tighter ones,
  which says the graph falls apart when edges are few; the looser settings the stop rule excludes were not
  tried and will not be.
- **A side reading, no line:** the rebuilt arm A beats arm D on near starts (0.524 against 0.488) and loses
  badly on far ones (0.213 against 0.456). Arm D still runs cost B, now the weaker cost.
- **Stop rule kept:** three development runs, one test run.

## 2026-12-18: R1's J15 read — all three lines as before; more time still helps only the map memory

Task 1729 (moved ahead of J19 at the author's request) ran 08:10 to 09:52 and ran every episode this time
(`ext/runs/j15/A.json` and `D.json` are new files; the random arm is kept, as registered). 120 MAP01–03 test
pairs, 1,050 tics, read at tics 350 and 1,050 of the same episodes.

| Line | Old | New | Reading |
|---|---|---|---|
| Arm A, success at 1,050 minus at 350 | −0.017 (−0.083 to 0.050) | +0.017 (−0.042 to 0.075) | missed before, missed now |
| Arm A's gain in ever-within-range minus random's | −0.092 (−0.167 to −0.017) | −0.067 (−0.150 to 0.017) | missed before, missed now |
| Arm D, success at 1,050 minus at 350 | +0.108 (0.050 to 0.175) | +0.125 (0.067 to 0.183) | held before, holds now |

| Success | Old, tic 350 | Old, tic 1,050 | New, tic 350 | New, tic 1,050 |
|---|---|---|---|---|
| Arm A | 0.300 | 0.283 | 0.383 | 0.400 |
| Arm D | 0.442 | 0.550 | 0.442 | 0.567 |
| Random (not rerun) | 0.033 | 0.008 | 0.033 | 0.008 |
| Arm A, start under 256 units (72) | 0.347 | 0.278 | 0.472 | 0.472 |
| Arm A, start 256 units or more (48) | 0.229 | 0.292 | 0.250 | 0.292 |
| Arm D, start under 256 units | 0.472 | 0.583 | 0.458 | 0.583 |
| Arm D, start 256 units or more | 0.396 | 0.500 | 0.417 | 0.542 |

- **Arm A is higher at every tic and still flat over time.** The fix raised its level (0.283 → 0.400 at the
  last tic) and took away the fall on near starts (−0.069 before, 0.000 now). It passes within range more
  often with time (0.442 → 0.517) and does not end there more often.
- **Arm D gains as before,** and now on near and far starts alike (+0.125 each; I had said mostly far).
- **D minus A at the last tic narrowed:** +0.267 (0.158 to 0.375) before, +0.167 (0.067 to 0.267) now; on near
  starts +0.111 (−0.014 to 0.236), no longer clear of zero. D's gain minus A's: +0.108 (0.033 to 0.192).
- **Repeat check:** tic 350 here matches the stored 350-tic runs on 0.950 of pairs for arm A and 0.908 for D.

## 2026-12-18: J19 read — it works at all; it does not beat search

Task 1730 ran 10:15 to 11:37 (encoding of the walks, all three files at 4.5e-8 against the 1e-4 line; training
20,000 steps in 67 minutes; test 500 pairs).

**Parts check, read first (`results/j19_check.json`): the parts work.** Proposer error 0.402 against 1.028 for
copying the current frame and 0.566 with another sample's goal; inverse model's turn error 0.52 degrees a tic
against 2.54 for always answering zero (line: under half), key accuracy 0.977. From its own proposed latents
the inverse model's turn error is 1.21, more than twice that from true latents.

| 350 tics | Proposer | Arm A | Arm D | Random | Minus random (95 %) | Minus A (95 %) |
|---|---|---|---|---|---|---|
| MAP01–03, 300 (the lines) | 0.107 | 0.383 | 0.473 | 0.023 | +0.083 (0.047 to 0.120) | −0.277 (−0.340 to −0.213) |
| MAP04/06, 200 | 0.090 | 0.305 | 0.165 | 0.025 | +0.065 (0.025 to 0.110) | −0.215 (−0.280 to −0.150) |
| MAP01–03, start under 256 units | 0.152 | 0.524 | 0.488 | 0.043 | +0.110 (0.049 to 0.171) | −0.372 (−0.463 to −0.280) |
| MAP01–03, start 256 units or more | 0.051 | 0.213 | 0.456 | 0.000 | +0.051 (0.015 to 0.088) | −0.162 (−0.243 to −0.081) |

- **Lines:** "it works at all" holds. "A proposer beats search on a picture cost" is missed by a wide margin.
  Minus arm D on MAP01–03: −0.367 (−0.433 to −0.300).
- **Against what I said:** the parts check passed, as said. I expected 0.20 to 0.40 on MAP01–03; it scored
  0.107. I expected any win over A on far goals; it loses there too. I expected MAP04/06 near random; it is
  a little above random there (0.090 against 0.025), about as on the maps it trained on.
- **It rarely gets near:** ever within range in 0.163 of episodes on MAP01–03, below the random arm's 0.227.
  It is not arriving and leaving; it is not arriving.
- **Stop rule kept:** one training run, one test run, nothing tuned.

## 2026-12-18: R1 read in full — every original line on the rebuilt numbers

All of R1's jobs are in. Each line below is read in its registered words. Numbers are from the files in
`results/` (new) and `results/scrambled/` (old), computed today; paired intervals are 10,000 bootstrap draws,
seed 0. Entries of 2026-12-16 to 2026-12-18 above give the detail.

| Stage | Line | Old | New | Before → now |
|---|---|---|---|---|
| R1 | every encoded file under 1e-4 | — | worst 4.5e-8 | holds |
| R1 | `pred2` below copy-last at all four steps | — | 0.58, 0.51, 0.48, 0.47 of copy-last | holds |
| J1 | probe on `pred2`, 8 tics | 0.573 | 0.535 | passed, passes |
| J2 | Core ML fidelity | pass | 0.9999 | passed, passes |
| J3 | head B's gate (at least 0.75) | 0.838 | 0.834 | passed, passes |
| J3 | better arm at least 0.25, twice random, interval above zero (MAP01–03) | 0.330 | 0.383; minus random +0.360 (0.300 to 0.420) | passed, passes |
| J3 | "generalises": the same on MAP04/06 | 0.210 | 0.305; minus random +0.280 (0.215 to 0.345) | **failed, holds** |
| J3 | B "helps": B minus A above zero | 0.000 (−0.063 to 0.063) | −0.073 (−0.133 to −0.013) | failed, fails (B is now below A) |
| J4, first design | head C's gate | fail | fail | failed, fails |
| J4, second design | D at least 0.50 and D minus A above zero | 0.420; +0.090 (0.023 to 0.157) | 0.473; +0.090 (0.023 to 0.157) | weak, weak |
| J4, third design | E at least 0.50 and E minus A above zero (new pairs) | 0.437; +0.143 (0.073 to 0.213) | 0.457; +0.077 (0.010 to 0.140) | weak, weak |
| J5 | gate 1, engine, head B mean of 8 (at least 0.60) | 0.583 | 0.683 | **between the lines, holds** |
| J5 | gate 2, `pred2` rolled long (at most 0.35) | 0.150 | 0.233 | failed, fails |
| J5 | gate 3, `top1` (at most 0.30) | 0.050 | 0.050 | failed, fails |
| J6 | probe cost with the engine at most 0.50: "the features are the limit" | 0.200 | 0.192 | as before |
| J7 | E1 hand-off at most 0.35 | 0.150, 0.317 | 0.300, 0.200 | as before |
| J7 | E2 `top2` gate at least 0.30 | 0.050 | 0.133 | failed, fails |
| J7 | E3 a learned top level beats arm A | 0.050, 0.050 | 0.033, 0.017 | failed, fails |
| J15 | more time helps arm A | −0.017 (−0.083 to 0.050) | +0.017 (−0.042 to 0.075) | failed, fails |
| J15 | more than chance | −0.092 (−0.167 to −0.017) | −0.067 (−0.150 to 0.017) | failed, fails |
| J15 | the memory turns time into progress | +0.108 (0.050 to 0.175) | +0.125 (0.067 to 0.183) | held, holds |

J1a's two lines and J1's 16-tic reading are in the entry of 2026-12-16 and read as before.

**Old against new, same pairs (no line).**

| Arm | Pairs | Old | New | Difference (95 %) |
|---|---|---|---|---|
| A, first test, MAP01–03 | 300 | 0.330 | 0.383 | +0.053 (0.000 to 0.107) |
| A, first test, MAP04/06 | 200 | 0.210 | 0.305 | +0.095 (0.040 to 0.150) |
| A, second test, MAP01–03 | 300 | 0.293 | 0.380 | +0.087 (0.033 to 0.140) |
| A, second test, MAP04/06 | 200 | 0.245 | 0.290 | +0.045 (−0.025 to 0.115) |
| B, first test, MAP01–03 | 300 | 0.330 | 0.310 | −0.020 (−0.080 to 0.040) |
| B, first test, MAP04/06 | 200 | 0.170 | 0.210 | +0.040 (−0.025 to 0.105) |
| D, first test, MAP01–03 | 300 | 0.420 | 0.473 | +0.053 (−0.007 to 0.113) |
| D, first test, MAP04/06 | 200 | 0.145 | 0.165 | +0.020 (−0.045 to 0.085) |
| D, second test, MAP01–03 | 300 | 0.443 | 0.417 | −0.027 (−0.090 to 0.037) |
| D, second test, MAP04/06 | 200 | 0.160 | 0.225 | +0.065 (0.000 to 0.130) |
| E, second test, MAP01–03 | 300 | 0.437 | 0.457 | +0.020 (−0.047 to 0.083) |
| E, second test, MAP04/06 | 200 | 0.170 | 0.220 | +0.050 (−0.010 to 0.110) |

**What changed in the story, in order of weight.**

- **The learned model is no longer measurably behind the game engine under the same picture cost.** Arm A
  against the DINOv2 engine arm of J14 on the same 340 pairs: 0.338 against 0.376, −0.038 (−0.082 to 0.009);
  with the old model −0.100 (−0.153 to −0.047). On J3's 120 MAP01–03 pairs both score 0.400, 0.000 (−0.083 to
  0.083); the old gap was −0.075 (−0.167 to 0.008). On MAP04/06 alone a gap remains: −0.069 (−0.131 to
  −0.006) on 160 pairs. The pose engine arm is unchanged at 0.892, so arm A's distance to it is −0.492
  (−0.592 to −0.392). The headline (the cost is the limit) is unchanged and sharper.
- **The first planner now passes its line on maps it never trained on** (0.305).
- **The trained cost head no longer ties the plain cost; it is worse** on both groups of maps (−0.073 and
  −0.095 (−0.165 to −0.025)). The memory arms D and E, J17's comparator apart, and J18 all run that head.
- **The memory's gain did not replicate on the second test this time:** D minus A is +0.037 (−0.027 to 0.100)
  there, against +0.150 before; on the first test it is +0.090 as before (the same figure by coincidence of
  counts). With the arrival rule (E) it is +0.077 (0.010 to 0.140), and E minus D is +0.040 (0.007 to 0.077),
  where before the rule added nothing (−0.007). So "one replicated gain" becomes: a gain on the first test, on
  the second test only with the arrival rule, and at 30 seconds (J15, +0.167).
- **On other maps the memory arms are now clearly below arm A** on the first test: D minus A −0.140 (−0.215
  to −0.065); before −0.065 (−0.135 to 0.005).
- **The long horizon with the engine now clears its line** (0.683); with learned models it fails as before.

**Predictions of 2026-12-11 against these:** predictor ratio (0.5–0.8 at step 4): 0.47, just outside. Arm A
0.34–0.40: 0.383, inside. Arm B 0.36–0.45: 0.310, a miss, in the wrong direction. Arm D 0.44–0.52: 0.473,
inside. J5's conclusion surviving (two to one): it did. The headline unchanged: yes.

**Checked today:** J3's latent engine arm (`results/j3_test_oracle_latent.json`, used by J6 and J8) encodes one
frame at a time through Core ML (`jepa/j3.py`, `run_oracle`), so it was not affected; the open check of
2026-12-17 is closed.

**Found today, not in R1's list, and queued as an addition (task 1732, `runs/r1/g_dev.sh`):** two sets of
runs used the old `pred2` or head B and were not repeated.

- *Arms A and D on the 120 part-a development pairs* (`j3_deva_A.json`, 0.342 on 120 and 0.300 on the first
  60; `j3_deva_D_B_24_h8.json`). They are the "arm A" figure that J5, J7, J8, J9, J10 and J12 are compared
  with ("against 0.30").
- *J8 T1's two `pred2` arms* (the search 50 times larger: 0.417 and 0.067). The scoping of 2026-12-11 checked
  J8's embedder and wrote "J8 stands"; that was true of T2 to T4 and not of T1.

Both are run again with the same commands. This is a change made after seeing the rebuilt results; the old
files are copied to `results/scrambled/` first. The correction notice waits for them.

## 2026-12-18: the added runs read (R1g); the correction written into the README and the write-up

Task 1732 ran 11:41 to 15:01. These runs were added after the rebuilt results had been seen (entry above).

| | Pairs | Old | New |
|---|---|---|---|
| Arm A, part-a development pairs | 120 | 0.342 | 0.383 |
| Arm A, the first 60 of them (the "same pairs" row of J5, J7, J8, J9, J10, J12) | 60 | 0.300 | 0.333 |
| Arm D, frozen settings, development pairs | 120 | 0.475 | 0.442 |
| Arm D, the first 60 | 60 | 0.433 | 0.433 |
| J8 T1, search 50 times larger, last-step cost | 60 | 0.417 | 0.367 |
| J8 T1, the same, cost averaged over the four steps | 60 | 0.067 | 0.383 |

- **J8 T1's line reads as before:** the larger search minus arm A is +0.033 (−0.083 to 0.150); before +0.117
  (−0.017 to 0.250). Not shown to be under-searching, and it no longer leans that way.
- **One J8 statement is withdrawn:** "summing the cost over steps is clearly worse" (0.067, −0.233). On the
  rebuilt model the averaged cost scores 0.383, +0.050 (−0.050 to 0.150) against arm A.
- **The published-code planners against the rebuilt arm A,** same 60 pairs, recomputed today: every one of
  J8 T4, J9, J10 and J12/J13 stays below it with the interval below zero (the nearest is −0.217, −0.333 to
  −0.100). "Against 0.30" becomes "against 0.33"; no reading changes.
- **The gate files of J5 and J7 were summarised again** so their "same pairs" rows carry the rebuilt arms.
- **The frozen settings would not be chosen as clearly today:** on the development pairs arm D leads arm A by
  0.442 to 0.383 where it led 0.475 to 0.342. They are not chosen again (R1).

**The correction.** `README.md`: the defect notice is replaced by a correction notice with old and new numbers
side by side, and every figure of a learned arm in the body is the rebuilt one; J17 to J19 are added.
`docs/WRITEUP.md`: a "Correction" section with the full table, the summary and closing sections corrected,
J17 to J19 added; the stage sections J1a to J7, the line-of-sight section, J15 and J16's offline paragraph are
left as first written and marked as such. `docs/J4_WRITEUP.md` keeps its numbers as first reported under a
correction note that points to the table. The clip at the top of the README shows the old planner and says so.

## 2026-12-18: collapse check of the Doom-trained encoders; SADL not needed

Not a registered stage: a measurement of minutes on checkpoints and frames already on disk, made after reading
SADL (arXiv 2611.21596, `zju3dv/SADL`), whose loss term repairs LeWM-style encoders whose output collapses
onto one shared vector behind a batch-normalised projector. The question was whether that had happened here
and could explain the low planning scores of J8 to J10. `jepa/collapse.py`, 2,400 recorded frames (400 evenly
spaced from each MAP01-03 recording), CPU, batches of 32; `results/collapse_check.json`.

| Checkpoint | Share of energy that varies, encoder output | Effective rank (of 192) | Share, projector output |
|---|---|---|---|
| LeWM, its own repository (J10 part C), epoch 1 | 0.7198 | 21.8 | 0.9955 |
| the same, epoch 5 | 0.8216 | 49.3 | 0.9990 |
| the same, epoch 20 | 0.9151 | 80.0 | 0.9994 |
| the same, epoch 42 (the planner that scored 0.083) | 0.9372 | 86.0 | 0.9994 |
| LeWM through H-JEPA's code (J8, `doom_lewm`) | 0.8586 | 46.1 | 0.9995 |
| The inverse-dynamics one (`doom_lewm_idm`) | 0.7670 | 47.6 | 0.9994 |
| Two-level H-JEPA (`doom_hjepa_l2`) | 0.9105 | 51.0 | 0.9995 |

- **None is collapsed or degraded** by the paper's thresholds (collapsed below 0.05, degraded below 0.5).
- **SADL is not ported or trained.** It attacks a failure these runs do not show. The paper's own tables put
  its collapse cases on the Flash attention backend, which these MPS runs did not use.
- **Limits:** for the H-JEPA-code models the first token of the inner encoder's output is taken to be the CLS
  token; the projector column does not depend on that. The Temporal-Distance models of J12 and J13 were not
  checked. The paper was read in part: its middle sections only as a machine summary.

## 2026-12-18: J20, J21 and a quiet latency measurement registered and queued

The author asked for three things after the correction: the map memory with the plain cost, more wandering
time, and the latency measured again on a quiet machine. `docs/PREREG.md` has the three entries, written
before any episode.

- **J20 (arm D and arm E with cost A):** a setting chosen after seeing the rebuilt results, and registered
  as that. `results/j20_subgoal_config.json` and `results/j20_arrive_config.json` are J4's frozen files with
  `cost` A; the runs are J3's code unchanged; `jepa/j20.py` is the summary.
- **J21 (3,150 tics):** `jepa/j21.py` sets J15's length and marks and calls its code; `jepa/j15.py` is not
  edited. Smoke test with the random arm, 2 episodes: both ran 3,150 tics and recorded all four marks. The
  author's request did not say what kind of wandering; the assistant chose longer episodes and said so.
- **Latency:** the current `results/j2_pred2.json` (177 ms, beside the rebuild's jobs) is copied to
  `results/j2_pred2_beside_rebuild_jobs.json` before the new run overwrites it. Two jobs of another project are
  running in the `cpu` queue as this is written, so the job waits up to 30 minutes for a quiet machine and
  records what was running either way.
- **Queue:** at the end of the shared `gpu` group, behind five jobs of two other projects, in
  the order J20, J21, latency.

## 2026-12-28: power cut; temp files moved to Scratch; finished stages' rebuildable files deleted

A power cut on the morning of 2026-12-28. J20, J21 and the latency measurement had not started and are still
queued; the queue daemon is off at the author's request. The checkpoints and results checked all load.

- **Metal's empty folders.** torch on the GPU leaves empty `mpsgraph-<pid>-*` folders in the main disk's temp
  folder: 70 for a run of a few seconds, still there after the process ends, and in the same place when `TMPDIR`
  points at Scratch. The machine's old temp folder holds about 34 million of them (its listed size over 32 bytes
  an entry). In a sample of 10,000 names, 2 fall in the 63 hours when only a doomJepa job held the `gpu` queue.
- **Fix (`jepa/__init__.py`):** each `jepa` process sends Python's temp files to `ext/tmp` on Scratch and removes
  its own Metal folders at exit. The same test then leaves 0. Outputs are identical with and without it: the torch
  test's loss, and the hash of `pred2`'s Core ML rollout on a fixed random input.
- **Deleted, all rebuildable (about 80 GB on Scratch):**
  - `doom_train.h5`, `doom_val.h5`, `doom13_train.h5`, `doom13_val.h5` in `ext/runs/j8/home`. Before deletion the
    action, pose, source and episode-length columns matched the recordings in full, and 360 random frames of each
    file matched. Rebuild with `jepa/j8_data.py` and `jepa/j13_data.py`; J10's planner, J14's J12 and J13 models
    and `jepa/j8_export.py` need them.
  - J19's `latents_<map>_nav.npy`. Rebuild with `jepa.j19 encode` (about 10 minutes).
  - The uv download cache, and five compiled Core ML copies whose packages no longer exist.
- **Also deleted, with the author's approval, because the notes had said they were kept (about 77 GB):**
  - `ext/runs/latents/dinov2s14_p2_scrambled_20261111` and the 14 `predicted_scrambled.npy` in J4's branch sets.
    No code read them, and each has a corrected file of the same size. The old numbers can no longer be recomputed
    from the stored latents; `results/scrambled/` and the `_scrambled` models remain.
  - J5's head-test features. `jepa.headtest` rebuilds them (about 35 minutes); `results/j5_headtest.json` stays.
- **Kept:** all recordings, all checkpoints, all result files.

## 2026-12-30: J20 read — the plain cost does not help the memory

J20 (`docs/PREREG.md`) ran on 2026-12-30, 04:22 to 08:01, one run of each arm, 500 pairs each; `results/j20.json`.
The planner's models are the rebuilt `pred2`. Success at tic 350, paired bootstrap, against the stored arms:

| Pairs | Comparison | Success | Difference | Interval |
|---|---|---|---|---|
| First test, MAP01-03 (300) | D with cost A, against D | 0.470, 0.473 | -0.003 | -0.063 to 0.057 |
| Second test, MAP01-03 (300) | D with cost A, against D | 0.447, 0.417 | +0.030 | -0.027 to 0.087 |

- **"The plain cost helps the memory": miss.**
- **"It holds on the second test": miss.** Neither interval is wholly below zero, so "the trained cost is the
  better cost inside the memory" is not shown either. Inside the memory the two costs are not told apart.
- **Said before the run:** -0.03 to +0.05 on the first test with an interval that includes zero. Right.
- **No line, against arm A (MAP01-03):** D with cost A leads by 0.087 (0.017 to 0.160) on the first test and by
  0.067 (0.000 to 0.133) on the second. The lead is on starts of 256 or more: +0.221 and +0.234; on nearer
  starts it is -0.024 and -0.058, with intervals that include zero.
- **No line, arm E (second test, MAP01-03):** with cost A 0.460 against 0.457, +0.003 (-0.053 to 0.060); against
  D with cost A +0.013 (-0.040 to 0.063).
- **No line, MAP04/06 (200 pairs):** D with cost A against D is 0.270 to 0.165, +0.105 (0.035 to 0.175), on the
  first test and 0.275 to 0.225, +0.050 (-0.020 to 0.125), on the second. Both are still level with arm A at best
  (0.305 and 0.290). One of many unregistered comparisons, and not shown on the second set: a lead, not a result.
- **Not comparable:** planning times, since the arms ran on different days beside different jobs.
- **Stop rule kept:** no other setting is tried.

## 2026-12-30: J21 and the quiet latency read; the project is finished

**J21 (3,150 tics)** ran from 08:01 to 13:09, one run of each arm on J15's 120 pairs; `results/j21.json`.

| Line | Difference | Interval | Reading |
|---|---|---|---|
| Arm A, success at tic 3,150 minus 1,050 | +0.058 | 0.017 to 0.108 | holds |
| Arm A's gain in ever-within-range minus random's, 1,050 to 3,150 | -0.100 | -0.175 to -0.025 | miss, the other way |
| Arm D, success at tic 3,150 minus 1,050 | +0.042 | -0.008 to 0.092 | miss |

- **Said before the run:** all three to miss, arm A flat within 0.03, arm D up by at most 0.03. Wrong on the first
  line, right on the other two; arm D rose slightly more than said (0.567 to 0.608).
- **Size:** arm A 0.400 to 0.458 is 8 pairs gained and 1 lost; arm D 7 gained and 2 lost.
- **Repeat check:** tics 350 and 1,050 give the same outcome as the rebuilt J15 on every pair in all three arms.
- **What it changes:** the README and the write-up said the memory was the only arm that turns time into success.
  They now say the first planner does so slightly at 90 seconds. The main finding is unchanged.

**Latency.** The job waited one minute; at the start no process was above 20 % of a core. fp16 Core ML on the GPU:
161.56 ms median, 161.71 p95 (`results/j2_pred2.json`), beside 127 ms for the engine: inside the 250 ms line, and
the same as the 162 ms reported before the rebuild. The Neural Engine takes 1,019 ms. The one busy Python process
the file lists is most likely the measurement itself, which had just run its CPU reference: `busy()` in
`jepa/latency.py` leaves out only its own script by name, not `jepa.j2`.

**Closing.** The author decided on 2026-12-30 to finish the project, publish the repository and put it aside. J20,
J21 and the latency are in the README and the write-up. Two mentions of other private projects by name in the
2026-12-18 entry were replaced with neutral words; nothing else in earlier entries was changed today.

## 2026-12-30: an outside review of the published repository; the diagnosis corrected

The author passed on a review of the public repository, made by another Claude session from the code and the result
files. I checked its figures against the episode files before changing anything (`jepa/reread.py`,
`results/reread.json`). They reproduce. **Nothing was run or trained. These are readings made after every result was
known, and none was registered.**

- **The headline was half right.** The README said the weak part is "not its model of the game but how it judges
  progress". That is J3's reading at 16 tics. J5 shows the reverse at 128: with cost B, the engine scores 0.683 and
  `pred2` 0.233, a loss of 0.450 (0.300 to 0.600), where cost B loses 0.150 (0.017 to 0.283) to true pose. I had the
  numbers from 2026-12-17 and called the model only "a second limit".
- **A wrong sentence:** "none of the replacements for plain picture similarity beat it". At 128 tics with the engine
  cost B beats latent distance by 0.250 (0.100 to 0.383). The README gave the 0.683 without saying it came from cost B.
- **A stale reason:** the write-up discounted J5's latent-distance result because of a J8 reading that the rebuild had
  withdrawn on 2026-12-18.
- **The memory:** its gain is all on starts of 256 units or more, +0.193 (0.129 to 0.258) over both tests, and none on
  nearer ones. J4's first write-up said so; the README did not.
- **The second test set overlaps the first,** which no document said: on MAP01–03, 34 % of its pairs start within 35 tics
  of a first-test pair and 89 % within 175. No start frame is shared. The intervals barely move when neighbouring starts
  are drawn together. "Fresh" is dropped from the README.
- **"Carries over to new levels"** is reworded: near goals from random walks fall from 0.52 to 0.35, and with the engine
  as the model from 0.57 to 0.44.

**Found while checking, not in the review:**

- **The learned model already costs something at 32 tics:** 0.267 against the engine's 0.483 under cost B, −0.217
  (−0.333 to −0.100).
- **Two comparisons with DINOv2 still used its scrambled features.** J5 and J8 quoted its place recall as 0.216; on
  correct latents it is 0.546. So "V-JEPA 2.1 is much better at recognising a place" (0.539) is withdrawn, and LeWM's
  encoder (0.319) is worse than DINOv2 there, not better. Its better triplet agreement stands, 0.760 against 0.720. The
  statement of 2026-12-18 that J8 apart from T1 did not use the faulty latents was wrong on this point.
- **The README's J1a figure was the old one:** 0.70, now 0.72.

**Changed:** the README's diagnosis and a new section on the long look-ahead; the write-up's sections J1a to J9, J10, J12,
J13, J15, J16's offline paragraph and the line-of-sight split now carry the rebuilt numbers, with the comparisons against
arm A computed again on the rebuilt runs. The sections as first written are in `docs/WRITEUP_FIRST_REPORTED.md`.
`docs/PREREG.md` is unchanged.

**Not done, the author's decision:** confirming the 0.683 on test pairs (160 pairs at 376 s an episode is about 17
hours), a predictor trained for long rollouts, and publishing the trained weights.
