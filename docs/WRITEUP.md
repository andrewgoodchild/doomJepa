# doomJepa: project write-up (2026-11-17, corrected 2026-12-18, finished 2026-12-30)

The project asked whether an action-conditioned world model on frozen image features can plan in Freedoom on one
Mac, inside a real-time budget. The main line ran from 2026-11-09 to 2026-11-15, J5 to J9 from 2026-11-17 to
2026-11-22, and J10 to J21 with one diagnostic, after the close, from 2026-11-23 to 2026-12-30. A fault in the stored latents was found on 2026-12-11 and the affected runs were repeated by 2026-12-18 (see "The fault in the stored latents"). On 2026-12-30 an outside review corrected the reading of J5, and the stage sections were brought up to the rebuilt numbers. Every stage was pre-registered (`docs/PREREG.md`); the day-by-day record, with the mistakes, is
`docs/LAB_NOTEBOOK.md`. Every number is from one Mac (M5 Max, 64 GB).

## Summary

- **The task is navigation to a nearby goal image, not playing Doom.** The goal is the view a recording showed 2
  to 5 seconds after the start, a median of about 230 units away in the same level. There are no monsters and
  no reward.
- **The world model works.** A predictor on frozen DINOv2 latents learns where actions lead and plans in 162 ms.
- **The planner works at short range only.** It reaches the goal on 0.38 of pairs against 0.02 for random
  actions: 0.52 under 256 units and 0.05 beyond 512. On two maps the predictor never trained on it scores 0.31.
- **Half a second ahead, the cost is the limit.** With the real engine as the model, latent distance reaches 0.40 and
  a pose cost 0.89. The learned model with the same latent distance also reaches 0.40 on those pairs.
- **3.7 seconds ahead, the learned model is the larger limit (J5).** With the engine as the model, a trained picture cost
  reaches 0.683, and 0.654 on goals of 256 units or more where the 16-tic planner scores 0.077 on the same pairs. With the
  learned predictor it falls to 0.233. This rests on one run of 60 development pairs.
- **Most failures are not hidden goals.** The goal spot was in a clear line of sight on 78 % of pairs, and there
  the planner scores 0.44 (a reading added after the close).
- **A map memory helps on far goals on known maps.** Routing over remembered frames lifts success on starts of 256 units
  or more from 0.205 to 0.398 (+0.193, interval 0.129 to 0.258, both tests together) and does nothing for nearer ones.
  Over all distances that is 0.473 against 0.383 on the first test and 0.417 against 0.380 on the second, under the 0.50
  line on both. On the two other maps it is below the first planner. It is the only repair without the engine that beat
  the first planner, and it does not work without recorded positions (J18).
- **The other follow-ups with learned models did not (J5 to J9).** A longer horizon, a pose probe as the cost, a subgoal
  hand-off, an inverse-dynamics loss, a search with 50 times the evaluations, an encoder trained end to end on Doom with
  the published LeWM code, and the published H-JEPA planners all ended at or below the first planner, or not clearly
  above it.
- **Nor did the stages after the close (J10 to J16).** The published code reproduces its own four-room scores
  here, and on Doom does no better from its own repository or a second seed. No encoder trained on Doom is a
  better cost than DINOv2, a sharper picture does not help, and a learned steps-to-goal cost does not help,
  on replays or on purposeful walks. Along walks that reach their goal the picture cost is nearly flat until
  the last one or two hundred units. Three times the episode length does not help the first planner (J15; nine times helps a little, J21),
  and a comparison that tolerates turns does not lift the picture cost's ceiling (J16).
- **Nor did J17 to J19.** A rule for stopping on arrival does not help the first planner
  (0.370 against 0.383). The map memory with places joined by picture and time, not recorded position, scores
  0.293, below the first planner. A proposer with an inverse model and no search scores 0.107.
- **The last two (J20, J21).** The map memory plans no better with plain latent distance than with the trained cost
  (0.470 against 0.473). With 90 seconds in place of 30 the first planner rises from 0.400 to 0.458, a small gain
  that was not predicted, and the memory reaches 0.608, not clearly above its 0.567 at 30 seconds.
- **This tests goal-image planning, not everything a JEPA world model could do.** Reward and value on the same
  latents were not tried; that is a different project.

## The fault in the stored latents

The DINOv2 latents stored on 2026-11-11 were encoded in batches on the GPU, and a pooling step returned scrambled
tokens for every batch of more than one frame. `pred2`, `top1`, `top2`, cost heads B and C, the probes and several
checks on recorded frames read those files. At test time the agent encodes one frame at a time, correctly, so the
networks were trained on one thing and run on another. It was found on 2026-12-11 (`docs/LAB_NOTEBOOK.md`).

The 1.36 million frames were encoded again and every file checked against single-frame CPU encoding (worst relative
squared error 4.5e-8). The networks were retrained and every affected run repeated by 2026-12-18 with the same code,
commands, seeds, pairs and frozen settings (R1 in `docs/PREREG.md`). **Every number in this document is from the
rebuilt runs or from runs that never read the faulty latents.** The sections as first reported, and a table of old
against new, are in `docs/WRITEUP_FIRST_REPORTED.md`.

- **What moved most:** arm A rose from 0.330 to 0.383 and now passes its line on MAP04/06; cost B fell below the plain
  cost at the 16-tic horizon; the engine's 128-tic result rose from 0.583 to 0.683; and the memory's gain on the second
  test shrank from +0.150 to +0.037.
- **Not repeated:** `pred1`, the exploratory attention readout of J1a, and the development runs that chose the frozen
  settings.

## Set-up

- **Data:** 1 million recorded frames of MAP01–03 (a scripted replay source and a random-action source for each
  map), split into training, part a (development) and part b (test). MAP04 and MAP06 (170,000 random-action
  frames each) were never trained on and serve as the cross-map test.
- **Encoder:** DINOv2 ViT-S/14, frozen, its tokens pooled 2×2 to 48 tokens of 384 numbers a frame.
- **Predictor (`pred2`):** 12 transformer blocks; four context latents and one 4-tic action chunk in, the next
  latent out; trained with a four-step rollout loss.
- **Planner:** the cross-entropy method over 13 movement primitives, 64 samples for 3 iterations, 4 steps ahead;
  two steps are executed and the plan is redone.

## J2a: which chip? (untrained weights)

The proposal aimed at the Apple Neural Engine. One planning call, median milliseconds
(`results/j2a_latency.json`):

| Tokens a frame, step | Neural Engine | GPU (Core ML) | CPU |
|---|---|---|---|
| 12, 4 tics | 227 | 79 | 553 |
| 48, 4 tics | 1,038 | 162 | 2,325 |
| 192, 4 tics | 8,111 | 736 | 13,352 |

The real engine steps the same 3,072 tics in 127 ms. The Neural Engine met the 250 ms line only at the smallest
size, and its compiles took minutes a graph (5–19 in the first bake-off, which ran beside other jobs). The planner moved to the GPU at 48 tokens and 4-tic steps.

## J1a: is the frozen latent usable? — cost check pass, probe weak

- **Cost check:** latent distance agrees with pose distance on 0.69 to 0.77 of triplets over the six MAP01–03 sources,
  mean 0.716 (line 0.65), against a mean of 0.623 for pixel error. On MAP04/06 it is 0.68 and 0.70
  (`results/j1a_stage1.json`).
- **Displacement probe:** weak. The registered readout recovers 8-tic displacement to 15 to 23 units on MAP01–03, against
  30 to 42 for copy-last. The attention readout used from J1 on does better, 10 to 18 units against 26 to 44 on part b
  (`results/j1_pred2.json`, the true-latent rows).

## J1: does the predictor know where an action leads? — one fail, one pass

| Line (MAP01–03, part b) | `pred1` | `pred2` | Line |
|---|---|---|---|
| Position error at 8 tics, as a share of copy-last | 1.005 | 0.535 | at most 0.65 |
| Sources below physics dead reckoning | 0 of 6 | 6 of 6 | at least 4 |
| Error at 16 tics chained, share of copy-last | 0.972 | 0.633 | at most 0.75 |
| Error with actions shuffled, ratio | 1.07 | 1.80 | at least 1.5 |

- **`pred1` failed** because it trained in half precision without gradient scaling and its activations
  overflowed. It was counted as failed run one and not excused. It was not retrained after the fault was found.
- **`pred2`** is the same model in float32. On MAP04/06 it beats every baseline at 8 tics but misses two lines (0.716 of
  copy-last, shuffled ratio 1.37), so "generalises" was not earned for the predictor.

## J2: does the trained planner fit the budget? — pass

One planning call takes 162 ms median and p95 as fp16 Core ML on the GPU, against 127 ms for the engine itself
(`results/j2_pred2.json`, measured with nothing else busy). The fp16 costs rank action sequences as float32 does (rank
correlation 0.9999). Beside other GPU work the call has taken 275 ms, so the budget holds only on a free GPU.

## J3: goal reaching in the real engine — pass on its line, far below the ceilings

An episode starts at one recorded pose and is shown the frame of another, 70–175 tics later in the same
recording. Success is being within 64 units and 30° of the goal at the last of 350 tics
(`results/j3_test_summary.json`; 300 pairs on MAP01–03; the line was 0.25 with the interval above random).

| Arm | MAP01–03 | MAP04/06 |
|---|---|---|
| Random actions | 0.023 | 0.025 |
| A: latent-distance cost | 0.383 | 0.305 |
| B: trained cost head | 0.310 | 0.210 |
| Replay of the recorded actions | 0.753 | 0.605 |
| Latent-distance cost on engine rollouts (120 and 40 pairs) | 0.400 | 0.250 |
| Pose cost on engine rollouts (120 and 40 pairs) | 0.892 | 0.850 |

- **A against random:** +0.360 (95 % interval 0.300 to 0.420). **B against A:** −0.073 (−0.133 to −0.013).
- **By start distance (A / B):** under 256 units 0.524 / 0.421; 256–512 0.293 / 0.239; beyond 0.045 / 0.045.
- **Planning call:** 168 ms (the median over episodes of each episode's median, arm B, which ran alone).
- **Reading, at this 16-tic horizon:** on the 120 pairs both were run on, arm A scores 0.400 and so does the engine with
  the same cost. Replacing the cost moves the engine's score to 0.892. Looking half a second ahead, the cost is the limit.
  J5 shows that this does not carry over to a longer look-ahead.
- **MAP04/06:** the line for "generalises" is met (+0.280 over random, 0.215 to 0.350), but the score is lower, and those
  maps have only random-walk recordings. Comparing like with like, near goals from random walks, arm A scores 0.52 on
  MAP01–03 and 0.35 on MAP04/06 over both tests; the engine with the same cost scores 0.57 and 0.44 on the first
  (`results/reread.json`). Most of the drop is there without the learned model.
- **Faults found during the run:** a use press on an exit switch ends the engine's episode and crashed two arms.
  Leaving the level was then counted as a failure and the affected arms were rerun; the reruns matched.

## J4: a better cost — one failed run, two weak readings

`docs/J4_WRITEUP.md` has the designs in more detail, with the numbers as first reported.

| Design | Idea | Reading |
|---|---|---|
| 1 | A cost head trained to rank the planner's own candidate rollouts | Fail at its gate: no better than head B, and near zero for far goals |
| 2 | A pose-labelled memory of the map, routes over it, nearby subgoals (arm D) | Weak: 0.473 against 0.383 (line 0.50) |
| 3 | Design 2 plus a trained "have I arrived" comparator (arm E), on a second set of pairs | Weak: 0.457 against 0.380; design 2 scores 0.417 there |

**The memory helps on far goals and only there.** Arm D minus arm A on MAP01–03 (`results/reread.json`; the split by
distance was reported for every arm, the pooling over the two tests was added on 2026-12-30):

| Start distance | Arm A | Arm D | Difference (95 %) |
|---|---|---|---|
| 256 units or more, both tests (264 pairs) | 0.205 | 0.398 | +0.193 (0.129 to 0.258) |
| Under 256 units, both tests (336) | 0.521 | 0.482 | −0.039 (−0.101 to 0.024) |
| All, first test (300) | 0.383 | 0.473 | +0.090 (0.020 to 0.157) |
| All, second test (300) | 0.380 | 0.417 | +0.037 (−0.027 to 0.100) |

- **Far goals gain on both tests:** +0.243 (0.154 to 0.331) and +0.141 (0.047 to 0.234).
- **The arrival rule adds on the second test:** E minus A +0.077 (0.010 to 0.140), E minus D +0.040 (0.007 to 0.077).
- **The second test is not independent of the first.** Its start frames are new, but both sets come from the same last
  stretch of each recording: on MAP01–03, 34 % of its pairs start within a second of a first-test pair and 89 % within
  five. Drawing neighbouring starts together (blocks of 20 seconds) barely widens the intervals: far goals 0.128 to
  0.257, all pairs 0.005 to 0.121.
- **Other maps:** on MAP04/06 the memory is below arm A, 0.165 against 0.305 on the first test and 0.225 against 0.290 on
  the second.

## J5: a longer horizon — it helps with a perfect model, and the learned model cannot follow

Registered and run on 2026-11-17. The project was reopened to test whether planning over a longer horizon, in 16-tic
macro steps, reaches goals the 16-tic planner cannot. The design was a top level planning 128 tics (3.7 seconds) ahead
over a low level, with only learned networks at play time. It was developed in gates on 60 development pairs.

| Planner over 128 tics (8 macro steps), cost averaged over the steps | All 60 | Start under 256 units (34) | 256 or more (26) |
|---|---|---|---|
| The engine as the model, pose cost (ceiling of the search) | 0.833 | 0.853 | 0.808 |
| **The engine as the model, trained cost B** (gate 1) | **0.683** | 0.706 | 0.654 |
| The engine as the model, trained arrival comparator | 0.667 | 0.794 | 0.500 |
| The engine as the model, plain latent distance | 0.433 | 0.559 | 0.269 |
| The engine as the model, cost B, 32 tics only | 0.483 | 0.706 | 0.192 |
| `pred2` rolled 32 steps, cost B (gate 2) | 0.233 | 0.294 | 0.154 |
| `pred2` rolled 8 steps, cost B, 32 tics only | 0.267 | 0.412 | 0.077 |
| `top1`, a predictor with a 16-tic step, cost B (gate 3) | 0.050 | 0.029 | 0.077 |
| Arm D on the same pairs (memory and subgoals) | 0.433 | 0.500 | 0.346 |
| Arm A on the same pairs (16-tic planner) | 0.333 | 0.529 | 0.077 |

Paired differences (`results/reread.json`):

- **At this horizon the model is the larger limit.** Replacing the engine with `pred2` under the same cost loses 0.450
  (0.300 to 0.600). Replacing true pose with the trained picture cost loses 0.150 (0.017 to 0.283). This is the reverse
  of J3's reading at 16 tics.
- **A picture cost can reach far goals if the planner looks far enough.** From 32 to 128 tics the engine with cost B gains
  0.200 (0.067 to 0.333), all of it on starts of 256 units or more (+0.462, 0.269 to 0.654; none on nearer ones).
- **The trained cost beats plain latent distance here,** by 0.250 (0.100 to 0.383), where at 16 tics with the learned model
  it is the worse of the two.
- **The learned model already costs something at 32 tics:** −0.217 (−0.333 to −0.100) against the engine under cost B.
  So "the learned model is good enough" holds for the plain cost at 16 tics and is not shown beyond that.
- **Against its registered lines:** gate 1 was to read "the horizon was a limit" at 0.60 or more, and 0.683 does. Gates
  2 and 3 needed 0.50; at 0.233 and 0.050 neither learned model keeps the gain, so J5 ended with no test run.

Why the learned models fail:

- **`pred2` was trained on 4-step rollouts and is asked here for 32.** Over one 16-tic macro action it can tell
  actions apart: it ranks the true one first of 42 on 0.450 of checks (chance 0.024; `results/j5_action_check.json`).
- **`top1` depends too little on the action:** 0.183 on the same check. On recorded data it beats copy-last (0.71 to 0.79
  against 1.20 to 1.55).

What limits this result:

- **0.683 is one run on 60 development pairs,** with the real game as the simulator. It is the best of four readings of
  a trained cost at 128 tics (B read at the last step 0.217, at the lowest 0.450; the arrival comparator 0.667). The
  average over the steps was named the main reading before the runs.
- **Cost B was trained on position labels from the same three maps,** on an earlier part of the same recordings, so it may
  partly know them. It was not run at this horizon on MAP04/06.
- **Not tried:** a predictor trained on long rollouts of held 16-tic actions, which is the obvious next step, and more
  than one seed of `top1`.

**Encoder check.** V-JEPA 2.1 ViT-B/16, ported here and not verified against Meta's code, is no better than DINOv2 on any
measure: triplet agreement 0.703 against 0.720, place recall 0.539 against 0.546, and under a trained head a far band of
0.556 against 0.577 (`results/j5_encoders.json`, `results/j5_headtest.json`). DINOv3 was not tested.

## J6: can the pose be read from the features and used as the cost? — not by this probe

A probe was trained to read the absolute pose (x, y and angle) from one frame's frozen latents and the map's identity.
The planning cost is the pose distance between the probe's reading of a predicted frame and its reading of the goal
image, on J3's 120 pairs, at the 16-tic horizon (`results/j6_summary.json`).

| Arm (120 pairs) | At goal |
|---|---|
| Pose cost on the engine's rollouts | 0.892 |
| Latent distance on the engine's rollouts | 0.400 |
| Arm A (latent distance, `pred2`) | 0.400 |
| Probe cost on the engine's rollouts | 0.192 |
| Probe cost on `pred2` | 0.217 |

- **Reading:** the line was 0.50 on the engine's rollouts. At 0.192 the probe is worse than plain latent
  distance (−0.208, −0.317 to −0.100), so the pose is not there to be read from the frozen features by this probe.
- **Caveat:** this is one probe design, and it is weak: its median position error is 108 units against a
  64-unit goal radius. The result says this probe is a poor cost, not that no probe could work.

## J7: a top level that hands subgoals down — the hand-off loses the gain

The design of H-JEPA (LeCun 2022) and of HWM (`kevinghst/HWM_PLDM`): a top level plans in 16-tic steps and hands
a subgoal latent to the 16-tic planner. Run on the 60 development pairs (`results/j7_handoff.json`).

| Arm (60 pairs) | At goal |
|---|---|
| The engine plans 128 tics directly (J5 gate 1) | 0.683 |
| Arm D (memory and subgoals) | 0.433 |
| Arm A | 0.333 |
| Engine top level, subgoal 2 steps ahead, handed to the low level | 0.300 |
| Engine top level, subgoal 4 steps ahead, handed to the low level | 0.200 |
| Learned top level with an inverse-dynamics loss (`top2`), planning directly | 0.133 |
| Learned top level (`top1`), handed to the low level | 0.033 |
| Learned top level with an inverse-dynamics loss (`top2`), handed down | 0.017 |

- **Even a perfect top level loses its gain at the hand-off.** The line was 0.35; both engine-top arms are
  under it. The low level cannot reach a subgoal image any better than it reaches a goal image.
- **An inverse-dynamics loss did not make the top predictor use its actions.** `top2` (weight 1.0, 12,000
  steps) ranked the true macro action first of 42 on 0.183 of checks, the same as `top1`, against 0.450 for `pred2`
  and 0.024 by chance.
- **No test run:** both learned arms missed their gates, so J5's registered test was not run.

## J8: the published code on Doom

Meta's DINOv2 code and five public JEPA planning codebases were fetched on 2026-11-18 (commits in the notebook)
and read in detail. Five tests were registered.

- **Fidelity:** the DINOv2 port agrees exactly with Meta's code when Meta's position-embedding offset is 0, and
  to a mean cosine of 0.998 at Meta's default of 0.1 (`results/j6_fidelity.json`). Nothing was re-encoded.
- **T1, a search near the published budget (320 samples, 30 iterations; the papers use 300):** not shown to
  be the limit. With the engine as the model it scores 0.333 against 0.367 for 64 × 3 on the same 60 test pairs
  (difference −0.033, interval −0.133 to +0.067). With `pred2` on 60 development pairs it scores 0.367 against
  0.333 (+0.033, interval −0.083 to +0.150), and 0.383 with the cost averaged over the rollout's steps (+0.050, −0.050 to
  +0.150).
- **T2, LeWM trained end to end on these recordings** (ViT-tiny from scratch, one latent of 192 numbers, 6
  epochs, through H-JEPA's code with the changes in `docs/j8/hjepa_mac.diff`): a better order of
  recorded frames by distance than frozen DINOv2, with triplet agreement 0.760 against 0.720 and a far band of 0.651
  against 0.525 (line 0.65, met by 0.001). It is worse at recognising a place: recall 0.319 against 0.546
  (`results/j8_encoders.json`, `results/j5_encoders.json`).
- **T3, the same with an inverse-dynamics loss** (EB-JEPA's code reports its planner falling from 97 % to 1 % without
  one, as read from that repository): far band 0.588, a miss. Its predictor depends on the action far more than T2's (one-step error 0.058
  with the true action against 0.141 shuffled; T2's were 0.026 and 0.030).
- **T4, planning with the trained model:** a miss. On the 60 pairs T2 reaches 0.033 with either search and T3
  0.083 and 0.067 (an arm added after T3's reading), against 0.333 for arm A. All four intervals are wholly
  under zero.
- **T5, the published two-level hierarchy:** not run in J8, by the stop rule (J9 runs it).
- **Reading:** a better score on the triplet measure did not make a better planner. LeWM's single latent moves
  little in a 4-tic step, so the differences between action sequences are small beside the model's error.
- **Limits of T2 to T4:** one seed and six epochs; T2's predictor barely beat copying the last latent (0.0262
  against 0.0282); the planner is this repo's discrete search, not LeWM's own solver, and its wiring was
  checked only by a one-step test and a traced-copy test; the comparison with arm A changes the encoder, the
  predictor and the context together. It is a small-budget port, not a test of the LeWM or H-JEPA papers.

## J9: the published H-JEPA planners on Doom — all four runs far below the first planner

J8 planned its trained LeWM with this repo's discrete search and never ran the published two-level planner. J9
reopened the project, at the author's decision and over J8's stop rule, to run H-JEPA's own code end to end:
its `GradientSolver` (flat) and `HierarchicalSolver` (two levels), on J8's two LeWM models and on a two-level
model trained for 7 epochs with the four-room configuration (`docs/j9/doom_hjepa_l2.yaml`). The episode, the
success rule and the 60 development pairs are J3's. Settings were tuned on 30 other pairs, within a registered
allowance of 10 trials a planner, and frozen in dated notes before each run on the 60 pairs.

| Registered run | Success | Ever within | Minus arm A (0.333), 95 % interval |
|---|---|---|---|
| 1. Flat planner, LeWM | 0.083 | 0.233 | −0.250 (−0.367 to −0.133) |
| 2. Flat planner, LeWM with inverse dynamics | 0.017 | 0.200 | −0.317 (−0.433 to −0.200) |
| 3. Two-level planner, two-level model | 0.067 | 0.133 | −0.267 (−0.383 to −0.150) |
| 4. Level 1 of the two-level model, planned flat | 0.050 | 0.100 | −0.283 (−0.400 to −0.167) |

- **Main line (run 3 above 0.300): missed.** Every interval against arm A is wholly under zero. No confirmation
  on the 300 test pairs was run, as registered.
- **Does the hierarchy help (run 3 minus run 4): not shown.** +0.017, interval −0.050 to +0.084.
- **Tuning moved nothing.** Eight flat trials scored 0 to 3 successes in 30 and seven two-level trials 0 to 2
  (horizon, sample and step counts, learning rate, action clip, cost on the last state, button threshold). The
  published four-room settings scored 0.067 flat and 0.033 two-level on the tuning pairs.
- **Reading:** the result of J8's T4 was not an artefact of the search. With the published gradient planners,
  flat or hierarchical, a LeWM-style model trained on these recordings reaches goal images in Doom far less often
  than the frozen-DINOv2 planner, and about as often as it passes near them by chance (ever within 0.10 to 0.23).
- **Limits:** one seed a model and a small training budget (6 or 7 epochs of 857 thousand frames); the frozen
  settings use 50 samples and 30 gradient steps where the four-room ones use 200 to 800 and 90, chosen for cost
  after the published values did no better on the tuning pairs; buttons are thresholded from a continuous plan,
  a mapping the four-room task does not need; the two-level model's first epoch repeated some batches after
  restarts; the training step carries one change to H-JEPA's code, a periodic garbage collection
  (`docs/j9/hjepa_mac.diff`). It is still a port to one machine and one game, not a test of the paper's claims
  on its own tasks.

## Line of sight (added after the close)

A reading made on 2026-11-22 from the maps' geometry (`jepa/sight.py`, `results/j3_sight.json`), not registered
and made after every result was known. A straight line from each start to its goal spot was checked against the
level's walls, closed doors and height changes, with doors as at the level's start (each episode resets the level).

| Between start and goal (300 test pairs, MAP01–03) | Pairs | Arm A at goal |
|---|---|---|
| Clear | 234 | 0.436 |
| A wall | 41 | 0.171 |
| A closed door | 14 | 0.143 |
| A ledge | 11 | 0.364 |

- **With a clear line:** 0.556 under 256 units (144 pairs) and 0.244 beyond (90 pairs).
- **Clear share by distance:** 0.97 under 128 units, 0.79 at 128–256, 0.77 at 256–512, 0.43 beyond.
- **Goal within the 90° view at the start:** 35 % of pairs; clear and in view, 0.468 (79 pairs).
- **Limits:** the line is to the goal's position, not to what the goal image shows; objects are not modelled;
  the split by sight was chosen after the results, so it describes them and tests nothing.

## J11: a sharper picture — no gain (added 2026-11-25)

Registered in `docs/PREREG.md` before any episode. The models see 128 × 96 pixels; a player of the original game
saw 320 × 200. J11 repeats J3's engine arm (real-game rollouts, DINOv2 latent cost, 160 test pairs) with the
game drawn at 320 × 240 and the encoder at 336 × 252, beside the same arm at J3's 128 × 96, through one code
path (`jepa/j11.py`, `results/j11.json`). Nothing was trained.

| Pairs | 128 × 96 | 320 × 240 | Difference (95 % interval) | Pose cost (J3) |
|---|---|---|---|---|
| All 160 | 0.406 | 0.381 | −0.025 (−0.087 to +0.037) | 0.881 |
| MAP01–03 (120) | 0.442 | 0.400 | −0.042 (−0.108 to +0.025) | 0.892 |
| MAP04/06 (40) | 0.300 | 0.325 | +0.025 (−0.125 to +0.175) | 0.850 |
| Start under 256 units (100) | 0.52 | 0.51 | −0.01 (−0.10 to +0.08) | 0.94 |
| Start 256 units or more (60) | 0.217 | 0.167 | −0.050 (−0.150 to +0.050) | 0.783 |

- **Line missed.** Six and a quarter times the pixels did not raise the ceiling of the picture cost, near or far.
- **Check of the code path:** the 128 × 96 arm here scored 0.406 against J3's stored 0.362 on the same pairs
  (+0.044, interval 0.000 to +0.087), a difference at the edge of noise. J3 ran the encoder in Core ML at 16
  bits and this arm runs it in torch at 32. The high arm is read against the low arm here, not against J3's.
- **Limits:** one encoder (frozen DINOv2 ViT-S/14, tokens averaged 2 × 2), one larger size, the real engine as
  the model. It says nothing about a predictor trained at the larger size, or about an encoder trained on Doom
  at that size.

## J10: checks of the published code — it reproduces, and it does no better on Doom (added 2026-12-08)

Registered in `docs/PREREG.md`. Parts A1, B, C and D were run; A2 was not; E is a note, drafted and not sent. One training run a model except where part B
repeats one.

**Part A1, the authors' checkpoints on their own task.** With the published four-room checkpoints and
`eval.py` unchanged, three seeds on this Mac: LeWM 43.3 % (band registered around the paper's 40.7: 30.7 to
50.7) and the two-level model 80.0 % (band around 81.3: 71.3 to 91.3). **Both inside the band:** the code
runs here as published.

**Part A2, training the four-room model from scratch here: not run.** Put on hold by the author on
2026-12-06 once A1 had reproduced. It was not run.

**Part B, a second training run on Doom** (`results/j10_b.json`; no line, it measures how much one run varies).
`doom_lewm` and `doom_hjepa_l2` trained again at seed 43, J9's runs 1, 3 and 4 with J9's frozen settings, 60
development pairs:

| J9 run | Seed 42 | Seed 43 | Seed 43 minus seed 42 | Seed 43 minus arm A (0.333) |
|---|---|---|---|---|
| 1. Flat planner, LeWM | 0.083 | 0.050 | −0.033 (−0.100 to +0.033) | −0.283 (−0.400 to −0.167) |
| 3. Two-level planner | 0.067 | 0.067 | 0.000 (−0.083 to +0.083) | −0.267 (−0.383 to −0.150) |
| 4. Its lower level alone | 0.050 | 0.067 | +0.017 (−0.067 to +0.100) | −0.267 (−0.400 to −0.133) |

A second training run moves each score by 0.03 or less, and every run stays far below arm A. J9's result is
not an accident of one seed. (Ever within range moved more in run 4: 0.100 to 0.350.)

**Part C, LeWM from its own repository** (`results/j10_c.json`). `lucas-maes/le-wm` trained on the Doom
recordings at 96 × 128 for 42 epochs, planned with its own CEM settings: 0.083 against arm A's 0.333, −0.250
(−0.383 to −0.117). The same score as LeWM trained through H-JEPA's code.

**Part D, each Doom-trained encoder as the cost, real engine as the simulator** (`results/j10_oracle.json`):

| Cost | MAP01–03 (120) | Minus DINOv2 | MAP04/06 (40) |
|---|---|---|---|
| True position and heading | 0.892 | | 0.850 |
| LeWM encoder (H-JEPA's code) | 0.425 | +0.025 (−0.067 to +0.117) | 0.300 |
| DINOv2 | 0.400 | | 0.250 |
| LeWM encoder (its own repository) | 0.367 | −0.033 (−0.125 to +0.058) | 0.175 |
| Two-level model, level 1 | 0.358 | −0.042 (−0.125 to +0.042) | 0.250 |
| LeWM with inverse dynamics | 0.283 | −0.117 (−0.208 to −0.025) | 0.200 |

**Line missed by all four:** no encoder trained on Doom is a better cost than frozen DINOv2.

**Part E, a note to the authors:** drafted, not sent, and kept out of the repository until it is.

- **Reading:** the published code is sound on its own task on this machine, so the Doom scores are not a
  set-up fault. On Doom the published planners score 0.05 to 0.08 across two training seeds and two code
  bases, and with a perfect simulator their encoders give a cost no better than DINOv2's, at under half of
  what true position gives.
- **Limits:** 96 × 128 where the papers use 224; short training (6, 7 or 42 epochs); planner settings cut
  down or untuned; continuous actions thresholded into buttons.

## J12: a learned steps-to-goal cost — no gain (added 2026-12-02)

Registered in `docs/PREREG.md` before any training. Temporal-Distance JEPA (arXiv listing in the README; code
`HKBU-KnowComp/Temporal-Distance-JEPA`, since renamed `Progress-JEPA`, commit b4c17ca) adds to LeWorldModel a head trained to give the number
of steps between two frames, and plans by it. Its own training script ran unedited on the MAP01–03 recordings
at J10 part C's settings (96 × 128, 42 epochs; 92 hours of running time, inside the 5-day cap, with a two-day
pause in the middle). One training run. Two tests, each under the learned cost (`td_jepa`) and under plain
squared latent distance on the same model (`mse`).

**Planner, 60 development pairs** (its predictor, the CEM settings of part C; `results/j12_plans.json`):

| | Success | Ever within range |
|---|---|---|
| Learned cost | 0.117 | 0.333 |
| Plain distance, same model | 0.117 | 0.350 |
| LeWM from its own repository (J10 part C) | 0.083 | 0.233 |
| First planner (arm A) | 0.333 | 0.400 |

- Learned cost minus part C's LeWM: +0.033 (−0.067 to +0.133). **"Helps on Doom" missed.**
- Learned cost minus arm A: −0.217 (−0.350 to −0.083). **"Beats the first planner" missed.**
- Learned cost minus plain distance: 0.000 (−0.083 to +0.083).

**Real engine as the simulator, 160 pairs** (J11's pairs and code path; `results/j12_oracle.json`):

| Pairs | Learned cost | Plain distance, same model | DINOv2 distance (J11) | Pose cost (J3) |
|---|---|---|---|---|
| All 160 | 0.338 | 0.425 | 0.406 | 0.881 |
| MAP01–03 (120) | 0.400 | 0.458 | 0.442 | |
| MAP04/06 (40) | 0.150 | 0.325 | 0.300 | |
| Start under 256 units (100) | 0.43 | 0.56 | 0.52 | |
| Start 256 units or more (60) | 0.183 | 0.200 | 0.217 | |

- Learned cost minus DINOv2 distance: −0.069 (−0.150 to +0.013). **"Lifts the ceiling" missed.**
- Learned cost minus plain distance on the same model: −0.087 (−0.163 to −0.013). The head made the cost worse.
- Plain distance on this model minus DINOv2 distance: +0.019 (−0.062 to +0.100). An encoder trained from
  scratch on Doom at 96 × 128 is as good a cost as frozen DINOv2 here, and no better.

- **Reading:** the learned steps-to-goal cost did not help in either test, and with a perfect simulator it was
  worse than the distance it replaces, most of all on the two maps it was not trained on. All three picture
  costs stop at about 0.2 once the start is 256 units or more away.
- **Limits, said before the run:** the recordings are random walks and replays of full games, not expert
  routes; the head is calibrated to gaps of at most 28 tics and the goals are 70 to 175 tics away; 96 × 128,
  not 224; no tuning; one seed.

## Cost along a path: flat until the goal is close (added 2026-12-05)

A diagnostic with no pass line, registered before it was computed. Along 300 of J13's navigator walks that
each reach their goal (100 a map, starting 256 units or more away), the DINOv2 picture cost of each frame
against the walk's last frame, divided by the cost at the first frame (`results/costpath.json`, `jepa/costpath.py`).

![Picture cost along walks that reach their goal](../results/costpath.png)

| Straight-line distance left (units) | Median relative cost (quartiles) |
|---|---|
| 512 or more | 0.995 (0.921 to 1.077) |
| 384–448 | 0.970 (0.866 to 1.066) |
| 256–320 | 0.920 (0.824 to 1.039) |
| 128–192 | 0.835 (0.706 to 0.987) |
| 64–128 | 0.715 (0.591 to 0.840) |
| under 64 (the success radius) | 0.365 (0.294 to 0.471) |

- **The cost falls by 8 % over the walk down to 256 units, and is about 60 % below its start only inside the
  success radius** (0.835 at 128 to 192 units, 0.715 at 64 to 128, 0.365 under 64). Its spread
  between walks at any distance beyond 256 units (about ±10 %) is larger than that fall.
- **The cost last stood at 0.9 of its starting value at a median of 174 units from the goal** (quartiles 109
  to 287). At half the starting distance only 35 % of walks were under 0.9.
- **Within a walk the cost follows distance weakly:** median Spearman correlation 0.29 (quartiles 0.10 to 0.58).
- **As said before:** the assistant expected the cost within 10 % of its start until about 128 units. The slow fall begins
  somewhat earlier, near 250 to 300 units; the steep part is where expected.
- **Reading:** a planner that looks 16 tics ahead and ranks futures by this cost has almost nothing to rank
  until it is within one or two hundred units. This is J3's split by start distance seen from the other side.
- **Limits:** straight-line distance, not route length; the goal picture faces the way the walker arrived,
  which is kinder to a picture cost than J3's goals; no monsters; three training maps; DINOv2 only.

## J13: purposeful training walks in place of replays — no gain (added 2026-12-06)

Registered in `docs/PREREG.md` before any kept recording. J12's training, unchanged, on a file in which the
three replay sources are swapped for 500,000 frames of walks between random places, steered by doomLaya's code
navigator with no monsters (3,149 walks kept; `jepa/j13_record.py`). The random-walk half is J12's. Training
took 61 hours of running time, inside the 5-day cap. One training run. The two tests are J12's, through the
same code.

**Planner, 60 development pairs** (`results/j13_plans.json`):

| | Success | Ever within range |
|---|---|---|
| Learned cost, J13 | 0.000 | 0.217 |
| Plain distance, same model | 0.033 | 0.333 |
| Learned cost, J12 | 0.117 | 0.333 |
| Plain distance, J12's model | 0.117 | 0.350 |
| First planner (arm A) | 0.333 | 0.400 |

- J13's learned cost minus J12's: −0.117 (−0.200 to −0.050). **"The recordings help" missed**, and the
  difference is below zero.
- Learned cost minus arm A: −0.333 (−0.450 to −0.217). **"Beats the first planner" missed.**
- No line: plain distance minus J12's plain distance −0.083 (−0.183 to +0.017); learned cost minus plain
  distance within J13 −0.033 (−0.083 to 0.000).

**Real engine as the simulator, 160 pairs** (`results/j13_oracle.json`):

| Pairs | Learned cost, J13 | Plain distance, J13 | Learned cost, J12 | Plain distance, J12 | DINOv2 distance (J11) | Pose cost (J3) |
|---|---|---|---|---|---|---|
| All 160 | 0.331 | 0.481 | 0.338 | 0.425 | 0.406 | 0.881 |
| MAP01–03 (120) | 0.383 | 0.500 | 0.400 | 0.458 | 0.442 | |
| MAP04/06 (40) | 0.175 | 0.425 | 0.150 | 0.325 | 0.300 | |
| Start under 256 units (100) | 0.42 | 0.58 | 0.43 | 0.56 | 0.52 | |
| Start 256 units or more (60) | 0.183 | 0.317 | 0.183 | 0.200 | 0.217 | |

- Learned cost minus DINOv2 distance: −0.075 (−0.163 to +0.006). **"Lifts the ceiling" missed.**
- Learned cost minus J12's learned cost: −0.006 (−0.087 to +0.075). **"Better than J12's" missed.**
- No line: learned cost minus plain distance on the same model −0.150 (−0.237 to −0.062); plain distance minus
  DINOv2 distance +0.075 (−0.013 to +0.163); plain distance minus J12's plain distance +0.056 (−0.025 to
  +0.138).

- **Reading:** all four lines missed. Purposeful walks did not make the learned steps-to-goal cost any better
  with a perfect simulator (0.331 against 0.338), and as a planner the model trained on them was worse than
  J12's, with no success in 60 under the learned cost.
- **Where the planner got worse is not shown by these runs.** The engine test uses only the encoder and the
  cost, and there J13's model is no worse than J12's, so the loss is on the side of the predictor or its fit
  to the search's actions. One candidate, said before the run: the walker runs forward and turns, so half the
  training frames have almost no sideways or backward steps. Not tested.
- **The encoder's plain distance scored highest of any picture cost so far with the real engine** (0.481, and
  0.317 from 256 units or more), but both intervals against DINOv2 and against J12's reach zero, there was no
  line on it, and it is one seed. Reported, not claimed.
- **Stop rule:** J12 and J13 have both missed. No further cost or data variant runs without a new decision by
  the author.
- **Limits, said before the run:** the test pairs were drawn from the old recordings, replays included; the
  head is calibrated to gaps of at most 28 tics; 96 × 128; no tuning; one seed.

## J14: the 0.48 did not hold on fresh pairs (added 2026-12-07)

Registered in `docs/PREREG.md` after J13 was read and before any J14 episode. J13's one unregistered
observation was that plain latent distance on its encoder scored 0.481 in the engine arm against 0.406 for
DINOv2. J14 ran the same three costs on the 340 test pairs no engine arm had used. Nothing was trained
(`results/j14.json`, `jepa/j14.py`).

| Pairs | J13's encoder | J12's encoder | DINOv2 distance |
|---|---|---|---|
| All 340 | 0.379 | 0.403 | 0.376 |
| MAP01–03 (180) | 0.394 | 0.422 | 0.383 |
| MAP04/06 (160) | 0.362 | 0.381 | 0.369 |
| Start under 256 units (191) | 0.550 | 0.571 | 0.550 |
| Start 256 units or more (149) | 0.161 | 0.188 | 0.154 |

- J13's encoder minus DINOv2: +0.003 (−0.050 to +0.056). **"A better cost than DINOv2" missed.**
- J13's encoder minus J12's: −0.024 (−0.071 to +0.026). **"The walks improved the encoder" missed.**
- No line: J12's encoder minus DINOv2 +0.026 (−0.024 to +0.076). Pooled over all 500 pairs, which include
  the 160 that prompted the question: 0.412, 0.410 and 0.386; J13's minus DINOv2 +0.026 (−0.020 to +0.070).

- **Reading:** on fresh pairs the three picture costs are the same within the interval, overall and in every
  split. From 256 units or more all three reach the goal about one time in six. The 0.481 in J13 was the
  high end of chance on 160 pairs.
- **The thread closes,** as registered: no second training seed of J13 is proposed.
- **A side note on the engine arm's level:** DINOv2 scored 0.376 on these 340 pairs against 0.406 on the
  first 160, so the "about 0.4" ceiling of a picture cost with a perfect simulator stands on 500 pairs (0.386).
- **Interrupted once** by a system restart and resumed from its saved episodes (notebook, 2026-12-07).

## J15: three times the time — the memory gains, the first planner does not (added 2026-12-11)

Every planning test had given the agent 350 tics (10 seconds). The author asked whether that was enough time
to find the goal. Registered in `docs/PREREG.md` before any episode; nothing was trained or tuned. Each
episode ran 1,050 tics (30 seconds) and also recorded what its result would have been at tics 350 and 700, so
the three lengths come from the same run. 120 test pairs on MAP01–03 (`results/j15.json`).

| Success at the last tic | 10 s | 20 s | 30 s | 30 s minus 10 s (interval) |
|---|---|---|---|---|
| First planner (arm A) | 0.383 | 0.383 | 0.400 | +0.017 (−0.042 to 0.075) |
| Map memory (arm D) | 0.442 | 0.558 | 0.567 | +0.125 (0.067 to 0.183) |
| Random presses | 0.033 | 0.000 | 0.008 | −0.025 (−0.067 to 0.008) |

| Ever within range | 10 s | 20 s | 30 s | 30 s minus 10 s (interval) |
|---|---|---|---|---|
| First planner (arm A) | 0.442 | 0.500 | 0.517 | +0.075 (0.033 to 0.125) |
| Map memory (arm D) | 0.667 | 0.750 | 0.767 | +0.100 (0.050 to 0.158) |
| Random presses | 0.233 | 0.308 | 0.375 | +0.142 (0.083 to 0.208) |

- **"More time helps the first planner": missed** (+0.017, interval through zero).
- **"More time helps it more than chance": missed.** Its gain in ever coming within range was 0.067 smaller than the
  gain of random presses (interval −0.150 to 0.017).
- **"The memory turns time into progress": passed.** The map memory rose from 0.442 to 0.567, and at 30
  seconds it is 0.167 above the first planner (0.067 to 0.267). Most of the gain came by 20 seconds.
- **By start distance:** the memory gained 0.125 under 256 units and 0.125 from 256 units or more. The first
  planner gained 0.000 and 0.042.
- **Repeat check:** tic 350 of these runs gave the same outcome as the stored 10-second runs on 0.950 of
  pairs for the first planner and 0.908 for the memory.
- **Limits:** the same goals with more time, not farther goals; one run; three training maps; the memory's
  settings were tuned at 10 seconds. J21 repeats this at 90 seconds.

## J16: a comparison that tolerates turns — no gain in the engine arm (added 2026-12-11)

An outside review pointed out that the picture cost compares the 6 × 8 grid of DINOv2 tokens cell by cell, so
a turn of 15 to 20 degrees moves every wall one or two columns over and may hide a goal that is in view. Both
steps were registered in `docs/PREREG.md` before they were computed. Nothing was trained.

- **The cost:** the smallest, over column shifts of −3 to +3, of the mean squared difference over the columns
  that overlap.
- **Offline, on recorded frames (`results/shiftcost.json`), it adds little.** Among frames 8 to 100 tics from a goal
  frame in the same recording, the lowest-cost frame was inside the success test for 0.818 of 774 goals, against 0.792
  for the plain cost: +0.026 (0.012 to 0.041). On the faulty latents this check had read +0.239, which is why J16 was run.
- **With the real game as the simulator (`results/j16.json`), 160 test pairs, there is no clear gain:**

| | Shifted cost | Plain cost (J11) | Difference (interval) |
|---|---|---|---|
| All 160 pairs | 0.431 | 0.406 | +0.025 (−0.025 to 0.075) |
| MAP01–03 (120) | 0.442 | 0.442 | 0.000 (−0.050 to 0.050) |
| MAP04/06 (40) | 0.400 | 0.300 | +0.100 (0.000 to 0.225) |
| Start under 256 units (100) | 0.56 | 0.52 | +0.04 (−0.03 to 0.11) |
| Start 256 units or more (60) | 0.217 | 0.217 | 0.000 (−0.067 to 0.067) |

- **The registered line is missed:** the interval includes zero. By the stop rule the cost is dropped and no
  run with the learned predictor is registered. True position as the cost scores 0.881 on the same pairs.
- **The feared side effect did not appear:** episodes ending within 64 units but facing more than 30 degrees
  off were 0.025 with the shifted cost and 0.037 with the plain one.
- **Limits:** one setting, one run, 160 pairs; a gain under about 0.07 would not have been detected. The
  +0.10 on MAP04/06 rests on 40 pairs and its interval touches zero.

## J17: stopping on arrival — no gain (added 2026-12-18)

Arm A with J4's trained arrival comparator and its frozen thresholds: stop when it reads at most 0.40, stay
until it reads above 0.55. 500 test pairs, 350 tics, against the rebuilt arm A.

| | With the rule | Arm A | Difference (95 %) |
|---|---|---|---|
| MAP01–03, 300 pairs (the line) | 0.370 | 0.383 | −0.013 (−0.043 to 0.017) |
| MAP04/06, 200 pairs | 0.305 | 0.305 | 0.000 (−0.035 to 0.035) |

- **A miss.** The prediction was +0.02 to +0.06.
- **Little to recover:** arm A arrives and then leaves in 0.073 of episodes on MAP01–03. The stage was
  registered on J15's figures from the faulty models.
- **False stops:** the agent ends stopped and outside the success test in 0.087 of episodes on MAP01–03 and
  0.135 on MAP04/06.

## J18: the map memory without pose labels — worse than no memory (added 2026-12-18)

Arm D with its frozen settings, changed so that no recorded position is read when the agent decides: "same
place" edges join each picture to its most alike pictures by latent distance, and "near the last place" means
within 32 tics along the graph. One setting (the distance percentile) was chosen on 60 development pairs: 25
(0.267, against 0.017 at 15 and 0.050 at 10).

| 300 MAP01–03 test pairs | Picture memory | Arm D | Arm A | Minus A (95 %) | Minus D (95 %) |
|---|---|---|---|---|---|
| All | 0.293 | 0.473 | 0.383 | −0.090 (−0.153 to −0.027) | −0.180 (−0.247 to −0.113) |
| Start under 256 units (164) | 0.335 | 0.488 | 0.524 | −0.189 (−0.280 to −0.104) | −0.152 (−0.244 to −0.055) |
| Start 256 units or more (136) | 0.243 | 0.456 | 0.213 | +0.029 (−0.059 to 0.118) | −0.213 (−0.301 to −0.125) |

- **Both lines missed.** The prediction was 0.36 to 0.40.
- **The goal look-up is not the cause:** the goal's place is found in 0.763 of episodes in both memory arms.
- **Limits:** the stored pictures were still collected by warping to recorded positions; cost B, which the
  rebuild showed to be the weaker cost, scores the plans in both memory arms; one setting from a grid of three.

## J19: a proposer with an inverse model, no search — far below the planner (added 2026-12-18)

A reduced form of InJePA (arXiv 2610.23896). One network maps (current latents, goal latents) to the latents 8
tics on; a second maps (current latents, latents 8 tics on) to the buttons. Trained on J13's 500,000 frames of
navigator walks on MAP01–03, encoded with the fixed encoder; 20,000 steps, one seed, nothing tuned.

- **Parts check on held-out walks: passed.** Proposer error 0.402 against 1.028 for copying the current frame
  and 0.566 with another sample's goal; the inverse model's turn error 0.52 degrees a tic against 2.54 for
  always answering zero.

| 350 tics | Proposer | Arm A | Arm D | Random | Minus random (95 %) | Minus A (95 %) |
|---|---|---|---|---|---|---|
| MAP01–03, 300 pairs (the lines) | 0.107 | 0.383 | 0.473 | 0.023 | +0.083 (0.047 to 0.120) | −0.277 (−0.340 to −0.213) |
| MAP04/06, 200 pairs | 0.090 | 0.305 | 0.165 | 0.025 | +0.065 (0.025 to 0.110) | −0.215 (−0.280 to −0.150) |

- **"It works at all" holds; "beats search on a picture cost" is missed.** The prediction was 0.20 to 0.40.
- **It rarely gets near:** within range at any time in 0.163 of episodes on MAP01–03, below random's 0.227.
- **Limits:** trained and tested on the same three maps; the walks came from a navigator that reads positions;
  one seed, no tuning. This is a result about this reduced build, not about InJePA.

## J20: the map memory planning with the plain cost — no difference (added 2026-12-30)

Arm D (and arm E, with the arrival rule) with cost A, plain latent distance, in place of the trained cost B that
was frozen with the faulty models. A setting chosen after the rebuilt results were seen, and registered as that.
One run of each arm, 350 tics (`results/j20.json`).

| 300 MAP01–03 pairs | With cost A | With cost B (stored) | Difference (95 %) |
|---|---|---|---|
| Arm D, first test (the first line) | 0.470 | 0.473 | −0.003 (−0.063 to 0.057) |
| Arm D, second test (the second line) | 0.447 | 0.417 | +0.030 (−0.027 to 0.087) |
| Arm E, second test (no line) | 0.460 | 0.457 | +0.003 (−0.053 to 0.060) |

- **Both lines missed,** as predicted (−0.03 to +0.05 on the first test, interval through zero). Cost B is the
  weaker cost for planning straight to the goal, but the two are not told apart on the memory's nearby subgoals.
- **The memory's lead over arm A stays:** +0.087 (0.017 to 0.160) and +0.067 (0.000 to 0.133), all of it on starts
  of 256 units or more (+0.221 and +0.234).
- **MAP04/06, no line:** +0.105 (0.035 to 0.175) over cost B on the first test, +0.050 (−0.020 to 0.125) on the
  second, and not above arm A on either. Not confirmed.

## J21: 90 seconds — the first planner gains a little (added 2026-12-30)

J15's 120 pairs and arms with 3,150 tics (`results/j21.json`). Nothing was trained or tuned. These runs give the
same outcome as the rebuilt J15 on every pair at tics 350 and 1,050.

| Success at the last tic | 10 s | 30 s | 60 s | 90 s | 90 s minus 30 s (95 %) |
|---|---|---|---|---|---|
| First planner (arm A) | 0.383 | 0.400 | 0.408 | 0.458 | +0.058 (0.017 to 0.108) |
| Map memory (arm D) | 0.442 | 0.567 | 0.592 | 0.608 | +0.042 (−0.008 to 0.092) |
| Random presses | 0.033 | 0.008 | 0.042 | 0.017 | +0.008 (−0.017 to 0.042) |

| Ever within range | 10 s | 30 s | 60 s | 90 s | 90 s minus 30 s (95 %) |
|---|---|---|---|---|---|
| First planner (arm A) | 0.442 | 0.517 | 0.567 | 0.583 | +0.067 (0.025 to 0.117) |
| Map memory (arm D) | 0.667 | 0.767 | 0.825 | 0.833 | +0.067 (0.025 to 0.117) |
| Random presses | 0.233 | 0.375 | 0.492 | 0.542 | +0.167 (0.100 to 0.233) |

- **"Still more time helps the first planner": holds, against the prediction** (flat within ±0.03). It rests on 8
  pairs gained and 1 lost.
- **"It helps it more than chance": missed, in the other direction,** as in J15. Its gain in ever coming within
  range is 0.100 smaller than that of random presses (interval −0.175 to −0.025).
- **"The memory keeps turning time into progress": missed.** 7 pairs gained and 2 lost from 30 to 90 seconds; most
  of its gain comes by 30 seconds.
- **At 90 seconds the memory leads the first planner by 0.150** (0.042 to 0.258), by 0.250 on starts of 256 units
  or more (48 pairs) and by 0.083, not clear of zero, on nearer ones.
- **Reading:** time is a small part of the limit. Nine times the time takes the first planner from 0.383 to 0.458.
- **Limits:** the same goals with more time, not farther goals; one run; three training maps; pairs used before.

## What the project shows

- **Frozen self-supervised features are enough for a short-range world model** on consumer hardware, without
  rendering pixels and without reward.
- **Distance to a goal image in that feature space is a local signal.** It does not order actions toward a goal
  at range, even one in a clear line of sight. At the 16-tic horizon nothing tried in its place did better: a trained head on
  the same pair of frames (worse), a learned steps-to-goal cost (J12, J13), an encoder trained on Doom (J8, J10, J14), a
  sharper picture (J11) or a comparison that tolerates turns (J16). Three times the time did not help either (J15; nine
  times gains 0.075, J21). Along walks that reach their goal the cost is nearly flat until the goal is close.
- **With a perfect simulator and 16 tics of look-ahead, a picture cost reaches the goal about 0.4 of the time** (0.386 for DINOv2 over
  500 pairs, J14) against 0.88 for true position, and about one time in six from 256 units or more.
- **At the 16-tic horizon the learned model costs little or nothing under the plain cost.** With the same cost it is 0.338 against
  the engine's 0.376 on the same 340 pairs (−0.038, interval −0.082 to 0.009), and 0.400 against 0.400 on J3's
  120. On MAP04/06 a gap remains on those pairs (−0.069, interval −0.131 to −0.006, 160 pairs); with J3's 40
  added it is −0.040 (−0.095 to 0.015).
- **The oracle arms were the most useful instrument.** Running the planner on the engine's own rollouts
  separated the model's error from the cost's, for the price of two more arms.
- **A picture cost only works near the goal, so the planner must look far enough ahead to get near it, and the learned
  model cannot.** With the engine as the model, a trained picture cost over 128 tics scores 0.683 against 0.833 for true
  pose. With `pred2` it scores 0.233, below the 16-tic planner's 0.333 (J5). So at half a second the limit is the
  cost, and at 3.7 seconds it is mostly the model. A predictor trained for long rollouts was not tried.
- **The memory works by reaching far goals.** It turns the problem into graph search plus short-range control: +0.193 on
  starts of 256 units or more and nothing on nearer ones (J4). It depends on recorded positions:
  with places joined by picture and time it falls below the first planner (J18). It turns
  more time into more success (0.44 at 10 seconds, 0.57 at 30, 0.61 at 90), which the first planner does only
  slightly (0.38, 0.40 and 0.46; J21).
- **Dropping the search did not help.** A proposer with an inverse model passed its checks on recorded walks
  and reached 0.107 in the game (J19).

## Limits of the evidence

- **A fault in the stored latents affected every learned arm until 2026-12-18** (see "The fault in the stored latents"). The
  rebuild kept the frozen settings chosen with the faulty models, ran on test pairs already used, and is one
  seed, so the corrected figures share those limits.
- **One seed** of each network, except the two H-JEPA models, which had a second (J10 part B); one machine,
  three training maps.
- **The stages after the close ran published models below their published sizes:** 96 × 128 where the papers
  use 224, short training, planner settings untuned or cut down. Training the four-room model from scratch
  on this Mac (J10 part A2) was not run, so only the published checkpoints, not the training, were
  reproduced here.
- **Only one way of setting the goal was tested:** closeness to a goal image. Nothing here bears on reward- or
  value-based planning over the same kind of world model.
- **The line-of-sight reading is after the fact** and was not registered. Nor were the readings in `results/reread.json`,
  added on 2026-12-30 after an outside review of the published repository.
- **The long-horizon result is thin:** one run on 60 development pairs, with a cost trained on position labels from the
  same three maps (J5).
- **The two sets of test pairs are not independent.** They share no start frame, but on MAP01–03 34 % of the second set
  start within a second of a pair in the first (J4).
- **The tests cannot be rerun from the public repository,** which has the pairs and the results but not the trained
  weights.
- **"The cost is the limit" is a reading at the 16-tic horizon.** It rests on the gap between the two engine
  arms (+0.492, interval 0.400 to 0.583), not on J3's registered rule, which needed the latent engine arm to
  fall under 0.25. The engine's gain over the learned predictor is 0.000 (−0.083 to +0.083) on those pairs. The engine arms
  idle 2 tics at each replan. At 128 tics the learned model is the larger limit (J5).
- **The success rule matters.** Under "within range at any time", the planner scores 0.457 and random actions
  0.227, against 0.383 and 0.023 at the last tic.
- **The beyond-512 figures rest on 44 pairs** (12 in the engine arms).
- **J4 ran a third design** after its second was registered as the last; the notebook gives the reasoning.
- **The git history shows registration before reading from J1 onward.** For J2a and J1a the pass lines and the
  first results are in the same commit, and the chip was chosen on numbers measured beside other jobs.
- **Statements about other people's work** come from reading papers, abstracts and code, and may be wrong in
  detail. The one published result reproduced here is the four-room score of the authors' own checkpoints
  (J10 part A1); no model was retrained to reproduce a result. J8, J9, J10 and J12 run published code on
  Doom as ports, with the limits given in their sections.
- **The DINOv2 weights were loaded into a ViT written here;** it differs from Meta's code only by the
  position-embedding offset (J8). The V-JEPA 2.1 port was not checked.
- **No monsters** in any planning run, and the player could not die.
- **Design 3 departed from its registration** in two ways, both logged before its test run: the arrival
  comparator is a trained head, and only one goal candidate was used.
- **Held-out maps were never played,** so nothing here is a claim about them.
