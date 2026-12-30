# Appendix to the write-up: the stage results as first reported

These sections of `docs/WRITEUP.md` are kept word for word as they stood before 2026-12-30. **Their numbers for the
learned arms are superseded:** the networks behind them were trained on faulty latents (see "The fault in the stored
latents" in `docs/WRITEUP.md`), and some of their readings with them. They are here so that the change can be checked.
The old result files are in `results/scrambled/`.

## Old and new, line by line

| Stage | Line or figure | As first reported | Corrected | Reading |
|---|---|---|---|---|
| J1 | probe on `pred2`, 8 tics | 0.573 | 0.535 | passed, passes |
| J3 | head B's gate | 0.838 | 0.834 | passed, passes |
| J3 | arm A, 300 MAP01–03 pairs | 0.330 | 0.383 | passed, passes |
| J3 | arm A, 200 MAP04/06 pairs ("generalises") | 0.210 | 0.305 | failed, now holds |
| J3 | arm B minus arm A, MAP01–03 | 0.000 (−0.063 to 0.063) | −0.073 (−0.133 to −0.013) | B does not help; it is now worse |
| J3 | engine minus learned model, same cost, 120 pairs | +0.075 (−0.008 to 0.158) | 0.000 (−0.083 to 0.083) | |
| J3 | the same on J14's 340 pairs | +0.100 (0.047 to 0.153) | +0.038 (−0.009 to 0.082) | |
| J4, design 1 | head C's gate | fail | fail | |
| J4, design 2 | arm D; D minus A | 0.420; +0.090 (0.023 to 0.157) | 0.473; +0.090 (0.023 to 0.157) | weak, weak |
| J4, design 3 | arm E; E minus A (new pairs) | 0.437; +0.143 (0.073 to 0.213) | 0.457; +0.077 (0.010 to 0.140) | weak, weak |
| J4 | D minus A on the new pairs (no line) | +0.150 (0.077 to 0.220) | +0.037 (−0.027 to 0.100) | the replication is lost |
| J4 | E minus D on the new pairs (no line) | −0.007 (−0.037 to 0.023) | +0.040 (0.007 to 0.077) | the arrival rule now adds |
| J4 | D minus A, MAP04/06, first test | −0.065 (−0.135 to 0.005) | −0.140 (−0.215 to −0.065) | |
| J5 | gate 1, engine, head B, mean of 8 steps | 0.583 | 0.683 | between the lines, now at least 0.60 |
| J5 | gate 2, `pred2` rolled long | 0.150 | 0.233 | failed, fails |
| J5 | gate 3, `top1` | 0.050 | 0.050 | failed, fails |
| J5 | action check, `pred2`: true action ranked first of 42 | 0.117 | 0.450 | |
| J6 | probe cost with the engine | 0.200 | 0.192 | the features are the limit, as before |
| J7 | E1, hand-off 2 and 4 steps ahead | 0.150, 0.317 | 0.300, 0.200 | at most 0.35, as before |
| J7 | E2, `top2` at gate 3 | 0.050 | 0.133 | failed, fails |
| J7 | E3, `top1` and `top2` as top level | 0.050, 0.050 | 0.033, 0.017 | failed, fails |
| J8 T1 | search 50 times larger, last-step cost; minus arm A | 0.417; +0.117 (−0.017 to 0.250) | 0.367; +0.033 (−0.083 to 0.150) | not shown, as before |
| J8 T1 | the same with the cost averaged over steps | 0.067 | 0.383 | "clearly worse" is withdrawn |
| Line of sight | arm A: clear, wall, door, ledge | 0.402, 0.098, 0.000, 0.091 | 0.436, 0.171, 0.143, 0.364 | |
| J15 | arm A, 1,050 tics minus 350 | −0.017 (−0.083 to 0.050) | +0.017 (−0.042 to 0.075) | failed, fails |
| J15 | arm D, 1,050 tics minus 350 | +0.108 (0.050 to 0.175) | +0.125 (0.067 to 0.183) | held, holds |
| J15 | arm A and arm D at 1,050 tics | 0.283, 0.550 | 0.400, 0.567 | |
| Shift cost, offline | shifted against plain, pick success | 0.774 against 0.535 | 0.818 against 0.792 | its line still holds (+0.026, 0.012 to 0.041); J16 unaffected |

- **Development pairs.** Arm A on the 120 part-a pairs: 0.342 before, 0.383 now. Arm D with the frozen
  settings: 0.475 before, 0.442 now. The settings were chosen with the faulty models and were not chosen again.
- **Latency:** measured again on the rebuilt `pred2` on 2026-12-30 with nothing else busy: 162 ms, as before.
- **Not repeated:** `pred1`, and the development runs that chose the frozen settings.
- **Incidents during the rebuild,** all in the notebook: the predictor's first training run was killed by
  another project's process clean-up and restarted; two arms exported the same Core ML package at once and one
  failed (the export now takes a lock); Homebrew removed the Python the environment points at, so the second
  half ran on 3.13.18 where the first ran on 3.13.16; and the first J15 rerun resumed the old files and was
  run again. Two sets of runs missing from R1's list (the development-pair arms and J8 T1) were added after
  the rebuilt results had been seen.
- **Predictions made before the rebuild:** arm A 0.34–0.40 (0.383, inside); arm D 0.44–0.52 (0.473, inside);
  arm B 0.36–0.45 (0.310, wrong, and in the wrong direction); J5's conclusion to survive (it did).

## J1a: is the frozen latent usable? — cost check pass, probe weak

- **Cost check:** latent distance agrees with pose distance on 0.68–0.72 of triplets (line 0.65) against 0.62 for
  pixel error, and 0.69–0.70 on MAP04/06 (`results/j1a_stage1.json`).
- **Displacement probe:** weak. The registered readout was the weak part: an attention readout, run afterwards as
  exploration, recovers 8-tic displacement to 10–15 units against 31–42 for copy-last.

## J1: does the predictor know where an action leads? — one fail, one pass

| Line (MAP01–03, part b) | `pred1` | `pred2` | Line |
|---|---|---|---|
| Position error at 8 tics, as a share of copy-last | 1.005 | 0.57 | at most 0.65 |
| Sources below physics dead reckoning | 0 of 6 | 5 of 6 | at least 4 |
| Error at 16 tics chained, share of copy-last | 0.97 | 0.575 | at most 0.75 |
| Error with actions shuffled, ratio | 1.07 | 1.73 | at least 1.5 |

- **`pred1` failed** because it trained in half precision without gradient scaling and its activations
  overflowed. It was counted as failed run one and not excused.
- **`pred2`** is the same model in float32. On MAP04/06 it beats every baseline but misses two lines (0.74 of
  copy-last, shuffled ratio 1.34), so "generalises" was not earned.

## J2: does the trained planner fit the budget? — pass

One planning call takes 162 ms median and p95 as fp16 Core ML on the GPU, against 127 ms for the engine itself
(`results/j2_pred2.json`). The fp16 costs rank action sequences as float32 does (rank correlation 0.9999). Beside
other GPU work the call took 275 ms, so the budget holds only on a free GPU.

## J3: goal reaching in the real engine — pass on its line, far below the ceilings

An episode starts at one recorded pose and is shown the frame of another, 70–175 tics later in the same
recording. Success is being within 64 units and 30° of the goal at the last of 350 tics
(`results/j3_test_summary.json`; 300 pairs on MAP01–03; the line was 0.25 with the interval above random).

| Arm | MAP01–03 | MAP04/06 |
|---|---|---|
| Random actions | 0.023 | 0.025 |
| A: latent-distance cost | 0.330 | 0.210 |
| B: trained cost head | 0.330 | 0.170 |
| Replay of the recorded actions | 0.753 | |
| Latent-distance cost on engine rollouts (oracle subset) | 0.400 | 0.25 |
| Pose cost on engine rollouts (oracle subset) | 0.892 | 0.85 |

- **A against random:** +0.307 (95 % interval 0.250 to 0.363). **B against A:** 0.000 (−0.060 to 0.063).
- **By start distance (A / B):** under 256 units 0.457 / 0.421; 256–512 0.239 / 0.283; beyond 0.045 / 0.091.
- **Planning call:** 168 ms (the median over episodes of each episode's median).
- **Reading:** replacing the learned model with the engine moves success from 0.33 to 0.40; replacing the cost
  moves it to 0.89. The cost is the limit.
- **Faults found during the run:** a use press on an exit switch ends the engine's episode and crashed two arms.
  Leaving the level was then counted as a failure and the affected arms were rerun; the reruns matched.

## J4: a better cost — one failed run, two weak readings

Details are in `docs/J4_WRITEUP.md`.

| Design | Idea | Reading |
|---|---|---|
| 1 | A cost head trained to rank the planner's own candidate rollouts | Fail at its gate: no better than head B, and near zero for far goals |
| 2 | A pose-labelled memory of the map, routes over it, nearby subgoals | Weak: 0.420 against 0.330 (line 0.50) |
| 3 | Design 2 plus a trained "have I arrived" comparator, on new pairs | Weak: 0.437 against 0.293, and no better than design 2 (0.443) |

- **Replication:** design 2's gain over arm A was +0.090 on the J3 pairs and +0.150 on 300 new pairs.
- **Far starts:** beyond 512 units design 2 reaches 0.30–0.32 against 0.05–0.06 for arm A.
- **Other maps:** on MAP04/06 the memory arms score 0.145–0.170 against 0.210–0.245 for arm A.

## J5: a hierarchy (H-JEPA) — ended at its gates, no registered run

Written up 2026-11-18; registered and run on 2026-11-17. The project was reopened to test whether planning over a longer horizon, in 16-tic macro
steps, reaches goals the 16-tic planner cannot. The design was a top level planning 128 tics ahead over a
low level, with only learned networks at play time. It was developed in gates on 60 development pairs.

| Planner over 128 tics (8 macro steps), cost head B | At goal |
|---|---|
| Gate 1: the engine as the model, pose cost (ceiling of the search) | 0.833 |
| Gate 1: the engine as the model | 0.583 |
| Gate 1: the engine as the model, 32 tics only | 0.417 |
| Gate 2: the 4-tic predictor rolled 32 steps | 0.150 |
| Gate 3: a predictor trained with a 16-tic step, rolled 8 steps | 0.050 |
| Arm D on the same pairs (memory and subgoals) | 0.433 |
| Arm A on the same pairs (16-tic planner) | 0.300 |

- **The horizon looks like a limit, with a perfect model.** Head B gains 0.167 (0.033 to 0.300) from 32 to 128
  tics of engine rollout. 0.583 is just under the 0.60 registered for "the horizon was a limit", so the gate
  read "between" and going on was a judgement. Raw latent distance scored 0.267 at 128 tics, but only with
  the cost averaged over the steps, a reading J8 later found to hurt the latent cost, so that number says little.
- **A learned model loses that gain and more.** The longer the learned rollout, the worse the planner. The
  16-tic top predictor (`top1`, not the 4-tic predictor of J1, whose error rises 1.73 times with shuffled
  actions) beats copy-last on recorded data (0.72 to 0.78 against 1.29 to 1.86) but depends little on the
  action (0.80 to 0.92 with shuffled actions), and a planner needs exactly that dependence.
- **Stop rule:** gate 3's line was arm A's score; 0.050 is under it, so J5 ended with no test run.
- **Encoder check:** V-JEPA 2.1 ViT-B/16, ported here and not verified against Meta's code, matched DINOv2 as a
  cost (0.703 against 0.700 agreement) and under a trained head (far band 0.556 against 0.561), and was much
  better at recognising a place (recall 0.539 against 0.216). DINOv3 was not tested.
- **Not tried in J5:** a top level that hands subgoal latents to the low level (built later, in J7), a top
  predictor trained on held macro actions, and more than one seed of the top predictor.

## J6: is it the features or the cost? — the features, as one probe reads them

Read 2026-11-18. A probe was trained to read the absolute pose (x, y and angle) from one frame's frozen
latents and the map's identity. The planning cost is the pose distance between the probe's reading of a
predicted frame and its reading of the goal image, on J3's 120 pairs.

| Arm (120 pairs) | At goal |
|---|---|
| Pose cost on the engine's rollouts | 0.892 |
| Latent distance on the engine's rollouts | 0.400 |
| Arm A (latent distance, `pred2`) | 0.325 |
| Probe cost on the engine's rollouts | 0.200 |
| Probe cost on `pred2` | 0.158 |

- **Reading:** the line was 0.50 on the engine's rollouts. At 0.200 the probe is worse than plain latent
  distance, so the pose is not there to be read from the frozen features by this probe.
- **Caveat:** this is one probe design, and it is weak: its median position error is 112 units against a
  64-unit goal radius. The result says this probe is a poor cost, not that no probe could work.
- **The 0.330 coincidence:** in J3 the latent cost and the trained head both scored 0.330. That is chance:
  each succeeded on 99 of the 300 pairs, with only 54 in common.

## J7: a top level that hands subgoals down — the hand-off loses the gain

The design of H-JEPA (LeCun 2022) and of HWM (`kevinghst/HWM_PLDM`): a top level plans in 16-tic steps and hands
the first subgoal latent to the 16-tic planner. Run on the 60 development pairs.

| Arm (60 pairs) | At goal |
|---|---|
| The engine plans 128 tics directly (J5 gate 1) | 0.583 |
| Arm D (memory and subgoals) | 0.433 |
| Engine top level, subgoal 4 steps ahead, handed to the low level | 0.317 |
| Arm A | 0.300 |
| Engine top level, subgoal 2 steps ahead, handed to the low level | 0.150 |
| Learned top level (`top1`), handed to the low level | 0.050 |
| Learned top level with an inverse-dynamics loss (`top2`), handed down | 0.050 |

- **Even a perfect top level loses its gain at the hand-off.** The line was 0.35; both engine-top arms are
  under it. The low level cannot reach a subgoal image any better than it reaches a goal image.
- **An inverse-dynamics loss did not make the top predictor use its actions.** `top2` (weight 1.0, 12,000
  steps) ranked the true macro action first of 42 on 0.067 of checks, against 0.100 for `top1`, 0.117 for
  `pred2` and 0.024 by chance. That is 4, 6 and 7 hits of 60, so this check cannot tell the three apart.
  Half the training sources are random-action recordings, where the action is the only thing to learn from.
- **No test run:** both learned arms missed their gates, so J5's registered test was not run.

## J8: the published code on Doom

Meta's DINOv2 code and five public JEPA planning codebases were fetched on 2026-11-18 (commits in the notebook)
and read in detail. Five tests were registered.

- **Fidelity:** the DINOv2 port agrees exactly with Meta's code when Meta's position-embedding offset is 0, and
  to a mean cosine of 0.998 at Meta's default of 0.1 (`results/j6_fidelity.json`). Nothing was re-encoded.
- **T1, a search near the published budget (320 samples, 30 iterations; the papers use 300):** not shown to
  be the limit. With the engine as the model it scores 0.333 against 0.367 for 64 × 3 on the same 60 test pairs
  (difference −0.033, interval −0.133 to +0.067). With `pred2` on 60 development pairs it scores 0.417 against
  0.300 (interval −0.017 to +0.250), which leans positive and does not clear zero. Averaging the cost over the rollout's steps is much worse (0.067).
- **T2, LeWM trained end to end on these recordings** (ViT-tiny from scratch, one latent of 192 numbers, 6
  epochs, through H-JEPA's code with the changes in `docs/j8/hjepa_mac.diff`): a better cost on recorded frames
  than frozen DINOv2. Agreement 0.760 against 0.700, far band 0.651 against 0.564 (line 0.65, met by 0.001),
  place recall 0.319 against 0.216.
- **T3, the same with an inverse-dynamics loss** (EB-JEPA's code reports its planner falling from 97 % to 1 % without
  one, as read from that repository): far band 0.588, a miss. Its predictor depends on the action far more than T2's (one-step error 0.058
  with the true action against 0.141 shuffled; T2's were 0.026 and 0.030).
- **T4, planning with the trained model:** a miss. On the 60 pairs T2 reaches 0.033 with either search and T3
  0.083 and 0.067 (an arm added after T3's reading), against 0.300 for arm A. All four intervals are wholly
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

| Registered run | Success | Ever within | Minus arm A (0.300), 95 % interval |
|---|---|---|---|
| 1. Flat planner, LeWM | 0.083 | 0.233 | −0.217 (−0.350 to −0.100) |
| 2. Flat planner, LeWM with inverse dynamics | 0.017 | 0.200 | −0.283 (−0.400 to −0.183) |
| 3. Two-level planner, two-level model | 0.067 | 0.133 | −0.233 (−0.367 to −0.117) |
| 4. Level 1 of the two-level model, planned flat | 0.050 | 0.100 | −0.250 (−0.383 to −0.133) |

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
| Clear | 234 | 0.402 |
| A wall | 41 | 0.098 |
| A closed door | 14 | 0.000 |
| A ledge | 11 | 0.091 |

- **With a clear line:** 0.507 under 256 units (144 pairs) and 0.233 beyond (90 pairs).
- **Clear share by distance:** 0.97 under 128 units, 0.79 at 128–256, 0.77 at 256–512, 0.43 beyond.
- **Goal within the 90° view at the start:** 35 % of pairs; clear and in view, 0.430 (79 pairs).
- **Limits:** the line is to the goal's position, not to what the goal image shows; objects are not modelled;
  the split by sight was chosen after the results, so it describes them and tests nothing.

## J15: three times the time — the memory gains, the first planner does not (added 2026-12-11)

Every planning test had given the agent 350 tics (10 seconds). The author asked whether that was enough time
to find the goal. Registered in `docs/PREREG.md` before any episode; nothing was trained or tuned. Each
episode ran 1,050 tics (30 seconds) and also recorded what its result would have been at tics 350 and 700, so
the three lengths come from the same run. 120 test pairs on MAP01–03 (`results/j15.json`).

| Success at the last tic | 10 s | 20 s | 30 s | 30 s minus 10 s (interval) |
|---|---|---|---|---|
| First planner (arm A) | 0.300 | 0.267 | 0.283 | −0.017 (−0.083 to 0.050) |
| Map memory (arm D) | 0.442 | 0.517 | 0.550 | +0.108 (0.050 to 0.175) |
| Random presses | 0.033 | 0.000 | 0.008 | −0.025 (−0.067 to 0.008) |

| Ever within range | 10 s | 20 s | 30 s | 30 s minus 10 s (interval) |
|---|---|---|---|---|
| First planner (arm A) | 0.433 | 0.475 | 0.483 | +0.050 (0.017 to 0.092) |
| Map memory (arm D) | 0.667 | 0.742 | 0.742 | +0.075 (0.033 to 0.125) |
| Random presses | 0.233 | 0.308 | 0.375 | +0.142 (0.083 to 0.208) |

- **"More time helps the first planner": missed.** Its success did not rise (−0.017).
- **"More time helps it more than chance": missed, in the other direction.** Its gain in ever coming within
  range was 0.092 smaller than the gain of random presses (interval −0.167 to −0.017). Random presses keep
  wandering into new places; the planner mostly stays where the cost has put it.
- **"The memory turns time into progress": passed.** The map memory rose from 0.442 to 0.550, and at 30
  seconds it is 0.267 above the first planner (0.158 to 0.375). Most of the gain came by 20 seconds.
- **By start distance:** the memory gained 0.111 under 256 units and 0.104 from 256 units or more. The first
  planner fell 0.069 under 256 units and rose 0.062 beyond, neither with an interval clear of zero.
- **Arriving and leaving persists:** at 30 seconds the first planner had been within range in 0.483 of
  episodes and ended there in 0.283; the memory 0.742 and 0.550.
- **Against what I wrote beforehand:** the first planner staying flat and the memory gaining were as expected.
  I expected ever-within-range to rise about equally for the planner and random presses, and random rose
  more; I expected the memory's gain mostly on far goals, and it was the same near and far.
- **Repeat check:** tic 350 of these runs gave the same outcome as the stored 10-second runs on 0.875 of
  pairs for the first planner (0.300 here, 0.325 then) and 0.925 for the memory (0.442 here, 0.433 then).
- **Limits:** the same goals with more time, not farther goals; one run; three training maps; the memory's
  settings were tuned at 10 seconds.

## J16, the offline paragraph

- **Offline, on recorded frames (`results/shiftcost.json`), it looked strong.** Among frames 8 to 100 tics
  from a goal frame in the same recording, the lowest-cost frame was inside the success test for 0.774 of 774
  goals, against 0.535 for the plain cost: +0.239 (0.205 to 0.273). A graded form that penalises the shift
  did worse than the pure shift at every weight tried. Checks made after the result showed the gain needed
  the wide shifts, but did not show that the chosen shift follows the heading error (correlation −0.04).
