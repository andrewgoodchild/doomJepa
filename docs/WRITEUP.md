# doomJepa: project write-up (2026-11-17)

The project asked whether an action-conditioned world model on frozen image features can plan in Freedoom on one
Mac, inside a real-time budget. It ran from 2026-11-10 to 2026-11-16. Every stage was pre-registered
(`docs/PREREG.md`); the day-by-day record, with the mistakes, is `docs/LAB_NOTEBOOK.md`. Every number is from one
Mac Studio (M5 Max, 64 GB).

## Summary

- **The world model works.** A predictor on frozen DINOv2 latents learns where actions lead and plans in 162 ms.
- **The planner works at short range only.** It reaches a goal image on 0.33 of pairs against 0.02 for random
  actions, and on 0.05 when the goal is more than 512 units away.
- **The cost is the limit.** With the real engine as the model, latent distance reaches 0.40 and a pose cost 0.89.
- **A map memory helps on known maps.** Routing over remembered frames lifts success to about 0.44, replicated on
  fresh pairs, and hurts on maps the predictor was not trained on.
- **Nothing here plays Doom.** The next step needs reward and value, which is a different project.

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
size, and its compiles took 5–19 minutes a graph. The planner moved to the GPU at 48 tokens and 4-tic steps.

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
- **Planning call:** 168 ms.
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

Added 2026-11-18. The project was reopened to test whether planning over a longer horizon, in 16-tic macro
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

- **The horizon is a real limit, with a perfect model.** Head B gains 0.167 (0.033 to 0.300) from 32 to 128
  tics of engine rollout. Raw latent distance gains nothing (0.267).
- **A learned model loses that gain and more.** The longer the learned rollout, the worse the planner. The
  16-tic predictor beats copy-last on recorded data (0.72 to 0.78 against 1.29 to 1.86) but depends little on
  the action (0.80 to 0.92 with shuffled actions), and a planner needs exactly that dependence.
- **Stop rule:** gate 3's line was arm A's score; 0.050 is under it, so J5 ended with no test run.
- **Encoder check:** V-JEPA 2.1 ViT-B/16, ported here and not verified against Meta's code, matched DINOv2 as a
  cost (0.703 against 0.700 agreement) and under a trained head (far band 0.556 against 0.561), and was much
  better at recognising a place (recall 0.539 against 0.216). DINOv3 was not tested.
- **Not tried:** a top level that hands subgoal latents to the low level, a top predictor trained on held macro
  actions, and more than one seed of the top predictor.

## What the project shows

- **Frozen self-supervised features are enough for a short-range world model** on consumer hardware, without
  rendering pixels and without reward.
- **Distance to a goal image in that feature space is a local signal.** It does not order actions toward a goal
  that is out of view, and a trained head on the same pair of frames does not fix that.
- **The oracle arms were the most useful instrument.** Running the planner on the engine's own rollouts
  separated the model's error from the cost's, for the price of two more arms.
- **A longer horizon needs a better model, not only a better cost.** With the engine as the model the planner
  gains from 128 tics; with either learned predictor it falls below the 16-tic planner (J5).
- **The memory result is real but narrow.** It turns the problem into graph search plus short-range control, and
  it depends on having recordings of the map.

## Limits of the evidence

- **One seed** of each network, one machine, three training maps.
- **The DINOv2 weights were loaded into a ViT written here;** the features were not checked against Meta's code.
- **No monsters** in any planning run, and the player could not die.
- **Design 3 departed from its registration** in two ways, both logged before its test run: the arrival
  comparator is a trained head, and only one goal candidate was used.
- **Held-out maps were never played,** so nothing here is a claim about them.
