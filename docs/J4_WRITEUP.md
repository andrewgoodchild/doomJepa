# J4 write-up: a better cost for the latent planner (2026-11-15)

J4 asked whether the J3 planner's limit, its cost, could be lifted. It ran three registered designs
(`docs/PREREG.md`). The second was registered as J4's last run; a third was then registered and run, on the reasoning that a weak reading is not a fail (`docs/LAB_NOTEBOOK.md`). The result is one failed run and two weak readings.
Every number is from the one Mac (M5 Max, 64 GB); the full log is `docs/LAB_NOTEBOOK.md`.

> **Correction, 2026-12-18.** The numbers below are as first reported. The networks behind them were trained on
> faulty latents; the runs were repeated and the corrected figures are in the "Correction" section of
> `docs/WRITEUP.md`. In short: arm A 0.383 (was 0.330), arm D 0.473 (was 0.420) with D minus A still +0.090; on
> the second test D minus A is +0.037 (−0.027 to 0.100), where +0.150 was reported, and E minus A is +0.077
> (0.010 to 0.140).

## Where J4 started (J3, `results/j3_test_summary.json`)

The planner is CEM over 13 primitives (64 samples, 3 iterations, 4 steps of 4 tics, replan every 8 tics) on the
`pred2` predictor over frozen DINOv2 latents. Success is being within 64 units and 30° of the goal pose at the last
of 350 tics.

| Arm, MAP01–03, 300 pairs | At goal at last tic |
|---|---|
| Random actions | 0.023 |
| A: latent distance cost | 0.330 |
| B: trained cost head | 0.330 |
| Latent-distance cost on true engine rollouts (120 pairs) | 0.400 |
| Pose cost on true engine rollouts (120 pairs) | 0.892 |
| Replay of the recorded actions | 0.753 |

The predictor was not the limit: with perfect rollouts the latent cost reached only 0.400. Success fell with start
distance (A: 0.457 under 256 units, 0.239 at 256–512, 0.045 beyond).

## Design 1: a cost trained on the planner's own choice — failed

Head C was trained on "what-if" sets (16 true branches from a saved engine state) with regression and pairwise
ranking. The gate was per-situation Spearman rank against the true end poses (`results/j4_gate.json`).

| Cost on predicted latents | Spearman |
|---|---|
| A: latent distance | 0.143 |
| B | 0.232 |
| C | 0.212 |

C minus B was −0.020 (−0.054 to 0.013). For goals more than 4 units of pose distance away all three were near
zero (0.06 / 0.12 / 0.08). None of the three single-frame costs tested ranks actions toward a far goal; no planner run was made.

## Design 2: subgoals from a memory of the map — weak

Arm D keeps about 36,000 pose-labelled frames per map, finds the current and goal places by latent distance, routes
between them by Dijkstra and hands the planner a subgoal 24 tics along the route, idling when the route is short.

| MAP01–03, 300 pairs | A | D | D minus A (95 % interval) |
|---|---|---|---|
| J3 test pairs (`results/j4_test_summary.json`) | 0.330 | 0.420 | +0.090 (0.023 to 0.157) |
| New test pairs (`results/j4_test2_summary.json`) | 0.293 | 0.443 | +0.150 (0.077 to 0.223) |

The line was 0.50. The gain is all on far starts (new pairs, D / A: 0.465 / 0.407 under 256 units, 0.453 / 0.168
at 256–512, 0.303 / 0.061 beyond), and it replicated on pairs that had not informed the design.

## Design 3: arriving and staying — weak, and no better than design 2

Arm E adds a trained arrival comparator to D: stop when it reads below 0.40, release above 0.55. On 300 new
MAP01–03 pairs E scored 0.437 against A 0.293 (E minus A +0.143, 0.073 to 0.213) and D 0.443 (E minus D −0.007,
−0.037 to 0.023). The development gain of 0.033 was noise. Two departures from the registration were logged before
the test run: the comparator is a new trained head, and only one goal candidate was used.

## What limits arms D and E

- **Finding the goal's place:** right on 0.75 of pairs; success is 0.51–0.52 when found and 0.21–0.23 when not.
- **Staying:** 57–60 of 300 episodes come within the success test and are elsewhere at the last tic (ever within
  0.63–0.64).
- **Maps outside training:** on MAP04/06 the memory hurts: E 0.170 and D 0.160 against A 0.245 on the new pairs
  (D minus A −0.085, −0.160 to −0.010), and D 0.145 against A 0.210 on the old ones.
- **Planning call:** 205 ms median, 206 p95 for E alone on the GPU (A 168 ms in J3), under the 250 ms budget.

## Reading

- A map memory with routing lifts the latent planner from about 0.30 to about 0.44 on maps it has recordings of,
  by making far goals reachable. That is the stage's one replicated positive result.
- It does not reach the 0.50 line, a better arrival rule does not move it, and it does not transfer to MAP04/06.
- The memory needs pose-labelled recordings of the map, so it is a navigation aid for known maps, not a route to
  playing unseen levels. The long-range signal has to be learned (a value or reach estimate), which this design of
  frozen latents plus a short-horizon planner does not provide.
- By the registration J4 is closed. Any further work on value or reward heads is a new stage or a new project and
  needs its own pre-registration.
