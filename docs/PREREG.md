# Pre-registration

Pass lines and readings, written before each run. Changes made after seeing results go in `docs/LAB_NOTEBOOK.md`.

**Who did what.** Most of the experiments here were done by Claude, an AI model, working on long tasks: reading
a research paper or its published code, turning it into an experiment on Doom, writing the entry below with its
pass lines, writing the code, running the jobs and writing up the result. Claude also proposed most of the next
steps. The author set the question and the rules (development maps only, no hosted models, pass lines before
each run) and approved, redirected or stopped what was proposed, often with no more than a go-ahead. The first
results were weak; after that the author kept the project on the back burner, mainly to see what would happen
if it simply kept going. The author did not review each entry line by line, so the wording is Claude's.
"The assistant" in these documents means Claude. On 2026-12-05, preparing the repository for release, the
per-entry status lines were reworded to say this once here; no question, pass line, reading or "seen before
writing" statement was changed (logged in the notebook under that date).

## J2a: does the planner fit the Neural Engine? Untrained weights (written 2026-11-10, before any measured run)

**Status of this entry:** written from the draft line in `docs/PROPOSAL.md`. One smoke test was seen before writing (see the notebook, 2026-11-10); it is the reason the ANE-layout variant is
in the grid.

**Why now:** latency does not depend on the weights, so the planning budget can be measured before anything is
trained. The result decides the token count and step size that J1's predictor is trained with.

**What is measured:** one planning call = encode the current frame (1 encoder call) + 3 CEM iterations of 64 sampled
action sequences over a 16-tic horizon, with the action sampling and elite refit in numpy and everything else in
Core ML through `coreml_cache`. Wall time, 3 warm-up calls then 30 timed calls (5 if one call takes over 3 s), median
and p95. Also reported per configuration: the encoder call and one rollout call on their own, and the share of
operations Core ML places on the Neural Engine.

**Networks (random weights):** encoder ViT-S/14 with DINOv2's shape (21.6M) on 224x168, 192 tokens; predictor 12
blocks, 384 wide, 6 heads, AdaLN on the action chunk (23.4M), 4 context frames. fp16.

**Grid, fixed in advance (18 configurations x 3 compute units):**

| Factor | Values |
|---|---|
| Tokens per frame | 192 (16x12, no pooling), 48 (8x6), 12 (4x3) |
| Step size | 1 tic (16 predictor steps) or 4 tics (4 steps, action chunk of 4) |
| Graph | `unrolled`: one graph from context and all 64 action sequences to 64 costs; `step`: one predictor step for 64 samples, looped from Python |
| Layout | `plain` (linear layers, [B,S,C]); `ane` (1x1 convolutions, [B,C,1,S], per-head einsum), unrolled only |
| Compute units | CPU_AND_NE (the reading), CPU_AND_GPU and CPU_ONLY (beside it) |

**Trivial baseline beside it:** the time the real engine takes to step the same 3 x 64 x 16 = 3,072 tics (ViZDoom,
MAP01, no save-state restores, so a lower bound on engine-oracle planning).

**Pass line:** median planning call at most 250 ms on CPU_AND_NE; p95 is reported, not gated.

**Readings:**

- **Pass as proposed:** a 192-token, 1-tic configuration meets the line. Arm A can be trained as written.
- **Pass with a smaller model of the world:** only configurations with pooled tokens or 4-tic steps meet it. J1's
  predictor is trained at the largest passing configuration, and the proposal is amended to say so.
- **Fits the Mac, not the ANE:** no configuration meets the line on CPU_AND_NE but one does on CPU_AND_GPU. The ANE
  claim in the proposal's question fails for this predictor size; the decision between a smaller predictor and
  planning on the GPU is the author's.
- **Fail:** nothing meets the line on any compute unit. The planner budget (samples, iterations, horizon) or the
  predictor size has to change before J3 is worth running.

**Conditions:** the machine should be otherwise idle. Every measurement records whether a training process
(`wm.train`) or another heavy process was running; a measurement taken beside one is marked and repeated when quiet.
A configuration that fails to convert, compile or finish within 20 minutes is recorded as failed, not dropped.

**Not covered:** arm B's conv encoder (not designed yet), trained weights (J2 proper repeats the winning
configuration once a predictor exists), and whether a pooled latent still localises the player (J1).

## J1a (stage 1): does the frozen latent carry displacement, and is its distance a usable cost? (written 2026-11-11, before any probe was trained)

**Status of this entry:** the thresholds are the assistant's. Seen
before writing: the model-free baselines on part a (`results/j1_baselines.json`) and a seven-frame sanity check of
the encoder (notebook, 2026-11-11). No probe output and no latent distance against pose had been looked at.

**Latent:** DINOv2 ViT-S/14, frozen, 224x168, patch tokens averaged 2x2 to 48 tokens x 384 (the size J2a fixed).

**Data:** probes train on the training split of the six MAP01–03 sources and are read on test part a (part b stays
unseen for J1 proper) and on all of MAP04 and MAP06 random, recorded 2026-11-11 with the stuck-episode cut and
never trained on. Episodes that never leave a 16-unit box are dropped everywhere.

**1. Displacement probe.** Input: the true latents of a frame and of the frame k tics later, k = 1, 8, 35. Target:
forward, sideways (map units) and turn (degrees) in the first frame's heading.

- **Readout (the reading):** a small head: a shared linear map 384 -> 64 per token, the two frames' tokens joined
  per position, then one hidden layer of 512. A linear probe on the joined latents is reported beside it. This
  departs from the proposal's "linear probe": a linear map of two latents is a sum of two per-frame terms and cannot
  turn a displacement into the player's heading, so its failure would say nothing about the latent.
- **Training:** 6,000 steps of Adam (1e-3, batch 512) per horizon, fixed in advance, no selection on part a.
- **Read on:** 20,000 random starts per source and horizon (fewer if the source has fewer). Mean position error in
  map units and mean angle error in degrees, beside copy-last and both dead reckoners on the same starts, and split
  by whether the physics dead reckoner is wrong by more than 32 units.
- **Pass:** at 35 tics, on every MAP01–03 source, mean position error and mean angle error both at most half of
  copy-last.
- **Stop line (the proposal's):** on any MAP01–03 source the position error at 35 tics is at or above copy-last.
- **Weak:** anything between; continue only with a stated reason.
- **Cross-map, reported not gated:** the same numbers on MAP04 and MAP06. "Transfers" if they also meet the pass
  line; otherwise the probe is map-bound and J1 proper must say so.

**2. Cost check.** Triplets from one episode on part a: a goal frame and two candidate frames each within 175 tics
of it (20,000 triplets per source). Pose distance to the goal is max(position / 64 units, angle / 30 degrees), the
normalised form of J3's success test. The cost is the planner's: mean squared difference of the latents.

- **Measure:** agreement, the share of triplets where the cost ranks the two candidates as pose distance does
  (0.5 is chance), over triplets whose pose distances differ by at least 0.5. Reported overall, for the near band
  (both candidates within pose distance 4) and with the rank correlation of cost and pose distance.
- **Trivial baseline beside it:** the same agreement with pixel mean squared error on the 128x96 frames.
- **Pass:** agreement at least 0.65 on every MAP01–03 source, and above the pixel baseline on their average.
- **Fail (stop):** average agreement below 0.55, or not above the pixel baseline.
- **Weak:** anything between. MAP04 and MAP06 are reported, not gated.

**Readings:** both pass: train the predictor (stage 2). Probe passes, cost weak or failed: the latent knows where
the player is but its distance is a poor cost; J3 needs a learned cost (for example the probe's displacement to the
goal) and the proposal is amended before the predictor is trained. Probe at the stop line: stop, as the proposal
says.

## J1 (stage 2): does the predictor know where an action leads? (written 2026-11-11, before the predictor was trained)

**Status of this entry:** written after J1a; the lines are the assistant's. The author gave the go-ahead after the
J1a report, which proposed reading the probe at 4 and 8 tics and chaining it.
Seen before writing: J1a and its exploration (notebook), a 300-step speed test of the training loop (loss only),
and the normalised latent distance against time gap on 1,500 MAP01 replay training frames (notebook).

**Stated reason for continuing after a weak J1a:** the cost check passed, including on unseen maps, and an
attention readout recovers 8-tic displacement from true latent pairs at 0.27–0.50 of copy-last. The 35-tic pair
probe is dropped as an instrument because it fails on true latents.

**Predictor run `pred1`, fixed in advance:** 12 blocks x 384, AdaLN on a 4-tic action chunk (23.4M), 48 tokens,
four context frames 4 tics apart; rolled four steps from the true context with its own predictions fed back; mean
squared error at every step in per-channel normalised latent space; AdamW 3e-4 with warm-up and cosine decay,
weight decay 0.05, batch 64, 20,000 steps, half precision on the GPU. Training split of MAP01–03 only, stuck
episodes dropped. The last checkpoint is the one read; part a is watched during training, part b is not touched
until the reading.

**Instrument:** two attention readouts (as in the J1a exploration: two layers, 128 wide, 15,000 steps) trained on
*true* latent pairs 4 and 8 tics apart from the training split, then frozen.

**Read on part b of each MAP01–03 source and on MAP04/06 (5,000 random windows per source), mean position error
in map units and mean angle error:**

| Reading | Probe input | Beside it |
|---|---|---|
| 8 tics | (true now, predicted two steps later), 8-tic readout | copy-last, both dead reckoners, the readout on the true pair (ceiling), the predictor with actions shuffled across windows |
| 16 tics, the planner's horizon | four 4-tic readings chained along the rollout (first frame true, then predicted) | the same, with the ceiling chained on true latents |
| 36 tics, reported only | nine 4-tic readings chained (beyond the four steps trained) | the same |

Also reported: normalised latent error per step beside copy-last.

**Pass, on MAP01–03 (all three):**

1. **8 tics:** position error at most 0.65 of copy-last on the average of the six sources, and below the physics
   dead reckoner on at least four of them.
2. **16 tics:** chained position error at most 0.75 of copy-last and at or below the physics dead reckoner, both on
   the average of the six sources.
3. **Actions matter:** the 8-tic position error with shuffled actions is at least 1.5 times the error with the
   real ones.

**Fail (a failed run under the stop rule):** the 8-tic error is at or above copy-last on average, or the
shuffled-action ratio is below 1.1.

**Weak:** anything between. **MAP04/06:** reported; "generalises" if the three lines also hold there.

## J1, second run `pred2` (written 2026-11-11 after `pred1` failed, before `pred2` was launched)

**Status of this entry:** the author agreed (2026-11-11) to the recommendation
to count `pred1` as a failed run, keep the lines as written and launch `pred2` as drafted. Seen before writing: the failed `pred1` reading on part b (so part b of
MAP01–03 has been read once, with 5,000 windows per source), the float16 overflow diagnosis, and the float32
exploration to step 6,000 on part a (notebook). Because the exploration is the same configuration and seed, its
first 6,000 steps are in effect a preview of this run on part a.

**One change from `pred1`:** training in float32 (`--float32`). Model, data, schedule, 20,000 steps, seed,
instrument (the same two frozen readouts), windows and readings are as registered for `pred1`.

**Pass, fail and weak lines:** unchanged from the J1 entry above. The last checkpoint is the one read, in float32,
on part b and MAP04/06.

**Stop rule:** `pred1` counts, so this is the second and last run on this stage.

## J2 (trained weights): does the planner fit the budget on the GPU, and does Core ML compute the same costs? (written 2026-11-12, before any export of `pred2`)

**Status of this entry:** the lines are the assistant's; the latency
line is the proposal's. Seen before writing: J2a (random weights: 162 ms on CPU_AND_GPU for this configuration) and
the float16 overflow that broke `pred1`'s training, which is the reason a fidelity check is added.

**Networks:** the DINOv2 encoder with its weights (pooled to 48 tokens) and `pred2`'s last checkpoint as one
unrolled graph of four 4-tic steps for 64 action sequences, each exported twice (fp16 and fp32 ML programs), loaded
through `coreml_cache` on CPU_AND_GPU. CPU_AND_NE is measured beside it for fp16.

**Latency:** one planning call as in J2a (1 encoder call + 3 CEM iterations x 64 samples x 16 tics), 3 warm-up and
30 timed calls, median and p95, beside the engine baseline of J2a (127 ms). **Line:** median at most 250 ms.

**Fidelity:** 200 part-a windows of MAP01–03 (the fixed set `jepa.train` watches). For each: true context, goal =
the true latent 16 tics later, 64 action sequences (the recorded one and 63 recorded on other windows). The Core ML
cost is compared with the float32 torch cost on the CPU. **Line:** every cost finite, median rank correlation
(Spearman) per window at least 0.98, and on average at least 6 of the 8 lowest-cost sequences shared. The encoder is
checked on 64 part-a frames (relative error of the tokens; reported).

**Readings:** **pass** if fp16 meets both lines; **pass in fp32** if fp16 fails fidelity but the fp32 package meets
both; **fail** otherwise (the predictor must shrink or be made float16-safe before J3).

**Reported, not gated:** how often the recorded action sequence is among the 8 lowest-cost of the 64 (chance
0.125), in torch float32. It is a first look at whether the cost can pick the right actions; J3 is the test.

## J3: goal reaching in the real engine (written 2026-11-12, before any planner code was run)

**Status of this entry:** written at the author's request; the lines are the assistant's.
It may be amended before the first J3 run (three code readings of published
planners are in progress); any amendment is dated here, and nothing is changed after a J3 episode has been run.
Seen before writing: J1 on `pred2` (pass on MAP01–03, weak on MAP04/06), the J1a cost check (latent distance agrees
with pose distance on 0.68–0.72 of triplets), J2's fidelity check and its report that the recorded action sequence
is among the 8 lowest-cost of 64 on 83.5 % of windows at 16 tics, the warp feasibility check, and the abstracts of
the papers listed in the notebook (2026-11-12). No planner has been run against the engine.

**Model:** `pred2`'s last checkpoint and the frozen DINOv2 encoder, fp16 Core ML on CPU_AND_GPU. Nothing is retrained
on test data.

**Task.**
- **Pairs:** a start pose and the pose k tics later in the same episode, k uniform in 70–175 (2–5 s), from part b of
  the six MAP01–03 sources (50 pairs each, 300 in all) and from MAP04 and MAP06 random (100 each). Stuck episodes
  are dropped. A pair is redrawn if the start already meets the success test, so doing nothing scores zero by
  construction (this replaces the proposal's do-nothing floor).
- **Rendering:** both poses are reached by warping in a fresh `-nomonsters` game on that map; the goal frame is
  rendered there, then the player is warped to the start. A pair is redrawn if either warp misses by more than
  4 units or 2 degrees. Doors and lifts are in their initial state, which can differ from the recording.
- **Episode:** 12 idle tics to fill the four context frames, then up to 350 tics (10 s). Monsters off, god mode.
- **Success (the reading):** at the last tic the player is within 64 units and 30 degrees of the goal pose.
  Reported beside it: within that test at any tic, final distance, and success by straight-line start distance
  (under 256 units, 256–512, over 512) and by k.

**Planner (both model arms), fixed:**
- **Actions:** 13 movement primitives, each held for one 4-tic step: idle, forward, back, strafe left, strafe
  right, turn left, turn right (9 degrees a tic), forward with a turn left or right (6 degrees a tic), forward with
  a small turn left or right (3 degrees a tic), forward with USE, and USE. No attack and no weapon change.
- **Search:** cross-entropy method over a 4-step (16-tic) sequence: 64 sequences x 3 iterations, each step an
  independent categorical over the primitives, refit from the 8 lowest-cost with 10 % uniform smoothing, started
  uniform at the first call and from the previous plan shifted by the executed steps afterwards.
  **Amended 2026-11-12, before any planner code was run, after reading jepa-wms and le-wm:** the lowest-cost
  sequence found so far (at a replan, the previous plan shifted, padded with idle) is always kept as one of the
  64, as both published planners keep their current mean among the samples.
- **Execution:** the first 2 steps (8 tics) of the best sequence found, then replan; the engine waits while the
  planner runs. Planning time is recorded per call (median, p95) beside J2's line of 250 ms.

**Arms (same pairs, same seeds):**

| Arm | Dynamics | Cost |
|---|---|---|
| A. latent distance (the proposal's) | `pred2` | mean squared difference of the final predicted tokens and the goal's |
| B. learned cost | `pred2` | a small head on (final predicted tokens, goal tokens), see below |
| Floor: random policy | none | the recorder's random policy, navigation patterns only |
| Ceiling 1: oracle dynamics, latent cost | the engine, from save states | as A, on the encoded real frames |
| Ceiling 2: oracle dynamics, pose cost | the engine | true pose distance max(position / 64, angle / 30) |
| Ceiling 3: open-loop replay (random sources) | none | the recorded actions replayed from the start pose |

The ceilings use the same search budget and horizon. Ceiling 2 shows what a 16-tic horizon can reach at all; the gap
from ceiling 1 to ceiling 2 is the cost's; the gap from A to ceiling 1 is the predictor's.

**Arm B's head, and its gate before J3.** An attention readout (as J1's, two layers, 128 wide) is trained on true
latent pairs up to 175 tics apart in one episode of the training split of MAP01–03, to regress
log(1 + pose distance) with pose distance as above; 30,000 steps of Adam, 3e-4, batch 512, fixed in advance. It is
then checked with the J1a cost check on part a (same triplets rule). **Gate:** agreement at least 0.75 on the
MAP01–03 average and above latent distance on every source; otherwise arm B is recorded as failed at the gate and
J3 is read on arm A alone. MAP04/06 agreement is reported.

**Lines, on the 300 MAP01–03 pairs, for the better of arms A and B (both are reported):**
- **Pass:** success at least 25 %, at least twice the random policy's, and the paired difference to the random
  policy has a 95 % interval (bootstrap over pairs) above zero.
- **Fail:** the interval of the paired difference to the random policy includes zero.
- **Weak:** anything between.
- **MAP04/06:** reported with the same numbers; "generalises" if the pass line holds there.
- **B against A:** B "helps" if its paired difference to A has a 95 % interval above zero.

**Readings that decide the next step:**
- Ceiling 2 itself below 25 %: the horizon is the limit, and the next stage is a second, coarser level (subgoals).
- Ceiling 2 passes but ceiling 1 does not: the cost is the limit; arm B, or a cost trained for ranking, is the path.
- Ceilings pass and A/B do not: the predictor is the limit in closed loop despite J1.

**Development before the run:** the planner and the engine wrapper are tested only on pairs from the training
split of MAP01–03 (at most 20 episodes per arm, logged in the notebook). Part b pairs and MAP04/06 are first used
in the registered run.

**Depends on:** J2's latency reading, still to be repeated on a quiet machine; J3 does not need the 250 ms line to
run, since the engine waits, but its planning times are reported against it.

**Amended 2026-11-13, while the code was being written and before any J3 episode on test pairs:**
- **Oracle ceilings on a subset.** One oracle planning call restores the engine 192 times (about 2 s), so ceilings 1
  and 2 run on the first 20 pairs of every source (120 on MAP01–03, 40 on MAP04/06); arms A, B and the random floor
  are also reported on that subset.
- **Restores cost two idle tics.** ViZDoom's load repeats the last action for two tics and ignores movement keys
  held across it; the oracle arms therefore issue an idle tic before each load, and every replan of an oracle
  episode spends two idle tics that count towards the 350. The ceilings are to that extent lower bounds.
- **Ceiling 3** replays the recorded actions for the pair's k tics and is read at the end of the replay (USE
  included, attack and weapon change left out).
- **Each episode starts from a new game episode** on its map, so doors opened in one episode do not carry over.
- **Seeds:** each episode's planner seed is fixed by its pair, the same for every arm.

## J4: a cost trained for the planner's choice (written 2026-11-14, before any J4 code was written or run)

**Status of this entry:** written after the author agreed to a new stage aimed at a better
cost; the design and the lines are the assistant's. Seen before writing: the whole J3
reading (A 0.330, B 0.330, latent oracle 0.400, pose oracle 0.892, replay 0.753 on MAP01–03), including every
breakdown in `results/j3_test_summary.json`. Nothing about the new cost has been measured.

**Why arm B may have failed, as guesses to be checked, not findings:**
- **Wrong question.** B's head was trained and gated on pairs of recorded frames anywhere within 175 tics. The
  planner asks a narrower one: of 64 states all reachable in 16 tics from one place, which is nearest the goal.
- **Wrong inputs.** B's head saw only true latents of recorded frames (monsters on); the planner feeds it the
  predictor's fourth-step output, and the goal frame comes from a no-monsters game.

**The what-if set (made in the engine, MAP01–03 only, no-monsters, god mode, as J3's episodes).**
- **A situation:** a start pose at frame t and a goal pose at t + k of one recorded episode, k uniform in 8–175.
  New episode; warp to the goal and render it; warp to the start; a lead-in of m random primitives (m uniform
  0–20, 4 tics each) to leave the recorded path; the four context frames are the last four at 4-tic spacing (idle
  tics fill them when m < 3, as in J3). The state is saved, and 16 branches of 4 primitives are run from it, each
  ending in a frame and a pose. Twelve branches draw each primitive uniformly; four repeat one primitive. A
  situation is dropped if a warp misses (J3's limits) or the lead-in or a branch leaves the level.
- **Training:** 12,000 situations, 2,000 from the training split of each of the six sources.
- **Validation:** 600, 100 from part a of each source. **Cross-map (reported only):** 100 each from MAP04 and MAP06.
- **Latents:** every frame through the frozen encoder; every branch also through `pred2` from the context
  (the planner's own fourth-step prediction).

**Arm C's head.** The same network as arm B's (so the planning graph is the same size), trained from scratch for
30,000 steps of Adam, 3e-4, on batches of 32 situations x 16 branches:
- **Input:** the branch's final latent (the predictor's on 75 % of situations, the true one on 25 %) and a goal
  latent (the situation's goal on 70 %, the true final latent of another branch of the same situation on 30 %).
- **Loss:** smooth L1 to log(1 + pose distance to the goal), plus a pairwise ranking loss over the 16 branches
  (logistic on the cost difference, for pairs whose targets differ by more than 0.05), equal weights.
- **Fixed in advance:** all of the above. No setting is tuned on validation; the validation set is read once.

**Gate (validation set, predictor's final latents, each situation's own goal).** For each cost, the rank correlation
between cost and true pose distance across a situation's 16 branches, averaged over situations.
- **Gate passes** if C's is above arm A's latent distance and above arm B's head, each with a paired 95 % interval
  (bootstrap over situations) above zero.
- **Reported:** how often each cost's lowest branch is among the 4 truly nearest (chance 0.25), the mean pose
  distance given up against the best branch, the same on true final latents (which separates the two guesses
  above), and all of it on the MAP04/06 situations.
- **If the gate fails,** the closed-loop run is not made and J4 has one failed run.

**Closed loop.** Arm C replaces only the cost: `pred2`, J3's planner, J3's test pairs and seeds, J3's success test,
with the level-exit rule of 2026-11-13. Arms A and B, the floor and the ceilings are J3's results, not rerun.
- **Pass (300 MAP01–03 pairs):** C's success is at least 0.45 and the paired difference C minus A has a 95 %
  interval above zero.
- **Fail:** that interval includes zero or lies below it.
- **Weak:** anything between.
- **MAP04/06 (200 pairs):** reported; "carries over" if C minus A has an interval above zero there.
- **Ceiling for C (reported):** the engine as the model with C's head on encoded real frames, on J3's oracle subset.
- **Planning call:** median and p95 beside 250 ms.

**Development before the run:** code is tested on training-split situations and on J3's development pairs (at most
20 episodes), logged in the notebook. The test pairs are used once, in the registered run.

**Stop rule:** a failed gate or a fail reading is one failed J4 run; a second design may be registered; two failed
runs end the stage with the result written up.

## J4, second design: subgoals from a memory of the map (written 2026-11-15, before any of its code)

**Status of this entry:** the author chose subgoals from the two options offered after the gate failed (the other was
to stop and write up); the design and lines below are the assistant's. Seen before writing: all of J3 and the failed J4 gate,
including that every cost orders 16-tic branches well when the goal is within the success test (rank correlation
0.54–0.64), poorly at 1–4 units of pose distance (0.20–0.33) and not at all beyond (0.06–0.12). This is J4's second
and last run under the stop rule.

**Idea.** The cost is only ever asked about a frame a few steps away. A memory of the map supplies that frame: the
agent finds where it is and where the goal is in the memory, takes the shortest route through it, and plans towards
a memory frame a short way along the route. The predictor, the planner and the costs are J3's, unchanged.

**The memory (arm D).**
- **Nodes:** every 8th frame of the moving episodes of the training split of a map's two sources. Each node's pose
  is re-rendered by warping in the no-monsters game (as J3's goal frames) and encoded; nodes whose warp misses J3's
  limits are dropped.
- **Edges:** from each node to the next node of its episode (the recorded step), and between nodes whose poses are
  within 24 units and 30 degrees and whose latents are no further apart than the 90th percentile of recorded steps
  (at most 10 such edges a node). Edge length is in tics (8 for a recorded step; for the others the larger of
  distance / 8 and angle / 9, plus 1).
- **Pose labels are used to build the memory** (to render nodes and to join them), as they were to train arm B's
  head. At test time the agent sees frames only.
- **Finding a place:** the node with the lowest latent distance to the frame: over all nodes for the goal and the
  first frame, and afterwards over nodes near the last estimate, with a jump to the best node anywhere when that
  one is clearly better.
- **Subgoal:** the node a fixed number of tics along the shortest route from the current node to the goal's node;
  the goal frame itself once the route is shorter than that. Re-chosen at every replan (every 8 tics).

**Chosen on development data, then frozen before the test run:** the subgoal's distance along the route, the
tracking radius and jump rule, and which J3/J4 cost scores the plan (A's latent distance, B's head or C's head).
Development uses new pairs drawn from part a of MAP01–03 (20 per source, the split used for every gate so far) and
at most 3 passes over them per setting tried; every setting tried is logged. Nothing is tuned on MAP04/06.

**Reported before the run (no line):** how often the place found for a part-a frame is within 64 units and 30
degrees of its true pose, and within 128 units.

**MAP04/06.** No model is trained on them. Arm D's memory there is built in the same way from those maps' own
recordings, leaving out the whole episode a test pair was drawn from. This assumes a pose-labelled walk of the new
map before the task, which J3's arms did not have; it is reported as that, not as cross-map generalisation.

**Closed loop.** J3's test pairs, seeds, planner and success test, with the level-exit rule. Other arms are J3's
results.
- **Pass (300 MAP01–03 pairs):** D's success at least 0.50 and the paired difference D minus A has a 95 % interval
  above zero.
- **Fail:** that interval includes zero or lies below it.
- **Weak:** anything between.
- **Reported:** success by start distance (the gain should be beyond 256 units, where A and B reached 0.05–0.28),
  MAP04/06 with D minus A, planning call median and p95 including the memory lookup beside 250 ms, and how often
  the goal's place was found correctly.

**If it fails:** J4 ends, and the write-up is J3's result with both J4 designs as negative findings.

**Amended 2026-11-15, after the first development sweep on part-a pairs and before any test episode.** Seen: with
B's head, 81 % of episodes whose goal place was found come within the success test at some tic, but only 43 % are
there at the last tic (40 of 120 episodes arrive and then leave). **Added: a hold rule.** At a replan, if the
route from the agent's current place to the goal's place is no longer than a threshold (in tics), the agent idles
until the next replan instead of executing the plan. The threshold joins the settings chosen on development data.
Everything else, including the lines, is unchanged.

## J4, third design: arriving and staying (written 2026-11-15, before any of its code or development runs)

**Status of this entry:** the author asked for one more registered run after the weak reading of the second design;
the design and lines are the assistant's. Seen before writing: everything above, including
arm D on the J3 test pairs (0.420; goal place found on 0.763 of pairs; 77 of 300 episodes arrive and leave).
Because those test pairs have now informed the design, **this run uses new test pairs**.

**What changes from arm D (the new arm is E).** The memory, the predictor, the planner, B's head and D's frozen
settings stay. Two additions, both aimed at the losses measured on D:
- **Arrival by sight.** The agent compares its current frame with the goal frame directly (latent distance), which
  the J4 gate showed orders states well at close range. Holding (idling until the next replan) is decided from
  that comparison, alone or together with D's route rule; the exact rule and its thresholds are development
  choices.
- **More than one candidate for the goal's place.** The goal frame's nearest memory nodes at distinct places are
  kept as candidates. The agent goes to the best; if on arrival the frame in front of it does not match the goal
  frame, that candidate is dropped and it goes to the next. The number of candidates and the match threshold are
  development choices.

**Development.** On the 120 part-a pairs of the second design, with per-replan traces (the true pose is logged for
analysis and never given to the agent). At most 12 settings, one pass each, all logged; the chosen settings are
frozen in `results/j4_arrive_config.json` before the new test pairs are drawn.

**New test pairs.** Drawn by J3's rule with a new seed after the freeze: 50 from part b of each MAP01–03 source and
100 each from MAP04 and MAP06, none sharing a start frame with a J3 test pair. Arms A (J3's), D (frozen) and E run
on them with the same seeds.

**Lines, on the 300 new MAP01–03 pairs:**
- **Pass:** E's success at least 0.50 and the paired difference E minus A has a 95 % interval above zero.
- **Fail:** that interval includes zero or lies below it.
- **Weak:** anything between.
- **Reported:** E minus D with its interval (whether the additions help beyond the memory); success by start
  distance; how often the goal's place was found and with which candidate; episodes that arrive and leave;
  MAP04/06 with E minus A; planning call median and p95 beside 250 ms; and A and D on the new pairs beside their
  J3 and J4 figures on the old ones, as a check that the new pairs are no easier.

**This is J4's last run** whatever it reads; the stage is then written up.

## J5: a hierarchy (H-JEPA) (written 2026-11-17, before any J5 code was written or run)

**Status of this entry:** the project was parked on 2026-11-17 and reopened the same day, when the author chose to
push the hierarchy as far as it would go. The assistant had advised that the measured limit was the cost and not
the horizon. The design and lines are the assistant's. Seen before writing: everything above.

**Question.** Does a second, slower level of prediction let the planner reach goals that the 16-tic planner cannot,
using only learned networks while it plays?

**The arm (H).** Two levels on the same frozen latent. The top level predicts in steps of about 16 tics over a
horizon long enough to contain the goal (the goals are 70–175 tics from the start) and plans over it; its first
step becomes the goal of the low level, which is J3's planner. While playing, arm H may use the encoder, trained
predictors and trained cost heads. It may not use the engine as a model, the true pose, or a lookup in the
pose-labelled memory. Pose labels and the memory may be used to train its networks.

**Development, in gates.** All on part a of MAP01–03 (the 120 development pairs of J4 and the training split);
every run is logged. The gates decide what is built next; none is a registered run under the stop rule.
- **Gate 1, ceilings before any training.** The engine stands in for both levels' models: sequences of 16-tic
  macro steps (a turn of 0, ±22.5, ±45 or ±90 degrees spread over the step, with one of forward, idle, back, strafe
  left, strafe right, forward with use) are rolled in the engine from a save state, scored, the first step is
  executed and the plan is redone. Scores: latent distance, B's head, the arrival head, read at the last step or as
  the lowest over the steps; horizons of 2 and 8 steps; the pose cost at 8 steps as the ceiling of the search
  itself. 60 pairs (the first 10 of each source).
  - **If the best learned-cost ceiling at 8 steps is at least 0.60:** the horizon was a limit. The top predictor
    is trained next and gate 2 measures how much of the ceiling it keeps.
  - **If it is below 0.50:** a longer horizon does not help these costs even with a perfect model. The top level
    then needs a cost trained for range (time or route length to the goal), and gate 1 is repeated with it.
  - **Between:** the assistant's call, logged with its reasons.
- **Amendment to gate 1, 2026-11-17, after smoke tests on 2 pairs and before any gate run:** a third reading is
  added, the mean of the score over the steps, and is the main one. With the pose cost read only at the last step
  the agent ended 1 unit from one goal but 36 degrees off and 96 units from the other: a plan scored only at its
  end has no reason to be at the goal now. With the mean both succeeded. A sequence that leaves the level is
  infinite under every reading. Budget: 64 samples, 3 iterations, as J3. Runs: latent distance, B's head and the
  arrival head with the mean at 8 steps; B's head with the lowest and with the last at 8 steps; B's head with the
  mean at 2 steps; the pose cost with the mean at 8 steps.
- **Later gates** are written here, dated, before each is run.
- **Gate 2, the learned model over the long horizon (written 2026-11-17, after gate 1 was read at 0.583 and
  before any run).** Before a top predictor is trained, the existing predictor (`pred2`, 4-tic steps) stands in
  for it: each 16-tic macro step is four of its steps, so 8 macro steps are 32 steps from four real context
  frames. Same search, same 60 pairs, head B on the predicted latents; the first macro step is executed in the
  engine and the plan is redone. No save states, so the two idle tics of gate 1 are not paid (a small advantage
  over the ceiling runs, noted with the reading). Runs: head B with the mean at 8 steps, with the lowest at 8
  steps, and with the mean at 2 steps.
  - **If the mean at 8 steps is at least 0.50** (ceiling 0.583, arm D 0.433, arm A 0.300 on these pairs): the
    learned model keeps most of the ceiling. This planner becomes arm H's top level; a 16-tic predictor is
    trained only if needed for planning time.
  - **If it is at most 0.35:** the model does not hold over 32 steps. A top predictor with a 16-tic step
    (8 steps for the same horizon) is trained and the gate repeated.
  - **Between:** the assistant's call, logged with its reasons.
- **Gate 3, a top predictor with a 16-tic step (written 2026-11-17, after gate 2 was read at 0.150 and before
  the predictor is trained).** `pred2`'s architecture with one step of 16 tics: four context latents 16 tics
  apart, the 16 recorded actions of the step as its action, trained on the training split rolled 8 steps
  (128 tics, the planning horizon) from true context, 12,000 steps of batch 64, otherwise `pred2`'s settings
  (`jepa/train.py --chunk 16 --roll 8`, run `ext/runs/top1`). Its part-a error at each of the 8 steps is
  reported beside copy-last and shuffled actions. Then gate 2 is repeated with it: one predictor step a macro
  step, 48 idle tics to fill the context (not counted, as J3's 12), head B, the mean and the lowest at 8 steps.
  - **If the mean at 8 steps is at least 0.50:** this planner is arm H's top level.
  - **If it is at most 0.30** (arm A on these pairs): a learned model does not keep the horizon's gain, at
    either step length. No arm H that plans over the long horizon with a learned model beats arm A, the stop
    rule's condition for ending J5 without a registered run.
  - **Between:** the assistant's call, logged with its reasons.
- **Encoder check (written 2026-11-17, before any other encoder's features were computed; the author asked for it).**
  Do newer frozen encoders give a better cost than DINOv2 ViT-S/14? Candidates: V-JEPA 2.1 ViT-B/16 (weights
  file loaded into a model written here; single frames, and clips of four frames 4 tics apart) and DINOv3 ViT-S/16
  if the author obtains access (its files are gated). Nothing is retrained for the check.
  - **Cost agreement:** J1a's triplet rule on part a of the six MAP01–03 sources (2,000 triplets a source), mean
    squared feature difference after per-channel standardising, beside DINOv2 under the same treatment and its
    registered 0.695. Also reported for triplets where both candidates are far from the goal (pose distance
    of 4 or more), the band where every cost so far has failed.
  - **Place recall:** for 500 part-a frames a map, is the nearest of 6,000 training-split frames of the same map
    within 64 units and 30 degrees, among queries that have such a frame.
  - **Line:** an encoder is worth re-encoding and retraining for only if it beats DINOv2 by at least 0.05 on the
    mean cost agreement or by at least 0.10 on place recall. Otherwise the encoder stays.

- **Head test (written 2026-11-17, after the encoder check was read and before any head was trained on V-JEPA
  features; the author chose to run the cheap test first).** Raw V-JEPA 2.1 distance was no better a cost than DINOv2's.
  Does a cost head trained on V-JEPA 2.1 features learn range better than the same head on DINOv2 features?
  - **Features:** V-JEPA 2.1 ViT-B/16, single frames at 96×128 (48 tokens of 768), against the stored DINOv2
    latents (48 tokens of 384). Both standardised per channel on the training frames.
  - **Training:** 100,000 fixed pairs from the training split of the six MAP01–03 sources, drawn by the cost
    head's rule (1 to 175 tics apart, one moving episode), the same pairs for both encoders. J3's cost head
    (only its input width differs), 6,000 steps of 512, learning rate 3e-4, target log(1 + pose distance).
    Three seeds an encoder.
  - **Measure:** cost agreement on the encoder check's triplets (part a, 2,000 a source), mean over sources and
    seeds, overall and in the far band (both candidates at pose distance 4 or more). J3's head B (trained on
    15 million fresh pairs) is reported on the same triplets for scale.
  - **Line:** V-JEPA 2.1 goes into arm H only if its head beats the DINOv2 head by at least 0.05 in the far band,
    with every V-JEPA seed above every DINOv2 seed there. Otherwise arm H is built on DINOv2 alone and the
    encoder question is closed for J5.

**Outcome (2026-11-18).** Gate 1: 0.583 (between the thresholds; horizon branch taken). Gate 2: 0.150. Gate 3:
0.050, under arm A's 0.300. J5 ended by the stop rule below without a registered run; no arm H was frozen and
the registered test was not run. Encoder check: line met on place recall only; head test: line not met.
Details in `docs/LAB_NOTEBOOK.md` (2026-11-17 and 2026-11-18).

**The registered test.** When arm H is frozen (its settings in `results/j5_config.json`), new test pairs are drawn
by J3's rule with a new seed: 50 from part b of each MAP01–03 source and 100 each from MAP04 and MAP06, none
sharing a start frame with an earlier test pair. Arms A, D (frozen) and H run on them.

**Lines, on the 300 new MAP01–03 pairs:**
- **Pass:** H's success at least 0.50 and the paired difference H minus A has a 95 % interval above zero.
- **Fail:** that interval includes zero or lies below it.
- **Weak:** anything between.
- **Reported:** H minus D with its interval (a learned hierarchy against the memory); success by start distance;
  MAP04/06 with H minus A; planning time median and p95 beside 250 ms, with H marked "not real time" if over.

**Stop rule.** Two failed registered runs end J5. J5 also ends without a registered run if a gate shows no
arm H can be built that beats arm A on the development pairs; that is then written up as the result.

## J6: is the pose in the latents? (written 2026-11-18, before the probe is trained or any J6 run)

The author asked for this as a closing measurement; the project stays closed otherwise. The design and lines are
the assistant's.

**Question.** J3's ceilings on 120 test pairs: with the engine's own rollouts the latent-distance cost reaches
0.400 and the true-pose cost 0.892. Is the gap a property of the cost, or do the frozen latents not hold the
pose? And how much of a pose-based cost survives the learned predictor?

**The probe (`jepa/j6.py`).** One network from a single frame's 48 latent tokens and the map's identity to the
absolute pose (x, y, sin and cos of the angle): two transformer layers 128 wide, trained on the training split
of the six MAP01–03 sources, 30,000 steps of 512, learning rate 3e-4. Its error on part a is reported (median
position and angle error, share within 64 units and 30 degrees). It is a known-map device, like J4's memory.

**The cost.** Pose distance (the larger of position / 64 and angle / 30) between the probe's pose of a frame and
the probe's pose of the goal image. The true pose is used nowhere at play time.

**Runs, once each, no tuning:** J3's settings (13 primitives, 16-tic horizon, 64 samples x 3 iterations, 350
tics) on J3's 120 ceiling pairs (the first 20 test pairs of each MAP01–03 source), so the figures sit beside
0.400 and 0.892. These pairs were used in J3; nothing here was tuned on them.
- **Engine:** the probe cost on frames the engine renders for each candidate sequence.
- **Predictor:** the probe cost on `pred2`'s predicted latent after four steps, beside arms A and B on the
  same 120 pairs.

**Lines, on the engine run:**
- **At least 0.75:** the latents hold the pose well enough; the cost was what was wrong.
- **At most 0.50:** the frozen features (as read by this probe) are the limit.
- **Between:** partly both; reported with the probe's error.

**The predictor run has no line.** It is reported as a share of the engine run's figure, with its paired
difference from arm A and a 95 % interval.

**Also checked for the write-up, not experiments:** whether J3's arms A and B, both 0.330, scored the same
episodes; and the encoders against Meta's reference code, if that code may be run here.

## J7: exploration after reopening (written 2026-11-18, before any J7 run)

The author reopened the project and asked for a queue of exploration. The queue and its lines are
the assistant's. Everything is on the 60 development pairs of J5's gates; none of it is a registered run, and a
registered test follows only if a line below says so.

**E1, the subgoal hand-off with a perfect top level.** The top level plans 8 macro steps with the engine as
its model (gate 1's best setting: head B, mean reading) and hands the low level the latent of the frame its
plan reaches `k` macro steps ahead. The low level is arm B's planner (`pred2` and head B over 16 tics) aimed at
that subgoal, replanned every 8 tics; the top level replans every 16. Run at k = 2 and k = 4.
- **At least 0.50** (the engine top level acting directly scored 0.583, arm A 0.300): the learned low level can
  follow subgoals, so the missing piece is the top model alone.
- **At most 0.35:** the hand-off itself loses the gain.
- **Between:** reported as partial.

**E2, a top predictor trained to use the action.** `top1`'s set-up plus an inverse-dynamics loss (weight 1.0):
a small head reads the frame before and the predicted frame and must recover the step's mean action
(`jepa/train.py --idm 1.0`, run `ext/runs/top2`). Reported: part-a error beside shuffled actions, the action
check of 2026-11-18 (true action ranked first; `top1` 0.100), and gate 3 repeated (head B, mean, 8 steps;
`top1` 0.050).
- **Gate at least 0.30:** the top-level question is open again and a tuned arm H is worth building.
- **Otherwise:** recorded; the inverse-dynamics loss alone does not make the model plannable.

**E3, the hand-off with a learned top level.** As E1 with `top1`, and with `top2` when trained, as the top
model at k = 2; the subgoal is the top model's own predicted latent.
- **If either beats arm A on the 60 pairs with a paired 95 % interval above zero:** an arm H exists. It is
  frozen as it stands and J5's registered test (new pairs, arms A, D, H) is run.
- **Otherwise:** recorded with E1's ceiling beside it.

**Not in the queue:** running the published H-JEPA code (`kevinghst/H-JEPA`, on `stable-worldmodel`) on
ViZDoom. That means running code fetched from GitHub, which the session's rules have not allowed; it waits on
the author.

## J8: the published code on Doom (written 2026-11-18, before any J8 code is written, installed or run)

The author gave the go-ahead for T1 to T5 on 2026-11-18. The public repos were cloned to
`ext/cache/repos/` with the author's permission the same evening and read; none of their code has been run except
DINOv2's model for the fidelity check. What the reading found is in `docs/LAB_NOTEBOOK.md`.

**Question.** Do the pieces of the published JEPA planners that this project did not have (a larger search, a
trained encoder, an inverse-dynamics loss, the published hierarchy) change the result on Doom?

**Fixed for all five tests.**
- **Pairs:** the 60 development pairs of J5's gates (the first 10 of each `j3_pairs_deva` source), unless a
  test says otherwise. Arm A on them is 0.300 (`results/j3_deva_A.json`).
- **Success:** this project's rule (within 64 units and 30° at the end of 350 tics). The papers' rule (ever
  within) is reported beside it and is never the line.
- **Comparison:** paired bootstrap on the same pairs, 95 % interval.
- **Maps and data:** MAP01–03, the training split `pred2` was trained on; part a for offline measures.

**T1: is the planner under-searching?** No line; it runs regardless.
- **Arms on `pred2`:** the latent cost at the last step (arm A's cost), and the mean of the latent cost over
  the four steps, each searched with 320 samples, 30 iterations and 32 elites (LeWM and jepa-wms use 300 × 30;
  320 is five calls of the 64-sample graph). Everything else is arm A's.
- **Arm on the engine:** the latent cost at the last step with the same search, on the first 10 pairs a source
  of J3's ceiling pairs, beside the 64 × 3 run on the same pairs (`results/j3_test_oracle_latent.json`). If a
  smoke episode takes more than 15 minutes, this arm runs with 10 iterations and that is logged.
- **Reading:** the planner was under-searching if a large-search arm beats its 64 × 3 counterpart with the
  interval above zero. Otherwise the search budget is not the limit.

**T2: does a trained encoder give a better cost?**
- **Model:** LeWM's model and loss as published (ViT-tiny from scratch, one 192-number latent a frame, causal
  predictor with 3 frames of context, prediction loss plus 0.09 × SIGReg), run from H-JEPA's bundled copy of
  the code. Changes are limited to the device, the precision (float32), the image shape (96 × 128, patch 8) and
  the step (4 tics, the four per-tic actions joined, as LeWM joins five). The diff is kept in the repo.
- **Budget:** the number of epochs is fixed from a throughput measurement of at most 500 steps so that training
  takes at most 24 hours, and is logged before the run starts.
- **Measure:** the encoder check of J5 (`jepa/bakeoff.py`, same triplets and queries) on the trained latent.
  DINOv2 standardised: agreement 0.700, far band 0.564, place recall 0.216. Head B, trained on pose labels:
  0.836 and 0.649.
- **Line:** far-band agreement at least 0.65 (the standardised reading). Agreement at least 0.70 with the far
  band under 0.65 is reported as "no better than DINOv2".

**T3: does an inverse-dynamics loss help?** T2 with one added loss: a small MLP reads the latents of two
consecutive frames and regresses the joined action between them (mean squared error on standardised actions,
weight 1.0, as in EB-JEPA). Same budget, measure and line as T2.

**T4: planning with the trained encoder.** Runs only if T2 or T3 meets its line; the better of the two by
far-band agreement is used.
- **Planner:** this repo's CEM over the 13 primitives, 16-tic horizon, replanning every 8 tics, with arm A's
  search (64 × 3) and T1's (320 × 30). The cost is the squared distance between the last predicted latent and
  the goal image's latent, as LeWM's is.
- **Line:** success above arm A with the interval above zero. A reading at or above 0.300 without that is
  "matches arm A".

**T5: the published hierarchy.** Runs only if T4 at least matches arm A. H-JEPA with two levels trained on
the same data, planned with its own hierarchical solver, against flat LeWM from T4. The handling of Doom's
discrete actions and the line are written here as a dated amendment before T5 is trained.

**Stop rule.** If T2 and T3 both miss, J8 ends there and T4 and T5 are not run.

**Not tested.** jepa-wms (the setup this project already has, frozen DINOv2 with a predictor; T1 takes its
search settings), EB-JEPA as a framework (it supports one environment; T3 takes its loss), pyjepa.

## J9: the published H-JEPA planner on Doom (written 2026-11-20, before any J9 model is trained or planner run)

**Status of this entry.** J8's stop rule ended the stage at T4, so T5 (the published hierarchy) was not run.
The author then asked whether H-JEPA had been pushed as far as it would go; it had not, and the author chose
to reopen the project and run it. This overrides J8's stop rule and is logged as such. The assistant's
estimate before the run is a low chance (about one in five) of beating arm A. The design and lines below are
the assistant's.

**Seen before writing.** Everything above, including J8's T4: flat LeWM planned with this repo's discrete
search over 16 tics scored 0.033 (T2) and 0.083 (T3) on the 60 development pairs. H-JEPA's code at commit
97054ec has been read: its planners use a gradient solver on continuous actions over a long horizon (23
action blocks for the flat four-room planner), which J8 did not do.

**What J9 asks.** Whether the published method, run as close to its own code and settings as Doom allows,
reaches goal images in Doom better than this project's first planner (arm A, 0.300 on the 60 pairs).

**Fixed for every J9 run.**
- **Code:** H-JEPA's own `JEPA`, `GradientSolver` and `HierarchicalSolver` classes, imported from the working
  copy at `ext/runs/j8/H-JEPA` (the J8 changes plus whatever the Mac needs, kept as a diff in `docs/j9/`).
  The solver runs on the Mac's GPU or CPU in place of CUDA.
- **Episode:** this repo's (`j3.Env`, `j3.Track`): 350 tics, no monsters, success is within 64 units and 30
  degrees at the last tic. "Ever within" is reported beside it.
- **Settings taken from H-JEPA's four-room configs,** the nearest of its tasks to navigation from images:
  planning context of one frame, 2 action blocks executed between solver calls, a decreasing horizon that ends
  at the episode's end, AdamW, 90 gradient steps with its early stopping.
  - **Flat:** horizon 22 blocks (88 tics; theirs is 23 blocks), 200 samples, learning rate 0.1, cost on the
    last 2 predicted latents.
  - **Two levels:** level 2 horizon 12 with 800 samples and learning rate 0.1; level 1 horizon 2 with 100
    samples and learning rate 0.08, cost on the last 2; one subgoal; `horizon_one_goal_cost_space: upper`.
- **Doom's actions.** The solver optimises standardised action blocks of 4 tics × 8 channels, as the models
  were trained. For each tic the plan is un-standardised and executed as: forward, backward, left, right and
  use pressed when their channel is above 0.5; the turn is the turn channel × 10 degrees, clipped to the
  range in the recordings; attack and weapon are never pressed, as in every planning run of this project.
- **Pairs.** The 60 development pairs of J8 for the registered runs. Tuning uses 30 other pairs (the 11th to
  15th pair of each source in `results/j3_pairs_deva.json`), which no registered J9 run reads.

**Models.**
- **Flat:** the two J8 checkpoints as they are (`doom_lewm`, `doom_lewm_idm`). No retraining.
- **Two levels (`doom_hjepa_l2`):** H-JEPA's `fourroom_hjepa_l2` settings on the Doom base config: level 2
  with stride 2, window 1, a latent-MLP encoder to 192 numbers, a latent action of 4 numbers, a predictor of
  depth 4, SIGReg 0.18, learning rate 1e-5; level 1 as `doom_lewm`; trained end to end for 7 epochs (H-JEPA's
  base setting), one seed.
- **Reserve:** at most two more training runs in J9, each stated in a dated note here before it starts (for
  example the HWM baseline, or the inverse-dynamics loss at level 1).

**Tuning allowed, and bounded.** "As far as it will go" is taken to permit tuning, on the 30 tuning pairs
only. At most 10 planner settings may be tried for the flat planner and 10 for the two-level planner (horizon,
samples, gradient steps, learning rate, cost window, the action rule above, `action_clip_sigma`). Each trial
and its score is logged. The settings are then frozen in a dated note here before the 60-pair run. If no
tuning is done, the settings above stand.

**Registered runs, once each, on the 60 pairs.**
1. Flat `doom_lewm` with the frozen flat settings.
2. Flat `doom_lewm_idm` with the same settings.
3. `doom_hjepa_l2` with the frozen two-level settings.
4. `doom_hjepa_l2`'s level 1 planned flat with the frozen flat settings (the fair flat comparison for run 3).

**Lines.**
- **Main line:** run 3 above arm A (0.300) with the paired bootstrap interval above zero: "the published
  hierarchy beats this project's planner". At or above 0.300 without that: "matches". Below: "does not".
- **Does the hierarchy help:** run 3 minus run 4, interval above zero.
- **Was J8's flat result the search:** runs 1 and 2 against J8's T4 numbers (0.033 and 0.083) and against arm A.
- **Confirmation:** if the main line is met, run 3 is repeated once on J3's 300 test pairs against arm A's
  0.330, and that number is the one reported.

**Stop rule.** J9 ends when the four runs (and the confirmation, if earned) are read. Nothing further is
tuned or trained after the 60-pair runs are seen.

**What a miss will and will not mean.** It will mean that H-JEPA's code and four-room settings, with one
seed, a week's budget on one Mac and a rule for Doom's buttons that its authors did not design, did not beat
arm A on this task. It will not show that the method cannot work in a first-person game.

## J10: due diligence on the published code (written 2026-11-22, before any J10 download, training or run)

**Status of this entry.** J9 ended the project by its stop rule. The author does not expect J10 to change the
result and asked for it so the record shows the published methods were given a fair run; this overrides J9's
stop rule and is logged as such. The scope below was proposed by the assistant and agreed by the author. The assistant's estimate before the run: parts A and B reproduce and confirm, and
no Doom arm in parts B to D comes within 0.10 of arm A.

**Seen before writing.** Everything above. H-JEPA's `docs/RESULTS.md` (paper-reported, 3 seeds, 50 fixed tasks):
FourRoom Distractors 40.7 ± 6.8 for LeWM planned flat, 81.3 ± 6.7 for two-level H-JEPA, 9.3 ± 0.7 for the
two-level model's level 1 planned flat. H-JEPA's own configs train 5 to 9 epochs on its simulated tasks (7 on
four-room); LeWM's own repository (`lucas-maes/le-wm`) trains 100 epochs at 224 pixels and evaluates with a CEM
solver on goals 25 steps away. Nothing of J10 has been downloaded or run.

**Jobs.** Every job runs through `pueue`, group `doomjepa`, one at a time. Logs go in `ext/runs/j10/`.

**Part A, does this Mac reproduce the published numbers on the authors' own task?**
- **A1, published checkpoints.** Download the four-room checkpoints of `fourroom_lewm` and `fourroom_hjepa_l2`
  (seeds 42, 43, 44), the four-room dataset and the 50 fixed tasks from Hugging Face. Evaluate with H-JEPA's
  `eval.py` and its own configs (`fourroom_flat` for LeWM, `fourroom_l2` for H-JEPA), unchanged apart from the
  device and whatever `docs/j9/hjepa_mac.diff` already changes.
- **A2, trained here.** Train `fourroom_hjepa_l2` seed 42 with H-JEPA's config unchanged (7 epochs) and evaluate
  it the same way.
- **Line for A1:** the 3-seed mean is within 10 points of the published mean for each model (LeWM 30.7 to 50.7,
  H-JEPA 71.3 to 91.3). **Line for A2:** at least 60. A miss on either is reported as "this set-up does not
  reproduce the published result", and the Doom results of J8 and J9 are then marked as coming from a set-up
  that failed that check.
- If a job cannot run on this Mac without a further change to H-JEPA's code, the change is logged with its
  reason before the job is rerun, and added to the saved diff.

**Part B, a second training run on Doom.** Train `doom_lewm` and `doom_hjepa_l2` again with seed 43 and no other
change (6 and 7 epochs). Run J9's registered runs 1, 3 and 4 on the 60 development pairs with J9's frozen planner
settings. **Reading:** each seed-43 run beside its seed-42 run and arm A (0.300), with paired intervals. No line:
this part measures how much one training run varies.

**Part C, LeWM from its own repository.** Train LeWM on the Doom recordings with `lucas-maes/le-wm`'s `train.py`
and `jepa.py`, its `lewm.yaml` unchanged except the data, the device, and the items below, and plan with the CEM
solver and settings of its own evaluation configs through `stable_worldmodel`, in J3's episode on the 60 pairs.
- **Training length:** the number of gradient steps its recipe gives on its own Push-T data (100 epochs of that
  dataset at batch 128), capped at 5 days of training on this Mac. The step count and the cap that applied are
  logged before the run starts, after a timing test of at most 30 minutes.
  - **Changed 2026-11-23, before the timing test or any part C training (the author's decision):** the length
    is the paper's, not the config's. `lewm.yaml` says 100 epochs; the paper's appendix says each model was
    trained for 10, on 20,000 Push-T episodes of 196 steps on average. That is about 249,000 steps, which is
    42 epochs of the Doom data (about 5,950 batches an epoch), so `trainer.max_epochs=42`. The 5-day cap and
    the resolution rule below stand as written.
- **Resolution:** 224 pixels as in its config. If the timing test shows that the capped run would then cover
  fewer than 20 epochs of the Doom data, the run uses 96 × 128 instead and says so.
- **Planner settings:** its two-room evaluation config's (the nearest task: navigation between rooms), with the
  action rule of J9. No tuning.
- **Line:** success above arm A's 0.300 with the paired interval above zero. Otherwise a miss.

**Part D, the trained encoders as a cost with the real engine.** J3's engine arm (rollouts in the real game, 120
pairs) with the cost changed from DINOv2 latent distance to the distance in the latent of each trained encoder:
`doom_lewm`, `doom_lewm_idm`, level 1 of `doom_hjepa_l2`, and part C's model when it exists. **Reading:** each
beside 0.400 (DINOv2 latents) and 0.892 (pose), paired. This is the most any predictor could reach with that
encoder and this search. **Line:** an encoder "could support a better planner" if it scores above 0.400 with the
paired interval above zero.

**Part E.** A draft note to the authors of H-JEPA and stable-worldmodel describing the Doom set-up and asking
whether it is a fair use of their code. Drafted for the author; not posted by the assistant.

**Not in J10:** tuning of any planner, new architectures, held-out maps, more than one extra seed.

**Stop rule.** J10 ends when parts A to D are read. Nothing in J10 reopens J1 to J9's readings; if part A
misses, that is added to their limits.

## J11: does a sharper picture lift the ceiling of the picture cost? (written 2026-11-23, before any J11 episode)

The author's question: the models see 128 × 96 pixels, less than a player of the original game saw (320 × 200).
J3's engine arm reached 0.400 with the DINOv2 latent cost and 0.892 with the pose cost, so the cost is the limit,
and success fell with distance even with a clear line of sight. A coarse picture is an untested cause. J11 tests
it without training anything: the engine arm again, with the game drawn larger.

- **Arms (`jepa/j11.py`), identical but for the picture:** J3's engine arm (`j3.run_oracle`: real-game rollouts,
  CEM 64 × 3 over 13 primitives, 350 tics) on its 160 test pairs (20 from each source), cost the mean squared
  distance between frozen DINOv2 ViT-S/14 patch tokens averaged 2 × 2 and scaled by `pred2`'s statistics, as
  in J3. Both run in torch on one CPU thread.
  - **low:** the game at 256 × 192 averaged to 128 × 96, the encoder at 224 × 168 (48 tokens). J3's pixels.
  - **high:** the game at 320 × 240, not reduced, the encoder at 336 × 252 (108 tokens).
- **Line:** a sharper picture "lifts the ceiling" if high minus low on the 160 pairs is above zero with the
  paired bootstrap interval (10,000 resamples) above zero. Otherwise a miss, and resolution is ruled out as a
  cause at this size and with this encoder.
- **Check of the code path:** low minus J3's stored engine arm (0.3625 on the 160; 0.400 on MAP01-03), paired.
  J3 ran the encoder in Core ML at 16 bits; if the interval excludes zero, that is said and the high arm is read
  against low only.
- **Also reported, no line:** MAP01-03 and MAP04/06 apart, and pairs starting under and over 256 units.
- **Not in J11:** any training, any recording, other sizes, other encoders, held-out maps. The 13 tic-level
  primitives and the 30° and 64-unit success rule are unchanged.
- **What follows:** on a pass, re-recording and retraining at the larger size is put to the author as a separate
  decision. On a miss, nothing follows.

## J12: Temporal-Distance-JEPA's learned cost on Doom (written 2026-11-25, before any J12 training or run)

J3 put the limit at the cost: with the real engine as the model, latent distance to the goal image reached
0.400 and the pose 0.892. Temporal-Distance-JEPA (arXiv 2607.25337, `HKBU-KnowComp/Temporal-Distance-JEPA` at
commit b4c17ca, MIT) keeps LeWM's model and trains a directed distance head to the number of steps between
frames of the same recording, then plans by that head. It is a fork of `lucas-maes/le-wm`, so it runs in J10
part C's environment with part C's data config. The author asked for it to be run.

- **Training:** its `train.py` with `variant=td_jepa` (its canonical recipe: 8 frames a sample, the head, the
  rollout term), on the Doom recordings, with part C's settings and overrides: 96 × 128, 42 epochs, the Mac
  GPU, 32-bit precision. Cap: 5 days; if the cap would cut the run short, the number of epochs that fit is
  logged before the run and used. No file of the repository is edited; part C's data config is added.
- **Run 1, planner (60 development pairs, `jepa/j10c.py`, part C's CEM settings and action rule):** the trained
  model planning by the learned distance (`td_jepa`), and the same model planning by squared latent distance
  (`mse`). The paper's two-room runs use iCEM; part C's plain CEM is kept so that only the model and the cost
  differ from part C.
- **Run 2, real engine (the 160 test pairs of J11, `jepa/j12.py`):** J3's engine arm with the cost between the
  model's latent of the frame a rollout ends on and of the goal image, by the learned distance and by squared
  latent distance.
- **Lines:**
  - **Planner:** the learned cost "helps on Doom" if `td_jepa` minus part C's LeWM is above zero with the paired
    interval above zero. It "beats the first planner" if it is above arm A's 0.300 with the interval above zero.
  - **Engine:** the learned cost "lifts the ceiling" if `td_jepa` is above J11's low arm (DINOv2 latent
    distance, 0.406) with the paired interval above zero.
  - Otherwise misses, reported as such.
- **Also reported, no line:** `td_jepa` minus `mse` in both runs (what deploying the head adds on the same
  model), and `mse` minus part C's LeWM (what the training signal adds).
- **Known differences from the paper's setting, said before the run:** the recordings are random walks and
  replays, not expert routes, so steps between frames are a loose measure of distance; two samples from
  different recordings of one map can show the same place and are still pushed apart; the head is calibrated
  to gaps of at most 7 steps (28 tics) and the goals are 70 to 175 tics away; 96 × 128, not 224.
- **Not in J12:** tuning of any setting, a second seed, iCEM, other variants of the repository, held-out maps.
- **Stop rule:** J12 ends when both runs are read. One training run; a failed or crashed training may be
  restarted from its checkpoint, and a restart from scratch is logged.

## J13: purposeful walks from a code navigator as training data (written 2026-12-03, after J12 was read and before any J13 recording that is kept, training or run)

**Why.** J12 missed all three lines. Its registration named the recordings as a difference from the paper's
setting: half random walks, half replays of doomANE's full games (107 long games with monsters, each following
much the same route). The papers that report goal-reaching train on many short purposeful routes between varied
places. J13 changes the recordings and nothing else. The author agreed to run it whichever way J12 read.

**Seen before this was written.** J12's results. Probes of the navigator on 27 and 28 November
(`docs/LAB_NOTEBOOK.md`) and smoke recordings on 3 December (4,000 and then 15,000 frames a map, three times,
into a scratch folder, since deleted). The recording rules below were chosen from how often the walker arrived
and how long it stood pushing at doors in those. No model was trained on or shown any of those frames.

**The teacher.** doomLaya's `Navigator` (not public; the checkout carries an Apache 2.0 licence file), read from a local checkout kept inside doomANE
(commit 3a1e514 with doomANE's working changes). Nothing there is edited and
none of it is copied into this repo. `shapely` 2.1.2 was added to this repo's venv for it.

**Recording (`jepa/j13_record.py`).**
- MAP01–03, `-nomonsters`, god mode, all keys given. The game configuration, the frame (256 × 192 halved to
  128 × 96) and the 8-channel action are `jepa/record.py`'s. Seed 13.
- Each episode: warp to a random walkable cell of the navigator's 16-unit grid, face a random direction, pick as
  the goal a random cell the navigator can reach from there (drawn again if fewer than 200 cells are reachable),
  walk to within 48 units of it.
- Beside the navigator's steering: USE after 6 tics of pushing forward without moving and not again for 70
  tics; after 140 such tics the grid edge is blocked and the route planned again.
- Dropped whole: an episode that has not arrived in 2,100 tics, that spent more than 210 tics stalled, or that
  is shorter than 8 tics.
- 170,000 / 165,000 / 165,000 frames kept for MAP01 / MAP02 / MAP03, the sizes of the replay sources, written
  to `ext/data_jepa` as `*_nav`.

**Training file (`jepa/j13_data.py`).** J12's, with the three replay sources swapped for the three `nav`
sources: `j8_data`'s writer, the first 90 % of each source, episodes that never leave a 16-unit box dropped.

**Training.** J12's, unchanged: Temporal-Distance-JEPA commit b4c17ca, `variant=td_jepa`, 96 × 128, 42 epochs,
the Mac's device settings, `data=doom13` (`docs/j10/tdjepa_doom13_data.yaml`). One run. The 5-day cap of
running time applies as in J12; pauses the author asks for do not count.

**Runs.** J12's two, through the same code with `J12_STAGE=j13`: the planner on the 60 development pairs under
`td_jepa` and `mse` (the action normaliser read from the J13 training file), and the engine arm on J11's 160
pairs under both costs.

**Lines.**
- **Planner:** the recordings "help" if J13's `td_jepa` minus J12's `td_jepa` (0.117) on the same 60 pairs is
  above zero with the paired interval above zero. J13 "beats the first planner" if `td_jepa` minus arm A (0.300)
  is above zero with the interval above zero.
- **Engine arm:** the learned cost "lifts the ceiling" if J13's `td_jepa` minus J11's low arm (0.406) is above
  zero with the paired interval above zero. It is "better than J12's" if J13's `td_jepa` minus J12's (0.338) is
  above zero with the interval above zero.
- Otherwise misses, reported as such.
- **Also reported, no line:** the same differences for `mse`; `td_jepa` minus `mse` within J13; the split by
  start distance (under 256 units, 256 or more) and by map group, as in J12's write-up.

**Said before the run.**
- The claim becomes "pictures at test time, a code teacher that knows the level's geometry during recording".
  No position or geometry is given to the model in training or at test.
- The test pairs were drawn from the old recordings, replays included. Goals on the replays' routes may now be
  less familiar to the model.
- The replays had monsters, fights and weapons in view; the walks have none. The tests have no monsters.
- The walker runs forward and turns; sideways and backward walking comes almost only from the random half.
- A walk stays inside the area the navigator can reach from its start. Areas joined only by a switch or a lift
  are covered by separate walks.
- MAP04 and MAP06 are not recorded, so the engine arm's 40 pairs there are maps the model never saw, as in J12.
- The head is still calibrated to gaps of at most 28 tics; 96 × 128; no tuning; one seed.

**Stop rule.** J13 ends when both runs are read. No second recording, no change of rules after the first kept
frame. If both J12 and J13 have missed, no further cost or data variant is run without a new decision by the
author.

## Cost along a path: a diagnostic, no pass line (written 2026-12-05, before any of it was computed)

Suggested to the author by a reader of the README. Not a new method and not a cost or data variant, so J13's
stop rule does not cover it. Nothing is trained and no episode is run.

- **Question:** along a path that does reach a goal, when does the picture cost start to fall?
- **Paths:** J13's navigator walks (`ext/data_jepa/*_nav`), which each end within 48 units of a chosen place.
  From each of MAP01, MAP02 and MAP03, up to 100 kept walks whose first frame is 256 units or more in a straight
  line from the last, drawn with seed 14. The goal picture is the walk's last frame.
- **Cost:** arm A's and the engine arm's: mean squared difference between the normalised DINOv2 latents
  (`pred2`'s mean and deviation, 8 × 6 tokens) of a frame and of the goal picture. Each walk's cost is divided
  by its cost at the first frame.
- **Reported** (`results/costpath.json`, `results/costpath.png`), per map and together:
  - median and quartiles of the relative cost in bins of 64 units of straight-line distance left, to 512;
  - per walk, the Spearman correlation of cost with distance left (median, quartiles);
  - per walk, the distance left when the cost last stood at 0.9 of its starting value or more (median, quartiles);
  - the share of walks whose cost at half the starting distance is under 0.9 of its start.
- **Said before:** the assistant expects the cost to stay within about 10 % of its starting value until under roughly 128
  units, then fall. If it falls steadily from the start, the "cost is flat until the goal is in view" account
  of J3 to J12 is wrong for purposeful paths.
- **Limits:** distance left is a straight line, not the route; the goal picture faces the way the walker
  arrived, which is kinder to a picture cost than J3's goals (any heading); no monsters; three training maps;
  the walks were chosen after their recording was seen in summary (frame counts, lengths, stalled share) but
  no cost on them has been computed.

## J14: is the plain-distance cost of J13's encoder better than DINOv2's? (written 2026-12-06, after J13 was read and before any J14 episode)

**Why, and what was seen.** In J13's engine arm the plain squared latent distance of J13's encoder scored 0.481
on the 160 pairs, against 0.406 for DINOv2 distance (+0.075, −0.013 to +0.163) and 0.425 for J12's encoder
(+0.056, −0.025 to +0.138); from 256 units or more, 0.317 against 0.217 and 0.200. No line was set on it and
both intervals reach zero. J13's stop rule asks for the author's decision before any further cost or data
variant; the author decided on 2026-12-06 to run this one check. Nothing is trained.

- **Question:** does that difference hold on pairs that were not used to see it?
- **Pairs:** the 340 pairs of `results/j3_pairs_test.json` that no engine arm has used (each source's pairs
  after its first 20): 180 on MAP01–03 and 160 on MAP04/06; 149 start 256 units or more from the goal. They
  were used once, in J3's test of the planners.
- **Arms** (`jepa/j14.py`, which calls the earlier code with only the pair list changed): the engine arm with
  plain distance on J13's encoder and on J12's encoder (`jepa/j12.py`, cost `mse`, the checkpoints of J13 and
  J12), and with DINOv2 distance (`jepa/j11.py`, arm `low`). Same search, seeds by pair, 350 tics.
- **Lines, on the 340 pairs:**
  - "J13's encoder is a better cost than DINOv2" if J13 minus DINOv2 is above zero with the paired interval
    above zero.
  - "The walks improved the encoder as a cost" if J13 minus J12 is above zero with the interval above zero.
  - Otherwise misses, reported as such.
- **Also reported, no line:** J12 minus DINOv2; each difference by start distance (under 256, 256 or more) and
  by map group; the three arms pooled over all 500 pairs, which include the 160 that prompted the question.
- **What follows:** if the first line passes, a second training seed of J13 is proposed to the author, not
  started. If it misses, the thread closes. Neither outcome changes the planner results or the comparison with
  the pose cost (0.88).
- **Limits:** one training run of each encoder; the pairs come from the old recordings, replays included;
  MAP04 and MAP06 were in neither model's training; the engine arm says nothing about a learned predictor, and
  J13's planner scored 0.000.

## J15: does more time help? (written 2026-12-10, after J14 and before any J15 episode)

**Why.** Every planning test gave the agent 350 tics (10 seconds). The author asked whether that was enough
time to find the goal, and decided on 2026-12-10 to test it. Nothing is trained; this is not a cost or data
variant. Before writing, the assistant's view from the earlier results was that the first planner would not
gain and the map memory would.

- **Episode:** J3's, with 1,050 tics (30 seconds) in place of 350. Each episode also records what its result
  would have been had it ended at tic 350 and at tic 700, so the three lengths are read from the same run.
- **Pairs:** the first 20 test pairs of each MAP01–03 source, 120 in all (the map memory needs recordings of
  the map). Their 350-tic results from J3 and J4 exist and are not used in any line.
- **Arms** (`jepa/j15.py`, which calls J3's code): the first planner (arm A), the map memory with its frozen
  settings (arm D, J4's second design), and random presses.
- **Lines, each with a paired bootstrap interval over the 120 pairs:**
  - "More time helps the first planner" if arm A's success at tic 1,050 minus its success at tic 350 is above
    zero with the interval above zero.
  - "More time helps it more than chance" if arm A's gain in ever-within-range from tic 350 to 1,050, minus
    the same gain for random presses, is above zero with the interval above zero.
  - "The memory turns time into progress" if arm D's success at tic 1,050 minus its success at tic 350 is
    above zero with the interval above zero.
  - Otherwise misses, reported as such.
- **Also reported, no line:** all figures at tic 700; arm D's gain minus arm A's; D minus A at tic 1,050; each
  by start distance (under 256 units, 256 or more); and how often tic 350 of these runs gives the same
  outcome as the stored 350-tic runs (the planner runs on a shared GPU and does not always repeat).
- **Said before the run:** I expect arm A's success at the last tic to stay flat or fall, since it does not
  hold its place; ever-within-range to rise for A and for random presses by similar amounts; and arm D to
  gain, mostly on goals 256 units or more away.
- **Limits:** success is judged at the last tic, so an agent that arrives and leaves fails whatever the
  length; the goals are still 2 to 5 seconds along a recording, so this tests more time for the same goals,
  not farther goals; three training maps, no monsters; these test pairs were used in J3 and J4.
- **Stop rule:** one run of each arm. No tuning for the longer episode.

## Shift-tolerant cost: an offline check before any engine run (written 2026-12-10, before any of it was computed)

**Why.** An outside review of the repository (pasted in by the author on 2026-12-10) pointed out that arm A's
cost compares the 6 × 8 grid of DINOv2 tokens cell by cell, so a turn of 15 to 20 degrees moves every wall by
one to two columns and the cost may lose its slope although the goal is in view. It proposed a graded form and
an offline check before spending engine time. Nothing is trained. J15 is queued and unread.

- **Costs compared, on normalised DINOv2 latents (48 tokens, 6 rows × 8 columns):**
  - *Plain:* arm A's, the mean squared difference over all cells.
  - *Shifted, weight λ:* the smallest, over a column shift of −3 to +3, of the mean squared difference over
    the columns that overlap plus λ × s × the size of the shift. s is the median plain cost over all pairs of
    the choosing half. λ is one of 0 (pure shift), 0.02, 0.05, 0.1, 0.2.
- **Data (`jepa/shiftcost.py`, CPU, stored latents):** 300 goal frames from each of the six MAP01–03
  recordings (random and replay), seed 15. For each goal the candidates are the frames of the same episode 8
  to 100 tics before or after it. Goals with no candidate inside the success test (64 units and 30 degrees)
  are dropped and counted.
- **Measure:** the planner's choice, offline: is the lowest-cost candidate inside the success test ("pick
  success").
- **Choosing λ:** on the even-numbered goals, the λ with the highest pick success. Everything below is read on
  the odd-numbered goals only.
- **Line:** "worth an engine-arm run" if the chosen λ's pick success minus the plain cost's is above zero with
  the paired bootstrap interval (10,000 draws, seed 0) above zero. Otherwise no engine run is registered for
  this cost.
- **Also reported, no line:** every λ on the odd goals; the rank correlation of each cost with pose distance
  per goal; and, for candidates within 64 units, the median cost relative to s by size of the heading error
  (the width of the basin).
- **Said before the run:** I expect a difference under 0.03 either way with an interval that spans zero,
  because among recorded frames the plain cost's lowest candidate is usually the nearest in time, which is
  also near in pose.
- **Limits:** the candidates are recorded frames close in time, not the end states a planner reaches; replay
  frames show monsters and weapon fire and the planning tests do not; a pass says nothing about goals out of
  view, where the cost is flat whatever the comparison; a miss here does not rule the cost out in the engine,
  it only fails to justify the run.
- **Stop rule:** one computation. No other shift range or grid of λ after seeing it.

## J16: does the shift-tolerant comparison lift the ceiling of the picture cost? (written 2026-12-10, after the offline check and before any J16 episode)

**Why.** The offline check above passed its line (pick success 0.774 against 0.535), so by that entry an
engine-arm run is justified. The author approved it on 2026-12-10. Nothing is trained. J15 is queued and
unread.

- **Arm (`jepa/j16.py`):** J11's arm "low" unchanged (J3's engine arm: the real game as the simulator, the same
  search, pixels and DINOv2 encoder, on the CPU) except for the cost. The cost between a rolled-out frame and
  the goal is the smallest, over column shifts of −3 to +3 of the 6 × 8 token grid, of the mean squared
  difference over the overlapping columns. This is the pure shift (weight 0), the setting the offline check
  chose; no other setting is run.
- **Pairs:** the same 160 test pairs as J11 (120 on MAP01–03, 40 on MAP04/06), 350 tics.
- **Compared with:** J11's "low" on the same pairs (0.406, stored; not rerun).
- **Line:** "the shifted comparison lifts the ceiling" if success with the shifted cost minus success with the
  plain cost is above zero with the paired bootstrap interval (10,000 draws, seed 0) above zero. Otherwise a
  miss, reported as such.
- **Also reported, no line:** the same difference for ever-within-range; each by map group and by start
  distance (under 256 units, 256 or more); how often an episode ends within 64 units but more than 30 degrees
  off (the shifted cost has no slope in heading inside three columns, so it may stop facing the wrong way);
  the pose-cost arm of J3 beside both.
- **Said before the run:** I expect a gain, smaller than offline: between +0.03 and +0.10, with an interval
  that may reach zero. I expect most of it under 256 units and more endings that face the wrong way. My
  offline prediction was wrong, so this one carries little weight.
- **Limits:** the engine arm has a perfect simulator, so a pass shows the cost could support a better planner,
  not that the learned planner improves; one setting, chosen on recorded frames of MAP01–03; these 160 pairs
  have been used by J3, J10, J11, J12 and J13; goals out of view are unaffected by design.
- **Stop rule:** one run. If the line is passed, the next step (the same cost in arm A, on the learned
  predictor) is registered separately; if missed, the cost is dropped.

## J17: does stopping on arrival help the first planner? (written 2026-12-11, after J15 and J16 and before any J17 episode)

**Why.** In J15 the first planner had been within range of the goal in 0.483 of episodes and ended there in
0.283. The author chose to test a stopping rule. For the map memory this was already tested and did not help
(J4's third design, arm E: 0.437 against 0.443 for arm D). It has not been tested on the first planner, which
has no hold rule at all.

- **Arm (`jepa/j17.py`):** J3's arm A unchanged, plus arm E's rule with its frozen thresholds
  (`results/j4_arrive_config.json`): at each replan J4's trained arrival comparator reads the current frame
  against the goal frame; the agent stops when it reads at most 0.40 and stays stopped until it reads above
  0.55. While stopped it idles until the next replan. No memory. Nothing is trained or tuned.
- **Pairs:** J3's 500 test pairs (300 on MAP01–03, 200 on MAP04/06), 350 tics.
- **Compared with:** the stored arm A on the same pairs (0.330 on MAP01–03; not rerun. J15 found a rerun of
  arm A gives the same outcome on 0.875 of pairs, which adds noise to the paired difference but no bias).
- **Line:** "stopping helps the first planner" if success with the rule minus success without is above zero on
  the 300 MAP01–03 pairs with the paired bootstrap interval (10,000 draws, seed 0) above zero. Otherwise a miss.
- **Also reported, no line:** MAP04/06 (the comparator was trained on MAP01–03 places only); by start
  distance; ever within range; episodes that arrive and leave; how often the agent is stopped at the end and
  outside the success test (a false stop).
- **Said before the run:** I expect a small gain, +0.02 to +0.06, with an interval that may reach zero: arm E's
  rule did nothing for the memory arm, and a false stop far from the goal costs the rest of the episode.
- **Limits:** the comparator was trained on pose-labelled frames of MAP01–03, so this arm is no longer free of
  labels; thresholds were tuned for arm D on development pairs, not for arm A; these test pairs have been used
  by J3 and J4.
- **Stop rule:** one run. No threshold search after seeing it.

## J18: the map memory without pose labels (written 2026-12-11, before any J18 episode that is kept)

**Why.** The map memory (arm D) is the project's one replicated gain, and J15 showed it is the only arm that
turns time into success. Its weakness is that it reads the recorded position of every stored picture: to join
pictures of the same place, and to say which pictures are near the agent's last place. The author chose to
test it without those readings.

- **Arm (`jepa/j18.py`):** arm D with its frozen settings (`results/j4_subgoal_config.json`: cost B, ahead 24,
  jump 0.7, hold 8) and the same stored pictures, with two changes so that no recorded position is read when
  the agent decides anything:
  - *"Same place" edges* join each picture to its ten most alike pictures by latent distance, kept when the
    distance is at most a percentile of the distance between recorded steps. Arm D used the 90th percentile
    and also required 24 units and 30 degrees by recorded pose. Edge length 1 + 8 × distance / limit tics.
  - *"Near the last place"* means within 32 tics along the graph, either way. Arm D took 192 units by pose.
- **Seen before writing this (graph only, MAP01, no episode read):** at the 90th percentile 31 % of the new
  edges join pictures over 64 units apart and 32 tics along the graph reaches a quarter of the map; at the
  25th, 17 %; at the 10th, 6 %, with 1.3 edges a picture. Below about the 3rd the limit is zero. The grid
  below was set from this. A two-episode smoke test ran end to end and was deleted.
- **Setting chosen on development pairs:** the percentile, one of 25, 15, 10, by success on the first 60
  part-a development pairs (ties to the looser). Frozen in `results/j18_config.json` before any test episode.
  The 32 tics are not tuned.
- **Test:** the 300 MAP01–03 pairs of J3's test set, 350 tics, against the stored arm D (0.42) and arm A (0.33).
- **Lines, each with a paired bootstrap interval (10,000 draws, seed 0):**
  - "The memory works without pose labels" if its success minus arm A's is above zero with the interval above zero.
  - "Dropping the labels costs nothing measurable" if, as well, its success minus arm D's has an interval
    whose lower end is above −0.05.
  - Otherwise misses, reported as such.
- **Also reported, no line:** by start distance; ever within range; how often the goal's place is found; the
  share of false edges by setting (`results/j18_graph.json`, read from poses for analysis only).
- **Said before the run:** I expect it between arm A and arm D, about 0.36 to 0.40: above A on far goals,
  below D because false edges send some routes through walls. I give the first line about an even chance.
- **Limits:** the stored pictures were made in J4 by warping to recorded positions in the game without
  monsters, so positions were still used to collect them (an agent could collect its own by walking; that is
  not tested); MAP01–03 only; one setting tuned on 60 pairs; cost B is a head trained on pose distance, as in
  arm D; these test pairs have been used before.
- **Stop rule:** three development runs, one test run. No further grid.

## R1: the main line rebuilt on correctly encoded latents (written 2026-12-11, before any rebuilt number)

**Why.** The latents stored on 2026-11-11 were scrambled by a pooling fault in batched GPU encoding
(`docs/LAB_NOTEBOOK.md`, 2026-12-11). Every network trained from them, and every run that used those networks,
is repeated here. The author asked for the full repeat, J5 and J7 included.

- **What changes:** one thing. The frames are encoded again with the fixed encoder (`jepa/model.py`), and
  `jepa/encode.py` now checks 64 rows of every file against single-frame CPU encoding before it keeps the file.
- **What does not change:** the code of every stage, the commands, the seeds, the training lengths (`pred2`
  20,000 steps; `top1` and `top2` 12,000), the planner, the test and development pairs, the frozen settings of
  the map memory (`results/j4_subgoal_config.json`) and of the arrival rule (`results/j4_arrive_config.json`).
  Those settings were chosen with the faulty models; they are not chosen again, so the rebuilt memory arms may
  sit below what a fresh choice would give.
- **Kept from before, with the reason:**
  - *The latent mean and standard deviation* of the old `pred2` checkpoint (`--stats-from`). Measured before
    writing this on 4,200 correctly encoded frames: the old mean is within 0.04 standard deviations and the old
    scale within 0.91 to 1.00 of the correct one. Keeping them means the stored memory pictures, the arrival
    comparator and every engine arm already reported use the same numbers as the rebuilt models.
  - *The Core ML encoder, the memory pictures and the arrival comparator:* made one frame at a time through
    Core ML, which agrees with the CPU.
- **Repeated, in this order:** encoding (8 files, 1.36 million frames); the stage-1 probes; `pred2`; J1's probe
  on `pred2` and J2's fidelity check; cost head B and its gate; J4's head C and gate; J3 arms A and B (500 test
  pairs); arm D on the same pairs; J4's second test (arms A, D and E on the second 500 pairs); J5's head test
  and the DINOv2 row of its encoder check; J5 gates 1 to 3 with `top1` retrained; J6's probe and both arms;
  J7 with `top2` retrained; J15 arms A and D; the line-of-sight reading; the offline shift-cost check. Then
  J17 and J18 as registered above, against the rebuilt arms A and D, and J19 once registered.
- **Not repeated:** `pred1` and the early exploration runs (superseded before J3); the development runs that
  chose the frozen settings; the latency measurements (they do not depend on the weights; the rebuilt J2 file
  may be measured beside other jobs and is read for fidelity only).
- **Old results:** kept unchanged in `results/scrambled/`; old models and latents kept on the Scratch volume
  with `_scrambled` in their names.
  *(Changed 2026-12-28, after R1 was read, with the author's approval: the scrambled latents and J4's
  `predicted_scrambled.npy` were deleted to free disk. The old results and the old models are still kept.)*
- **Lines:**
  - *The fault is gone:* every encoded file passes the check at a relative squared error under 1e-4.
  - *The predictor is real:* `pred2`'s error on the 3,000 watched part-a windows is below copying the last
    frame at all four steps. If it is not, the rebuild stops there and the learned-planner results are
    withdrawn, not repeated.
  - *Every original line is read again* in its original words on the rebuilt numbers (J1a, J1, J3's head
    gate, J3, J4, J5's gates, J6, J7, J15). Each is reported as: held before and holds now; held before and
    fails now; failed before and holds now; failed before and fails now.
  - *Old against new,* no line: for arms A, B, D and E, rebuilt success minus old success on the same pairs,
    with a paired bootstrap interval (10,000 draws, seed 0).
- **Said before the run:**
  - The predictor will beat copy-last clearly (ratio 0.5 to 0.8 at step 4). On the scrambled latents a frame
    and the next were nearly unrelated, which made copy-last look weak; on correct latents it is strong.
  - Arm A rises a little, to 0.34–0.40 on MAP01–03 from 0.33: the engine arm with the same cost scores about
    0.40, and that is the most this cost can give.
  - Arm B rises more than A, to 0.36–0.45: its head was both trained on scrambled latents and run on correct ones.
  - Arm D rises with B, to 0.44–0.52 from 0.42.
  - J5's conclusion (longer horizons lose the gain with a learned model) I hold at about two to one to survive;
    J5's engine arm was itself affected, so its ceiling numbers may move most.
  - The project's headline (a picture cost tops out near 0.4, true position reaches 0.88) does not depend on
    any of this and I expect it unchanged.
- **Limits:** one seed, as before; the frozen settings carry choices made with the faulty models; the test
  pairs have been used before; the rebuilt runs share the GPU with other projects' jobs, which does not change
  results but does change latency readings.
- **Stop rule:** one pass. A stage that fails for a reason other than its own result (a crash) is fixed and
  rerun, and logged.

## J19: a goal-conditioned proposer with an inverse model (written 2026-12-11, before any J19 training or episode that is kept)

**Why.** Every planner here searches action sequences against a cost between pictures, and J11 to J16 put the
ceiling of such a cost near 0.4. InJePA (arXiv 2610.23896) drops the search: one network proposes the next
latent on the way to the goal, a second reads off the action that gets there. The author chose to test a
reduced form of it.

- **Arm (`jepa/j19.py`):** no search, no forward model, no positions read.
  - *Proposer:* (current latents, goal latents) → the latents 8 tics on. Six transformer layers, width 256.
  - *Inverse model:* (current latents, latents 8 tics on) → the buttons of those 8 tics, as two 4-tic chunks
    (four movement keys and USE as probabilities, the turn in degrees a tic). Three layers, width 192.
  - *Agent:* every 8 tics it proposes, inverts and presses. Frozen DINOv2 through Core ML, as every other arm.
- **Training data:** J13's navigator walks on MAP01–03 (500,000 frames, 3,149 walks), encoded with the fixed
  encoder and checked against single-frame CPU encoding. The goal is a later frame of the same walk (a quarter
  of the time within 16 tics); past the goal the target is the goal frame and the buttons are idle. The last
  tenth of each map's walks is held out. 20,000 steps, batch 256, one seed (19). Nothing is tuned.
- **Seen before writing this:** a 60-step smoke run on 4,000 frames a map (in a scratch folder, deleted) showed
  that the code runs end to end. No number from it is used.
- **Parts check (held-out walks, `results/j19_check.json`), reported before the test is read:** "the parts
  work" if the proposer's error is below copying the current frame and below its own error with another
  sample's goal, and the inverse model's turn error is under half that of always answering zero.
- **Test:** J3's 500 test pairs, 350 tics, against the rebuilt arms A and D (R1) and the stored random arm.
- **Lines, on the 300 MAP01–03 pairs, each with a paired bootstrap interval (10,000 draws, seed 0):**
  - "It works at all" if its success minus the random arm's is above zero with the interval above zero.
  - "A proposer beats search on a picture cost" if its success minus arm A's is above zero with the interval
    above zero.
  - Its success minus arm D's is reported with its interval, no line.
- **Also reported, no line:** MAP04/06 (maps it never trained on); by start distance; ever within range; ending
  within 64 units at any heading; idle chunks.
- **Said before the run:** the parts check passes. On MAP01–03 I expect 0.20 to 0.40: clearly above random,
  about even odds against arm A. If it beats A it will be on goals 256 units or more away, because the walks
  teach routes through these three maps. On MAP04/06 I expect it near the random arm.
- **Limits:** trained and tested on the same three maps, so a gain may be knowledge of those maps and not a
  better method; the walks came from a navigator that reads positions, so positions were used to make the
  data though not to act; the walks have no monsters' damage to avoid and end at their goals, while the test
  pairs come from other recordings; one seed; no tuning; the test pairs have been used before.
- **Stop rule:** one training run, one test run. If the parts check fails the test still runs once and the
  result is reported as that of a build whose parts did not work.

## J20: the map memory planning with the plain cost (written 2026-12-18, after the rebuild was read and before any J20 episode)

**Why.** Arm D's settings were frozen on 2026-11-15 with cost B, the trained head, because on the development
pairs of that day cost B led. Those models had been trained on wrongly encoded latents. On the rebuilt models
cost B is the weaker cost when planning straight to the goal (arm B 0.310 against arm A 0.383 on the 300
MAP01–03 test pairs; −0.073, interval −0.133 to −0.013). The author chose on 2026-12-18 to run the memory with
cost A. **This setting is chosen after seeing results** and is reported as such; it is not a replacement for
the frozen arm D.

- **What it attacks:** the cost the planner uses to reach each subgoal the memory hands it. The memory, the
  route, the hold rule and the arrival comparator are unchanged and still use the trained heads. The most it
  could gain is not known. If cost A's lead over cost B on direct goals (+0.073) carried over whole, arm D
  would move from 0.473 to about 0.55; true position with the real game scores 0.892.
- **Cheap measurement first:** none of minutes exists; nothing is trained and a run is under three hours. The
  one earlier data point is against it: in J4's development, on the old models, cost A with these settings
  scored 0.388 on 80 pairs (stopped) against 0.475 for cost B.
- **Arms:** arm D with `results/j20_subgoal_config.json` (J4's frozen settings with `cost` A; nothing else
  changed and nothing tuned) on J3's 500 test pairs and on J4's 500 second-test pairs; arm E with
  `results/j20_arrive_config.json` (the same change) on the second-test pairs. 350 tics. J3's code unchanged.
- **Compared with:** the stored rebuilt arms on the same pairs (not rerun): D 0.473 and A 0.383 on the first
  test; D 0.417, E 0.457 and A 0.380 on the second (MAP01–03, 300 pairs each).
- **Lines** (paired bootstrap, 10,000 draws, seed 0, the 300 MAP01–03 pairs):
  - "The plain cost helps the memory" if arm D with cost A minus the stored arm D is above zero with the
    interval above zero on the first test.
  - "It holds on the second test" if the same difference is above zero with the interval above zero there.
  - Otherwise misses, reported as such. An interval wholly below zero is read as "the trained cost is the
    better cost inside the memory".
- **Also reported, no line:** each new arm minus arm A; arm E with cost A minus the stored arm E and minus arm
  D with cost A; MAP04/06; by start distance; ever within range; the share of replans spent holding.
- **Said before the run:** I expect −0.03 to +0.05 on the first test with an interval that includes zero. Cost
  B was trained on pairs of frames a short way apart, which is what a subgoal 24 steps along a route is, so
  its weakness on far goals may not apply here; and the one earlier data point favoured cost B.
- **Limits:** the setting is post hoc; both sets of test pairs have been used before (the first by J3, J4, J17
  to J19; the second by J4); the stored arms were run on other days and a rerun of an arm gives the same
  outcome on about 0.875 of pairs (J15), which adds noise but no bias; one run, one seed.
- **Stop rule:** one run of each arm. No other setting is tried after seeing it.

## J21: 90 seconds (written 2026-12-18, before any J21 episode that is kept)

**Why.** The author asked for more wandering time to be tested. J15 gave 1,050 tics in place of 350: the first
planner stayed flat (0.383 to 0.400) and the map memory gained (0.442 to 0.567, nearly all of it by tic 700).
The author did not say whether "more" meant longer or another kind of wandering; the assistant took it as
longer. A wandering rule that differs from the planner's own behaviour would be another stage.

- **What it attacks:** nothing is trained or changed; this measures whether the limit is time. The most it
  could show is the share of pairs each arm ever reaches: at tic 1,050 arm A had been within range in 0.517 of
  episodes and arm D in 0.767.
- **Cheap measurement first:** J15 is that measurement, and it says arm A will not gain.
- **Episode:** J15's, with 3,150 tics (90 seconds), read at tics 350, 1,050, 2,100 and 3,150 of the same run.
  `jepa/j21.py` sets the length and the marks and calls J15's code unchanged.
- **Pairs and arms:** J15's 120 pairs (the first 20 test pairs of each MAP01–03 source); arm A, arm D with its
  frozen settings (cost B), and random presses.
- **Lines, each with a paired bootstrap interval over the 120 pairs (10,000 draws, seed 0):**
  - "Still more time helps the first planner" if arm A's success at tic 3,150 minus tic 1,050 is above zero
    with the interval above zero.
  - "It helps it more than chance" if arm A's gain in ever-within-range from tic 1,050 to 3,150, minus the same
    gain for random presses, is above zero with the interval above zero.
  - "The memory keeps turning time into progress" if arm D's success at tic 3,150 minus tic 1,050 is above
    zero with the interval above zero.
  - Otherwise misses, reported as such.
- **Also reported, no line:** the same differences from tic 350; figures at tic 2,100; D minus A at tic 3,150;
  by start distance; how often tics 350 and 1,050 of these runs give the same outcome as J15's.
- **Said before the run:** I expect all three to miss. Arm A flat within ±0.03; random presses to keep gaining
  ever-within-range at least as fast as arm A; arm D flat or up by at most 0.03, since it had levelled off by
  tic 700.
- **Limits:** success is judged at the last tic, so an agent that arrives and leaves fails; the goals are
  still 2 to 5 seconds along a recording; three training maps, no monsters; these pairs were used by J3, J4
  and J15.
- **Stop rule:** one run of each arm. No tuning for the longer episode.

## J2's latency measured again on a quiet GPU (written 2026-12-18, before the measurement)

No new line. J2's line (a planning call of at most 250 ms, median, fp16 Core ML on the GPU) is read again
with `jepa.j2 --run ext/runs/pred2` on the rebuilt `pred2`, as the only job in the `gpu` queue. The job waits
up to 30 minutes for no other process to use more than half a core, then measures either way and records what
was running. The file measured beside the rebuild's jobs (177 ms median, 243 p95) is kept as
`results/j2_pred2_beside_rebuild_jobs.json`. Median and p95 are reported beside the engine baseline.
