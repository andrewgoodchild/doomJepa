# Pre-registration

Pass lines and readings, written before each run. Changes made after seeing results go in `docs/LAB_NOTEBOOK.md`.

## J2a: does the planner fit the Neural Engine? Untrained weights (written 2026-11-10, before any measured run)

**Status of this entry:** drafted by Claude from the draft line in `docs/PROPOSAL.md`; the author has not yet confirmed
it. One smoke test was seen before writing (see the notebook, 2026-11-10); it is the reason the ANE-layout variant is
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

**Status of this entry:** drafted by Claude; the thresholds are Claude's and the author has not confirmed them. Seen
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
