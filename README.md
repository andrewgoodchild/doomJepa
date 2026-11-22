# doomJepa

A JEPA-style latent world model and planner for Freedoom, built and measured on one Mac. **The result is
mostly negative.**

**The task.** The agent is shown a picture taken somewhere else in the level (the goal image) and has 10 seconds
to walk there, with no reward, map or position to help. An attempt counts as a success if the agent ends within
64 map units (about two player-widths) of where the picture was taken, facing within 30° of the same way. Every
score below is the share of attempts that succeeded, so 0.33 means 33 in 100.

| Who is playing | Success rate |
|---|---|
| Random button presses | 0.02 (2 in 100) |
| This project's planner | 0.33 (33 in 100) |
| The same planner with the real game as its simulator, still judging by how alike the pictures look | 0.40 |
| The same again, but judging by true distance to the goal | 0.89 |

**What that shows.** The planner is far better than chance, but it succeeds mostly when the goal is nearby. Giving
it a perfect simulator barely helps (0.33 to 0.40), while giving it a perfect way to judge progress more than
doubles the score (0.40 to 0.89). So at the planner's half-second look-ahead, the weak part is how it judges
progress (the "cost": similarity between the predicted picture and the goal picture), not the learned world
model.

The project is closed (2026-11-22). A two-level planner over a longer horizon (J5) ended at its development
gates. Four follow-ups (J6 to J9, below) tested the remaining explanations, including a LeWM model trained on
Doom for a small budget and the published H-JEPA planners run on it, and did not change the result. Every pass
line was written before its run (`docs/PREREG.md`), and the misses are reported as misses. The full account is
`docs/WRITEUP.md`.

**How it was made:** the experiments were designed, coded, run and written up by Claude (Anthropic's coding
assistant) working with the author, who set the direction and took the decisions. The lab notebook records
which choices were whose. No hosted model was used for data, labels, judging or evaluation.

## What JEPA is

A Joint-Embedding Predictive Architecture predicts the future in a learned feature space, not in pixels.

- **Encoder:** turns a frame into a latent (here a frozen DINOv2 ViT-S/14, pooled to 48 tokens of 384 numbers).
- **Predictor:** given the last few latents and an action, predicts the next latent (here `pred2`, 12 transformer
  blocks, 4 context frames, one step is 4 game tics).
- **Planner:** samples action sequences, rolls the predictor forward, and keeps the sequence whose final predicted
  latent is closest to the latent of a goal image. There is no reward and no policy network.

The appeal is that nothing has to render pixels and nothing has to be trained with reward. This repo follows the
DINO-WM form of the idea: the encoder is pretrained and frozen, so only the predictor is trained here, and the
encoder itself was never trained with a JEPA objective.

### Why JEPA gets so much attention

JEPA is a serious bet about how to learn about the world, and most of the attention is about representation
learning, which is not what this repo tested.

**Why it got attention:**
- **The argument is appealing.** Predicting every pixel of the future spends capacity on things that cannot be
  predicted, such as texture and noise. Predicting in feature space lets the model ignore them, in contrast to
  generative video models.
- **Yann LeCun put his weight behind it.** His 2022 position paper framed JEPA as a path to machine intelligence
  that language models cannot reach. Much of the noise is that debate, not the results.
- **The representation results are good.** I-JEPA and V-JEPA learn image and video features that compete with the
  best self-supervised methods. DINOv2, used here, comes from the same family of ideas.
- **V-JEPA 2 showed robot planning.** Its authors report moving a real arm to goal images with no reward and
  little robot data, which made the "world model for planning" claim concrete.

## What was built

| Stage | Question | Reading |
|---|---|---|
| J2a | Does the planner fit 250 ms on the Neural Engine? | Only at the smallest size; the GPU is 3–11x faster, so the planner moved to the GPU |
| J1a | Does latent distance agree with distance in the map? | Cost check passed (0.70 agreement against 0.62 for pixels); a displacement probe read weak |
| J1 | Does the predictor know where an action leads? | First run failed (a float16 overflow), second passed |
| J2 | Does the trained planner fit the budget? | Pass: 162 ms a planning call on the GPU |
| J3 | Does it reach goal images in the real engine? | Pass on its line (0.33 against 0.02 random), far below the ceilings |
| J4 | Can a better cost close the gap? | One failed run and two weak readings |
| J5 | Does a hierarchy over a longer horizon help? | Ended at its gates: yes with a perfect model, no with a learned one |

## The main result

Success is standing within 64 map units and 30° of the goal pose at the end of a 10-second episode, on 300 start
and goal pairs from MAP01–03.

| Arm | At goal |
|---|---|
| Random actions | 0.023 |
| Planner, latent-distance cost | 0.330 |
| Planner, trained cost head | 0.330 |
| Latent-distance cost on the real engine's rollouts (120 pairs) | 0.400 |
| Pose cost on the real engine's rollouts (120 pairs) | 0.892 |
| Replaying the recorded actions (150 pairs from random-action recordings, read at the recording's own end) | 0.753 |

- **By distance from start to goal:** the planner scores 0.457 under 256 units, 0.239 at 256–512 and 0.045
  beyond (44 pairs).
- **Under the looser rule the planning papers use** (within range at any time in the episode): the planner
  scores 0.460 and random actions 0.227. The end-of-episode rule is the registered one.
- **The two engine rows differ only in the cost:** +0.492 for the pose cost (interval 0.400 to 0.583). The
  engine's gain over the learned predictor with the same latent cost is +0.075 (interval −0.008 to +0.158).
  The engine arms idle for 2 tics at each replan, which the learned planner does not.

## Why it failed

The planning signal failed, not the world model. Distance to a goal image in latent space only says which way
to go when the goal is nearly in view, and in first-person Doom it almost never is.

- **A perfect simulator did not fix it.** With the real engine in place of the learned predictor, the latent
  cost reached 0.40 and a cost on the true position 0.89. At this horizon the search and the model were not
  what held it back.
- **Success fell off with distance:** 0.46 under 256 units, 0.24 at 256–512 and 0.05 beyond.
- **Every repair kept the same weakness.** A trained cost head, a pose probe, a longer horizon, a top level
  handing down subgoals, a search with 50 times the evaluations and an encoder trained on Doom all still ask
  whether a predicted frame looks like a target frame. None beat the first planner with an interval clear of
  zero (the larger search leaned positive with the learned predictor: 0.417 against 0.300, −0.017 to +0.250).
- **A better feature score did not mean a better planner.** A small LeWM model trained on Doom ordered
  recorded frames by distance better than DINOv2 (0.651 against 0.564 on the far band) and planned much worse
  (0.033 against 0.300). That comparison changes the encoder, the predictor and the context at once, and the
  LeWM run was small (see J8 below).
- **Over a longer horizon the learned model is also a limit.** At 128 tics the real engine reaches 0.583 and
  the learned predictors 0.150 and 0.050 (J5).

### Why JEPA planning does not fit this problem

- **The cost is only local.** In a first-person view, two places a corridor apart share almost no image content,
  so their latents are simply "different" and the distance says nothing about which way to go. The row with the
  real engine's rollouts shows this: a perfect world model with the latent cost gets 0.40.
- **The horizon is short.** The planner looks 16 tics ahead. A level takes thousands of tics and runs through
  doors, switches and keys, and nothing within 16 tics of the player looks any more like the goal.
- **Doom has no goal image.** "Finish the level" is not a picture the planner can be handed. The task here was
  already a simplification (reach a pose seen in a recording), and it was still out of reach at range.
- **One frame is ambiguous.** Many corridors look alike, and the planner has no memory of where it has been.
- **There is no notion of reward.** Monsters, health and ammunition do not appear in a distance to a goal image.

A memory of the map with routing over it (J4, second design) lifted success to about 0.44 by handing the planner
nearby subgoals, and that gain replicated on fresh pairs. It needs pose-labelled recordings of each map and it
made things worse on maps the predictor was not trained on, so it is a navigation aid for known maps, not a way
to play.

### The hierarchy (J5)

LeCun's proposed answer to long horizons is a hierarchy: a top level that plans in coarse steps over a low
level. J5 tested the top level directly, planning 128 tics ahead in 16-tic steps on 60 development pairs.

| Model used for the 128-tic plan (trained cost head, except the last row) | At goal |
|---|---|
| The real engine | 0.583 |
| The real engine, 32 tics only | 0.417 |
| The 4-tic predictor rolled 32 steps | 0.150 |
| A predictor trained with a 16-tic step | 0.050 |
| The 16-tic planner on the same pairs (latent-distance cost) | 0.300 |

- **The horizon seems to matter:** with a perfect model, planning further ahead lifts success from 0.42 to
  0.58. That is just under the 0.60 registered as showing the horizon was a limit, so it was read as "between".
- **The learned models cannot use it:** both fall below the short planner. On recorded frames the 16-tic
  predictor's error changes little when its actions are shuffled (0.80–0.92 against 0.72–0.78), so it mostly
  predicts how a scene tends to change.
- **A newer encoder did not help the cost:** on recorded frames V-JEPA 2.1 ViT-B agreed with map distance as
  often as DINOv2 (0.703 against 0.700; worse in the far band, 0.517 against 0.564) and was much better at
  recognising a place (0.54 against 0.22 recall). It was not run in a planner.

**The common cause is the same as in the main result:** the latent cost cannot tell the planner which way a goal
lies unless it is nearly in view, and the levels stacked here did not fix that.

J5 ended by its stop rule before any test run.

### The follow-ups (J6 to J9)

| Question | Reading |
|---|---|
| Can a trained probe read pose from the frozen features and serve as the cost? (J6) | Not this probe: 0.200 on the real engine's rollouts, under plain latent distance (0.400). The probe itself was weak (median error 112 units against a 64-unit goal radius) |
| Does a top level that hands subgoal images to the short planner help? (J7) | No: 0.317 at best with a perfect top level, against 0.583 planning directly and 0.300 for the short planner |
| Does an inverse-dynamics loss make the top predictor use its actions? (J7) | No: 0.050 at goal |
| Is the planner under-searching? (J8, 320 samples × 30 iterations against 64 × 3) | Not shown: 0.333 against 0.367 with the real engine as the model; 0.417 against 0.300 with the learned predictor, interval −0.017 to +0.250 |
| Is an encoder trained on Doom a better cost than frozen DINOv2? (J8, LeWM through H-JEPA's code) | On recorded frames, yes: far-band agreement 0.651 against 0.564 |
| Does planning with that trained model beat the first planner? (J8) | No: 0.033 against 0.300, and 0.083 with an inverse-dynamics loss (an arm added after its reading) |
| Do H-JEPA's own planners do better on Doom? (J9, its flat and two-level gradient planners) | No: 0.083 and 0.017 flat, 0.067 two-level, 0.050 for that model's level 1 alone, all against 0.300 with intervals wholly under zero |

The hand-off fails for the same reason as everything else: the short planner cannot reach a subgoal image any
better than it reaches a goal image.

**What the J8 LeWM run was and was not.** The model is LeWorldModel's design trained through the copy bundled
in `kevinghst/H-JEPA`, with the changes in `docs/j8/`, for six epochs and one seed. It was planned with this
repo's discrete search, not LeWM's own solver. Its predictor barely beat copying the last latent on held-out
frames (error 0.0262 against 0.0282). The published two-level H-JEPA planner (T5) was registered and not run,
because its gate was missed. This is a small-budget port, not a test of those papers' claims.

**J9 ran the published planners after all.** The project was reopened to run H-JEPA's own flat and two-level
gradient planners, with a two-level model trained for 7 epochs on its four-room configuration. On the same 60
pairs they reach 0.017 to 0.083 against 0.300, and the two-level planner is not shown to beat its own level 1
(+0.017, interval −0.050 to +0.084). Fifteen tuning trials on separate pairs moved nothing. The limits are the
same: one seed, a small budget, and one change to H-JEPA's training step (`docs/j9/`).

### Why the published results may not carry over to Doom

- **The published tasks are a different setting.** The planning results read for this project are on tabletop
  arms, top-down mazes and similar scenes, where a goal image usually shares content with the current view.
  In a first-person corridor it usually does not, which is what the engine arms above measured. None of those
  papers claims first-person results.
- **Goals beyond the horizon are handled by hierarchy in the papers.** HWM and H-JEPA report gains from a top
  level that hands subgoal latents down, on AntMaze, PushT and robot arms. This repo's own versions of that
  hand-off did not help in Doom (J7), and the published H-JEPA planner itself was not run here.
- **Six codebases were read** (`facebookresearch/jepa-wms`, `kevinghst/HWM_PLDM`, `lucas-maes/le-wm`,
  `kevinghst/H-JEPA`, `facebookresearch/eb_jepa`, `galilai-group/stable-worldmodel`). Statements here about
  them come from reading code and abstracts, and may be out of date or wrong in detail.

## Does JEPA have a future?

An opinion, written at the close of the project. Probably yes as a way to learn features, and not yet as a
route to agents that act in the world.

- **Holds up:** the representation results (I-JEPA, V-JEPA), and short-range control from pixels with no
  reward, which worked here and which V-JEPA 2 reports on a real robot arm.
- **Not shown here:** acting over long horizons in a first-person view. The hierarchy papers report longer
  horizons in mazes and manipulation; this project could not reproduce that kind of gain in Doom with its own
  two-level designs.
- **Missing from the method:** any account of what to want. There is no reward, value or curiosity, so anything
  beyond "make the camera see this picture" has to come from elsewhere.
- **The likely role:** an ingredient (an encoder or a latent dynamics model) inside a system that also has
  value, memory and exploration.

**Limits of this evidence:** one task, one machine, one seed of each model, three maps, and a small training
budget. For most of the project the encoder was frozen and was not itself trained as a JEPA; the two models
trained end to end (LeWM, J8) had six epochs each. It is evidence about goal-image planning, not a verdict on the
whole idea.

## Where the approach does work

- **Short-range control from pixels with no reward:** 0.46 under 256 units against a random floor near zero.
- **Cheap dynamics:** the predictor trains in a few hours on one Mac and a planning call takes 162 ms.
- **Scenes where the goal stays in view,** such as the tabletop and top-down tasks in the JEPA planning papers.

Long-horizon play needs a learned long-range signal: a value function, a reach estimate or a hierarchy. That is
the subject of a separate follow-on project.

## Layout

| Path | Holds |
|---|---|
| `docs/WRITEUP.md` | the whole project in one document |
| `docs/J4_WRITEUP.md` | J4 (the map memory) in more detail |
| `docs/PROPOSAL.md`, `docs/PREREG.md` | the plan and the pass lines, written before the runs |
| `docs/LAB_NOTEBOOK.md` | what happened, in order, including the mistakes |
| `jepa/` | recorder, encoder, predictor, planner, memory and the stage scripts (`j5.py`, `bakeoff.py`, `headtest.py` for J5) |
| `docs/j8/` | the changes and configs used to train LeWM on Doom through H-JEPA's code |
| `results/` | the JSON behind every number |

## Reproducing it

- **Machine:** every number is from a Mac (M5 Max, 64 GB). Everything large lives on an external volume,
  `/Volumes/Scratch`, through symlinks under `ext/`, which is not committed.
- **Environment:** Python 3.13 with the pinned packages in `requirements.txt`. J8's training ran in a second
  environment (Python 3.11 with H-JEPA's own requirements); see `docs/j8/README.md`.
- **Data that is not in this repo:** the 1 million MAP01–03 frames were recorded by a companion
  project and are expected at `ext/data`. The MAP04 and MAP06 frames can be recorded with `jepa/record.py`.
- **Weights that are not in this repo:** for J5's encoder check, Meta's `vjepa2_1_vitb_dist_vitG_384.pt`, loaded
  into a model written in `jepa/vjepa21.py` and not compared against Meta's code. For everything else, the DINOv2
  ViT-S/14 state-dict file (`dinov2_vits14_pretrain.pth`) is loaded into a ViT written in `jepa/model.py`. Against Meta's own code it agrees exactly when Meta's
  position-embedding offset is set to 0, and to a mean cosine of 0.998 at Meta's default of 0.1
  (`results/j6_fidelity.json`).
- **Order of the scripts, main line:** `jepa/latency.py` (J2a), `jepa/encode.py`, `jepa/stage1.py` and
  `jepa/probe.py` (J1a), `jepa/train.py`, `jepa/j1.py`, `jepa/j2.py`, `jepa/costhead.py`, `jepa/j3.py` (J3, and
  J4's memory arms through `--arm D` and `--arm E` after `jepa/memory.py` and `jepa/arrive.py`), `jepa/j4.py`
  (J4's first design).
- **Later stages:** `jepa/j5.py`, `jepa/bakeoff.py`, `jepa/headtest.py` and `jepa/j5_actcheck.py` (J5 and J7),
  `jepa/j6.py` and `jepa/fidelity.py` (J6), `jepa/j8.py`, `jepa/j8_data.py`, `jepa/j8_embed.py`,
  `jepa/j8_measure.py` and `jepa/j8_export.py` (J8), `jepa/j9.py` with the configuration and diff in `docs/j9/`
  (J9). Each file's docstring gives its command.
- **Not everything can be rerun from this repo alone:** the 1 million frames and a few numbers quoted from
  training logs (the predictors' errors on recorded frames, the LeWM one-step check) live outside it.
- **Maps:** only the development maps in `doom/map_split.json` were used. The held-out maps were never played.

## References

Paper identifiers are as recorded in the lab notebook when each was read; several were read only as abstracts.

- **JEPA:** Y. LeCun, "A Path Towards Autonomous Machine Intelligence" (2022). I-JEPA and V-JEPA (Meta AI).
- **Encoders:** DINOv2 (`facebookresearch/dinov2`); V-JEPA 2 (arXiv 2506.09985) and V-JEPA 2.1 (`facebookresearch/vjepa2`).
- **Planning on frozen features:** DINO-WM (arXiv 2411.04983); the JEPA-WM study (arXiv 2512.24497, `facebookresearch/jepa-wms`).
- **Trained end to end:** LeWorldModel (arXiv 2603.19312, `lucas-maes/le-wm`); EB-JEPA (`facebookresearch/eb_jepa`).
- **Hierarchies:** HWM (arXiv 2604.03208, `kevinghst/HWM_PLDM`); H-JEPA (arXiv 2610.06805, `kevinghst/H-JEPA`).
  In this repo "H-JEPA" means LeCun's proposed hierarchy in J5 and J7, and that codebase in J8.
- **Game:** Freedoom, played through ViZDoom. Neither the game data nor any model weights are in this repo.

## Licence

The code is under the Apache 2.0 licence. The files in `docs/j8/` are derived from H-JEPA and carry its MIT
licence (`docs/j8/LICENSE-H-JEPA`). `jepa/model.py` is a ViT written here to load Meta's DINOv2
weights, and `jepa/vjepa21.py` is re-implemented from the text of `facebookresearch/vjepa2` (MIT licence).
