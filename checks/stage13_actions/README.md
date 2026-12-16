# Stage 13 action learning check

Evaluates learned actions (`src/home_tower/motion.py`, `actions.py`, `stgcn.py`, `action_store.py`) on the poses the
real pipeline produced for public recordings, and compares the approaches the household could use. How actions are
learned and read is in [docs/action-learning.md](../../docs/action-learning.md).

**What this shows and what it doesn't.** Every number here comes from two public datasets filmed for fall detection:
GMDCSA24 (four people at home) and CAUCAFall (ten other people in another home). Walking, sitting down, standing up,
lying down and falling are the only actions with enough labelled examples, so they stand in for actions a household
would teach. No household action has been taught or recognized yet. The live server was driven over its HTTP API with
the real models and public clips (below), and the page was rendered in a headless browser, but nobody has used the page
with a real camera; the style results rest on four people.

**Two rounds.** The first round (commit `ac65df8`) compared the approaches and found the stream to be the weak part:
taught through the live server, none of the held-out person's six sit-downs and stand-ups was found. The second round
([below](#second-round-reading-movements)) found out why, changed how the stream is read and what the network is
given, and tested the result on people it had never seen. In short: recognition in a stream improved on every set of
people, the targets set for the round were not reached, and **unfamiliar movement is accepted far more often on new
people than the development people suggested**.

## Data and splits

- **Poses**: the YOLO11n-pose joints that the saved-video pipeline matched to each tracked person (cached by
  `checks/stage02_sitting/pose_cache.py`), not ground-truth skeletons.
- **Labels**: OmniFall's temporal segments (CC BY-NC-SA 4.0), labelled independently of this work. Neither poses nor
  labels are in Git; the results files hold only aggregate numbers.
- **GMDCSA24** (MIT licence; 4 people, 160 clips). Each labelled span of at least 0.5 seconds with a tracked person is
  a segment (34 too short or without a pose were skipped, 20 of them `fallen`). Actions (taught and recognized): `walk`
  62, `sit_down` 21, `stand_up` 16, `lie_down` 13, `fall` 77. Not actions, so anything recognized there is a false
  acceptance: `other` 72 (reading, writing, exercising, drinking: unfamiliar movement) and the static `sitting` 59,
  `standing` 34, `lying` 13, `fallen` 57.
- **CAUCAFall** (CC BY 4.0; 10 people, 100 clips of 720 x 480 at 20 frames a second: five kinds of fall, and walking,
  hopping, picking something up, sitting down and kneeling, once each per person). `fetch_caucafall.py` downloads the
  clips. Segments: `walk` 43, `sit_down` 10, `stand_up` 15, `fall` 47; `other` 33; `sitting` 20, `standing` 26,
  `lying` 1, `fallen` 36 (27 too short or without a pose were skipped). It has no `lie_down` to test.
- **Split by person, never by segment.** GMDCSA24's subjects 1 to 3 are development data: every threshold, level and
  rule of both rounds was chosen on them, leaving one of them out at a time. Each clip is one recording, so no
  recording, and no near-duplicate of one, is on both sides.
- **Subject 4** (38 action, 14 other and 40 static segments) was the first round's held-out person. The second round
  chose nothing on it, but was designed knowing its first-round results, so its numbers below are a comparison with the
  first round rather than a clean test.
- **CAUCAFall is the second round's clean test.** Its two questions were fixed before any result on it was seen, and
  every setting was frozen first: taught by the three development people, are these ten recognized (*cross-dataset*)?
  Taught by CAUCAFall's people 1 to 5, are people 6 to 10 recognized (*within-dataset*)? Nothing was changed after
  seeing its results.

## Approaches compared

| | Approach | Encoder |
|---|---|---|
| A | Handcrafted motion features, nearest demonstration | `motion-features/2` |
| B | Dynamic time warping over per-step features, nearest demonstration | `motion-dtw/2` |
| C | Pretrained ST-GCN++ embeddings (NTU60 2D joints) of the person-centred window, mean cosine distance to the three nearest demonstrations | `stgcnpp-ntu60-2d/3+86e1e77a` |
| D | Fine-tuned ST-GCN++ | **Not run**: [training/](../../training/README.md) is prepared for it |
| E | Personal style on top of the best action representation | Style statistics with C, below |

D was not run: there is no GPU here, and 189 action segments from four people would let a fine-tuned network learn
these four people rather than the actions. The training pipeline for it is written and tested on made-up clips only.

A and B are as in the first round, and every number of theirs outside the stream is unchanged to the last digit
(checked against the committed `results.json`). C changed in the second round: the first round's was
`stgcnpp-ntu60-2d/1+86e1e77a`, the same network given the joints where they were in the picture, compared with the
single nearest demonstration.

**Calibration** (`--calibrate`, development subjects only). For each approach, the setting that recognized the most
actions while accepting at most 5% of `other` segments, leaving one development person out at a time:

| | Threshold | Gate | Known actions recognized correctly | False acceptance, other / static |
|---|---|---|---|---|
| A | 0.152 | 0.7 | 22.5% | 3.4% / 9.8% |
| B | 0.086 | 0.7 | 13.2% | 3.4% / 5.7% |
| C, first round | 0.087 | 0.7 | 55.0% | 3.4% / 6.5% |
| C | 0.138 | 0.7 | 71.5% | 3.4% / 9.8% |

The per-action spread rule (thresholds from each action's own demonstrations) was tried for each and never helped.

## Results on the first round's held-out person

Library: all 151 action segments of subjects 1 to 3, as demonstrations. Test: all 92 segments of subject 4.

*Closed set* asks only which taught action is nearest, as if every segment were one of them. *Open set* is what the
product does: a segment is recognized only within the threshold and margin, so it may also read unknown, still or
insufficient.

| Approach | Closed-set accuracy | Closed-set macro F1 | Open-set macro F1 | Known recognized correctly | Recognized as the wrong action | Unknown AUROC, other / static | False acceptance, other / static |
|---|---|---|---|---|---|---|---|
| A · motion features | 71.1% | 0.657 | 0.111 | 13.2% | 0.0% | 0.615 / 0.764 | 0.0% / 2.5% |
| B · DTW | 60.5% | 0.463 | 0.075 | 7.9% | 0.0% | 0.603 / 0.774 | 0.0% / 2.5% |
| C, first round | 76.3% | 0.764 | 0.679 | 55.3% | 10.5% | 0.853 / 0.876 | 0.0% / 10.0% |
| **C · ST-GCN++** | 76.3% | 0.744 | 0.581 | 52.6% | 7.9% | 0.885 / 0.903 | 14.3% / 10.0% |

Open-set recall per action (subject 4 has 12 walks, 4 sit-downs, 2 stand-ups, 3 lie-downs and 17 falls, so single
segments move these a lot):

| Approach | walk | sit down | stand up | lie down | fall |
|---|---|---|---|---|---|
| A | 41.7% | 0% | 0% | 0% | 0% |
| B | 25.0% | 0% | 0% | 0% | 0% |
| C, first round | 50.0% | 50.0% | 100% | 100% | 47.1% |
| C | 58.3% | 50.0% | 100% | 33.3% | 47.1% |

**Finding.** A and B tell the actions apart reasonably when told that one of them is happening (71% and 61% closed
set), but they cannot tell an action from unfamiliar movement: their unknown AUROC against `other` is about 0.6, so to
keep false acceptance down they must reject nearly everything, and in the end they recognize only some walks. C
separates actions from unfamiliar movement far better.

**The second round's C is not better than the first round's on this person, segment by segment.** On the development
people, left out one at a time, it recognized 81.6%, 66.2% and 70.8% of the actions (first round: 73.7%, 49.2% and
47.9%) with 0 to 5% false acceptance of `other`. On subject 4 it recognized 20 of 38 against 21, separated known from
unknown a little better (AUROC 0.885 against 0.853), and at its looser threshold accepted 2 of the 14 `other` segments
where the first round accepted none. Two of the three lie-downs were lost. The gain measured on the development people
did not carry over to this person; it did, in part, to the ten people of CAUCAFall
([below](#people-never-seen-caucafall)).

**C is the default**, and A is what runs without the checkpoint. Neither is accurate enough to report an action as
certain: the page shows the score, recognized intervals can be confirmed or corrected, and nothing else in Home Tower
uses them.

### Few-shot enrollment

Each episode draws 1, 5 or 10 demonstrations per action from subjects 1 to 3 at random and tests on subject 4; mean
and standard deviation over 20 episodes.

| Approach | Shots | Closed-set accuracy | Open-set macro F1 | Known recognized correctly | False acceptance, other |
|---|---|---|---|---|---|
| A | 1 | 42.8 ± 9.3% | 1.4 ± 1.8% | 1.2 ± 1.5% | 0.0% |
| A | 5 | 54.9 ± 6.9% | 5.2 ± 2.4% | 4.9 ± 2.5% | 0.0% |
| A | 10 | 58.4 ± 4.9% | 8.5 ± 1.7% | 8.8 ± 2.1% | 0.0% |
| B | 1 | 40.1 ± 7.9% | 0.2 ± 0.7% | 0.1 ± 0.6% | 0.0% |
| B | 5 | 49.7 ± 5.9% | 1.7 ± 1.8% | 1.4 ± 1.5% | 0.0% |
| B | 10 | 50.8 ± 3.7% | 3.1 ± 1.7% | 2.8 ± 1.6% | 0.0% |
| C, first round | 1 | 53.8 ± 11.3% | 19.2 ± 9.4% | 18.0 ± 7.9% | 0.4 ± 1.5% |
| C, first round | 5 | 65.7 ± 5.4% | 40.6 ± 8.8% | 36.1 ± 5.5% | 3.9 ± 3.5% |
| C, first round | 10 | 69.8 ± 2.8% | 53.9 ± 7.5% | 43.6 ± 5.1% | 2.1 ± 3.3% |
| C | 1 | 53.2 ± 9.2% | 24.9 ± 12.2% | 21.8 ± 8.8% | 5.3 ± 5.5% |
| C | 5 | 62.5 ± 4.5% | 33.4 ± 7.3% | 32.2 ± 5.8% | 13.6 ± 6.4% |
| C | 10 | 61.6 ± 3.1% | 49.6 ± 7.2% | 42.2 ± 3.2% | 20.7 ± 3.8% |

One demonstration is not enough with any approach. **With five or ten demonstrations the second round's C is worse
than the first round's on subject 4**: fewer segments nearest to the right action (62% against 70% at ten), and 14% to
21% of `other` accepted against 2% to 4%. The same test run on the development people alone (two teach, the third is
tested, 20 episodes each) says the opposite: 27%, 47% and 57% recognized at 1, 5 and 10 demonstrations against 17%,
40% and 46% for the first round's C, with at most 3% of `other` accepted either way. So the development people do not
predict a new person here, and the threshold in particular is too loose for one.

### A new action, not seen in training

The encoders never change when an action is taught, so every taught action is new to the library. Whether it is new
to the pretrained network is another matter: NTU60 has *sit down*, *stand up* and *falling down*, but no lying down
and no one-person walk. C recognized 1 of subject 4's 3 lie-downs and 7 of 12 walks (above).
`projection_heads.new_action_5_shot_recall` in `results.json` repeats this with each action left out of the
projection heads' training and every action taught from 5 demonstrations of subjects 1 to 3 (closed set, 10
episodes): the raw ST-GCN++ embedding recognizes the held-out person's segments of it at 45% (fall) to 93% (lie down),
on 2 to 17 segments per action; the action head trained without it, at 65% to 95%.

### The same person later

Each person's other recordings as the library, each of their recordings in turn as the test (189 segments, closed
set): A 17.5%, B 13.8%, C 60.8% (first round 54.5%). Fewer demonstrations per action are available this way (one
person's), so this is lower than the cross-person result, not a sign that recognizing a returning person is harder.

### Harder conditions (held-out person, library from subjects 1 to 3)

| Approach | Change | Closed-set accuracy | Known recognized correctly | Read insufficient | False acceptance, other / static |
|---|---|---|---|---|---|
| C | none | 76.3% | 52.6% | 0.0% | 14.3% / 10.0% |
| C | resampled to the live preview's ~4 fps, with jitter | 76.3% | 57.9% | 5.3% | 14.3% / 7.5% (before stage 13.3: 7.1%) |
| C | hips, knees and ankles hidden | 68.4% | 42.1% | 13.2% | 7.1% / 7.5% |
| C | 30% of joints dropped at random | 21.1% | 10.5% | 71.1% | 0.0% / 0.0% |
| C | half the frames dropped | 78.9% | 55.3% | 2.6% | 7.1% / 12.5% |
| C | performed twice as fast | 73.7% | 52.6% | 0.0% | 14.3% / 10.0% |
| C | performed at half speed | 81.6% | 57.9% | 0.0% | 14.3% / 2.5% |

A and B are in `results.json`; they recognize 16% or less in every condition. With C, the live preview's frame rate,
dropped frames and a performance at half or twice the demonstrations' speed cost nothing measurable on 38 segments
(the first round lost up to 16 points to speed). Missing joints are mostly read as *insufficient* rather than guessed,
which is the intended behaviour. A hidden lower body costs a fifth of the recognitions, so demonstrations should be
recorded with the legs in view.

Stage 13.3's frame-rate bridge changes the ~4 fps row. The jittered 4 Hz schedule has a median interval of about
0.25 s, so gaps up to 0.625 s are now filled instead of 0.6 s. As a result, 2 of the 14 other movements are accepted
instead of 1, and AUROC against them falls from 0.814 to 0.771 (A: 0.618 to 0.582; B: 0.618 to 0.610). Recognition
of the known actions is unchanged. This cost is measured, not tuned away: the bridge was kept on its pre-registered
recognition guard ([stage13_3_protocol.md](stage13_3_protocol.md)).

## Second round: reading movements

### Why the six sit-downs and stand-ups were missed

The first round read every person every half second over a trailing window as long as each action's median
demonstration (2 seconds for these), and opened an interval after two agreeing readings. Subject 4's four sit-downs
and two stand-ups last 0.76 to 3.8 seconds. Replaying them reading by reading:

- **The window did not fit the action.** A 2-second window over a 0.8-second sit-down is mostly the standing before
  it and the sitting after it; over a 3.8-second one it is a part.
- **Five of the six begin within 0.2 seconds of the person's track.** A 2-second window is not filled until the
  action is over, so the readings during it were *insufficient*.
- **Two agreeing readings half a second apart need the action to fill two windows.** At most one reading was aligned
  with each of these actions; three of the six had exactly one recognized reading, which was then dropped.
- **Two of the six were not recognized even when cut out exactly**: there the representation, not the reading, failed.

### What changed

1. **Movements instead of fixed windows** (`motion.movements`, `ActionTracker`): the stream is cut where the posture
   changes or the body moves, and each movement is read once, as a whole, over its own 0.75 to 5 seconds; a movement
   going on is read every second. Someone who is not moving is not encoded at all.
2. **The person is centred and scaled before the network sees them** (`stgcn.prepare`), as the network's training
   people were.
3. **Mean distance to the three nearest demonstrations** instead of the single nearest. (The library never used an
   averaged prototype: each demonstration was already kept and compared separately.)
4. **The threshold again**, by the first round's rule: 0.138.

The first round's fixed-window reading is still there for comparison (`ActionTracker(movements=False)`).

### What was tried (development people only)

Segment by segment, leaving one development person out, each at the threshold that accepts at most 5% of `other`
(151 actions, so a few points are noise):

| What the network is given, how demonstrations are compared | Known recognized correctly |
|---|---|
| First round: joints where they are in the picture, nearest demonstration | 55% |
| Person centred and scaled, nearest demonstration | 58% |
| **Person centred and scaled, mean of the three nearest** | **72%** |
| Person centred and scaled, one averaged prototype per action | 62% |
| Joints where they are, mean of the three nearest | 64% |
| Joints where they are, one averaged prototype per action | 66% |
| Two or three k-means prototypes per action | 48% to 54% |
| Mean of the nearest 30% or 50% of an action's demonstrations | 62% |
| Averaged prototype and three nearest, combined | 66% to 68% |
| Distances divided by each action's own typical distance | 58% to 66%, up to 13% read as the wrong action |

Also tried and worse: scaling the person to 0.6, 1.0, 1.1 or 1.4 of the frame instead of 0.7 to 0.9; stretching a
short window over the network's 100 frames instead of repeating it; subtracting the library's mean embedding (unknown
AUROC 0.03 to 0.05 lower). The averaged prototype was the only rule that recognized lying down (60% of them) and has
the best average over actions, but recognizes far fewer overall. **Lying down is not recognized by the chosen rule on
the development people (0 of 10 in a stream)**; that is a limit of this embedding, not of the reading.

As a stream (`action_eval.py --ablate` writes `ablation_results.json`): each development person's 40 or so clips read
through `TrackSegments` and `ActionTracker`, taught by the other two; 151 labelled actions, 73 of them shorter than
2 seconds. An action is found when a recognized interval of its name overlaps it within half a second; an interval is
right when it overlaps a labelled action of its name. One setting changed per row.

| Reading | F1 | Actions found | Intervals right | Short actions found | Wrong intervals a minute | Windows encoded a minute | At ~4 fps: F1 | Short found | Wrong a minute |
|---|---|---|---|---|---|---|---|---|---|
| First round's code and encoder | 0.609 | 49.7% | 78.6% | 38.4% | 1.37 | 214 | 0.519 | 27.4% | 0.60 |
| **Movements (the product)** | **0.668** | 60.3% | 75.0% | 57.5% | 2.02 | **49** | **0.639** | 49.3% | 1.86 |
| Fixed windows, new encoder | 0.597 | 51.7% | 70.8% | 43.8% | 2.15 | 129 | 0.598 | 43.8% | 1.93 |
| Movements, threshold x 0.8 | 0.638 | 53.6% | 78.8% | 47.9% | 1.44 | 49 | 0.606 | 42.5% | 1.13 |
| Fixed windows, threshold x 0.8 | 0.598 | 49.0% | 76.8% | 41.1% | 1.44 | 129 | 0.580 | 37.0% | 1.20 |
| Movements, threshold x 1.2 | 0.679 | 65.6% | 70.3% | 64.4% | 2.81 | 49 | 0.659 | 57.5% | 2.53 |
| Fixed windows, threshold x 1.2 | 0.602 | 57.0% | 63.8% | 52.1% | 3.26 | 129 | 0.586 | 45.2% | 2.99 |
| Movements, one reading opens an interval while it goes on | 0.675 | 70.2% | 65.1% | 72.6% | 3.85 | 49 | 0.659 | 61.6% | 3.12 |
| Movements, three agreeing readings while it goes on | 0.652 | 57.6% | 75.0% | 57.5% | 1.89 | 49 | 0.635 | 49.3% | 1.53 |
| Fixed windows, one reading opens an interval | 0.631 | 68.9% | 58.2% | 64.4% | 5.35 | 129 | 0.597 | 58.9% | 5.32 |
| Fixed windows, three agreeing readings | 0.542 | 40.4% | 82.4% | 35.6% | 0.85 | 129 | 0.465 | 24.7% | 0.27 |
| Fixed windows, a reading every 0.25 s | 0.603 | 58.9% | 61.7% | 56.2% | 3.85 | 258 | 0.605 | 52.1% | 3.19 |
| Fixed windows, a reading every 1 s | 0.478 | 33.1% | 86.0% | 26.0% | 0.52 | 66 | 0.423 | 23.3% | 0.13 |
| Fixed windows, every window 1 s | 0.622 | 53.6% | 74.1% | 50.7% | 1.89 | 107 | 0.597 | 42.5% | 1.06 |
| Fixed windows, every window 1.5 s | 0.595 | 51.0% | 71.4% | 43.8% | 2.09 | 107 | 0.607 | 46.6% | 1.40 |
| Fixed windows, every window 2 s | 0.602 | 51.7% | 72.1% | 43.8% | 2.02 | 107 | 0.601 | 43.8% | 1.86 |
| Fixed windows, every window 3 s | 0.594 | 49.0% | 75.3% | 39.7% | 1.57 | 107 | 0.604 | 42.5% | 1.46 |
| Movements, distance to the nearest demonstration only | 0.634 | 63.6% | 63.2% | 61.6% | 3.72 | 49 | 0.639 | 53.4% | 2.73 |
| Movements, mean distance to every demonstration | 0.470 | 33.8% | 77.3% | 28.8% | 0.98 | 49 | 0.455 | 23.3% | 0.80 |
| Movements, read every 0.5 s while it goes on | 0.660 | 62.3% | 70.3% | 61.6% | 2.67 | 69 | 0.637 | 50.7% | 2.19 |
| Movements, none shorter than 1.5 s | 0.627 | 53.0% | 76.9% | 46.6% | 1.57 | 35 | 0.610 | 42.5% | 1.46 |
| Movements, none longer than 2 s | 0.670 | 62.3% | 72.5% | 57.5% | 2.35 | 49 | 0.636 | 49.3% | 1.79 |

The first row is the code of commit `ac65df8` scored by the same function (it reproduces that commit's subject-4
numbers exactly).

- **Reading movements beats fixed windows with the same encoder** by 0.07 of F1 at full rate and 0.04 at the live
  rate, finds a third more of the short actions at full rate, and gives the network 38% as many windows.
- **No fixed window does what fitting the window to the movement does**: 1, 1.5, 2 and 3 seconds all give 0.59 to
  0.62.
- **The two-agreeing-readings rule trades found actions for wrong ones** in both ways of reading. With one reading
  enough, 73% of the short actions are found at full rate, the only row to pass 70%, with nearly twice the wrong
  intervals. It was kept at two for a movement going on; a whole movement needs one.
- **Reading more often is not the answer**: twice the readings of fixed windows find a little more and double the
  wrong intervals; half the readings miss two thirds.
- Tried and dropped on the way (earlier runs of the same clips, at thresholds 0.12 to 0.16): reading each movement
  over its own window *and* each action's trailing window (F1 0.68 at 168 windows a minute, against 0.67 to 0.68 at 49
  to 69 for the movement's window alone); reading only movements that have ended (0.65 to 0.67 at 18 windows a minute,
  but nothing is shown while a long action goes on).
- Walking is what is missed most (18 of 50): a short walk into a sit-down or a fall is over before two readings of it
  agree.

### On the first round's held-out person

Subject 4's 37 clips (272 seconds), taught by all 151 development actions:

| Reading | F1 | Actions found | Short actions found | Intervals (right) | Wrong a minute | Windows encoded a minute |
|---|---|---|---|---|---|---|
| First round's code, full rate | 0.516 | 16 of 38 (42.1%) | 44.8% | 24 (66.7%) | 1.76 | 106 |
| **Movements**, full rate | **0.592** | 19 of 38 (50.0%) | 48.3% | 29 (72.4%) | 1.76 | 50 |
| Fixed windows, new encoder, full rate | 0.531 | 17 of 38 (44.7%) | 37.9% | 26 (65.4%) | 1.98 | 106 |
| First round's code, ~4 fps | 0.444 | 12 of 38 (31.6%) | 27.6% | 16 (75.0%) | 0.89 | 91 |
| **Movements**, ~4 fps | **0.540** | 17 of 38 (44.7%) | 44.8% | 25 (68.0%) | 1.80 | 35 |
| Fixed windows, new encoder, ~4 fps | 0.520 | 16 of 38 (42.1%) | 37.9% | 25 (68.0%) | 1.80 | 88 |

Of the six sit-downs and stand-ups, movements found 2 of 4 and 1 of 2 at either rate (first round: 1 and 0); falls 12
of 17 (9); walks 2 of 12 (4 at full rate, 1 at the live rate); lie-downs 2 of 3 at full rate and none at the live
rate (2). A and B found 1 or 2 of the 38 however they were read. The first round's rows are that commit's code
scored again here; at full rate they are the numbers it reported, and at the live rate, where the frames kept are
drawn at random, it reported 11 found and 13 intervals from another draw.

Stage 13.3's frame-rate bridge left the movements rows unchanged. Its one difference there: one wrong interval is
now true lie-down rather than other movement. The fixed-windows row at ~4 fps changed: it had 24 intervals (70.8%
right), F1 0.528 and 1.57 wrong a minute.

### People never seen: CAUCAFall

`action_eval.py --fresh` writes `fresh_results.json`. Every setting as above; "first round" is commit `ac65df8`'s
code on the same poses.

Segment by segment:

| Taught by | Version | Known recognized correctly | Recognized as the wrong action | Unknown AUROC, other / static | False acceptance, other / static |
|---|---|---|---|---|---|
| The three development people (115 actions tested) | First round | 24.3% | 9.6% | 0.655 / 0.651 | 9.1% / 15.7% |
| | **C** | **47.8%** | 13.9% | 0.722 / 0.686 | **33.3% / 36.1%** |
| CAUCAFall's people 1 to 5 (64 actions of people 6 to 10) | First round | 50.0% | 7.8% | 0.681 / 0.746 | 25.0% / 20.9% |
| | **C** | **64.1%** | 7.8% | 0.668 / 0.750 | **37.5% / 27.9%** |

As a stream:

| Taught by | Reading | F1 | Actions found | Intervals right | Short actions found | Wrong a minute | Windows encoded a minute |
|---|---|---|---|---|---|---|---|
| Development people | First round's code, full rate | 0.300 | 22.6% | 44.6% | 5.0% | 2.58 | 106 |
| | **Movements**, full rate | **0.499** | 49.6% | 50.3% | 45.0% | 5.45 | 62 |
| | Fixed windows, new encoder, full rate | 0.469 | 41.7% | 53.5% | 27.5% | 3.80 | 106 |
| | First round's code, ~4 fps | 0.230 | 15.7% | 43.2% | 10.0% | 1.82 | 92 |
| | **Movements**, ~4 fps | **0.480** | 47.0% | 49.0% | 32.5% | 5.60 | 57 |
| | Fixed windows, new encoder, ~4 fps | 0.437 | 37.4% | 52.7% | 27.5% | 3.20 | 92 |
| CAUCAFall's people 1 to 5 | First round's code, full rate | 0.452 | 37.5% | 56.9% | 4.3% | 2.81 | 207 |
| | **Movements**, full rate | **0.622** | 62.5% | 61.9% | 39.1% | 4.08 | 62 |
| | Fixed windows, new encoder, full rate | 0.518 | 46.9% | 57.8% | 13.0% | 3.44 | 207 |
| | First round's code, ~4 fps | 0.333 | 21.9% | 69.6% | 0.0% | 0.91 | 180 |
| | **Movements**, ~4 fps | **0.511** | 42.2% | 64.9% | 30.4% | 2.58 | 55 |
| | Fixed windows, new encoder, ~4 fps | 0.478 | 37.5% | 65.9% | 21.7% | 1.94 | 180 |

- **More is found, in every row**: F1 from 0.23 to 0.45 up to 0.48 to 0.62, and the short actions from at most one
  in ten to a third or more. Reading movements adds to the new encoder in every row as well.
- **Far too much unfamiliar movement is accepted.** A third of CAUCAFall's hopping, picking up and kneeling is read as
  a taught action, and one and a half to three times as many wrong intervals a minute are recorded as in the first
  round, mostly on `other` and on movement on the floor after a fall. The threshold was chosen to accept at most 5%
  of the development people's unfamiliar movement, and did (3.4%); on these people it accepts 33% to 38%. The
  embedding hardly separates known from unknown here at all (AUROC 0.67 to 0.75, against 0.87 to 0.98 for each
  development person), so no threshold would give both.
- **Standing up is hardly ever recognized** (2 or 3 of 15 taught by the development people; none of 9 taught by
  CAUCAFall's own). Taught by the development people, walking is found best (33 of 43 at full rate) and falls 19 of
  47; taught by CAUCAFall's people, falls 21 of 24.
- `--fresh` was run twice. Between the runs only the evaluation changed, so that fixed windows at the live rate see
  the same sampled frames as movements; no other number moved.

### Against the round's targets

| Target | Development people | Subject 4 | CAUCAFall, taught by development people | CAUCAFall, taught by its own |
|---|---|---|---|---|
| Stream event F1 above 0.70 | 0.668 (0.639 at ~4 fps) | 0.592 (0.540) | 0.499 (0.480) | 0.622 (0.511) |
| Short-action recall above 70% | 57.5% (49.3%) | 48.3% (44.8%) | 45.0% (32.5%) | 39.1% (30.4%) |
| Known actions recognized above 80% | 71.5% | 52.6% | 47.8% | 64.1% |
| Unknown AUROC above 0.90, other / static | 0.87 to 0.98 / 0.89 to 0.97 by person | 0.885 / 0.903 | 0.722 / 0.686 | 0.668 / 0.750 |
| Unknown false acceptance below 5% (`other`) | 3.4% | 14.3% | 33.3% | 37.5% |

**None of the recognition targets is met on people the settings were not chosen on**, and only the false-acceptance
target is met on the development people themselves. The pretrained embedding is the limit: it does not separate these
actions from unfamiliar movement on a new camera, and no way of reading it changes that. That is what the training
pipeline is for.

### Teaching through the live server

`live_teach.py` does what a household would do in the page, over the same HTTP API, with the real models: it starts
`camera_server.py` with ST-GCN++, plays GMDCSA24 clips to it in real time, presses Record a moment before a labelled
sit-down or stand-up of a development person and Stop a moment after, and teaches it; then plays subject 4's six
clips with a sit-down or stand-up, and three without. Five recordings per action were made, from the first clips in
order, or from the three development people in turn.

| | First round | Second round |
|---|---|---|
| Recordings taught, of 10 (clip order / people in turn) | 9 / 9 | 7 / 7 |
| Sit-downs found, of 4 | 0 / 0 | 0 / 1 |
| Stand-ups found, of 2 | 0 / 0 | 0 / 0 |
| Recognized intervals (wrong) | 1 (1) / 1 (1) | 1 (1) / 2 (1) |
| Unfamiliar-movement intervals | 10 / 11 | 6 / 6 |
| Frames a second while testing | 5.8 / 5.9 | 3.9 / 4.0 |

**Through the live server, the six sit-downs and stand-ups are still missed: one of them was found in one of the two
runs.** Three things separate this from the stream results above, and the first two were checked:

- **Few demonstrations.** The same ten demonstrations cut from the labels and the same six clips, read offline
  (`ActionTracker` on the cached poses): 3 of 6 found at full rate, and 2, 2 and 3 of 6 at the live rate over three
  random frame schedules (fixed windows: 2 of 6 at full rate, 0 to 3 at the live rate). With all 151 development
  demonstrations it is also 3 of 6. So about half is what this encoder reaches on these six, however many
  demonstrations it has.
- **The background worker loses nothing.** The same frames paced in real time through the `ActionWorker`, as the
  server reads them, gave the same actions and intervals as reading at once (2, 2 and 3 of 6 both ways).
- **What the server was given.** The machine was busier during this run than in the first round (3.9 frames a second
  while testing against 5.8, with stalls). In each run two recordings were refused by the quality checks (a body
  unseen for 0.7 to 1.3 seconds in the middle, or seen half of the time or less), and one more as in the first round,
  where the tracker lost the person. So 7 demonstrations were taught instead of 9, as few as two of an action, and
  the test clips were seen with the same stalls. This part was not separated further.

Recording, the quality checks (the refusals above are the checks working), teaching, reading in the background, and
storing intervals and review candidates all ran through the live server.

### Wrong labels

Five demonstrations per action from subjects 1 to 3, one walk among them labelled as another action (20 episodes):
C's open-set recognition of subject 4's actions falls from 31.4% to 30.7%. Taught last, the wrongly labelled walk was
held back with the "looks more like another action" warning in 35% of episodes; 1 of 100 correctly labelled
demonstrations was. The warning compares a new demonstration with single demonstrations, not with the mean of three
as a reading does: with the mean it noticed 8% of 200 such walks among the development people's demonstrations,
against 34% (and warned wrongly about 0.1% against 1.8%). The page lets a demonstration be moved or deleted.

### Restart and storage

Every third action segment of subjects 1 to 3 (51 demonstrations) was taught through the history file, which was then
closed and opened again, as after a restart. Readings on subject 4 were identical before and after. Stored sequences are
float16: compared with readings from unstored float64 sequences, A and B agree on every segment and C on 94.6%. The file
held 565 KB (A) to 754 KB (B, with its longer prototypes).

### Crossing and track changes

A local recording in which two people cross (cached pipeline poses, 621 frames), replayed through `TrackSegments` and
the action tracker with C: 4 segments, ended by a lost track (2) or the end of the clip (2), no segment with two track
IDs, and all 3 action intervals inside the segment they belong to. Motion is buffered per segment, so a buffer never
joins two people or two sides of a gap; `tests/test_actions.py` and `tests/test_motion.py` cover a crossing and a long
gap.

## Style: how an action is performed

Style is the fourteen body-relative statistics in `motion.style_statistics`: duration, mean and peak speed, peak limb
speed, smoothness, vertical and limb amplitude, forward lean and its range, knee range, time to peak speed, how the
two arms and the arms and legs move together, and hand preference; no pixel position. The last four were added in the
second round. Measured on the 186 action segments of all four people with enough visible body, each recording left
out in turn (z-scored, nearest centroid of the other recordings):

| Representation | Tells the person, within an action (chance 25%) | Tells the action (chance 20%) |
|---|---|---|
| Style statistics | 36.8% | 74.7% |
| ST-GCN++ action embedding | 43.8% | 83.9% |

**Is one person's style the same on another occasion?** GMDCSA24's own notes give each recording's time of day and
clothing; a person's recordings with the same notes are one occasion (2, 5, 6 and 3 occasions for the four people).
Over pairs of performances of the same action, by z-scored distance between their style statistics:

| Pairs | Number | Median distance |
|---|---|---|
| Same person, same occasion | 402 | 1.156 |
| Same person, another occasion | 848 | 1.229 |
| Different people | 3,744 | 1.265 |

A person's performance on another occasion is nearer than another person's 53.1% of the time, where 50% is chance
(each statistic alone: 48% to 54%), and performances from one occasion are nearer each other than a person's from two
55.2% of the time. **On this data a person's style is not measurably the same from one occasion to the next**: the
occasion, and how a 2D pose happens to be read that day, matter as much as who it is. Four people filmed for another
purpose cannot show that style is never stable, but there is nothing here on which an identity could be based, and the
product bases none on it.

Optional projection heads (`projection.py`: a shared two-layer trunk and two heads on the ST-GCN++ embedding, trained
with supervised contrastive losses on two thirds of the development people's recordings, tested on the other 34
recordings):

| | Tells the person (chance 33%) | Tells the action (chance 20%) |
|---|---|---|
| Style head | 51.0% | 44.6% |
| Action head | 37.4% | 96.6% |
| Raw ST-GCN++ embedding | 49.0% | — |

On the held-out person the action head was nearest to the right action more often than the raw embedding compared
with single demonstrations (76.3% against 71.1%), and separated unknown movement far worse (AUROC 0.709 against
0.885).

**Finding.** The representations separate only partly. The style statistics and the learned style head carry
something of the person within one set of recordings (37% and 51% against chance of 25% and 33%), but they also carry
the action, the action embedding carries the person as much, and across occasions almost nothing of the person is
left. So the product **does not use the heads**, and **never uses style to identify anyone**: a profile's movement
characteristics are medians of the style statistics of the performances already attributed to it through the Stage 3
assignment, compared with everyone else's, and shown only when the household turns them on for that member. The
median statistics per person (`results.json`, `style.median_style_by_subject`) show the kind of difference that can be
shown: subject 1 sits down with a 35° forward lean, subject 4 with 9°.

**False personal attribution** is prevented by construction rather than measured: style and intervals attach to a
person only through a segment's assignment, an unassigned segment counts for nobody, and teaching from an unassigned
person needs explicit approval and stays unattributed. `tests/test_action_store.py` and `tests/test_action_server.py`
check each of these. How often Stage 3 assigns a segment to the wrong person is Stage 3's own check.

## CPU cost

All on this machine's 12-thread CPU, which also runs a Kubernetes cluster and other services (a load average of 3 to
14 from them alone during these runs).

**The machine was busier in the second round than in the first.** The same no-action live run gave 5.2 and then 3.4
frames a second minutes apart, and one ST-GCN++ window on one thread took 131 to 209 ms (first round: 114 ms; 69 ms
on a quiet machine). So separate runs are not compared below; each comparison was made within one run or alternating.

**Per reading** (`results.json`, `latency`, measured by `--timing`: one window at a time on one PyTorch thread, best
of three):

| Approach | Encode a window | Compare with the library (151 demonstrations) |
|---|---|---|
| A · motion features | 2.5 ms | 5.3 ms |
| B · DTW | 2.0 ms | 52.5 ms |
| C · ST-GCN++ | 159.0 ms | 3.5 ms |

The second round's encoder costs what the first round's did (the same network; 40 windows each, alternating, medians
of 149 and 204 ms against 209 and 131 ms). What changed is how many windows it is given, and what is done to decide:

| | First round's code | Fixed windows, new encoder | **Movements** |
|---|---|---|---|
| Windows encoded a minute per person, development clips | 214 | 129 | **49** |
| Subject 4's clips | 106 | 106 | **50** |
| CAUCAFall, taught by the development people | 106 | 106 | **62** |
| CAUCAFall, taught by its own people | 207 | 207 | **62** |

These clips were chosen for their actions; with movements, someone sitting still costs no window at all. Cutting a person's recent stream into movements, which
replaces those windows, took 3.5 ms (median; 10.4 ms at the 90th percentile) every half second per person, measured
on the same busy machine on which one window took 172 ms.

**Camera speed** (`speed.py --mode paired`): GMDCSA24 subject 4 ADL clip 20 (640 x 480, one person), played over and
over at its own speed to the live server's `CameraPreview` with YOLO26s and YOLO11n-pose, the 151 development
demonstrations as the library, and action learning turned on and off every 60 frames within one process (720 frames,
the first 5 of each block not timed):

| | Frames a second, off → on | Change | Median frame, off → on | Readings a second while on |
|---|---|---|---|---|
| **ST-GCN++, second round** | 3.99 → 3.81 | −4.5% | 213 → 219 ms (+2.8%) | 0.51 |
| again | 4.94 → 4.70 | −4.9% | 181 → 185 ms (+2.5%) | 0.46 |
| ST-GCN++, first round's code | 5.41 → 5.20 | −4.0% | 173 → 178 ms (+2.9%) | 0.46 |
| again | 3.21 → 2.69 | −16.3% | 279 → 292 ms (+4.7%) | 0.37 |
| Motion features, second round | 2.38 → 2.50 | +5.0% | 351 → 349 ms (−0.5%) | 0.50 |

With ST-GCN++ on, the camera lost 4% to 5% of its frames a second in both runs of the second round's code, about 3%
by the median frame. The four runs' off rates (3.2 to 5.4) show how much the machine itself moved, and the +5% for
the motion features is that noise, not a gain: the cost is a few percent and under the 10% target, and this
measurement cannot say more exactly than that. The first round's code cost the same or more.

Two earlier ways of measuring this did not work and are kept only as a warning. Separate live runs (`--mode live`)
gave none 5.21 and 3.42, second round 3.81 and 4.59, first round 3.68 and 5.45 frames a second: no order at all. And
`live` and the first paired runs sent every frame of the clip in turn, which at 4 frames a second plays a 30 fps
clip eight times slower than life: the person hardly moves, and almost nothing was read (0 to 5 readings in 300
frames), so those runs measured action learning doing nothing.

**Saved video** (`--mode replay`, the whole pipeline once each, in this order): 5.04 frames a second without actions,
4.56 with the second round's ST-GCN++ and 4.13 with the first round's; 8 readings and 2 intervals in 17 seconds of
video either way. Eight readings cost about one second of 105, so the differences between these three runs are the
machine's.

**Memory**: 564 to 578 MB peak without actions and 592 to 611 MB with ST-GCN++ in separate runs (597 to 648 MB in
the paired runs, which also hold the clip's frames). The evaluation script itself peaks at 2.4 GB because it holds every segment's encodings; that is not the
product's footprint.

## ONNX export

`onnx_check.py`, run from a separate environment with `onnx` 1.23.2 and `onnxruntime` 1.23.2 (nothing was installed
into `.venv`), writes `onnx_results.json`. The exported file is 5.65 MB and passes ONNX's checker.

| | PyTorch | ONNX Runtime |
|---|---|---|
| Embeddings of all 413 GMDCSA24 segments | — | largest difference 0.00001 (values are about 0.56), lowest cosine similarity 1.000000 |
| Subject 4: known recognized correctly / as the wrong action | 52.6% / 7.9% | 52.6% / 7.9% |
| Closed-set accuracy | 76.3% | 76.3% |
| Unknown AUROC, other / static | 0.885 / 0.903 | 0.885 / 0.903 |
| False acceptance, other / static | 14.3% / 10.0% | 14.3% / 10.0% |
| Readings that differ, of 92 | — | 0 |
| One window, one thread, median (90th percentile) | 204 ms (275) | 109 ms (137) |
| Three windows together | 491 ms (638) | 295 ms (368) |

The accuracy is the same reading for reading. ONNX Runtime took about half the time per window on one thread (an
earlier run the same day: 52 ms against 144 ms). The product
still runs the PyTorch network: using the export would add `onnxruntime` as a dependency, which is a decision for the
household's maintainer, and at one window a second or less per moving person the encoder is not what limits the
camera (above).

## Stage 13.3: low frame rates, guided teaching, household validation

[Release readiness](stage13_3_report.md) · [pre-registration and dated notes](stage13_3_protocol.md) ·
[household protocol](household_protocol.md). `low_fps.py` tests demonstrations and recognition at 2 to 5 frames a
second, on cached poses and through real detection and pose; `enrollment.py` compares trimming, diverse
demonstrations and completeness checks. Benchmark numbers at the clips' own rate are unchanged.

## Stage 13.4: household validation

[Household report](stage13_4_household_report.md). **No household session has been run yet**, so Stage 13 is not
household-validated and is not to be merged. What this stage added:
- the household tool, extended and rehearsed against the real server (`household_rehearsal.py`);
- the 13.3 regressions traced on the development data (`stage13_4_investigation.json`, scripts in `stage13_4/`);
- privacy checks.

## Reproduce

```bash
.venv/bin/python checks/stage13_actions/action_eval.py --check      # all protocols, compared with results.json
.venv/bin/python checks/stage13_actions/action_eval.py --calibrate  # the development-only calibration above
.venv/bin/python checks/stage13_actions/action_eval.py --ablate     # the development-only stream table
.venv/bin/python checks/stage13_actions/action_eval.py --fresh      # CAUCAFall, with nothing left to choose
.venv/bin/python checks/stage13_actions/action_eval.py --timing     # remeasure the timings, with the machine idle
.venv/bin/python checks/stage13_actions/speed.py VIDEO --actions features|stgcnpp --mode paired
.venv/bin/python checks/stage13_actions/speed.py VIDEO --actions none|features|stgcnpp --mode replay|live
.venv/bin/python checks/stage13_actions/live_teach.py     # live server, real models; rewrites live_teach_results.json
```

`--check` needs the cached poses (`checks/stage02_sitting/pose_cache.py`), the OmniFall labels in
`videos/stage2-public/omnifall/labels`, and the ST-GCN++ checkpoint (README setup); timing keys are left out of the
comparison. `--fresh` also needs CAUCAFall: `fetch_caucafall.py`, then
`pose_cache.py ../stage13_actions/caucafall_clips.json --name caucafall` (about two hours here). `speed.py` and
`live_teach.py` need the clips and the YOLO weights; their timings differ on every run. `onnx_check.py` says in its
first lines how to run it without installing anything into `.venv`.

## Limits

- Five fall-dataset actions by fourteen people, filmed for fall detection, stand in for household actions. Every
  setting was chosen on three of those people. **The threshold chosen on them accepts a third of other people's
  unfamiliar movement** in another home; a household's own actions, camera and people will need it set again, and
  until the embedding is trained for this (see [training/](../../training/README.md)) a recognized interval is a
  suggestion to confirm.
- In a stream, half of the actions of people never seen are found and half of the recognized intervals are right.
  Short actions are found a third to a half of the time. Lying down and, on CAUCAFall, standing up are hardly
  recognized at all.
- CAUCAFall has now been used once. Anything chosen from here on with its results in mind needs other people to test
  it.
- Skeleton only: actions that differ by the object handled (drinking or eating, a phone or a cup) or happen mostly
  toward the camera look alike. Objects touching the person are reported with an interval ("near chair"), never used
  to match.
- The pretrained network saw sitting down, standing up and falling in training; how it does on movements unlike
  anything in NTU60 is shown only for lying down and walking, on few segments.
