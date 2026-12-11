# Stage 13 action learning check

Evaluates learned actions (`src/home_tower/motion.py`, `actions.py`, `stgcn.py`, `action_store.py`) on the poses the
real pipeline produced for public recordings, and compares the approaches the household could use. How actions are
learned and read is in [docs/action-learning.md](../../docs/action-learning.md).

**What this shows and what it doesn't.** Every number here comes from GMDCSA24, a public dataset of four people at home
walking, sitting down, standing up, lying down and falling, filmed for fall detection. Those are the only actions with
enough labelled examples, so they stand in for actions a household would teach. No household action has been taught
or recognized yet. The live server was driven over its HTTP API with the real models and public clips (below), and
the page was rendered in a headless browser, but nobody has used the page with a real camera; the style results rest
on four people.

## Data and splits

- **Poses**: the YOLO11n-pose joints that the saved-video pipeline matched to each tracked person in all 160 GMDCSA24
  clips (cached by `checks/stage02_sitting/pose_cache.py`), not ground-truth skeletons.
- **Labels**: OmniFall's temporal segments for GMDCSA24 (CC BY-NC-SA 4.0), labelled independently of this work.
  Neither poses nor labels are in Git; `results.json` holds only aggregate numbers.
- **Segments**: each labelled span of at least 0.5 seconds with a tracked person, cut from that clip's pose stream (34
  too short or without a pose were skipped, 20 of them `fallen`). Actions (taught and recognized): `walk` 62, `sit_down`
  21, `stand_up` 16, `lie_down` 13, `fall` 77. Not actions, so anything recognized there is a false acceptance: `other`
  72 (reading, writing, exercising, drinking: unfamiliar movement) and the static `sitting` 59, `standing` 34, `lying`
  13, `fallen` 57.
- **Split by person, never by segment.** Subjects 1 to 3 are development data: every threshold, gate and setting was
  chosen on them (`--calibrate`, leaving one of them out at a time). **Subject 4 is held out**: 38 action, 14 other and
  40 static segments, never used to choose anything. Each clip is one recording, so no recording, and no near-duplicate
  of one, is on both sides.

## Approaches compared

| | Approach | Encoder |
|---|---|---|
| A | Handcrafted motion features, nearest prototype | `motion-features/1` |
| B | Dynamic time warping over per-step features, nearest prototype | `motion-dtw/1` |
| C | Pretrained ST-GCN++ embeddings (NTU60 2D joints), nearest prototype by cosine | `stgcnpp-ntu60-2d/1+86e1e77a` |
| D | Fine-tuned ST-GCN++ | **Not run** |
| E | Personal style on top of the best action representation | Style statistics with C, below |

D was not run: there is no GPU here, and 189 action segments from four people would let a fine-tuned network learn
these four people rather than the actions. With household demonstrations the comparison could be made fairly.

**Calibration** (`--calibrate`, development subjects only). For each approach, the setting that recognized the most
actions while accepting at most 5% of `other` segments, leaving one development person out at a time:

| | Threshold | Gate | Known actions recognized correctly | False acceptance, other / static |
|---|---|---|---|---|
| A | 0.152 | 0.7 | 22.5% | 3.4% / 9.8% |
| B | 0.086 | 0.7 | 13.2% | 3.4% / 5.7% |
| C | 0.087 | 0.7 | 55.0% | 3.4% / 6.5% |

The per-action spread rule (thresholds from each action's own demonstrations) was tried for each and never helped.

## Results on the held-out person

Library: all 151 action segments of subjects 1 to 3, as demonstrations. Test: all 92 segments of subject 4.

*Closed set* asks only which taught action is nearest, as if every segment were one of them. *Open set* is what the
product does: a segment is recognized only within the threshold and margin, so it may also read unknown, still or
insufficient.

| Approach | Closed-set accuracy | Closed-set macro F1 | Open-set macro F1 | Known recognized correctly | Recognized as the wrong action | Unknown AUROC, other / static | False acceptance, other / static |
|---|---|---|---|---|---|---|---|
| A · motion features | 71.1% | 0.657 | 0.111 | 13.2% | 0.0% | 0.615 / 0.764 | 0.0% / 2.5% |
| B · DTW | 60.5% | 0.463 | 0.075 | 7.9% | 0.0% | 0.603 / 0.774 | 0.0% / 2.5% |
| **C · ST-GCN++** | **76.3%** | **0.764** | **0.679** | **55.3%** | 10.5% | **0.853 / 0.876** | 0.0% / 10.0% |

Open-set recall per action (subject 4 has 12 walks, 4 sit-downs, 2 stand-ups, 3 lie-downs and 17 falls, so single
segments move these a lot):

| Approach | walk | sit down | stand up | lie down | fall |
|---|---|---|---|---|---|
| A | 41.7% | 0% | 0% | 0% | 0% |
| B | 25.0% | 0% | 0% | 0% | 0% |
| C | 50.0% | 50.0% | 100% | 100% | 47.1% |

**Finding.** A and B tell the actions apart reasonably when told that one of them is happening (71% and 61% closed
set), but they cannot tell an action from unfamiliar movement: their unknown AUROC against `other` is about 0.6, so to
keep false acceptance down they must reject nearly everything, and in the end they recognize only some walks. C
separates actions from unfamiliar movement far better (AUROC 0.85) and recognizes 55% of the held-out person's
actions, at the cost of 4 of 38 actions read as the wrong action and 4 of 40 static segments accepted as an
action. On the development people, left out one at a time, C recognized 74%, 49% and 48%,
with 0 to 5% false acceptance of `other`.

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
| C | 1 | 53.8 ± 11.3% | 19.2 ± 9.4% | 18.0 ± 7.9% | 0.4 ± 1.5% |
| C | 5 | 65.7 ± 5.4% | 40.6 ± 8.8% | 36.1 ± 5.5% | 3.9 ± 3.5% |
| C | 10 | 69.8 ± 2.8% | 53.9 ± 7.5% | 43.6 ± 5.1% | 2.1 ± 3.3% |

One demonstration is not enough with any approach. With C, five to ten demonstrations by other people recognize 36%
to 44% of a new person's actions.

### A new action, not seen in training

The encoders never change when an action is taught, so every taught action is new to the library. Whether it is new
to the pretrained network is another matter: NTU60 has *sit down*, *stand up* and *falling down*, but no lying down
and no one-person walk. C recognized all 3 of subject 4's lie-downs and 6 of 12 walks (above).
`projection_heads.new_action_5_shot_recall` in `results.json` repeats this with each action left out of the
projection heads' training and every action taught from 5 demonstrations of subjects 1 to 3 (closed set, 10
episodes): the raw ST-GCN++ embedding recognizes the held-out person's segments of it at 48% (fall) to 93% (lie down),
on 2 to 17 segments per action; the action head trained without it, at 35% to 83%.

### The same person later

Each person's other recordings as the library, each of their recordings in turn as the test (189 segments, closed
set): A 17.5%, B 13.8%, C 54.5%. Fewer demonstrations per action are available this way (one person's), so this is
lower than the cross-person result, not a sign that recognizing a returning person is harder.

### Harder conditions (held-out person, library from subjects 1 to 3)

| Approach | Change | Closed-set accuracy | Known recognized correctly | Read insufficient | False acceptance, other / static |
|---|---|---|---|---|---|
| C | none | 76.3% | 55.3% | 0.0% | 0.0% / 10.0% |
| C | resampled to the live preview's ~4 fps, with jitter | 76.3% | 47.4% | 5.3% | 7.1% / 5.0% |
| C | hips, knees and ankles hidden | 63.2% | 34.2% | 13.2% | 14.3% / 2.5% |
| C | 30% of joints dropped at random | 21.1% | 13.2% | 71.1% | 0.0% / 2.5% |
| C | half the frames dropped | 76.3% | 52.6% | 2.6% | 7.1% / 12.5% |
| C | performed twice as fast | 71.1% | 39.5% | 0.0% | 14.3% / 10.0% |
| C | performed at half speed | 81.6% | 50.0% | 0.0% | 0.0% / 10.0% |

A and B are in `results.json`; they recognize 16% or less in every condition. With C, the live preview's frame rate
and dropped frames cost little, and a performance at half or twice the demonstrations' speed is still recognized 40%
to 50% of the time. Missing joints are mostly read as *insufficient* rather than guessed, which is the intended
behaviour. A hidden lower body costs a third of the recognitions, and a hidden lower body or a fast performance let
2 of 14 `other` segments through, so demonstrations should be recorded with the legs in view.

### As a stream

The protocols above read each labelled segment as a whole. In use, the tracker reads each person every half second
and opens an interval after two agreeing readings. Replaying subject 4's 37 clips (272 seconds) that way with C:

| Sampling | Labelled actions found (event recall) | Intervals recognized | Correct | Wrong per minute |
|---|---|---|---|---|
| Full rate | 16 of 38 (42.1%) | 24 | 16 (66.7%) | 1.8 |
| ~4 fps live rate | 11 of 38 (28.9%) | 13 | 11 (84.6%) | 0.44 |

A: 2 of 38 at either rate, both intervals correct. B: 1 of 38. **This is the weakest result here.** In a stream, most of
these actions last one to three seconds and many are missed, and at full rate a third of the recognized intervals were
wrong: unfamiliar movement (`other`, 4), a fall or a lie-down read as another action (3), and lying on the floor after a
fall (1). At the live rate fewer readings are made and fewer intervals open, more of them right. This is why recognized
intervals are shown for confirmation and feed nothing else.

### Teaching through the live server

`live_teach.py` does what a household would do in the page, over the same HTTP API, with the real models: it starts
the server with an empty temporary history, turns action learning on, and plays GMDCSA24 clips to it in real time as a
webcam (about 5.5 frames a second processed). Around five labelled sit-downs and five stand-ups of subjects 1 to 3 it
presses Record for the person in view and Stop, and teaches each recording (unassigned, with the approval the page
asks for). It then plays subject 4's six clips with a sit-down or stand-up and three clips with neither, and reads the
intervals the server stored. It was run with the demonstrations taken in clip order (from subjects 1 and 2), and then,
after seeing that result, taking each subject in turn (1, 2 and 3), as the page advises.

| Demonstrations | Taught | Held-out sit-downs / stand-ups found | Recognized intervals (wrong) | Unfamiliar movement intervals |
|---|---|---|---|---|
| Clip order | 9 of 10 | 0 of 4 / 0 of 2 | 1 (1) | 10 |
| Each subject in turn | 9 of 10 | 0 of 4 / 0 of 2 | 1 (1) | 11 |

**The teaching workflow works on the real pipeline**: recording, the quality checks, teaching, re-encoding the library
and storing intervals and review candidates all ran through the live server. The one recording refused in each run
was a stand-up during which the tracker lost the person, so its segment ended; the server refused it ("record
again") instead of teaching a window that might hold two people. **Recognizing these two actions afterwards did not
work**: none of the held-out person's six was found. Replaying the same demonstrations offline on the cached poses
gave the same result (0 of 6 at the live rate, 1 of 6 at full rate, 11 unfamiliar intervals), and so did all 31
development sit-downs and stand-ups as demonstrations, so this is not a fault of the live path. Subject 4's
sit-downs last about a second: the tracker reads each person every half second and needs two agreeing readings, so a
movement this short is rarely confirmed. The segment-level results above, where sit-downs and stand-ups were
recognized, read each labelled segment as a whole; the stream does not.

### Wrong labels

Five demonstrations per action from subjects 1 to 3, one walk among them labelled as another action (20 episodes):
C's open-set recognition of subject 4's actions falls from 38.3% to 34.6%. Taught last, the wrongly labelled walk was
held back with the "looks more like another action" warning in 20% of episodes; none of 100 correctly labelled
demonstrations was. The page lets a demonstration be moved or
deleted.

### Restart and storage

Every third action segment of subjects 1 to 3 (51 demonstrations) was taught through the history file, which was then
closed and opened again, as after a restart. Readings on subject 4 were identical before and after. Stored sequences are
float16: compared with readings from unstored float64 sequences, A and B agree on every segment and C on 96.7%. The file
held 565 KB (A) to 754 KB (B, with its longer prototypes).

### Crossing and track changes

A local recording in which two people cross (cached pipeline poses, 621 frames), replayed through `TrackSegments` and
the action tracker with C: 4 segments, ended by a lost track (2) or the end of the clip (2), no segment with two track
IDs, and all 7 action intervals inside the segment they belong to. Motion is buffered per segment, so a buffer never
joins two people or two sides of a gap; `tests/test_actions.py` and `tests/test_motion.py` cover a crossing and a long
gap.

## Style: how an action is performed

Style is the ten body-relative statistics in `motion.style_statistics` (duration, speed, smoothness, amplitude,
lean, knee range, timing); no pixel position. Measured on the 186 action segments of all four people with enough
visible body, each recording left out in turn (z-scored, nearest centroid of the other recordings):

| Representation | Tells the person, within an action (chance 25%) | Tells the action (chance 20%) |
|---|---|---|
| Style statistics | 36.8% | 73.1% |
| ST-GCN++ action embedding | 37.8% | 84.4% |

Optional projection heads (`projection.py`: a shared two-layer trunk and two heads on the ST-GCN++ embedding, trained
with supervised contrastive losses on two thirds of the development people's recordings, tested on the other 34
recordings):

| | Tells the person (chance 33%) | Tells the action (chance 20%) |
|---|---|---|
| Style head | 57.8% | 39.9% |
| Action head | 44.2% | 98.0% |
| Raw ST-GCN++ embedding | 42.9% | — |

The action head also did worse than the raw embedding on the held-out person (closed set 73.7% vs. 76.3%, unknown
AUROC 0.739 vs. 0.836).

**Finding.** The representations separate only partly. The style statistics and the learned style head carry
something of the person (37% and 58% against chance of 25% and 33%), but they also carry the action, and the action
representations carry the person about as much as the raw embedding does. Four people are far too few to claim more.
So the product **does not use the heads**, and **never uses style to identify anyone**: a profile's movement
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
11 from them during these runs), so timings vary between runs: compare only rows measured back to back.

**Per reading** (`results.json`, `latency`, measured by `--timing`: one window at a time on the evaluation's single
PyTorch thread, best of three runs, with a load average of 7 to 10 from the other services):

| Approach | Encode a window | Compare with the library (151 demonstrations) |
|---|---|---|
| A · motion features | 1.6 ms | 3.3 ms |
| B · DTW | 1.3 ms | 35.0 ms |
| C · ST-GCN++ | 113.5 ms | 2.3 ms |

On a quieter machine, ST-GCN++ took 69 ms a window with 1 thread, 53 ms with 2, 74 ms with 6 (PyTorch's default here)
and 149 ms with 12.

**End to end** (`speed.py`): GMDCSA24 subject 4 ADL clip 20, 640 × 480, 523 frames, one person, YOLO26s and
YOLO11n-pose, with the 151 demonstrations of subjects 1 to 3 as the library. *Replay* runs the whole saved-video
pipeline and writes the annotated video. *Live* sends 300 frames to the live server's `CameraPreview` as fast as it
processes them, with the action worker reading in the background.

| Path | No actions | Motion features | ST-GCN++ | Peak memory |
|---|---|---|---|---|
| Replay | 4.37 fps | 4.85 fps | 5.04 fps | 576 / 588 / 595 MB |
| Live, first run | 5.34 fps | 5.53 fps | **1.93 fps** | 565 / 575 / 599 MB |
| Live, worker on one thread (back to back) | 4.77 fps | — | 4.81 fps | 568 / — / 602 MB |

In replay, 32 readings in 17 seconds of video cost about 2 seconds of 104, less than the run-to-run noise. Live, the
first run found a real cost: the worker's PyTorch calls used six threads of their own and took the cores YOLO needed,
cutting the preview from 5.3 to 1.9 frames a second. The worker now computes on one thread (`WORKER_THREADS`; PyTorch
keeps the limit per thread, so the camera's models keep theirs), and the preview ran as fast with ST-GCN++ as
without it, reading the person about 1.7 times a second. Action learning adds about 10 MB (motion features) to 35 MB
(ST-GCN++) of memory. The evaluation script itself peaks at 2.4 GB because it holds every segment's encodings; that is
not the product's footprint.

## Reproduce

```bash
.venv/bin/python checks/stage13_actions/action_eval.py --check      # all protocols, compared with results.json
.venv/bin/python checks/stage13_actions/action_eval.py --calibrate  # the development-only calibration above
.venv/bin/python checks/stage13_actions/action_eval.py --timing     # remeasure the timings, with the machine idle
.venv/bin/python checks/stage13_actions/speed.py VIDEO --actions none|features|stgcnpp --mode replay|live
.venv/bin/python checks/stage13_actions/live_teach.py     # live server, real models; rewrites live_teach_results.json
```

`--check` needs the cached poses (`checks/stage02_sitting/pose_cache.py`), the OmniFall labels in
`videos/stage2-public/omnifall/labels`, and the ST-GCN++ checkpoint (README setup); timing keys are left out of the
comparison. `speed.py` and `live_teach.py` need the clips and the YOLO weights; their timings differ on every run.

## Limits

- Five fall-dataset actions by four people, filmed for fall detection, stand in for household actions. The thresholds
  were set on three of those people; a household's own actions, camera and people may need them set again.
- Skeleton only: actions that differ by the object handled (drinking or eating, a phone or a cup) or happen mostly
  toward the camera look alike. Objects touching the person are reported with an interval ("near chair"), never used
  to match.
- In a stream, more than half of these short actions were missed, and at full rate a third of the recognized
  intervals were wrong. Taught through the live server from five demonstrations, the held-out person's sit-downs and
  stand-ups (about a second long) were not recognized at all. The reading step and the agreeing-readings rule were
  not calibrated; doing so on development streams is the next step.
- The pretrained network saw sitting down, standing up and falling in training; how it does on movements unlike
  anything in NTU60 is shown only for lying down and walking, on few segments.
- ONNX export (`stgcn.export_onnx`) needs the `onnx` package, which is not installed here; it has not been verified.
