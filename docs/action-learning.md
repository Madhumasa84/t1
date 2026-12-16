# Action learning

Action learning lets the household teach Home Tower a movement ("sitting down", "standing up", "stretching") from a few
demonstrations, then recognize it in later sessions. It is **off by default**. It adds to the pipeline without changing
any existing stage: sitting time, TV, sleep, meals, pets and review items are computed exactly as before.

This document is the integration plan and the reference for how it works. Measured results are in
[checks/stage13_actions](../checks/stage13_actions/README.md).

## Where it plugs in

```mermaid
flowchart LR
    track[ByteTrack people tracker] --> seg[TrackSegments]
    pose[YOLO11n-pose] --> joints["matched_joints()"]
    seg --> buf
    joints --> buf[MotionBuffer per segment]
    buf -->|"window every 0.5 s, budgeted"| rec[ActionLibrary.read]
    lib[(Action library: demonstrations, prototypes)] --> rec
    rec --> iv[ActionIntervals]
    iv --> db[(SQLite: action tables)]
    iv --> page[Page / annotated replay]
    db --> style[Style statistics per assigned profile]
```

Both entry points use one class, `actions.ActionTracker`, fed by the same values they already compute:

- `segments.observe(boxes, t)` gives `{track: segment}`. A segment holds one person by construction: it ends when people
  crowd each other, when the track is lost, or when coverage ends.
- `matched_joints(people, pose, track_ids)` gives each person box with its 17 COCO joints, or `None`.

`ActionTracker.observe(people_joints, segments, t, frame_size, objects)` appends each segment's joints to that segment's
motion buffer. **Buffers are keyed by segment, never by track**, so a buffer never joins two people after a crossing, an
ID swap or a coverage gap: when the segment ends, its buffer is dropped and any open action interval closes at the
segment's end. A crowded track has no segment, so it is not buffered at all.

The live server (`camera_server.py`) and the saved-video replay (`compare_video.py --actions HISTORY`) call it at the
same point, after pose matching. The live server also persists closed intervals and review candidates, like every other
stage. Replay writes them to its JSON report and never writes to the history file.

**Scheduling.** Each segment is read at most every 0.5 seconds (`EVAL_STEP`), and at most two segments per processed
frame (`MAX_EVALUATIONS_PER_FRAME`), longest-waiting first, so the cost per frame is bounded.

- **Replay** encodes synchronously, so a recording gives the same readings on every run.
- **Live**, the encoding runs on one background thread (`ActionWorker`) with a queue of two jobs. The camera thread
  hands it a copy of the window and goes on; the finished reading is applied on a later frame at the time it was taken.
  A segment has at most one reading outstanding, so readings apply in order; a reading of a segment that ended
  meanwhile, or made with a library that has since changed, is dropped; a job that doesn't fit in the queue is not
  taken and the segment is read on a later frame. SQLite stays on the server's own thread. The worker computes with
  one PyTorch thread (`WORKER_THREADS`): with PyTorch's default it competed with YOLO for the cores and ST-GCN++ cut
  the live preview from 5.3 to 1.9 frames a second; on one thread (about 70 ms a window) the preview runs as fast as
  without action learning.

## Motion buffer and features (`motion.py`)

A buffer holds `(t, box, joints, context)` observations for 15 seconds (up to 30 while a demonstration is being
recorded). Times are the pipeline's own timestamps, never
an assumed frame rate. A window `[t - d, t]` is turned into features as follows:

1. **Resampling.** Observations are resampled onto a 10 Hz grid by linear interpolation, per joint. It runs only
   between two observations in which that joint was visible (confidence at least 0.3, as for posture), and only when
   they are at most `fill_gap` apart:
   - `MAX_FILL_GAP` (0.6 s) at the usual live rate;
   - when the camera itself delivers frames further apart (below 4.2 frames a second), `BRIDGE_INTERVALS` (2.5) of
     the window's median interval between observations, so that one missed frame is bridged;
   - never more than `MAX_BRIDGE_GAP` (1.25 s).

   A pose missing from frames that did arrive leaves the median as it is, so a hidden body is never bridged for
   longer. Grid points across a longer gap, or before the segment began, are missing. A window with too many missing
   points is *insufficient evidence*. Stage 13.3 added the frame-rate bridge, because a fixed 0.6 s refused 37–48% of
   valid recordings at 2 fps; see `checks/stage13_actions/low_fps.py`.
2. **Normalization.** Coordinates are relative to the mid-hip point and divided by the torso length (mid-shoulder to
   mid-hip, median over the window; a fraction of the box height when the torso is hidden). The whole-body path is kept
   relative to where the window started, so a sit-down's hip drop survives but **absolute pixel position never enters
   a feature**.
3. **Per-step features** (42 numbers, weighted so a unit means a comparable change; used by dynamic time warping):
   body-relative positions of shoulders, elbows, wrists, hips, knees and ankles; whole-body displacement; elbow, knee
   and hip angles and trunk inclination; shoulder-width ratio and box aspect (body orientation); body velocity; wrist
   and ankle speeds; acceleration. A step with fewer than 6 of the 12 body joints visible is unreadable (NaN).
4. **Window vector** (prototype matching, 210 numbers): per-step features averaged over four quarters of the window
   (the shape of the movement over time), plus their spread. Distances use only the numbers both windows have.
5. **Movement energy**: the 90th percentile of body and wrist/ankle speed. Below 0.6 torso lengths a second the person
   is *still*; this level was set on development data, where pose jitter alone reaches 0.3 to 0.5 and no taught action
   fell below it. An action is not compared with a window that moves much more slowly than its slowest demonstration
   (the encoder's `gate`).
6. **Context.** Furniture and screens whose detected box touches the person's box are recorded per observation, and
   a closed interval carries the labels present for most of it ("near chair"). They are reported, never matched, so a
   skeleton-only match is never confused with object evidence.

### Movements (`motion.movements`)

A person's recent stream is cut into **movements**, so that an action is read over the time it took rather than over
a window of fixed length. Two signals are computed on the 10 Hz grid from the per-step features, both smoothed over
three steps:

- **Movement energy**: the larger of the whole-body speed and the fastest wrist or ankle speed.
- **Posture transition rate**: how fast the posture itself changes, from the trunk's inclination, how far the ankles
  are below the hips, and the mean knee angle, each compared with its value three steps earlier. Sitting down in
  place moves the body's centre little, but changes all three.

Movements are found in two passes, each with two levels (hysteresis, so jitter around one level does not cut a
movement in two):

1. **Posture transitions** (sitting down, standing up, lying down, falling): stretches where the transition rate
   stays above 0.15 and somewhere exceeds 0.3 (`TRANSITION_OFF`/`ON`), joined when less than 0.3 seconds apart,
   extended 0.2 seconds each way and widened to at least `MIN_MOVEMENT` (0.75 s; eight steps of the tenth-of-a-second
   grid, so 0.8 s). Two short transitions widened into each other are one movement.
2. **Moving** (walking, waving): what remains between the transitions where the energy stays above 0.6 and somewhere
   exceeds 0.9 (`MOVING_OFF`/`ON`), if it lasts at least 0.75 seconds. A shorter stretch is a twitch and is dropped.

So someone who walks to a chair and sits down gives two movements, a walk and a transition, each read over its own
time. Unreadable steps end a movement: nothing is assumed across them. The levels were set on the development people
(`checks/stage13_actions`); cutting costs no encoder call (a few milliseconds per person each half second).

## Recognition (`actions.py`)

An action is a name with **demonstrations**. Each demonstration stores its derived pose sequence (normalized joints,
confidences and relative timestamps; never pixels) and one **prototype** per encoder version.

**What is read.** Every half second (`EVAL_STEP`) the tracker cuts each open segment's last seven seconds into
movements, and reads at most one window:

- A movement that has been over for `SETTLE` (0.6 s) is read **once, as a whole**: the window is the movement itself,
  0.75 to 5 seconds long (`MIN_MOVEMENT` to `MAX_MOVEMENT`; of a longer movement, its last 5 seconds). Recognized, it
  becomes an interval with the movement's own start and end, without waiting for a second reading: the window was not
  a guess at where the action lies.
- A movement still going on is read from its start to now, once it has gone on a second longer than when it was last
  read (`ONGOING_STEP`). These readings become an interval after two that agree, as before, so a long action (walking
  across the room) is shown while it happens.
- Someone who is not moving is `still` (or `insufficient`, when too little of them is visible) **without any encoder
  call**.
- Movements not yet read when the segment or the coverage ends are read then, each over its own window. Only the
  last of them can have been cut off by the end, and its interval is marked incomplete.

A window is compared with each action by its **mean distance to the action's nearest demonstrations** (the encoder's
`nearest`: 3 for ST-GCN++, 1 for the others), never with an average of the demonstrations: people perform an action
in visibly different ways, and an average of them resembles none. Averaged and clustered prototypes were tried and
were worse ([results](../checks/stage13_actions/README.md)). The reading is one of:

| Reading | When |
|---|---|
| `insufficient` | The window crosses a long gap, or too few joints are visible |
| `still` | Enough evidence, but no movement: nothing to recognize |
| `unknown` | Movement with enough evidence that matches no action within its threshold, or matches two actions too closely to choose |
| *action* | The nearest action is within its threshold and clearly nearer than the next |

`ActionTracker(movements=False)` reads as the first version did, every half second over each action's trailing window
of its median demonstration's length, moving or not. It is kept for the comparison in the evaluation, not used by the
product.

Thresholds are conservative: the encoder's threshold, chosen on development subjects 1 to 3 as the setting that
recognizes the most actions while accepting at most 5% of unrelated movement (`action_eval.py --calibrate`). An
encoder may instead set `spread`: an action with three or more demonstrations then uses 1.5 times the largest distance
between one of its demonstrations and the nearest other, kept within 0.6 to 1.5 times the threshold. Calibration found
no encoder better with it, so none uses it now. The **match score** is `1 - distance / (2 x threshold)`,
clipped to [0, 1], so 0.5 is the acceptance boundary. Unfamiliar movement is never turned into a new action by itself:
sustained `unknown` readings become a review candidate that the household may label or dismiss.

An **action interval** (`ActionIntervals`) is a movement recognized as a whole, or consecutive agreeing readings of
a movement going on: it opens after two agreeing readings, spans the windows that matched, and closes when the action
stops matching, the movement, the segment or coverage ends. A whole movement read as unknown is kept for review only
if it lasted two seconds. **A person's intervals follow one another and never overlap**: an interval begins no earlier
than the previous one of its segment ended, and when readings during a movement already made an interval, the reading
of the whole movement counts only for what is left of it, if that is still a movement long (0.75 s). An action
recognized as it ended stays the person's current action for two seconds (`SHOWN_SECONDS`), so that a one-second
action can be seen on the page; what is shown is the interval as it went into the history. Intervals are keyed by
(tracker run, track, state, start), so an interval is never recorded twice.

### Encoders

| Encoder (`--action-encoder`) | What it compares | Settings (threshold, gate, spread) |
|---|---|---|
| `features`: `motion-features/2` | Window vectors, root mean square difference | 0.152, 0.7, no |
| `dtw`: `motion-dtw/2` | Per-step feature sequences, banded dynamic time warping | 0.086, 0.7, no |
| `stgcnpp`: `stgcnpp-ntu60-2d/3+86e1e77a` | ST-GCN++ embeddings (256 numbers) of the person-centred window, cosine, mean of the 3 nearest demonstrations | 0.138, 0.7, no |

`stgcnpp` is the default because it was the only approach that rejected unrelated movement well in the comparison
([results](../checks/stage13_actions/README.md)); without its checkpoint the server falls back to `features` and says so
on the page.

### ST-GCN++ (`stgcn.py`)

A pure-PyTorch port of MMAction2's ST-GCN++ (`STGCN` backbone with `gcn_adaptive='init'`, `gcn_with_res=True`,
`tcn_type='mstcn'`, and `GCNHead`), so MMCV and MMEngine are not needed. Its parameter names match MMAction2's, and a
checkpoint is loaded only if every key and shape matches.

**Checkpoint compatibility.** Only the *2D* NTU60 checkpoints are compatible with YOLO's joints: they were trained on
HRNet keypoints in the 17-joint COCO layout, which is the order YOLO11n-pose outputs (nose, eyes, ears, shoulders,
elbows, wrists, hips, knees, ankles). The mapping is the identity and **no joint is discarded**. The 3D NTU checkpoints
use the 25-joint Kinect layout and are refused: the loader checks that the learned graph is 17 x 17 and the input
normalization expects 17 joints x 3 channels (x, y, confidence) before loading anything, and the checkpoint's SHA-256
must be one the code knows. Weights load with `torch.load(weights_only=True)`.

Preprocessing follows the checkpoint's test pipeline, after one step of our own. **The person is first put where the
network's training people were**: the joints are moved so that the window's median mid-hip point is at the centre of
a virtual 1920 x 1080 frame and scaled so that the median box height is 0.8 of half that frame's height
(`PERSON_HEIGHT`). Without this the embedding carried where in the picture, and how large, the person was, and a
demonstration by someone near the camera matched poorly with the same action across the room; within the window all
movement is kept. Then `PreNormalize2D` (coordinates to [-1, 1] by that frame), joint confidence as the third channel,
`UniformSampleFrames(clip_len=100)` semantics (loop a short sequence, sample a long one), and a zero second person
(`FormatGCNInput(num_person=2)`). Because NTU60 was filmed at 30 frames a second, the window is first resampled onto
a 30 Hz grid with the same gap rules as above. The embedding is the first person's pooled 256-number feature before
the classifier. Inference runs on CPU; `export_onnx()` writes an ONNX file
(the graph product is written as a matrix product so the export needs no einsum support).

Without the checkpoint the neural encoder reports itself unavailable and recognition continues with the motion
features. No test downloads weights. The checkpoint is expected at `../weights/stgcnpp/` beside the checkout (see the
README). `export_onnx()` needs the optional `onnx` package, which is not in `requirements.txt` and not installed in
`.venv`. `checks/stage13_actions/onnx_check.py` exports the network from a separate environment and compares it with
PyTorch (same embeddings to five decimal places, same readings; see
[the results](../checks/stage13_actions/README.md#onnx-export)). The product itself runs the PyTorch network.

### Versions and encoder changes

Every encoder has a name and version (`motion-features/2`, `stgcnpp-ntu60-2d/3+86e1e77a`), registered in the
`action_models` table. Prototypes are stored per model. When the active encoder changes, demonstrations without a
prototype for it are re-embedded from their stored sequences; a demonstration whose sequence format is unknown is
reported as incompatible and left out, never matched with the wrong encoder.

## Action and style

Two representations are kept apart:

- **Action** (what is done): the encoder's window vector or embedding. Prototypes come from every approved
  demonstration, whoever performed it.
- **Style** (how it is done): interpretable statistics of one performance, all body-relative: duration, mean and peak
  body speed, peak wrist and ankle speed, smoothness (log dimensionless jerk), vertical amplitude, limb amplitude (how
  far wrists and ankles travel relative to the body), trunk forward lean and its range, knee-angle range, time to peak
  speed, coordination (how the two arms' speeds, and the arms' and legs', rise and fall together), and hand preference
  (which wrist travelled further, from -1 left to +1 right; absent when the two together travelled less than half a
  torso length).

Optional trainable projection heads (`projection.py`) map a shared representation to an action embedding (supervised
contrastive loss on actions) and a style embedding (supervised contrastive loss on people within each action). They
are trained offline by the evaluation script and are not used by the product unless the results show they help.

**A style is never used to identify anyone.** It is attached to a person only through the existing segment
assignment: a profile's movement characteristics are computed when asked, from the complete recognized intervals and
the demonstrations whose segment is assigned to that profile now, like every other total in Home Tower, and compared
with everyone else's performances of the same action (at least three each). Correcting an assignment moves the evidence
with it; an unassigned segment contributes to nobody. This is why there is no table of per-profile statistics: one
would go stale whenever an assignment is corrected. A profile's characteristics are shown only after the household
turns them on for that profile, and turning them off deletes the style numbers of every interval and demonstration
attributed to it.

## Teaching an action

1. Turn on **Action learning** in the page. Under **People in view**, press **Record action** beside a person, perform
   the action, press **Stop**. While recording, the page shows the camera's processing rate and warns below 4 frames
   a second.
2. The server checks the recording from Record to Stop, so a person who left view before Stop, or was first seen
   late, is judged on the whole recording:
   - one segment throughout: if the person crossed someone or was lost, the recording is refused, as it may hold two
     people;
   - 0.4 to 15 seconds long;
   - at least 4 frames with a pose;
   - no gap longer than the bridge above;
   - the body visible at least 70% of the time;
   - the person moved.

   A refusal at a low rate says how fast the camera was running. Before teaching, the page shows the recording's
   quality: frames seen, rate, visibility, and where the movement was found. The movement is found as the live reader
   finds it, using the 2 s before Record that the motion buffer still holds. What is taught is the recording cut to
   that movement, which leaves out the time taken to press Record and Stop. At the live rate, with 2 s of reaction
   time, this found 15 of 37 held-out sit-downs and stand-ups against 8 untrimmed (`enrollment.py --part trim`).
   Whether the movement was cut short by Record or Stop is not judged: on the development clips, whole and cut
   recordings looked alike.
3. Enter or pick the action name and press **Teach**. If the person is unassigned, teaching needs the explicit
   approval to use the recording for the action only, linked to nobody.
4. With an action that already has demonstrations, a new one that looks more like another action is held back with a
   warning (a likely wrong label) until confirmed.
5. Its prototype is computed at once and the library rebuilt; no network is retrained.

A demonstration, an action, a recognized interval's label, or a review candidate can be corrected or deleted in the
page. Review candidates (sustained unfamiliar movement) can be labelled, which turns them into a demonstration, or
dismissed.

## Storage and privacy

No frame or image crop is stored, as before. Stored are: action names; demonstrations' derived pose sequences
(float16, about 6 KB for 3 seconds); one prototype per demonstration and encoder; recognized intervals with their score
and style statistics; and review candidates' derived pose sequences, at most 50, kept for the retention period.

**Pose sequences and movement embeddings are personal information**: gait and movement can identify a person. They stay
in the local history file, are never sent anywhere, and can be deleted: per demonstration, per action, per review
candidate, a profile's style statistics, or everything at once. Recognized intervals and review candidates older than
the retention period (30 days by default, adjustable in the page) are deleted automatically.

### Tables

Created by numbered migrations recorded in `schema_migrations` (component `actions`), applied in order inside a
transaction; nothing existing is altered or dropped.

| Table | Contents |
|---|---|
| `action_models` | Encoder name, version and details |
| `actions` | Action names |
| `action_demonstrations` | Confirmed demonstrations: action, profile (or none, with approval), segment, times, quality, derived sequence, style |
| `action_prototypes` | One embedding per demonstration and model |
| `action_intervals` | Recognized and unfamiliar-movement intervals: segment, action, times, score, model, style, correction |
| `action_review` | Unfamiliar-movement candidates awaiting a label, with their derived sequence |
| `action_style_profiles` | Profiles whose movement characteristics the household turned on |

## Limits of skeleton-only recognition

- Actions defined by an object (drinking vs. eating, picking up a phone vs. a cup, opening a door) look alike as
  skeletons. Context objects are reported, not used to match.
- A movement mostly toward or away from the camera foreshortens in 2D.
- Hidden legs (a table, a blanket) remove most of the evidence for sitting down or standing up; those windows read as
  insufficient rather than guessed.
- At the live preview's 3 to 5 frames a second, movements shorter than about half a second are poorly sampled.
  At 2 to 3 frames a second, even an accepted recording of a 1–2 s movement is a coarse copy. Only 42–49% of such
  recordings are as close to their full-rate embedding as half the acceptance threshold, against 68% at 4–5 frames a
  second (`low_fps_results.json`).
- Recognition is not a safety system: falls in particular are found in only a minority of held-out cases (round 3).
