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

1. **Resampling.** Observations are resampled onto a 10 Hz grid by linear interpolation, per joint, only between two
   observations at most `MAX_FILL_GAP` (0.6 s) apart in which that joint was visible (confidence at least 0.3, as for
   posture). Grid points across a longer gap,
   or before the segment began, are missing. A window with too many missing points is *insufficient evidence*.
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

## Recognition (`actions.py`)

An action is a name with **demonstrations**. Each demonstration stores its derived pose sequence (normalized joints,
confidences and relative timestamps; never pixels) and one **prototype** per encoder version.

For each open segment and each known action, the recognizer takes the trailing window as long as that action's median
demonstration and measures its distance to the action's prototypes. The reading is one of:

| Reading | When |
|---|---|
| `insufficient` | The window is not yet filled, crosses a long gap, or too few joints are visible |
| `still` | Enough evidence, but no movement: nothing to recognize |
| `unknown` | Movement with enough evidence that matches no action within its threshold, or matches two actions too closely to choose |
| *action* | The nearest action is within its threshold and clearly nearer than the next |

Thresholds are conservative: the encoder's threshold, chosen on development subjects 1 to 3 as the setting that
recognizes the most actions while accepting at most 5% of unrelated movement (`action_eval.py --calibrate`). An
encoder may instead set `spread`: an action with three or more demonstrations then uses 1.5 times the largest distance
between one of its demonstrations and the nearest other, kept within 0.6 to 1.5 times the threshold. Calibration found
no encoder better with it, so none uses it now. The **match score** is `1 - distance / (2 x threshold)`,
clipped to [0, 1], so 0.5 is the acceptance boundary. Unfamiliar movement is never turned into a new action by itself:
sustained `unknown` readings become a review candidate that the household may label or dismiss.

Consecutive readings of the same action become an **action interval** (`ActionIntervals`): it opens after two agreeing
readings, spans the windows that matched, and closes when the action stops matching, the segment ends or coverage
ends. Intervals are keyed by (tracker run, segment, action, start), so an interval is never recorded twice.

### Encoders

| Encoder (`--action-encoder`) | What it compares | Settings (threshold, gate, spread) |
|---|---|---|
| `features`: `motion-features/1` | Window vectors, root mean square difference | 0.152, 0.7, no |
| `dtw`: `motion-dtw/1` | Per-step feature sequences, banded dynamic time warping | 0.086, 0.7, no |
| `stgcnpp`: `stgcnpp-ntu60-2d/1+86e1e77a` | ST-GCN++ embeddings (256 numbers), cosine | 0.087, 0.7, no |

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

Preprocessing follows the checkpoint's test pipeline: `PreNormalize2D` (coordinates to [-1, 1] by the processed frame
size), joint confidence as the third channel, `UniformSampleFrames(clip_len=100)` semantics (loop a short sequence,
sample a long one), and a zero second person (`FormatGCNInput(num_person=2)`). Because NTU60 was filmed at 30 frames a
second, the window is first resampled onto a 30 Hz grid with the same gap rules as above. The embedding is the first
person's pooled 256-number feature before the classifier. Inference runs on CPU; `export_onnx()` writes an ONNX file
(the graph product is written as a matrix product so the export needs no einsum support).

Without the checkpoint the neural encoder reports itself unavailable and recognition continues with the motion
features. No test downloads weights. The checkpoint is expected at `../weights/stgcnpp/` beside the checkout (see the
README). `export_onnx()` needs the optional `onnx` package, which is not in `requirements.txt`; the export has not been
verified in this environment.

### Versions and encoder changes

Every encoder has a name and version (`motion-features/1`, `stgcnpp-ntu60-2d/1+86e1e77a`), registered in the
`action_models` table. Prototypes are stored per model. When the active encoder changes, demonstrations without a
prototype for it are re-embedded from their stored sequences; a demonstration whose sequence format is unknown is
reported as incompatible and left out, never matched with the wrong encoder.

## Action and style

Two representations are kept apart:

- **Action** (what is done): the encoder's window vector or embedding. Prototypes come from every approved
  demonstration, whoever performed it.
- **Style** (how it is done): interpretable statistics of one performance, all body-relative: duration, mean and peak
  body speed, peak wrist and ankle speed, smoothness (log dimensionless jerk), vertical amplitude, trunk forward lean
  and its range, knee-angle range, and time to peak speed.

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
   the action, press **Stop**.
2. The server checks the recording: one segment throughout (if the person crossed someone or was lost, the recording
   is refused: it may hold two people), 0.4 to 15 seconds, the body visible at least 70% of the time, no gap over
   0.6 s, and that the person moved.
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
