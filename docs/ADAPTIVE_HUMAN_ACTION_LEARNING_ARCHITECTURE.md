# Adaptive personalized human action learning: architecture

This is the long-term architecture for Home Tower's action learning: teaching the camera a movement from a few
demonstrations, recognizing it later, telling it apart from unfamiliar movement, and describing how each household
member performs it. It covers what exists today, what is planned, and how each part will be checked.

How the current code works, reading by reading, is in [action-learning.md](action-learning.md). What was measured is
in [checks/stage13_actions/README.md](../checks/stage13_actions/README.md). The training pipeline is described in
[training/README.md](../training/README.md). This document does not repeat their numbers except where a decision
depends on them. Where this document and the code disagree, the code is right and this document is out of date.

State described: branch `feature/adaptive-action-learning`, 16 December 2026. The last commit is `ac65df8`
(Stage 13, first round). The second round of work is in the working tree and not committed. The full test suite
(283 tests) passed on that working tree on 16 December 2026.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Problem definition](#2-problem-definition)
3. [Design objectives and principles](#3-design-objectives-and-principles)
4. [Architecture overview](#4-architecture-overview)
5. [Module responsibilities, layer by layer](#5-module-responsibilities-layer-by-layer)
6. [Data flow](#6-data-flow)
7. [Model selection](#7-model-selection)
8. [Training strategy](#8-training-strategy)
9. [Continual learning strategy](#9-continual-learning-strategy)
10. [Personalization strategy](#10-personalization-strategy)
11. [Storage and privacy](#11-storage-and-privacy)
12. [Deployment strategy](#12-deployment-strategy)
13. [Evaluation metrics and protocol](#13-evaluation-metrics-and-protocol)
14. [Development roadmap](#14-development-roadmap)
15. [Current implementation status](#15-current-implementation-status)
16. [Known limitations](#16-known-limitations)
17. [Future research directions](#17-future-research-directions)

Every capability below carries one of four status labels:

| Label | Meaning |
|---|---|
| **Implemented and verified** | In the code, covered by tests, and measured to do what it claims on real data |
| **Implemented, not yet validated** | In the code and tested for correctness, but not yet shown to work well enough on real data, or not yet checked in a household |
| **Planned** | Designed here; no code yet |
| **Not implemented** | Deliberately left out of the current code, or out of scope so far |

---

## 1. Executive summary

Home Tower already detects, tracks and poses the people in a room, and keeps each person's time apart by
**segments**: stretches of one track that hold one person by construction. Action learning sits on top of that
pipeline and adds nothing to it but readers. It keeps a short buffer of each segment's skeleton. It cuts that
stream into **movements** and encodes each movement with a pretrained **ST-GCN++** network. It then compares the
encoding with the household's own **demonstrations** of each taught action. A movement within an action's
threshold, and clearly nearer to it than to any other action, is recognized. Movement that matches nothing is
**unknown**, and sustained unknown movement becomes a candidate the household may label or dismiss. Teaching a new
action stores its demonstrations and their embeddings; no network is retrained.

Two representations are kept apart. The **action representation** says what was done and is shared by everyone. The
**style representation** says how one performance was done (speed, lean, smoothness, coordination, hand preference).
It is attached to a person only through the existing segment assignment, only for members who opted in, and is
never used to identify anyone.

The foundation of this is built (Stage 13). It does not yet work well enough to report actions as fact:

- On people it has never seen, in a continuous stream, it finds about half of their actions.
- About half of what it recognizes is right.
- On a new home, it accepts about a third of unfamiliar movement as a taught action.

The roadmap (Section 14) addresses that in order:

1. Reliability on new people and short actions (Stage 13.1).
2. An embedding trained for this task on real skeleton data (13.2).
3. Personalization (13.3).
4. Object context (13.4).
5. Validation in a real household (13.5).

## 2. Problem definition

Conventional activity recognition trains a classifier on a fixed list of actions. A household needs something else:

1. **Its own actions.** "Taking the evening pills" or "feeding the fish" is not in any dataset. The household must be
   able to teach an action from a few demonstrations, in the page, without a GPU or a training run.
2. **Anyone in the household.** An action taught by one member should be recognized when another performs it.
   Body proportions, speed and viewpoint differ between people and between cameras.
3. **Open set.** Most movement in a home is none of the taught actions. Recognizing a taught action when something
   else happened is worse than not recognizing it. Unfamiliar movement must be reported as unfamiliar.
4. **How, not only what.** The household may want to see how a member's way of performing an action changes over
   time. One example is how long standing up from a chair takes. This is a description of performances already
   attributed to that member. It is not an identification.
5. **Local, CPU-first, private.** Everything runs on the household's own machine, beside the camera pipeline, without
   slowing it. No frames are stored for this. Derived movement data stay local and can be deleted.
6. **Uncertainty.** Too little of the body visible is a different answer from unfamiliar movement, and both are
   different from a recognized action. A crossing of two people must never merge their movements.

## 3. Design objectives and principles

Objectives:

| # | Objective | How the architecture serves it |
|---|---|---|
| O1 | Recognize what a person is doing | Action representation + prototype matching (Layers 4 to 6) |
| O2 | Understand how a person performs an action | Action-conditioned style statistics (Layer 5B) |
| O3 | Learn new actions from few demonstrations | Few-shot enrollment into a prototype memory, no retraining (Layer 7) |
| O4 | Learn individual movement characteristics over time | Style memory over attributed performances (Layer 7) |
| O5 | Recognize learned actions across sessions | Persistent, versioned prototypes in SQLite (Layer 8) |
| O6 | Distinguish known actions from unfamiliar movement | Open-set decision with conservative thresholds (Layer 6) |
| O7 | No full retraining per new action | Frozen encoder at enrollment time; training is offline and occasional |
| O8 | CPU-first local inference | Movement-triggered, budgeted, background encoding (Layers 3 and 6) |

Principles, which every change is checked against:

1. **Preserve the existing pipeline.** Action learning reads what the pipeline already computes (boxes, tracks, joints,
   segments). It adds no second detector and changes no other stage's readings. It is off by default.
2. **Keep action and style apart.** Separate representations, separate storage, separate uses. Style never decides an
   action, and nothing decides identity.
3. **Cross-person generalization first.** A result counts only when measured on people the method was not tuned on.
4. **Reject unfamiliar movement conservatively.** When a choice must be made, prefer missing an action to inventing
   one.
5. **Learn without retraining.** Teaching changes the memory, never the network.
6. **Keep uncertainty.** `insufficient`, `still` and `unknown` are distinct readings, never folded into a guess.
7. **Keep person-segment isolation.** Buffers are keyed by segment, never by track, so a crossing, an ID swap or a gap
   can never join two people's movement.
8. **CPU-first.** Every model and setting must run on the household's CPU without measurably degrading the camera.
9. **Local privacy.** No frames; derived data only; local; deletable; retained for a bounded period.
10. **Reproducible evidence.** Every claimed improvement comes with a script and a results file that reproduce it.

## 4. Architecture overview

```mermaid
flowchart TD
    subgraph L1["Layer 1: Input"]
        cam["Live camera"]
        rec["Recorded video"]
        hist["Historical video replay"]
    end

    subgraph L2["Layer 2: Existing perception (unchanged)"]
        det["YOLO26s: people and objects"]
        trk["ByteTrack: person tracks"]
        pose["YOLO11n-pose: 17 COCO joints"]
        posture["Posture detection"]
        seg["TrackSegments + household assignment"]
    end

    subgraph L3["Layer 3: Temporal movement processing"]
        buf["Motion buffer per segment"]
        cut["Adaptive action segmentation: movements"]
        multi["Multi-scale temporal windows"]
    end

    subgraph L4["Layer 4: Core learning model"]
        enc["ST-GCN++ encoder"]
    end

    subgraph L5["Layer 5: Representations"]
        act["Action representation: what"]
        sty["Style representation: how"]
    end

    subgraph L6["Layer 6: Recognition and decision"]
        known["Known action recognition"]
        unk["Unknown action detection"]
        pstyle["Personalized style matching"]
        ctx["Object context recognition"]
    end

    subgraph L7["Layer 7: Continual learning and behavioural memory"]
        enroll["Few-shot enrollment"]
        protos["Multiple action prototypes"]
        smem["Personal style memory"]
        review["Unknown movement review"]
    end

    subgraph L8["Layer 8: Storage and dashboard"]
        db[("SQLite history")]
        page["Home Tower dashboard"]
    end

    cam --> det
    rec --> det
    hist --> det
    det --> trk --> seg
    det --> pose
    pose --> posture
    pose --> buf
    seg --> buf
    buf --> cut --> multi --> enc
    enc --> act
    buf --> sty
    act --> known
    act --> unk
    sty --> pstyle
    det -. "object boxes near the person" .-> ctx
    ctx --> known
    known --> enroll
    unk --> review
    pstyle --> smem
    enroll --> protos
    protos --> known
    review --> enroll
    known --> db
    unk --> db
    protos --> db
    smem --> db
    db --> page
    page --> enroll

    classDef existing fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef built fill:#e9f5ec,stroke:#3c8d5a,color:#16351f
    classDef partial fill:#fff6e0,stroke:#c48a12,color:#3d2a00
    classDef planned fill:#f7f7f7,stroke:#888888,color:#333333,stroke-dasharray: 5 4

    class cam,rec,hist,det,trk,pose,posture,seg existing
    class buf,cut,enc,act,known,unk,enroll,review,db,page built
    class multi,sty,pstyle,protos,smem partial
    class ctx planned
```

Key to the colours:

| Colour | Meaning |
|---|---|
| Blue | Existing Home Tower components, reused unchanged |
| Green | New for action learning, built in Stage 13 (see Section 15 for how well each is validated) |
| Amber | Built in part: a simpler form exists, the form described here is planned |
| Grey, dashed | Planned only |

The style representation is computed from the motion buffer's body-relative features, not from the network. That is
why the diagram draws it from the buffer. The planned learned style head (Section 10) would take the encoder's
output instead.

## 5. Module responsibilities, layer by layer

Source modules are in `src/home_tower/` unless another path is given.

### Layer 1: Input

| Source | Entry point | Status |
|---|---|---|
| Live camera | `camera_server.py` (`CameraPreview`), the page `camera.html` | Implemented and verified |
| Recorded video | `compare_video.py --actions HISTORY` | Implemented and verified |
| Historical video replay | The same replay path over a saved file; it writes a JSON report and never writes to the history file | Implemented and verified |

Both live and replay paths call the same `actions.ActionTracker` at the same point, after pose matching. Replay
encodes synchronously, so a recording gives the same readings on every run.

### Layer 2: Existing perception (reused unchanged)

| Component | Where | Responsibility |
|---|---|---|
| YOLO26s | `camera_server.py`, `compare_video.py` | Detect people and objects (furniture, screens, bowls, …) |
| ByteTrack | same | Track people across frames |
| YOLO11n-pose | same; `compare_video.matched_joints` | 17 COCO keypoints per person, matched to tracked boxes |
| Posture detection | `posture.py` | Sitting, standing and lying for the existing stages |
| Segments and household assignment | `household.TrackSegments`, `household.py` | Cut tracks into one-person segments (ending at crowding, loss of track, end of coverage) and assign segments to household members |

Action learning consumes `segments.observe(boxes, t)` and `matched_joints(...)`. **No second detection pipeline is
introduced.** Action learning only reads these values, so it has no way to change another stage's readings. That
is by design: `tests/test_action_replay.py` checks that a replay without action learning reports exactly as before,
but no test yet compares the other stages' readings with action learning on and off.

### Layer 3: Temporal movement processing

**Motion buffer** (`motion.MotionBuffer`, `motion.read_steps`). *Implemented and verified.*

- Holds timestamped `(t, box, joints, context)` observations per segment for 15 s (up to 30 s while recording a
  demonstration). Times are the pipeline's own, never an assumed frame rate.
- Resamples onto a 10 Hz grid, per joint, only across gaps of at most 0.6 s (`MAX_FILL_GAP`) where the joint was
  visible (confidence at least 0.3). Longer gaps stay missing, and a window with too little readable body is
  *insufficient*.
- Computes body-relative positions (mid-hip origin, torso-length scale), joint angles (elbows, knees, hips, trunk
  inclination), whole-body displacement, velocities, acceleration and limb speeds. It also computes movement energy
  and the style quantities (amplitude, smoothness).
- **Never joins two people:** buffers are keyed by segment, and a segment ends at crowding, lost track or a coverage
  gap. Covered by `tests/test_motion.py` and `tests/test_actions.py`, and by a recorded crossing in the check.

**Adaptive action segmentation** (`motion.movement_signals`, `motion.movements`). *Implemented, not yet validated*
on household data.

- Two signals on the 10 Hz grid: movement energy, and posture transition rate (trunk inclination, ankle height below
  the hips, knee angle).
- Posture transitions (sitting down, standing up, lying down, falling) are found first, with hysteresis, then joined,
  padded by 0.2 s and widened to at least 0.75 s. Moving stretches (walking, waving) are found in what remains.
- Each movement is read once as a whole when it has been over for 0.6 s (`SETTLE`). A movement still going on is
  read every second and needs two agreeing readings.
- Onset and completion are detected. Pre- and post-action context is kept only as the 0.2 s pad. Longer context is
  an open question for Stage 13.1 (Section 14), because demonstrations recorded in the page include more context than
  the movements they are compared with.

**Multi-scale temporal windows.** *Built in part.*

- Implemented: each movement is read over its own length, 0.75 to 5 s. That is an adaptive window, not a fixed
  scale. Someone not moving costs no encoder call. Low frame rates are handled by resampling with gap rules, and
  this was measured at the preview's ~4 fps.
- The first round's fixed trailing windows (`ActionTracker(movements=False)`) are kept for comparison only.
- Planned: true multi-scale reading, meaning several window lengths per movement combined, or a hierarchy of short
  and long actions. Actions longer than 5 s are currently read over their last 5 s.

### Layer 4: Core learning model, ST-GCN++

`stgcn.py`, a pure-PyTorch port of MMAction2's ST-GCN++ (`STGCN` with `gcn_adaptive='init'`, `gcn_with_res=True`,
`tcn_type='mstcn'`, `GCNHead`), without MMCV or MMEngine. *Implemented and verified* as an encoder. *Not yet
validated* as a sufficient representation (Section 15).

- **Checkpoint:** the NTU60 x-sub **2D** joint checkpoint (SHA-256 `86e1e77a…`), trained on HRNet keypoints in the
  COCO-17 layout, the same order YOLO11n-pose outputs. The joint mapping is the identity. 25-joint 3D Kinect
  checkpoints are refused by `check_layout`, and an unknown digest is refused. Weights load with
  `weights_only=True`.
- **Input preparation** (`stgcn.prepare`): resample to 30 Hz with the same gap rules; put the window's median mid-hip
  at the centre of a virtual 1920 x 1080 frame and scale the median box height to 0.8 of half its height
  (`PERSON_HEIGHT`). Then apply `PreNormalize2D`, confidence as the third channel, loop or sample to 100 frames, and a
  zero second person.
- **Output:** the 256-number pooled feature before the classifier, compared by cosine distance.
- **Cost:** about 40 ms per window in a batch and 70 to 200 ms per window on one thread on this machine, which is
  shared with other services. Batches are bounded at 16 (`MAX_BATCH`) to keep memory low.
- **Fallbacks:** without the checkpoint, recognition uses the handcrafted motion features
  (`actions.FeatureEncoder`), and the page says so. DTW over per-step features (`actions.DTWEncoder`) is a
  comparison baseline.

### Layer 5: Separate action and style representations

**A. Action representation (what).** The ST-GCN++ embedding of a movement (or the motion-feature vector without the
checkpoint). Prototypes are computed from every approved demonstration, whoever performed it.

| Requirement | Status |
|---|---|
| Same action across people | Implemented, not yet validated: 48% to 64% of a new home's actions recognized at the segment level, and a third of unfamiliar movement accepted (Section 15) |
| Less dependence on body proportions | Implemented in part: the network input is centred and scaled by box height. Limb proportions are not normalized. Measuring their effect is Stage 13.1 work |
| Different execution speeds | Implemented and verified on GMDCSA24: half and double speed cost nothing measurable with ST-GCN++ |
| Across sessions and viewpoints | Sessions: measured within one dataset only. Viewpoints: not yet measured; planned on MCFD's eight cameras (Section 14) |

**B. Style representation (how).** `motion.style_statistics`: fourteen body-relative statistics of one performance.
They are duration, mean and peak body speed, peak limb speed, smoothness (log dimensionless jerk), vertical and limb
amplitude, forward lean and its range, knee-angle range, time to peak speed, arm-arm and arm-leg coordination, and
hand preference. *Implemented, not yet validated* for personalization.

- **Action-conditioned by construction:** a profile's statistics are compared only with other people's performances of
  the same action (at least three each).
- **Separate from action:** style never enters the action decision, and the action embedding never enters style.
- **Never identity:** measured on four people, a person's style on another occasion is nearer to their own than to
  another person's only 53% of the time, against 50% by chance. Nothing in Home Tower uses style to decide who
  someone is.
- **Learned style head:** `projection.py` holds optional action and style projection heads trained with supervised
  contrastive losses. They were measured and are *not used by the product*: the style head carried the action as well
  as the person.

### Layer 6: Recognition and decision

`actions.ActionLibrary`, `actions.ActionTracker`, `actions.ActionIntervals`.

**Known action recognition.** *Implemented, not yet validated.*

- A movement's embedding is compared with each action's demonstrations by the **mean distance to its three nearest
  demonstrations** (`encoder.nearest`), never with one averaged prototype.
- The relative distance is distance divided by the action's threshold. The action is recognized when this is at most
  1 and the next action is at least 1.15 times farther (`MARGIN`).
- Match score: `1 - relative / 2`, clipped to [0, 1], so 0.5 is the acceptance boundary. The page shows the score.
- Readings become **intervals**: a whole movement recognized once, or two agreeing readings of a movement going on.
  A person's intervals never overlap.

**Unknown action detection.** *Implemented, not yet validated.*

- `unknown` = enough evidence, moving, and no action within its threshold, or two actions too close to choose.
- The threshold for ST-GCN++ (0.138) was chosen on three development people as the most recognitions at no more than
  5% of their unfamiliar movement accepted. On new people in another home it accepts about a third. Class-specific
  thresholds from each action's own spread exist (`spread`) and were not better. Mahalanobis, energy-based and
  calibrated rejection are planned comparisons (Stage 13.1).
- An action is not compared with a window that moves much more slowly than its slowest demonstration (`gate`).

**Personalized style matching.** *Implemented, not yet validated.* A profile's movement characteristics are
computed on request from complete recognized intervals and demonstrations whose segment is assigned to that profile
now. They are compared with everyone else's performances of the same action, and shown only after the household
turns them on for that member (`action_store.py`, `action_style_profiles`).

**Object context recognition.** *Built in part; the fusion described here is planned.*

- Implemented: objects whose detected box touches the person's box are recorded per observation
  (`actions.touching`), and a closed interval carries the labels present for most of it ("near chair"). They are
  **reported, never matched**.
- Planned (Stage 13.4): hand-to-object distance, hand-object co-movement, object near the face, and interaction
  duration, fused with the skeleton evidence for object-defined actions (drinking or eating, phone or cup).
- Rules that will not change: object proximity alone never determines an action. When an action needs object
  evidence that is not available, the reading keeps that uncertainty (for example "hand-to-mouth, object unknown")
  instead of guessing.

### Layer 7: Continual learning and behavioural memory

**Few-shot enrollment.** *Implemented, not yet validated* in a household.

1. The user presses **Record action** beside a person in the page, performs the action, and presses **Stop**
   (`ActionTracker.start_recording` / `stop_recording`).
2. The server checks the recording (`motion.quality`): one segment throughout, 0.4 to 15 s long, the body visible at
   least 70% of the time, no gap over 0.6 s, and that the person moved.
3. The user enters or confirms the action name. Teaching from an unassigned person needs explicit approval and stays
   linked to nobody.
4. The demonstration is encoded at once and its prototype stored.
5. A new demonstration that looks more like another action is held back with a warning
   (`ActionLibrary.suspicious`) until confirmed.
6. The library is rebuilt. No network is retrained.
7. Later readings compare with the new demonstrations.

**Multiple action prototypes.** *Implemented in the simplest form.* Every demonstration is its own prototype, and a
reading uses the mean of the three nearest. This keeps execution variants apart without clustering. Averaged and
k-means prototypes were tried and recognized fewer actions on the development people. Each prototype is stored per
encoder version (`action_prototypes`). When the encoder changes, demonstrations are re-embedded from their stored
sequences. A demonstration in an unknown sequence format is reported incompatible and left out.

**Personal style memory.** *Implemented, not yet validated.* Opt-in per member, correctable through the segment
assignment, and deletable (Section 10).

**Unknown movement review.** *Implemented, not yet validated.* Sustained unknown readings become review candidates
(at most 50, kept for the retention period). The household can label one, which turns it into a demonstration, or
dismiss it. Unknown movement is never turned into a new action automatically.

### Layer 8: Storage and dashboard

`action_store.py` on the existing SQLite history, with numbered migrations recorded in `schema_migrations` (component
`actions`), applied in order inside a transaction. Nothing existing is altered or dropped. *Implemented and
verified* (`tests/test_action_store.py`, `tests/test_action_server.py`).

| Table | Contents |
|---|---|
| `action_models` | Encoder name, version and details |
| `actions` | Action names |
| `action_demonstrations` | Confirmed demonstrations: action, profile (or none, with approval), segment, times, quality, derived pose sequence (float16), style |
| `action_prototypes` | One embedding per demonstration and encoder version |
| `action_intervals` | Recognized and unfamiliar-movement intervals: segment, action, times, score, model, style, correction |
| `action_review` | Unfamiliar-movement candidates awaiting a label, with their derived sequence |
| `action_style_profiles` | Members whose movement characteristics the household turned on |

Dashboard (`camera.html`, served by `camera_server.py`):

| Capability | Status |
|---|---|
| Turn action learning on or off | Implemented and verified |
| View known actions and their demonstrations | Implemented and verified |
| Teach a new action (record, check, name, teach) | Implemented and verified through the HTTP API with real models (`checks/stage13_actions/live_teach.py`); not yet used with a real camera by a household |
| Review, label or dismiss unfamiliar movement | Implemented and verified (API tests) |
| Correct a recognized interval's label | Implemented and verified (API tests) |
| View a member's movement characteristics | Implemented and verified (API tests) |
| Turn style on or off per member | Implemented and verified (API tests) |
| Delete a demonstration, an action, a candidate, a member's style, or everything | Implemented and verified (API tests) |
| Retention period for intervals and candidates (30 days default, adjustable) | Implemented and verified |

## 6. Data flow

For one processed frame:

1. **Perception.** YOLO26s gives person and object boxes. ByteTrack gives track IDs. `TrackSegments.observe` maps
   tracks to segments, and gives no segment to a crowded track. YOLO11n-pose joints are matched to person boxes
   (`matched_joints`).
2. **Buffering.** `ActionTracker.observe` appends `(t, box, joints, touching objects)` to each segment's
   `MotionBuffer`. A segment that ended has its buffer dropped and any open interval closed at the segment's end.
3. **Scheduling.** At most two segments are read per frame (`MAX_EVALUATIONS_PER_FRAME`), each at most every 0.5 s
   (`EVAL_STEP`), longest-waiting first.
4. **Cutting.** The segment's last seven seconds are cut into movements. That costs a few milliseconds and no
   network call. A person not moving reads `still` or `insufficient` with no encoder call.
5. **Encoding.** One window, the movement or the ongoing part of it, is sent to the encoder. Live, the encoding runs
   on one background thread (`ActionWorker`, queue of two, one PyTorch thread), so YOLO keeps the cores. A result is
   applied on a later frame, at the time it was taken. A result for a segment that ended, or from a library that
   changed meanwhile, is dropped.
6. **Decision.** `ActionLibrary.read` gives `recognized` (with name and score), `unknown`, `still` or
   `insufficient`.
7. **Intervals.** `ActionIntervals` opens, extends and closes intervals. It keys them by (tracker run, track, state,
   start), so none is recorded twice, and carries the touching-object labels.
8. **Persistence (live only).** Closed intervals and review candidates are written to SQLite on the server's thread.
   Style statistics are attached per interval and aggregated per member only on request.
9. **Presentation.** The page shows each person's current action and score for two seconds after it ends. It also
   shows the day's intervals, the review queue and, for opted-in members, movement characteristics.

Teaching follows steps 1 to 2, then the recording checks, the encoding of the whole recording, a prototype stored,
and the library rebuilt.

## 7. Model selection

| Option | Why considered | Decision |
|---|---|---|
| Handcrafted motion features (`motion-features/1`) | No model, fast, interpretable | Kept as the fallback without the checkpoint. It tells actions apart when told one is happening, but barely separates them from unfamiliar movement (AUROC about 0.6) |
| DTW over per-step features (`motion-dtw/1`) | Tolerates speed differences | Comparison baseline only, for the same reason |
| **ST-GCN++, NTU60 2D (COCO-17)** | Graph model of joints over time; compact (5.65 MB as ONNX); a public checkpoint in our joint layout; CPU-feasible | **Selected initial backbone** |
| 3D-skeleton checkpoints (25-joint Kinect) | Common in the literature | Refused: wrong joint layout and dimensionality for a single RGB camera |
| Video (RGB) action models | Can see objects | Not selected: costlier on CPU, and they would need frames, which the privacy design avoids keeping |
| Skeleton transformers and other graph networks (CTR-GCN, InfoGCN, PoseC3D) | Possibly stronger | Not evaluated. Candidates if a fine-tuned ST-GCN++ stays insufficient (Section 17) |

Why a frozen encoder with a prototype memory, rather than a classifier: a classifier needs retraining for every new
action, and its softmax over known classes has no natural "none of these". Prototype matching adds an action by adding
rows, and the distance to the nearest prototypes is a direct basis for rejection.

## 8. Training strategy

The training pipeline is in `training/` (*implemented and run end to end on made-up clips only*). It stands alone
from Home Tower (`torch` and `numpy` only) so it can be uploaded to Kaggle. `tests/test_training.py` holds the two
together: the same network and parameter names, the same preprocessing, and a checkpoint that loads into
`stgcn.py`.

### Datasets: verify before use

Every dataset must be checked, before any download, for availability, licence, action labels, joint layout, subject
identifiers and split quality. What is known now:

| Dataset | Availability and licence | Labels | Joints | Subjects | Role |
|---|---|---|---|---|---|
| NTU RGB+D 120 | 2D HRNet skeletons published by MMAction2/PYSKL. Academic, non-commercial research only. Whoever downloads it accepts the terms, so a person decides this, not a script | 120 classes; 26 two-person classes left out | COCO-17 2D (HRNet), identity mapping | 106 people (`P###`) | Main training set (`training/convert.py ntu`) |
| Toyota Smarthome | Skeletons released on request, non-commercial licence | 31 daily-living actions in real homes | 13 LCRNet joints, mapped to COCO-17; eyes and ears missing (confidence 0) | 18 elderly people | Home actions that NTU lacks (`convert.py smarthome`, `home_partial.json`) |
| GMDCSA24 | Public, MIT licence. OmniFall labels are CC BY-NC-SA 4.0 | walk, sit down, stand up, lie down, fall, other | Our own YOLO11n-pose joints from the real pipeline | 4 | Evaluation now. Too small to train on without learning the four people |
| CAUCAFall | Public, CC BY 4.0 (Mendeley Data) | 5 falls, walking, hopping, picking up, sitting down, kneeling | Our YOLO11n-pose joints | 10 | Evaluation (used once as a clean test in the second round, so no longer clean) |
| MCFD (Multiple Cameras Fall) | Public for research | Falls, sitting, lying on a sofa, walking | Our YOLO11n-pose joints | 1 actor, 8 cameras | Reserved as an untouched test, and for viewpoint analysis |
| Charades | Public for non-commercial research. **RGB only, no skeletons**: poses would have to be extracted with our pipeline first | 157 home actions, many object-defined | None shipped | Many | Candidate for object-context work (Stage 13.4), after pose extraction is costed |
| Le2i | No public download link at present (the lab's page says a new link is awaited) | Falls, sit down, stand up, walk | None shipped | 9 | Not usable now |
| Household recordings | Only with every recorded person's consent, recorded through the page as derived skeletons | The household's own actions | Our pipeline's | The household | Final validation (Stage 13.5) and, with consent, personal fine-tuning research |

### Objectives and losses

| Objective | How it is trained (`training/losses.py`, `train.py`) |
|---|---|
| General action recognition | Classification loss on the training classes |
| Cross-person generalization | Subject-disjoint batches and validation; augmentation (below) |
| Few-shot recognition | Episodic loss: classes split into support and query; novel classes held out of training entirely (`novel_classes`) |
| Unknown-action rejection | Supervised contrastive loss (tight classes, separated from others); evaluated as unknown-class AUROC and acceptance on held-out classes |
| Temporal robustness | Augmentation: speed 0.7 to 1.4x, low frame rate 3 to 5 fps, random frame sampling, crops of 60% to 100% of the clip |
| Viewpoint and body robustness | Augmentation: mirror, rotation ±10°, height scale 0.88 to 1.12, box framing, shift, joint noise, joint masking, confidence noise |
| Action-conditioned style | A separate style head on a frozen backbone: contrastive over people within one action (`style_ntu120.json`) |

### Stages

1. `ntu120_frozen.json`: NTU60 backbone frozen; a new classifier and projection learn (about 1 GPU-hour).
2. `ntu120_partial.json`: from stage 1's best epoch, the last 3 of 10 backbone blocks also learn. Earlier blocks and
   their batch-norm statistics stay pretrained.
3. `home_partial.json`: as stage 2 with Toyota Smarthome added.
4. `style_ntu120.json`: the style head, later and separately.

`kaggle_run.py` runs data, stage 1, stage 2, evaluation and export in one Kaggle T4 session, stopping cleanly before
the 12-hour limit and resuming from `last.pt`. `export.py` writes a checkpoint `stgcn.py` can load (with a new
encoder version, so stored prototypes are re-embedded) and optionally ONNX.

### Rules

- Every reported number comes from subjects not trained on, and novel-class numbers from classes not trained on.
  **Training-set performance is never reported as generalization.**
- Start small: one short frozen run to measure clips per second and check that the loss falls, before a full run.
- A trained encoder replaces the shipped one only if, on Home Tower's own evaluation (Section 13) with people none
  of its settings were chosen on, it rejects unfamiliar movement better *and* recognizes at least as many actions.

## 9. Continual learning strategy

Home Tower learns continually in its **memory**, not in its **weights**:

| What changes | When | How | Retraining |
|---|---|---|---|
| A new action | The household teaches it | Demonstrations and prototypes added; library rebuilt | None |
| A better model of an existing action | More demonstrations, or a labelled review candidate | Prototypes added | None |
| A correction | A wrong label fixed, a demonstration deleted | Prototypes moved or removed; the mislabel warning catches some cases before teaching | None |
| The encoder | Rarely, after an offline training run passes the gate in Section 8 | New encoder version; every stored demonstration re-embedded from its derived sequence | Offline, on public data (and, in future, consented household data) |

Rules:

- **Stability:** because the encoder is frozen between versions, teaching action B cannot degrade action A's
  prototypes. Catastrophic forgetting does not arise in the memory. An encoder update is checked against every stored
  action before it replaces the old one.
- **Versioning:** prototypes are stored per encoder key (`stgcnpp-ntu60-2d/2+86e1e77a`). Mixing embeddings of two
  versions is impossible by construction.
- **No silent growth:** unknown movement becomes a review candidate, never an action. A candidate becomes a
  demonstration only when a person labels it.
- **Planned (Stage 13.1 and later):** per-action thresholds learned from the household's own accepted and rejected
  readings, and calibration of the threshold on the household's own everyday movement. Both stay subject to the
  conservative-rejection principle and to measurement on people not used to set them.

## 10. Personalization strategy

Personalization means describing how a household member performs an action. It never means recognizing who they
are.

- **Attribution only through Stage 3.** A performance counts for a member only when its segment is assigned to that
  member. An unassigned segment contributes to nobody. Teaching from an unassigned person needs explicit approval and
  stays unattributed.
- **Computed on request, never stored per profile.** A member's characteristics are medians of the style statistics
  of performances attributed to them *now*. When an assignment is corrected, the evidence moves with it, and there is
  no stale table to fix.
- **Opt-in per member.** Nothing is shown until the household turns it on for that member. Turning it off deletes the
  style numbers of every interval and demonstration attributed to them.
- **Action-conditioned.** A member's statistics for an action are compared with other people's performances of the
  same action, at least three each.
- **Reliable attribution only (planned tightening, Stage 13.3).** Update a member's style only from segments whose
  assignment was confirmed or made with high confidence, and from complete intervals (not cut off by the end of
  coverage).
- **Cross-session consistency (Stage 13.3).** On GMDCSA24, a person's style is not measurably stable across occasions
  (53% against a 50% chance level). Before any trend is shown to the household, it must be shown that a member's
  statistics are more alike across sessions than across people, on household data with consent.

## 11. Storage and privacy

- **No frames.** No image or crop is stored for action learning.
- **Derived data only:** action names, demonstrations' normalized pose sequences (float16, about 6 KB for 3 seconds),
  one embedding per demonstration and encoder, recognized intervals with score and style statistics, and review
  candidates' derived sequences (at most 50).
- **Pose sequences and embeddings are personal information:** gait can identify a person. They stay in the local
  history file and are never sent anywhere.
- **Retention:** recognized intervals and review candidates older than the retention period (30 days by default, up to
  365) are deleted automatically.
- **Deletion:** per demonstration, per action, per review candidate, a member's style, or everything at once.
- **No silent association:** an unassigned demonstration is never linked to a profile afterwards except by the
  household's own correction of the segment assignment.
- **Migrations:** numbered and transactional; they never alter or drop existing tables.

## 12. Deployment strategy

| | Training | Deployment |
|---|---|---|
| Where | Kaggle GPU (one T4), occasionally | The household's own CPU, continuously |
| Framework | PyTorch (`training/`) | PyTorch on CPU (`stgcn.py`); ONNX Runtime or OpenVINO after verification |
| Model | ST-GCN++ fine-tuning | Frozen encoder plus prototype memory |
| Memory | Checkpoints | SQLite history |

Runtime design:

- **Bounded asynchronous inference.** One background worker, one math thread, a queue of two jobs, at most two
  readings per frame, readings only when someone moves. With PyTorch's default threads, ST-GCN++ cut the preview from
  5.3 to 1.9 fps. On one thread the cost is a few percent.
- **ONNX:** `stgcn.export_onnx` writes a 5.65 MB file that passes ONNX's checker. In a separate environment
  (`checks/stage13_actions/onnx_check.py`), ONNX Runtime gave the same readings as PyTorch on all 92 test segments.
  It took about half the time per window. *Export verified; not used by the product.* Adopting it would add
  `onnxruntime` as a dependency, which is a maintainer's decision. OpenVINO: *not evaluated*.

What to measure on every change, alternating with and without action learning within one process, because this
machine's load varies by 20% or more:

| Measure | Current (this shared development machine) | Target |
|---|---|---|
| Encoder latency per window, one thread | 70 to 210 ms PyTorch; about 110 ms ONNX Runtime | Not the limit at ≤1 reading per second per moving person |
| End-to-end camera fps, on vs off | −4% to −5% (`speed.py --mode paired`) | Within 10% |
| CPU utilization | Not yet measured separately | Report per core with and without |
| Memory | +30 to 50 MB peak with ST-GCN++ (about 600 MB total) | Bounded batches; no growth over a day |
| Multi-person | Readings budgeted at two segments per frame; not yet measured with several moving people | Measure with 2 to 4 people |

The existing stages' readings and frame rate must not be degraded. Action learning stays off by default.

## 13. Evaluation metrics and protocol

### Protocol

- **Split by person, never by clip or segment.** Settings are chosen on development people only, leaving one out at a
  time. They are tested on people never used to choose anything.
- **A test set is used once.** After a result on it has been seen, it becomes development data, and a new untouched
  set is needed for the next claim. CAUCAFall was used once in round two. MCFD is reserved as the next untouched set.
- **Cross-home checks.** Thresholds chosen in one home are tested in another, because a household is always a new
  home.
- **Same scoring code for every variant.** `checks/stage13_actions/action_eval.py`; results are written to JSON and
  re-checked with `--check`.

### Metrics

| Level | Metric | Definition |
|---|---|---|
| Segment | Known recognized correctly (recall) | Share of labelled action segments recognized as the right action |
| Segment | Recognized as the wrong action | Share of action segments recognized as another action |
| Segment | Precision | Share of recognized segments that are the labelled action |
| Segment | False rejection rate | Share of action segments read unknown, still or insufficient |
| Segment | Unknown AUROC (other / static) | Separation of known-action distances from unfamiliar-movement (`other`) and static distances |
| Segment | False acceptance (other / static) | Share of unfamiliar or static segments recognized as any action |
| Segment | Closed-set accuracy, macro F1 | As if every segment were a taught action |
| Stream | Event recall, short-action recall (< 2 s) | A labelled action is found when an interval of its name overlaps it within 0.5 s |
| Stream | Interval precision; wrong intervals per minute | An interval is right when it overlaps a labelled action of its name |
| Stream | Event F1 | From event recall and interval precision |
| Few-shot | The above at 1, 5 and 10 demonstrations | Mean and standard deviation over random episodes |
| Robustness | The above under ~4 fps, dropped frames, hidden lower body, speed changes | `PERTURBATIONS` in `action_eval.py` |
| Style | Person-within-action accuracy; same-person-other-occasion nearer than other person | Leave-one-recording-out |
| System | Camera fps on/off, encoder latency, memory | Paired runs in one process |

The practical objective is not AUROC alone. It is the most actions recognized while keeping unfamiliar movement
rarely accepted on people and homes the settings were not chosen on.

## 14. Development roadmap

### Stage 13: Action learning foundation (built, not merged)

Temporal motion buffers, movement segmentation, demonstration enrollment with quality checks, ST-GCN++ integration,
prototype memory, SQLite persistence and dashboard controls, live and replay paths. **Ready to merge** (from
[PLAN.md](../PLAN.md)) when actions taught on the installed camera by household members are recognized in later
sessions, for the people who taught them and for others, with few false recognitions of everyday movement. A
crossing, an unassigned person, a wrong label, a restart and deleting everything must also be checked, and the live
frame rate measured with action learning on.

### Stage 13.1: Generalization and reliability (next; in progress)

- Diagnose why new people's unfamiliar movement is accepted. Look at body proportions, viewpoint, speed, temporal
  alignment, joint confidence and missing joints, demonstration versus reading differences, and prototype spread.
  Each finding needs a measurement behind it.
- Compare rejection rules on subject-disjoint data: nearest-prototype distance, several prototypes per action,
  class-specific thresholds, Mahalanobis distance, energy-based rejection, calibrated confidence. Also compare a
  threshold calibrated on the home's own everyday movement.
- Find out why sit-downs and stand-ups taught through the page are missed before changing any acceptance rule.
  Recorded demonstrations include context that the movements they are compared with do not.
- Test on MCFD, untouched by Stage 13 so far (one new actor, a new room, eight viewpoints), once, with every setting
  frozen first.

### Stage 13.2: Model training

- First experiment on real skeletons, small and on CPU. Check data loading, joint layout, subject-disjoint splits,
  label mapping and convergence. Compare a frozen and a partly fine-tuned encoder.
- Then the Kaggle runs on NTU RGB+D 120 (and Toyota Smarthome), once the licence terms are accepted by a person.
- Adopt a new encoder only through the gate in Section 8.

### Stage 13.3: Personalized behaviour learning

- Action-conditioned style representation evaluated across sessions.
- Update style only from reliably attributed, complete performances.
- Opt-in household personalization with correction and deletion, as built, validated with consenting members.

### Stage 13.4: Context-aware recognition

- Hand-object distance, co-movement, object near the face, and interaction duration from the existing detector's
  boxes.
- Object-defined actions (drinking, eating, phone, cup) recognized only with both skeleton and object evidence.
  Otherwise the reading keeps the uncertainty.

### Stage 13.5: Real-world validation

- Installed household cameras, household members teaching their own actions.
- Several people, crossings and temporary occlusions, restarts and persistent memory, deletion and privacy controls.
- Real CPU performance: fps, latency, CPU and memory with several people over a day.

## 15. Current implementation status

Checked against the working tree on 16 December 2026.

| Capability | Status | Evidence |
|---|---|---|
| Live, recorded and replay input through one tracker | Implemented and verified | `camera_server.py`, `compare_video.py`; `tests/test_action_replay.py` |
| Reuse of YOLO26s, ByteTrack, YOLO11n-pose, posture, segments | Implemented and verified | No second pipeline. Other stages are unaffected by design (action learning only reads); not yet tested with action learning on and off |
| Motion buffer per segment, gap rules, body-relative features | Implemented and verified | `motion.py`; `tests/test_motion.py` |
| Segment isolation (no joining of people) | Implemented and verified | Crossing replay: no segment with two track IDs; `tests/test_actions.py` |
| Movement-based segmentation | Implemented, not yet validated | Second round, uncommitted. Short-action recall on new people 30% to 45% |
| Multi-scale temporal windows | Built in part | Adaptive per-movement window only |
| ST-GCN++ encoder (2D COCO-17 checkpoint) | Implemented and verified as an encoder | `stgcn.py`; `tests/test_stgcn.py`; layout and digest checks |
| ST-GCN++ as a sufficient representation | Implemented, not yet validated | Unknown AUROC 0.67 to 0.75 on a new home |
| Motion-feature and DTW baselines | Implemented and verified | Used as fallback and baseline |
| Known-action recognition | Implemented, not yet validated | New home: 48% to 64% of segments recognized; stream event F1 0.48 to 0.62 |
| Unknown-action rejection | Implemented, not yet validated | 3% of unfamiliar movement accepted on development people, about 33% on new people |
| Short sit-down and stand-up recognition | Implemented, not yet validated | Taught through the live server from five demonstrations: 1 of 6 found in one of two runs |
| Few-shot enrollment with quality checks and mislabel warning | Implemented, not yet validated in a household | Through the HTTP API with real models (`live_teach.py`) |
| Prototype memory, versioned, re-embedding on encoder change | Implemented and verified | `actions.py`, `action_store.py`; restart check gave identical readings |
| Unknown movement review | Implemented and verified (API); not yet used in a household | `tests/test_action_server.py` |
| Style statistics, action-conditioned, opt-in | Implemented, not yet validated | Not stable across occasions on GMDCSA24 |
| Learned action and style projection heads | Implemented, not used by the product | `projection.py`; worse rejection than the raw embedding |
| Object context: touching objects reported per interval | Implemented, not yet validated | Reported, never matched |
| Object context: hand-object fusion | Planned | Stage 13.4 |
| SQLite persistence, migrations, retention, deletion | Implemented and verified | `tests/test_action_store.py` |
| Dashboard controls (teach, review, correct, delete, style opt-in) | Implemented and verified through the API; not yet used by a household | `camera.html`, `tests/test_action_server.py` |
| Bounded background inference | Implemented and verified | −4% to −5% camera fps in paired runs |
| ONNX export | Export verified in a separate environment; not used by the product | `onnx_check.py`, `onnx_results.json` |
| OpenVINO | Not implemented | |
| Kaggle training pipeline | Implemented, not yet validated | Run end to end on made-up clips only; no real-data training yet |
| Fine-tuned encoder | Not implemented | Depends on Stage 13.2 |
| Multi-person performance measurement | Not implemented | Planned in Stage 13.5 |
| Household validation | Not implemented | No household action taught or checked |
| Test suite | 283 tests pass | `.venv/bin/python -m pytest -q`, 16 December 2026 |

## 16. Known limitations

- **Evidence base.** Fourteen people in two homes, from datasets filmed for fall detection. Five fall-dataset actions
  stand in for household actions. No household action has been taught or recognized.
- **Generalization.** The pretrained embedding barely separates taught actions from unfamiliar movement on a new home
  (AUROC 0.67 to 0.75). A threshold chosen in one home does not hold in another.
- **Short actions.** Sit-downs and stand-ups taught through the page are mostly missed. Lying down, and on CAUCAFall
  standing up, are hardly recognized.
- **Skeleton only.** Object-defined actions look alike. Movement toward or away from the camera foreshortens in 2D.
  Hidden legs remove most evidence for sitting down and standing up; those windows read *insufficient*.
- **Low frame rate.** At the preview's 3 to 5 fps, movements shorter than about half a second are poorly sampled.
- **Style is not stable across occasions** on the data available. It is a description, not a signature.
- **Long actions** are read over their last 5 seconds.
- **Single camera.** No fusion across cameras.
- **Development machine.** Timings come from a shared machine whose load varies by 20% or more. Only paired
  comparisons are trusted.

## 17. Future research directions

- **Rejection that transfers between homes:** calibrating on the household's own everyday movement; negative
  prototypes from dismissed review candidates; per-action thresholds from the household's own corrections, measured on
  people who did not set them.
- **Representation:** fine-tuned ST-GCN++ with contrastive and episodic objectives (Stage 13.2). If insufficient,
  compare stronger skeleton models (CTR-GCN, InfoGCN, skeleton transformers, PoseC3D-style heatmaps) under the same
  CPU budget.
- **Normalization:** limb-proportion normalization and viewpoint canonicalization (estimated camera elevation), each
  only if a measurement shows the shift it removes.
- **Temporal structure:** multi-scale reading, actions composed of movements ("walk to the chair, sit down"), and
  actions longer than 5 seconds.
- **Context fusion:** hand-object interaction features with explicit uncertainty when the object is not seen.
- **Personal models:** with consent, a light per-household adapter trained on the household's own confirmed
  demonstrations, kept local.
- **Efficiency:** ONNX Runtime or OpenVINO, quantization, and sharing one encoding between readings.
- **Multi-camera:** combining views of one person when the household has more than one camera.
