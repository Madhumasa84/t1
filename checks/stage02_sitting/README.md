# Stage 2 pose-confidence test

Supporting files for the "Pose-confidence rule rejected" entry under Stage 2 in `PLAN.md`. The test asked whether counting a flat thigh as sitting only when the matched pose box confidence is at least 0.70 removes false sitting for people lying under covers without losing genuine sitting. It does not. The rule is not in the product code.

## Files

| File | Contents |
|---|---|
| `labels.json` | Hand labels in seconds from clip start: lying, seated and standing intervals, sit-down and stand-up times. Written on 25 November 2026 at 15:23:48 UTC, before any model ran on these clips. |
| `clips.json` | The 18 clips: local path, source and SHA-256 of the file that was scored. |
| `frame_labels.json.gz` | Final posture label for every track on every frame, for the current code and for the 0.70 rule, with detector boxes and pose confidences. Produced at commit `ed33d4a`. |
| `score.py` | Scores `frame_labels.json.gz` against `labels.json`. Standard library only. |
| `results.json` | The scored numbers that `PLAN.md` reports. |
| `run_versions.py` | Regenerates `frame_labels.json.gz` by running both versions through the saved-video pipeline. |

## Reproduce the numbers

No models or videos are needed for this step:

```bash
python checks/stage02_sitting/score.py --check
```

It prints the reconciliation with the label file, the per-clip tables and the totals, then confirms they match `results.json`.

## Rerun the models

Set up the runtime and weights as described under Stage 0 in `PLAN.md`. The Mixkit clips belong in `videos/stage2-unseen/` and the UP-Fall excerpts in `videos/up-fall/S1-A8-T1/`. Both folders are ignored by Git and stay on this machine. If a Mixkit clip is missing, download it from the address in `clips.json`; the script refuses a file whose checksum differs.

```bash
.venv/bin/python checks/stage02_sitting/run_versions.py --check
```

Each clip reports whether a fresh run gives the same labels as the saved file. All 18 clips take about 40 minutes on CPU. Add clip names to run a few, and `--videos-root DIR` when the videos live in another checkout. The saved labels describe the estimator before the November 2026 change described at the end of this file. The script carries that estimator and runs it in place of `posture.estimate_posture`, so later estimator changes don't affect the reproduction.

## How time is counted

- A frame counts as sitting when any track's final label is sitting. It is counted once however many people are in view.
- Seconds come from the video timestamps the pipeline uses. A frame lasts until the next frame's timestamp.
- Totals add the 18 clip views: 93.25 lying seconds and 105.52 seated seconds.
- The two UP-Fall files are simultaneous camera views of one participant for the same 5 seconds. They are scored as two clips, so they add 10.00 seated seconds for one 5-second performance. `score.py` also prints the totals with the pair counted once: 100.52 seated seconds either way.
- In UP-Fall camera 2 a second seated person is in view. The participant, on the left, accounts for all 82 sitting frames. The second person was labeled sitting on 67 of those same frames and adds no time.
- Sit-down timing is the start of the first sitting run that reaches into the labeled seated interval, minus the labeled sit-down time. Runs that end more than one second before the labeled time are ignored.

# Stage 2 two-person check

Supporting files for the "Two-person check" entry under Stage 2 in `PLAN.md`. The check asks whether, with two people seated, the standing person's sitting timer stops within one second of the stand-up while the other person's timer keeps counting, with no time assigned to the wrong person. It uses the code on `feature/sitting-time` at `1e5e782`; the estimator is unchanged.

| File | Contents |
|---|---|
| `two_person_labels.json` | Clip source, SHA-256, hand labels for each person and the rule that assigns pipeline boxes to people. Written before any model ran on the clip. |
| `timer_check.py` | Runs a labeled clip through the saved-video pipeline (`--run`) and scores it, or rescores the saved frames without models (`--check`). Used by every timer check in this folder. |
| `two_person_frames.json.gz` | Every frame's person boxes, track IDs, raw and final posture labels, pose matches, hip and knee confidences, and the recorded intervals. |
| `two_person_results.json` | The scored result that `PLAN.md` reports. |

No local footage fit, so the clip is Pexels video 4008311 (Pexels License), kept on this machine at `videos/stage2-two-person/pexels_4008311.mp4`. Download it from the page in `two_person_labels.json`; `--run` refuses a file whose checksum differs.

```bash
python checks/stage02_sitting/timer_check.py --labels two_person_labels.json --check                             # no models or video needed
.venv/bin/python checks/stage02_sitting/timer_check.py --labels two_person_labels.json --run --output /tmp/two   # a few minutes on CPU
```

How it is scored:

- A pipeline box belongs to the person on the left (A) when its centre is left of 45 percent of the frame width, and to the person on the right (B) otherwise. A box spanning both seated positions counts as merged and belongs to neither.
- Each frame lasts until the next frame; the last frame lasts 1/fps, as in the interval recorder.
- Time a person is labeled seated but not counted as sitting goes to the first step that failed in that frame: no person box (detection), a box without a track ID or merged with the other person (tracking), or a tracked box whose final label is not sitting (posture, split into no matched pose, the estimator's label, and the 0.3-second hold).
- Interval recording passes when every track's recorded sitting and unclear intervals equal the intervals rebuilt from its per-frame labels.
- A track belongs to the person whose boxes it holds most often. Sitting on a frame where the track's box belongs to someone else, or to a merged box, is reported as misassigned.
- Each labeled stand-up should stop that person's timer and each sit-down should start it within one second. `transitions` gives the measured stop or start and its error; `other_timers` says whether everyone else seated through that window kept counting.

# Stage 2 one-person timer checks

Three single-person clips supplied by the user and kept on this machine only (`videos/stage2-two-person/vv1.mp4` to `vv3.mp4`). Each `one_person_vvN_labels.json` holds the clip's SHA-256, the hand labels and the identity rule, written before any model ran on it. Beside it are `one_person_vvN_frames.json.gz` and `one_person_vvN_results.json`, in the same format as the two-person check. With one person in view, every pipeline box belongs to A. The results are reported in `PLAN.md`.

```bash
python checks/stage02_sitting/timer_check.py --labels one_person_vv1_labels.json --check   # likewise vv2 and vv3
```

# Stage 2 check on public multi-camera footage

Supporting files for the "Public multi-camera check" entry under Stage 2 in `PLAN.md`. Three scenarios of the Multiple Cameras Fall Dataset (MCFD, Université de Montréal, 2010) show one actor in a 9.0 × 4.7 m room. Eight wide-angle IP cameras near the 2.8 m ceiling film each scenario: in chute18 and chute21 the actor sits down, stands up and falls, and in chute14 lies on a sofa, gets up and falls. Each camera view is a separate clip, 24 in all. The check measures sitting time seen from high camera positions, and scores the visible-lower-leg rule on the same model outputs.

| File | Contents |
|---|---|
| `mcfd_labels.json` | Both public annotations of every clip, copied before any model ran: OmniFall's segments for each camera (CC BY-NC-SA 4.0) and MCFD's own periods (technical report with its 2025 erratum). Also each file's SHA-256 and the checks made on the frames before the run. |
| `mcfd_check.py` | Runs every clip through the saved-video pipeline (`--run`, resumes where it stopped) or rescores the saved frames without models (`--check`). |
| `mcfd_frames.json.gz` | For every frame: person boxes, track IDs, raw and final posture labels, pose matches, hip and knee confidences, and the raw label under the visible-lower-leg rule. |
| `mcfd_results.json` | The scored result that `PLAN.md` reports. |

The three scenario zips (409 MB) download from the dataset page named in `mcfd_labels.json` and unpack into `videos/stage2-public/mcfd/clips/`. The AVI headers declare 120 fps, but the cameras recorded at 30 fps. `timer_check.py` reads the files unchanged and gives the pipeline 30 fps frame times, as the clip's `container_fps` entry asks.

```bash
python checks/stage02_sitting/mcfd_check.py --check           # no models or videos needed
.venv/bin/python checks/stage02_sitting/mcfd_check.py --run   # about 100 minutes on CPU
```

How it is scored:

- The two annotations disagree by up to about 1.5 s, so a state counts only where both agree: seated (OmniFall `sitting`, MCFD sitting), lying on the sofa (`lying`, lying on a sofa), lying on the floor (`fallen`, lying on the ground) and upright (`walk` or `standing`, walking or standing). OmniFall's camera 6 times in chute18 and chute21 run about 0.8 s early. They are used as published, so they shorten camera 6's seated spans.
- The sit-down spans each annotation's movement into the seated period (OmniFall `sit_down`, MCFD moving down), joined. The stand-up spans the movement out of it (`stand_up`, moving up).
- A frame counts as sitting when any track's final label is sitting, and lasts until the next frame.
- The sitting timer is every sitting interval that overlaps the seated span. It passes when it starts within 1 s of the sit-down span and stops within 1 s of the stand-up span.
- The visible-lower-leg rule counts a knee only when the same side's ankle is confident and lower in the image (`timer_check.lower_leg_posture`). The script replays `posture.py`'s 0.3-second hold and interval recorder on that rule's raw labels. Replayed on the pipeline's own raw labels, they must reproduce its final labels and intervals, and the script reports whether they do.

# Stage 2 check on public home recordings

Supporting files for the "Public home-recording check" entry under Stage 2 in `PLAN.md`. GMDCSA24 has 160 clips of four people at home, each room filmed by one fixed camera near eye level: they sit on a bed, a chair or the floor, lie on a bed, walk, exercise and fall, by day and night. The check measures sitting time from a camera position close to the planned household one, and scores the visible-lower-leg rule on the same model outputs. It reuses the scoring of `mcfd_check.py`.

| File | Contents |
|---|---|
| `gmdcsa24_labels.json` | Both public annotations of every clip, copied before any model ran: OmniFall's segments (CC BY-NC-SA 4.0) and the dataset's own free-text periods as written and as parsed (MIT). Also each file's SHA-256, the dataset commit, and the checks made on the frames before the run. |
| `gmdcsa24_check.py` | Runs every clip through the saved-video pipeline (`--run`, resumes where it stopped) or rescores the saved frames without models (`--check`). |
| `gmdcsa24_frames.json.gz` | Per frame, in the same format as `mcfd_frames.json.gz`. |
| `gmdcsa24_results.json` | The scored result that `PLAN.md` reports. |

The videos come from the dataset's GitHub repository at the commit named in `gmdcsa24_labels.json`, cloned into `videos/stage2-public/gmdcsa24/` (1.1 GB of videos). The pipeline times each frame by its container timestamp, so the slightly uneven frame rates (15 or about 30 fps) need no correction.

```bash
python checks/stage02_sitting/gmdcsa24_check.py --check           # no models or videos needed
.venv/bin/python checks/stage02_sitting/gmdcsa24_check.py --run   # about 90 minutes on CPU
```

How it is scored, where it differs from the multi-camera check:

- The dataset's own periods are rounder and may overlap (reading while sitting), so each state is the union of its periods in each annotation, and counts only where both agree: seated (own `Sitting`; OmniFall `sitting`, or `other`, its label for sitting while reading, writing or drinking), lying (own `Sleeping`, OmniFall `lying`), on the floor after a fall (own `Falling`, OmniFall `fallen`) and upright (own `Walking` or `Standing`, OmniFall `walk` or `standing`).
- The midpoint frame of every seated span was looked at before the run. A clip whose OmniFall `other` span did not show the person seated says why in `other_is_not_seated`, and only OmniFall `sitting` counts there.
- A seated span's timer start is scored only where OmniFall labels a movement into it (`sit_down`, or `stand_up` from lying), and its stop only where it labels one out (`stand_up`, `lie_down` or `fall`). Each window spans OmniFall's movement and the own period's start or end, because the own labels have no movement periods. Someone seated when the clip starts or ends has no window there.
- A clip can hold several seated spans, each with its own timer.

# Stage 2 posture estimator change

Supporting files for the "Posture estimator change" entry under Stage 2 in `PLAN.md`. `estimate_posture` changed in three ways:
- a leg counts only with a confident ankle below its knee;
- a thigh pointing almost straight at the camera counts as shortened when its shin shows;
- the shortened-thigh test starts at a knee drop of 0.60 of the thigh's length instead of 0.75.

These files score the estimator before and after the change on every labeled clip set, using the same model outputs for both.

| File | Contents |
|---|---|
| `pose_cache.py` | Reruns clips through the saved-video pipeline and keeps every pose passed to `estimate_posture`: track ID, pose box, 17 joints and the label returned. The poses go to `pipeline_results/poses/NAME/`, outside the repository (8 MB for all five sets). |
| `local_clips.json` | Paths and SHA-256 of the seven clips on this machine: `v4`, `v6` and `v10` for development, and the four phone clips of the timer checks. |
| `posture_change_check.py` | Rebuilds the labels file from the pose cache (`--derive`), or scores both versions from it and compares with the saved result (the default). |
| `posture_change_labels.json.gz` | Per clip, frame and track: the raw label before the change and after it. |
| `posture_change_results.json` | The scored result that `PLAN.md` reports. |

```bash
python checks/stage02_sitting/posture_change_check.py                     # no models, videos or pose cache needed
.venv/bin/python checks/stage02_sitting/posture_change_check.py --derive  # needs the pose cache
```

The pose cache was recorded with `posture.py` as of commit `512abd4`, so the label it holds is the before label. Its `--derive` step adds the after label by calling the current `estimate_posture` on the recorded joints. To rebuild the cache, check out `posture.py` from that commit, then run (several hours on CPU):

```bash
.venv/bin/python checks/stage02_sitting/pose_cache.py gmdcsa24_labels.json
.venv/bin/python checks/stage02_sitting/pose_cache.py mcfd_labels.json
.venv/bin/python checks/stage02_sitting/pose_cache.py clips.json --name unseen
.venv/bin/python checks/stage02_sitting/pose_cache.py local_clips.json --name local
```

How it is scored:

- Each version's raw labels are replayed through `posture.py`'s 0.3-second hold and interval recorder. Each set is then scored the way its own check scores it:
  - GMDCSA24 and MCFD by `gmdcsa24_check.py` and `mcfd_check.py`;
  - the phone clips by `timer_check.py`;
  - the 18-clip set and the development clips with `score.py`'s measures. The development clips' hand labels are in `PLAN.md`: `v10` lying throughout, `v4` seated throughout, `v6` seated from 8.0 s.
- The before labels must reproduce what each set already committed, and the script reports whether they do:
  - for GMDCSA24, MCFD and the phone clips, the raw labels in the saved frames and the saved result;
  - for the 18-clip set, every track's final label in `frame_labels.json.gz`;
  - for the development clips, the totals in `PLAN.md`'s interval table.
- The other checks' saved frames and results still describe the estimator before the change, and their `--check` commands still reproduce them. Their `--run` commands now use the changed estimator. In such a run the visible-lower-leg column of `timer_check.py` equals the raw label, because the estimator now applies that rule itself.
