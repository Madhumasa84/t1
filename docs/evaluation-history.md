# Evaluation history

These are the original Stage 0–3 notes in chronological order. Commands and local paths assume the repository root. The current status and outstanding checks are in the [project plan](../PLAN.md).

## Stage 0 — Get a dependable starting point

- [x] `fix/video-baseline`

Confirm we have usable Git history, install the model dependencies, and locate the weights. Fix the four issues from the project review so they don’t interfere with later tests.

**Ready to merge when** the native camera preview runs past frame 100, a batch with an input/output collision is rejected before any file is written, the unclear-posture count matches labeled frames, and the browser server starts directly and as a module. Run a real-camera smoke test and record the command and result.

**Branch verification.** On Python 3.10.16 with CPU inference, all 13 regression tests passed. A simulated camera ran through frame 101. A five-frame excerpt from `videos/v1.mp4` produced five matched poses with five unclear labels during the posture hold, and the JSON report counted five unclear frames. Both server launch modes served the page and returned an annotated JPEG using the real detector and pose weights.

To repeat the checks on Linux, install FFmpeg with its H.264 encoder, then run these commands from the `t1` checkout. The tested runtime uses the official Ultralytics v8.4.0 release weights in the sibling `weights` directory.

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --torch-backend cpu ultralytics==8.4.216 scipy==1.15.3 lap==0.5.14 pytest
mkdir -p ../weights
for model in yolo26s yolo11n-pose; do
  curl --fail --location --output "../weights/$model.pt" "https://github.com/ultralytics/assets/releases/download/v8.4.0/$model.pt"
done
.venv/bin/python -m pytest -q tests/test_video_baseline.py
```

**Accepted development check.** The household tested the live laptop webcam through the browser. The final baseline suite passed 17 tests, including 101 simulated native-camera frames. We agreed to defer the physical native-camera check to production camera commissioning. At that point, verify the real feed continues updating past frame 100.

## Stage 1 — Notice when the room is empty

- [x] `feature/room-presence`

Show whether someone is visible, no one is visible, or the camera is unavailable. Start with a five-second grace period after the last person disappears. Record one vacancy event when that period expires. A disconnected camera starts a coverage gap. The status applies only to the camera’s view.

**Ready to merge when** a person entering clears the vacancy, one of two people leaving keeps the room occupied, and the last person leaving produces exactly one vacancy event within two seconds after the grace period. Require zero false vacancy notices on the reserved short-occlusion and disconnect clips. Include a pet alone in the room.

**Development verification.** The live preview reports presence for the camera’s field of view. It holds the occupied status through brief occlusions and records one vacancy after five continuous seconds of empty observations. The server writes UTC state changes to local SQLite. Use `--history PATH` to select the file and `--vacancy-grace SECONDS` to change the delay. Saved-video reports include the transitions in `room_presence.events` using seconds from the recording.

The real-model replay used a two-person image, a single-person video frame, and a pet-only image. With one-second samples, the last person left at second 5, the vacancy started at second 10, and the person returned at second 12. There were zero false or missed vacancies in this sequence. The camera backend agreed with the replay and reported a coverage gap on disconnect. All 24 automated tests passed. The household confirmed that room presence worked in the live laptop preview and accepted Stage 1.

## Stage 2 — Measure sitting time

- [x] `feature/sitting-time`

Use the existing posture estimator to record sitting intervals for each visible track. Keep unclear intervals separate so hidden legs don’t inflate sitting time.

**Ready to merge when** the intervals agree with hand-labeled sit-down and stand-up times within the tolerance agreed for the clips. Include two people in different postures and a person partly hidden by furniture.

**Clip selection in progress.** Use `videos/v6.mp4` for development. At half-second sampling, the person lowers onto the sofa around 7.5–8.0 seconds and is visibly seated by 8.0 seconds. The cushion partly obscures the lower body. Reserve `videos/v4.mp4` as a separate check for someone already sitting at the start. An independent clip with a visible stand-up and two people in different postures is still needed for the final check.

**Proposed timing tolerance.** Allow one second on either side of a hand-labeled transition. Report missed or extra intervals separately. Exclude time labeled unclear from sitting totals.

**Posture diagnosis.** In the full-frame-rate model replay of `v4.mp4`, 83 of 229 frames counted as sitting (2.77 of 7.64 seconds). During the 1.90–4.40 second gap both predicted knees passed the confidence cutoff on all 75 frames. At 3.00 seconds the knee markers landed near the elbows, with the cushion obscuring the lap. Lowering the cutoff would not fix this error. In `v6.mp4` the first sitting label appeared at 7.68 seconds, and the model counted 12.04 seconds seated before the 21.00-second ending.

**Stand-up check.** Reprocessing every third frame of the existing laptop preview recording at 10 samples per second yielded 2.20 seconds labeled sitting. The last sitting interval ended at 20.30 seconds, during the visible rise (about 20.2–21.0 seconds). This recording includes the original preview overlays. The same sampling on the walking clip `v3.mp4` produced zero sitting labels. A matched recording of the cushion scene from a wider, slightly side-on view with the legs visible is still needed to measure the effect of camera placement.

**False sitting while lying down.** In `videos/v10.mp4` two people lie under a duvet for the whole 20.56 seconds. The pipeline labeled 162 of 514 frames sitting (159 on one track ID, 3 on another) and none lying down. It tracked the two people as one in 430 frames, but the merged box does not cause the label: sitting persisted in 62 of the 83 frames where they had separate boxes. The pose model places one knee beside the hip under the duvet, and the flat-thigh rule in `posture.py` accepts that knee as sitting with no lower leg in view. All 352 raw sitting calls came from that rule. The lying rule cannot fire because the torso points up the image. `v4.mp4` earns its sitting labels from the same evidence, a guessed knee with the legs out of frame. Requiring a visible lower leg (a confident ankle below the knee) removed all false sitting in `v10.mp4`, but it also removed all 83 sitting frames in `v4.mp4` and moved the first sitting label in `v6.mp4` from 7.68 to 12.0 seconds. The code is unchanged.

**Pose-confidence rule rejected (25 November 2026).** On the development clips, counting a flat thigh as sitting only when the matched pose box confidence is at least 0.70 removed all 162 false frames in `v10.mp4` and kept every sitting frame in `v4.mp4` and `v6.mp4`. A crop of `v10.mp4` about 2.7 times closer still left 13 false frames. We then tested the fixed 0.70 threshold on 18 clips it had never been run on: 16 from Mixkit and the two 5-second UP-Fall views in `videos/up-fall/S1-A8-T1`. Clips were chosen by title and thumbnail. Lying, seated, sit-down and stand-up times were hand labeled from timestamped frames before either version ran. Both versions ran through the saved-video pipeline at `ed33d4a` on identical model outputs.

The rule made no useful difference, so do not adopt it. False sitting while lying under covers stayed at 4.75 of 93.25 seconds. Sitting kept went from 38.13 to 37.96 of 105.52 seated seconds. Sit-down timing was identical in every clip. The poses behind the false labels were confident, with a median pose confidence of 0.84 and 0.87 in the two night-time couple clips.

| Lying under covers | Scene | Lying (s) | False sitting, current code (s) | With 0.70 rule (s) |
|---|---|---|---|---|
| Mixkit 3207 | Couple, bright, close overhead view | 10.83 | 0 | 0 |
| Mixkit 42981 | Couple at night, overhead | 9.59 | 1.54 | 1.54 |
| Mixkit 42972 | Couple on their sides at night | 7.55 | 1.92 | 1.92 |
| Mixkit 31414 | Man, low side view, tosses the duvet | 13.18 | 0 | 0 |
| Mixkit 50754 | Man, before he sits up at 7.2 s | 7.20 | 0 | 0 |
| Mixkit 31399 | Woman under a duvet, before she sits up at 8.3 s | 8.30 | 1.29 | 1.29 |
| Mixkit 48733 | Man on his back at night | 36.60 | 0 | 0 |

| Seated | Scene | Seated (s) | Sitting kept, current code (s) | With 0.70 rule (s) | Sit-down: labeled → first sitting label (s) |
|---|---|---|---|---|---|
| UP-Fall camera 1 | Frontal, full body on a chair | 5.00 | 1.68 | 1.68 | none in clip |
| UP-Fall camera 2 | Side view, second seated person behind | 5.00 | 4.68 | 4.68 | none in clip |
| Mixkit 15774 | Armchair, legs crossed | 7.57 | 7.27 | 7.27 | none in clip |
| Mixkit 12837 | Park bench, frontal, shins in view | 10.60 | 0 | 0 | none in clip |
| Mixkit 250 | Couch, lap and legs out of frame | 14.18 | 0 | 0 | none in clip |
| Mixkit 48751 | Armchair with a blanket, camera pushes in | 23.00 | 9.72 | 9.72 | none in clip |
| Mixkit 12866 | Rises from an armchair and sits again | 3.46 | 1.98 | 1.98 | 6.4 → 7.12 (+0.72) |
| Mixkit 50764 | Sits on a sofa with legs stretched out | 7.14 | 6.92 | 6.92 | 2.2 → 2.42 (+0.22) |
| Mixkit 26083 | Sits at a table, legs hidden | 4.18 | 0 | 0 | 7.0 → never |
| Mixkit 29328 | Sits behind a pizza box, head out of frame | 8.45 | 5.88 | 5.71 | 5.4 → 5.71 (+0.31) |
| Mixkit 16156 | Sits on the ground, seen from behind | 16.94 | 0 | 0 | 11.1 → 10.62, three frames during the squat, then never |

Other results from the same runs, identical in both versions. In Mixkit 12866 the first sitting interval ended at 1.12 seconds against a labeled stand-up at 1.1 seconds. No frame was labeled sitting during the labeled standing intervals in Mixkit 12866, 26083 and 16156. In Mixkit 48751 the hips leave the frame at about 9.6 seconds, and 9.28 of those 9.6 seconds were labeled sitting. The frontal bench clip Mixkit 12837 had 22 frames labeled standing while the man sat. Lying down was labeled in Mixkit 31414, 50754 and 48733, and for five frames in Mixkit 31399 after the woman had sat up.

How the totals are counted. They add the 18 clip views, and every labeled second is covered by processed frames: 93.25 lying seconds and 105.52 seated seconds, matching `checks/stage02_sitting/labels.json`. A frame counts as sitting when any track is labeled sitting, so it is counted once however many people are in view. The two UP-Fall files are simultaneous camera views of one participant for the same 5 seconds. They are scored as two clips and add 10.00 seated seconds and 6.36 kept seconds for one 5-second performance. With the pair counted once, the seated total is 100.52 seconds, with 33.45 kept using camera 1 or 36.45 using camera 2 (33.28 or 36.28 with the rule). In camera 2 the participant accounts for all 82 sitting frames. The second seated person was labeled sitting on 67 of those same frames and adds no time.

Scored afterwards on the same recordings, and not part of the comparison planned before the runs, the visible-lower-leg rule removed all 114 false sitting frames in the lying clips. It cut Mixkit 29328 from 141 to 5 sitting frames and Mixkit 48751 from 243 to 186, and left the other seated clips unchanged. These figures came from full joint traces that were not kept, so `checks/stage02_sitting` does not reproduce them. The rule still needs its own test on fresh labeled clips before any decision.

To reproduce the tables, run `python checks/stage02_sitting/score.py --check`. The folder holds the hand labels, the per-frame labels from both versions, the clip checksums and a script that reruns both versions. The Mixkit clips are in `videos/stage2-unseen/` and download from `https://assets.mixkit.co/videos/ID/ID-720.mp4`. Videos stay on this machine and out of the repository. Stage 2 stays open: the false sitting under covers, the missed sitting behind tables and in frontal views, and the two-person check remain unresolved.

**Per-track interval recording (25 November 2026).** Saved-video processing and the browser preview now share one recorder, `PostureIntervals` in `posture.py`. It turns each track's final posture labels into sitting and unclear intervals, using the recording's timestamps for videos and elapsed time for live input. The README explains the counting rules, the `sitting_time_by_track_id` report section and the `posture_intervals` history table. The posture labels themselves are unchanged: `run_versions.py --check upfall_cam1` reproduced the saved labels exactly. Timestamped tests with hand-worked totals cover two simultaneous tracks in different postures, sitting → unclear → sitting, irregular frame spacing, a disappearance, a disconnect, a new session, a reused display ID and the end of a video. The same observations fed through the saved-video pipeline and the preview server produce identical intervals.

Real-model replays at full frame rate. Each total equals the sum of its intervals.

| Clip | Hand label | Sitting intervals (s) | Sitting | Unclear |
|---|---|---|---|---|
| `v6.mp4`, 21.00 s, one track | Lowers onto the sofa 7.5–8.0 s, seated to the end | 7.68–8.24, 9.08–10.08, 10.52–21.00 | 12.04 s | 4.52 s: 4.44–7.68, 8.24–9.08, 10.08–10.52 |
| `v4.mp4`, 7.64 s, one track | Seated throughout | 0.30–0.83, 1.17–1.50, 1.83–1.90, 4.40–6.11, 6.44–6.57 | 2.77 s | 4.87 s, longest 1.90–4.40 |
| `v10.mp4`, 20.56 s, five tracks | Two people lying under a duvet throughout | Track 1: 1.36–1.84, 3.84–4.28, 5.04–5.16, 5.80–6.00, 6.36–8.52, 10.36–11.44, 13.20–13.72, 15.32–16.68. Track 8: 20.44–20.56 | 6.48 s, all false | 17.12 s |

In `v6.mp4` the first sitting label falls inside the one-second tolerance of the sit-down. Of the 13.0 seconds seated after 8.0 seconds, 11.72 count as sitting. The two unclear spans while seated (1.28 seconds) split one hand-labeled interval into three, which counts as two extra intervals under the proposed scoring. `v4.mp4` keeps 2.77 of 7.64 seated seconds in five pieces. In `v10.mp4` the known false labels become 6.48 seconds of sitting in nine intervals: 6.36 seconds on track 1, which holds both people for most of the clip, and 0.12 seconds on track 8 in the last frames. The longest false interval is 2.16 seconds. Six of the nine are shorter than 0.6 seconds, but `v4.mp4` also has a genuine 0.07-second interval, so a minimum duration would discard real sitting as well.

Live check. `v6.mp4` was sent to the real preview server as JPEG frames at the video's own pace, as a browser camera would send them. The server processed 100 of 525 frames (4.7 per second) and recorded 11.72 seconds of sitting in three intervals and 3.94 seconds unclear, against 12.04 and 4.52 seconds in the replay. When the frames stopped, the server's idle check closed the intervals at the last processed frame and saved them to SQLite, where the totals matched. The presence history also logged a coverage gap after the first frame. This is existing behavior: the first inference most likely took more than 3 seconds to warm up. No physical webcam or browser was available for this check. The independent final-check clip with a visible stand-up and two people in different postures is still needed.

**Two-person check (26 November 2026).** No local clip had two seated people with one standing up: `v9.mp4` has three people seated throughout, and the rest show one person or two people lying down. The test used Pexels video 4008311, a continuous 24.84-second shot. Woman A, in a yellow T-shirt on the left, stays seated throughout. Woman B, in a white hoodie on the right, leaves the seat at 6.7 seconds, walks past the camera, is out of view from 7.5 to 9.8 seconds, and then stands in the kitchen. The labels and the rule assigning boxes to people were written before any model ran. The files are in `checks/stage02_sitting/two_person*`, and `python checks/stage02_sitting/timer_check.py --labels two_person_labels.json --check` reproduces the result.

The check fails at posture labeling, so it does not yet test the timers.

| Person | Track IDs | Seated (labeled) | Counted as sitting | Where the seated time went |
|---|---|---|---|---|
| A | 1, all 621 frames | 0–24.84 s | 0 s | Unclear 24.80 s, no matched pose 0.04 s |
| B | 2 until 7.52 s, then 5 from 9.84 s | 0–6.70 s | 0 s | Unclear 6.72 s; the frame at 6.68 s lasts until 6.72 s |

Detection and tracking held. Neither track ever moved to the other person, a box covering both women at 7.44 seconds stayed untracked for that one frame, and no sitting time went to the wrong person or to a merged box. B was absent from 7.60 to 9.76 seconds, matching her labeled time out of view, and track 5 labeled her standing on 303 of its 375 frames. The recorded intervals match the per-frame labels exactly. B's timer never started, so its stop against the ±1-second tolerance could not be measured. A's timer did not keep counting through the stand-up because it never ran.

The cause is camera framing. The bottom of the frame cuts through both women's laps, and every seated box reaches it. No seated frame has a knee at the 0.30 joint cutoff: the median best knee confidence is 0.03 for A and 0.02 for B, and the median best hip is 0.16 for both. Both sitting rules need a knee, so the estimator returns unclear by design. This is the same pattern as Mixkit 250, where the lap and legs are out of frame. The two-person timer question still needs a clip that shows both people's knees, framed like the proposed wider camera placement.

**One-person timer checks (26 November 2026).** No public clip qualified for a two-person check with hips and knees in view. Of Pexels 7969387, 8484797 and 9354153, none keeps a seated person's hips and knees visible through the other person's sit-down. The user then supplied three local clips, kept on this machine only. Each shows one person, so together they test one timer at a time. vv2 covers A's role of sitting without a break, vv1 the stop at a stand-up, and vv3 the start at a sit-down. They do not answer the two-person questions of A continuing to count while B moves, or time going to the wrong person. Both two-person checks stay open. The labels were written before any model ran, and `python checks/stage02_sitting/timer_check.py --labels one_person_vv1_labels.json --check` (and likewise for `vv2` and `vv3`) reproduces each result.

| Clip | Labeled | Timer | Error | Sitting counted | Lost | Gained | Track IDs |
|---|---|---|---|---|---|---|---|
| vv1, 36.32 s, man in silhouette with a cane | Seated 0–11.5 s, stand-up at 11.5 s | Sitting 0.32–12.36 s | Stops +0.86 s | 11.20 of 11.50 s | 0.32 s, the 0.3-second hold at the start | 0.84 s while rising | 1 throughout; no box for two frames at 12.84–12.88 s, bent over the cane |
| vv2, 10.92 s, man seated with a white cane | Seated throughout | Sitting 0.32–10.92 s | No transition | 10.60 of 10.92 s | 0.32 s, the hold at the start | 0 s | 1 on all 273 frames |
| vv3, 15.70 s, man sits astride a chair | Walks in at 4.0 s, sit-down at 8.9 s | Sitting 8.63–8.68 s, then 9.22–12.97 s | First sitting frame −0.27 s; sustained sitting +0.32 s | 3.75 of 6.80 s | 3.00 s: unclear 2.67 s from 12.97 s to the end, hold 0.33 s | 0.04 s, one frame during the descent | 1 from 4.42 s; the first detected frame was untracked |

Every timer moved within the one-second tolerance, and no clip had an ID change. The recorded intervals match the per-frame labels in all three. Hips and knees were confident in every seated frame: the median best confidence was 0.99 or higher.

Two estimator behaviors account for the timing. In `vv1.mp4` the label stays sitting for 0.86 seconds after his hips leave the seat, because he rises slowly while bent forward with his thighs still level. That is within the tolerance but close to its edge. In `vv3.mp4`, seen from the front while he sits astride the chair, each knee drops 0.48–0.79 of the thigh's length below the hip in the frames sampled after he sits. The flat-thigh rule calls sitting only up to 0.60, and the shortened-thigh rule needs at least 0.75 on both sides. From 12.97 seconds he leans on the chair back, the left thigh measures 0.61–0.64 and the right 0.73–0.79, so neither rule applies and 2.67 seated seconds are labeled unclear. The same rule fired once during his descent at 8.63 seconds, when both thighs measured 0.81 with his hips still above the seat. The estimator is unchanged; these are findings for the accuracy review.

**Public multi-camera check (28 November 2026).** With no household camera installed yet, the sitting rules were run on public footage instead: three scenarios of the Multiple Cameras Fall Dataset (MCFD; Auvinet et al., Université de Montréal technical report 1350, 2010), a 409 MB download. In chute18 and chute21 one actor walks in, sits in an armchair for 3.0–6.2 seconds, stands up and falls onto a mattress. In chute14 the actor lies on a two-seat sofa with bent knees, gets up and falls. Eight wide-angle 720 × 480 cameras, high on the walls and in the corners of a 9.0 × 4.7 m room, film every scenario, making 24 clips. Two public annotations exist, OmniFall's and the dataset's own, and both were copied into `checks/stage02_sitting/mcfd_labels.json` before any model ran. They differ by up to about 1.5 seconds, so a state counts only where both agree, and each sit-down and stand-up spans both. The AVI headers declare 120 fps, but the annotations and the report's camera delays fit 30 fps, so `timer_check.py` gives the pipeline 30 fps frame times. Each clip ran once through the saved-video pipeline, about 100 minutes on CPU in all. The visible-lower-leg rule was scored on the same model outputs by replaying `posture.py`'s hold and interval recorder on its raw labels. Replayed on the current rule's raw labels, the same code reproduced the pipeline's final labels and intervals on all 24 clips. `python checks/stage02_sitting/mcfd_check.py --check` reproduces the tables.

Each camera saw two seated periods, one in chute18 and one in chute21. Both rules started and stopped on time in the same views.

| Camera | Seated, both annotations agree | Counted as sitting, current rule | Visible-lower-leg rule | Timer started within 1 s | Stopped within 1 s |
|---|---|---|---|---|---|
| 1 | 8.4 s | 0.9 s | 0.4 s | 0 of 2 | 1 of 2 |
| 2 | 8.4 s | 0.2 s | 0.2 s | 1 of 2 | 0 of 2 |
| 3 | 8.3 s | 0 s | 0 s | 0 of 2 | 0 of 2 |
| 4 | 8.4 s | 0 s | 0 s | 0 of 2 | 0 of 2 |
| 5 | 8.4 s | 0 s | 0 s | 0 of 2 | 0 of 2 |
| 6 | 9.5 s | 1.1 s | 1.1 s | 1 of 2 | 1 of 2 |
| 7 | 8.4 s | 0.8 s | 0.8 s | 1 of 2 | 1 of 2 |
| 8 | 8.3 s | 1.7 s | 0.3 s | 1 of 2 | 1 of 2 |
| All | 68.0 s | 4.7 s (7%) | 2.9 s (4%) | 4 of 16 | 4 of 16 |

The on-time starts and stops flatter the timers: no view counted half its seated time. The best, chute18 camera 8, started and stopped on time but counted 1.47 of 3.00 seconds, in two intervals. chute21 camera 2 started on time and stopped 5.1 seconds early. Neither rule called sitting while the actor was upright (93.2 seconds) or lying on the floor after a fall (44.1 seconds). Both counted 1.0 of 55.4 seconds as sitting while the actor lay on the sofa: 0.83 seconds on camera 1, 0.10 on camera 2 and 0.07 on camera 8. In those frames a knee had a confident ankle below it, so the visible-lower-leg rule counted them too.

The current rule missed 63.3 seated seconds and the visible-lower-leg rule 65.1. By the first step that failed:

| First failing step | Current rule | Visible-lower-leg rule |
|---|---|---|
| No person box | 20.0 s | 20.0 s |
| A box but no matched pose | 25.1 s | 25.1 s |
| A box without a track ID | 0.4 s | 0.4 s |
| The 0.3-second hold after a label change | 11.4 s | 10.9 s |
| Estimator said unclear | 6.2 s | 8.6 s |
| Estimator said standing or lying down | 0.2 s | 0.2 s |

Almost three quarters of the missed time was lost before the posture rules ran. The detector boxed the seated actor in 71 percent of seated time, and a pose matched in 34 percent. Seated boxes were small: the median per view was 28 to 148 pixels tall, in frames processed at 640 × 426. chute21 camera 6 never tracked the actor in the tub armchair during the 6.2 seated seconds, although the actor is in plain view, and chute18 camera 2 shows the actor only partly, at the frame edge. A matched pose was not enough. In chute18 the actor is largest on camera 5, with a pose on 84 percent of seated frames, and near the edge of the wide-angle view on camera 1, with a pose on every seated frame. They counted 0 and 0.33 seconds, mostly because the estimator returned unclear. Where a pose matched, the current rule's raw label was sitting on 71 percent of frames (the visible-lower-leg rule's on 61 percent), but in short runs between frames with no pose or an unclear label. The hold reports a posture only after it has lasted 0.3 seconds, nine frames here, so short runs never reached the final label: chute21 camera 4 had 31 raw sitting frames in 22 runs of at most three frames, and counted nothing.

High wide-angle cameras like these suit the sitting rules poorly, mainly because detection and pose fail on a small, foreshortened seated person. The footage differs from the planned household camera in several ways at once (height, lens distortion, 720 × 480 resolution and 2010-era compression), so it cannot say which matters most. It agrees with the one-person checks, where nearby phone clips with the whole body large in the frame (vv1 and vv2) kept 97 percent of seated time. The household camera should show a seated person large in the frame, hips to feet, rather than cover the whole room from a high corner.

The visible-lower-leg rule gained nothing here. It removed no false sitting and cut the counted seated time from 4.7 to 2.9 seconds, on cameras 8 (1.7 to 0.3 seconds) and 1 (0.9 to 0.4). Lying under covers, the case it was meant for, does not occur in this footage, so the rule stays undecided and the code is unchanged.

The OmniFall segments in `mcfd_labels.json` are licensed CC BY-NC-SA 4.0. The MCFD videos state no licence, and the dataset page asks users to cite the technical report. The videos stay on this machine in `videos/stage2-public/`. Stage 2 stays open: the household camera position, false sitting under covers, and the two-person check with both people's knees in view.

**Public home-recording check (29 November 2026).** The same check was run on GMDCSA24 (Alam et al., Data in Brief, 2024; MIT licence): 160 clips, 21.5 minutes in all, in which four people at home sit on a bed, a chair or the floor, lie on a bed, walk, exercise and fall, by day and night. Each room is filmed by one fixed camera near eye level, judging by the frames, not from a high corner, and a seated person's box is a median 40 to 70 percent of the frame height per subject. The clips are 1280 × 720 (142, processed at 640 × 360) or 640 × 480 (18), at about 30 or 15 fps. The two public annotations, OmniFall's segments and the dataset's own free-text periods, were copied into `checks/stage02_sitting/gmdcsa24_labels.json` before any model ran. OmniFall calls sitting while reading, writing or drinking "other", so a moment counts as seated where the dataset's own labels say sitting and OmniFall says sitting or other. The midpoint frame of every such span was looked at. 77 of 79 showed the person seated, and the other two (kneeling over a notebook, and on all fours after push-ups) are left out. A timer start is scored only where OmniFall labels a movement into the seat (sitting down, or rising from lying to sitting), and a stop only where it labels one out (standing up, lying down or falling). Each clip ran once through the saved-video pipeline, about 90 minutes on CPU in all. `python checks/stage02_sitting/gmdcsa24_check.py --check` reproduces the tables.

| Subject | Seated, both annotations agree | Counted as sitting, current rule | Visible-lower-leg rule | Timer started within 1 s | Stopped within 1 s |
|---|---|---|---|---|---|
| 1 | 39.2 s | 8.9 s | 8.9 s | 4 of 5 | 4 of 12 |
| 2 | 58.8 s | 31.8 s | 22.8 s | 4 of 4 | 5 of 5 |
| 3 | 104.8 s | 83.9 s | 81.6 s | 6 of 6 | 5 of 6 |
| 4 | 115.9 s | 75.1 s | 67.3 s | 5 of 5 | 7 of 9 |
| All | 318.7 s | 199.6 s (63%) | 180.6 s (57%) | 19 of 20 | 21 of 32 |

The timer columns are for the current rule. Every timer that started stopped within the tolerance. The 11 missed stops belong to people already seated when the clip begins, for 0.26 to 2.58 seconds before they stand up or fall, whose timer never started. The one late start, `Subject_1/ADL/05`, came 4.6 seconds after he sat on the bed to read. Neither rule called sitting while a person was upright (179.2 seconds), lying uncovered on a bed or the floor (26.4 seconds) or on the floor after a fall (173.9 seconds).

The current rule missed 119.0 seated seconds and the visible-lower-leg rule 138.1. By the first step that failed:

| First failing step | Current rule | Visible-lower-leg rule |
|---|---|---|
| No person box | 0.7 s | 0.7 s |
| A box but no matched pose | 0.5 s | 0.5 s |
| A box without a track ID | 0.1 s | 0.1 s |
| The 0.3-second hold after a label change | 48.3 s | 54.6 s |
| Estimator said unclear | 65.2 s | 78.0 s |
| Estimator said standing or lying down | 4.3 s | 4.3 s |

Unlike the high cameras, detection, pose and tracking lost only 1.3 seconds. The losses come from the posture rules. Where a pose matched, the raw label was sitting on 77 percent of seated frames and unclear on 22 percent. Grouped by the seat each clip's description names, unclear was rarest on the floor (12 percent of frames, with 49.7 of 63.8 seconds counted) and on beds (17 percent, 98.9 of 155.3 seconds), and most common on chairs (49 percent, 8.4 of 24.2 seconds). Clips naming more than one seat, or none, counted 42.7 of 75.4 seconds. Subject 1 faces the camera on a chair while reading in `ADL/07` and `ADL/11`, which counted 0 and 5 percent of their seated time, although his seated box is the largest in the dataset. The saved frames hold no joint positions, so this check cannot say which rule returned unclear. In `vv3.mp4`, also seen from the front on a chair, it was the thigh-length rules. The 48.3 seconds lost in the hold are frames whose raw label was sitting while the final label had not yet changed.

A camera near eye level with the seated person large in the frame removes the failures that dominated the high cameras. 19 of 20 timers started on time and every timer that started stopped on time. This supports the camera advice above. Seated time is still undercounted by 37 percent, because the estimator returns unclear. The rate is highest on chairs, but beds, with half the seated time, lose the most: 56.4 seconds. That is the next thing to examine in the estimator.

The visible-lower-leg rule again removed no false sitting, because there was none. It cut the counted seated time by 19.1 seconds, all in five clips of sitting on the edge of a bed (`Subject_4/ADL/09` fell from 11.7 to 3.9 seconds). It started `Subject_2/ADL/14`'s timer 1.9 seconds late and never started `Subject_2/ADL/01`'s. Nobody lies under covers in GMDCSA24, so the rule stays undecided and the code is unchanged.

The OmniFall segments in `gmdcsa24_labels.json` are licensed CC BY-NC-SA 4.0, and the dataset's videos and labels MIT. The videos stay on this machine in `videos/stage2-public/gmdcsa24/`. Stage 2 stays open: where to place the household camera, false sitting under covers, the two-person check with both people's knees in view, and the unclear labels on seated people.

**Posture estimator change (30 November 2026).** The saved frames hold no joint positions, so `checks/stage02_sitting/pose_cache.py` reran the saved-video pipeline on every labeled clip set and kept the joints of every pose passed to the estimator, 54,775 poses in all. They are stored in `pipeline_results/poses/`, outside the repository. The 184 GMDCSA24 and MCFD reruns reproduced their saved frames exactly. In the other sets, the recorded labels reproduce each check's saved labels. The poses are therefore the model outputs the earlier checks scored, and posture rules can now be tried on them without models.

Of 8,270 tracked poses on GMDCSA24's seated people, the old rules called 77 percent sitting and 22 percent unclear. Among the unclear poses, three patterns dominated:
- 40 percent had one thigh passing the shortened-thigh test while the other knee dropped 0.60–0.75 of the thigh's length. That falls between the flat-thigh rule (up to 0.60) and the shortened-thigh rule (from 0.75), so neither applied. This was 76 percent of unclear poses on beds, and the same gap left 2.67 seconds unclear in `vv3.mp4`.
- 28 percent had both thighs shorter than a quarter of the torso, pointing almost straight at the camera. This was 87 percent of unclear poses on chairs.
- 14 percent had a torso leaning too far from vertical.

`estimate_posture` now applies three changes:
1. The shortened-thigh test starts where the flat-thigh test ends, at a knee drop of 0.60 of the thigh's length instead of 0.75. A steeper thigh still means standing unless it projects shorter than both the torso and the shin.
2. A thigh shorter than a quarter of the torso counts as shortened when its shin shows, at least a quarter of the torso long.
3. A leg counts only with a confident ankle below its knee: the visible-lower-leg rule from the earlier checks. A knee guessed under a duvet or behind furniture is no longer evidence of sitting.

Legs whose ankles are hidden now leave the posture unclear by design, so the household camera must show a seated person hips to feet. The rules were chosen on the GMDCSA24 poses and checked against the 18-clip set and the development clips. MCFD was scored only after the choice. Four unit tests cover the changes, and three of them fail on the old estimator.

Before and after on the same model outputs. Each set is scored the way its own check scores it, from the replayed 0.3-second hold and interval recorder:

| Set | Measure | Before | After |
|---|---|---|---|
| GMDCSA24, eye-level home cameras | Seated time counted | 199.6 of 318.7 s (63%) | 247.1 s (78%) |
| | Timers started, stopped within 1 s | 19 of 20, 21 of 32 | 19 of 20, 30 of 32 |
| | Sitting while upright, lying, or on the floor after a fall | 0 of 379.5 s | 0 s |
| 18-clip set from the pose-confidence test | False sitting while lying under covers | 4.75 of 93.25 s | 0 s |
| | Seated time counted | 38.13 of 105.52 s | 34.02 s |
| | Sitting while standing | 0 of 18.30 s | 0 s |
| Development clips | `v10.mp4`, false sitting under a duvet | 6.48 of 20.56 s | 0 s |
| | `v4.mp4`, seated with the legs out of frame | 2.77 of 7.64 s | 0 s |
| | `v6.mp4`, seated after 8.0 s | 11.72 of 13.00 s | 9.00 s |
| Phone clips | Seated time counted in vv1, vv2, vv3 | 11.20, 10.60, 3.75 s | 11.20, 10.60, 6.76 s |
| | Timer errors: vv1 stop, vv3 start | +0.86 s, −0.27 s | unchanged |
| | Two-person clip, laps out of frame | 0 s counted | 0 s |
| MCFD, high ceiling cameras | Seated time counted | 4.7 of 68.0 s | 4.1 s |
| | Timers started, stopped within 1 s | 4 of 16, 4 of 16 | unchanged |
| | Sitting while lying on the sofa, upright, on the floor | 1.0 of 55.4, 0 of 93.2, 0 of 44.1 s | 1.5, 0.1, 0 s |

On GMDCSA24, seated time labeled unclear fell from 65.2 to 29.3 seconds, and time lost in the hold fell from 48.3 to 36.5 seconds. By seat:
- Chairs: 8.4 → 22.2 of 24.2 seconds. Subject 1, who faces the camera while reading, went from 0 to 6.69 seconds in `ADL/07` and from 0.24 to 5.10 in `ADL/11`.
- Beds: 98.9 → 119.3 of 155.3 seconds.
- Floor: 49.7 → 49.4 of 63.8 seconds.
- Clips naming several seats or none: 42.7 → 56.1 of 75.4 seconds.

Ten timers that never ran now start and stop on time. All ten belong to people seated when the clip begins. The late start in `Subject_1/ADL/05` moved from 4.6 to 0.2 seconds after he sat down.

The losses are people sitting on a bed whose ankles the model did not see confidently:
- `Subject_4/ADL/09` fell from 11.73 to 4.19 seconds.
- `Subject_2/ADL/14` fell from 2.74 to 0.27 seconds, and its start moved from on time to 1.7 seconds late.
- `Subject_2/ADL/01` fell from 3.74 to 0 seconds, and its stop is now one of the two missed.

In the 18-clip set:
- False sitting disappeared from all three couple and duvet clips that had it: Mixkit 42981, 42972 and 31399.
- UP-Fall camera 1, frontal on a chair, rose from 1.68 to 4.68 of 5.00 seconds.
- Sit-down errors improved slightly, from +0.72 to +0.64 seconds in Mixkit 12866 and from +0.22 to +0.14 in Mixkit 50764.
- Mixkit 29328, seated behind a pizza box, fell from 5.88 to 0.21 seconds, and its first sitting label moved from +0.31 to +2.61 seconds after the sit-down.
- Mixkit 48751, in an armchair under a blanket, fell from 9.72 to 7.68 seconds.

In `v6.mp4` the cushion hides the lower legs, so the first sitting label moved from 7.68 to 12.0 seconds, outside the tolerance. These are the hidden-leg cases the camera requirement rules out.

The MCFD changes are small and come from steep ceiling views. On camera 2 of chute14 the sofa runs top to bottom in the image. Seen from above its end, the actor lying along it with knees bent and feet down looks in 2D exactly like someone seated facing the camera, and the old rules had already counted 0.1 seconds there. On camera 7 the actor walks away below a steep camera, which shortens a standing person's thighs into the widened shortened-thigh range. The hold removed most of those frames, and 0.1 seconds got through. Seated time moved within single cameras, from 1.47 to 0.33 seconds on chute18 camera 8 and from 1.13 to 2.23 on chute18 camera 6. Detection and pose matching still lose most of MCFD's seated time.

`python checks/stage02_sitting/posture_change_check.py` scores both versions from `checks/stage02_sitting/posture_change_labels.json.gz` and compares the result with `posture_change_results.json`, with no models or videos. For every set it also checks that the before labels reproduce what that set already committed:
- for GMDCSA24, MCFD and the phone clips, the saved frames and results;
- for the 18-clip set, the final label of every track in every frame;
- for the development clips, the totals in the 25 November interval table. The earlier checks' committed results still describe the old estimator, and their `--check` commands still reproduce them. A new `--run` would use the new one.

A person partly hidden by furniture now counts as unclear rather than sitting, which is the recorded unclear time the stage asks for. False sitting under covers is resolved on every labeled clip available.

**Accepted (30 November 2026).** All 40 automated tests passed, including the Stage 0 and Stage 1 regression tests. JEV rated the code and the evaluation scripts medium risk, with no strong security or missing-test signal. It was run without the JSON labels and results, which exceeded its input limit. The household accepted Stage 2, and the camera will be placed at installation to show a seated person hips to feet, from about seated height rather than a ceiling corner. The two-person check with both people's knees in view was not run, because no available clip showed it. It moves to Stage 3 and will use footage from the installed camera.

## Stage 3 — Assign activity to household members

- [ ] `feature/household-profiles`

Let an adult create named profiles for parents, grandparents, and children, assign a visible track, and correct a mistaken assignment. A temporary track ID is valid only for that track. Leave uncertain activity unassigned and exclude it from individual totals.

**Ready to merge when** two people crossing paths, someone leaving and returning, and a restart all preserve correct attribution or leave it open for review. Correct an assignment and verify the affected person’s activity history. Include the two-person sitting check carried over from Stage 2, filmed by the installed camera with both people's knees in view. One person's sitting time must keep counting while the other sits down or stands up, and no sitting time may go to the wrong person.

**Plan (30 November 2026).** An adult adds profiles on the preview page, each with a name and a role: parent, grandparent or child. There is no PIN. As before, the page is reachable only from this laptop.

Assignments attach to a *track segment*: one track ID's continuous, uncrowded time within one tracker run. A segment ends when any of these happens:
- the track is missing for more than 0.5 seconds;
- its box and another person box, tracked or not, overlap by half or more of the smaller box, because the tracker can swap IDs between overlapping boxes (revised below);
- coverage ends, through a camera gap, a disconnect, a new browser session or a server restart.

If the track continues afterwards, it starts a new, unassigned segment. An assignment names one segment, so it never carries over to another track ID, past a crossing or across a restart.

The preview lists each tracked person by ID with a profile picker. Unassigned segments also go to a "needs review" list showing their times and sitting seconds, and an adult can assign them later. No footage is kept, so that later choice relies on memory. Correcting an assignment means changing or clearing it.

A person's sitting time is where the Stage 2 sitting intervals overlap segments assigned to that person. Crowded moments and unassigned segments count toward nobody. The Stage 2 interval recorder stays as it is. The saved-video pipeline runs the same segment rule and reports `track_segments`.

**Clips.** Development uses public footage and frames saved in Stage 2:
- Pexels 4008311. One woman walks in front of the other, who is seated, from 6.8 to 7.5 seconds. She leaves at 7.5 seconds and comes back as a new track at 9.8 seconds.
- The 160 GMDCSA24 clips, one person each, to count segments split for no reason.
- Public clips still to be chosen of:
  - two people crossing paths;
  - one person leaving as another enters the same way;
  - two seated people with their knees in view, one of whom gets up and walks past the other.

For each clip, we write down where each person is at regular moments before any model runs.

The final check uses household clips from the installed camera, kept back until the rules are fixed. They show the same three scenes, plus a server restart and a correction made live.

**Proposed pass.**
- No segment holds more than one person on any reserved clip, so whatever an adult assigns, no time can go to the wrong profile.
- During a visit with no crossing and no exit, one assignment covers at least 90 percent of the person's tracked time (lowered to about 60 percent on 1 December 2026, below). On the saved GMDCSA24 frames of everyday activity, a 0.5-second gap allowance with the overlap rule covers 92 percent; allowing no gap covers 84 percent.
- After a restart, earlier assignments and totals are unchanged, and new tracks start unassigned.
- A correction moves exactly that segment's sitting time to the other person's history, or to nobody.
- In the carried-over two-person check, both timers start and stop within one second.

A known risk: two people inside one box, as in `v10.mp4`, form one track and one segment. Boxes alone cannot split them, so the one-person-per-segment check measures how often this happens.

**First development check (30 November 2026).** The rule is implemented in `household.py` and used by both the preview and the saved-video pipeline. The six Mixkit clips each ran once through the pipeline. In every clip, replaying the rule on the saved boxes reproduced the pipeline's own segments exactly. The Pexels clip and GMDCSA24 reuse the boxes saved in Stage 2. `python checks/stage03_profiles/attribution_check.py --check` reproduces the results without models.

No segment held two people. That covers 82.2 seconds in which the labels say whose each box is, including both sides of every labelled crossing.

How much of each person's tracked time one assignment covers:

| Clip | Scene | Coverage |
|---|---|---|
| GMDCSA24, 81 everyday clips | One person | 95.2% (687.2 of 721.8 s) |
| GMDCSA24, 79 fall clips | One person; duplicate boxes during falls | 84.5% |
| Mixkit 42982 | Man walks in and sits beside a seated woman | 100% for both |
| Mixkit 8727 | Girl and woman side by side, no crossing | Girl 100%. Woman 72%: one untracked box over her at 15.25 s |
| Mixkit 5798 | Carer standing just behind a seated woman | 50% each: boxes overlap by half or more from 0.8 to 4.7 s |
| Mixkit 24441 | Six people on a sofa, a child on the floor in front | 39 segments, 36 ended by crowding; overlaps of 0.50–0.71 between people who never moved seat |
| Mixkit 8722 | Girl crosses in front of the woman | 84% |
| Pexels 4008311 | One woman passes in front of the other, leaves and returns | 70% (A) and 69% (B) |
| Mixkit 42262 | Dancers who swap sides and hug | 15% |

The crossing clips split as intended. The cost lands on people who stay close without moving past each other. In all five labelled crossings, the boxes overlapped by 0.98–1.00 of the smaller box. Seated neighbours on the sofa stayed between 0.50 and 0.71.

**Crowding rule revised (30 November 2026).** Because the saved boxes let other rules be scored without models, alternatives were tried on the same clips.

Tracing the hug in Mixkit 42262 showed a real ID swap:
- At 6.42 s the orange shirt's track vanished behind the black top.
- At 6.76 s it came back on the black top.
- The rule above had ended both segments at 6.30 s, so nothing was misassigned.

To score the time inside the hug and inside the cleaning clip's crossing, two order intervals were added to `labels.json` after the first run, from the same contact sheets: 6.8–9.0 s in Mixkit 42262 and 8.8–10.4 s in Mixkit 8722.

| Rule | Segments holding two people | Hug swap carried into a segment | Carer clip | Sofa | GMDCSA24 everyday |
|---|---|---|---|---|---|
| Overlap of 0.5 of the smaller box (first rule) | 0 | No | 50% | 22% | 95.2% |
| 0.8 of the smaller box | 0 | Yes, 2 segments | 100% | 83% | 95.4% |
| 0.9 of the smaller box | 2 | Not checked | 100% | 83% | 96.5% |
| 0.5, only while a box moved more than 0.2 of its height in 0.5 s | 0 | Not checked | 100% | 70% | 95.2% |
| Adopted: half of the union, or someone appears or vanishes beside it | 0 | No | 100% | 81% | 94.7% |

A higher limit alone is unsafe. At 0.8, two segments stayed open through the swap, and at 0.9 the labels caught two segments holding both dancers. Gating on movement fails because people seated together move their arms.

The adopted rule follows from how the tracker works and how the swap happened. ByteTrack matches boxes by intersection over union, so two boxes count as crowded once they overlap by half of their union. Measuring against the smaller box had treated a carer behind a chair, or a child in front of an adult, like a crossing. The swap went through an occlusion, so a segment also ends when, beside it (a quarter of the smaller box or more):
- an untracked box sits;
- a track appears that was absent from the previous observation;
- a track from the previous observation vanishes, in which case the vanished track ends at once rather than getting the half-second allowance.

Results with the adopted rule, after rerunning the six clips through the pipeline. Replaying the rule again reproduced the pipeline's segments in every clip. No segment held two people across 85.7 labelled seconds.

| Clip | One assignment covers |
|---|---|
| GMDCSA24, 81 everyday clips | 94.7% (683.9 of 721.8 s) |
| GMDCSA24, 79 fall clips | 84.0% |
| Mixkit 42982, man arrives beside a seated woman | 100% for both |
| Mixkit 5798, carer behind a seated woman | 100% for both |
| Mixkit 24441, sofa group | 80.6% per track (seven tracks over 5 s). Per person after labelling, below |
| Mixkit 8727, girl and woman side by side | Girl 100%, woman 72% (unchanged: an untracked box over her at 15.25 s) |
| Mixkit 8722, girl crosses in front of the woman | Girl 69%, woman 87% |
| Pexels 4008311 | 70% and 69% |
| Mixkit 42262, dancers | 33% each |

**Sofa labelled (30 November 2026).** The sofa clip was labelled after it had run, from full frames and 0.2-second sheets, without looking at the pipeline's boxes. Seven people keep one left-to-right order from 0 to 12.8 s; after that the camera pans while they cheer, and the clip is not labelled. Seven boxes were present for 10.48 of those seconds. No segment held two people, which brings the check to 96.2 labelled seconds across the seven clips.

Coverage on the sofa splits into two groups:
- The four men away from the girl kept one segment each, covering 100%.
- The girl and the two people behind her, the polo shirt and the boy, were split five times each, so one assignment covers about 40%.

Every split came from the girl's detection dropping out. She disappeared for one frame at 6.56, 7.52 and 8.48 s, and from 4.24 to 5.88 s. Each time, the rule read a person vanishing beside her two neighbours and ended all three segments.

That is the condition that caught the dancers' swap, but there the person was hidden for 0.34 s, not one frame.

**Dropout allowance (30 November 2026).** A track that vanishes beside others now ends their segments only if it stays gone for more than 0.1 s. Whether it comes back is known only later, so the decision waits:
- While it is undecided, the neighbours carry on their segments but cannot start new ones.
- If it is back within 0.1 s, nothing ends.
- If not, its segment and theirs end back-dated to when it vanished, so the wait credits no time to anyone.

With no allowance the code reproduces the earlier results exactly. Allowances from 0.05 to 0.3 s were scored on the saved boxes. All of them kept zero segments holding two people, and all still caught the dancers' swap. Coverage barely moved above 0.05 s, so 0.1 s was chosen, well below the 0.34 s of the swap.

After rerunning the six clips, replaying the rule again reproduced the pipeline's segments. Still no segment held two people across 96.2 labelled seconds.

| Clip | No allowance | 0.1 s allowance |
|---|---|---|
| Sofa, all seven people | 74% | 81.5% |
| Sofa, the girl and the two behind her | 41% | 57% |
| Mixkit 42262, dancers | 33% | 49% |
| GMDCSA24 everyday / falls | 94.7% / 84.0% | 94.7% / 83.9% |
| Other clips | unchanged | unchanged |

The front row stops at 57% because the girl was also gone for 1.6 s and came back under a new ID, which correctly starts fresh segments.

The allowance only helps at full frame rate. The live preview processes 4 to 5 frames per second, so one missed frame there already lasts longer than 0.1 s, and live behaviour is unchanged. Extending it to live would need about 0.2 to 0.3 s, close to the swap's 0.34 s. Decide that on footage from the installed camera at its real processing rate.

Still open:
- The swap evidence is one swap in five crossings.
- Two people inside one box are still undetected.
- The sofa's front row (57%) and the side-by-side woman (72%) fall short of the proposed 90 percent.
- The live preview's processing rate, and whether the dropout allowance should cover it.

The preview page was checked in headless Chromium against a seeded history file: a review item was assigned, a duplicate name was refused next to the form, a Malayalam name was accepted, and the page did not scroll sideways at 390 pixels wide. No camera was attached, so the "people in view" list was not exercised in the browser. The automated tests cover it.

**Second body in one box, tried and removed (1 December 2026).** We tried ending a segment while its box holds a second body. The pose model already runs on every frame with people. A body counted when its skeleton:
- is usable and matched to no person box of its own;
- lies at least a quarter inside the box;
- is at least a third as tall as the box;
- is not a second outline of a skeleton already counted there. Two skeletons are one body when at least half the joints both show confidently, and at least three, lie within a tenth of the larger skeleton's longer side of each other.

The preview and the saved-video pipeline both applied it, in commit `9606dda`. Smaller skeletons, often found on objects, did not count.

The seven labelled clips were rerun. Their boxes and track IDs matched the previous run exactly, and replaying the rule reproduced the pipeline's segments in every clip. Still no segment held two people across 96.2 labelled seconds.

| Clip | Frames with a second body | What they were | Effect |
|---|---|---|---|
| Mixkit 42262, dancers | 6 | At 1.29, 1.54–1.63, 11.05 and 11.18 s the detector drew one box around both dancers | Orange's coverage 49% → 34% |
| Mixkit 24441, sofa | 25 | 4.28–4.52 s, during the girl's dropout; the rest after 12.8 s, in the unlabelled pan | Labelled coverage unchanged; 19 → 37 segments |
| Mixkit 8722, girl crosses in front | 2 | 11.0 and 11.13 s, in the only box left after one track vanished beside it (not inspected) | A one-frame segment did not open (10 → 9) |
| The other four clips | 0 | | Unchanged |

The rule caught two people in one box only in the frames where the pose model outlined both:
- **Dancers.** From 1.08 to 1.67 s the detector drew one box around both dancers in 12 frames, and the second skeleton appeared in four of them. Between flags the box opened two 0.08-second segments holding both people, 0.17 s in all, down from 0.25 s without the rule. The purity check cannot see this, because it scores only frames with one box per labelled person.
- **`v10.mp4`, two people under a duvet.** The detector covers both with one box in 430 of 514 frames. In 22 frames sampled from that merged box, the pose model outlined at most one body. The rule flagged 1 of the 430 frames, so this case stays undetected.

GMDCSA24 was rerun one clip at a time. Its boxes and track IDs matched the Stage 2 frames exactly in all 160 clips. At another torch thread count they do not, by 0.1 pixel. Each of those clips shows one person, so all 176 frames flagged there, in 33 clips, are false alarms. In a sample of six, the extra skeleton lay on:
- clothes on a rail, a door or a curtain;
- part of the person a second time, such as the head or upper body;
- one half of a person lying down after a fall, which was split into two half-skeletons.

| GMDCSA24 | Before | With the rule |
|---|---|---|
| 81 everyday clips | 94.7% | 90.4% (652.3 of 721.8 s) |
| 79 fall clips | 83.9% | 77.6% |

Pose confidence does not separate real catches from false ones. The false alarms ranged from 0.25 to 0.75, and the dancers' six real catches from 0.27 to 0.75. With a minimum of 0.5, everyday coverage would return to 92.6%, but only three of the dancers' catches would remain, and the merged box would again hold 0.21 s of segments. At 0.4 it would be 92.1%, with the same 0.21 s.

The rule removed 0.08 s of two-person segments on one clip, missed the duvet case, and cost 4.3 points of everyday coverage. It was removed in the next commit, which restores the code, tests and check data of `bf6637b`. Its measurements can be rerun from `9606dda`.

Still open:
- The swap evidence is one swap in five crossings.
- Two people inside one box are still undetected. The pose model finds the second body only intermittently, and not at all under the duvet in `v10.mp4`. The purity check does not score frames with fewer boxes than labelled people, so it cannot see this case.
- The live preview's processing rate, and whether the dropout allowance should cover it.

**Coverage target lowered (1 December 2026).** The household accepts one assignment covering about 60 percent or more of a person's tracked time during a visit with no crossing and no exit, instead of 90 percent. Coverage sets how much time needs review, not whether time goes to the wrong person. Time outside the assigned segment stays unassigned and counts toward nobody unless an adult assigns it from the review list. The rule that no segment may hold two people is unchanged.

Visits with no crossing and no exit, so far:

| Clip | One assignment covers |
|---|---|
| GMDCSA24, 81 everyday clips | 94.7% |
| GMDCSA24, 79 fall clips | 83.9% |
| Mixkit 42982, man arrives beside a seated woman | 100% for both |
| Mixkit 5798, carer behind a seated woman | 100% for both |
| Mixkit 8727, girl and woman side by side | Girl 100%, woman 72% |
| Mixkit 24441, sofa | Four men 100%; the girl and the two behind her 57–58%, close enough to 60 percent |

The dancers (49%), Mixkit 8722 (69% and 87%) and Pexels 4008311 (70% and 69%) all cross or leave, so the target does not apply to them.

**Live rehearsal (2 December 2026).** Until now the real models had run only through the saved-video pipeline. `checks/stage03_profiles/live_rehearsal.py` sends two public clips to the preview server the way the browser sends a webcam, with a temporary history file. It assigns each person a profile, restarts the server partway through, assigns again, and then corrects one segment. `live_rehearsal_results.json` records one run. It rehearses the final check and does not replace it.

| Step | Pexels 4008311, two women | `vv1`, one man seated until 11.5 s |
|---|---|---|
| Assigned about 2 s in | Both, one segment each | One segment |
| Leaving and returning | She left at 7.7 s and her segment ended. She returned at 10.1 s in a new, unassigned segment | Not in the clip |
| Sitting counted | None, as in Stage 2: the frame cuts through their laps | 11.97 s, in the assigned segment |
| Restart | Earlier assignments unchanged. Both people came back in new, unassigned segments | The 11.97 s and its assignment unchanged. A new, unassigned segment |
| Correction | No sitting time to move | Moving the segment gave the other profile exactly 11.97 s and the first 0. Clearing it gave both 0. No other segment changed |

In the Pexels clip the seated woman kept one segment while the other got up and left. Preview frames kept from an earlier run of the same rehearsal showed her ID staying on her.

The preview processed 4.7 to 7.5 frames per second on this laptop across two runs of each clip, slower while other work was running. The time between processed frames had a median of 0.13 to 0.20 s and a 95th percentile of 0.15 to 0.31 s. One missed frame therefore hides a person for about 0.3 to 0.4 s, as long as the 0.34 s of the dancers' swap. On these numbers the 0.1-second dropout allowance cannot be widened to cover the live preview without also covering a swap. The decision still waits for the installed camera's own rate.

One fault outside Stage 3 showed up. The first frame after a server start can take more than 3 seconds while the models warm up, longer than the gap that ends coverage. Room history then shows "Camera unavailable" straight after the first "Person present", and each person in that frame leaves a segment with no time in it. No time is lost or misassigned, and the page hides segments without sitting time. Running the models once before the server reports ready would remove it.

Before this entry all 65 automated tests passed, and `checks/stage02_sitting/score.py --check` and `checks/stage03_profiles/attribution_check.py --check` reproduced their saved results. JEV, run on the branch's code and tests without the labels and results, rated the risk high, with a 0.82 probability that the change is security-sensitive and 0.54 that it needs more tests. Checked against the code:
- The new endpoints write household names, so the change is security-sensitive.
- The server listens on this laptop only and refuses any other `Host`.
- Every POST must carry the page's own `Origin` and a JSON content type, and at most 4,096 bytes.
- IDs must be whole numbers, and every SQL value is passed as a parameter.
- The page writes names as text, never as HTML.
- `test_profile_and_assignment_endpoints` covers each refusal.

No change was needed.

Still open:
- The final check on household clips from the installed camera: two people crossing paths, one leaving as another enters, and two seated people with their knees in view, one of whom gets up and walks past the other. Then a restart and a correction made live.
- The swap evidence is one swap in five crossings.
- Two people inside one box are still undetected.
- The installed camera's processing rate.

**Public dataset check (2 December 2026).** Replayed three new clips from the EC Funded CAVIAR project/IST 2001 37540 through the preview's real detector, pose model, tracker and segment recorder on this laptop. After a warm-up frame, each clip ran in a new camera session against a temporary database. The replay fed 640 × 480 JPEGs directly to `CameraPreview.annotate`, taking the current frame on the clip clock whenever the previous frame finished. The original MPEGs, XML labels and per-frame results are in `videos/caviar/`. [Dataset and annotations](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/)

| Clip | Frames processed | Labeled person observations | Unambiguously matched to a tracked box with a segment | Sitting seconds recorded in segments |
|---|---:|---:|---:|---:|
| EnterExitCrossingPaths1front | 64 | 85 | 41 (48%) | 0 |
| EnterExitCrossingPaths2cor | 92 | 144 | 130 (90%) | 0 |
| Rest_InChair | 203 | 257 | 9 (4%) | 0 |

Each labeled person in a sampled, annotated frame counts once. A match requires at least 0.50 box intersection over union and exactly one candidate in both directions. Across the two doorway clips, the ten segments with matches each matched only one labeled person. In the front view, the entering and exiting people had distinct segments on four sampled frames while both actions were labeled. Unmatched people and ambiguous overlaps limit what this establishes about swaps.

In the overhead chair clip, person 1 rested at the chair for 297 annotated inactive frames (11.88 seconds). The replay sampled 64 frames during that interval and never uniquely matched the person to a tracked box. It credited zero sitting seconds. This footage exposes a missed seated person. The three clips did not exercise two seated people with visible knees and one walking past the other, or a correction with positive sitting time.

**Sitting with knees drawn up (2 December 2026).** An upright seated person can have both knees above the hips and both feet resting at hip height. The estimator used to return unclear for that pose. It now recognizes it when it sees both bent legs, including both ankles. Counting one raised knee alone in a trial introduced 2.08 seconds of false sitting after a fall on GMDCSA24. The stricter rule introduced none.

| Labeled footage | Sitting seconds before | Sitting seconds after | Labeled seated seconds |
|---|---:|---:|---:|
| GMDCSA24, 160 home recordings | 247.06 | 248.29 | 318.68 |
| GMDCSA24 subject 3, ADL 09 (included above) | 1.49 | 2.66 | 3.52 |
| Mixkit 16156, sitting on the riverbank | 0 | 16.56 | 16.94 |

The comparisons use the saved model poses and the existing Stage 2 scorers. A fresh end-to-end model run on ADL 09 reproduced 2.656 seconds and the recorded intervals. GMDCSA24 still recorded zero sitting during the labeled upright, lying and post-fall periods. MCFD's aggregate seated time and false sitting were unchanged. In the CAVIAR overhead chair scene, inspecting the full frame and an enlarged crop on six frames during the seated period yielded no sitting pose. Counting this case remains open. [GMDCSA24 dataset](https://doi.org/10.5281/zenodo.12921216)

**Search for a public two-person sitting clip (2 December 2026).** The carried-over check needs a fixed camera near seated height, both people seated with knees and ankles in view, then one standing and walking past the other. The aim was to label it before any model ran and score it with YOLO26s and YOLO11n-pose unchanged. No public clip fits, so the check was not run.
- Mixkit: 49 clips of two or more people seated, chosen by title from the couch, living-room, sitting, family, elderly and related pages.
- Pexels: 441 clips chosen by title from a public index of 400,000 Pexels titles (`jovianzm/Pexels-400k`), of which about 340 had a small version to download.
- Each clip was screened with the pose model on every fourth frame for two people labelled sitting at once and, later, one sitting beside one standing. Five Mixkit and 27 Pexels clips passed. By eye, none shows a person standing up from beside another: everyone stays seated, a third person stands throughout, someone sits down rather than up, or the camera moves.

The check therefore still needs a household recording, as the Stage 3 final check already does. Until then the only two-person result is Stage 2's Pexels 4008311, where detection and tracking held through the crossing and posture failed because the frame cut through the laps.
