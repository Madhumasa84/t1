# Stage 13.3 release readiness: supervised, opt-in action learning

Date: 2026-12-16. Branch: `feature/adaptive-action-learning`, uncommitted. Round 2 and round 3 are uncommitted on the
same branch, and their history is kept: `round3_report.md`, `round3_results.json` and the round-3 protocols are
unchanged.

Rules and choices were written down before results, in [stage13_3_protocol.md](stage13_3_protocol.md). Its dated
notes record each later decision and the outcome it was judged by.

**Verdict: not ready to merge.** No household session has been run. The merge conditions ask for household
validation and household crossing, unassigned-person, wrong-label, restart, deletion and low-FPS tests to pass.
Automated equivalents pass (below), but the household runs need real people in front of the installed camera.
[household_protocol.md](household_protocol.md) says how to run them.

## What changed

Not changed: ST-GCN++, its NTU60 checkpoint, the recognition rule (knn3 mean cosine distance), the 0.138 threshold,
the 0.7 gate, movement segmentation, the three outcomes, and the SQLite schema.

| Change | Where | Why |
|---|---|---|
| Gaps are bridged by the camera's own frame spacing: 2.5 median intervals, at least 0.6 s, at most 1.25 s. Nothing changes above 4.2 fps. | `motion.fill_gap`, used by `read_steps` and `stgcn.prepare` (live and demonstrations alike) | A fixed 0.6 s refused 37–48% of valid recordings at 2 fps |
| Demonstrations are judged from Record to Stop | `motion.quality` | A person who left before Stop was accepted 41–82% of the time |
| At least 4 frames with a pose are required | `motion.quality` | Valid at 2 fps; a guess at what counts as too few observations |
| A refusal at a low rate says how fast the camera ran | `Quality.problems` | |
| The movement is found with the 2 s before Record, and what is taught is cut to it | `motion.recorded_movement`, `motion.trimmed`, `stop_action_recording` | Removes reaction time; see Task 2 |
| The page shows the processing rate while recording (warning below 4), each recording's quality, each demonstration's visibility, how many people taught each action, and a not-a-safety-system note | `camera.html`, `camera_server.py` | Guided teaching |
| Encoder versions: `motion-features/2`, `motion-dtw/2`, `stgcnpp-ntu60-2d/3+86e1e77a` | `actions.py`, `stgcn.py` | Low-rate embeddings changed. Stored prototypes are recomputed from the stored sequences on first load; no migration is needed. |
| Household validation tool and protocol | `household_eval.py`, `household_protocol.md` | Task 3 |

## Verified (automated, reproducible here)

- **Tests.** `pytest`: 293 passed, the 283 existing tests and 10 new ones. Three existing tests were changed only to
  expect the new encoder version strings.
- **Stage checks.** All of them pass:
  - stage 02's gmdcsa24, mcfd, run_versions, score, and timer_check for the four label sets;
  - stages 03 and 05–11 with `--check`;
  - stage 12's summary_check;
  - `action_eval.py --check`.
  - Compared with the backup taken before this round, `results.json` differs in its three encoder labels and in 13
    values, all at the jittered ~4 fps rate. Below 4.2 fps the bridge fills gaps up to 0.625 s instead of 0.6 s.
  - Every number at the clips' own frame rate is unchanged.
  - ST-GCN++, held-out person at ~4 fps:
    - known actions recognized: unchanged;
    - other movements accepted: 1 of 14 → 2 of 14;
    - unknown AUROC: 0.814 → 0.771;
    - stream with movements: unchanged in found, intervals and wrong intervals;
    - fixed windows (not what the product uses): F1 0.528 → 0.520, wrong a minute 1.57 → 1.80.
  - These are recorded in `results.json` and the stage README as measured costs. `--check` passes against them.
- **Low FPS, on cached real poses** (`low_fps.py`, `low_fps_results.json`):
  - Valid recordings refused at 2 fps without stalls: 37–39% → 33–38%.
  - At 3 fps with 10% stalls: 42–51% → 32–39%.
  - Every insufficient kind is refused at least 95% of the time at every rate. The worst kind before was 18%.
  - Recognition guard, within-G streams with 10% stalls, the round-3 check → product:

    | Rate | Sit-downs and stand-ups found | Wrong intervals a minute |
    |---|---|---|
    | 2 fps | 6/37 → 15/37 | 0.94 → 1.11 |
    | 3 fps | 12/37 → 19/37 | 1.71 → 1.66 |
    | 4 fps | 16/37 → 16/37 | 1.57 → 1.41 |
    | 5 fps | 19/37 → 19/37 | 2.55 → 2.70 |

    The pre-registered adoption rule was met.
- **Low FPS, real detection, tracking and pose** (`--live-path`):
  - The live_teach teaching events at 2–5 fps: 13 recordings.
  - Refused at 2 fps: 5 → 2.
  - Refused at 3 fps with stalls: 8 → 4.
  - Unchanged at 4–5 fps.
- **Trimming** (`enrollment.py --part trim`):
  - With 2 s of reaction time, 15/37 found trimmed, against 8/37 untrimmed.
  - Wrong intervals a minute: 1.89 against 3.53.
  - With 1 s: 19/37 either way, with F1 0.63 against 0.57.
- **Behaviour covered by tests:**

  | Behaviour | Tests |
  |---|---|
  | Off by default | `test_off_by_default_and_turned_on_from_the_page`, `test_settings_default_off_and_validated` |
  | Unassigned person teaches only with approval | `test_unassigned_person_teaches_only_with_approval`, `test_unassigned_demonstration_needs_approval` |
  | Wrong label is flagged | `test_mislabelled_demonstration_is_flagged` |
  | Relabel and delete | `test_relabel_and_delete_demonstrations_and_actions`, `test_teach_recognize_correct_and_forget` |
  | Restart: same readings from stored prototypes | `test_stored_prototypes_give_the_same_readings_after_reopening` |
  | Crossing never joins two people | `test_intervals_never_join_two_people_after_a_crossing`; recordings across a segment change are refused |
  | Leaving before Stop is refused | `test_a_person_who_leaves_before_stop_is_refused` |
  | Low-rate recording accepted | `test_low_frame_rate_recording_is_accepted_and_its_quality_shown` |
  | Insufficient low-rate recordings refused | `test_insufficient_low_rate_recordings_are_still_refused` |
  | Other stages unaffected | `test_action_learning_changes_nothing_the_other_stages_record` |

## Household-tested

**Nothing.** No session has been run with the installed camera and household members, so there are no household
precision, recall, false-acceptance, attribution, CPU or memory figures. None are implied anywhere in this round.

`household_eval.py new|run|score|compare` records every Task 3 measure. Its scorer is tested on a synthetic log
(`tests/test_household_eval.py`). The tool itself has not been run against a live camera.

## Benchmark-only (public datasets, not a household)

Everything in `results.json`, `round3_report.md`, `low_fps_results.json` and `enrollment_results.json` comes from
GMDCSA24 and CAUCAFall clips filmed for fall detection, with three development people choosing the settings.
- Round 3's held-out figures still stand. For people never seen, about half the actions are found and about half
  the recognized intervals are right.
- The threshold accepts a third of unfamiliar movement in another home.
- Diversity (`enrollment.py --part diversity`): at 4 demonstrations per action, the ways of choosing them gave
  overlapping results over 5 draws.
  - One person's repeats: 17.4/37 found, 2.03 wrong a minute.
  - Different people: 14.4/37 found, 1.47 wrong a minute.
  - Going from 2 to 4 per action mattered more than how they were chosen.
  - Not shown: that diverse demonstrations beat repeated ones.

## Known limitations

- **At 2–3 fps an accepted recording is a coarse copy.** Only 42–49% of accepted 2–3 fps recordings land within half
  the threshold of their own full-rate embedding, against 68% at 4–5 fps. Bridging accepts more of them; it cannot
  add the frames that were never taken.
- **Rejecting unfamiliar movement is slightly worse at about 4 fps.** On the held-out person, 2 of 14 other movements
  were accepted instead of 1, and AUROC fell from 0.814 to 0.771. Too few movements to call it more than a sign; a
  household session at the real live rate should watch unknown false acceptance.
- **4 fps with stalls is not helped.** The bridge there is 0.625 s, so a stall followed by a frame without a pose
  (0.7–0.8 s) is still refused. On the real pipeline that refused 6 of 13 recordings at 4 fps with stalls.
- **A lying person is often not detected.** 5 of 97 valid CAUCAFall recordings are now refused at full rate, because
  the person was not seen for 0.6–1.95 s before Stop. Teaching "fall" or "lie down" will be refused more often.
- **Start and end are not judged.** Whether Record or Stop cut a movement short cannot be told on these clips: 34 of 54
  whole recordings ended within 0.3 s of Stop. No completeness warning is shown; the page shows where the movement was
  found.
- **Falls.** Recognition is not a safety system. Falls are found in only a minority of held-out cases, and the page
  says so.
- **Style is not identity.** Recognition never names a person; attribution comes from face or profile assignment,
  as before.
- Skeleton only: object-defined actions look alike, and movement toward the camera foreshortens.

## Outstanding defects and open items

1. **Household validation not run.** This blocks merge. At least two sessions on different days, per
   `household_protocol.md`.
2. **Household crossing, unassigned-person, wrong-label, restart, deletion and low-FPS steps not run.** These also
   block merge. They are steps of the same household plan.
3. `MIN_POSES = 4` was chosen on simulated low-rate camera sampling of cached poses. A household session should
   confirm it does not refuse good recordings.
4. The ST-GCN++ prototypes stored by a household before this change are recomputed on first load. This was tested on
   the stored-format path, not on a real household database.

## Reproduce

```bash
.venv/bin/python -m pytest -q
.venv/bin/python checks/stage13_actions/low_fps.py --sweep | --fidelity | --guard | --live-path
.venv/bin/python checks/stage13_actions/enrollment.py --part trim | diversity | completeness
.venv/bin/python checks/stage13_actions/action_eval.py --check
.venv/bin/python checks/stage13_actions/household_eval.py new NAME   # then run / score / compare; see household_protocol.md
```

Run one model job at a time on this machine. The `--guard`, `--live-path` and encoder jobs need the ST-GCN++
checkpoint; `--live-path` also needs the YOLO weights and the GMDCSA24 clips.
