# Stage 13.4: household validation and release readiness

Date: 2026-12-16. Branch: `feature/adaptive-action-learning`, uncommitted. The history of rounds 2, 3 and 13.3 is
kept as it was: `round3_report.md`, `stage13_3_report.md`, `stage13_3_protocol.md` and their results.

## Status: household validation is blocked, and Stage 13 is not household-validated

**Neither household session has been run.** They need consenting household members performing in front of the
installed camera, on two different days, with an operator pressing the keys. This work was done from a terminal:
- no camera server was running;
- no camera or person was available to it.

So every session result below is "not run". Nothing from a public dataset is offered in its place.

What was done instead:
- the household tool was verified, extended, and rehearsed end to end against the real camera server;
- the known regressions were traced on the development data;
- privacy and attribution were checked in code and tests.

**Merge recommendation: do not merge.** Two household sessions on different days are required first, and every
merge test of `household_protocol.md` has to pass in both. Until then Stage 13 stays an opt-in, off-by-default
feature on this branch.

## Session-by-session results

| # | Test | Session 1 | Session 2 | Tool step that runs it |
|---|---|---|---|---|
| 1 | Teach sitting down and standing up | Not run (blocked) | Not run (blocked) | `teach` |
| 2 | Each action demonstrated several times | Not run | Not run | `teach`, 5 per action, members taking turns |
| 3 | Recognition after enrollment | Not run | Not run | `trial` |
| 4 | A different person's performance | Not run | Not run | `trial`, each member |
| 5 | Unfamiliar movements | Not run | Not run | `trial`, unfamiliar and half-done |
| 6 | People crossing | Not run | Not run | `trial` with crossing, once a round |
| 7 | An unassigned person | Not run | Not run | `trial` visitor, `unassigned teach` |
| 8 | An incorrectly labelled demonstration | Not run | Not run | `wrong label` |
| 9 | Restart and persistence | Not run | Not run | `restart` |
| 10 | Delete demonstrations, then all learned data | Not run | Not run | `deletion`, `forget all` |
| 11 | Low frame rate | Not run | Not run | `low fps` |
| 12 | Live camera frame rate | Not run | Not run | sampled every 5 s throughout |

None of these measures has a household value yet:
- recognition precision and recall;
- unknown-movement false acceptance;
- enrollment refusal rate;
- attribution errors;
- CPU, memory and frame rate.

`household_eval.py score` produces each of them per session, and `compare` sets two sessions side by side.

## Task 1: the household tool

`household_eval.py` was checked line by line against `household_protocol.md` and the server's API. It was then run
end to end by `household_rehearsal.py`. The rehearsal uses the real camera server, a public clip looped as the
camera, and a scripted operator. Its numbers are not household results, and none are quoted as such.

**What a session records** (`~/home_tower_household_eval/NAME/`, permissions 700, outside the repository):

| Required | Where |
|---|---|
| Session date and identifier | `session.json`: name, date, created; copied into `results.json` |
| Camera frame rate | samples every 5 s; each recording's own rate in its quality |
| Enrollment details | each `teach` entry: member, action, taught, declined, warned, and the server's answer |
| Demonstration quality | each recording's frames, rate, visibility, longest gap, movement found, kept seconds; refusal reasons |
| Recognition outcomes | the server's intervals at the end, matched to the operator's key presses |
| Unknown-action acceptance | false acceptance, plus how near unfamiliar movement came: AUROC of the nearest-match scores, and how many came within 0.05 of acceptance |
| Person attribution | per trial group (other trials, crossing, visitor): matched, wrong person, linked to nobody |
| Tracking crossings | a crossing trial each round |
| Application restarts | library, encoder and the stored intervals, before and after |
| Deletion outcomes | demonstration, action and its intervals; then every action table, read from the history file |
| CPU performance | the server's share of one core, its memory and the machine's load, every 5 s |

No camera recording, picture or pose is stored by the tool. The household's poses stay in its history file.

**Changed in the tool:**
- **Server process.** The sampler now finds the server by its port, and finds it again after a restart. Before,
  memory went unrecorded after the first restart, and another camera server on the machine could be measured
  instead.
- **CPU sampling** was added.
- **Session details.** `session.json` records the name, date and history file.
- **Crossings.** There is a crossing every round, instead of one per session.
- **Half-done movements.** A trial is added in which a taught action is begun but stopped halfway. Its acceptance
  is scored apart, and it is never counted as the action.
- **Judge-only recordings.** By default this is lying down on a sofa or bed, recorded 3 times and never taught.
  It shows whether enrollment refuses lying down.
- **Restart test.** It now also requires the intervals stored before the restart to be unchanged.
- **Delete all.** A last step, run only when the operator types `delete all`, deletes everything learned. It then
  checks the page and every action table of the history file.
- **Unfamiliar-movement scores.** These are kept so they can be scored. Product change: an unknown reading now
  keeps its nearest action's score, below 0.5, instead of 0. Thresholds and decisions are unchanged, and
  `action_eval.py --check` still matches.

**Bugs the rehearsal found, all fixed:**
1. **Low-FPS restart command.** The tool's instruction used `python -m home_tower.camera_server`, which fails
   because the package is not installed. It now runs `src/home_tower/camera_server.py`.
2. **CPUQuota ignored.** `systemd-run -p CPUQuota=60%` had no effect: the server stayed at 5.7–5.9 fps, because this
   machine delegates only the memory and pids controllers to user services. The low-FPS step now uses
   `taskset -c 0`, which gave 1.2–2.4 fps in the rehearsals, mostly 2.1–2.4.
3. **No second try.** One refused recording ended the wrong-label, unassigned or deletion test. Each now asks for
   another recording, up to 3 times, and logs the refusals.
4. **Low-FPS scoring.** The scorer failed the low-FPS test whenever a recording was refused before its rate was
   measured, such as a lost track. Such recordings are now left out, but at least one recording must be measured
   below 4 fps.

**Rehearsal outcome** (`household_rehearsal_results.json`, last of four runs; 29 of 29 steps ran each time):

| Test | What the rehearsal showed |
|---|---|
| Unassigned person | Teaching without approval was refused |
| Restart | Library, encoder and stored intervals unchanged |
| Wrong label | Moved to the right action, library restored. Whether a warning was due can't be told on a looped clip |
| Deletion | Completed in two runs. In the last, the track was lost in every attempt ("left view"), and it was reported as not completed |
| Delete all | Page and all six action tables empty |
| Low fps | 1.2–2.4 fps measured. In the last run, 4 of 5 recordings were lost to "left view" |
| Crossing | Not testable: one person on the clip |
| Pictures | Only the history file was left, and it held no JPEG or PNG signature |

## Task 3: the known regressions

The regressions were traced on the development data: `stage13_4_investigation.json`, with the scripts in
`stage13_4/`. These are public clips, not household results.

**Unknown-movement AUROC 0.814 → 0.771, other movements accepted 1/14 → 2/14** (ST-GCN++, held-out person, ~4 fps).
- **Cause.** One movement became readable. 13 of the 14 "other" movements have exactly the same distance with and
  without the bridge. The 14th (Subject 4, ADL clip 07) could not be read with the fixed 0.6 s gap: its sampled
  frames were 0.30 s apart. Unreadable counts as maximally unfamiliar.
- **With the bridge** it is read, and it reads as a sit-down at half the threshold distance. That is a clear
  acceptance, not a near miss.
- **Not the cause:** unfamiliar movement in general coming closer to the threshold.
- **What it means for homes:** a slow camera now reads some movements it used to ignore, and some of those will
  resemble taught actions.
- **Nothing was tuned to hide this.** The household tool now reports the same AUROC, and the count of unfamiliar
  movements near acceptance, per session.

**Fall and lying-down enrollment refusals.** Recordings run from 0.3 s before the label to 0.3 s after:

| Recording | Round-3 check | Product |
|---|---|---|
| CAUCAFall falls, full rate | 14/47 refused | 19/47 refused |
| GMDCSA24 falls, full rate | 4/77 | 5/77 |
| GMDCSA24 lie-downs, full rate | 1/13 | 2/13 |

- **Why refused:** the person on the floor is often not detected. The body is clearly visible under 70% of the
  time, or unseen for 0.7–1.5 s.
- **What the product adds:** the unseen time just before Stop, which the round-3 check did not look at.
- **At 2–3 fps** the product refuses fewer falls than the round-3 check, for example 23/47 against 31/47 for
  CAUCAFall at 2 fps.
- **Teaching "lie down" will often be refused.** The household tool records three judged-only lying-down recordings
  per session to measure it.

**Remaining low-FPS refusals.**
- **4 fps with stalls.** The product does not help here: the bridge is only 0.625 s. On GMDCSA24 it refuses 9/21
  sit-downs, against 13/21 for the round-3 check, and 17/62 walks against 11/62. 5 of the extra walk refusals are
  short walks seen in only 3 frames (`MIN_POSES` 4).
- **Track loss at 2 fps.** In the rehearsals, recordings at about 2 fps were often refused because the track was
  lost: 2, 1 and 4 of 5 in three runs. This is the tracker losing the person between frames, not the quality
  check. It is possibly made worse by the looped clip jumping, so it is a sign to watch in the household low-FPS
  step, not a measurement.

**Recognition of incomplete recordings.**
- On the development clips, a recording cut short by Record or Stop can't be told from a whole one, so no warning
  is shown (stage 13.3).
- Recognition of half-done movements had not been measured.
- The household sessions now include a half-done trial for each member in each round, scored as
  `partial_acceptance`.

## Task 4: privacy and attribution

| Check | Evidence | Result |
|---|---|---|
| Unassigned people never linked to a profile automatically | Action learning never assigns a segment: the server's only `assign` call is stage 3's face naming, an existing opt-in feature that uses saved faces. An interval's person is its segment's assignment. Teaching from an unassigned person needs explicit approval and links the demonstration to nobody (`test_unassigned_person_teaches_only_with_approval`, `test_unassigned_demonstration_needs_approval`; rehearsal) | Holds. If saved faces are in use, face naming can still link a visitor whose face matches; the household `visitor` trial measures this |
| Crossing tracks do not mix demonstrations | A recording whose segment changes is refused (`test_bad_recordings_are_refused`). Intervals never join two segments (`test_intervals_never_join_two_people_after_a_crossing`) | Holds in tests; needs the household crossing trial |
| Wrong labels can be corrected | `test_mislabelled_demonstration_is_flagged`, `test_relabel_and_delete_demonstrations_and_actions`; rehearsal relabel and library restore | Holds |
| Deletion removes the learned data | Deleting a demonstration removes it and its prototypes. Deleting an action removes its demonstrations, prototypes and recognized intervals. Delete all empties all six action tables (rehearsal; `test_retention_and_forget_all`). **New:** `PRAGMA secure_delete = ON` is now set explicitly, so deleted rows are overwritten in the file whatever SQLite build is used. This build already did so; `test_deleted_poses_are_not_left_in_the_history_file` checks the bytes are gone | Holds. Intervals recognized earlier are results, not learned data: they stay when one demonstration is deleted, and go with the action |
| Restart does not change stored results | **New:** `test_restart_with_a_new_encoder_version_leaves_stored_intervals_as_they_were`, which covers stage 13.3's version bump. The rehearsal's restart showed the stored intervals unchanged | Holds |
| Raw frames not persisted | No image is written by the pipeline. The PNG made per frame is the overlay, sent back to the page and never stored. Stored sequences are joint positions in fractions of the frame (`test_stored_sequences_hold_no_pixels`). After a full rehearsal only the history file existed, with no JPEG or PNG signature in it | Holds |

## Verified here

- `pytest`: 297 passed: the 293 of 13.3 plus the delete-bytes, restart-intervals and household-tool tests.
- Every stage check passes after this stage's changes: stage 02 (gmdcsa24, mcfd, run_versions, score, and timer_check for the four label sets), stages 03 and 05–11 with `--check`, stage 12's summary_check, and `action_eval.py --check`.
- The household tool was rehearsed four times against the real server. The last run is
  `household_rehearsal_results.json`.

## Unresolved issues

1. **Household validation not run: two sessions on different days. Blocks merge.**
2. **Household crossing, unassigned, wrong-label, restart, deletion and low-FPS tests not run. Block merge.**
3. At ~4 fps, a movement that used to be unreadable can now be accepted as a taught action: 1 of 14 on the
   benchmark. Watch the household unknown AUROC and false acceptance.
4. Falls and lying down are often refused for teaching: 19 of 47 CAUCAFall falls at full rate.
5. At 4 fps with stalls, more recordings are refused than at 2–3 fps. Short movements seen in 3 frames are refused
   by `MIN_POSES`.
6. Tracking may lose the person at about 2 fps, which refuses the recording: seen in rehearsals, not measured.
7. Recognition of half-done movements is unmeasured until the household sessions.
8. Face naming, when saved faces are used, is the one path that links a person to a profile automatically. It
   predates action learning, and its errors would show as attribution errors in the household results.

## Changed in this stage

| File | Change |
|---|---|
| `src/home_tower/presence.py` | `PRAGMA secure_delete = ON` |
| `src/home_tower/actions.py` | An unknown reading keeps its nearest action's score |
| `checks/stage13_actions/household_eval.py` | The Task 1 changes and fixes above |
| `checks/stage13_actions/household_protocol.md` | The new steps, the low-FPS method, running on a copy, and the rehearsal |
| `checks/stage13_actions/household_rehearsal.py` | New; results in `household_rehearsal_results.json` |
| `checks/stage13_actions/stage13_4/` | New: the investigation scripts and their results |
| `checks/stage13_actions/stage13_4_investigation.json` | New: the investigation's findings |
| `tests/test_action_store.py`, `tests/test_actions.py`, `tests/test_household_eval.py` | New and extended tests |

## Running the household sessions

On the machine with the installed camera, with the household's agreement:
1. Copy the history file.
2. Start the server on the copy.
3. Turn the camera on, add a profile per member, and assign each person.
4. Run `household_rehearsal.py` once.
5. Run `household_eval.py new … --actions "sit down,stand up" --history COPY`.
6. Run `household_eval.py run NAME`.
7. Run `household_eval.py score NAME`.

Repeat on another day. Then run `household_eval.py compare` on the two sessions, and fill in the session columns
above from the two `results.json` files.
