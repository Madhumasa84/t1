# Household validation protocol (stages 13.3 and 13.4)

A repeatable way to test action learning in a real home, with the installed camera, real household members and
their own activities. It is run by a person (the operator) with the people being tested. **No household results
exist until it has been run**: nothing in this repository is a household result.

The tool is `household_eval.py`. It talks to the running camera server over the same API the page uses. The
operator presses Enter when each activity starts and ends; those key presses are the ground truth.

## Keeping data apart

Each session is kept in `~/home_tower_household_eval/NAME/`, with permissions 700. That folder is outside the
repository, and away from every public-benchmark result under `checks/`. A session holds:

- `plan.json`: the steps, in order.
- `session.json`: the session's name, date, members and the server's port and history file.
- `log.jsonl`: every step's times and the server's answers. Every 5 s it also samples:
  - the server's processing rate;
  - its memory;
  - the share of one CPU core it used;
  - the machine's load.

  At the end it holds the server's list of intervals.
- `results.json`: the scores.

It never holds pictures or poses, and nothing is recorded from the camera by the tool. The poses stay where the
product keeps them, in the history file, under its own deletion controls. Raw camera recordings are not made unless
the household explicitly agrees, and this protocol does not need any.

**Run each session on a copy of the household's history file** (the server's `--history`), because the last step
deletes every learned action. The deletion test makes and deletes only an action named `evaluation temporary`. The
last step, delete all, runs only if the operator types `delete all`.

## Before a session

1. Start the server and open the page. Turn the camera on, and turn on **Recognize taught actions**.
2. Add a profile for each member taking part, and assign each person in view to their profile.
3. Choose 2 to 4 actions the household actually does, such as sit down, stand up or wave. Do not use fall as a test
   action: falls are not staged in homes, and the feature makes no claim about them.
4. Create the session:

```
.venv/bin/python checks/stage13_actions/household_eval.py new 2026-12-20-living-room \
    --members Asha,Ravi --actions "sit down,stand up" --teach 5 --trials 3 --history PATH_OF_THE_HISTORY_COPY
```

5. Before the first real session, rehearse the tool on this machine. The rehearsal runs every step against the real
   server, using a public clip and a scripted operator, and takes about 3 minutes; its numbers are not household
   results:

```
.venv/bin/python checks/stage13_actions/household_rehearsal.py
```

## What a session does

| Step | What happens | What is measured |
|---|---|---|
| check | Learning is on; the encoder and library are noted | – |
| teach | Each action 5 times, the members taking turns, through Record and Stop. The operator sees the quality and decides whether to teach it | Demonstration refusal rate, the reasons, and the rate at recording |
| trials | Each member, for `--trials` rounds, performs: each taught action; each unfamiliar movement (stretch, pick up, turn, tie a shoe); a still period; and a taught action begun but stopped halfway | Action precision and recall; unknown-movement and stillness false acceptance; how near unfamiliar movement came (AUROC of the nearest-match scores); half-done movements accepted |
| crossing | Once a round, two members walk past each other, then one performs a taught action | Attribution after crossing |
| judge only | `--judge-only` activities, by default lying down on a sofa or bed, recorded 3 times and never taught | Whether enrollment refuses them, and why |
| visitor | Someone with no profile performs a taught action | Recognized but linked to nobody |
| wrong label | A recording of one action is taught under another action's name. The tool checks for a warning, moves the demonstration to the right action and deletes it | Warning shown; relabel works; library restored |
| unassigned teach | Teaching from an unassigned person without approval | Must be refused |
| restart | The operator restarts the server | Same actions, demonstrations and encoder after restart; stored intervals unchanged; recognition right after |
| deletion | `evaluation temporary` is taught twice. One demonstration is deleted, then the action | Each is gone, with the action's intervals |
| low fps | The server is restarted on one core (`taskset -c 0`), aiming at 2–3 fps. Five recordings are judged and never taught | Refusals at 2–3 fps, and their reasons |
| end | The server's intervals are saved into the log | – |
| delete all | Only if the operator types `delete all`: every learned action is deleted | The page and, with `--history`, every action table of the file are empty |

The wrong-label, unassigned and deletion tests ask for another recording after a refusal, up to 3 times, and log
the refusals. `systemd-run -p CPUQuota=...` is not used for the low-rate step: on this machine the CPU controller is
not delegated to user services, so the quota is silently ignored, as the rehearsal showed.

Run it with `household_eval.py run NAME`. If it is interrupted, the same command resumes at the first unfinished
step.

## Scoring and passing

Score a session with `household_eval.py score NAME`. Matching rules:
- A trial is **found** when a recognized interval of its action overlaps it within 1 s.
- A recognized interval is **right** when it overlaps a trial of its action.
- An unfamiliar trial is **falsely accepted** when any recognized interval overlaps it.

Merging is blocked until every one of these passes in at least two sessions, on different days:

| Test | Passes when |
|---|---|
| Household validation | At least 3 trials of each action from each member, and the results are reported, whatever they are |
| Crossing | Every recognized interval after crossing carries the performer's profile |
| Unassigned person | Teaching without approval is refused, and no visitor interval is linked to a member |
| Wrong label | A warning is shown, the demonstration can be moved to the right action, and the library ends as it began |
| Restart | The library and encoder are the same after restart, and so are the intervals stored before it |
| Deletion | The demonstration, the action and the action's intervals are all gone |
| Low fps | Every recording whose rate was measured was below 4 fps, at least one was, and none was refused for its frame count when it had at least 4 poses |
| Delete all | The page is empty afterwards, and so is every action table of the history file when `--history` was given |

Also report:
- the demonstration refusal rate, and the judge-only refusals;
- the processing rate (median and lowest);
- the server's CPU (share of one core, median and highest) and memory (median and highest);
- the unknown-movement AUROC, and how many unfamiliar movements came within 0.05 of acceptance (stage 13.3 lowered
  the benchmark's from 0.814 to 0.771);
- the share of half-done movements accepted;
- session-to-session consistency, from `household_eval.py compare NAME1 NAME2`.

## Honest reporting

- Report every session that is run, including failed and interrupted ones.
- Never tune a threshold on household sessions and then report the same sessions.
- A household is a handful of people. Its results describe that home, not homes in general.
