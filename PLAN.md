# Home Tower project plan

I’ve built a local camera preview that detects people and estimates sitting time. I’m now checking that each household member gets the right sitting time when two people share a room.

## What I’ve completed

| Stage | What I built and checked |
| --- | --- |
| 0 · Camera and video pipeline | I got the browser preview and saved-video processing running on CPU and tested both with the real models. |
| 1 · Room presence | I added occupied, empty and camera-unavailable states. I tested that one person leaving a shared room keeps it occupied and that a camera disconnect ends coverage. The household accepted the live preview. |
| 2 · Sitting time | I added per-track timers, recorded unclear posture separately and tested the timing against labeled recordings. The household accepted this stage for a camera near seated height with the lower legs visible. I carried the two-person timer check into Stage 3. |

In a later posture fix, I added support for sitting with both knees drawn up. Across 160 GMDCSA24 home recordings, the tracker counted 248.29 of 318.68 labeled seated seconds. It counted zero sitting time in the labeled upright, lying and post-fall periods. An overhead chair recording still produced zero sitting time during a real seated interval. [Evaluation history](docs/evaluation-history.md)

## Stage 3 · Household profiles (in progress)

I added profiles and manual assignments for short stretches of a track, called segments. I tested leaving and returning, restarting the preview and correcting an assignment. In one replay, moving a segment transferred its 11.97 seconds to the other profile. Clearing it removed the time from both totals.

I checked two public doorway clips against CAVIAR’s identity labels. Each segment I could match belonged to one labeled person. The corridor view yielded matches in a segment for 130 of 144 labeled person observations. The front view yielded 41 of 85. I still see people merge into a single detection in other footage.

### The remaining household check

In Pexels 4008311 the tracker followed both people through a crossing, but the frame cut through their laps. I screened nearly 400 public clips and couldn’t find the full movement with both people’s legs visible.

1. With the participants’ permission, record a fixed view near seat height showing both people from hips to feet. Both sit for about ten seconds, then one stands, walks past the other and leaves. Keep filming the seated person for another ten seconds. Keep the clip locally in `videos/stage3-household/`.
2. Before running the models, label each person’s seated interval and the stand-up time. Replay with YOLO26s and YOLO11n-pose and record the processing rate.
3. Check that the standing person’s timer stops within one second, that the seated person’s timer keeps counting, and that neither gets the other’s time. Report missed and unassigned seconds separately.
4. On the installed camera, also check one person entering as another leaves, a restart and a live correction. Record whether previous assignments survive and new segments start unassigned.

For a visit without a crossing or exit, the household accepted a target of about 60% of tracked time covered by one assignment. A segment containing two people still fails the attribution check.

## How I verify changes

I label expected events before running a model, keep separate footage for the final check, and compare the preview and recording paths. I record timing errors, missed events and wrong-person assignments. I run the earlier regression checks and use JEV to review code changes before merging. Setup and test commands are in the [README](README.md).

## Future work

**Optional follow-up branch** `feature/returning-member-recognition`. Take this up separately if the household needs hands-free identification. Test unfamiliar visitors, similar-looking relatives, poor lighting, and children with guardian approval. Require zero false family assignments on the agreed holdout clips and report how often recognition leaves someone unassigned.

## Stage 4 — Notice a new arrival

- [ ] `feature/person-arrivals`

Define a doorway in the camera view. Record a person entering through it. If the arrival has no household assignment, show it for review and let the household mark a visitor.

**Ready to merge when** a returning resident, a visitor, and two people entering together produce the expected arrivals. Walking past the doorway or picking up a fresh track ID after an occlusion must produce zero arrivals.

## Stage 5 — Estimate TV watch time

- [ ] `feature/tv-watch-time`

Count viewing time for each assigned person while the TV is on and the person remains oriented toward it. Mark intervals uncertain when the camera cannot establish the TV state or viewing direction.

**Ready to merge when** the TV being off, an empty room, and a person facing away all contribute zero watch time on labeled clips. Check two viewers watching together, then one leaving while the other stays. Compare each person’s total with the labels.

## Stage 6 — Estimate sleep and wake times

- [ ] `feature/sleep-wake`

For an assigned person in an agreed sleeping area, estimate sleep onset, wake time, overnight duration, and naps. Keep uncertainty visible when quiet wakefulness looks like sleep.

**Built, not yet merged.** Set the sleeping area with **Set bed** in the preview or `--bed` on replay. [How the bed is read and what was measured](checks/stage06_sleep/README.md). No household night has been checked against a sleep log yet, and darkness reads uncertain until a night-capable camera is chosen.

**Ready to merge when** estimates meet the agreed timing tolerance against a household sleep log. Include an empty bed, resting awake, a short trip out of bed, a nap, a night spanning midnight, and loss of camera coverage.

## Stage 7 — Record meal routines

- [ ] `feature/meal-routines`

Record when a person appears to eat, how long the meal lasts, and how often meals occur. Allow confirmation of an ambiguous event. Food type and portion size would need additional evidence.

**Ready to merge when** meal times and counts agree with the household meal log within the agreed tolerance. Include two diners, cooking, sitting at the table without eating, and a camera gap during a meal. For meals, sleep, and TV viewing, compare two people’s independent labels before setting timing tolerances.

**Built, not yet merged.** Set the table area with **Set table** in the preview or `--table` on replay, and confirm or reject meals in the preview. [How a meal is read and what was measured](checks/stage07_meals/README.md). Sitting at the table reads correctly, but hand-to-mouth gestures don't yet separate eating from other hand-to-face movements, so a long sitting without food can count as a meal. Looking for food or a cup near the hand doesn't help: the detector finds neither while people eat. No household meal log has been checked yet.

## Stage 8 — Track pet activity

- [ ] `feature/pet-activity`

Support the household’s pet species and record visible movement and rest. Keep human occupancy independent of pet activity. Attribute activity to an individual pet only when its assignment is reliable.

**Ready to merge when** the system handles a pet alone, two pets crossing, a person carrying a pet, and a pet leaving the view. Check the activity intervals, pet assignments, and human occupancy for each clip.

**Built, not yet merged.** Add pets in the preview; a pet's time goes to it automatically when it is the household's only pet of its species. [How a pet is read and what was measured](checks/stage08_pets/README.md). People's results are unchanged by pet detection, and resting, two pets and leaving the view read as intended. A pet moving in place (playing, chewing) now reads as moving: 71% of labeled moving on 13 held-out clips, against 30% from box travel alone. Carrying can be missed in close-ups or misread when someone kneels beside a pet. No household pet has been checked yet.

## Stage 9 — Record pet feeding times

- [ ] `feature/pet-feeding`

Mark the bowl area and look for sustained feeding behavior. Record the visit time and duration so the household can see when feeding usually happens.

**Ready to merge when** visit counts and times agree with hand labels. Include walking past the bowl, a person refilling it, drinking nearby, two pets sharing the area, and one pet returning for another visit.

**Built, not yet merged.** Set the bowl area with **Set bowl** in the preview or `--bowl` on replay. [How a visit is read and what was measured](checks/stage09_feeding/README.md). No false visits were read. 5 of 6 labeled visits were found on the clips the rule was worked out on, and 5 of 8 on 5 held-out bowl clips; three of the four misses are visits under 5 seconds when the clip ends. A pet lying at the bowl counts as a visit. No household feeding has been checked yet.

## Stage 10 — Estimate pet sleep time

- [ ] `feature/pet-sleep`

Record rest intervals and estimate sleep where the camera view supports it. End observed coverage when the pet disappears from view.

**Ready to merge when** labeled examples cover quiet wakefulness, sleep, changing position, leaving the bed, and disappearing behind furniture. Verify that time out of view adds zero observed sleep.

**Built, not yet merged.** Pet sleep is scored from each pet's assigned activity, with no area to set. [How pet sleep is read and what was measured](checks/stage10_pet_sleep/README.md). Time out of view and carried time never count as sleep. Only a motionless pet can be asleep: a pet lying awake with its head or breathing moving reads resting. On 13 held-out clips sleep reads still 60% of the time and lying awake 44% (92% and 95% before), so a pet lying awake without moving still reads as asleep. No household pet's sleep has been checked yet.

## Stage 11 — Flag activity for review

- [ ] `feature/unclassified-activity`

When visible activity continues and none of the enabled features can explain it, create one review item with the room, time, and reason. An unfamiliar activity and an unassigned person are separate observations.

**Ready to merge when** sustained unfamiliar activity creates one item per incident. Check ordinary movement, a lighting change, and camera movement for false alerts.

**Built, not yet merged.** Sustained movement that no person, pet or TV explains becomes one review item per incident, with the room name set in the preview. [How unexplained activity is read and what was measured](checks/stage11_review/README.md). No false alerts on 10 clips with ordinary movement, lights switched and a moving camera, and one item each for 3 of 3 stock clips of things moving with nobody there. A lamp switched once is not flagged, but lights that keep flashing are (2 of 3 clips). No household incident has been recorded yet.

## Stage 12 — Put the day together

- [ ] `feature/daily-summary`

Show sitting, TV viewing, sleep, and meal routines by household member, along with pet activity, feeding, and sleep. Show gaps in coverage alongside the totals so the household can tell how much of the day was observed.

**Ready to merge when** every total can be reconciled with the underlying events. Check a night crossing midnight, overlapping activities such as sitting while watching TV, a corrected profile, a restart, and replaying the same recording twice. A replay must leave the totals unchanged.

**Built, not yet merged.** The preview opens with a day summary: each member's sitting, TV, sleep and meals, each pet's activity, sleep and feeding, review items, and how much of the day the camera saw. [How a day is summed up and what was checked](checks/stage12_summary/README.md). Every total reconciled with its events in tests and on two recordings through the real server. No household day has been checked yet, and recordings can't be added to a day.

## Stage 13 — Learn actions from demonstrations

- [ ] `feature/adaptive-action-learning`

Let the household teach the camera a movement from a few recorded demonstrations and recognize it later, for whoever is assigned to the segment. Keep what was done (the action) apart from how a person does it (their style). Unfamiliar movement is a reading for review, never a new action by itself, and too little visible body is a separate reading from unfamiliar movement. Action learning stays off until the household turns it on, and it changes no other stage's readings.

**Ready to merge when** actions taught on the installed camera by household members are recognized in later sessions, for the people who taught them and for others, with few false recognitions of everyday movement. Check a crossing, an unassigned person, a wrong label, a restart and deleting everything. Measure the live frame rate with it on.

**Built, not yet merged.** Movement is buffered per segment from the existing pose joints and compared with each taught action's demonstrations, using ST-GCN++ embeddings when the checkpoint is present and motion features otherwise. [How actions are learned and read](docs/action-learning.md) · [What was measured](checks/stage13_actions/README.md). Measured only on public clips filmed for fall detection: GMDCSA24 (four people; settings chosen on three) and CAUCAFall (ten other people in another home, used once, as the test). A second round reads each movement as a whole instead of fixed windows and centres the person for the network. In a continuous stream it finds 42% to 63% of the actions of people it has not seen (first round: 16% to 38%), and half to two thirds of what it recognizes is right; but it accepts a third of those people's unfamiliar movement as a taught action, where the threshold chosen on the development people accepted 3% of theirs. Sit-downs and stand-ups taught through the live server from five demonstrations are still mostly missed (1 of 6 in one of two runs). A fine-tuning pipeline is prepared in `training/` and has not been run. Stage 13.3 makes teaching work at the live preview's low frame rates and cuts each recording to its movement ([release readiness](checks/stage13_actions/stage13_3_report.md)). It adds a [household validation protocol](checks/stage13_actions/household_protocol.md) and its tool, which stage 13.4 rehearsed against the real server ([household report](checks/stage13_actions/stage13_4_household_report.md)). No household action has been taught or checked yet: the two household sessions are the remaining merge condition.

