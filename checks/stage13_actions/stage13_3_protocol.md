# Stage 13.3 protocol: product reliability and supervised learning

Written on 2026-12-16 before the low-frame-rate sweep and the enrollment experiments ran. Dated notes are added at the
end, never edited in place. Development data only: GMDCSA24 subjects 1–4 ("G") and CAUCAFall subjects 1–10 ("C").
MCFD was used once in round 3 and is not used here. Household data, when recorded, is kept apart from these
(`household_eval.py`, its own results file outside the repository).

## Task 1: teaching recordings at a low frame rate (`low_fps.py`)

**Recordings.** Every labelled known action in G and C, recorded as the page records it: from 0.3 s before the
labelled start to 0.3 s after the end. **Valid** means the recording passes the round-3 check at the full cached rate.

**Camera.** Each recording is sampled as a camera processing 2, 3, 4 or 5 frames a second:
- frame intervals jitter uniformly within ±25%;
- either no stalls, or a stall in 10% of frames (one or two frames not processed).

**Genuinely insufficient recordings.** Each is built from a valid recording and must be refused:
- the person out of view for 1.5 s, or 2.5 s, in the middle;
- the person gone for the last 60% of the recording, before Stop;
- the pose lost in 70% of the frames in which the person was detected;
- the hips, legs and one arm hidden throughout;
- only the first 0.3 s;
- a labelled still segment (sitting, standing, lying), at least 2 s long.

**Configurations.**
- **Round-3 check.** The fixed 0.6 s gap, judged only between the first and the last observation.
- **Span only.** The recording judged from Record to Stop, the gap still fixed.
- **Bridges.** Bridging `BRIDGE_INTERVALS` ∈ {2, 2.5, 3} median intervals, capped at `MAX_BRIDGE_GAP` ∈ {1.0, 1.25, 1.5}
  s. Each also has the span and at least `MIN_POSES` = 4 posed frames.

**Selection rule.**
1. Each configuration must refuse at least 95% of every insufficient kind, at every rate and both stall settings.
2. Among those, choose the lowest refusal of valid recordings at 2 fps with stalls, averaged over G and C.
3. On a tie within one point, choose the smaller cap, then the smaller multiple.

**Recognition guard.** The round-3 check and the chosen configuration are compared on within-G streams, with each
person held out:
- the camera at 2, 3, 4 and 5 fps with stalls;
- demonstrations recorded at that rate;
- only the demonstrations each check accepts are taught.

These are reported:
- sit-down and stand-up events found;
- event recall;
- wrong intervals a minute;
- the share of readings that are insufficient.

The fix is kept only if it does not raise wrong intervals a minute at 4 and 5 fps by more than 0.5. Above 4.2 fps
it changes nothing by construction.

## Task 2: enrollment (`enrollment.py`)

**Trimming.** Recordings with 1 s of reaction time are trimmed to the movement the reader itself finds. Round 3 found
movements within the recording alone; here they are found with the 2 s of context before Record that the motion
buffer already holds. Compared on within-G streams at 4 fps:
- label cut;
- untrimmed;
- round-3 trimming;
- trimming with context.

**Diversity.** At a fixed number of demonstrations per action (2 and 4), compare three ways of choosing them:
- **Same person:** all from one person, the nearest repeats.
- **Different people:** one from each other person, as far as possible.
- **Random:** drawn at random.

Five draws each, within-G streams, each person held out. Reported: sit-down and stand-up events found, event recall,
and wrong intervals a minute. G has four people, so "different people" can draw at most three when one is held out.

**Completeness.** A recording counts as complete when the movement the reader finds lies inside it, with stillness
before and after. Report how often label-cut and page recordings are complete, and whether the incomplete ones
recognize worse.

Nothing in the recognition rule, threshold or embedding is changed by Task 2. The page shows quality and trims to the
found movement. Trimming is used only if it is at least as good as untrimmed on the comparison above.

## Notes added during the work

### 2026-12-16, after the first sweep (before any fidelity result)

The first sweep ran as registered and chose a bridge of 2.5 intervals, capped at 1.25 s. It also showed two problems:

- **A construction error.** Stop could fall after the clip's last frame, which no page recording can do. That made
  the span configurations refuse 8–11% of recordings even at full rate. Record and Stop are now clipped to the clip.
- **A guessed constant.** `MIN_POSES` = 4 was a guess, and it is now the main refuser at 2 fps (54 of 184 G
  recordings).

"Genuinely insufficient" is therefore defined by the product's own representation. A recording is **faithful** when
its embedding at the low rate lies within 0.069 (half the acceptance threshold) of the embedding of the same
recording at the full rate.

**Fidelity mode (`--fidelity`).** It sweeps the bridge configurations with `MIN_POSES` ∈ {2, 3, 4, 5}. It reports
the faithful share of the recordings each configuration accepts. The reference is the round-3 check's accepted
recordings at 4 and 5 fps, which the product already accepts today.

**Revised selection rule.**
1. Refuse at least 95% of every insufficient kind.
2. Keep the faithful share of accepted recordings, pooled over 2 and 3 fps with and without stalls, no more than 5
   points below that reference.
3. Among those, accept the most valid recordings at 2 fps with stalls.
4. On a tie within one point, choose the larger `MIN_POSES`, then the smaller cap, then the smaller multiple.

The recognition guard then runs on the configuration this rule chooses.

### 2026-12-16, after the fidelity sweep, before the recognition guard

**What the sweep found.** No configuration meets the revised rule. Embeddings at 2–3 fps are unfaithful whatever
the check:

| Recordings accepted | Faithful share |
|---|---|
| Round-3 check, 2–3 fps | 0.42 |
| Every bridge, 2–3 fps | 0.42–0.49 |
| Reference: round-3 check, 4–5 fps | 0.68 |

So the gap rule does not cause the loss: fewer frames of a 1–2 s movement carry less of it. Bridging accepts more
low-rate recordings, and they are as faithful as the ones the round-3 check already accepts at those rates.

**What decides now.** The registered recognition guard, run unchanged, compares two checks:
- the round-3 check;
- the first sweep's registered choice: bridge 2.5 x, cap 1.25 s, 4 poses. It is now motion.py's constants, so
  `low_fps.py` calls it "product".

**The bridge stays** only if both hold:
1. At 4 and 5 fps, wrong intervals a minute do not rise by more than 0.5. This is the registered condition.
2. At 2 and 3 fps, it finds no fewer sit-downs and stand-ups, and raises wrong intervals a minute by no more than
   0.5.

Otherwise the gap goes back to a fixed 0.6 s. Judging from Record to Stop, and the clearer refusal messages, stay
either way: they only add refusals of genuinely insufficient recordings.

### 2026-12-16, outcomes

**Recognition guard.** Within-G streams at each rate with 10% stalls. Each library was taught only with the
demonstrations that its check accepted:

| Rate | Check | Sit/stand found | Recall | Precision | Wrong a minute | Demonstrations refused |
|---|---|---|---|---|---|---|
| 2 fps | round 3 | 6/37 | 0.22 | 0.71 | 0.94 | 89/189 |
| 2 fps | product | 15/37 | 0.34 | 0.77 | 1.11 | 84/189 |
| 3 fps | round 3 | 12/37 | 0.38 | 0.70 | 1.71 | 72/189 |
| 3 fps | product | 19/37 | 0.45 | 0.74 | 1.66 | 65/189 |
| 4 fps | round 3 | 16/37 | 0.46 | 0.75 | 1.57 | 61/189 |
| 4 fps | product | 16/37 | 0.48 | 0.78 | 1.41 | 69/189 |
| 5 fps | round 3 | 19/37 | 0.51 | 0.66 | 2.55 | 35/189 |
| 5 fps | product | 19/37 | 0.51 | 0.65 | 2.70 | 40/189 |

Both conditions hold, so **the bridge stays**:
- At 4–5 fps, wrong intervals a minute rise by at most 0.15. The limit was 0.5.
- At 2–3 fps, more sit-downs and stand-ups are found, and wrong intervals a minute rise by at most 0.17.

At 4–5 fps the product refuses more demonstrations, 8 and 5 more of 189 than the round-3 check. These are recordings
in which the body was unseen at the edge of the recording or seen in fewer than 4 frames, which the round-3 check
did not look at.

At full rate, 5 of 97 valid CAUCAFall recordings are now refused. Each has no pose for the last 0.6–1.95 s before
Stop: the lying person after a fall is often not detected.

**Real pipeline** (`--live-path`):
- The live_teach.py teaching events go through detection, tracking and pose at each processing rate.
- There are 13 distinct recordings, because the two orders of live_teach.py share events.
- Refused out of 13, round-3 check against product:

| Rate | Without stalls | With 10% stalls |
|---|---|---|
| 2 fps | 5 → 2 | 10 → 8 |
| 3 fps | 1 → 1 | 8 → 4 |
| 4 fps | 1 → 1 | 6 → 6 |
| 5 fps | 1 → 1 | 1 → 1 |

The one recording refused at every rate is a track lost before Stop.

At 4 fps with stalls, the product changes nothing: it still refuses 6 of 13. The median interval stays 0.25 s, so the
bridge is 2.5 × 0.25 = 0.625 s. A stall followed by a frame without a pose leaves 0.7–0.8 s unseen; 5 of the 6 have
such a gap, and 2 also had the body too little visible. This is a known limitation, not tuned away after the fact:
these are 13 recordings, and the gap rule was fixed before this run.

**Trimming.** Within-G streams at 4 fps:

| Reaction time | Untrimmed | Round-3 trimming | Trimming with context |
|---|---|---|---|
| 1 s | 19/37, F1 0.57, 3.12 wrong a minute | 18/37, F1 0.56, 2.46 | 19/37, F1 0.63, 2.25 |
| 2 s | 8/37, F1 0.36, 3.53 | 14/37, F1 0.50, 2.66 | 15/37, F1 0.63, 1.89 |

The label cut found 26/37 (F1 0.64, 2.46 wrong a minute). Trimming with context is at least as good as untrimmed on
every measure at both reaction times, so it is adopted. A pending demonstration is now trimmed to the found
movement, within Record and Stop.

**Diversity.** Five draws for each way of choosing; mean found, with the range in brackets:

| Per action | Choice | Sit/stand found | F1 | Wrong a minute |
|---|---|---|---|---|
| 2 | one other person | 9.4 [4–14]/37 | 0.40 | 1.33 |
| 2 | different people | 9.4 [4–13]/37 | 0.34 | 1.40 |
| 2 | random | 9.6 [6–14]/37 | 0.37 | 1.32 |
| 4 | one other person | 17.4 [13–21]/37 | 0.42 | 2.03 |
| 4 | different people | 14.4 [11–17]/37 | 0.45 | 1.47 |
| 4 | random | 14.0 [10–18]/37 | 0.39 | 1.41 |

No way of choosing is clearly better: the ranges overlap.
- At 4 per action, one person's repeats find more sit-downs and stand-ups, with more wrong intervals.
- Different people give slightly higher F1, with fewer wrong intervals.
- Going from 2 to 4 per action helps more than any way of choosing.

The page therefore advises more demonstrations, not specifically different people. This is three development
people on one dataset; a household may differ.

**Completeness.** Not detectable on these clips (see `enrollment_results.json`). No completeness warning is shown, and
`motion.Recorded` keeps only the movement and the count.

### 2026-12-16, action_eval --check

`action_eval.py --check` reported 13 changed values, every one at its jittered ~4 Hz rate. There the median interval
is about 0.25 s, so the bridge fills gaps up to 0.625 s instead of 0.6 s. For ST-GCN++ on the held-out person:
- 2 of 14 other movements were accepted instead of 1.
- Unknown AUROC fell from 0.814 to 0.771.
- Known actions were unchanged.
- Movements in the stream were unchanged in total.
- Fixed windows: F1 fell from 0.528 to 0.520.

These values were written into `results.json` as measured, and nothing was retuned to restore the old ones. The
bridge was kept by the pre-registered guard; changing it now because of this check would be choosing after the fact.
