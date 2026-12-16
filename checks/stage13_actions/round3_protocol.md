# Stage 13, third round: protocol fixed before any result

Written 16 December 2026, before any third-round measurement was made. Results that come later are judged against
this file. It is not edited afterwards except to append dated notes below the line at the end.

## Data roles

- **Development data (every choice is made here):** GMDCSA24 subjects 1 to 4 and CAUCAFall subjects 1 to 10. Both
  have been seen in earlier rounds, so neither is a clean test any more. That gives fourteen people in two homes.
- **Held-out test (used once, last):** MCFD clips `chute14`, `chute18`, `chute21`, cameras 1 to 8 (24 clips; poses
  already cached by the Stage 2 check). This is one actor, unseen by any Stage 13 setting, in a third room, seen from
  eight ceiling cameras. It has walk, sit down, stand up and fall (and one lying on a sofa), static `sitting`,
  `lying` and `fallen`, and no `other`. So it tests recognition and static false acceptance and gives wrong
  intervals per minute in a stream, but not unfamiliar-movement AUROC.
  - No threshold, rule, window or model choice is made on it.
  - The final configuration is evaluated on it once, taught by all development action segments.
  - A per-camera breakdown is reported as a description of viewpoint effects, chosen on nothing.
- Le2i would have been a better held-out set (nine people, many sit-downs and stand-ups), but it has no public
  download at present.

## Rejection methods (workstream 2): selection rule

Methods compared on ST-GCN++ embeddings of labelled segments:

1. Mean distance to the 3 nearest demonstrations (current product).
2. Nearest demonstration.
3. Several k-means prototypes per action.
4. Class-specific thresholds.
5. Mahalanobis distance (shared shrinkage covariance).
6. Energy score over negative distances.
7. Calibrated confidence (logistic regression on distance features).

Two protocols:

- **Cross-home (deciding):** teach and calibrate in one home, test in the other: GMDCSA24 to CAUCAFall and
  CAUCAFall to GMDCSA24. Every threshold and hyperparameter is chosen inside the teaching home by leaving one of its
  people out at a time. The operating point is the most actions recognized correctly with at most 5% of that home's
  `other` segments accepted.
- **Within-home, leave one person out:** reported for comparison.

Selection, decided now:

- The method chosen is the one with the lowest mean false acceptance of `other` on the unseen home over the two
  directions, among methods whose mean known-recognized-correctly is no more than 5 points below method 1's.
- Ties within 1 point are broken by higher recall.
- Reported for every method: known recall (correctly recognized), precision, unknown AUROC (other and static),
  false acceptance (other and static) and false rejection.

## Short actions (workstream 3)

- **Cause first.** Every labelled sit-down and stand-up in the development streams is put in one failure category:
  - no movement found over it;
  - a movement found but misaligned with it;
  - read insufficient;
  - read unknown;
  - read as another action;
  - recognized but the interval does not overlap it as scored;
  - recognized.
- The label-cut segment itself is classified too, to separate the representation from the reading.
- **Demonstration context.** Demonstrations are cut as the live page records them: the labelled span with 0.3 s
  added each side, plus a further 0, 0.5, 1 or 2 s for the time a person takes to press the buttons, at the
  preview's rate. They are compared with label-cut demonstrations and with demonstrations trimmed to their own
  movement by `motion.movements`.
- **The other listed ablations** (window length, movement-triggered reading, reading frequency, one or two agreeing
  readings, demonstration count, averaged prototypes) are repeated on sit-downs and stand-ups specifically.
  Development data only.

## Training (workstream 4)

- A small CPU experiment on real poses from development data (GMDCSA24 and CAUCAFall).
- People are split so that no tested person is trained on. MCFD is not used.
- Compared: frozen backbone with a trained head, and partial fine-tuning, against the pretrained embedding, on Home
  Tower's own metrics.
- NTU RGB+D on Kaggle needs a person to accept its licence. It is prepared, not run.

## What may change the product

A change goes into `src/` only if all of the following hold:

1. It wins on the development protocol above.
2. It is not worse on the held-out MCFD evaluation.
3. It keeps the camera within 10% of its frame rate.
4. It passes every existing test and stage check.

Otherwise it is reported and left out.

---

### 2026-12-16: notes added during the round

- `--reject` and `--diagnose` ran as registered. The selection rule chose "nearest demonstration".
- Added to `--short` after its first results: the kinds "recorded +X s, still ends" (every movement kept, only the
  stillness at either end trimmed), to check whether trimming to the longest movement was what hurt. Results are
  development data only.
- Added after the round's live run (`live_teach.py --results live_teach_round3.json --keep-history ...`):
  - `--replay-live`, which reads the demonstrations that run stored, again offline on cached poses.
  - `--live-path`, the same held-out clips through real detection, ByteTrack and pose in-process (640 px JPEG or
    decoded; every frame or 4 Hz).
  Both use only the development subject 4 clips that `live_teach.py` already tests on, never MCFD.
- `heldout()` was corrected before its only run, to pass the calibration model of a calibrated rule. The chosen
  rule doesn't use one.
