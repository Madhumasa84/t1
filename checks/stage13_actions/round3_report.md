# Stage 13, third round: generalization and reliability report

Results from 2026-12-16. The plan was registered before any result in [round3_protocol.md](round3_protocol.md), and
the dated notes there list what was added along the way. Every number below is in `round3_results.json` (and
`live_teach_round3.json` for the live run), produced by `round3.py`:

- `--diagnose`, `--reject`, `--short`, `--replay-live`, `--live-path`, `--compare-encoder` and `--heldout`
- `live_teach.py --results live_teach_round3.json --keep-history pipeline_results/stage13_round3`

Data:

- **Development:** GMDCSA24 subjects 1–4 ("G") and CAUCAFall subjects 1–10 ("C"), 14 people in two homes.
- **Held out:** MCFD chute 14, 18 and 21 on cameras 1–8 (24 clips), run once at the end, after every choice was frozen.

Nothing in `src/` changed this round. The round-2 changes in the working tree are untouched; checked against a
backup taken at the start.

**Notation.** "Recall" is the share of labelled known actions recognized as the right action. "FAR" is the share of
`other` (unfamiliar movement) segments accepted as some known action. "FRR" is the share of known actions not
accepted. "AUROC" separates known actions from `other` by the rule's score.

## 1. Root cause of poor generalization

The main cause is in the data: CAUCAFall's unfamiliar movements resemble the taught actions in the embedding. It is
not a shift in people or camera. Each candidate cause was tested on its own:

| Factor | Evidence | Effect | Verdict |
|---|---|---|---|
| Body proportions | C people have wider shoulders (0.47–0.61 against 0.34–0.43 torso lengths); legs ±15% and arms −15% move the embedding 0.001–0.003 (another person doing the same action: 0.071) | G recall 0.683 against 0.683–0.693 | Not a cause |
| Viewpoint (in-image) | Vertical squash 0.65–0.8: shift 0.0002; 15° rotation and mirroring: 0.03 | Recall ±3 points, FAR no better | Not a cause (out-of-plane views are covered by MCFD's 8 cameras, section 7) |
| Speed | C sit-downs take 3.5 s against 2.0 s in G, falls 2.4 s against 1.8 s | Retiming C to G's durations: recall 0.461 → 0.496, FAR unchanged | Minor, recall only |
| Temporal alignment | The movement reader starts 0.37 s and ends 0.6–0.9 s off the labels (IoU 0.50–0.57) | 0.3 s shift: −2 to −5 points. 0.5 s extra context each side: G recall 0.683 → 0.556; 1 s: 0.503 | Strong; it is what hurts page recordings (section 4) |
| Pose confidence, missing joints | C face confidence 0.56 against 0.73, ankles seen 92% against 97%. 10.4% of C's actions read "insufficient" against 1.6% in G | Binarizing confidence moves FAR one segment | Recall cost only |
| Demonstration against inference | Window the reader takes against the label cut: 0.054. Page recording with 0/0.5/1/2 s reaction time: 0.051/0.080/0.090/0.126 (threshold 0.138) | Section 4 | Strong for short actions |
| Prototype quality | Same action in C is twice as varied (stand-up 0.34 against 0.18). A linear probe tells the home only weakly (72% against 67% chance). **C `other` lies 0.106 from the nearest action, and 76% of it falls within the threshold even when C people teach** | Within C alone, AUROC is 0.675 | **Main cause of false acceptance** |

Baselines at the product threshold 0.138:

| Setting | Recall | Precision | FAR | AUROC |
|---|---|---|---|---|
| Within G | 0.683 | 0.721 | 0.083 | 0.908 |
| Within C | 0.600 | 0.535 | 0.545 | 0.675 |
| G teaching C | 0.461 | 0.449 | 0.303 | 0.714 |
| C teaching G | 0.630 | 0.768 | 0.056 | 0.888 |

C's `other` covers hopping, kneeling, picking things up and similar, which are close to falling, sitting down and
standing up. G's `other` sits 0.203 away from the actions, and 11% of it falls within the threshold.

## 2. Ablation results

Short-action and live ablations are in section 4. The rejection ablations are in section 3. The perturbations and
alignment ablations are in the table above.

## 3. Best unknown-action rejection method

Thresholds were chosen by leaving each teaching-home person out, at FAR ≤ 5% in the teaching home, then tested in
the other home. As a sanity check, the numpy re-implementation agrees with the product's `ActionLibrary` on 79 of 79
readings.

Each cell is recall / precision / FAR / FRR / AUROC:

| Rule | G teaching C | C teaching G |
|---|---|---|
| 3 nearest, mean (product) | 0.374 / 0.524 / 0.152 / 0.513 / 0.714 | 0.323 / 0.910 / 0.000 / 0.651 / 0.888 |
| Nearest demonstration | 0.296 / 0.596 / 0.000 / 0.609 / 0.721 | 0.360 / 0.895 / 0.000 / 0.603 / 0.882 |
| k-means prototypes | 0.226 / 0.605 / 0.000 / 0.678 / 0.716 | 0.312 / 0.908 / 0.014 / 0.661 / 0.876 |
| Class-specific thresholds | 0.278 / 0.525 / 0.182 / 0.626 / 0.667 | 0.254 / 0.842 / 0.000 / 0.698 / 0.850 |
| Mahalanobis (shrunk, PCA) | 0.409 / 0.580 / 0.182 / 0.513 / 0.701 | 0.291 / 0.917 / 0.028 / 0.693 / 0.878 |
| Energy (log-sum-exp) | 0.348 / 0.588 / 0.091 / 0.557 / 0.713 | 0.323 / 0.897 / 0.000 / 0.646 / 0.887 |
| Calibrated confidence (logistic) | 0.365 / 0.575 / 0.212 / 0.530 / 0.687 | 0.291 / 0.917 / 0.000 / 0.688 / 0.883 |

Within one home, with each person left out (recall / FAR / AUROC):

| Rule | G | C |
|---|---|---|
| Product | 0.683 / 0.125 / 0.901 | 0.330 / 0.061 / 0.672 |
| Best other rule | Energy: 0.688 / 0.056 / 0.906 | Mahalanobis: 0.426 / 0.091 / 0.608 |

The registered selection rule chose **nearest demonstration**: FAR 0 in both directions, at 2 points less mean
recall. But no rule separates better than the product: AUROC stays within 0.67–0.72 on C and 0.85–0.89 on G. The
rules only move the operating point, and the FAR differences come down to a few of 33 `other` segments.

On held-out MCFD (section 7) it lost: recall 0.18 against the product's 0.50. By the protocol it does not go into
the product.

**Recommendation:** keep the product rule. Rejection is limited by the embedding (section 1), not by the decision
rule.

## 4. Short-action (sit down / stand up) results

Development data: 37 G sit-downs and stand-ups, each person held out in turn, and 25 in C. Every missed event was
traced to one cause: read unknown / read as another action / no reading over it / recognized by a reading but no
interval.

| Demonstrations | G, full rate | G, 4 Hz | G teaching C, 4 Hz |
|---|---|---|---|
| Cut from the labels | 25/37 | 24/37 | 8/25 |
| Page recording, 0 s reaction | 23 | 23 | 7 |
| … 0.5 s | 20 | 19 | 8 |
| … 1 s | 19 | 18 | 7 |
| … 2 s | 14 | 12 | 2 |
| 1 s, trimmed to the longest movement / still ends only | 17 / 18 | 18 / 17 | 7 / 7 |
| One averaged prototype per action | 24 (fewer wrong intervals: 1.8/min against 2.7) | – | 5 (full rate) |

By demonstrations per action (label-cut, 4 Hz, 5 draws): 1 → 7.8, 3 → 6.0, 5 → 15.8, 10 → 24.6 of 37.

From round 2, unchanged code (`ablation_results.json`):

- **Window length:** fixed windows of 1 s → 16/31; 2 s → 22/31.
- **Reading frequency:** a reading every 1 s → 11/31.
- **Agreement:** 1 agreeing reading → 23/31 but 5.7 wrong intervals a minute; 3 agreeing → 17/31.

**Live against offline: the same recordings replayed.**

| Path | Found, of 6 held-out events |
|---|---|
| Live server, rounds 1/2/3 | 0, 0–1, 0 |
| This run's stored demonstrations, re-read offline on cached poses (full rate / 4 Hz) | 2 / 1–2 |
| Same events cut from the labels, offline | 3 |
| In-process real detection + ByteTrack + pose, 640 px JPEG or decoded × every frame or 4 Hz, stored demonstrations | 1–2 |
| … label-cut demonstrations | every frame 3, 4 Hz 1–2 |

**Cause.** A new person's sit-down or stand-up is read as **unknown**: it is farther from the few demonstrations
than the threshold allows. Every miss in the replays is "read unknown". Three factors add to it:

- too few demonstrations (live teaching stored 3–4 of 10, section 4 below);
- page recordings that start early, at 0.09–0.13 from the label cut against 0.054;
- the 4 Hz live rate, which costs about one event in six.

**Ruled out:**

- image shrinking and JPEG compression;
- track fragmentation (11–13 segments over 9 clips);
- the agreement rule (1–3 events of 37 on development data);
- clip timing (container frame rates match the pose timestamps).

The acceptance logic was therefore not changed.

**Product defect found.** Under load the live server ran at 2.0–3.4 fps (rounds 1–2: 3.0–5.9), and it refused 6
of its 20 teaching recordings:

- "clearly visible only 44–59% of the time";
- "not seen for 0.7–2.3 s in the middle".

The same clips have a pose in 99% of their frames. Recording quality is judged on a grid that fills gaps of at most
0.6 s (`motion.MAX_FILL_GAP`), which assumes the camera keeps above about 2 fps. This is not fixed in this round. It
needs its own change and test.

## 5. Real-data training results

The pipeline is `training/` with `real_clips.py`: 261 G clips from 4 people and 148 C clips from 10 people, frame
rate taken from each clip's own timestamps.

- **Fine-tuned:** partial, last 3 blocks, 8 epochs of 40 batches, on CPU.
- **Frozen:** training the classifier only leaves the 256-d embedding the product compares unchanged, so frozen
  equals the pretrained rows below.

Each run was checked for:

- **Loading:** OK.
- **Joint layout:** OK; COCO-17 is checked on load.
- **Person-disjoint split:** OK.
- **Label mapping:** OK; classes `home:*`.
- **Convergence:** validation episode accuracy rose 0.727 → 0.985 (C run) and 0.765 → 0.985 (G run).

Each run was tested on the home it never saw, with the threshold chosen again for each embedding (recall / FAR /
AUROC):

| Test home | Setting | Pretrained | Fine-tuned |
|---|---|---|---|
| G (run trained on C1–8) | G people teach G (the product case) | 0.683 / 0.125 / 0.901 | 0.667 / 0.069 / 0.869 |
| G | C people teach G | 0.323 / 0.000 / 0.888 | 0.598 / 0.056 / 0.863 |
| G | closed-set accuracy | 0.871 | 0.860 |
| C (run trained on G1–3) | C people teach C (the product case) | 0.330 / 0.061 / 0.672 | 0.096 / 0.061 / 0.602 |
| C | G people teach C | 0.374 / 0.152 / 0.714 | 0.513 / 0.364 / 0.661 |
| C | closed-set accuracy | 0.767 | 0.796 |

Fine-tuning on one small home does not improve recognition in an unseen home, and AUROC falls in every case:

- In the product case it is neutral (G) or much worse (C).
- Recall rises only when the people the run was trained on teach, which a new household never has.

NTU RGB+D training (`kaggle_run.py`) was not run: its licence needs a person to accept it.

**The product embedding stays the pretrained one.**

## 6. CPU performance comparison

The product did not change, so its CPU cost and frame rate are those of round 2:

- `speed.py` and `onnx_results.json`;
- the fine-tuned checkpoints have the same architecture and cost per clip.

Measured this round:

- **Training:** 13–15 clips/s on CPU. Each run took about 20 minutes.
- **Live server:** 2.0–3.4 fps under a shared-machine load of 7–9, against 3.0–5.9 in rounds 1–2. The difference is
  the machine's load, not code, but it shows the frame-rate sensitivity in section 4.

**System preserved.** Checked after all of the round's work:

- `pytest`: 283 passed.
- `--check` passes for every stage script:
  - stage 2: GMDCSA24, MCFD, run versions, score, and the timer check on the two-person and three phone clips;
  - stages 3, 5, 6, 7, 8, 9, 10 and 11;
  - `action_eval.py`.
- The live run used a temporary history file, so no SQLite migration or stored data of the user's was touched.

## 7. Held-out MCFD evaluation (run once)

78 segments; MCFD has no `other`, so false acceptance is measured on still segments (sitting, lying, fallen).

| Configuration | Recall | Precision | Still accepted | Wrong action |
|---|---|---|---|---|
| **Product as it is** (3 nearest, 0.138) | **0.50** | 0.56 | 0.364 | 0.25 |
| 3 nearest, threshold chosen on the 14 development people | 0.25 | 0.61 | 0.045 | 0.14 |
| Nearest demonstration (the chosen rule), same | 0.18 | 0.63 | 0.045 | 0.09 |

- **Product recall by action:** walk 14/17, sit down 5/12, stand up 4/14, fall 5/13.
- **By camera:** recall ranges 0.33–1.0, and still-segment acceptance 0–1.0.
- **Streams through the product tracker:** 12/26 sit-downs and stand-ups at full rate, 11 at 4 Hz, but falls only
  2/13. Here 4–6 events were recognized by one reading and never became an interval: more than on development
  data. This is noted for the next round, not tuned on.

## 8. Limitations

- **Small numbers.** 14 development people in two homes. The live comparison has 6 events, and rule differences come
  down to a few of 33 `other` segments. Most differences in this report are within what one or two segments change.
- **Out-of-plane viewpoint** was not simulated. MCFD's 8 cameras show a wide spread per camera, but each camera has
  only a few segments.
- **Labels.** The development labels come from OmniFall (G) and the clip lists in `caucafall_clips.json` (C). Their
  boundaries are themselves ±0.4 s from where the motion reader sees movement.
- **Training.** Only two small runs on CPU, of one recipe: partial, 3 blocks, 8 epochs. Larger or multi-home
  training, or NTU after licence acceptance, may behave differently.
- **Live rate.** The live server's rate depends on the machine's load, which was high and changing.

## 9. Readiness recommendation

**Not ready for unsupervised use; acceptable as a supervised, opt-in feature with review.** Recommended next steps:

1. Keep the product rule, threshold and pretrained embedding. Nothing this round beat them on development data and
   on held-out MCFD together.
2. Fix recording quality at low frame rates: judge visibility on the frames actually received, or relax the fill gap
   below 4 fps. Test it with `live_teach.py` under load.
3. Guide teaching: ask for 5–10 demonstrations per action from different people, and trim recordings to the movement
   only by stillness at the ends. That trimming costs 1–2 events and doesn't recover recall, so the page should also
   make Record start close to the movement.
4. Treat CAUCAFall-like unfamiliar movements as unsolved by any decision rule tested. They need a better embedding,
   trained on more people and homes, or an explicit "not this" demonstration per home.
5. Revisit the two-reading agreement rule for falls on a new development set, since MCFD suggested it costs more
   there.
