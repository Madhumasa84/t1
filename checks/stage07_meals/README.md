# Stage 7 meal check

Evaluates the two layers under Stage 7 meal routines (`src/home_tower/meals.py`) on 10 Charades clips. Charades clips last about 30 seconds, far too short for a meal, so this checks what each layer reads, not meals. Meal scoring is tested on hand-worked timelines in `tests/test_meals.py`.

## How a meal is read

Each observation has two layers:

- **Who is at the table.** A person counts as at the table when at least 30% of their box lies inside the table area, widened by a quarter of its size on each side, and their posture is neither standing nor lying down.
- **What they're doing.** A hand-to-mouth gesture is counted when a wrist comes within 0.5 shoulder widths of the nose after being at least 1.0 away. The gap between the two thresholds stops one movement from counting twice. A frame where the nose, both shoulders or both wrists can't be seen is unreadable.

Time at the table adds up into 30-second epochs per person. Epochs join into one sitting while the same person comes back within 2 minutes, or within 20 minutes after lost camera coverage, which is reported as uncovered. A sitting under 3 minutes is dropped. A sitting with at least 10 gestures and at least 1 per readable minute is a **meal**. One with at least 3 gestures is a **possible meal**, for the household to confirm or reject in the preview.

## The sample

`--run` reads the 10 clips in `SAMPLE` in `meal_check.py`. They were picked from the labels and scripts before any run: 4 medium and 6 hard. A full run on all 54 labeled clips takes about an hour on this machine, and the 10 took 25 minutes.

| Clip | Difficulty | What happens |
|---|---|---|
| N39RU | medium | Two diners finish sandwiches and wine at a dining table, then leave |
| ODD3K | medium | Eating groceries while walking in and sitting on a sofa |
| 0TKKR | medium | Eating a sandwich on a sofa, then pouring and drinking |
| E6Q95 | medium | Sits in front of the television and eats a sandwich |
| 2NXFV | hard | Eating from a bag in a chair beside someone lying on the sofa |
| 57J92 | hard | One person eats while another sweeps |
| ZSJ2I | hard | Pouring and drinking at a dining table, with a second person at the door |
| MAUMO | hard | Drinking from a glass on a sofa, no eating |
| U6KQ7 | hard | Eating briefly, then clearing food from the table |
| DVBVZ | hard | At a dining table taking medicine: hand to mouth without a meal |

## Table areas

The table area is configuration, set in the preview with **Set table** or on replay with `--table`. `--tables` proposes the largest box the detector labels `dining table` in the first two seconds. Each proposal was drawn on its clip, and the wrong ones are listed in `NOT_THE_TABLE` (a sofa, a shelf, or slivers at the frame's edge). The detector missed the tables in N39RU and XDFPV, so those are drawn by hand in `DRAWN_TABLES`. Four sample clips have a table: N39RU, ZSJ2I, U6KQ7 and DVBVZ.

## Results

**At the table works.** Each frame's reading is compared with the Charades "sitting at a table" label.

| Labeled | Seconds | Read at the table |
|---|---|---|
| Sitting at a table | 96.7 | **99%** |
| Not labeled | 9.3 | 45% |

Only 9 seconds of the 4 table clips are unlabeled, mostly someone standing up or leaving, so the 45% rests on very little time.

**Hand-to-mouth gestures don't separate eating yet.** Gestures are read with the whole frame as the table, so the table area plays no part.

| Labeled | Seconds | Readable | Gestures | Per readable minute |
|---|---|---|---|---|
| Eating | 208.2 | 70% | 6 | 2.5 |
| Drinking | 68.5 | 76% | 10 | 11.6 |
| Neither | 149.7 | 72% | 7 | 3.9 |

Time labeled neither reads more gestures per minute than eating. I tried every combination of the near threshold (0.5–0.8 shoulder widths) and the far threshold (1.0–1.5), and none reads more gestures for eating than for neither. So the thresholds stay as they are. The joints show three reasons:

- **The labels are per clip, not per person.** In 57J92 one of two people eats, but both people's frames count as eating. The same happens in N39RU, 2NXFV and ODD3K.
- **Eaters often keep the hand near the face.** In ODD3K the median wrist distance while eating is 0.81 shoulder widths, so the wrist rarely gets 1.0 away to start a new gesture.
- **Other hand-to-face movements look the same.** Taking medicine (DVBVZ), clearing the table (U6KQ7) and pouring a drink (ZSJ2I) all bring a wrist to the face.

So with these thresholds, someone sitting at a table for 10 minutes without eating would probably reach the meal threshold. The household's confirm or reject in the preview is the only guard against that for now.

## Limits

- **No real meal has been measured.** The merge criteria need household recordings with a meal log: breakfast, a snack, two diners, someone sitting at the table without eating, and a meal across lost coverage.
- **Gestures need a second signal, and the detector's food and tableware classes aren't it.** I ran the detector on the 10 sample clips for cups, bottles, glasses, cutlery, bowls and food, about 5 frames a second, and checked each frame for one of them within 0.6 shoulder widths of a readable person's nose, or 0.4 of a wrist:

  | Labeled | Frames | Drink container in hand | At the mouth | Food or cutlery in hand | At the mouth |
  |---|---|---|---|---|---|
  | Eating | 655 | 6% | 1% | 0% | 0% |
  | Drinking | 188 | 21% | 9% | 23% | 22% |
  | Neither | 573 | 5% | 1% | 2% | 2% |

  Food is never found while someone eats: a sandwich or a bag of crisps in a hand at room distance isn't detected at all. A cup reaches the mouth in 9% of drinking frames, and the "food" during drinking is a glass detected as a bowl. Requiring an object near the hand would remove nearly every real bite, so nothing was changed. Telling eating from drinking needs a model trained for hands and what they hold, and per-person labels to measure it.
- **Eating away from the table isn't a meal.** Only time at the table area counts, so eating on a sofa adds nothing.

## Reproduce

```bash
python checks/stage07_meals/meal_check.py --check   # rescore the saved inputs, no models or videos
python checks/stage07_meals/meal_check.py --run     # rerun the pipeline on the 10 sample clips (needs models; about 25 minutes on CPU)
python checks/stage07_meals/meal_check.py --tables  # propose table areas again (needs models and the Charades videos)
```

`--run` saves every frame's people, joints and postures to `frames.json.gz`, and `--check` rescores them into `results.json`. Add `--per-clip` to print each clip's gestures and readable minutes.
