# Stage 9 feeding check

Evaluates Stage 9 feeding visits (`src/home_tower/feeding.py`) on the 5 Mixkit clips in Stage 8's labels (`checks/stage08_pets/labels.json`) that show a pet bowl, and on 5 more bowl clips held out to test it. The visit rule was worked out on the first 5, so only the held-out 5 are a fair test.

## How a visit is read

The bowl area is configuration, set in the preview with **Set bowl** or on replay with `--bowl`. A pet is at the bowl while:

- at least half of the bowl area lies inside the pet's box, or the pet's box reaches down from above into the bowl (at least 2% of the bowl height) while overlapping at least half of the narrower box sideways, and
- the pet's box isn't travelling across the frame (Stage 8's box travel), so walking past doesn't count. A pet eating moves its head and body where it stands, which Stage 8 reads as moving but isn't travelling.

A visit starts the first time a pet track is at the bowl. It ends once the pet has been away for more than 60 seconds, so looking up or stepping back stays one visit. A visit with less than 5 seconds at the bowl is dropped as passing by. A person refilling the bowl isn't a pet and makes no visit. A water bowl looks the same as a food bowl, so drinking at the configured bowl counts as a visit.

In the household, a visit belongs to the pet whose assigned segment holds it. For each pet the preview shows the visits of the last 24 hours, plus over 7 days its visits, visits a day, and the hours of day (UTC) when it most often started a visit.

## Bowl areas

Each bowl area was drawn by hand on frames from the start, middle and end of its clip, before any run, and is kept in `BOWLS` in `feeding_check.py`.

| Clip | Bowl | What happens |
|---|---|---|
| 50663 | food | A dog lies down, stands, walks up and eats for the last 5.6 s |
| 50687 | food | A dog eats throughout |
| 50664 | water | A dog drinks, filmed from low in front |
| 50677 | water | A dog walks up and drinks, filmed from low in front |
| 1547 | food | A portrait close-up of two cats sharing a bowl that fills a third of the frame |

## Results

**5 of the 6 labeled visits were found.** Each pet labeled feeding or drinking should make one visit.

| Clip | Labeled | Found |
|---|---|---|
| 50663 | 1 (7.5–13.1 s) | 0 |
| 50687 | 1 (0–8.3 s) | **1** (0.0–8.3 s, 8.3 s at the bowl) |
| 50664 | 1 (0–7 s) | **1** (0.0–8.1 s, 7.0 s at the bowl) |
| 50677 | 1 (1–9.1 s) | **1** (0.4–9.1 s, 7.4 s at the bowl) |
| 1547 | 2 (one per cat) | **2** (cat 1: 0.0–15.4 s, 12.7 s; cat 2: 3.4–15.3 s, 11.1 s) |

Per second, a pet was read at the bowl for 91.5% of the 44.5 labeled seconds and 8.7% of the 9.6 seconds without a label (no false visits; only brief moments right before or after drinking in 50664 and 50677).

Why the remaining visit was missed:

- **The clip ends too soon.** In 50663 the dog is read at the bowl once it reaches it, but the labeled feeding lasts 5.6 s before the clip ends. With the frames where it is still walking up taken out, the dog is at the bowl for about 4 s, under the 5-second minimum.

### Held-out clips

`holdout_labels.json` has 5 more Mixkit bowl clips (`videos/stage9-holdout/`), fetched after the rule was settled. Their labels and bowl areas (`HOLDOUT_BOWLS`) were set by hand before any of them was read.

**5 of the 8 labeled visits were found, and no visit was found that isn't labeled.**

| Clip | What happens | Labeled | Found |
|---|---|---|---|
| 22702 | A cat at a metal bowl: eats, sits up behind it, eats again | 1 | **1** (0.0–29.2 s) |
| 33017 | Three puppies huddled over one bowl | 3 | **2** (15.1 s and 16.4 s at the bowl) |
| 33160 | A puppy eating; a second joins for the last 3.5 s | 2 | **1** (0.0–14.6 s) |
| 48931 | A close-up of a cat eating | 1 | **1** (0.0–13.7 s) |
| 48932 | A cat walks up to a full bowl and eats for the last 5.1 s | 1 | 0 |

Per second, a pet was read at the bowl for 97.1% of the 82.4 labeled seconds and 1.8% of the 4.6 seconds without a label.

Why three were missed:

- **Two are under the 5-second minimum when the clip ends**, as in 50663: the second puppy in 33160 is in view for 3.8 s, and the cat in 48932 is at the bowl for 3.7 s once it stops walking.
- **One is the detector:** of three puppies pressed together in 33017, it tracks two for the whole clip and the third only in fragments of up to 2.4 s.

The puppy in 33160 is tracked as a cat, so its visit would wait for the household to assign rather than go to a dog.

**A pet lying at the bowl still counts.** I tried leaving out a pet that Stage 8 reads as still, so one asleep beside its bowl would make no visit. On Stage 8's three held-out sleeping clips, with a bowl area drawn over where each pet lies, only 41% of the sleep still counted as at the bowl, but all three clips still made a visit, and the cat in 22702 lost 5.6 s of its real one. It doesn't remove the false visit, so it isn't in the code.

## Limits

- **A pet lying or sleeping at the bowl counts as a visit.** Without depth, a pet resting behind the bowl overlaps it the same way as one eating from it.
- **Short visits at the end of a recording are dropped.** A visit needs 5 seconds at the bowl; three of the four misses in these 10 clips are clips that end sooner.
- **No household feeding has been measured.** The merge criteria need hand labels for walking past the bowl, a person refilling it, drinking nearby, two pets sharing the area, and one pet coming back for another visit.
- **Food and water look the same.** Drinking at the configured bowl counts as a visit. A separate water bowl simply shouldn't be drawn as the bowl area.
- **Usual hours are in UTC.** The preview shows them in UTC, not the household's local time.

## Reproduce

```bash
python checks/stage09_feeding/feeding_check.py --check   # replay the saved pets through the bowl visits, no models or videos
python checks/stage09_feeding/feeding_check.py --run     # rerun the pipeline on the 5 clips (needs models; about 4 minutes on CPU)
python checks/stage09_feeding/feeding_check.py --check --holdout   # the same two, on the 5 held-out clips
python checks/stage09_feeding/feeding_check.py --run --holdout
```

`--run` saves every frame's pets, with whether each box is travelling, its activity reading and the frame size, to `frames.json.gz`, and `--check` replays them into `results.json` (`holdout_frames.json.gz` and `holdout_results.json` with `--holdout`).
