# Stage 9 feeding check

Evaluates Stage 9 feeding visits (`src/home_tower/feeding.py`) on the 5 Mixkit clips that show a pet bowl. The clips and labels are Stage 8's (`stage8_checks/labels.json`). Only 5 labeled clips show a bowl, so all 5 are used.

## How a visit is read

The bowl area is configuration, set in the preview with **Set bowl** or on replay with `--bowl`. A pet is at the bowl while:

- at least half of the bowl area lies inside the pet's box, or the pet's box reaches down from above into the bowl (at least 2% of the bowl height) while overlapping at least half of the narrower box sideways, and
- the pet isn't moving (Stage 8's reading), so walking past doesn't count.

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

- **The clip ends too soon.** In 50663 the dog is read at the bowl once it reaches it, but the labeled feeding lasts 5.6 s before the clip ends. With frames read as moving while walking up taken out, the dog is at the bowl for about 4.2 s, under the 5-second minimum.

## Limits

- **The frontal/close-up rule was verified on these 5 clips.** There are no other labeled bowl clips here yet, so testing on household recordings is still needed.
- **No household feeding has been measured.** The merge criteria need hand labels for walking past the bowl, a person refilling it, drinking nearby, two pets sharing the area, and one pet coming back for another visit.
- **Food and water look the same.** Drinking at the configured bowl counts as a visit. A separate water bowl simply shouldn't be drawn as the bowl area.
- **Usual hours are in UTC.** The preview shows them in UTC, not the household's local time.

## Reproduce

```bash
python stage9_checks/feeding_check.py --check   # replay the saved pets through the bowl visits, no models or videos
python stage9_checks/feeding_check.py --run     # rerun the pipeline on the 5 clips (needs models; about 4 minutes on CPU)
```

`--run` saves every frame's pets, with their activity readings and the frame size, to `frames.json.gz`, and `--check` replays them into `results.json`.
