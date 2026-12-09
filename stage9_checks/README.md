# Stage 9 feeding check

Evaluates Stage 9 feeding visits (`src/home_tower/feeding.py`) on the 5 Mixkit clips that show a pet bowl. The clips and labels are Stage 8's (`stage8_checks/labels.json`). Only 5 labeled clips show a bowl, so all 5 are used.

## How a visit is read

The bowl area is configuration, set in the preview with **Set bowl** or on replay with `--bowl`. A pet is at the bowl while:

- at least half of the bowl area lies inside the pet's box, and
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

**1 of the 6 labeled visits was found.** Each pet labeled feeding or drinking should make one visit.

| Clip | Labeled | Found |
|---|---|---|
| 50663 | 1 (7.5–13.1 s) | 0 |
| 50687 | 1 (0–8.3 s) | **1** (0.1–8.3 s, 8.2 s at the bowl) |
| 50664 | 1 (0–7 s) | 0 |
| 50677 | 1 (1–9.1 s) | 0 |
| 1547 | 2 (one per cat) | 0 |

Per second, a pet was read at the bowl for 28% of the 44.5 labeled seconds and 0% of the 9.6 seconds without a label: no false visits, and walking up to the bowl in 50663 and 50677 never counted.

Why visits were missed:

- **The bowl sits in front of the pet, not inside its box.** Filmed from low in front (50664, 50677), the dog's box ends near the bowl's rim, so only 15–23% of the bowl lies inside it. In 1547 the cats' heads dip behind the rim of a bowl filling a third of the frame, and 4% lies inside. The half-the-bowl rule fits only a camera looking down on the bowl, like 50687.
- **The clip ends too soon.** In 50663 the rule holds (68% of the bowl inside the dog's box), but the labeled feeding lasts 5.6 s before the clip ends. With frames read as moving taken out, the dog is at the bowl for about 4.3 s, under the 5-second minimum.

## Limits

- **The at-the-bowl rule needs changing.** A rule like "the pet's box reaches down to the bowl from above and overlaps it sideways" would fit the frontal and close-up views. These 5 clips are the only bowl clips, so a rule changed on them can't be tested fairly. It needs more clips, ideally from the household's own camera.
- **No household feeding has been measured.** The merge criteria need hand labels for walking past the bowl, a person refilling it, drinking nearby, two pets sharing the area, and one pet coming back for another visit.
- **Food and water look the same.** Drinking at the configured bowl counts as a visit. A separate water bowl simply shouldn't be drawn as the bowl area.
- **Usual hours are in UTC.** The preview shows them in UTC, not the household's local time.

## Reproduce

```bash
python stage9_checks/feeding_check.py --check   # replay the saved pets through the bowl visits, no models or videos
python stage9_checks/feeding_check.py --run     # rerun the pipeline on the 5 clips (needs models; about 4 minutes on CPU)
```

`--run` saves every frame's pets, with their activity readings and the frame size, to `frames.json.gz`, and `--check` replays them into `results.json`.
