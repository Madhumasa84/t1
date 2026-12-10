# Stage 6 bed check

Evaluates the two layers under Stage 6 sleep and wake times (`src/home_tower/sleep.py`) on 114 clips from the public GMDCSA24 dataset, the same clips and labels as the Stage 2 GMDCSA24 check. GMDCSA24 clips last 5–30 seconds, far too short for a sleep onset, so this checks what each frame is read as, not sleep episodes. Sleep episodes are tested on hand-worked timelines in `tests/test_sleep.py`.

## How the bed is read

Each observation has two layers:

- **Who is in the bed.** A person box at least half inside the bed area puts that person in bed. An occupant who vanishes while in bed, as under a blanket, stays in bed until someone is seen touching the bed without being in it, which is getting out. Someone elsewhere in the room doesn't end it.
- **What the occupant is doing.** Sitting or standing, from the posture estimate, is active. Otherwise the bed area's change over the last second is compared with the room's change outside the bed, on fixed grids (16×9 for the bed, 64×36 for the room):

| Change, bed over room | Reading |
|---|---|
| Under 1.5 | still |
| 3 or more | active |
| In between, or no earlier sample yet | uncertain |

Two people in the bed, and a frame too dark to read (mean luma under 20), are uncertain. Comparing with the room cancels exposure and lighting changes.

The readings add up into 30-second epochs, and each epoch gets one reading from the time inside it. Sleep starts after 10 minutes of still epochs and is back-dated to when the stillness began. Movement shorter than 5 minutes between sleep stays sleep. Episodes less than 30 minutes apart merge, and an episode with at least 3 hours of sleep is a night; anything shorter is a nap. Uncertain and uncovered time is reported and never counted as sleep.

## Bed areas

The bed area is configuration, set in the preview with **Set bed** or on replay with `--bed`. Here, `--beds` proposes one per clip: the largest box the detector labels `bed` in the first two seconds, raised by 0.8 of its height to cover someone lying on top. Every proposal was then drawn on its clip, and the wrong ones are listed in `NOT_THE_BED` in `bed_check.py`:

- **Subject 1:** only ADL 01–06 show the bed. The other 20 proposals are a sliver at the frame's right edge.
- **Subjects 2 and 3:** 8 proposals cover the rug or floor instead of the bed.
- **Subject 4:** 3 proposals cover only part of the bed.

That leaves 114 of the 145 proposals.

## Results

Each labeled state counts only where both GMDCSA24 annotations agree, as in `checks/stage02_sitting/gmdcsa24_check.py`. "Before" is the first version, where a hidden occupant read uncertain and only a tracked occupant was remembered. "Now" reads a hidden occupant from the bed's movement.

| Labeled state | Seconds | Still | Active | Out of bed | Uncertain |
|---|---|---|---|---|---|
| Lying on the bed | 26.0 | 43% → **52%** | 9% → 10% | 2% → **0%** | 47% → 38% |
| Lying on the bed, from 2 s in | 9.7 | **88.5%** | 0% | 0% | 11.5% |
| Sitting | 245.6 | 10% → 12% | 78% | 2% | 10% → 8% |
| Walking or standing | 146.6 | 0.3% | 71% | 21% | 8% |
| Lying on the floor | 0.3 | 100% | | | |

What the numbers show:

- **Lying on the bed is never read out of bed now.** The first version lost an occupant the tracker hadn't named: in Subject 4 ADL 10 the detector found the person lying in bed without a track ID, then lost them, and the bed read empty.
- **The 52% is the lying down, not the lying.** The clips end 5 to 30 seconds after the person lies down, so most labeled lying is the person getting into position. Counting each labeled span only from 2 seconds in, once that movement has left the motion window, lying reads still 88.5% of the time and never active or out of bed. The 11.5% left is one clip (Subject 4 ADL 10) where the person is still adjusting: the bed's movement reads 1.5 to 2.6 there, against 0.2 to 1.0 when a person lies still, so it's read correctly as not yet still. Only 9.7 seconds remain after the cut, so this shows where the missing half went; it doesn't measure a night.
- **Walking or standing is almost never still in bed (0.3%).** It reads active when the person stands within the bed area, because a standing person in front of the bed overlaps it, and out of bed otherwise. Active is awake, so this never adds sleep, but it can add awake-in-bed time.
- **Sitting quietly reads still 12% of the time.** That's when the posture estimate can't tell the person is sitting and the bed barely moves. This is the known weakness of movement-based sleep estimates: quiet wakefulness looks like sleep. Ten minutes of it would start a sleep episode.
- **Lying on the floor has too little data.** Only 0.3 s of floor lying falls in a clip with a bed area, so these clips can't show whether floor lying stays out of bed.

## Limits

- **No real night has been measured.** The merge criteria need a household sleep log and recordings of an empty bed, resting awake, a short trip out of bed, a nap, a night across midnight, and lost camera coverage.
- **Darkness is uncertain.** A normal webcam sees too little with the lights off. An infrared night-vision camera, or a depth or thermal sensor, would be needed for nights.
- **An unseen exit leaves the bed occupied.** If someone leaves the bed without the detector seeing them, an empty bed can read still and count as sleep.

## Reproduce

```bash
python checks/stage06_sleep/bed_check.py --check   # rescore the saved readings, no models or videos
python checks/stage06_sleep/bed_check.py --beds    # propose bed areas again (needs models and the GMDCSA24 videos)
python checks/stage06_sleep/bed_check.py --run     # rerun the pipeline on every clip (needs models; about an hour on CPU)
```

`--run` saves every frame's reading to `frames.json.gz`, and `--check` rescores them into `results.json`.
