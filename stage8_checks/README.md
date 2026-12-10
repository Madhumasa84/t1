# Stage 8 pet check

Evaluates Stage 8 pet activity (`src/home_tower/pets.py`) on 10 Mixkit clips of cats and dogs, labeled by hand in `labels.json`. Each clip is saved under `videos/stage8-mixkit/` with its sha256, source page and the Mixkit Free License.

## How a pet is read

The detector looks for cats and dogs beside people and furniture. Pets go to their own ByteTrack tracker, so a pet never changes people's tracks, presence or timers. A cat or dog inside the TV box is dropped, the same as an actor on screen.

Each pet track is split into segments the same way people's tracks are: a segment ends where two pets crowd each other, or when the pet leaves the view or coverage ends. Activity belongs to one pet only within a segment.

Each observation reads each pet as:

| Reading | When |
|---|---|
| carried | at least 60% of its box lies inside a person box: held, or on a lap |
| moving | its box centre moved at least 0.15 of the box diagonal over the last second, or its diagonal grew/shrank by at least 0.25 |
| resting | it moved less than 0.05 of the diagonal and changed size by less than 0.10 |
| unread | its first second in view, before there's a second of motion history |

Between those thresholds the last reading holds, so a pet doesn't flicker between moving and resting. A detection overlapping a stronger detection of the other species (IoU at least 0.85) is dropped so one animal is not tracked as both cat and dog, and a track's motion history survives brief dropouts up to 0.5 s. Time out of view counts as nothing.

In the household, a pet profile has a name and a species. A segment goes to a pet automatically when the household has exactly one pet of that species. Otherwise it waits in **Pet time to assign** for the household to choose.

## The sample

The 10 clips in `SAMPLE` in `pet_check.py` were picked from the labels before any run: 5 medium and 5 hard. Together they cover what the merge criteria name: a pet alone, a person carrying a pet, two pets, and a pet leaving the view. Clips mainly about feeding or sleep are kept for Stages 9 and 10. The run took 13 minutes.

| Clip | Difficulty | What happens |
|---|---|---|
| 1479 | medium | A dog resting alone on grass |
| 1541 | medium | A black cat resting in a cat house |
| 1779 | medium | A cat moving as it plays with a string |
| 1657 | medium | A person carrying a small dog |
| 50663 | medium | A dog lying down, then standing and walking to its bowl |
| 10359 | hard | Two dogs: one on a lap, behind another resting in front |
| 100641 | hard | A second dog runs past in the foreground, hiding the first |
| 1212 | hard | A close-up dog chewing, then sinking out of the bottom of the frame |
| 3097 | hard | A puppy at night, filmed by a moving camera |
| 1537 | hard | A black cat on a white bed after a black fade-in |

## Results

**People are unchanged by pets.** I ran a two-person clip (Charades WLKEF) and the carried-dog clip (1657) with and without cat and dog in the detector's classes. Every part of both reports is identical apart from the pet section and timings: presence, tracks, postures, segments and TV watch time.

**Clips with one pet**, by what the pet was read as during each labeled state:

| Labeled | Seconds | Resting | Moving | Carried | Unread | Not tracked |
|---|---|---|---|---|---|---|
| Resting | 55.6 | **90%** | | 0.1% | 9% | 1% |
| Moving | 61.4 | 51% | **12%** | 9% | 9% | 19% |
| Carried | 17.5 | 92% | | **0%** | 3% | 5% |

The tracked pet's species was right 100% of the time in these clips.

What the numbers show:

- **Resting works.** Nearly all of the rest is the first second of each track, before a reading is possible.
- **Moving mostly reads resting.** Moving here only means the box's centre moving across the frame. A dog walking toward the camera (50663) grows its box without moving its centre, and a cat batting a string (1779) moves in place. In 1212, 11.8 s of the labeled moving is the dog out of view, which correctly counts nothing.
- **Carried failed on the close-up.** In 1657 the camera follows the person at chest height, and the dog hides most of the person, so the detector draws the person's box beside the dog: 23–30% of the dog lies inside it. In a spot check on 3 frames of 10362, which is not in the sample, the carrier is filmed from farther away and 100% of the dog is inside the person's box. A room camera sees people from a distance, more like 10362.
- **Carried can be false.** In 3097 a kneeling person's hands overlap the puppy for 6 s, which reads carried.

**Clips with two pets:**

- **10359:** each dog keeps one track and one segment for the whole clip. The lap dog reads carried for all 12.3 s, and the dog in front reads resting.
- **100641:** where the second dog runs past and hides the first, every segment ends. The first dog comes back under a new track ID with a new segment, so no activity is credited across the crossing. The household would see two segments to assign.

**A pet leaving the view** (1212) ends its track and segment, and nothing is counted while it is gone. A cat seen for 0.12 s and a dog seen for 0.04 s in other clips were false detections. Neither got a segment, so neither could be assigned.

## Limits

- **No household pet has been measured.** The merge criteria need recordings of the household's own pets, with pet assignments and human occupancy checked for each clip.
- **Moving in place isn't moving.** Playing, chewing or walking toward the camera reads resting. Counting pixel change inside the pet's box against the rest of the room, as the bed does in Stage 6, would likely catch it.
- **Carried relies on box geometry.** A person kneeling beside a pet can read as carrying it, and a close-up carry can be missed.

## Reproduce

```bash
python stage8_checks/pet_check.py --check   # rescore the saved readings, no models or videos
python stage8_checks/pet_check.py --run     # rerun the pipeline on the 10 sample clips (needs models; about 15 minutes on CPU)
```

`--run` saves every frame's pets, with their species, segment and reading, to `frames.json.gz`, and `--check` rescores them into `results.json`.
