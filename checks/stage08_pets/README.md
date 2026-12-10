# Stage 8 pet check

Evaluates Stage 8 pet activity (`src/home_tower/pets.py`) on 10 Mixkit clips of cats and dogs, labeled by hand in `labels.json`, and on 13 more held out to test it. Each clip is saved under `videos/stage8-mixkit/` with its sha256, source page and the Mixkit Free License.

## How a pet is read

The detector looks for cats and dogs beside people and furniture. Pets go to their own ByteTrack tracker, so a pet never changes people's tracks, presence or timers. A cat or dog inside the TV box is dropped, the same as an actor on screen.

Each pet track is split into segments the same way people's tracks are: a segment ends where two pets crowd each other, or when the pet leaves the view or coverage ends. Activity belongs to one pet only within a segment.

Two things are measured for each pet over the last second:

- **Box travel:** how far its box centre moved, and how much its box grew or shrank, as a share of the box diagonal. This is the pet crossing the room.
- **Body speed:** how fast the picture inside its box is moving, from dense optical flow between frames 0.2 s apart, in box diagonals per second. The room's own movement (the median flow outside every pet box) is taken off first, so a camera that shakes or pans doesn't read as the pet moving. This is the pet moving where it is: playing, chewing, grooming, turning its head, or only breathing.

Each observation then reads each pet as:

| Reading | When |
|---|---|
| carried | at least 60% of its box lies inside a person box: held, or on a lap |
| moving | its box travelled (centre at least 0.15 of the diagonal, or size changed by at least 0.25), or its body moves at 0.05 diagonals a second or more |
| resting | its body moves under 0.03 diagonals a second: lying or sitting, awake enough to look around |
| still | its body moves under 0.0075 diagonals a second and its box is at rest: motionless, as in sleep |
| unread | its first second in view, before there's a second of motion history |

Between those speeds the last reading holds, so a pet doesn't flicker between readings. Only `still` time can become sleep (Stage 10), and a pet whose box is travelling can't start a bowl visit (Stage 9); a pet moving in place at the bowl is eating, so it can. A detection overlapping a stronger detection of the other species (IoU at least 0.85) is dropped so one animal is not tracked as both cat and dog, and a track's motion history survives brief dropouts up to 0.5 s. Time out of view counts as nothing.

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

**Clips with one pet**, by what the pet was read as during each labeled state. "Before" is the reading from box travel alone:

| Labeled | Seconds | Moving | Resting | Still | Carried | Unread | Not tracked |
|---|---|---|---|---|---|---|---|
| Moving | 61.4 | 12% → **56%** | 51% → 7% | | 9% | 8% | 19% |
| Resting | 55.6 | 0% → 13% | 90% → 63% | 16% | 0.1% | 7% | 1% |
| Carried | 17.5 | | 92% → 85% | | **0%** | 11% | 5% |

The tracked pet's species was right 100% of the time in these clips.

What the numbers show:

- **Moving in place now reads moving.** The cat batting a string (1779) reads moving for 12.3 of 14.0 s, the dog walking toward the camera and then eating (50663) for all 11.6 s, and the puppy at night (3097) for 12.4 s. The 19% not tracked is the dog in 1212 out of view, which correctly counts nothing.
- **Resting is resting or still 78% of the time.** The 13% read as moving is a close-up dog chewing (1212, labeled resting before it sinks out of view) and a cat filmed by an unsteady hand (1541).
- **Carried failed on the close-up.** In 1657 the camera follows the person at chest height, and the dog hides most of the person, so the detector draws the person's box beside the dog: 23–30% of the dog lies inside it. In a spot check on 3 frames of 10362, which is not in the sample, the carrier is filmed from farther away and 100% of the dog is inside the person's box. A room camera sees people from a distance, more like 10362.
- **Carried can be false.** In 3097 a kneeling person's hands overlap the puppy for 5 s, which reads carried.

### Held-out clips

The speeds above were chosen on these 10 clips, so they can't also test them. `holdout_labels.json` has 13 more Mixkit clips (`videos/stage8-holdout/`), fetched and labeled by eye after the speeds were settled and before any of them was read: 3 with a pet asleep, 6 with a pet lying or sitting awake, 6 with a pet playing. "Before" is the same saved boxes replayed through box travel alone.

| Labeled | Seconds | Moving | Resting | Still | Unread or not tracked |
|---|---|---|---|---|---|
| Moving | 90.0 | 30% → **71%** | 58% → 15% | 2% | 12% (3% read carried) |
| Resting awake | 79.7 | 0% → 4% | 95% → 47% | **44%** | 5% |
| Sleeping | 40.3 | 0% → 3% | 92% → 29% | **60%** | 7% |

- **Moving holds up:** 71% on clips that had no part in choosing the speeds, against 30% for box travel alone.
- **Still doesn't separate sleep from lying awake as well as it did on the clips the speeds were chosen on** (95% against 17% in [Stage 10's check](../stage10_pet_sleep/README.md); 60% against 44% here). Two clips explain most of it. In 7054 a cat lies awake without moving for 20 seconds: nothing in the picture tells it from sleep. In 32319 the camera drifts across a sleeping kitten that fills the frame, at about 10 pixels a second, so there is too little room around it to measure the camera's own movement, and the kitten reads resting. On the two sleeping clips with a steady camera, sleep reads still 75% of the time. The awake pets that do move — a panting dog (1548, 50665), a cat turning its head (1535) — read resting, not still.

**Clips with two pets:**

- **10359:** each dog keeps one track and one segment for the whole clip. The lap dog reads carried for all 12.3 s, and the dog in front reads resting.
- **100641:** where the second dog runs past and hides the first, every segment ends. The first dog comes back under a new track ID with a new segment, so no activity is credited across the crossing. The household would see two segments to assign.

**A pet leaving the view** (1212) ends its track and segment, and nothing is counted while it is gone. A cat seen for 0.12 s and a dog seen for 0.04 s in other clips were false detections. Neither got a segment, so neither could be assigned.

## Limits

- **No household pet has been measured.** The merge criteria need recordings of the household's own pets, with pet assignments and human occupancy checked for each clip.
- **A pet lying awake and motionless reads still**, the same as one asleep. Nothing but movement is measured.
- **Body speed needs a steady camera with room around the pet.** A fixed home camera has both; a hand-held close-up doesn't, and reads a motionless pet as resting or moving.
- **Carried relies on box geometry.** A person kneeling beside a pet can read as carrying it, and a close-up carry can be missed.

## Reproduce

```bash
python checks/stage08_pets/pet_check.py --check   # rescore the saved readings, no models or videos
python checks/stage08_pets/pet_check.py --run     # rerun the pipeline on the 10 sample clips (needs models; about 15 minutes on CPU)
python checks/stage08_pets/pet_check.py --check --holdout   # the same two, on the 13 held-out clips
python checks/stage08_pets/pet_check.py --run --holdout
```

`--run` saves every frame's pets, with their species, segment, reading and body speed, to `frames.json.gz`, and `--check` rescores them into `results.json` (`holdout_frames.json.gz` and `holdout_results.json` with `--holdout`).
