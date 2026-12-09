# Stage 10 pet sleep check

Evaluates the readings under Stage 10 pet sleep (`pet_epochs`, `pet_sleep` and `household_pet_sleep` in `src/home_tower/pets.py`) on 10 Mixkit clips. The clips and labels are Stage 8's (`stage8_checks/labels.json`). They last 10–25 seconds, far too short for a 5-minute sleep onset, so this checks what each labeled second is read as, not sleep episodes. Sleep episodes are tested on hand-worked timelines in `tests/test_pet_sleep.py`.

## How pet sleep is read

Sleep is scored from Stage 8's activity intervals after the fact, the same way Stage 6 scores people, with times for pets:

- Time adds up into 30-second epochs. An epoch with 5 seconds of moving is **active**. Otherwise one with 5 seconds carried is **uncertain**, because a pet on a lap or in arms can't show its own movement. Otherwise it is **still**.
- An epoch observed for less than half its length is **uncovered**, so time out of view or hidden behind furniture adds no sleep.
- Sleep starts after **5 minutes** of still epochs, dated from when the stillness began.
- Up to **1 minute** of movement between sleep, such as changing position, stays sleep.
- Sleep less than **10 minutes** apart is one episode.

These are starting values for pets, not yet checked against a household. A pet's episodes come from the activity of its assigned segments, so a segment nobody assigned adds sleep to no pet. The preview lists each pet's episodes for the last 24 hours with time asleep, awake, uncertain and out of view.

## The sample

The 10 clips were picked from the labels before any run: 5 medium and 5 hard. Seven reuse Stage 8's saved readings, and `--run` reads the other three (4102, 4130, 50685) in 4 minutes.

| Clip | Difficulty | What happens |
|---|---|---|
| 4102 | medium | A cat asleep, eyes closed throughout |
| 4130 | medium | A dog asleep, eyes closed throughout |
| 1541 | medium | A cat resting awake in a cat house |
| 1479 | medium | A dog resting awake on grass |
| 1779 | medium | A cat playing with a string |
| 50685 | hard | A dog lying awake and panting |
| 1537 | hard | A black cat resting awake on a white bed after a black fade-in |
| 50663 | hard | A dog lying down, then getting up and walking to its bowl |
| 1212 | hard | A dog sinking out of the bottom of the frame |
| 100641 | hard | A resting dog hidden by a second dog running past |

## Results

What each labeled second was read as, for the pet the labels follow (the one tracked longest in the clip):

| Labeled | Seconds | Resting | Moving | Carried | Unread | Not tracked |
|---|---|---|---|---|---|---|
| Sleeping | 36.5 | **75%** | | | 24% | 1% |
| Resting awake | 75.1 | 82% | 0.2% | 0.1% | 16% | 2% |
| Moving | 37.4 | 55% | 3% | 0.5% | 11% | 32% |

What the numbers show:

- **Sleep and lying awake read the same.** Resting is the only reading that can become sleep. It covers 75% of labeled sleep, but also 82% of resting awake, including the panting dog in 50685. This is the known weakness of movement-based sleep estimates, the same as for people in Stage 6. Five minutes of lying awake would start a sleep episode.
- **Moving rarely blocks sleep.** Moving reads resting 55% of the time (Stage 8's moving-in-place issue), so play or chewing in place could count toward sleep. 32% of moving is out of view: the dog in 1212 leaves the frame, which correctly adds nothing.
- **The sleeping dog was seen as a cat and a dog at once.** In 4130 the detector found the albino dog as both a cat and a dog in the same place in 270 of 529 frames. The detector keeps both boxes because they're different classes, and the result:
  - the main track's species is "cat", and its segment ends almost every frame because the two boxes crowd each other;
  - the track briefly drops whenever the duplicate takes its match, and each drop clears its motion history, so it reads unread for another second (7.9 s in this clip). Most of the 24% unread during sleep comes from this.

## Limits

- **No real pet sleep has been measured.** The merge criteria need labeled household recordings of quiet wakefulness, sleep, changing position, leaving the bed and disappearing behind furniture.
- **One animal can be read as two species.** A cat or dog box that mostly overlaps a stronger box of the other species should be dropped. This is a Stage 8 fix.
- **A one-frame dropout costs a second of readings.** A pet's motion history should survive a dropout of a frame or two. This is also a Stage 8 fix.
- **Sleep needs a better stillness signal.** Box movement can't see breathing or small movements. Counting pixel change inside the pet's box against the room, as Stage 6 does for the bed, could separate a panting or alert pet from a sleeping one.

## Reproduce

```bash
python stage10_checks/pet_sleep_check.py --check   # rescore the saved readings, no models or videos
python stage10_checks/pet_sleep_check.py --run     # rerun the 3 clips Stage 8 didn't read (needs models; about 4 minutes on CPU)
```

`--check` reads this folder's `frames.json.gz` and Stage 8's `stage8_checks/frames.json.gz`, and writes `results.json`.
