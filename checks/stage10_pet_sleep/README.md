# Stage 10 pet sleep check

Evaluates the readings under Stage 10 pet sleep (`pet_epochs`, `pet_sleep` and `household_pet_sleep` in `src/home_tower/pets.py`) on 10 Mixkit clips. The clips and labels are Stage 8's (`checks/stage08_pets/labels.json`). They last 10–25 seconds, far too short for a 5-minute sleep onset, so this checks what each labeled second is read as, not sleep episodes. Sleep episodes are tested on hand-worked timelines in `tests/test_pet_sleep.py`.

## How pet sleep is read

Sleep is scored from Stage 8's activity intervals after the fact, the same way Stage 6 scores people, with times for pets:

- Time adds up into 30-second epochs. An epoch with 5 seconds of moving is **active**. Otherwise one with 5 seconds carried is **uncertain**, because a pet on a lap or in arms can't show its own movement. Otherwise it is **still** when the pet read still for at least as long as it read resting or moving, and **active** when it didn't: a pet lying awake with its head or breathing moving reads resting (Stage 8), and resting is awake.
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

What each labeled second is read as, for the pet the labels follow (the one tracked longest in the clip):

| Labeled | Seconds | Still | Resting | Moving | Unread | Not tracked |
|---|---|---|---|---|---|---|
| Sleeping | 36.5 | **95%** | | | 6% | |
| Resting awake | 75.1 | **17%** | 60% | 14% | 8% | 2% |
| Moving | 37.4 | | 5% | **59%** | 5% | 31% |

Before body speed was measured, resting was the reading that could become sleep, and it covered 95% of labeled sleep, 85% of resting awake and 55% of moving.

What the numbers show:

- **Sleep reads still, and most lying awake no longer does.** Still is the only reading that can become sleep. The panting dog in 50685 and the dog awake on grass in 1479 read resting throughout. The 17% is a black cat lying motionless on a bed (1537).
- **Moving now blocks sleep.** Play and chewing in place read moving. 31% of moving is out of view: the dog in 1212 leaves the frame, which correctly adds nothing.
- **These clips chose the speeds, so they flatter them.** On Stage 8's 13 held-out clips, which had no part in it, sleep reads still **60%** of the time and lying awake **44%**; with the one drifting-camera clip left out, sleep reads still 75%. See [the held-out results](../stage08_pets/README.md#held-out-clips). Before, the two were 92% and 95% there, so the gap is real but much smaller than the table above suggests.
- **Duplicate cat/dog detections on one animal are suppressed.** In 4130 the detector still predicted both classes at the same place, and dropping the weaker overlapping box (IoU at least 0.85) prevented track dropouts and segment splits.

## Limits

- **No real pet sleep has been measured.** The merge criteria need labeled household recordings of quiet wakefulness, sleep, changing position, leaving the bed and disappearing behind furniture.
- **A pet lying awake without moving still reads as asleep.** Movement is all that is measured, so five motionless minutes awake start a sleep episode.
- **Sleep filmed close up can read as awake.** Breathing fills more of a close-up, and a camera that moves with little room around the pet can't be told from the pet moving. A fixed room camera sees pets from farther away; no such recording has been measured.

## Reproduce

```bash
python checks/stage10_pet_sleep/pet_sleep_check.py --check   # rescore the saved readings, no models or videos
python checks/stage10_pet_sleep/pet_sleep_check.py --run     # rerun the 3 clips Stage 8 didn't read (needs models; about 4 minutes on CPU)
```

`--check` reads this folder's `frames.json.gz` and Stage 8's `checks/stage08_pets/frames.json.gz`, and writes `results.json`.
