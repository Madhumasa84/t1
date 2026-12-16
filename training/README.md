# Training the action embedding

Home Tower recognizes actions by comparing a 256-number ST-GCN++ embedding of a person's movement with the
embeddings of a few demonstrations ([docs/action-learning.md](../docs/action-learning.md)). The embedding it ships
with was trained on NTU RGB+D 60, filmed at 30 frames a second from the front. This directory fine-tunes that network
so the embedding suits what Home Tower does with it: learning an action from a few examples, rejecting unknown
movement, and reading poses from a 3 to 5 frames-a-second home camera.

It stands alone: nothing here imports Home Tower, so the directory can be uploaded to Kaggle by itself. It needs only
`torch` (2.5 or newer) and `numpy`. `tests/test_training.py` in the repository holds the two together: the same network and parameter
names, the same preprocessing, and a checkpoint that goes from here into Home Tower.

What it has to fix is measured in [checks/stage13_actions](../checks/stage13_actions/README.md): with the shipped
embedding, unknown movement of people in another home is hardly told from taught actions (AUROC 0.67 to 0.75, a
third of it accepted), and standing up and lying down are hardly recognized. So the numbers to watch from a run are
the unknown-action AUROC and acceptance on people and actions that were not trained on, before the accuracy.

**Nothing has been trained yet.** The pipeline has run end to end only on made-up clips (`configs/smoke.json`, a few
seconds on a CPU), which shows that it runs, not that it works. Every number about the result has to come from a
Kaggle run. The time estimates below are guesses until the first epoch prints its `clips_per_second`.

## Running on Kaggle

In a notebook with a T4 GPU and Internet switched on, with this directory attached as a dataset or the repository
cloned:

```
!python kaggle_run.py --work /kaggle/working                 # data, stage 1, stage 2, test metrics, export
!python kaggle_run.py --work /kaggle/working --steps style   # the style head, in a later session
```

Nothing is downloaded or converted twice, and training goes on from `last.pt`, so an interrupted session is
continued by running the same command again with `/kaggle/working` restored. Training stops by itself before
`train.max_hours` (8 for stage 2), inside Kaggle's 12-hour session: `train.py` then exits with status 3 instead of
0, and `kaggle_run.py` ends there, saying which stage is unfinished, rather than going on to the steps that need it.
One T4 is used; the second is left idle.

To run a step by hand, from the directory that holds `data/`, `weights/` and `runs/`:

```
python train.py configs/ntu120_frozen.json
python train.py configs/ntu120_partial.json --set train.max_hours=4
python evaluate.py runs/ntu120_partial --part test
python export.py runs/ntu120_partial --name stgcnpp-hometower-ntu120 --onnx
```

`python train.py configs/smoke.json` checks an installation in seconds.

## What is trained

| Config | What learns | Losses |
|---|---|---|
| `ntu120_frozen.json` | The NTU60 backbone is frozen; a new classifier and the contrastive projection learn. | classification, supervised contrastive |
| `ntu120_partial.json` | From stage 1's best epoch, the last 3 of the 10 backbone blocks learn too. Earlier blocks, and their batch-norm statistics, stay as pretrained. | classification, supervised contrastive, few-shot episodes |
| `home_partial.json` | As stage 2, with Toyota Smarthome added for the home actions NTU lacks. | the same |
| `style_ntu120.json` | A style head on a fully frozen backbone. | supervised contrastive over people, within one action |

- **Pretrained checkpoint loading** (`model.load_pretrained`): MMAction2's and PYSKL's ST-GCN++ checkpoints, whose
  classifier is named differently, and this directory's own runs. Every backbone parameter must match by name and
  shape; 25-joint 3D checkpoints are refused.
- **Supervised contrastive learning** (`losses.supervised_contrastive`): on a projection that is thrown away
  afterwards, with two differently augmented views of each clip in stage 2.
- **Few-shot episodes** (`losses.episode`): each batch is 16 classes with 4 clips each; the first 2 of each class
  are its demonstrations and the others must be nearest, by cosine, to their own class. This is applied to the
  256-number embedding itself, since that is what Home Tower compares.
- **Temporal speed** (`augment.speed`, 0.7 to 1.4 times) and a random part of the clip (`crop`, 60 to 100%), so an
  action is known at other speeds and when only part of it was seen.
- **Low frame rate** (`augment.low_fps`): half the clips are reduced to what a 3 to 5 frames-a-second camera would
  have seen, at uneven intervals with 5% of frames lost, then interpolated back to 30 Hz exactly as Home Tower does
  (never across a gap longer than 0.6 s). Validation reports every measure at full rate and at 4 frames a second.
- **The best epoch** (`train.selection_score`) is chosen on validation people at 4 frames a second, by something the
  stage changes: few-shot accuracy on the held-back validation classes when backbone blocks learn, and the
  classifier's accuracy in stage 1, where the frozen backbone's embedding, and with it every few-shot measure, is
  the same in every epoch. Of epochs that tie, the later is kept.
- **Joint masking and confidence** (`augment.mask`, `confidence`, `joint_noise`): for a stretch of the clip a limb,
  or one to four joints, lose their confidence and drift, as a pose model reports a hidden joint; all confidences are
  scaled and jittered, and position noise grows as confidence falls. HRNet's scores on NTU are higher and steadier
  than YOLO11n-pose's in a living room.
- **The person's size and place** are removed the way Home Tower's `stgcn.prepare` removes them, with the size
  varied by ±12% and the detector's box, which the datasets lack, drawn from the range measured on Home Tower's own
  poses (box height 1.12 to 1.6 times the joints' span).
- **Subject-disjoint parts** (`data.split_subjects`): a config lists the people it trains on and the people it
  validates on; everyone else is test, so a person nobody listed can't be trained on. A subject in two lists, or one
  that isn't in the data, stops the run.
- **Held-back classes**: `validation_novel_classes` and `novel_classes` never train, whoever performs them. They
  measure what Home Tower needs most: teaching an action the network never saw from 3 examples, and rejecting the
  ones that weren't taught. All 18 are classes NTU60 lacks, so the NTU60 starting checkpoint never saw them either.
  (PYSKL's NTU120 checkpoints did see them, which is why they aren't the starting point.)
- **Style** (`model.StyleHead`): see below.

`evaluate.py` reports, for people never trained on: the classifier's accuracy on known classes; few-shot accuracy,
unknown-action AUROC and the share of taught clips accepted at 5% false acceptance, computed as Home Tower decides
(mean cosine distance to the 3 nearest demonstrations, demonstrations by one group of people and queries by
another); and the same at 4 frames a second. For a style run it reports style consistency alone: that run's
backbone is the action run's, where the action measures are.

## Style

The style head reads pooled features from blocks 4, 7 and 10 of the frozen backbone together with the action's label,
and is trained so that two performances of an action by one person are closer than performances of that action by
different people. The backbone gets no gradient from it: recognizing an action and describing how it was done stay
separate, and a run's exported action checkpoint is the same with or without a style head.

`evaluate.py` measures it on test people, over pairs of clips of the same action from **different recording
setups**: the AUROC of same-person against different-person pairs, and how often the most similar clip from another
setup is the same person's. The second number says how much a style vector identifies someone. Home Tower uses style
only to describe a consenting profile's own movement, and never to decide who a person is; nothing in this directory
or in the product assigns identity from it. Clips are neither mirrored nor sped up for style, since handedness and
speed are style.

Only NTU RGB+D has enough labelled people for this (106, each repeating every action in several setups). Toyota
Smarthome has 18 people and the fall datasets 4 to 10, which is enough to test with, not to train on.

## Datasets

All skeletons are 2D COCO-17 (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles), the layout and order
of YOLO11n-pose, so nothing is remapped except where noted. Access and licences were checked on 2026-12-12; read
each licence yourself before downloading, since whether your use qualifies is your decision.

| Dataset | Skeletons | Size | Licence | Status here |
|---|---|---|---|---|
| NTU RGB+D 120 | HRNet COCO-17, `ntu120_2d.pkl` from OpenMMLab | 1.24 GB | Academic, non-commercial research only; no redistribution | Main training set; `kaggle_run.py` downloads it |
| Toyota Smarthome | 13 LCRNet joints, refined, one JSON per clip | 2.17 GB zip | "Academic research only" | Optional (`home_partial.json`); download by hand |
| GMDCSA24 | none published; Home Tower's own YOLO poses | 1.1 GB video | MIT (videos); OmniFall labels CC BY-NC-SA 4.0 | Development and evaluation in `checks/stage13_actions`, not training |
| CAUCAFall | none used; Home Tower's own YOLO poses | 135 MB of video used | CC BY 4.0; OmniFall labels CC BY-NC-SA 4.0 | Held-out evaluation only |
| Charades | none exist | 16 GB video | Academic or non-profit; no redistribution | Not used |

### NTU RGB+D 120

- **Access**: `https://download.openmmlab.com/mmaction/v1.0/skeleton/data/ntu120_2d.pkl` (1,238,461,428 bytes) is
  public. It is the same file as PYSKL's `ntu120_hrnet.pkl`. NTU60's is `ntu60_2d.pkl` (705 MB). No Kaggle copy of
  the NTU120 file was found, so the notebook downloads it.
- **Licence**: the ROSE Lab's terms apply to the skeletons as a derivative: "released for academic research only,
  and are free to researchers from educational or research institutes for non-commercial purposes"; redistribution,
  derived datasets for public release and commercial use need the lab's permission. Access to the original data asks
  for an institutional address. A network trained on it carries the same question for commercial use.
- **Layout**: a pickle `{"split": {...}, "annotations": [...]}`; each annotation has `frame_dir`, `label`,
  `total_frames`, `keypoint` float16 (people, frames, 17, 2) in pixels of 1920 x 1080, and `keypoint_score`
  (people, frames, 17). 30 frames a second. `convert.py` keeps the best-seen person.
- **Labels**: 120 classes; names from PYSKL's `nturgbd_120.txt`, which `kaggle_run.py` takes at a fixed commit and
  checks by SHA-256, since the configs name classes by its spellings. `convert.py` drops the 26 two-person classes
  (A50 to A60 and A106 to A120), leaving 94. Useful at home: drink water, eat meal/snack, pickup, sitting down,
  standing up, falling, staggering, squat down, and the touch-head/chest/back/neck group. There is **no lying down
  and no one-person walking**.
- **Subjects**: `frame_dir` is `SsssCcccPpppRrrrAaaa`; the subject is `Pppp` (106 people) and the setup `Ssss` is
  used as the session. The configs train on 44 of the official cross-subject training people, validate on 9 of
  them (91 to 103), and test on the official 53 cross-subject test people. The NTU60 starting checkpoint was trained
  on 20 of the training people and on none of the test people.
- A pickle runs code when loaded. Load only the file from `download.openmmlab.com`.

### Toyota Smarthome

- **Access**: the refined skeletons are a public Google Drive file linked from
  `https://github.com/YangDi666/SSTA-PRS` (file id `1tJuGEZGgADgjinN7oT2qEMAeKi9CRj8E`, `smarthome_skeletons.zip`,
  2,167,919,109 bytes). The videos need a request form; the skeletons don't. No Kaggle copy was found.
- **Licence**: "The dataset is provided for academic research only." The licence PDF itself was not opened.
- **Layout**: `<Activity>_pNN_rNN_vNN_cNN_pose3d.json` with `{"njts": 13, "frames": [[{"pose2d": [13 x, then 13 y],
  "pose3d": [...]}]]}`, 640 x 480 at 20 frames a second, no confidences. Joint order: right and left ankle, knee,
  hip, wrist, elbow, shoulder, then head. `convert.py` maps the 12 limb joints to COCO, the head to the nose, and
  puts the eyes and ears at the head with confidence 0.
- **Labels**: 31 activities, from the file name. Those that matter here: Sitdown, Getup, Laydown, Walk, Enter,
  Leave, Drink.\*, Eat.\*, Takepills, WatchTV. `home_partial.json` merges Sitdown, Getup, Drink.\* and Eat.\* with
  NTU's classes and adds Laydown and Walk. The names are those of UNIK's class list for this dataset; a label-map
  entry that matches no class in the data stops the run, so a misspelt name can't silently leave two classes apart.
- **Subjects**: `pNN`, 18 people; the cross-subject training people are 3, 4, 6, 7, 9, 12, 13, 15, 17, 19 and 25.
  The config trains on nine of them, validates on 19 and 25, and tests on the rest. Sessions are `rNN` and `vNN`.

To use it: download the zip, run `python convert.py smarthome smarthome_skeletons.zip data/smarthome.npz`, then
`python train.py configs/home_partial.json`.

### GMDCSA24, CAUCAFall and the other fall datasets

GMDCSA24 (4 people, 160 clips, MIT) and CAUCAFall (10 people, 100 clips, CC BY 4.0) publish videos, not skeletons;
their timed labels come from OmniFall (`simplexsigil2/omnifall` on Hugging Face, CC BY-NC-SA 4.0, labels only).
Home Tower's checks extract poses from them with its own pose model, which makes them the only data here with the
product's real pose noise. They are kept for evaluation: GMDCSA24 people 1 to 3 choose Home Tower's settings, and
person 4 and all of CAUCAFall test them (`checks/stage13_actions`). Training on them would leave nothing in-domain
to test with. A third-party COCO-17 export of CAUCAFall exists on Hugging Face (`khoadole/CAUCAFall-17-keypoints`)
without confidences or a stated pose model; it isn't used.

### Charades

No pre-extracted skeletons were found (not among MMAction2's or PYSKL's, nor on Hugging Face). Using it would mean
running pose estimation over 16 GB of video (the 480p set, 9,848 clips, 157 mostly object-centred classes, several
people and actions per clip), and its licence allows neither for-profit use nor passing the data on. It has subject
identifiers (267 people, training and test disjoint) and timed labels, so it could be added later; it isn't worth
its cost now.

## Using a trained checkpoint in Home Tower

`export.py` writes `<name>.pth` with MMAction2's parameter names and `<name>.json` with its SHA-256. Home Tower
refuses checkpoints it doesn't know, so:

1. Put the file in `../weights/stgcnpp/` and add its SHA-256 to `KNOWN_CHECKPOINTS` in `src/home_tower/stgcn.py`,
   with a new encoder version so stored demonstrations are encoded again.
2. Choose the rejection threshold again on development people with `checks/stage13_actions/action_eval.py`: a new
   embedding has its own distances.
3. Compare with the current checkpoint on the same held-out clips before switching. A better NTU number is not yet a
   better Home Tower.
