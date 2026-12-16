"""Turn a dataset's own skeleton files into the clip sets data.py reads.

    python convert.py ntu ntu120_2d.pkl ntu120.npz --labels nturgbd_120.txt
    python convert.py smarthome smarthome_skeletons.zip smarthome.npz

ntu reads MMAction2's / PYSKL's 2D skeleton pickle of NTU RGB+D 60 or 120 (HRNet, COCO-17, pixels of 1920 x 1080 at
30 frames a second). The file is a Python pickle, which runs code when loaded: use only the file from
download.openmmlab.com. Two-person classes are left out, as Home Tower embeds one person at a time.

smarthome reads Toyota Smarthome's refined skeletons (one JSON per clip, 13 LCRNet joints at 20 frames a second),
mapping the 12 limb joints to COCO-17 and the head to the nose; eyes and ears, which that skeleton lacks, sit at the
head with confidence 0.
"""

import argparse
import json
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np

import data

NTU_FPS, SMARTHOME_FPS = 30.0, 20.0
# NTU's two-person classes, 0-based: A50-A60 and A106-A120.
NTU_MUTUAL = set(range(49, 60)) | set(range(105, 120))
NTU_NAME = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")
# LCRNet-13 order: right and left ankle, knee, hip, wrist, elbow, shoulder, then the head. COCO-17 index of each.
LCRNET_TO_COCO = (16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 0)
SMARTHOME_NAME = re.compile(r"(?P<action>.+)_p(?P<subject>\d+)_r(?P<run>\d+)_v(?P<video>\d+)_c(?P<camera>\d+)")


def ntu(source, labels_file, keep_mutual=False):
    names = [line.strip() for line in Path(labels_file).read_text().splitlines() if line.strip()]
    with open(source, "rb") as handle:
        annotations = pickle.load(handle)["annotations"]
    keypoints, scores, labels, subjects, sessions, clip_names = [], [], [], [], [], []
    for item in annotations:
        label = int(item["label"])
        match = NTU_NAME.search(item["frame_dir"])
        if match is None or label >= len(names) or (label in NTU_MUTUAL and not keep_mutual):
            continue
        setup, camera, person, replication, _ = match.groups()
        score = np.asarray(item["keypoint_score"], dtype=np.float32)  # (M, T, 17)
        main = int(score.sum(axis=(1, 2)).argmax())  # the person seen best; a second one is usually a false detection
        keypoints.append(np.asarray(item["keypoint"][main], dtype=np.float32))
        scores.append(score[main])
        labels.append(label)
        subjects.append(f"ntu:{person}")
        sessions.append(f"S{setup}")  # a setup is one recording occasion: its own place, camera height and distance
        clip_names.append(item["frame_dir"])
    classes = [f"ntu:{name}" for name in names]
    return keypoints, scores, labels, classes, subjects, sessions, [NTU_FPS] * len(labels), clip_names


def smarthome(source):
    keypoints, scores, labels, subjects, sessions, clip_names, actions = [], [], [], [], [], [], []
    with zipfile.ZipFile(source) as archive:
        for entry in sorted(archive.namelist()):
            match = SMARTHOME_NAME.match(Path(entry).name)
            if match is None or not entry.endswith(".json"):
                continue
            frames = json.loads(archive.read(entry))["frames"]
            keypoint = np.zeros((len(frames), data.NUM_JOINTS, 2), dtype=np.float32)
            score = np.zeros((len(frames), data.NUM_JOINTS), dtype=np.float32)
            for index, people in enumerate(frames):
                if not people:
                    continue  # nobody found in this frame: every confidence stays 0
                pose = np.asarray(people[0]["pose2d"], dtype=np.float32).reshape(2, 13).T
                keypoint[index, LCRNET_TO_COCO] = pose
                score[index, LCRNET_TO_COCO] = 1.0
                keypoint[index, 1:5] = pose[12]
            if (score.sum(axis=1) > 0).sum() < 2:
                continue
            keypoints.append(keypoint)
            scores.append(score)
            actions.append(match["action"])
            subjects.append(f"smarthome:p{int(match['subject']):02d}")
            sessions.append(f"r{match['run']}v{match['video']}")
            clip_names.append(Path(entry).stem)
    names = sorted(set(actions))
    labels = [names.index(action) for action in actions]
    classes = [f"smarthome:{name}" for name in names]
    return keypoints, scores, labels, classes, subjects, sessions, [SMARTHOME_FPS] * len(labels), clip_names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("ntu", "smarthome"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--labels", type=Path, help="ntu: the label list, one name per line (nturgbd_120.txt)")
    parser.add_argument("--keep-mutual", action="store_true", help="ntu: keep the two-person classes")
    args = parser.parse_args()
    if args.dataset == "ntu":
        if args.labels is None:
            parser.error("ntu needs --labels")
        converted = ntu(args.source, args.labels, args.keep_mutual)
    else:
        converted = smarthome(args.source)
    data.save(args.output, *converted)
    labels, classes, subjects = converted[2], converted[3], converted[4]
    print(f"{args.output}: {len(labels)} clips, {len(set(labels))} of {len(classes)} classes, "
          f"{len(set(subjects))} subjects, {sum(len(item) for item in converted[0])} frames")


if __name__ == "__main__":
    main()
