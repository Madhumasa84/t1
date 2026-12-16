"""Download CAUCAFall's 100 videos and write the clip table the pose cache reads.

    .venv/bin/python checks/stage13_actions/fetch_caucafall.py

CAUCAFall (Eraso Guerrero et al., Universidad del Cauca; Mendeley Data 10.17632/7w7fccy7ky, CC BY 4.0) shows ten people
in one home, each in ten recordings: five kinds of fall and walking, hopping, picking up an object, sitting down and
kneeling. Only each recording's .avi is fetched (about 200 MB of the dataset's frames and labels), through Mendeley
Data's public API, into videos/caucafall/, which stays out of Git. caucafall_clips.json records each file's SHA-256,
size and frame rate under the path OmniFall's labels use for it (adl/SitDownS3), so that

    .venv/bin/python checks/stage02_sitting/pose_cache.py ../stage13_actions/caucafall_clips.json --name caucafall

runs every clip through the saved-video pipeline. Nobody in CAUCAFall is in GMDCSA24: it is the fresh held-out set of
the Stage 13 check, and nothing was chosen on it.
"""

import hashlib
import json
from pathlib import Path
import urllib.request

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
API = "https://data.mendeley.com/public-api/datasets/7w7fccy7ky"
VERSION = 4
VIDEOS = ROOT / "videos" / "caucafall"
TABLE = HERE / "caucafall_clips.json"
# OmniFall's folder for each recording, by the start of its file name.
GROUPS = (("FallBackwards", "backwards"), ("FallForward", "forward"), ("Fall", "side"), ("", "adl"))


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def main():
    folders = json.loads(get(f"{API}/folders/{VERSION}"))
    parents = {folder.get("parent_id") for folder in folders}
    names = {folder["id"]: folder["name"] for folder in folders}
    clips = {}
    leaves = [folder for folder in folders if folder["id"] not in parents]  # one per subject and activity
    for folder in sorted(leaves, key=lambda folder: (names[folder["parent_id"]], folder["name"])):
        files = json.loads(get(f"{API}/files?folder_id={folder['id']}&version={VERSION}"))
        for file in files:
            if not file["filename"].endswith(".avi"):
                continue
            target = VIDEOS / names[folder["parent_id"]] / file["filename"]
            expected = file["content_details"]["sha256_hash"]
            if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(get(file["content_details"]["download_url"]))
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != expected:
                raise SystemExit(f"{target}: SHA-256 differs from Mendeley Data's")
            capture = cv2.VideoCapture(str(target))
            stem = target.stem
            group = next(folder_name for prefix, folder_name in GROUPS if stem.startswith(prefix))
            clips[f"{group}/{stem}"] = {
                "path": str(target.relative_to(ROOT)), "sha256": digest, "subject": stem.rsplit("S", 1)[1],
                "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), "fps": round(capture.get(cv2.CAP_PROP_FPS), 3),
                "size": [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]}
            capture.release()
            print(f"{group}/{stem}: {clips[f'{group}/{stem}']['frames']} frames", flush=True)
    TABLE.write_text(json.dumps({
        "_note": "CAUCAFall videos (Mendeley Data 10.17632/7w7fccy7ky, version 4, CC BY 4.0), keyed by OmniFall's path. "
                 "Written by fetch_caucafall.py before any model ran.",
        "clips": dict(sorted(clips.items()))}, indent=1) + "\n")
    print(f"{len(clips)} clips, {sum(clip['frames'] for clip in clips.values())} frames")


if __name__ == "__main__":
    main()
