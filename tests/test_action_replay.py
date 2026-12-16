"""Saved-video replay recognizes taught actions with the live path's tracker, the same way every run."""

import json
import sys

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from home_tower import action_store, actions
from home_tower import compare_video as video
from home_tower.household import Household
from home_tower.presence import PresenceHistory
from skeletons import box_of, squat, wave, window

FPS = 10


def taught_history(path):
    history = PresenceHistory(path)
    store = action_store.ActionStore(Household(history))
    for name, movement in (("wave", wave), ("squat", squat)):
        action = store.create_action(name)
        for speed in (1.0, 1.1, 1.2):
            store.add_demonstration(action, window(movement, 2.0, speed=speed), None, None, "replay", approved=True)
    history.db.close()


def fake_recording(monkeypatch, movements):
    """A 640x480 recording at FPS whose one person performs movements [(function, seconds)] in turn."""
    script = []
    for movement, seconds in movements:
        start = len(script) / FPS
        script += [(movement, start)] * int(seconds * FPS)
    frame = np.full((480, 640, 3), 90, np.uint8)
    state = {"index": -1}

    class Recording:
        def isOpened(self):
            return True

        def read(self):
            state["index"] += 1
            return state["index"] < len(script), frame

        def get(self, prop):
            return FPS if prop == video.cv2.CAP_PROP_FPS else state["index"] * 1000 / FPS

        def set(self, *args):
            pass

        def release(self):
            pass

    def predict(model, image, *args):
        movement, start = script[state["index"]]
        joints = movement(state["index"] / FPS - start).astype(np.float32)
        box = box_of(joints)
        return Results(image, path="clip.jpg", names={0: "person"},
                       boxes=torch.tensor([box + [.9, 0]], dtype=torch.float32),
                       keypoints=torch.from_numpy(joints[None]) if model == "pose" else None,
                       speed={"inference": 1})

    monkeypatch.setattr(video.cv2, "VideoCapture", lambda source: Recording())
    monkeypatch.setattr(video, "predict_frame", predict)
    return state


def replay(tmp_path, monkeypatch, library, name):
    fake_recording(monkeypatch, [(wave, 4.0), (squat, 4.0)])
    source = tmp_path / f"{name}.mp4"
    source.write_bytes(b"")
    output = tmp_path / "out"
    output.mkdir(exist_ok=True)
    models = [(video.POSE_GATE_MODEL, "detector", [0]), (video.MODELS[-1], "pose", [0])]
    video.compare(source, output, models, pipeline=True, action_library=library)
    return json.loads((output / f"{name}_scores.json").read_text())


def test_replay_reads_taught_actions_deterministically(tmp_path, monkeypatch):
    path = tmp_path / "history.sqlite3"
    taught_history(path)
    library, incompatible = action_store.read_only_library(path, actions.FeatureEncoder())
    first = replay(tmp_path, monkeypatch, library, "first")
    second = replay(tmp_path, monkeypatch, library, "second")
    assert first["actions"] == second["actions"]
    report = first["actions"]
    assert report["encoder"] == "motion-features/2" and report["known_actions"] == ["squat", "wave"]
    recognized = [item for item in report["intervals"] if item["state"] == "recognized"]
    assert [item["action"] for item in recognized] == ["wave", "squat"]
    assert recognized[0]["end_seconds"] <= recognized[1]["start_seconds"]
    assert recognized[-1]["complete"] is False  # still squatting when the recording ended
    assert recognized[0]["style"] is not None


def test_replay_without_actions_reports_as_before(tmp_path, monkeypatch):
    report = replay(tmp_path, monkeypatch, None, "plain")
    assert "actions" not in report


def test_replay_refuses_a_history_with_nothing_taught(tmp_path, monkeypatch):
    path = tmp_path / "empty.sqlite3"
    history = PresenceHistory(path)
    action_store.ActionStore(Household(history))
    history.db.close()
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    monkeypatch.setattr(video, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(video, "load_models", lambda *_: pytest.fail("models loaded"))
    monkeypatch.setattr(sys, "argv", ["compare_video.py", "--pipeline", "--actions", str(path),
                                      "--action-encoder", "features", str(clip)])
    with pytest.raises(SystemExit) as error:
        video.main()
    assert error.value.code == 2
