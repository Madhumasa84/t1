import numpy as np
import pytest


@pytest.fixture
def preview_server(tmp_path, monkeypatch):
    """A preview server fed scripted, lit frames once every two seconds, with real SQLite persistence.

    show(httpd, boxes, seconds, joints, postures, pets, step) shows [(track, xyxy)] boxes with optional {track: 17x3
    joints} (or a function of the time giving them), {track: posture} and [[x1, y1, x2, y2, "cat" or "dog"]] pets for
    that long, a frame every step seconds. Pets go through the real pet tracker. open_preview(name, **options) opens
    the history file name in a temporary folder and passes options to CameraPreview.
    """
    import torch
    from unittest.mock import patch
    from ultralytics.engine.results import Results
    from home_tower import camera_server, compare_video as video
    from home_tower.presence import PresenceHistory

    state = {"boxes": [], "joints": {}, "postures": {}, "pets": [], "now": 0.0}
    names = {0: "person", 15: "cat", 16: "dog"}
    frame = np.full((480, 640, 3), 120, np.uint8)

    def predict(model, image, *args):
        boxes = [box + [.9, 0] for _, box in state["boxes"]]
        boxes += [[*pet[:4], .9, 15 if pet[4] == "cat" else 16] for pet in state["pets"]]
        return Results(image, path="room.jpg", names=names,
                       boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6))

    def track(image, result, tracker):
        return result[result.boxes.cls == 0], {index: track for index, (track, _) in enumerate(state["boxes"])}

    def view(image, people, pose, track_ids, hold, now, display_ids, intervals, timestamp, names=None):
        intervals.observe({}, timestamp)
        return image, 0, 0, 0, dict(state["postures"])

    def joints(people, pose, track_ids):
        return [(track, box, state["joints"].get(track)) for track, box in state["boxes"]]

    monkeypatch.setattr(video, "predict_frame", predict)
    monkeypatch.setattr(video, "track_people", track)
    monkeypatch.setattr(video, "gated_pose_view", view)
    monkeypatch.setattr(video, "matched_joints", joints)
    monkeypatch.setattr(camera_server, "monotonic", lambda: state["now"])
    opened = []

    def open_preview(name="history.sqlite3", **options):
        history = PresenceHistory(tmp_path / name)
        models = ((video.POSE_GATE_MODEL, "detector", [0]), (video.MODELS[-1], "pose", [0]))
        with patch.object(camera_server.video, "load_models", return_value=models):
            preview = camera_server.CameraPreview(video.POSE_GATE_MODEL, history, 5, **options)
        httpd = camera_server.PreviewServer(("127.0.0.1", 0), camera_server.CameraHandler)
        httpd.preview = preview
        opened.append(httpd)
        return httpd

    def show(httpd, boxes, seconds, joints=None, postures=None, pets=None, step=2.0):
        for _ in range(int(seconds / step + 1e-9)):
            state["boxes"], state["postures"] = boxes, postures or {}
            state["joints"] = (joints(state["now"]) if callable(joints) else joints) or {}
            state["pets"] = pets or []
            httpd.preview.annotate("browser", frame.copy())
            state["now"] += step

    yield open_preview, show
    for httpd in opened:
        httpd.server_close()
        if httpd.preview.action_worker is not None:
            httpd.preview.action_worker.stop()
        httpd.preview.history.db.close()
