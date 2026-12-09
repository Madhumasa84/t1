import numpy as np
import pytest


@pytest.fixture
def preview_server(tmp_path, monkeypatch):
    """A preview server fed scripted, lit frames once every two seconds, with real SQLite persistence.

    show(httpd, boxes, seconds, joints, postures) shows [(track, xyxy)] boxes with optional {track: 17x3 joints} and
    {track: posture} for that long.
    """
    import torch
    from unittest.mock import patch
    from ultralytics.engine.results import Results
    from home_tower import camera_server, compare_video as video
    from home_tower.presence import PresenceHistory

    state = {"boxes": [], "joints": {}, "postures": {}, "now": 0.0}
    frame = np.full((480, 640, 3), 120, np.uint8)

    def predict(model, image, *args):
        boxes = [box + [.9, 0] for _, box in state["boxes"]]
        return Results(image, path="room.jpg", names={0: "person"},
                       boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6))

    def track(image, result, tracker):
        return result, {index: track for index, (track, _) in enumerate(state["boxes"])}

    def view(image, people, pose, track_ids, hold, now, display_ids, intervals, timestamp):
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

    def open_preview():
        history = PresenceHistory(tmp_path / "history.sqlite3")
        models = ((video.POSE_GATE_MODEL, "detector", [0]), (video.MODELS[-1], "pose", [0]))
        with patch.object(camera_server.video, "load_models", return_value=models):
            preview = camera_server.CameraPreview(video.POSE_GATE_MODEL, history, 5)
        httpd = camera_server.PreviewServer(("127.0.0.1", 0), camera_server.CameraHandler)
        httpd.preview = preview
        opened.append(httpd)
        return httpd

    def show(httpd, boxes, seconds, joints=None, postures=None):
        for _ in range(int(seconds / 2)):
            state["boxes"], state["joints"], state["postures"] = boxes, joints or {}, postures or {}
            httpd.preview.annotate("browser", frame.copy())
            state["now"] += 2.0

    yield open_preview, show
    for httpd in opened:
        httpd.server_close()
        httpd.preview.history.db.close()
