import json
import math
import threading
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from home_tower import camera_server, compare_video as video
from home_tower.arrivals import DOORWAY_OVERLAP, DoorwayArrivals, draw_doorway, parse_doorway
from home_tower.household import Household
from home_tower.presence import PresenceHistory

FRAME_SIZE = (640, 480)
DOORWAY = [0.0, 0.2, 0.25, 0.9]  # normalized left-side doorway: x=[0..160], y=[96..432]
IN_DOOR = [20, 120, 120, 400]
IN_DOOR_2 = [40, 130, 140, 410]  # overlaps IN_DOOR strongly when two people enter together
IN_ROOM_LEFT = [220, 120, 320, 400]
IN_ROOM_RIGHT = [420, 120, 520, 400]
WALKING_IN_DOOR = [30, 120, 130, 400]


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def arrivals_room(tmp_path, monkeypatch):
    """Drive CameraPreview with scripted detections and real SQLite persistence."""
    state = {"boxes": []}
    clock = Clock()

    def predict(model, frame, *args):
        boxes = [box + [.9, 0] for _, box in state["boxes"]]
        return Results(frame, path="room.jpg", names={0: "person"},
                       boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6))

    def track(frame, result, tracker):
        return result, {index: track for index, (track, _) in enumerate(state["boxes"]) if track is not None}

    def view(frame, people, pose, track_ids, hold, now, display_ids, intervals, timestamp):
        intervals.observe({}, timestamp)
        return frame, 0, 0, 0, {}

    monkeypatch.setattr(video, "predict_frame", predict)
    monkeypatch.setattr(video, "track_people", track)
    monkeypatch.setattr(video, "gated_pose_view", view)
    monkeypatch.setattr(camera_server, "monotonic", clock)
    image = np.zeros((480, 640, 3), np.uint8)
    previews = []

    class Room:
        def open(self, doorway=None):
            history = PresenceHistory(tmp_path / "history.sqlite3")
            models = ((video.POSE_GATE_MODEL, "detector", [0]), (video.MODELS[-1], "pose", [0]))
            with patch.object(camera_server.video, "load_models", return_value=models):
                self.preview = camera_server.CameraPreview(video.POSE_GATE_MODEL, history, 5, doorway=doorway)
            previews.append(self.preview)
            return self.preview

        def show(self, now, boxes, session="browser"):
            clock.now = now
            state["boxes"] = boxes
            return self.preview.annotate(session, image.copy())

        def close(self):
            self.preview.disconnect()
            self.preview.history.db.close()

    yield Room()
    for preview in previews:
        preview.history.db.close()


@pytest.fixture
def arrivals_server(arrivals_room):
    preview = arrivals_room.open()
    httpd = camera_server.PreviewServer(("127.0.0.1", 0), camera_server.CameraHandler)
    httpd.preview = preview
    yield httpd, preview, arrivals_room
    httpd.server_close()


def call(httpd, path, body=None, origin=True, content_type="application/json"):
    base = f"http://127.0.0.1:{httpd.server_port}"
    headers = {"Origin": base} if origin else {}
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        headers["Content-Type"] = content_type
    result = {}

    def client():
        try:
            with urlopen(Request(base + path, data=data, headers=headers), timeout=10) as response:
                result["value"] = response.status, json.loads(response.read())
        except HTTPError as error:
            payload = error.read()
            result["value"] = error.code, (json.loads(payload) if error.headers.get_content_type() == "application/json"
                                           else None)

    thread = threading.Thread(target=client)
    thread.start()
    httpd.handle_request()
    thread.join()
    return result["value"]


def test_parse_doorway_validation():
    assert parse_doorway(None) is None
    assert parse_doorway("0.1, 0.2, 0.45678, 0.9") == [0.1, 0.2, 0.4568, 0.9]
    assert parse_doorway([0, 0.25, 0.3, 1]) == [0.0, 0.25, 0.3, 1.0]
    for bad in ("0.1,0.2,0.3", "a,b,c,d", [True, 0, 1, 1], [0, 0, math.nan, 1],
                [-0.1, 0, 0.5, 1], [0.5, 0, 0.5, 1], [0.1, 0.1, 0.105, 0.5], 123):
        with pytest.raises(ValueError):
            parse_doorway(bad)


def test_single_arrival_and_returning_person():
    arrivals = DoorwayArrivals(DOORWAY)
    assert arrivals.observe([], 0.0, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR)], 0.2, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR)], 0.4, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR)], 0.7, FRAME_SIZE) == [(1, 0.2)]
    assert arrivals.observe([(1, IN_ROOM_LEFT)], 1.0, FRAME_SIZE) == []
    # Returning later gets a new arrival event with the later timestamp.
    assert arrivals.observe([], 5.0, FRAME_SIZE) == []
    assert arrivals.observe([(2, IN_DOOR)], 5.2, FRAME_SIZE) == []
    assert arrivals.observe([(2, IN_DOOR)], 5.7, FRAME_SIZE) == [(2, 5.2)]
    assert arrivals.report() == [
        {"track_id": 1, "arrived_seconds": 0.2},
        {"track_id": 2, "arrived_seconds": 5.2},
    ]


def test_two_people_entering_together():
    arrivals = DoorwayArrivals(DOORWAY)
    arrivals.observe([], 0.0, FRAME_SIZE)
    assert arrivals.observe([(1, IN_DOOR), (2, IN_DOOR_2)], 1.0, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR), (2, IN_DOOR_2)], 1.3, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR), (2, IN_DOOR_2)], 1.5, FRAME_SIZE) == [(1, 1.0), (2, 1.0)]
    assert len(arrivals.report()) == 2


def test_walking_past_doorway_produces_zero_arrivals():
    arrivals = DoorwayArrivals(DOORWAY)
    arrivals.observe([(1, IN_ROOM_RIGHT)], 0.0, FRAME_SIZE)
    arrivals.observe([(1, IN_ROOM_LEFT)], 0.3, FRAME_SIZE)
    # Walks across the doorway from inside the room and back out.
    for now in (0.6, 0.8, 1.0, 1.2):
        assert arrivals.observe([(1, WALKING_IN_DOOR)], now, FRAME_SIZE) == []
    arrivals.observe([(1, IN_ROOM_LEFT)], 1.5, FRAME_SIZE)
    assert arrivals.report() == []


def test_occlusion_near_doorway_keeps_zero_arrivals():
    arrivals = DoorwayArrivals(DOORWAY)
    # Person 1 enters and steps into the room (promoted to 'room'), Person 2 already in room passes near doorway.
    arrivals.observe([(2, IN_ROOM_LEFT)], 0.0, FRAME_SIZE)
    arrivals.observe([(2, WALKING_IN_DOOR)], 0.3, FRAME_SIZE)
    # Track 2 is briefly hidden behind a pillar in front of the doorway, then picks up fresh track ID 9.
    arrivals.observe([], 0.5, FRAME_SIZE)
    assert arrivals.observe([(9, WALKING_IN_DOOR)], 0.8, FRAME_SIZE) == []
    assert arrivals.observe([(9, WALKING_IN_DOOR)], 1.2, FRAME_SIZE) == []
    assert arrivals.report() == []

    # Same if an occluded track overlaps a visible room track when it reappears in the doorway.
    arrivals.observe([(9, WALKING_IN_DOOR), (10, IN_DOOR_2)], 1.5, FRAME_SIZE)
    assert arrivals.observe([(9, WALKING_IN_DOOR), (10, IN_DOOR_2)], 1.9, FRAME_SIZE) == []
    assert arrivals.report() == []


def test_startup_existing_and_brief_blip_in_doorway_ignored():
    arrivals = DoorwayArrivals(None)
    arrivals.observe([(1, IN_DOOR)], 0.0, FRAME_SIZE)
    # Setting the doorway while someone is already standing in it should not count them as a new arrival.
    arrivals.set_doorway(DOORWAY)
    assert arrivals.observe([(1, IN_DOOR)], 0.2, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR)], 0.6, FRAME_SIZE) == []
    # A brief flicker or intermittent false detection inside the doorway never confirms.
    assert arrivals.observe([(1, IN_DOOR), (2, IN_DOOR)], 1.0, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR)], 1.2, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR), (2, IN_DOOR)], 1.35, FRAME_SIZE) == []
    assert arrivals.observe([(1, IN_DOOR)], 1.7, FRAME_SIZE) == []
    assert arrivals.report() == []


def test_draw_doorway_renders_rectangle():
    canvas = np.zeros((120, 160, 3), dtype=np.uint8)
    draw_doorway(canvas, [0.1, 0.2, 0.4, 0.8])
    assert canvas.any()


def test_household_arrivals_persistence_visitor_and_endpoints(arrivals_server):
    httpd, preview, room = arrivals_server
    assert call(httpd, "/profiles", {"name": "Amma", "role": "parent"}) == (201, {"id": 1})
    assert call(httpd, "/doorway", {})[0] == 400
    assert call(httpd, "/doorway", {"doorway": [0.9, 0.2, 0.1, 0.8]})[0] == 400
    assert call(httpd, "/doorway", {"doorway": [0.0, 0.2, 0.25, 0.9]}) == (200, {"doorway": [0.0, 0.2, 0.25, 0.9]})

    # Seed initial empty frame, then two overlapping people entering together through the doorway.
    room.show(0.0, [])
    frame_img = room.show(1.0, [(1, IN_DOOR), (2, IN_DOOR_2)])
    assert frame_img.any()  # doorway overlay rendered
    room.show(1.25, [(1, IN_DOOR), (2, IN_DOOR_2)])
    room.show(1.55, [(1, IN_DOOR), (2, IN_DOOR_2)])
    # Separate in room later: segments open now and must automatically link to the two arrivals.
    room.show(2.0, [(1, IN_ROOM_LEFT), (2, IN_ROOM_RIGHT)])

    status, state = call(httpd, "/household")
    assert status == 200
    assert state["doorway"] == [0.0, 0.2, 0.25, 0.9]
    assert len(state["arrivals"]) == 2
    first_id, second_id = [item["id"] for item in state["arrivals"]]
    assert all(item["segment"] is not None for item in state["arrivals"])

    # One returning resident (assigned) and one visitor (marked visitor).
    assert call(httpd, "/arrivals/assign", {"arrival": first_id, "profile": 1}) == (
        200, {"arrival": first_id, "profile": 1})
    assert call(httpd, "/arrivals/visitor", {"arrival": second_id, "visitor": True}) == (
        200, {"arrival": second_id, "visitor": True})

    # Validation and security checks on new endpoints.
    assert call(httpd, "/arrivals/assign", {"arrival": True, "profile": 1})[0] == 400
    assert call(httpd, "/arrivals/assign", {"arrival": 999, "profile": 1})[0] == 404
    assert call(httpd, "/arrivals/assign", {"arrival": first_id, "profile": 999})[0] == 404
    assert call(httpd, "/arrivals/visitor", {"arrival": second_id, "visitor": "yes"})[0] == 400
    assert call(httpd, "/arrivals/visitor", {"arrival": 999, "visitor": True})[0] == 404
    assert call(httpd, "/doorway", {"doorway": None}, origin=False)[0] == 403

    _, state = call(httpd, "/household")
    by_id = {item["id"]: item for item in state["arrivals"]}
    assert by_id[first_id]["profile"] == 1 and by_id[first_id]["visitor"] is False
    assert by_id[second_id]["profile"] is None and by_id[second_id]["visitor"] is True

    # Closing and reopening preserves doorway, resident assignment, and visitor flag.
    room.close()
    reopened = room.open()
    assert reopened.household.doorway() == [0.0, 0.2, 0.25, 0.9]
    assert reopened.arrivals.doorway == [0.0, 0.2, 0.25, 0.9]
    saved = {item["id"]: item for item in reopened.household.arrivals("")}
    assert saved[first_id]["profile"] == 1 and saved[second_id]["visitor"] is True
