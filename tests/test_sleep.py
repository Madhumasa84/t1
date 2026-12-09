import numpy as np
import pytest

from home_tower import sleep
from home_tower.sleep import ACTIVE, OUT, STILL, UNCERTAIN, BedTimeline, score_sleep

MINUTE, HOUR = 60.0, 3600.0
BED = [0.5, 0.3, 0.95, 0.9]  # in a 160 x 120 frame: x 80-152, y 36-108
IN_BED = [90, 50, 140, 100]
BESIDE_BED = [40, 40, 85, 110]  # touches the bed area, mostly outside it
FAR = [0, 20, 30, 110]


def timeline(*parts, start=0.0):
    """Epochs for consecutive (kind, seconds) parts; a None kind leaves that time uncovered."""
    epochs, now = [], start
    for kind, seconds in parts:
        for offset in np.arange(0, seconds, sleep.EPOCH_SECONDS):
            if kind is not None:
                epochs.append((now + offset, now + offset + sleep.EPOCH_SECONDS, kind, [1]))
        now += seconds
    return epochs


def only(episodes):
    assert len(episodes) == 1, episodes
    return episodes[0]


def test_empty_bed_and_resting_awake_are_not_sleep():
    assert score_sleep(timeline((OUT, 8 * HOUR))) == []
    assert score_sleep(timeline((STILL, 9.5 * MINUTE), (ACTIVE, 5 * MINUTE), (STILL, 9.5 * MINUTE))) == []


def test_night_with_brief_movements_counts_as_one_night():
    parts = []
    for _ in range(7):
        parts += [(STILL, 58 * MINUTE), (ACTIVE, 2 * MINUTE)]
    episode = only(score_sleep(timeline((ACTIVE, 10 * MINUTE), *parts[:-1], (ACTIVE, 10 * MINUTE))))
    assert episode["kind"] == "night"
    assert (episode["onset_seconds"], episode["wake_seconds"]) == (10 * MINUTE, 10 * MINUTE + 7 * HOUR - 2 * MINUTE)
    assert episode["sleep_seconds"] == 7 * HOUR - 2 * MINUTE
    assert episode["awake_in_bed_seconds"] == 0


def test_short_trip_out_of_bed_is_awake_inside_the_night():
    episode = only(score_sleep(timeline((STILL, 3 * HOUR), (OUT, 5 * MINUTE), (ACTIVE, MINUTE), (STILL, 4 * HOUR))))
    assert episode["sleep_seconds"] == 7 * HOUR
    assert episode["out_of_bed_seconds"] == 5 * MINUTE
    assert episode["awake_in_bed_seconds"] == MINUTE
    assert episode["wake_seconds"] - episode["onset_seconds"] == 7 * HOUR + 6 * MINUTE


def test_longer_wakefulness_in_bed_is_awake_and_a_long_one_splits_episodes():
    episode = only(score_sleep(timeline((STILL, 2 * HOUR), (ACTIVE, 6 * MINUTE), (STILL, 2 * HOUR))))
    assert (episode["sleep_seconds"], episode["awake_in_bed_seconds"]) == (4 * HOUR, 6 * MINUTE)
    first, second = score_sleep(timeline((STILL, 2 * HOUR), (ACTIVE, 31 * MINUTE), (STILL, 2 * HOUR)))
    assert first["wake_seconds"] == 2 * HOUR and second["onset_seconds"] == 2 * HOUR + 31 * MINUTE


def test_nap_and_night_across_midnight():
    nap = only(score_sleep(timeline((ACTIVE, MINUTE), (STILL, 40 * MINUTE), (OUT, HOUR), start=14 * HOUR)))
    assert (nap["kind"], nap["sleep_seconds"], nap["onset_seconds"]) == ("nap", 40 * MINUTE, 14 * HOUR + MINUTE)
    night = only(score_sleep(timeline((STILL, 8 * HOUR), (OUT, HOUR), start=22 * HOUR)))
    assert night["kind"] == "night" and night["onset_seconds"] < 24 * HOUR < night["wake_seconds"]
    assert night["sleep_seconds"] == 8 * HOUR


def test_lost_coverage_adds_no_sleep_and_a_long_gap_splits_the_night():
    episode = only(score_sleep(timeline((STILL, 2 * HOUR), (None, 20 * MINUTE), (STILL, 3 * HOUR))))
    assert (episode["sleep_seconds"], episode["uncovered_seconds"]) == (5 * HOUR, 20 * MINUTE)
    assert len(score_sleep(timeline((STILL, 2 * HOUR), (None, 40 * MINUTE), (STILL, 3 * HOUR)))) == 2
    # Uncertain time, such as darkness or two people in bed, is reported and never counted as sleep.
    episode = only(score_sleep(timeline((STILL, 2 * HOUR), (UNCERTAIN, 10 * MINUTE), (STILL, 2 * HOUR))))
    assert (episode["sleep_seconds"], episode["uncertain_seconds"]) == (4 * HOUR, 10 * MINUTE)


def test_brief_movement_is_sleep_only_between_sleep():
    # Two still runs too short for onset stay awake even with a brief movement between them.
    assert score_sleep(timeline((STILL, 8 * MINUTE), (ACTIVE, MINUTE), (STILL, 8 * MINUTE))) == []


def test_epoch_kind():
    from collections import Counter
    assert sleep.epoch_kind(Counter({STILL: 10})) == sleep.UNCOVERED
    assert sleep.epoch_kind(Counter({STILL: 24, ACTIVE: 6})) == ACTIVE
    assert sleep.epoch_kind(Counter({STILL: 26, ACTIVE: 4})) == STILL
    assert sleep.epoch_kind(Counter({OUT: 16, STILL: 14})) == OUT
    assert sleep.epoch_kind(Counter({UNCERTAIN: 20, STILL: 10})) == UNCERTAIN


class Room:
    """Frames of a lit room once a second, with optional movement in the bed area."""

    def __init__(self, bed=BED, brightness=120):
        self.timeline = BedTimeline(bed)
        self.brightness = brightness
        self.now = 0.0
        self.rng = np.random.default_rng(0)

    def frame(self, moving=False, brightness=None):
        image = np.full((120, 160, 3), self.brightness if brightness is None else brightness, np.uint8)
        image[60:70, 20:40] = 200  # something fixed in the room
        if moving:
            image[40:105, 85:150] = self.rng.integers(0, 255, (65, 65, 1), dtype=np.uint8)
        return image

    def step(self, boxes=((1, IN_BED),), postures=None, seconds=1.0, **frame):
        kind = self.timeline.observe(self.frame(**frame), list(boxes), postures or {}, self.now)
        self.now += seconds
        return kind


def test_occupant_reads_still_active_or_upright():
    room = Room()
    assert room.step() == UNCERTAIN  # no earlier sample to compare yet
    assert room.step() == STILL
    assert room.step(moving=True) == ACTIVE
    room.step()
    room.step()
    assert room.step(postures={1: "sitting"}) == ACTIVE
    assert room.step() == STILL


def test_lighting_change_and_darkness_are_not_movement():
    room = Room()
    room.step(), room.step()
    assert room.step(brightness=160) == STILL  # the whole room brightened
    assert room.step(brightness=5) == UNCERTAIN  # too dark to read
    assert room.step(brightness=160) == UNCERTAIN  # no earlier readable sample after darkness
    assert room.step(brightness=160) == STILL


def test_bed_occupancy_two_people_hidden_and_getting_out():
    room = Room()
    assert room.step(boxes=[(1, FAR)]) == OUT
    room.step(), room.step()
    assert room.step(boxes=[(1, IN_BED), (2, [85, 45, 150, 105])]) == UNCERTAIN
    room.step()
    assert room.step(boxes=[]) == STILL  # vanished under the blanket: hidden, read from the bed's movement
    assert room.step(boxes=[], moving=True) == ACTIVE
    room.step(boxes=[])
    assert room.step(boxes=[(5, FAR)]) == STILL  # someone across the room does not empty the bed
    assert room.timeline.last[2] == [1]  # the hidden occupant keeps their track
    assert room.step(boxes=[(1, BESIDE_BED)]) == OUT  # seen getting out
    assert room.step(boxes=[]) == OUT


def test_untracked_occupant_who_vanishes_stays_in_bed():
    room = Room()
    room.step(boxes=[(None, IN_BED)])
    assert room.step(boxes=[(None, IN_BED)]) == STILL
    assert room.step(boxes=[]) == STILL  # hidden, though the tracker never named them
    assert room.step(boxes=[], brightness=5) == UNCERTAIN  # darkness keeps them in bed
    room.step(boxes=[])
    assert room.step(boxes=[]) == STILL
    assert room.step(boxes=[(None, BESIDE_BED)]) == OUT


def test_timeline_epochs_and_report_find_a_nap():
    room = Room()
    for _ in range(int(2 * MINUTE)):
        room.step(boxes=[])
    for _ in range(int(15 * MINUTE)):
        room.step()
    for _ in range(int(2 * MINUTE)):
        room.step(moving=True)
    room.timeline.close(room.now)
    report = room.timeline.report()
    assert report["epochs_by_kind"] == {OUT: 4, STILL: 30, ACTIVE: 4}
    nap = only(report["episodes"])
    assert (nap["kind"], nap["onset_seconds"], nap["sleep_seconds"], nap["tracks"]) == ("nap", 120, 900, [1])


def test_close_keeps_a_partly_observed_epoch_and_no_bed_reads_nothing():
    room = Room()
    for _ in range(20):
        room.step()
    room.timeline.close(room.now)
    assert room.timeline.epochs == [(0.0, 20.0, STILL, [1])]
    blank = BedTimeline()
    assert blank.observe(np.zeros((120, 160, 3), np.uint8), [(1, IN_BED)], {}, 0.0) is None
    assert blank.report()["episodes"] == []


@pytest.mark.parametrize("value", ["0.5,0.3,0.4,0.9", [0, 0, 2, 1], None])
def test_parse_bed(value):
    if value is None:
        assert sleep.parse_bed(None) is None
    else:
        with pytest.raises(ValueError, match="Bed"):
            sleep.parse_bed(value)


@pytest.fixture
def sleep_server(tmp_path, monkeypatch):
    """A preview server fed scripted, lit frames once every two seconds, with real SQLite persistence."""
    import torch
    from unittest.mock import patch
    from ultralytics.engine.results import Results
    from home_tower import camera_server, compare_video as video
    from home_tower.presence import PresenceHistory

    state = {"boxes": [], "now": 0.0}
    frame = np.full((480, 640, 3), 120, np.uint8)

    def predict(model, image, *args):
        boxes = [box + [.9, 0] for _, box in state["boxes"]]
        return Results(image, path="room.jpg", names={0: "person"},
                       boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6))

    def track(image, result, tracker):
        return result, {index: track for index, (track, _) in enumerate(state["boxes"])}

    def view(image, people, pose, track_ids, hold, now, display_ids, intervals, timestamp):
        intervals.observe({}, timestamp)
        return image, 0, 0, 0, {}

    monkeypatch.setattr(video, "predict_frame", predict)
    monkeypatch.setattr(video, "track_people", track)
    monkeypatch.setattr(video, "gated_pose_view", view)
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

    def show(httpd, boxes, seconds):
        for _ in range(int(seconds / 2)):
            state["boxes"] = boxes
            httpd.preview.annotate("browser", frame.copy())
            state["now"] += 2.0

    yield open_preview, show
    for httpd in opened:
        httpd.server_close()
        httpd.preview.history.db.close()


def test_household_sleep_is_saved_scored_attributed_and_survives_restart(sleep_server):
    from test_arrivals import call

    open_preview, show = sleep_server
    httpd = open_preview()
    assert call(httpd, "/bed", {"bed": [0.5, 0.3, 0.4, 0.9]})[0] == 400
    assert call(httpd, "/bed", {})[0] == 400
    assert call(httpd, "/bed", {"bed": BED}) == (200, {"bed": BED})
    status, profile = call(httpd, "/profiles", {"name": "Asha", "role": "grandparent"})
    in_bed = [360, 200, 560, 400]
    show(httpd, [(1, in_bed)], 4)
    segment = call(httpd, "/household")[1]["segments"][0]["id"]
    assert call(httpd, "/assign", {"segment": segment, "profile": profile["id"]})[0] == 200
    show(httpd, [(1, in_bed)], 12 * MINUTE)
    show(httpd, [(1, [200, 150, 330, 470])], 2 * MINUTE)  # up and beside the bed
    httpd.preview.disconnect()

    def check(household):
        assert household["bed"] == BED
        nap = only(household["sleep"])
        assert nap["kind"] == "nap" and nap["profile"] == profile["id"]
        assert 11 * MINUTE <= nap["sleep_seconds"] <= 12 * MINUTE
        assert nap["onset_utc"] < nap["wake_utc"] and nap["onset_utc"].endswith("Z")

    check(call(httpd, "/household")[1])
    httpd.preview.history.db.close()
    check(call(open_preview(), "/household")[1])


def test_review_overlay_shows_the_bed_reading_at_the_top_of_the_bed(monkeypatch):
    from home_tower import compare_video as video
    from home_tower.tv import TvWatchTracker

    drawn = []
    monkeypatch.setattr(video, "_outlined_text", lambda view, text, origin, color=None: drawn.append((text, origin)))
    room = Room()
    video.draw_review(room.frame(), [], {}, {}, TvWatchTracker(), set(), 0.0, room.timeline)
    room.step(), room.step()
    video.draw_review(room.frame(), [], {}, {}, TvWatchTracker(), set(), 2.0, room.timeline)
    (first, (_, y)), (second, _) = drawn
    assert (first, second) == ("bed unread", "bed still")
    _, y1, _, y2 = sleep.box_pixels(BED, 160, 120)
    assert y1 <= y < (y1 + y2) / 2  # in the bed area's upper half, clear of the frame's foot
