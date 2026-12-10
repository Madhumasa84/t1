import numpy as np
import pytest

from home_tower import review
from home_tower.review import QUIET, UNEXPLAINED, UNREADABLE, UnexplainedActivity

STEP = .25


def scene(texture=False, brightness=100):
    if not texture:
        return np.full((360, 640, 3), brightness, np.uint8)
    import cv2
    # Furniture-sized blocks of light and dark, as a furnished room has.
    blocks = np.random.default_rng(7).integers(20, 235, (9, 16), dtype=np.uint8)
    return cv2.cvtColor(cv2.resize(blocks, (640, 360), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def square_at(seconds, frame=None):
    """A bright square sliding across a furnished room, like a curtain or something nobody is tracking."""
    frame = scene(texture=True) if frame is None else frame.copy()
    x = int(100 + 40 * (seconds % 8))
    frame[150:230, x:x + 80] = 250
    return frame


def play(activity, frames, start=0.0, explained=()):
    readings = []
    for index, frame in enumerate(frames):
        readings.append(activity.observe(frame, list(explained), start + index * STEP))
    return readings, start + len(frames) * STEP


def test_sustained_unexplained_movement_makes_one_item():
    activity = UnexplainedActivity()
    readings, now = play(activity, [square_at(index * STEP) for index in range(60)])  # 15 s
    assert readings[0] == QUIET and UNEXPLAINED in readings
    assert activity.open is not None and activity.items == []
    play(activity, [scene(texture=True)] * 130, now)  # 32.5 quiet seconds close it
    [item] = activity.report()["items"]
    # The first reading needs a second of history; the incident is dated from the first unexplained reading. The
    # square vanishing at 15 s is a change too, for one more second.
    assert item["start_seconds"] == 1.0 and item["end_seconds"] == 15.75
    x1, y1, x2, y2 = item["area"]
    assert x1 < .2 and x2 > .6 and .35 < y1 < .45 and .6 < y2 < .7


def test_a_person_explains_their_own_movement_and_brief_movement_is_not_flagged():
    activity = UnexplainedActivity()
    readings, now = play(activity, [square_at(index * STEP) for index in range(60)], explained=[[60, 100, 520, 280]])
    assert set(readings) == {QUIET}
    play(activity, [square_at(index * STEP) for index in range(20)], now)  # 5 s, too short
    activity.close()
    assert activity.items == []


def test_a_moving_person_explains_where_they_were_as_well_as_where_they_are():
    activity = UnexplainedActivity()
    frames = [square_at(index * STEP) for index in range(60)]
    readings = []
    for index, frame in enumerate(frames):
        x = int(100 + 40 * ((index * STEP) % 8))
        readings.append(activity.observe(frame, [[x, 150, x + 80, 230]], index * STEP))
    # The box follows the square; the floor it left a second ago changed too, and the box explained it then.
    assert UNEXPLAINED not in readings


def test_lighting_changes_camera_movement_and_darkness_are_unreadable_not_flagged():
    activity = UnexplainedActivity()
    # A light switched on and off every 2 seconds for 20 seconds.
    readings, now = play(activity, [scene(brightness=60 if (index // 8) % 2 else 160) for index in range(80)])
    assert UNEXPLAINED not in readings
    # A slow, even dimming is taken off every cell by the room's median.
    readings, now = play(activity, [scene(brightness=200 - index) for index in range(80)], now)
    assert set(readings) == {QUIET}
    # The camera panning across a textured room moves the whole picture.
    textured = scene(texture=True)
    _, now = play(activity, [textured] * 8, now)
    for speed in (1, 6):  # 4 and 24 pixels a second
        readings, now = play(activity, [np.roll(textured, speed * index, axis=1) for index in range(80)], now)
        # The first half second of a slow pan is under the shift threshold: far too short to open an incident.
        assert readings.count(UNEXPLAINED) <= 2 and activity.open is None
    readings, now = play(activity, [scene(brightness=5)] * 8, now)
    assert set(readings) == {UNREADABLE}
    activity.close()
    assert activity.items == []


def test_a_lamp_switched_with_nobody_near_is_not_flagged_and_one_that_keeps_flashing_is():
    def lamp(on):
        frame = scene(texture=True)
        if on:
            frame[40:160, 440:600] = np.minimum(frame[40:160, 440:600].astype(int) + 90, 255)
        return frame

    activity = UnexplainedActivity()
    # A lamp in the corner comes on by a timer and stays on: the change is over within the second compared.
    readings, now = play(activity, [lamp(False)] * 20 + [lamp(True)] * 120)
    assert 0 < readings.count(UNEXPLAINED) <= 1 / STEP and activity.open is None
    # A light that keeps flashing for 20 seconds is sustained change nothing explains, and is one item to look at.
    play(activity, [lamp((index // 4) % 2 == 0) for index in range(80)], now)
    activity.close()
    assert len(activity.items) == 1


def test_quiet_for_half_a_minute_separates_incidents_and_a_short_pause_does_not():
    activity = UnexplainedActivity()
    now = 0.0
    for quiet in (10.0, 40.0):
        _, now = play(activity, [square_at(index * STEP) for index in range(60)], now)
        _, now = play(activity, [scene(texture=True)] * int(quiet / STEP), now)
    activity.close()
    starts = [item["start_seconds"] for item in activity.report()["items"]]
    # The 10-second pause keeps the first two bursts one incident; the 40-second one ends it.
    assert starts == [1.0]
    _, now = play(activity, [square_at(index * STEP) for index in range(60)], now)
    activity.close()
    assert len(activity.items) == 2


def test_room_names_are_checked():
    assert review.room_name("  Living   room ") == "Living room"
    for bad in ("", "x" * 41, 5, "a\x07b"):
        with pytest.raises(ValueError):
            review.room_name(bad)


def test_household_review_items_are_saved_with_the_room_and_can_be_dismissed(preview_server, monkeypatch):
    from test_arrivals import call
    from home_tower import camera_server

    open_preview, _ = preview_server
    httpd = open_preview()
    assert call(httpd, "/room", {"room": ""})[0] == 400
    assert call(httpd, "/room", {"room": "Living room"}) == (200, {"room": "Living room"})
    clock = {"now": 100.0}
    monkeypatch.setattr(camera_server, "monotonic", lambda: clock["now"])
    for index in range(30):  # a frame every half second for 15 seconds
        httpd.preview.annotate("browser", square_at(index * .5))
        clock["now"] += .5
    httpd.preview.disconnect()
    household = call(httpd, "/household")[1]
    [item] = household["review_items"]
    assert (item["room"], item["reason"], item["dismissed"]) == ("Living room", review.REASON, False)
    assert item["started_at_utc"] < item["ended_at_utc"]
    assert call(httpd, "/review/dismiss", {"item": 999})[0] == 404
    assert call(httpd, "/review/dismiss", {"item": item["id"], "dismissed": "yes"})[0] == 400
    assert call(httpd, "/review/dismiss", {"item": item["id"]}) == (200, {"item": item["id"], "dismissed": True})
    assert call(httpd, "/household")[1]["review_items"][0]["dismissed"] is True
    assert call(httpd, "/review/dismiss", {"item": item["id"], "dismissed": False})[0] == 200


def test_overlay_outlines_unexplained_movement_and_says_when_it_is_flagged():
    from home_tower import compare_video as video

    activity = UnexplainedActivity()
    frames = [square_at(index * STEP) for index in range(60)]
    play(activity, frames[:20])
    view = frames[19].copy()
    video.draw_unexplained(view, activity)
    assert activity.open is None and (view != frames[19]).any()
    play(activity, frames[20:], 20 * STEP)
    flagged = frames[-1].copy()
    video.draw_unexplained(flagged, activity)
    assert activity.open is not None and (flagged[..., 2] > flagged[..., 0] + 100).sum() > 100
    quiet = scene(texture=True)
    play(activity, [quiet] * 8, 60 * STEP)  # past the second in which the square's leaving is a change
    untouched = quiet.copy()
    video.draw_unexplained(untouched, activity)
    assert (untouched == quiet).all()
