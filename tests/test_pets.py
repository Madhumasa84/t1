import pytest
import numpy as np
import torch
from ultralytics.engine.results import Results

from home_tower import compare_video as video
from home_tower import pets

NAMES = {0: "person", 15: "cat", 16: "dog"}
FRAME = np.zeros((400, 600, 3), np.uint8)


def detections(rows):
    """A detection result from [x1, y1, x2, y2, confidence, class] rows."""
    return Results(FRAME, path="room.jpg", names=NAMES,
                   boxes=torch.tensor(rows, dtype=torch.float32).reshape(-1, 6), speed={"inference": 1})


def play(activity, frames, people=(), start=0.0, step=.1):
    """Observe each frame's pet rows at step-second intervals and return the last observation's states."""
    states = {}
    for index, rows in enumerate(frames):
        states = activity.observe(FRAME, detections(rows), list(people), start + index * step, .1)
    return states


def dog(x, y=200, size=60, confidence=.9):
    return [x, y, x + size, y + size, confidence, 16]


def test_pet_detections_leave_people_out_and_people_tracking_leaves_pets_out():
    result = detections([[10, 10, 100, 300, .9, 0], dog(200), [400, 100, 450, 150, .05, 15]])
    kept, species = pets.pet_detections(result, .1)
    assert species == ["dog"]
    people, track_ids = video.track_people(FRAME, result, video.new_tracker())
    assert people.boxes.cls.tolist() == [0.0] and len(track_ids) == 1


def test_a_pet_alone_rests_then_moves_and_leaving_the_view_ends_its_time():
    activity = pets.PetActivity(video.new_tracker())
    assert play(activity, [[dog(100)]] * 15) == {1: pets.RESTING}
    # 30 pixels a frame is far more than 0.15 of the box diagonal a second.
    play(activity, [[dog(100 + 30 * step)] for step in range(1, 12)], start=1.5)
    assert activity.states == {1: pets.MOVING}
    # Out of view from 2.6 s to 4 s: no activity is counted for that time.
    play(activity, [[]] * 14, start=2.6)
    activity.close(4.0)
    report = activity.report()["pets"]
    assert len(report) == 1 and report[0]["species"] == "dog"
    intervals = [(row["activity"], row["start_seconds"], row["end_seconds"]) for row in report[0]["intervals"]]
    assert intervals[0][0] == pets.RESTING and intervals[0][1] == 1.0
    assert intervals[-1][0] == pets.MOVING and intervals[-1][2] == 2.6
    assert report[0]["resting_seconds"] + report[0]["moving_seconds"] <= 2.6
    assert report[0]["segments"][0]["end_seconds"] <= 2.6 + 1e-9


def test_a_slow_drift_keeps_the_last_reading():
    activity = pets.PetActivity(video.new_tracker())
    play(activity, [[dog(100)]] * 12)
    # 0.6 pixels a frame is 6 pixels a second: 0.07 of the diagonal, between resting and moving.
    play(activity, [[dog(100 + .6 * step)] for step in range(1, 20)], start=1.2)
    assert activity.states == {1: pets.RESTING}


def test_a_carried_pet_reads_carried_and_is_resting_or_moving_again_once_put_down():
    activity = pets.PetActivity(video.new_tracker())
    person = (1, [80, 50, 260, 390])
    play(activity, [[dog(120 + 5 * step, 150)] for step in range(12)], people=[person])
    assert activity.states == {1: pets.CARRIED}
    # Put down beside the person, walks clear of them, then stays still.
    play(activity, [[dog(175 + 15 * step, 150 + 15 * step)] for step in range(1, 9)], people=[person], start=1.2)
    assert activity.states == {1: pets.MOVING}
    play(activity, [[dog(295, 270)]] * 15, people=[person], start=2.0)
    assert activity.states == {1: pets.RESTING}
    activity.close(3.5)
    kinds = [row["activity"] for row in activity.report()["pets"][0]["intervals"]]
    assert kinds == [pets.CARRIED, pets.MOVING, pets.RESTING]


def test_two_pets_crossing_end_their_segments_so_neither_activity_is_attributed_across_the_crossing():
    activity = pets.PetActivity(video.new_tracker())
    frames = [[dog(50 + 20 * step), [500 - 20 * step, 200, 560 - 20 * step, 260, .9, 15]] for step in range(23)]
    play(activity, frames)
    activity.close(2.3)
    report = activity.report()["pets"]
    assert sorted(pet["species"] for pet in report) == ["cat", "dog"]
    for pet in report:
        assert len(pet["segments"]) >= 2
        assert pet["segments"][0]["ended_by"] != "coverage"


def test_household_pets_are_assigned_only_when_unambiguous_and_never_make_the_room_occupied(preview_server):
    from test_arrivals import call
    from home_tower.presence import PRESENT

    open_preview, show = preview_server
    httpd = open_preview()
    assert call(httpd, "/pets", {"name": "Miso", "species": "hamster"})[0] == 400
    miso = call(httpd, "/pets", {"name": "Miso", "species": "cat"})[1]["id"]
    assert call(httpd, "/pets", {"name": "miso", "species": "dog"})[0] == 400
    rex = call(httpd, "/pets", {"name": "Rex", "species": "dog"})[1]["id"]

    # A cat rests in view for 10 seconds with nobody in the room, then leaves.
    show(httpd, [], 10, pets=[[300, 300, 380, 360, "cat"]])
    assert httpd.preview.room.state != PRESENT
    assert call(httpd, "/household")[1]["pets_in_view"] == [{"species": "cat", "activity": pets.RESTING}]
    show(httpd, [], 4)
    household = call(httpd, "/household")[1]
    assert household["species"] == ["cat", "dog"]
    [segment] = household["pet_segments"]
    # The only cat in the household gets the segment; the first reading needs a second of history.
    assert (segment["species"], segment["pet"], segment["ended_by"]) == ("cat", miso, "absent")
    # Times are saved as millisecond UTC text, so a duration can round one millisecond either way.
    assert segment["activity_seconds"] == {pets.RESTING: pytest.approx(8.0, abs=.002)}
    assert {pet["name"]: pet["activity_seconds"][pets.RESTING] for pet in household["pets"]} == {
        "Miso": pytest.approx(8.0, abs=.002), "Rex": 0}

    # With a second cat, a new cat segment waits for the household to say which cat it was.
    tofu = call(httpd, "/pets", {"name": "Tofu", "species": "cat"})[1]["id"]
    # A new track is confirmed on its second sighting and read from its third, so 10 seconds give 4 of resting.
    show(httpd, [], 10, pets=[[100, 300, 180, 360, "cat"]])
    httpd.preview.disconnect()
    newest = call(httpd, "/household")[1]["pet_segments"][0]
    assert newest["pet"] is None and newest["ended_by"] == "coverage"
    assert call(httpd, "/pets/assign", {"segment": newest["id"], "pet": rex})[0] == 400
    assert call(httpd, "/pets/assign", {"segment": 999, "pet": tofu})[0] == 404
    assert call(httpd, "/pets/assign", {"segment": newest["id"], "pet": "Tofu"})[0] == 400
    assert call(httpd, "/pets/assign", {"segment": newest["id"], "pet": tofu}) == (
        200, {"segment": newest["id"], "pet": tofu})
    totals = {pet["name"]: pet["activity_seconds"][pets.RESTING] for pet in call(httpd, "/household")[1]["pets"]}
    assert totals == {"Miso": pytest.approx(8.0, abs=.002), "Rex": 0, "Tofu": pytest.approx(4.0, abs=.002)}


def test_a_pet_on_the_tv_screen_is_not_in_the_room():
    from home_tower.tv import filter_screen_people
    screen = [100, 50, 400, 250]
    result = detections([dog(200, 100), dog(420, 300), [150, 80, 220, 230, .9, 0]])
    kept = filter_screen_people(result, screen)
    assert kept.boxes.xyxy.tolist() == [[420.0, 300.0, 480.0, 360.0]]


def test_duplicate_species_box_is_dropped_and_brief_dropout_keeps_motion_history():
    # One animal detected as both dog (0.85) and cat (0.45): keep only the stronger dog detection.
    dup = detections([[100, 100, 200, 200, .45, 15], [102, 102, 198, 198, .85, 16]])
    _, species = pets.pet_detections(dup, .1)
    assert species == ["dog"]
    # Two overlapping dogs of the same species are both kept so crossings still split segments.
    two_dogs = detections([[100, 100, 200, 200, .85, 16], [130, 120, 240, 230, .75, 16]])
    _, species = pets.pet_detections(two_dogs, .1)
    assert species == ["dog", "dog"]

    # A 0.2s detection dropout does not wipe out the 1s motion window.
    activity = pets.PetActivity(video.new_tracker())
    play(activity, [[dog(100)]] * 12)
    assert activity.states == {1: pets.RESTING}
    play(activity, [[]], start=1.2)
    assert play(activity, [[dog(100)]], start=1.4) == {1: pets.RESTING}
    # Walking toward the camera grows the box diagonal with the centre fixed: reads moving.
    play(activity, [[100 - 3 * s, 200 - 3 * s, 160 + 3 * s, 260 + 3 * s, .9, 16] for s in range(1, 12)], start=1.5)
    assert activity.states == {1: pets.MOVING}


def test_live_frame_returns_only_the_drawings_on_a_transparent_overlay(preview_server):
    # The page plays the camera video itself, so /frame sends the labels alone: a PNG that is clear wherever nothing
    # was drawn, with no camera pixels in it.
    import threading
    import uuid
    from urllib.request import Request, urlopen

    import cv2

    open_preview, show = preview_server
    httpd = open_preview()
    show(httpd, [], 2, pets=[[200, 150, 320, 270, "dog"]])
    base = f"http://127.0.0.1:{httpd.server_port}"
    camera = np.full((480, 640, 3), 120, np.uint8)
    jpeg = cv2.imencode(".jpg", camera)[1].tobytes()
    reply = {}

    def client():
        request = Request(base + "/frame", data=jpeg, headers={
            "Origin": base, "Content-Type": "image/jpeg", "X-Camera-Session": str(uuid.uuid4())})
        with urlopen(request, timeout=10) as response:
            reply.update(type=response.headers.get_content_type(), presence=response.headers["X-Room-Presence"],
                         body=response.read())

    thread = threading.Thread(target=client)
    thread.start()
    httpd.handle_request()
    thread.join()
    assert reply["type"] == "image/png" and reply["presence"]
    overlay = cv2.imdecode(np.frombuffer(reply["body"], np.uint8), cv2.IMREAD_UNCHANGED)
    assert overlay.shape == (480, 640, 4)
    drawn = overlay[..., 3] == 255
    assert set(np.unique(overlay[..., 3])) == {0, 255}
    assert not drawn[0:100, 0:100].any()  # far from the dog: clear
    assert drawn[150, 200:320].any() and drawn[150:270, 200].any()  # the dog's box outline is drawn
    assert not (overlay[drawn][:, :3] == 120).all(axis=1).any()  # and no camera pixel is sent
