from math import hypot

import cv2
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


def play(activity, frames, people=(), start=0.0, step=.1, images=None):
    """Observe each frame's pet rows at step-second intervals and return the last observation's states.

    Without images the room is blank, so only the boxes can show movement.
    """
    states = {}
    for index, rows in enumerate(frames):
        image = FRAME if images is None else images[index]
        states = activity.observe(image, detections(rows), list(people), start + index * step, .1)
    return states


def pattern(seed):
    """A smooth random pattern the size of FRAME, for the flow to follow."""
    noise = np.random.default_rng(seed).integers(0, 256, FRAME.shape[:2]).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 4)
    return (smooth - smooth.min()) / (smooth.max() - smooth.min()) * 255


def slide(image, pixels):
    return cv2.warpAffine(image, np.float32([[1, 0, pixels], [0, 1, 0]]), image.shape[1::-1],
                          borderMode=cv2.BORDER_REFLECT)


ROOM, COAT = pattern(1), pattern(2)
PET = [200, 100, 400, 300]


def scene(coat=0.0, camera=0.0):
    """A room with a pet filling the PET box. Its coat has slid coat pixels sideways inside the box, as a body
    moving in place does, and the camera has panned camera pixels, taking the room and the pet with it."""
    room = ROOM.copy()
    room[PET[1]:PET[3], PET[0]:PET[2]] = slide(COAT, coat)[PET[1]:PET[3], PET[0]:PET[2]]
    return cv2.cvtColor(slide(room, camera).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def watch(coat_speed, camera_speed=0.0, frames=21):
    """A dog in the PET box for 2 seconds, its coat and the camera moving at these pixels a second."""
    activity = pets.PetActivity(video.new_tracker())
    shifts = [index * .1 for index in range(frames)]
    states = play(activity, [[[PET[0] + camera_speed * t, PET[1], PET[2] + camera_speed * t, PET[3], .9, 16]]
                             for t in shifts], images=[scene(coat_speed * t, camera_speed * t) for t in shifts])
    return activity, states


def readings(steps):
    """Read one dog through [(box x, body speed or None)] at 0.1 s steps: each step's reading."""
    activity = pets.PetActivity(None)
    return [activity.read([(1, [x, 200, x + 60, 260], "dog")], {} if speed is None else {1: speed}, [],
                          index * .1).get(1) for index, (x, speed) in enumerate(steps)]


def dog(x, y=200, size=60, confidence=.9):
    return [x, y, x + size, y + size, confidence, 16]


def test_pet_detections_leave_people_out_and_people_tracking_leaves_pets_out():
    result = detections([[10, 10, 100, 300, .9, 0], dog(200), [400, 100, 450, 150, .05, 15]])
    kept, species = pets.pet_detections(result, .1)
    assert species == ["dog"]
    people, track_ids = video.track_people(FRAME, result, video.new_tracker())
    assert people.boxes.cls.tolist() == [0.0] and len(track_ids) == 1


def test_a_pet_alone_is_still_then_moves_and_leaving_the_view_ends_its_time():
    activity = pets.PetActivity(video.new_tracker())
    assert play(activity, [[dog(100)]] * 15) == {1: pets.STILL}
    # 30 pixels a frame is far more than 0.15 of the box diagonal a second.
    play(activity, [[dog(100 + 30 * step)] for step in range(1, 12)], start=1.5)
    assert activity.states == {1: pets.MOVING}
    # Out of view from 2.6 s to 4 s: no activity is counted for that time.
    play(activity, [[]] * 14, start=2.6)
    activity.close(4.0)
    report = activity.report()["pets"]
    assert len(report) == 1 and report[0]["species"] == "dog"
    intervals = [(row["activity"], row["start_seconds"], row["end_seconds"]) for row in report[0]["intervals"]]
    assert intervals[0][0] == pets.STILL and intervals[0][1] == 1.0
    assert intervals[-1][0] == pets.MOVING and intervals[-1][2] == 2.6
    assert report[0]["still_seconds"] + report[0]["moving_seconds"] <= 2.6
    assert report[0]["segments"][0]["end_seconds"] <= 2.6 + 1e-9


def test_body_speed_is_the_movement_inside_the_box_whatever_the_camera_does():
    diagonal = hypot(PET[2] - PET[0], PET[3] - PET[1])
    for pixels_a_second in (5, 20):
        activity, _ = watch(pixels_a_second)
        assert activity.last_speeds[1] == pytest.approx(pixels_a_second / diagonal, rel=.3)
    # A motionless pet reads no speed, and neither does one the camera pans across.
    assert watch(0)[0].last_speeds[1] < pets.STILL_SPEED / 5
    assert watch(0, camera_speed=20)[0].last_speeds[1] < pets.STILL_SPEED


def test_a_pet_moving_in_place_is_moving_one_lying_awake_is_resting_and_a_motionless_one_is_still():
    # Playing or chewing: the body moves 0.07 of the box diagonal a second while the box stays where it is.
    activity, states = watch(20)
    assert states == {1: pets.MOVING}
    # Moving in place is not crossing the frame, so a pet eating at its bowl still counts as stopped there.
    assert activity.travelling == set()
    # Lying awake, the head turning: 0.018 of the diagonal a second.
    assert watch(5)[1] == {1: pets.RESTING}
    assert watch(0)[1] == {1: pets.STILL}
    # A camera panning across a motionless pet doesn't wake it: only its box travels.
    assert watch(0, camera_speed=3)[1] == {1: pets.STILL}


def test_between_the_speeds_the_last_reading_holds_and_only_a_measured_motionless_pet_is_still():
    moving, between, resting, still = pets.MOVING_SPEED * 2, (pets.MOVING_SPEED + pets.RESTING_SPEED) / 2, \
        pets.RESTING_SPEED / 2, pets.STILL_SPEED / 2
    phases = [moving, between, resting, between, still, between, moving]
    read = readings([(100, speed) for speed in phases for _ in range(12)])
    # Each phase is read once its 12 steps fill the one-second window.
    assert read[11::12] == [pets.MOVING, pets.MOVING, pets.RESTING, pets.RESTING, pets.STILL, pets.RESTING,
                            pets.MOVING]
    # A box drifting 0.07 of its diagonal a second, between resting and moving, is never still.
    assert readings([(100 + .6 * step, still) for step in range(15)])[-1] == pets.RESTING
    # Without a speed, as when frames are too far apart to compare, a box at rest is resting, never still.
    assert readings([(100, None)] * 15)[-1] == pets.RESTING
    assert readings([(100 + .6 * step, None) for step in range(15)])[-1] is None


def test_a_carried_pet_reads_carried_and_is_resting_or_moving_again_once_put_down():
    activity = pets.PetActivity(video.new_tracker())
    person = (1, [80, 50, 260, 390])
    play(activity, [[dog(120 + 5 * step, 150)] for step in range(12)], people=[person])
    assert activity.states == {1: pets.CARRIED}
    # Put down beside the person, walks clear of them, then stays still.
    play(activity, [[dog(175 + 15 * step, 150 + 15 * step)] for step in range(1, 9)], people=[person], start=1.2)
    assert activity.states == {1: pets.MOVING}
    play(activity, [[dog(295, 270)]] * 15, people=[person], start=2.0)
    assert activity.states == {1: pets.STILL}
    activity.close(3.5)
    kinds = [row["activity"] for row in activity.report()["pets"][0]["intervals"]]
    assert kinds == [pets.CARRIED, pets.MOVING, pets.STILL]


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
    assert activity.states == {1: pets.STILL}
    play(activity, [[]], start=1.2)
    assert play(activity, [[dog(100)]], start=1.4) == {1: pets.STILL}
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
