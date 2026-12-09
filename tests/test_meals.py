import pytest

from home_tower import meals
from home_tower.meals import MEAL, POSSIBLE, TableTimeline, mouth_distance, score_meals

MINUTE = 60.0
SIZE = (640, 480)
TABLE = [0.3, 0.5, 0.7, 0.8]  # x 192-448, y 240-384 in a 640 x 480 frame
SEATED = [200, 150, 300, 420]  # mostly inside the table area widened by TABLE_MARGIN
SEATED_TOO = [320, 150, 420, 420]
ACROSS_ROOM = [550, 100, 630, 470]


def joints(hand="down", x=250, top=150, confidence=.9):
    """17x3 COCO joints: nose, shoulders 40 px apart, and the right wrist at the mouth, halfway, or on the table."""
    points = [[0.0, 0.0, 0.0] for _ in range(17)]
    points[meals.NOSE] = [x, top + 15, confidence]
    points[meals.LEFT_SHOULDER] = [x - 20, top + 45, confidence]
    points[meals.RIGHT_SHOULDER] = [x + 20, top + 45, confidence]
    wrist = {"mouth": (x + 5, top + 25), "halfway": (x + 25, top + 35), "down": (x + 15, top + 110)}[hand]
    points[meals.RIGHT_WRIST] = [*wrist, confidence]
    return points


class Table:
    """Observations of the table once a second."""

    def __init__(self, table=TABLE):
        self.timeline = TableTimeline(table)
        self.now = 0.0

    def step(self, people=((1, SEATED, "down"),), postures=None, seconds=1.0):
        people_joints = [(track, box, None if hand is None else joints(hand, x=(box[0] + box[2]) / 2))
                         for track, box, hand in people]
        result = self.timeline.observe(SIZE, people_joints, postures or {}, self.now)
        self.now += seconds
        return result


def test_mouth_distance_is_in_shoulder_widths_and_needs_face_shoulders_and_a_wrist():
    assert mouth_distance(joints("mouth")) == pytest.approx(((5 ** 2 + 10 ** 2) ** .5) / 40)
    assert mouth_distance(joints("down")) > meals.FAR
    assert mouth_distance(None) is None
    assert mouth_distance(joints(confidence=.1)) is None
    no_wrist = joints()
    no_wrist[meals.RIGHT_WRIST][2] = 0
    assert mouth_distance(no_wrist) is None


def test_each_hand_to_mouth_counts_once_and_needs_the_hand_back_down():
    table = Table()
    assert table.step() == {1: 0}
    assert table.step([(1, SEATED, "mouth")]) == {1: 1}
    assert table.step([(1, SEATED, "mouth")]) == {1: 1}  # held at the mouth
    table.step([(1, SEATED, "halfway")])
    assert table.step([(1, SEATED, "mouth")]) == {1: 1}  # never back down
    table.step([(1, SEATED, None)])  # unreadable: the hand stays where it was last seen
    table.step([(1, SEATED, "down")])
    table.step([(1, SEATED, None)])
    assert table.step([(1, SEATED, "mouth")]) == {1: 2}


def test_only_tracked_people_seated_at_the_table_count():
    table = Table()
    table.step([(1, SEATED, "down"), (2, SEATED_TOO, "down"), (3, ACROSS_ROOM, "down"), (None, SEATED, "down")],
               postures={2: "standing"})
    result = table.step([(1, SEATED, "mouth"), (2, SEATED_TOO, "mouth"), (3, ACROSS_ROOM, "mouth"),
                         (None, SEATED, "mouth")], postures={2: "standing"})
    assert result == {1: 1}  # 2 stands at the table, 3 is across the room, and the untracked box is nobody
    assert table.step([(1, SEATED, "down"), (2, SEATED_TOO, "down")], postures={2: "sitting"}) == {1: 1, 2: 0}
    assert table.step([(1, SEATED, "mouth"), (2, SEATED_TOO, "mouth")], postures={2: "sitting"}) == {1: 2, 2: 1}


def test_epochs_add_time_at_the_table_and_readable_time_and_close_with_coverage():
    table = Table()
    for second in range(70):
        hand = None if second < 10 else "mouth" if second % 4 == 0 else "down"
        table.step([(1, SEATED, hand)])
    table.timeline.close(70.0)
    first, second, last = table.timeline.epochs
    assert first == (0.0, 30.0, 1, 30.0, 20.0, 5, False)  # hands unreadable for the first 10 seconds
    assert second == (30.0, 60.0, 1, 30.0, 30.0, 7, False)
    assert last == (60.0, 70.0, 1, 10.0, 10.0, 3, True)
    assert table.timeline.report()["sittings"] == []  # 70 seconds is too short for a meal
    blank = TableTimeline()
    assert blank.observe(SIZE, [(1, SEATED, joints())], {}, 0.0) is None


def epochs(person, start, minutes, gestures_per_epoch=1, readable=30.0, coverage_ended=False, track=None):
    """A person's epochs at the table from start for minutes, the last one marked as ending coverage if asked."""
    count = int(minutes * 2)
    return [(start + index * 30.0, start + index * 30.0 + 30.0, person, person if track is None else track,
             30.0, readable, gestures_per_epoch, coverage_ended and index == count - 1) for index in range(count)]


def kinds(rows):
    return [(sitting["person"], sitting["kind"]) for sitting in score_meals(rows)]


def test_meal_possible_meal_and_sitting_without_eating():
    meal = epochs(1, 0, 10)  # 20 gestures in 10 minutes
    possible = epochs(2, 0, 10, gestures_per_epoch=0)
    possible[3] = possible[3][:6] + (5,) + possible[3][7:]
    not_eating = epochs(3, 0, 10, gestures_per_epoch=0)
    not_eating[0] = not_eating[0][:6] + (2,) + not_eating[0][7:]
    assert kinds(meal + possible + not_eating) == [(1, MEAL), (2, POSSIBLE), (3, None)]
    slow = epochs(4, 0, 30, gestures_per_epoch=0)
    for index in range(0, 60, 5):
        slow[index] = slow[index][:6] + (1,) + slow[index][7:]
    assert kinds(slow) == [(4, POSSIBLE)]  # 12 gestures, but only one every 2.5 minutes


def test_short_sittings_are_left_out_and_two_diners_are_separate():
    assert kinds(epochs(1, 0, 2, gestures_per_epoch=5)) == []
    rows = epochs(1, 0, 10) + epochs(2, 2 * MINUTE, 15)
    sittings = score_meals(rows)
    assert [(s["person"], s["start_seconds"], s["end_seconds"]) for s in sittings] == [
        (1, 0.0, 600.0), (2, 120.0, 1020.0)]


def test_leaving_the_table_briefly_continues_the_sitting_and_longer_ends_it():
    brief = epochs(1, 0, 5) + epochs(1, 6 * MINUTE, 5)
    sitting, = score_meals(brief)
    assert (sitting["start_seconds"], sitting["end_seconds"], sitting["at_table_seconds"]) == (0.0, 660.0, 600.0)
    assert sitting["uncovered_seconds"] == 0
    assert len(score_meals(epochs(1, 0, 5) + epochs(1, 8 * MINUTE, 5))) == 2


def test_a_camera_gap_during_a_meal_joins_it_up_with_the_gap_uncovered():
    rows = epochs(1, 0, 5, coverage_ended=True, track="a") + epochs(1, 15 * MINUTE, 5, track="b")
    sitting, = score_meals(rows)
    assert sitting["kind"] == MEAL and sitting["tracks"] == ["a", "b"] and sitting["first_track"] == "a"
    assert sitting["uncovered_seconds"] == 10 * MINUTE and sitting["at_table_seconds"] == 10 * MINUTE
    later = epochs(1, 0, 5, coverage_ended=True) + epochs(1, 30 * MINUTE, 5)
    assert len(score_meals(later)) == 2


@pytest.mark.parametrize("value", ["0.7,0.5,0.3,0.8", [0, 0, 2, 1]])
def test_parse_table(value):
    assert meals.parse_table(None) is None
    with pytest.raises(ValueError, match="Table"):
        meals.parse_table(value)


def test_review_overlay_shows_the_table_and_each_diners_gestures(monkeypatch):
    import numpy as np
    from home_tower import compare_video as video
    from home_tower.tv import TvWatchTracker

    drawn = []
    monkeypatch.setattr(video, "_outlined_text", lambda view, text, origin, color=None: drawn.append(text))
    table = Table()
    table.step([(1, SEATED, "down"), (2, ACROSS_ROOM, "down")])
    table.step([(1, SEATED, "mouth"), (2, ACROSS_ROOM, "mouth")])
    boxes = [(1, SEATED), (2, ACROSS_ROOM)]
    video.draw_review(np.zeros((480, 640, 3), np.uint8), boxes, {1: 4, 2: 5}, {}, TvWatchTracker(), set(), 2.0,
                      table_timeline=table.timeline)
    assert drawn == ["table", "seg 4 | table 1 to mouth", "seg 5"]


def test_household_meals_are_saved_confirmed_attributed_and_survive_restart(preview_server):
    from test_arrivals import call

    open_preview, show = preview_server
    httpd = open_preview()
    assert call(httpd, "/table", {"table": [0.7, 0.5, 0.3, 0.8]})[0] == 400
    assert call(httpd, "/table", {})[0] == 400
    assert call(httpd, "/table", {"table": TABLE}) == (200, {"table": TABLE})
    profile = call(httpd, "/profiles", {"name": "Asha", "role": "grandparent"})[1]["id"]
    diners = [(1, SEATED), (2, SEATED_TOO)]
    down = {1: joints("down", 250), 2: joints("down", 370)}
    show(httpd, diners, 4, down)
    first = min(segment["id"] for segment in call(httpd, "/household")[1]["segments"])  # track 1 started first
    assert call(httpd, "/assign", {"segment": first, "profile": profile})[0] == 200
    # Track 1 eats for 6 minutes, a mouthful every 8 seconds; track 2 sits beside them and brings a cup up 4 times.
    for step in range(45):
        up = {1: joints("mouth", 250), 2: joints("mouth", 370) if step % 10 == 0 and step < 40 else down[2]}
        show(httpd, diners, 4, up)
        show(httpd, diners, 4, down)
    assert call(httpd, "/household")[1]["at_table"] == {"1": 45, "2": 4}
    show(httpd, [], 4)
    httpd.preview.disconnect()

    household = call(httpd, "/household")[1]
    assert household["table"] == TABLE
    meal, possible = sorted(household["meals"], key=lambda item: item["kind"])
    assert (meal["kind"], meal["profile"], meal["gestures"], meal["confirmed"]) == (MEAL, profile, 45, None)
    assert (possible["kind"], possible["profile"], possible["gestures"]) == (POSSIBLE, None, 4)
    assert 6 * MINUTE <= meal["at_table_seconds"] <= 6.5 * MINUTE and meal["start_utc"].endswith("Z")
    assert household["meal_frequency"] == [{"profile": profile, "meals": 1, "per_day": 0.14}]

    assert call(httpd, "/meals/confirm", {"meal": "nothing:1:2", "confirmed": True})[0] == 404
    assert call(httpd, "/meals/confirm", {"meal": possible["id"], "confirmed": "yes"})[0] == 400
    assert call(httpd, "/meals/confirm", {"meal": possible["id"], "confirmed": True}) == (
        200, {"meal": possible["id"], "confirmed": True})
    household = call(httpd, "/household")[1]
    assert {(item["kind"], item["confirmed"]) for item in household["meals"]} == {(MEAL, None), (MEAL, True)}
    assert household["meal_frequency"] == [{"profile": profile, "meals": 1, "per_day": 0.14},
                                           {"profile": None, "meals": 1, "per_day": 0.14}]
    assert call(httpd, "/meals/confirm", {"meal": possible["id"], "confirmed": False})[0] == 200
    httpd.preview.history.db.close()

    restarted = call(open_preview(), "/household")[1]
    assert [item["kind"] for item in restarted["meals"]] == [MEAL]  # not a meal: gone from the list and counts
    assert restarted["meal_frequency"] == [{"profile": profile, "meals": 1, "per_day": 0.14}]
    assert call(httpd := open_preview(), "/meals/confirm", {"meal": possible["id"], "confirmed": None})[0] == 200
    assert len(call(httpd, "/household")[1]["meals"]) == 2  # the answer withdrawn: a possible meal again
