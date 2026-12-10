import pytest

from home_tower import feeding
from home_tower.feeding import BowlVisits
from home_tower.pets import MOVING, RESTING

SIZE = (600, 400)
BOWL = [.5, .7, .6, .8]  # pixels 300-360 x 280-320
AT_BOWL = [280, 250, 380, 330]
BESIDE = [100, 250, 200, 330]


def play(visits, frames, start=0.0, step=.5):
    """Observe each frame's [(track, box, species, activity)] at step-second intervals; returns the next time."""
    now = start
    for pets in frames:
        visits.observe(SIZE, [(track, box, species) for track, box, species, _ in pets],
                       {track: activity for track, _, _, activity in pets}, now)
        now += step
    return now


def spans(visits):
    return [(track, species, start, end, seconds) for track, species, start, end, seconds in visits.visits]


def test_a_sustained_stop_at_the_bowl_is_one_visit_and_looking_up_keeps_it():
    visits = BowlVisits(BOWL)
    now = play(visits, [[(1, AT_BOWL, "dog", RESTING)]] * 12)  # 0-6 s at the bowl
    now = play(visits, [[(1, BESIDE, "dog", RESTING)]] * 4, now)  # looks away 6-8 s
    now = play(visits, [[(1, AT_BOWL, "dog", RESTING)]] * 6, now)  # back 8-11 s
    visits.close(now)
    assert spans(visits) == [(1, "dog", 0.0, 11.0, 9.0)]


def test_walking_past_or_a_short_stop_is_not_a_visit():
    visits = BowlVisits(BOWL)
    now = play(visits, [[(1, AT_BOWL, "cat", MOVING)]] * 20)  # crosses the bowl while moving
    now = play(visits, [[(1, AT_BOWL, "cat", RESTING)]] * 6, now)  # stops for 3 s
    visits.close(now)
    assert visits.visits == []


def test_a_return_after_a_minute_is_a_second_visit():
    visits = BowlVisits(BOWL)
    now = play(visits, [[(1, AT_BOWL, "dog", RESTING)]] * 12)
    now = play(visits, [[]] * 125, now)  # gone for 62.5 s
    now = play(visits, [[(1, AT_BOWL, "dog", RESTING)]] * 12, now)
    visits.close(now)
    assert [(start, end) for _, _, start, end, _ in spans(visits)] == [(0.0, 6.0), (68.5, 74.5)]


def test_two_pets_sharing_the_bowl_each_get_a_visit_and_people_make_none():
    visits = BowlVisits(BOWL)
    # The detector never gives people to the bowl: a person refilling it is not in the pet list.
    now = play(visits, [[(1, AT_BOWL, "cat", RESTING), (2, [290, 260, 370, 340], "cat", RESTING)]] * 14)
    visits.close(now)
    assert [(track, seconds) for track, _, _, _, seconds in spans(visits)] == [(1, 7.0), (2, 7.0)]


def test_coverage_ending_ends_the_visit_and_no_bowl_reads_nothing():
    visits = BowlVisits(BOWL)
    now = play(visits, [[(1, AT_BOWL, "dog", None)]] * 12)  # unread pets can be at the bowl
    visits.close()
    assert spans(visits) == [(1, "dog", 0.0, 5.5, 5.5)]
    assert BowlVisits(None).observe(SIZE, [(1, AT_BOWL, "dog")], {}, now) is None
    assert feeding.parse_bowl("0.5, 0.7, 0.6, 0.8") == BOWL
    with pytest.raises(ValueError):
        feeding.parse_bowl([.6, .7, .5, .8])


def test_review_overlay_draws_the_bowl_and_who_is_at_it(monkeypatch):
    import numpy as np
    from home_tower import compare_video as video
    from home_tower.tv import TvWatchTracker
    labels = []
    monkeypatch.setattr(video, "_outlined_text", lambda view, text, position, color=None: labels.append(text))
    visits = BowlVisits(BOWL)
    play(visits, [[(1, AT_BOWL, "dog", RESTING)]])
    video.draw_review(np.zeros((400, 600, 3), np.uint8), [], {}, {}, TvWatchTracker(None), set(), 0.0,
                      bowl_visits=visits)
    assert labels == ["bowl, 1 at it"]


def test_household_feeding_visits_go_to_the_pet_and_show_its_usual_hour(preview_server):
    from datetime import datetime, timedelta, timezone
    from test_arrivals import call

    open_preview, show = preview_server
    httpd = open_preview()
    assert call(httpd, "/bowl", {"bowl": [.6, .7, .5, .8]})[0] == 400
    assert call(httpd, "/bowl", {})[0] == 400
    bowl = [.45, .6, .55, .7]  # pixels 288-352 x 288-336 on the fixture's 640x480 frame
    assert call(httpd, "/bowl", {"bowl": bowl}) == (200, {"bowl": bowl})
    miso = call(httpd, "/pets", {"name": "Miso", "species": "cat"})[1]["id"]
    show(httpd, [], 20, pets=[[270, 270, 370, 350, "cat"]])
    assert call(httpd, "/household")[1]["at_bowl"] == 1
    show(httpd, [], 4)
    httpd.preview.disconnect()

    household = call(httpd, "/household")[1]
    assert household["bowl"] == bowl
    [visit] = household["feeding"]
    # The tracker confirms tracks on its first frame at once, so the cat is at the bowl from 0 until it left at 20 s.
    assert (visit["species"], visit["pet"]) == ("cat", miso)
    assert visit["at_bowl_seconds"] == pytest.approx(20.0, abs=.002)
    hour = datetime.fromisoformat(visit["started_at_utc"].replace("Z", "+00:00")).hour
    assert household["feeding_habits"] == [{"pet": miso, "visits": 1, "per_day": 0.14, "usual_hours_utc": []}]
    records = httpd.preview.household
    # A visit a day earlier in the same hour, by a track whose segment went to Miso as the only cat.
    start = datetime.now(timezone.utc).replace(hour=hour) - timedelta(days=1)
    end = start + timedelta(seconds=30)
    records.record_pet_segments("earlier", [(1, "cat", feeding._utc(start), feeding._utc(end), "absent")])
    records.record_feeding_visits("earlier", [(1, "cat", feeding._utc(start), feeding._utc(end), 30.0)])
    records.record_feeding_visits("unassigned", [(1, "cat", feeding._utc(start), feeding._utc(end), 30.0)])
    shown, habits = feeding.household_feeding(records, datetime.now(timezone.utc) - timedelta(hours=24),
                                              datetime.now(timezone.utc))
    assert len(shown) == 1
    # A track with no assigned segment counts toward no pet.
    assert habits == [{"pet": miso, "visits": 2, "per_day": 0.29, "usual_hours_utc": [hour]},
                      {"pet": None, "visits": 1, "per_day": 0.14, "usual_hours_utc": []}]
    # A segment ending at the exact instant a visit starts does not share attribution with the new segment.
    nori = call(httpd, "/pets", {"name": "Nori", "species": "cat"})[1]["id"]
    t0 = start - timedelta(days=2)
    t1 = t0 + timedelta(seconds=30)
    t2 = t1 + timedelta(seconds=30)
    records.record_pet_segments("boundary", [(1, "cat", feeding._utc(t0), feeding._utc(t1), "crowded"),
                                           (1, "cat", feeding._utc(t1), feeding._utc(t2), "absent")])
    by_start = {seg["started_at_utc"]: seg["id"] for seg in records.pet_segments("")}
    records.assign_pet(by_start[feeding._utc(t0)], miso)
    records.assign_pet(by_start[feeding._utc(t1)], nori)
    records.record_feeding_visits("boundary", [(1, "cat", feeding._utc(t1), feeding._utc(t2), 30.0)])
    [visit_boundary] = [v for v in records.feeding_visits(feeding._utc(t0)) if v["started_at_utc"] == feeding._utc(t1)]
    assert visit_boundary["pet"] == nori


def test_frontal_and_closeup_views_reaching_down_into_the_bowl_count_as_visits():
    # A dog filmed from low in front: its box reaches down into the top 10% of the bowl while overlapping sideways.
    visits = BowlVisits(BOWL)  # pixels 300-360 x 280-320
    frontal = [285, 100, 375, 284]
    behind = [285, 100, 375, 278]
    below = [285, 315, 375, 390]
    now = play(visits, [[(1, behind, "dog", RESTING)]] * 12)
    now = play(visits, [[(1, below, "dog", RESTING)]] * 12, now)
    assert visits.visits == []
    now = play(visits, [[(1, frontal, "dog", RESTING)]] * 12, now)
    visits.close(now)
    assert len(spans(visits)) == 1 and spans(visits)[0][4] == 6.0
