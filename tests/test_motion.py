import math

import numpy as np
import pytest

from home_tower import motion
from skeletons import box_of, sit_down, squat, still, wave, window


def test_resample_interpolates_short_gaps_only():
    times = np.array([0.0, .1, .2, 1.2, 1.3])
    values = np.array([[0.0], [1.0], [2.0], [12.0], [13.0]])
    grid = np.array([.05, .2, .7, 1.25])
    out = motion.resample(times, values, grid)
    assert out[0, 0] == pytest.approx(.5)
    assert out[1, 0] == 2.0
    assert math.isnan(out[2, 0])  # 1 s between .2 and 1.2: never bridged
    assert out[3, 0] == pytest.approx(12.5)


def test_resample_keeps_unseen_joints_unseen():
    times = np.array([0.0, .1, .2])
    values = np.array([[0.0], [np.nan], [2.0]])
    out = motion.resample(times, values, np.array([.05, .15, .2]))
    assert np.isnan(out[:2, 0]).all() and out[2, 0] == 2.0


def test_buffer_uses_timestamps_and_keeps_order():
    buffer = motion.MotionBuffer((640, 480), keep=1.4)
    for t in (0.0, .3, .3, .2, .45, 1.6):
        buffer.add(t, [0, 0, 10, 10], None)
    assert list(buffer.times) == [.3, .45, 1.6]  # repeated and earlier times dropped; older than keep forgotten
    assert np.isnan(buffer.window().joints).all()


def test_buffer_holds_a_recording_but_not_forever():
    buffer = motion.MotionBuffer((640, 480), keep=1.0)
    buffer.add(0.0, [0, 0, 10, 10], None)
    buffer.hold_from = 0.0
    buffer.add(1.5, [0, 0, 10, 10], None)
    assert buffer.first == 0.0
    buffer.add(3.0, [0, 0, 10, 10], None)
    assert buffer.first == 1.5  # at most twice keep


def test_truncate_forgets_what_came_after_a_back_dated_end():
    buffer = motion.MotionBuffer((640, 480))
    for t in (0.0, 1.0, 2.0, 3.0):
        buffer.add(t, [0, 0, 10, 10], None)
    buffer.truncate(1.5)
    assert list(buffer.times) == [0.0, 1.0]


def test_features_ignore_where_the_person_is_and_how_big():
    near = motion.read_steps(window(wave, 2.0))
    far = motion.read_steps(window(wave, 2.0, x=150.0, y=250.0, torso=50.0))
    vector_near, vector_far = motion.window_vector(near), motion.window_vector(far)
    assert np.allclose(vector_near, vector_far, atol=1e-6)


def test_features_differ_between_movements():
    waving = motion.window_vector(motion.read_steps(window(wave, 2.0)))
    squatting = motion.window_vector(motion.read_steps(window(squat, 2.0)))
    assert np.sqrt(np.nanmean((waving - squatting) ** 2)) > .05


def test_unseen_body_is_unreadable_not_still():
    seen = window(wave, 2.0)
    seen.joints[:, :, 2] = .1  # every joint below the posture confidence
    steps = motion.read_steps(seen)
    assert steps is None or steps.readable_share == 0
    quality = motion.quality(seen)
    assert quality.readable_share == 0 and not quality.moving


def test_occluded_legs_still_readable():
    hidden = window(wave, 2.0)
    hidden.joints[:, 13:, 2] = 0.0  # knees and ankles hidden
    steps = motion.read_steps(hidden)
    assert steps.readable_share == 1.0


def test_long_gap_is_reported_and_not_filled():
    gappy = window(wave, 3.0, drop=[(1.0, 2.0)])
    steps = motion.read_steps(gappy)
    assert 0 < steps.readable_share < .8
    assert "not seen" in " ".join(motion.quality(gappy).problems())


def test_stillness_and_quality():
    assert motion.is_still(motion.read_steps(window(still, 2.0)))
    assert not motion.is_still(motion.read_steps(window(squat, 2.0)))
    assert motion.quality(window(squat, 2.0)).problems() == []
    assert "did not move" in " ".join(motion.quality(window(still, 2.0)).problems())
    assert "at least" in " ".join(motion.quality(window(squat, .3)).problems())


def test_style_reads_speed_and_duration_not_position():
    slow = window(squat, 4.0, speed=.5)
    fast = window(squat, 2.0, speed=1.0)
    moved = window(squat, 2.0, speed=1.0, x=100.0, torso=60.0)
    style_slow = motion.style_statistics(motion.read_steps(slow), slow.duration)
    style_fast = motion.style_statistics(motion.read_steps(fast), fast.duration)
    style_moved = motion.style_statistics(motion.read_steps(moved), moved.duration)
    assert set(style_fast) == set(motion.STYLE_FIELDS)
    assert style_fast["mean_speed"] > 1.5 * style_slow["mean_speed"]
    assert style_fast["vertical_amplitude"] == pytest.approx(style_slow["vertical_amplitude"], rel=.1)
    for key in ("mean_speed", "vertical_amplitude", "forward_lean_degrees"):
        assert style_moved[key] == pytest.approx(style_fast[key], rel=1e-3, abs=1e-3)


def test_pack_round_trip_keeps_no_pixels_and_is_compact():
    original = window(wave, 3.0, drop=[(1.0, 1.2)])
    data = motion.pack_window(original)
    assert len(data) < 6000
    back = motion.unpack_window(data, original.frame_size)
    assert np.allclose(back.times, original.times - original.times[0], atol=2e-3)
    posed = np.isfinite(original.joints[:, 0, 0])
    assert np.array_equal(np.isfinite(back.joints[:, 0, 0]), posed)
    assert np.abs(back.joints[posed] - original.joints[posed]).max() < .5
    assert np.allclose(back.boxes, original.boxes, atol=.5)


def test_pack_array_round_trip_without_pickle():
    array = np.linspace(-1, 1, 256)
    assert np.allclose(motion.unpack_array(motion.pack_array(array)), array)
    with pytest.raises(ValueError):
        motion.unpack_array(b"\x80\x04not an array")


def test_box_helper_matches_joints():
    joints = wave(0.0)
    x1, y1, x2, y2 = box_of(joints)
    assert x1 < joints[:, 0].min() and y2 > joints[:, 1].max()


def test_movements_find_a_short_posture_change_between_stillness():
    found = motion.movements(motion.read_steps(window(sit_down, 6.0)))
    assert [movement.kind for movement in found] == [motion.TRANSITION]
    only = found[0]
    assert only.start <= 2.1 and only.end >= 2.7  # it covers the sitting down, from 2.0 to 2.8 s
    assert motion.MIN_MOVEMENT <= only.seconds <= 1.6  # and little of the stillness around it


def test_movements_tell_moving_from_changing_posture_and_from_stillness():
    waving = motion.movements(motion.read_steps(window(wave, 4.0)))
    assert [movement.kind for movement in waving] == [motion.MOVING] and waving[0].seconds > 3.5
    assert motion.movements(motion.read_steps(window(still, 4.0))) == []
    energy, transition = motion.movement_signals(motion.read_steps(window(sit_down, 6.0)))
    assert transition[20:28].max() > motion.TRANSITION_ON and transition[:15].max() < motion.TRANSITION_OFF
    assert energy[40:].max() < motion.MOVING_OFF


def test_movements_end_at_a_pause_and_ignore_a_twitch():
    def wave_pause_wave(t, **placement):
        return wave(t, **placement) if t < 2.0 or t >= 3.5 else wave(2.0, **placement)

    found = motion.movements(motion.read_steps(window(wave_pause_wave, 6.0)))
    assert [movement.kind for movement in found] == [motion.MOVING, motion.MOVING]
    assert found[0].end < 2.5 and found[1].start > 3.2

    def twitch(t, **placement):
        return wave(t, **placement) if 2.0 <= t < 2.3 else wave(2.0, **placement)

    assert motion.movements(motion.read_steps(window(twitch, 5.0))) == []  # shorter than MIN_MOVEMENT


def blips(monkeypatch, steps, at):
    """Make the posture change, for one grid step at each index of at, the only movement signal of steps."""
    transition = np.zeros(len(steps.grid))
    transition[list(at)] = 1.0
    monkeypatch.setattr(motion, "movement_signals", lambda steps: (np.zeros(len(steps.grid)), transition))


def test_the_shortest_movement_is_the_same_whenever_the_window_ends(monkeypatch):
    # A reading's grid ends at the reading's own time, so its steps are a tenth of a second give or take rounding.
    # A posture change of one step is widened to MIN_MOVEMENT, 7.5 steps: always 8 of them, never the 7 that the
    # tracker would not read.
    standing = window(still, 6.0)
    lengths = set()
    for end in np.linspace(5.0, 5.9, 37):
        steps = motion.read_steps(standing, end=float(end))
        blips(monkeypatch, steps, [20])
        (only,) = motion.movements(steps)
        assert only.kind == motion.TRANSITION and only.seconds >= motion.MIN_MOVEMENT
        lengths.add(round(only.seconds, 3))
    assert lengths == {.8}


def test_two_short_posture_changes_widened_into_each_other_are_one_movement(monkeypatch):
    steps = motion.read_steps(window(still, 4.0))
    blips(monkeypatch, steps, [10, 16])  # too far apart to join, near enough for their widened windows to meet
    (only,) = motion.movements(steps)
    assert only.kind == motion.TRANSITION and only.start <= steps.grid[8] and only.end >= steps.grid[18]
    blips(monkeypatch, steps, [10, 24])  # further apart they stay two, one after the other
    first, second = motion.movements(steps)
    assert first.end < second.start and first.seconds >= motion.MIN_MOVEMENT <= second.seconds


def test_movements_need_a_readable_body():
    hidden = window(sit_down, 6.0)
    hidden.joints[:, :, 2] = 0.0
    assert motion.movements(motion.read_steps(hidden)) == []
    assert motion.movements(None) == []


def test_style_reads_reach_coordination_and_the_hand_that_moves():
    waving = window(wave, 3.0)
    style = motion.style_statistics(motion.read_steps(waving), waving.duration)
    assert style["hand_preference"] == 1.0 and style["limb_amplitude"] > .3  # only the right hand waves
    mirrored = window(wave, 3.0)
    left, right = [5, 7, 9, 11, 13, 15, 1, 3], [6, 8, 10, 12, 14, 16, 2, 4]
    centre = mirrored.joints[:, [11, 12], 0].mean(axis=1, keepdims=True)
    mirrored.joints[:, :, 0] = 2 * centre - mirrored.joints[:, :, 0]
    mirrored.joints[:, left + right] = mirrored.joints[:, right + left]
    assert motion.style_statistics(motion.read_steps(mirrored), 3.0)["hand_preference"] == -1.0

    def both(t, **placement):
        from skeletons import reach
        return reach(t, **placement)

    reaching = window(both, 3.0)
    style = motion.style_statistics(motion.read_steps(reaching), reaching.duration)
    assert style["arm_coordination"] > .9 and abs(style["hand_preference"]) < .1  # both arms, together
    resting = window(still, 3.0)
    assert motion.style_statistics(motion.read_steps(resting), 3.0)["hand_preference"] is None


def test_a_slower_camera_bridges_its_own_frame_gaps_up_to_a_cap():
    assert motion.fill_gap(np.arange(0, 3, 1 / 30)) == motion.MAX_FILL_GAP  # recorded clips: unchanged
    assert motion.fill_gap(np.arange(0, 3, .24)) == motion.MAX_FILL_GAP  # above 4.2 fps: unchanged
    assert motion.fill_gap(np.arange(0, 3, .4)) == pytest.approx(motion.BRIDGE_INTERVALS * .4)
    assert motion.fill_gap(np.arange(0, 6, 1.0)) == motion.MAX_BRIDGE_GAP  # 1 fps: never more than the cap


def test_low_rate_recording_of_a_movement_is_usable():
    for hz in (2.0, 2.5, 3.0):
        recording = window(squat, 3.0, hz=hz)
        assert motion.quality(recording, 0.0, 3.0).problems() == [], hz
        assert motion.read_steps(recording).readable_share >= motion.MIN_READABLE_SHARE


def test_insufficient_low_rate_recordings_are_still_refused():
    gone = window(squat, 4.0, hz=2.5, drop=[(1.2, 2.8)])  # not seen for 1.6 s: longer than any bridge
    gone = motion.Window(*(part[np.isfinite(gone.joints[:, 0, 0])] for part in (gone.times, gone.boxes, gone.joints)),
                         gone.frame_size)
    assert "not seen" in " ".join(motion.quality(gone, 0.0, 4.0).problems())
    lost = window(squat, 3.0, hz=2.5, drop=[(.3, 2.9)])  # frames arrive but the pose is missing from most
    assert motion.quality(lost, 0.0, 3.0).problems()
    few = window(squat, 1.2, hz=2.5)  # three frames
    assert "only 3 frames" in " ".join(motion.quality(few, 0.0, 1.2).problems())
    slow = window(squat, 3.0, hz=2.5)
    assert "about 2.5 frames a second" in " ".join(motion.quality(gone, 0.0, 4.0).problems())
    assert motion.quality(slow, 0.0, 3.0).frame_rate == pytest.approx(2.5)


def test_quality_counts_gaps_from_record_to_stop():
    early = window(squat, 2.0)  # seen only in the first 2 s of a 4 s recording: they left before Stop
    assert motion.quality(early).problems() == []
    problems = motion.quality(early, 0.0, 4.0).problems()
    assert any("not seen for 2.1 s" in problem for problem in problems)
    assert motion.quality(early, 0.0, 4.0).duration == 4.0


def test_recorded_movement_is_found_where_it_happened():
    from skeletons import sit_down
    stream = window(lambda t: sit_down(t, at=3.0, seconds=.8), 6.0)
    found = motion.recorded_movement(stream, 2.0, 5.0)
    assert found.movement is not None and found.count == 1
    assert 2.0 <= found.movement.start <= 3.0 and 3.8 <= found.movement.end <= 5.0
    assert motion.recorded_movement(window(still, 4.0), 1.0, 4.0).movement is None


def test_a_recording_is_trimmed_to_its_movement_within_record_and_stop():
    from skeletons import sit_down
    stream = window(lambda t: sit_down(t, at=3.0, seconds=.8), 6.0)
    found = motion.recorded_movement(stream, 1.0, 5.5)  # Record pressed 2 s early: reaction time
    kept = motion.trimmed(stream, found, 1.0, 5.5)
    assert found.movement.start - .01 <= kept.times[0] and kept.times[-1] <= found.movement.end + .01
    assert kept.duration < 3.0
    nothing = motion.recorded_movement(window(still, 4.0), 1.0, 4.0)
    assert motion.trimmed(window(still, 4.0), nothing, 1.0, 4.0).duration == pytest.approx(2.9)  # kept whole
