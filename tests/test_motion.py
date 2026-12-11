import math

import numpy as np
import pytest

from home_tower import motion
from skeletons import box_of, squat, still, wave, window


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
