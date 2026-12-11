import time

import numpy as np
import pytest

from home_tower import actions, motion
from home_tower.household import TrackSegments
from skeletons import box_of, reach, squat, still, wave, window

NAMES = {1: "wave", 2: "squat"}


def library(encoder=None, shots=3):
    encoder = encoder or actions.FeatureEncoder()
    demonstrations = []
    for index in range(shots):
        demonstrations.append((1, window(wave, 2.0, speed=1 + .05 * index, x=250 + 30 * index), index))
        demonstrations.append((2, window(squat, 2.0, speed=1 + .05 * index, torso=90 + 5 * index), 10 + index))
    return actions.build_library(encoder, NAMES, demonstrations)


@pytest.mark.parametrize("encoder", [actions.FeatureEncoder(), actions.DTWEncoder()])
def test_taught_actions_are_recognized_where_and_however_big_they_happen(encoder):
    known = library(encoder)
    for movement, name in ((wave, "wave"), (squat, "squat")):
        reading = known.classify(encoder.encode(window(movement, 2.0, x=420, y=260, torso=70)))
        assert (reading.state, reading.name) == (actions.RECOGNIZED, name)
        assert .5 <= reading.score <= 1


def test_unfamiliar_movement_is_unknown_not_a_new_action():
    known = library()
    reading = known.classify(known.encoder.encode(window(reach, 2.0)))
    assert reading.state == actions.UNKNOWN and reading.name is None


def test_standing_still_is_still_and_hidden_body_is_insufficient():
    known = library()
    assert known.classify(known.encoder.encode(window(still, 2.0))).state == actions.STILL
    hidden = window(wave, 2.0)
    hidden.joints[:, :, 2] = 0.0
    assert known.classify(known.encoder.encode(hidden)).state == actions.INSUFFICIENT
    gappy = window(wave, 2.0, drop=[(.3, 1.6)])
    assert known.classify(known.encoder.encode(gappy)).state == actions.INSUFFICIENT


def test_one_demonstration_is_enough_to_learn_an_action():
    encoder = actions.FeatureEncoder()
    known = actions.build_library(encoder, NAMES, [(1, window(wave, 2.0), 1), (2, window(squat, 2.0), 2)])
    reading = known.classify(encoder.encode(window(wave, 2.0, x=200, speed=1.05)))
    assert reading.name == "wave"


def test_nearer_second_action_means_no_decision():
    encoder = actions.FeatureEncoder()
    same = window(wave, 2.0)
    known = actions.build_library(encoder, NAMES, [(1, same, 1), (2, window(wave, 2.0, speed=1.02), 2)])
    reading = known.classify(encoder.encode(window(wave, 2.0, speed=1.01)))
    assert reading.state != actions.RECOGNIZED  # both actions match about as well: the margin isn't met


def test_mislabelled_demonstration_is_flagged():
    known = library()
    squatting = known.encoder.encode(window(squat, 2.0, speed=1.02)).embedding
    assert known.suspicious(1, squatting) == "squat"
    assert known.suspicious(2, squatting) is None


def test_window_lengths_round_to_shared_values():
    assert actions.window_seconds([1.9, 2.1, 2.2]) == 2.0
    assert actions.window_seconds([.1]) == .5
    assert actions.window_seconds([30.0]) == actions.MAX_WINDOW
    assert actions.window_seconds([1.4], rounding=1.0) == 1.0


def test_unknown_encoder_choice_is_refused_and_missing_weights_fall_back(tmp_path):
    with pytest.raises(ValueError):
        actions.load_encoder("nonsense")
    encoder, note = actions.load_encoder("stgcnpp", weights=tmp_path / "missing.pth")
    assert isinstance(encoder, actions.FeatureEncoder) and "not found" in note


def run(tracker, segments, movements, start=0.0, seconds=6.0, hz=10.0, crowd_from=None):
    """Feed tracks {track: (movement, x)} to TrackSegments and the tracker; from crowd_from on, all boxes overlap."""
    for step in range(int(seconds * hz)):
        now = start + step / hz
        people = []
        for track, (movement, x) in movements.items():
            joints = movement(now - start, x=x if crowd_from is None or now < crowd_from else 320)
            people.append((track, box_of(joints), joints))
        ids = segments.observe([(track, box) for track, box, _ in people], now)
        tracker.observe(people, ids, now, (640, 480))
    return start + seconds


def test_tracker_turns_readings_into_intervals_per_segment():
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, library())
    end = run(tracker, segments, {1: (wave, 150), 2: (squat, 480)})
    segments.close(end)
    tracker.close()
    found = {(item.track, item.name) for item in tracker.intervals.closed if item.state == actions.RECOGNIZED}
    assert found == {(1, "wave"), (2, "squat")}
    for item in tracker.intervals.closed:
        assert item.end > item.start and not item.complete  # still going when coverage ended: cut short
        if item.state == actions.RECOGNIZED:
            assert item.style is not None and item.window is None


def test_intervals_never_join_two_people_after_a_crossing():
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, library())
    end = run(tracker, segments, {1: (wave, 150), 2: (wave, 480)}, seconds=8.0, crowd_from=4.0)
    segments.close(end)
    tracker.close()
    bounds = {segment: (start, stop) for segment, _, start, stop, _ in segments.segments}
    assert any(ended == "crowded" for *_, ended in segments.segments)
    for item in tracker.intervals.closed:
        start, stop = bounds[item.segment]
        assert start - 1e-9 <= item.start and item.end <= stop + 1e-9


def test_readings_are_budgeted_and_spaced():
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, library(), budget=1)
    run(tracker, segments, {1: (wave, 150), 2: (squat, 480)}, seconds=4.0)
    # Two people, one reading a frame at most, each person at most every EVAL_STEP: about 4 / .5 * 2 readings.
    assert 10 <= tracker.evaluations <= 16


def test_unknown_movement_keeps_its_pose_sequence_for_review():
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, library())
    end = run(tracker, segments, {1: (reach, 300)})
    segments.close(end)
    tracker.close()
    unknown = [item for item in tracker.intervals.closed if item.state == actions.UNKNOWN]
    assert unknown and unknown[0].window is not None and unknown[0].style is None


def test_new_library_drops_intervals_of_removed_actions():
    segments = TrackSegments()
    known = library()
    tracker = actions.ActionTracker(segments, known)
    end = run(tracker, segments, {1: (wave, 300)}, seconds=3.0)
    assert any(item.key == (actions.RECOGNIZED, 1) for item in tracker.intervals.open.values())
    tracker.set_library(actions.build_library(known.encoder, {2: "squat"}, [(2, window(squat, 2.0), 1)]))
    assert not tracker.intervals.open
    segments.close(end)
    tracker.close()
    assert not [item for item in tracker.intervals.closed if item.action == 1]


def test_recording_fails_when_the_person_is_lost():
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, library())
    run(tracker, segments, {1: (wave, 300)}, seconds=1.0)
    segment = next(iter(tracker.buffers))
    tracker.start_recording(segment, .9)
    end = run(tracker, segments, {1: (squat, 300)}, start=1.0, seconds=2.0)
    recorded = tracker.stop_recording(end - .1)
    assert recorded.times[0] >= .9 and recorded.duration > 1.5
    tracker.start_recording(segment, end - .1)
    segments.close(end)
    tracker.observe([], {}, end + .1, (640, 480))
    with pytest.raises(ValueError, match="record again"):
        tracker.stop_recording(end + .1)


def test_worker_gives_the_same_readings_without_blocking():
    known = library()
    windows = [(window(wave, 2.0), None, None), (window(squat, 2.0), None, None)]
    worker = actions.ActionWorker(capacity=1)
    try:
        assert worker.submit("job", known.encoder, windows)
        deadline = time.monotonic() + 10
        results = []
        while not results and time.monotonic() < deadline:
            results = worker.results()
            time.sleep(.01)
        (key, encodings), = results
        assert key == "job"
        direct = known.encoder.encode_many(windows)
        assert all(np.allclose(a.embedding, b.embedding, equal_nan=True) for a, b in zip(encodings, direct))
    finally:
        worker.stop()
    assert not worker.thread.is_alive()


def test_tracker_with_a_worker_applies_readings_later_in_order():
    segments = TrackSegments()
    worker = actions.ActionWorker()
    try:
        tracker = actions.ActionTracker(segments, library(), worker=worker)
        end = 0.0
        for step in range(60):
            end = step / 10
            joints = wave(end, x=300)
            ids = segments.observe([(1, box_of(joints))], end)
            tracker.observe([(1, box_of(joints), joints)], ids, end, (640, 480))
            time.sleep(.005)
        deadline = time.monotonic() + 10
        while tracker.outstanding and time.monotonic() < deadline:
            tracker.observe([], {}, end, (640, 480))  # nobody new; finished readings are applied
            time.sleep(.01)
        segments.close(end)
        tracker.close()
    finally:
        worker.stop()
    assert tracker.evaluations > 3
    assert any(item.name == "wave" for item in tracker.intervals.closed)


def test_example_energy_gates_slow_movement():
    encoder = actions.FeatureEncoder()
    encoder.gate = .5
    fast = actions.example(encoder, 2, window(squat, 2.0, speed=1.5))
    assert fast.energy > motion.energy(motion.read_steps(window(squat, 2.0, speed=.3)))
    known = actions.ActionLibrary(encoder, {2: "squat"}, [fast])
    relative = known.distances({known.window_lengths()[0]: encoder.encode(window(squat, 2.0, speed=.3))})
    assert relative[2] == float("inf")


def test_nearby_objects_are_reported_not_matched():
    segments = TrackSegments()
    tracker = actions.ActionTracker(segments, library())
    chair = ("chair", [380, 300, 520, 460])  # beside the person at x=480 only
    for step in range(60):
        now = step / 10
        joints = squat(now, x=480)
        box = box_of(joints)
        ids = segments.observe([(1, box)], now)
        tracker.observe([(1, box, joints)], ids, now, (640, 480), [chair, ("tv", [0, 0, 60, 40])])
    segments.close(6.0)
    tracker.close()
    squats = [item for item in tracker.intervals.closed if item.name == "squat"]
    assert squats and all(item.context == ("chair",) for item in squats)
    assert actions.touching([0, 0, 10, 10], [("tv", [20, 20, 30, 30])]) == set()


def test_worker_computes_with_few_threads_and_leaves_the_cameras_alone():
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()

    class Probe:
        def encode_many(self, items):
            return [torch.get_num_threads()]

    worker = actions.ActionWorker()
    assert worker.submit("probe", Probe(), [None])
    for _ in range(200):
        found = worker.results()
        if found:
            break
        time.sleep(.01)
    worker.stop()
    assert found == [("probe", [actions.WORKER_THREADS])]
    assert torch.get_num_threads() == before
