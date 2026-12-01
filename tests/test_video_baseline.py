import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from home_tower import compare_video as video


@pytest.mark.parametrize("output_name", ["one_annotated.mp4", "one_annotated.partial.mp4", "one_scores.json"])
@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink"])
def test_batch_rejects_input_collision_before_processing(tmp_path, monkeypatch, output_name, alias):
    out = tmp_path / "pipeline_results"
    out.mkdir(parents=True)
    first = tmp_path / "one.mp4"
    first.write_bytes(b"first input")
    destination = out / output_name
    second = destination if alias == "direct" else tmp_path / "two.mp4"
    second.write_bytes(b"second input")
    if alias == "symlink":
        destination.symlink_to(second)
    if alias == "hardlink":
        destination.hardlink_to(second)
    before = set(out.iterdir())
    monkeypatch.setattr(video, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(video, "load_models", lambda *_: pytest.fail("collision missed"))
    monkeypatch.setattr(sys, "argv", ["compare_video.py", "--pipeline", str(first), str(second)])
    with pytest.raises(SystemExit) as error:
        video.main()
    assert error.value.code == 2
    assert set(out.iterdir()) == before
    assert second.read_bytes() == b"second input"


def result(frame, boxes, joints=None):
    return Results(frame, path="test.jpg", names={0: "person"},
                   boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6),
                   keypoints=None if joints is None else torch.from_numpy(joints),
                   speed={"inference": 1})


def test_unclear_follows_displayed_labels():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = [[0, 0, 40, 90, .9, 0], [50, 0, 90, 90, .9, 0]]
    joints = np.zeros((2, 17, 3), dtype=np.float32)
    for person, x in enumerate((20, 70)):
        for joint, y in [(5, 10), (11, 40), (13, 65), (15, 85)]:
            joints[person, joint] = (x, y, .95)
    people = result(frame, boxes)
    poses = result(frame, boxes, joints)
    hold = video.PostureHold(10)

    def labels(index, tracks):
        _, _, matched, unclear, postures = video.gated_pose_view(frame, people, poses, tracks, hold, index)
        assert matched == 2
        return unclear, postures

    assert labels(0, {0: 1, 1: 2}) == (2, {1: "unclear", 2: "unclear"})
    assert labels(3, {0: 1, 1: 2}) == (0, {1: "standing", 2: "standing"})
    assert labels(4, {0: 1}) == (1, {1: "standing"})


def test_native_preview_survives_progress_log(monkeypatch, capsys):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    class Camera:
        remaining = 101

        def isOpened(self):
            return True

        def read(self):
            self.remaining -= 1
            return self.remaining >= 0, frame

        def set(self, *args):
            pass

        def get(self, prop):
            return 30

        def release(self):
            pass

    monkeypatch.setattr(video.cv2, "VideoCapture", lambda index: Camera())
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(video.cv2, name, lambda *args: None)
    monkeypatch.setattr(video.cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(video.cv2, "waitKey", lambda *args: -1)

    def predict(model, frame, *args):
        joints = np.empty((0, 17, 3), np.float32) if model == "pose" else None
        return result(frame, [], joints)

    monkeypatch.setattr(video, "predict_frame", predict)
    models = [(video.POSE_GATE_MODEL, "detector", [0]), (video.MODELS[-1], "pose", [0])]
    video.compare(0, None, models, pipeline=True, preview=True)
    log = capsys.readouterr().out
    assert "camera 0: processed 100 frames" in log
    assert "Previewed 101 frames" in log


@pytest.mark.parametrize("module", [False, True])
def test_camera_entry_points(module):
    project = Path(video.__file__).resolve().parent
    command = ["-m", f"{project.name}.camera_server"] if module else [str(project / "camera_server.py")]
    run = subprocess.run([sys.executable, *command, "--help"], cwd=project.parent,
                         capture_output=True, text=True, check=True)
    assert "--detector" in run.stdout


def test_front_facing_sitting_and_missing_leg():
    joints = np.zeros((17, 3))
    for idx, xy in {5: (405, 288), 6: (266, 280), 11: (381, 456), 12: (284, 454),
                    13: (425, 563), 14: (273, 560), 15: (425, 706), 16: (243, 696)}.items():
        joints[idx] = (*xy, .95)
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "sitting"
    joints[16, 2] = 0
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "unclear"


def front_facing(knees_and_ankles):
    """Shoulders and hips of the test above, with the given knees and ankles."""
    joints = np.zeros((17, 3))
    for idx, xy in {5: (405, 288), 6: (266, 280), 11: (381, 456), 12: (284, 454), **knees_and_ankles}.items():
        joints[idx] = (*xy, .95)
    return joints


def test_seated_thigh_between_the_flat_and_shortened_rules():
    # The right knee drops 0.68 of the thigh's length: too steep for a flat thigh, now within the shortened rule.
    joints = front_facing({13: (425, 563), 15: (425, 706), 14: (211, 522), 16: (211, 680)})
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "sitting"


def test_thighs_pointing_at_the_camera_with_shins_below():
    joints = front_facing({13: (383, 478), 15: (385, 640), 14: (282, 476), 16: (280, 640)})
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "sitting"
    joints[15, 2] = joints[16, 2] = 0
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "unclear"


def test_flat_thigh_counts_only_over_a_visible_lower_leg():
    joints = front_facing({13: (461, 470), 15: (465, 620), 14: (204, 466), 16: (200, 616)})
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "sitting"
    # Under a cover the knee is guessed beside the hip and no ankle shows.
    joints[15, 2] = joints[16, 2] = 0
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "unclear"
    # An ankle above its knee is not a lower leg either.
    joints[15] = (465, 400, .95)
    joints[16] = (200, 400, .95)
    assert video.estimate_posture(joints, [175, 147, 479, 717]) == "unclear"


def test_straight_legs_still_stand():
    joints = front_facing({13: (383, 600), 15: (385, 740), 14: (282, 598), 16: (280, 740)})
    assert video.estimate_posture(joints, [175, 147, 479, 760]) == "standing"


def test_track_survives_pose_change_confidence_dip_and_short_gap():
    tracker = video.new_tracker()
    frame = np.zeros((200, 200, 3), np.uint8)

    def tracks(boxes):
        return video.track_people(frame, result(frame, boxes), tracker)[1]

    original = tracks([[20, 10, 80, 180, .95, 0]])
    assert len(original) == 1
    seated = [40, 60, 110, 175, .40, 0]
    assert tracks([seated]) == original
    assert tracks([]) == {}
    assert tracks([seated]) == original
    distant = [145, 20, 195, 180, .95, 0]
    tracks([distant])
    different = tracks([distant])
    assert len(different) == 1 and different != original


def test_preview_numbers_follow_visible_tracks(monkeypatch):
    first = video.preview_ids({0: 5}, {})
    both = video.preview_ids({0: 7, 1: 5}, first)
    assert both == {5: 1, 7: 2}
    remaining = video.preview_ids({0: 7}, both)
    assert remaining == {7: 2}
    assert video.preview_ids({0: 7, 1: 12}, remaining) == {7: 2, 12: 1}
    assert video.preview_ids({}, both) == {}

    labels = []
    def capture_label(self, box, label, **kwargs):
        labels.append(label)
    monkeypatch.setattr(video.Annotator, "box_label", capture_label)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    people = result(frame, [[0, 0, 40, 90, .9, 0], [50, 0, 90, 90, .9, 0]])
    pose = result(frame, [], np.empty((0, 17, 3), np.float32))
    *_, postures = video.gated_pose_view(frame, people, pose, {0: 7, 1: 5}, video.PostureHold(1), 0, both)
    assert labels == ["ID 2 - posture unclear", "ID 1 - posture unclear"]
    assert set(postures) == {5, 7}


def shared(boxes, bodies, track_ids=None):
    """shared_tracks for detector boxes (xyxy) and pose bodies [(pose box, joints)], with track i + 1 for box i."""
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    people = result(frame, [box + [.9, 0] for box in boxes])
    joints = np.array([joints for _, joints in bodies], dtype=np.float32).reshape(-1, 17, 3)
    poses = result(frame, [box + [.9, 0] for box, _ in bodies], joints)
    return video.shared_tracks(people, poses, {index: index + 1 for index in range(len(boxes))}
                               if track_ids is None else track_ids)


def test_one_box_around_two_bodies_is_shared(skeleton):
    left, right = skeleton(100, 50, 200), skeleton(160, 50, 200)
    beside = [20, 50, 60, 250]
    # The detector covers both bodies with one box; its pose matches one of them and the other belongs to no box.
    assert shared([[50, 50, 210, 250], beside], [left, right, skeleton(40, 50, 200)]) == {1}
    # An untracked box has no segment to end.
    assert shared([[50, 50, 210, 250]], [left, right], track_ids={}) == set()
    # Two bodies the detector boxes separately are its ordinary business.
    assert shared([left[0], right[0]], [left, right]) == set()


def test_a_second_outline_of_the_same_body_is_not_a_second_person(skeleton):
    box, joints = skeleton(100, 50, 200)
    # The pose model also outlines the upper body alone, with the same joints and no legs.
    upper = [box[0], box[1], box[2], box[1] + 110], [joint[:2] + [joint[2] if index < 11 else 0]
                                                    for index, joint in enumerate(joints)]
    assert shared([box], [(box, joints), upper]) == set()
    # Lying down, the same body's box is short and wide, so the joints' closeness is judged by its longer side.
    lying = [[50, 100, 250, 150], [[x + 15, y, c] for x, y, c in joints]], [[50, 100, 250, 150], joints]
    assert video.same_body(*lying)
    assert not video.same_body(skeleton(100, 50, 200), skeleton(160, 50, 200))


def test_unowned_poses_that_cannot_be_a_second_person_in_the_box(skeleton):
    body = skeleton(100, 50, 200)
    # Under a third of the box's height: a skeleton found on an object, such as a red vacuum cleaner.
    assert shared([body[0]], [body, skeleton(110, 120, 60)]) == set()
    # A skeleton stretched far beyond the box, mostly outside it.
    stretched = [0, 50, 400, 250], skeleton(250, 50, 200)[1]
    assert shared([body[0]], [body, stretched]) == set()
    # A box whose own pose box disagrees with it too much to match: one body, not two.
    assert shared([[40, 30, 200, 260]], [body]) == set()


def test_table_overlay_keeps_original_model_category(monkeypatch):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = result(frame, [[0, 0, 80, 80, .52, 0]])
    detections.names = {0: "dining table"}
    labels = []
    def capture_label(self, box, label, **kwargs):
        labels.append(label)
    monkeypatch.setattr(video.Annotator, "box_label", capture_label)
    video.plot_detections(detections)
    assert labels == ["table 0.52"]
    assert detections.names == {0: "dining table"}
