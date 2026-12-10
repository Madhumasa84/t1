import numpy as np
import pytest

from home_tower import faces, household
from home_tower.presence import PresenceHistory


def unit(*values):
    code = np.zeros(128, np.float32)
    code[:len(values)] = values
    return code / np.linalg.norm(code)


ANA, RAVI, STRANGER = unit(1), unit(0, 1), unit(0, 0, 1)
LIKE_ANA = unit(1, .4)  # cosine .93 with ANA


def face(x, y=80, width=60):
    """A face detector row: x, y, width, height, five landmarks, score."""
    return np.array([x, y, width, width] + [0] * 10 + [.95], np.float32)


class FakeModels:
    """Faces placed by the test, each with the code the test gives it (keyed by the face's x)."""

    def __init__(self):
        self.faces, self.codes = [], {}

    def show(self, *placed):
        self.faces = [face(x, width=width) for x, width, _ in placed]
        self.codes = {x: code for x, _, code in placed}

    def detect(self, frame):
        return [row for row in self.faces if row[2] >= faces.MIN_WIDTH]

    def code(self, frame, row):
        return self.codes[int(row[0])]


def test_a_face_matches_only_a_clear_winner_above_the_threshold():
    known = {1: [ANA], 2: [RAVI]}
    assert faces.best_match(LIKE_ANA, known) == 1
    assert faces.best_match(STRANGER, known) is None  # nobody close enough
    assert faces.best_match(unit(1, 1), known) is None  # equally like both: no margin
    assert faces.best_match(LIKE_ANA, {}) is None
    assert faces.best_match(ANA, {1: [STRANGER, ANA]}) == 1  # a profile scores its best saved face


def test_a_face_belongs_to_the_one_person_box_around_its_centre():
    boxes = [(1, [0, 0, 200, 400]), (2, [150, 0, 400, 400]), (None, [500, 0, 600, 400])]
    left, overlap, right, untracked = face(20), face(150), face(300), face(520)
    assert faces.faces_by_track([left, overlap, right, untracked], boxes) == {1: left, 2: right}
    bigger = face(30, width=80)
    assert faces.faces_by_track([left, bigger], boxes)[1] is bigger


def test_a_stretch_is_named_after_agreeing_frames_and_never_again(monkeypatch):
    models = FakeModels()
    names = faces.FaceNames(models)
    known = {1: [ANA], 2: [RAVI]}
    boxes = [(7, [100, 0, 300, 400]), (8, [400, 0, 600, 400])]
    frame = np.zeros((480, 640, 3), np.uint8)
    models.show((150, 60, LIKE_ANA), (450, 60, STRANGER))
    for _ in range(faces.VOTES - 1):
        assert names.observe(frame, boxes, {7: 70, 8: 80}, known) == {}
    assert names.observe(frame, boxes, {7: 70, 8: 80}, known) == {70: 1}
    # Named once: even unassigned again (a correction), the stretch is left alone.
    for _ in range(faces.VOTES):
        assert names.observe(frame, boxes, {7: 70, 8: 80}, known) == {}
    # A stretch whose frames matched two different people is left to the household.
    models.show((150, 60, LIKE_ANA))
    names.observe(frame, boxes, {7: 90}, known)
    models.show((150, 60, RAVI))
    for _ in range(faces.VOTES + 1):
        assert names.observe(frame, boxes, {7: 90}, known) == {}
    # A small face is never used, and nothing is detected when no face is saved.
    models.show((150, faces.MIN_WIDTH - 1, LIKE_ANA))
    for _ in range(faces.VOTES + 1):
        assert names.observe(frame, boxes, {7: 100}, known) == {}
    models.detect = None  # would fail if called
    assert names.observe(frame, boxes, {7: 110}, {}) == {}


def test_saved_faces_are_capped_forgotten_and_survive_reopening(tmp_path):
    history = PresenceHistory(tmp_path / "history.sqlite3")
    records = household.Household(history)
    ana, ravi = records.create_profile("Ana", "parent"), records.create_profile("Ravi", "child")
    for index in range(4):
        assert records.save_face(ana, faces.code_bytes(unit(1, index)), keep=3) == min(index + 1, 3)
    records.save_face(ravi, faces.code_bytes(RAVI), keep=3)
    with pytest.raises(LookupError):
        records.save_face(999, faces.code_bytes(ANA), keep=3)
    history.db.close()
    history = PresenceHistory(tmp_path / "history.sqlite3")
    records = household.Household(history)
    assert records.face_counts() == {ana: 3, ravi: 1}
    kept = [faces.code_from_bytes(code) for code in records.face_codes()[ana]]
    assert np.allclose(kept[0], unit(1, 1))  # the oldest went first
    assert records.forget_faces(ana) == 3 and records.face_counts() == {ravi: 1}
    history.db.close()


def test_household_saves_a_face_and_names_the_next_stretch_from_it(preview_server):
    from test_arrivals import call

    open_preview, show = preview_server
    httpd = open_preview()
    preview = httpd.preview
    models = preview.face_models = FakeModels()  # the first frame starts tracking with these models
    records = preview.household
    ana = records.create_profile("Ana", "parent")
    records.create_profile("Ravi", "child")
    box = [100, 40, 300, 460]

    models.show((150, 60, ANA))
    show(httpd, [(1, box)], 2)
    [first] = preview.camera_rows.values()
    assert call(httpd, "/faces", {"segment": first}) == (400, {"error": "Choose who this person is first"})
    records.assign(first, ana)
    models.show((150, faces.SAVE_WIDTH - 1, ANA))
    assert call(httpd, "/faces", {"segment": first})[0] == 400  # too small to save
    models.show((150, 60, ANA))
    assert call(httpd, "/faces", {"segment": first}) == (200, {"profile": ana, "faces": 1})
    assert call(httpd, "/faces", {"segment": "x"})[0] == 400
    assert call(httpd, "/household")[1]["faces"] == {"available": True, "saved": {str(ana): 1}}

    # Ana leaves and comes back as a new track: her new stretch is named after VOTES frames.
    show(httpd, [], 4)
    models.show((150, 60, LIKE_ANA))
    show(httpd, [(2, box)], 2)
    [second] = preview.camera_rows.values()
    assert second != first and records.assignments([second]) == {second: None}
    show(httpd, [(2, box)], 2 * (faces.VOTES - 1))
    assert records.assignments([second]) == {second: ana}
    assert preview.in_view[0]["named_by_face"] is True
    assert preview.track_names == {2: "Ana"}  # the video labels her by name from the next frame on

    # A stranger stays unassigned.
    show(httpd, [], 4)
    models.show((150, 60, STRANGER))
    show(httpd, [(3, box)], 2 * (faces.VOTES + 2))
    [third] = preview.camera_rows.values()
    assert records.assignments([third]) == {third: None} and preview.in_view[0]["named_by_face"] is False
    assert preview.track_names == {}

    # Forgetting Ana's face stops naming her.
    assert call(httpd, "/faces/forget", {"profile": ana}) == (200, {"profile": ana, "forgotten": 1})
    assert call(httpd, "/faces/forget", {"profile": 999})[0] == 404
    show(httpd, [], 4)
    models.show((150, 60, LIKE_ANA))
    show(httpd, [(4, box)], 2 * (faces.VOTES + 2))
    [fourth] = preview.camera_rows.values()
    assert records.assignments([fourth]) == {fourth: None}


def test_without_face_models_nothing_is_named_and_saving_is_refused(preview_server):
    from test_arrivals import call

    open_preview, show = preview_server
    httpd = open_preview()
    records = httpd.preview.household
    ana = records.create_profile("Ana", "parent")
    show(httpd, [(1, [100, 40, 300, 460])], 2)
    [row] = httpd.preview.camera_rows.values()
    records.assign(row, ana)
    assert call(httpd, "/faces", {"segment": row}) == (400, {"error": "Face recognition is not installed"})
    assert call(httpd, "/household")[1]["faces"] == {"available": False, "saved": {}}
