"""Name a household member from their face, so a new stretch of their time needs no assigning by hand.

A face is saved only when someone presses Save face for a person already assigned to a profile. What is kept is a
128-number code per saved face (at most MAX_CODES per profile), never a picture, and Forget face deletes them.

A person's unassigned stretch is named only when their face matches one profile in VOTES frames, each match at least
MATCH and at least MARGIN above every other profile, and no frame of that stretch matched someone else. A stretch
assigned by hand, or named here and then corrected, is never touched. On the Charades clips different people scored at
most 0.26 against each other and the same person 0.35-0.80, so MATCH is set well above the first and misses some of the
second: an unsure face stays unassigned. Faces the camera sees from the side, far away or in the dark are skipped.
"""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).resolve().parents[2].parent / "weights"
DETECTOR = WEIGHTS / "face_detection_yunet_2023mar.onnx"
RECOGNIZER = WEIGHTS / "face_recognition_sface_2021dec.onnx"
MIN_SCORE = .85     # face detector confidence
MIN_WIDTH = 32      # pixels: smaller faces give unreliable codes
SAVE_WIDTH = 48     # pixels: a saved face must be clearer than one that is only recognized
MATCH = .5          # cosine similarity of two codes
MARGIN = .1         # over the next best profile
VOTES = 3           # agreeing frames before a stretch is named
MAX_CODES = 10      # saved faces per profile; the oldest go first


class FaceModels:
    """The face detector and the face code model, from OpenCV's model zoo."""

    def __init__(self, detector=DETECTOR, recognizer=RECOGNIZER):
        self.detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320), MIN_SCORE)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")

    def detect(self, frame):
        """Each face in a BGR frame as a row: x, y, width, height, five landmarks, score."""
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = self.detector.detect(frame)
        return [] if faces is None else [face for face in faces if face[2] >= MIN_WIDTH]

    def code(self, frame, face):
        """The face's unit-length code."""
        code = self.recognizer.feature(self.recognizer.alignCrop(frame, face)).flatten().astype(np.float32)
        return code / max(float(np.linalg.norm(code)), 1e-9)


def load_models():
    """The face models, or None when their files are missing: then nobody is named by face."""
    return FaceModels() if DETECTOR.is_file() and RECOGNIZER.is_file() else None


def faces_by_track(faces, boxes):
    """{track: face} for the largest face whose centre lies inside exactly one tracked person's box."""
    chosen = {}
    for face in faces:
        cx, cy = face[0] + face[2] / 2, face[1] + face[3] / 2
        inside = [track for track, (x1, y1, x2, y2) in boxes
                  if track is not None and x1 <= cx <= x2 and y1 <= cy <= y2]
        if len(inside) == 1 and (inside[0] not in chosen or face[2] > chosen[inside[0]][2]):
            chosen[inside[0]] = face
    return chosen


def best_match(code, known):
    """The profile whose saved faces best match code, or None when no profile clearly does.

    known is {profile: [codes]}; a profile's score is its best saved face's cosine similarity."""
    scores = sorted(((max(float(code @ saved) for saved in codes), profile) for profile, codes in known.items() if codes),
                    reverse=True)
    if not scores or scores[0][0] < MATCH or (len(scores) > 1 and scores[0][0] - scores[1][0] < MARGIN):
        return None
    return scores[0][1]


def code_bytes(code):
    return np.asarray(code, np.float32).tobytes()


def code_from_bytes(raw):
    return np.frombuffer(raw, np.float32)


class FaceNames:
    """Votes, per unassigned stretch, on whose face it is, and the stretches to name once the votes agree."""

    def __init__(self, models):
        self.models = models
        self.votes = {}       # stretch -> Counter of matched profiles (None for a face matching nobody clearly)
        self.decided = set()  # stretches never to name again: named here, or given up on after a mismatch

    def observe(self, frame, boxes, waiting, known):
        """{stretch: profile} to name now. waiting is {track: stretch} for the unassigned stretches in view."""
        waiting = {track: stretch for track, stretch in waiting.items() if stretch not in self.decided}
        if not waiting or not known:
            return {}
        named = {}
        for track, face in faces_by_track(self.models.detect(frame), boxes).items():
            if track not in waiting:
                continue
            stretch = waiting[track]
            self.votes.setdefault(stretch, Counter())[best_match(self.models.code(frame, face), known)] += 1
            votes = self.votes[stretch]
            matched = [profile for profile in votes if profile is not None]
            if len(matched) > 1:  # two different people: leave it to the household
                self.decided.add(stretch)
            elif matched and votes[matched[0]] >= VOTES:
                named[stretch] = matched[0]
                self.decided.add(stretch)
        return named
