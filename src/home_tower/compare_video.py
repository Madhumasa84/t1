"""Preview a home camera or process saved video with the same pipeline."""

import argparse
from collections import Counter
from contextlib import nullcontext
from copy import copy
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import ROOT as ULTRALYTICS_ROOT, YAML
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.plotting import Annotator, colors

if __package__:
    from . import actions as action_learning
    from .action_store import read_only_library
    from .arrivals import DoorwayArrivals, box_pixels, parse_doorway
    from .presence import DEFAULT_GRACE, LIVE_GAP_SECONDS, UNAVAILABLE, RoomPresence, grace_seconds
    from .posture import (HOLD_SECONDS, JOINT_CONFIDENCE, SITTING, UNCLEAR, PostureHold, PostureIntervals,
                           estimate_posture)
    from .household import TrackSegments
    from .feeding import BowlVisits, parse_bowl
    from .meals import TableTimeline, parse_table
    from .review import UNEXPLAINED, UnexplainedActivity, explaining_boxes
    from .pets import SPECIES, PetActivity
    from .sleep import BedTimeline, parse_bed
    from .tv import AUTO, NOT_WATCHING, TV_OFF, TV_ON, TV_STATES, WATCHING, TvWatchTracker, filter_screen_people, parse_tv
else:
    import actions as action_learning
    from action_store import read_only_library
    from arrivals import DoorwayArrivals, box_pixels, parse_doorway
    from presence import DEFAULT_GRACE, LIVE_GAP_SECONDS, UNAVAILABLE, RoomPresence, grace_seconds
    from posture import (HOLD_SECONDS, JOINT_CONFIDENCE, SITTING, UNCLEAR, PostureHold, PostureIntervals,
                         estimate_posture)
    from household import TrackSegments
    from feeding import BowlVisits, parse_bowl
    from meals import TableTimeline, parse_table
    from review import UNEXPLAINED, UnexplainedActivity, explaining_boxes
    from pets import SPECIES, PetActivity
    from sleep import BedTimeline, parse_bed
    from tv import AUTO, NOT_WATCHING, TV_OFF, TV_ON, TV_STATES, WATCHING, TvWatchTracker, filter_screen_people, parse_tv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS = ("yolo26n", "yolo26s", "yolo11n-pose")
CLASSES = {"person", "chair", "couch", "bed", "dining table", "tv", "cat", "dog"}
POSE_GATE_MODEL = "yolo26s"
POSE_MATCH_IOU = .50
MIN_JOINTS = 4
DETECTION_CONFIDENCE = .25
PREVIEW_WINDOW = "Home Tower preview"


def load_models(names):
    models = []
    for name in names:
        weights = PROJECT_ROOT.parent / "weights" / f"{name}.pt"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model = YOLO(weights)
        classes = {"person"} if model.task == "pose" else CLASSES
        class_ids = [index for index, label in model.names.items() if label in classes]
        models.append((name, model, class_ids))
    return models


def new_tracker():
    config = YAML.load(ULTRALYTICS_ROOT / "cfg/trackers/bytetrack.yaml")
    # Confidence already gates detections. Match their motion even when a pose change lowers the score.
    config["fuse_score"] = False
    return BYTETracker(SimpleNamespace(**config))


def predict_frame(model, frame, class_ids, confidence):
    return model.predict(frame, imgsz=480, conf=confidence, classes=class_ids,
                         device="cpu", verbose=False)[0]


def plot_detections(result, img=None):
    """Show a generic table label for COCO's only table category, drawn on img if given, else on the frame."""
    view = copy(result)
    view.names = {index: "table" if name == "dining table" else name
                  for index, name in result.names.items()}
    return view.plot(img=img)


def track_people(frame, result, tracker):
    person_id = next(index for index, label in result.names.items() if label == "person")
    candidates = result[result.boxes.cls == person_id]
    tracks = tracker.update(candidates.boxes.cpu().numpy(), frame)
    by_detection = {int(track[-1]): int(track[4]) for track in tracks}
    kept = [index for index, score in enumerate(candidates.boxes.conf.tolist())
            if score >= DETECTION_CONFIDENCE or index in by_detection]
    track_ids = {index: by_detection[detection] for index, detection in enumerate(kept)
                 if detection in by_detection}
    return candidates[kept], track_ids


def scene_detections(result):
    """The detections that are neither people nor pets, at or above DETECTION_CONFIDENCE: furniture and screens."""
    moving = [index for index, label in result.names.items() if label == "person" or label in SPECIES]
    keep = result.boxes.conf >= DETECTION_CONFIDENCE
    for index in moving:
        keep &= result.boxes.cls != index
    return result[keep]


def object_boxes(result):
    """[(label, xyxy)] of the furniture and screens in a detector result, for action context."""
    scene = scene_detections(result)
    return [(scene.names[int(index)], box) for index, box in zip(scene.boxes.cls.tolist(), scene.boxes.xyxy.tolist())]


def person_boxes(people, track_ids):
    """Each kept person box as (track ID or None, xyxy)."""
    return [(track_ids.get(index), box) for index, box in enumerate(people.boxes.xyxy.tolist())]


def preview_ids(track_ids, previous):
    """Keep visible tracks' numbers and give new tracks the lowest free number."""
    current = {track: previous[track] for track in track_ids.values() if track in previous}
    used = set(current.values())
    available = (number for number in range(1, len(track_ids) + 1) if number not in used)
    for track in track_ids.values():
        if track not in current:
            current[track] = next(available)
    return current


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


def tv_boxes(detection):
    """Detected TV boxes [xyxy, ...] above DETECTION_CONFIDENCE from a detector Result."""
    tv_id = next((index for index, label in detection.names.items() if label == "tv"), None)
    if tv_id is None or len(detection.boxes) == 0:
        return []
    strong = detection[(detection.boxes.cls == tv_id) & (detection.boxes.conf >= DETECTION_CONFIDENCE)]
    return strong.boxes.xyxy.tolist()


def _match_poses(people, pose):
    """Filter usable poses and pair each detector person box with a distinct pose via IoU."""
    confidence = pose.keypoints.conf
    usable = (confidence >= JOINT_CONFIDENCE).sum(dim=1) >= MIN_JOINTS
    poses = pose[usable]
    matches = {}
    if len(people) and len(poses):
        iou = box_iou(people.boxes.xyxy, poses.boxes.xyxy).cpu().numpy()
        valid = iou >= POSE_MATCH_IOU
        # Prioritize the number of valid matches, then how closely the boxes overlap.
        scores = valid * (min(iou.shape) + 1 + iou)
        for person, joint_pose in zip(*linear_sum_assignment(scores, maximize=True)):
            if valid[person, joint_pose]:
                matches[person] = joint_pose
    return poses, matches


def matched_joints(people, pose, track_ids):
    """Pair each detector person box with its track ID and matched 17x3 keypoints (or None)."""
    boxes = people.boxes.xyxy.tolist() if len(people) else []
    if not boxes:
        return []
    if pose is None or pose.keypoints is None:
        return [(track_ids.get(index), box, None) for index, box in enumerate(boxes)]
    poses, matches = _match_poses(people, pose)
    data = poses.keypoints.data.tolist() if len(poses) else []
    return [(track_ids.get(index), box, data[matches[index]] if index in matches else None)
            for index, box in enumerate(boxes)]


def gated_pose_view(frame, people, pose, track_ids, posture_hold, frame_index, display_ids=None,
                    intervals=None, timestamp=None, names=None):
    """Match each usable pose to a distinct detector person box.

    With an interval recorder, record the final labels at timestamp and show each track's sitting total. A track in
    names ({track: name}) is labelled with the name in place of its ID, if the name is ASCII.
    """
    poses, matches = _match_poses(people, pose)

    if matches:
        # Ultralytics draws joints from 0.25 by default; hide weaker joints here.
        selected = poses[list(matches.values())]
        selected.keypoints.data[selected.keypoints.conf < JOINT_CONFIDENCE] = 0
        view = selected.plot(img=frame, boxes=False)
    else:
        view = frame.copy()
    raw_postures = dict.fromkeys(track_ids.values(), UNCLEAR)
    for person, joint_pose in matches.items():
        if person in track_ids:
            raw_postures[track_ids[person]] = estimate_posture(
                poses.keypoints.data[joint_pose].tolist(), poses.boxes.xyxy[joint_pose].tolist()
            )
    postures = posture_hold.update(raw_postures, frame_index)
    if intervals is not None:
        intervals.observe(postures, timestamp)
    annotator = Annotator(view, line_width=2)
    unclear_people = 0
    for index, box in enumerate(people.boxes.xyxy.int().tolist()):
        track_id = track_ids.get(index)
        number = track_id
        label = "Untracked"
        if track_id is not None:
            if display_ids is None:
                label = f"Track {track_id}"
            else:
                number = display_ids[track_id]
                label = f"ID {number}"
            name = (names or {}).get(track_id)
            if name and name.isascii():  # OpenCV draws only ASCII; other names show on the page alone
                label = name
        posture = postures.get(track_id, UNCLEAR)
        unclear_people += posture == UNCLEAR
        label += f" - {posture}" if posture != UNCLEAR else " - posture unclear"
        if intervals is not None and track_id is not None:
            label += f" | sat {clock(intervals.seconds(track_id, SITTING, timestamp))}"
        color = colors(number, bgr=True) if number is not None else (0, 215, 255)
        annotator.box_label(box, label, color=color)
    return view, len(poses), len(matches), unclear_people, postures


def _outlined_text(view, text, origin, color=(255, 255, 255)):
    cv2.putText(view, text, origin, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(view, text, origin, cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)


def _place_label(view, text, x, y, placed, color=(255, 255, 255)):
    """Draw text with its baseline starting near (x, y), inside the frame and moved down a line at a time past the
    labels in placed, which gains this label's rectangle. If no free line remains above the frame bottom, it overlaps."""
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5, 4)
    height, width = view.shape[:2]
    x = min(max(2, x), max(2, width - text_width - 2))
    y = min(max(text_height + 2, y), height - baseline - 2)
    step = text_height + baseline + 2

    def collides(top):
        return any(x < right and left < x + text_width and top - text_height < bottom and upper < top + baseline
                   for left, upper, right, bottom in placed)

    free = y
    while collides(free) and free + step <= height - baseline - 2:
        free += step
    y = free if not collides(free) else y
    placed.append((x, y - text_height, x + text_width, y + baseline))
    _outlined_text(view, text, (x, y), color)


def draw_pets(view, pet_activity, placed=None):
    """Draw each pet in view: its box, species, segment (or none while crowded) and activity."""
    placed = [] if placed is None else placed
    for track, box, species in pet_activity.last_pets:
        x1, y1, x2, y2 = (int(value) for value in box)
        cv2.rectangle(view, (x1, y1), (x2, y2), (255, 180, 0), 2)
        segment = pet_activity.last_segments.get(track)
        parts = [species, f"pet seg {segment}" if segment is not None else "no segment",
                 pet_activity.states.get(track, "unread")]
        _place_label(view, " | ".join(parts), x1 + 4, y1 + 16, placed, (255, 180, 0))


def draw_unexplained(view, unexplained, placed=None):
    """Outline the area of movement nothing explains, and say whether it is part of an open review incident."""
    if unexplained.last_reading != UNEXPLAINED or unexplained.last_cells is None:
        return
    height, width = view.shape[:2]
    ys, xs = np.nonzero(unexplained.last_cells)
    columns, rows = unexplained.last_cells.shape[1], unexplained.last_cells.shape[0]
    x1, y1 = int(xs.min() * width / columns), int(ys.min() * height / rows)
    x2, y2 = int((xs.max() + 1) * width / columns), int((ys.max() + 1) * height / rows)
    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 0, 255), 2)
    label = "unexplained movement, flagged" if unexplained.open is not None else "unexplained movement"
    _place_label(view, label, x1 + 4, y1 + 16, [] if placed is None else placed, (0, 0, 255))


def draw_review(view, boxes, segment_ids, watch_states, tv_tracker, arrived, timestamp, bed_timeline=None,
                table_timeline=None, pet_activity=None, bowl_visits=None, unexplained=None):
    """Draw what a review checks beyond posture: the bed area and its reading, the table area, the bowl area and the
    pets at it, the TV box and its screen reading, each pet's box, segment and activity, and for each track its segment (or none while crowded),
    any doorway arrival, its hand-to-mouth gestures while at the table, and its TV watch state and watched total."""
    tv_box = tv_tracker.last_tv_box
    placed = []
    if bed_timeline is not None and bed_timeline.bed is not None:
        height, width = view.shape[:2]
        x1, y1, x2, y2 = (int(value) for value in box_pixels(bed_timeline.bed, width, height))
        cv2.rectangle(view, (x1, y1), (x2, y2), (200, 120, 255), 2)
        _place_label(view, f"bed {bed_timeline.last_kind or 'unread'}", x1 + 4, y1 + 16, placed, (200, 120, 255))
    at_table = {}
    if table_timeline is not None and table_timeline.table is not None:
        height, width = view.shape[:2]
        x1, y1, x2, y2 = (int(value) for value in box_pixels(table_timeline.table, width, height))
        cv2.rectangle(view, (x1, y1), (x2, y2), (60, 200, 255), 2)
        _place_label(view, "table", x1 + 4, y1 + 16, placed, (60, 200, 255))
        at_table = table_timeline.last_at_table
    if bowl_visits is not None and bowl_visits.bowl is not None:
        height, width = view.shape[:2]
        x1, y1, x2, y2 = (int(value) for value in box_pixels(bowl_visits.bowl, width, height))
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 200, 140), 2)
        here = len(bowl_visits.at_bowl)
        _place_label(view, f"bowl, {here} at it" if here else "bowl", x1 + 4, y1 + 16, placed, (0, 200, 140))
    if tv_box is not None:
        x1, y1, x2, y2 = (int(value) for value in tv_box)
        state = tv_tracker.last_screen_state or "uncertain"
        color = {TV_ON: (0, 220, 0), TV_OFF: (160, 160, 160)}.get(state, (0, 165, 255))
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
        # Inside the box's bottom edge, clear of labels drawn above boxes.
        _place_label(view, f"screen {state}", x1 + 4, max(y1 + 14, y2 - 8), placed, color)
    if pet_activity is not None:
        draw_pets(view, pet_activity, placed)
    if unexplained is not None:
        draw_unexplained(view, unexplained, placed)
    for track, box in boxes:
        if track is None:
            continue
        parts = [f"seg {segment_ids[track]}" if track in segment_ids else "no segment"]
        if track in arrived:
            parts.append("arrival")
        if track in at_table:
            parts.append(f"table {at_table[track]} to mouth")
        watched = tv_tracker.intervals.seconds(track, WATCHING, timestamp)
        if tv_box is not None or watched:
            parts.append(f"TV {watch_states.get(track, NOT_WATCHING)} {clock(watched)}")
        # Below the box's own label, which may sit inside the box when the box touches the frame top.
        _place_label(view, " | ".join(parts), int(box[0]) + 4, int(box[1]) + 40, placed)


def action_label(current, now):
    """What a person's action reading says, for a label; None when they are still or not read yet."""
    if current is None or current["state"] == action_learning.STILL:
        return None
    if current["state"] == action_learning.RECOGNIZED:
        if current["since"] is None:
            return f"{current['action']}? {current['score']:.2f}"
        return f"{current['action']} {current['score']:.2f} {clock(now - current['since'])}"
    if current["state"] == action_learning.UNKNOWN:
        return "unfamiliar movement" if current["since"] is not None else "unfamiliar movement?"
    return "action unclear: too little visible"


def draw_actions(view, boxes, segment_ids, action_tracker, now, placed=None):
    """Label each person with a segment with their action reading, inside the bottom of their box."""
    placed = [] if placed is None else placed
    for track, box in boxes:
        segment = segment_ids.get(track) if track is not None else None
        text = action_label(action_tracker.current(segment), now) if segment is not None else None
        if text:
            _place_label(view, text, int(box[0]) + 4, max(int(box[1]) + 60, int(box[3]) - 8), placed, (255, 220, 120))


def output_paths(source, output, pipeline):
    suffix = "annotated" if pipeline else "comparison"
    video = output / f"{source.stem}_{suffix}.mp4"
    return video, video.with_suffix(".partial.mp4"), output / f"{source.stem}_scores.json"


def check_output_paths(sources, output, pipeline):
    # Resolve symlinks and check existing hard links before opening any output.
    input_paths = {path.resolve() for path in sources}
    existing_inputs = [path for path in input_paths if path.exists()]
    for source in sources:
        for path in output_paths(source, output, pipeline):
            if path.resolve() in input_paths or (
                path.exists() and any(path.samefile(input_path) for input_path in existing_inputs)
            ):
                raise ValueError(f"Output would overwrite an input: {path}")


def compare(source, output, models, *, pipeline=False, preview=False, detector=POSE_GATE_MODEL,
            vacancy_grace=DEFAULT_GRACE, doorway=None, tv=None, tv_state=AUTO, bed=None, table=None, bowl=None,
            action_library=None):
    """action_library: an ActionLibrary (see read_only_library) to recognize learned actions with, read in step with
    the video so every run gives the same readings; None leaves actions out, and the report is as before."""
    camera = isinstance(source, int)
    video = temporary = report_path = None
    if not preview:
        check_output_paths([source], output, pipeline)
        video, temporary, report_path = output_paths(source, output, pipeline)
    capture = cv2.VideoCapture(source if camera else str(source))
    window_open = False
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {'camera ' if camera else ''}{source}")
        if camera:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read a frame from {source}")
        if preview:
            cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
        if not camera and (not math.isfinite(fps) or fps <= 0):
            raise ValueError(f"Cannot read the frame rate from {source}")
        height, width = frame.shape[:2]
        width, height = 640, max(2, 2 * round(height * 640 / width / 2))
        panel_height = height + 28
        times = {name: [] for name, _, _ in models}
        person_frames = dict.fromkeys(times, 0)
        furniture = {name: set() for name in times if name != MODELS[-1]}
        pose_counts = dict.fromkeys(("raw_usable_pose_frames", "shown_pose_frames",
                                    "posture_unclear_frames", "suppressed_pose_boxes",
                                    "suppressed_usable_pose_boxes", "pose_only_frames"), 0)
        frames = 0
        presence = RoomPresence(vacancy_grace)
        presence_events = []
        last_timestamp = -1.0
        tracker = new_tracker()
        display_ids = {} if preview else None
        # The live preview uses elapsed seconds because processing can run below camera FPS.
        posture_hold = PostureHold(1 if preview else fps)
        intervals = PostureIntervals()
        segments = TrackSegments()
        action_tracker = action_learning.ActionTracker(segments, action_library) if action_library is not None else None
        arrivals = DoorwayArrivals(doorway)
        tv_tracker = TvWatchTracker(tv, tv_state)
        bed_timeline = BedTimeline(bed)
        table_timeline = TableTimeline(table)
        pet_activity = PetActivity(new_tracker())
        bowl_visits = BowlVisits(bowl)
        unexplained = UnexplainedActivity()
        started = monotonic()
        posture_counts = {}
        frame_ranges = {}
        active_id_counts = Counter()
        detected_without_track = 0
        render_width, render_height = (width, height) if pipeline else (width * 2, panel_height * 2)
        panel = np.zeros((render_height, render_width, 3), dtype=np.uint8)
        command = [
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{render_width}x{render_height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-threads", "2", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
        ] if temporary is not None else None
        try:
            sink = subprocess.Popen(command, stdin=subprocess.PIPE) if command else nullcontext()
            with sink as encoder:
                while ok:
                    observed_at = monotonic()
                    if camera:
                        timestamp = observed_at - started
                    else:
                        timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                        if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= last_timestamp:
                            timestamp = last_timestamp + 1 / fps if frames else 0.0
                    gap_limit = LIVE_GAP_SECONDS if camera else max(LIVE_GAP_SECONDS, 2 / fps)
                    if frames and timestamp - last_timestamp > gap_limit:
                        presence.disconnect()
                        intervals.close()
                        segments.close()
                        if action_tracker is not None:
                            action_tracker.close()
                        arrivals.reset_coverage()
                        tv_tracker.reset_coverage()
                        bed_timeline.close()
                        table_timeline.close()
                        pet_activity.close()
                        bowl_visits.close()
                        unexplained.close()
                        if not preview:
                            presence_events.append({"seconds": last_timestamp + gap_limit, "state": UNAVAILABLE})
                    last_timestamp = timestamp
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    views = [("Original", frame)]
                    detected_tv = []
                    for name, model, class_ids in models:
                        confidence = tracker.args.track_low_thresh if name == detector else DETECTION_CONFIDENCE
                        result = predict_frame(model, frame, class_ids, confidence)
                        if name == detector:
                            result = filter_screen_people(result, tv_tracker.active_tv_box(width, height))
                        times[name].append(result.speed["inference"])
                        strong = result[result.boxes.conf >= DETECTION_CONFIDENCE]
                        labels = {result.names[int(index)] for index in strong.boxes.cls.tolist()}
                        person_frames[name] += "person" in labels
                        if name in furniture:
                            furniture[name].update(labels - {"person", *SPECIES})
                        if name == detector:
                            detector_result = result
                            detected_tv = tv_boxes(strong)
                            gate_people, track_ids = track_people(frame, result, tracker)
                            boxes = person_boxes(gate_people, track_ids)
                            segment_ids = segments.observe(boxes, timestamp)
                            pet_activity.observe(frame, result, boxes, timestamp, tracker.args.track_low_thresh)
                            bowl_visits.observe((width, height), pet_activity.last_pets, pet_activity.travelling,
                                                timestamp)
                            unexplained.observe(frame, explaining_boxes(result, tv_tracker.active_tv_box(width, height)),
                                                timestamp)
                            arrivals.observe(boxes, timestamp, (width, height))
                            previous_state = presence.state
                            presence.observe(len(gate_people), timestamp)
                            if not preview and presence.state != previous_state:
                                presence_events.append({"seconds": timestamp, "state": presence.state})
                            if preview:
                                display_ids = preview_ids(track_ids, display_ids)
                            if pipeline:
                                background = plot_detections(scene_detections(result))
                            active_id_counts[len(track_ids)] += 1
                            detected_without_track += bool(len(gate_people) and not track_ids)
                            for track_id in track_ids.values():
                                ranges = frame_ranges.setdefault(track_id, [])
                                if ranges and ranges[-1][1] == frames - 1:
                                    ranges[-1][1] = frames
                                else:
                                    ranges.append([frames, frames])
                        if name == MODELS[-1]:
                            people_joints = matched_joints(gate_people, result, track_ids)
                            if action_tracker is not None:
                                action_tracker.observe(people_joints, segment_ids, timestamp, (width, height),
                                                       object_boxes(detector_result))
                            watch_states = tv_tracker.observe(frame, people_joints, detected_tv, timestamp)
                            view, usable, shown, unclear, postures = gated_pose_view(
                                background if pipeline else frame, gate_people, result, track_ids, posture_hold,
                                observed_at if preview else frames, display_ids, intervals, timestamp,
                            )
                            bed_timeline.observe(frame, boxes, postures, timestamp)
                            table_timeline.observe((width, height), people_joints, postures, timestamp)
                            if pipeline:
                                draw_review(view, boxes, segment_ids, watch_states, tv_tracker, arrivals.confirmed,
                                            timestamp, bed_timeline, table_timeline, pet_activity, bowl_visits,
                                            unexplained)
                                if action_tracker is not None:
                                    draw_actions(view, boxes, segment_ids, action_tracker, timestamp)
                            for track_id, posture in postures.items():
                                posture_counts.setdefault(track_id, Counter())[posture] += 1
                            pose_counts["raw_usable_pose_frames"] += bool(usable)
                            pose_counts["shown_pose_frames"] += bool(shown)
                            pose_counts["posture_unclear_frames"] += bool(unclear)
                            pose_counts["suppressed_pose_boxes"] += len(result.boxes) - shown
                            pose_counts["suppressed_usable_pose_boxes"] += usable - shown
                            pose_counts["pose_only_frames"] += bool(len(result.boxes) and not len(gate_people))
                            cv2.putText(view, presence.state, (8, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                                        .65, (0, 0, 0), 4, cv2.LINE_AA)
                            cv2.putText(view, presence.state, (8, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                                        .65, (255, 255, 255), 1, cv2.LINE_AA)
                            views.append(("Tracked posture", view))
                        elif not pipeline:
                            views.append((name, plot_detections(strong)))
                    if not pipeline:
                        for index, (label, image) in enumerate(views):
                            row, column = divmod(index, 2)
                            x, y = column * width, row * panel_height
                            panel[y+28:y+panel_height, x:x+width] = image
                            cv2.putText(panel, label, (x+8, y+20), cv2.FONT_HERSHEY_SIMPLEX,
                                        .55, (255, 255, 255), 1, cv2.LINE_AA)
                    frames += 1
                    if preview:
                        rate = frames / max(monotonic() - started, .001)
                        cv2.putText(view, f"{detector.upper()} | {rate:.1f} FPS | Q to quit",
                                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4)
                        cv2.putText(view, f"{detector.upper()} | {rate:.1f} FPS | Q to quit",
                                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
                        cv2.imshow(PREVIEW_WINDOW, view)
                        if cv2.waitKey(1) & 0xff in (ord("q"), 27):
                            break
                        if cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    else:
                        encoder.stdin.write((view if pipeline else panel).tobytes())
                    if frames % 100 == 0:
                        source_name = f"camera {source}" if camera else source.name
                        print(f"{source_name}: processed {frames} frames", flush=True)
                    ok, frame = capture.read()
                    if camera and not ok:
                        presence.disconnect()
                        print(presence.state, flush=True)
                # A recording's last frame lasts one frame period. Live coverage ends at the last observation.
                intervals.close(None if camera else last_timestamp + 1 / fps)
                segments.close(None if camera else last_timestamp + 1 / fps)
                if action_tracker is not None:
                    action_tracker.close()
                tv_tracker.close(None if camera else last_timestamp + 1 / fps)
                bed_timeline.close(None if camera else last_timestamp + 1 / fps)
                table_timeline.close(None if camera else last_timestamp + 1 / fps)
                pet_activity.close(None if camera else last_timestamp + 1 / fps)
                bowl_visits.close(None if camera else last_timestamp + 1 / fps)
                unexplained.close()
                if encoder is not None:
                    encoder.stdin.close()
                    if encoder.wait():
                        raise RuntimeError(f"FFmpeg failed to encode {source.name}")
            if temporary is not None:
                temporary.replace(video)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    finally:
        capture.release()
        if window_open:
            cv2.destroyAllWindows()
    if preview:
        print(f"Previewed {frames} frames at {frames / max(monotonic() - started, .001):.1f} FPS")
        return
    report = {
        "source": source.name,
        "output": video.name,
        "frames": frames,
        "fps": fps,
        "room_presence": {"vacancy_grace_seconds": vacancy_grace, "events": presence_events},
        "person_prediction_frames": person_frames,
        "tracking": {
            "detector": detector,
            "tracker": "ByteTrack",
            "frames_by_active_id_count": active_id_counts,
            "inclusive_zero_based_frame_ranges_by_id": frame_ranges,
            "person_detection_frames_without_any_active_id": detected_without_track,
        },
        "posture": {"hold_seconds": HOLD_SECONDS, "frame_counts_by_track_id": posture_counts},
        "sitting_time_by_track_id": intervals.report(),
        "track_segments": segments.report(),
        "doorway": arrivals.doorway,
        "arrivals": arrivals.report(),
        "tv": tv_tracker.report(),
        "sleep": bed_timeline.report(),
        "meals": table_timeline.report(),
        "pets": pet_activity.report()["pets"],
        "feeding": bowl_visits.report(),
        "review": unexplained.report(),
        "pose_gate": {
            "detector": detector, "minimum_box_iou": POSE_MATCH_IOU,
            "minimum_joint_confidence": JOINT_CONFIDENCE, "minimum_joints": MIN_JOINTS,
            **pose_counts,
        },
        "furniture_classes_predicted": {key: sorted(value) for key, value in furniture.items()},
        "median_cpu_inference_ms": {
            name: median(values[1:] or values) for name, values in times.items()
        },
    }
    if action_tracker is not None:
        report["actions"] = {"encoder": action_library.encoder.key, "known_actions": sorted(
            action_library.names[action] for action in action_library.actions), "readings": action_tracker.evaluations,
            "intervals": action_tracker.intervals.report()}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", type=Path)
    preview_mode = parser.add_mutually_exclusive_group()
    preview_mode.add_argument("--camera", type=int, metavar="INDEX", help="Preview a camera without recording")
    preview_mode.add_argument("--preview", action="store_true", help="Preview one saved video without recording")
    parser.add_argument("--pipeline", action="store_true", help="Write one annotated view using YOLO26s and pose")
    parser.add_argument("--detector", choices=MODELS[:2], default=POSE_GATE_MODEL,
                        help="Person and furniture detector for single-view processing")
    parser.add_argument("--vacancy-grace", type=grace_seconds, default=DEFAULT_GRACE, metavar="SECONDS")
    parser.add_argument("--doorway", type=parse_doorway, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized doorway box x1,y1,x2,y2 in [0, 1]")
    parser.add_argument("--tv", type=parse_tv, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized TV box x1,y1,x2,y2 in [0, 1]")
    parser.add_argument("--tv-state", choices=TV_STATES, default=AUTO,
                        help="How to treat the TV power state (auto, on, off, uncertain)")
    parser.add_argument("--bed", type=parse_bed, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized bed area x1,y1,x2,y2 in [0, 1] for sleep and wake times")
    parser.add_argument("--table", type=parse_table, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized table area x1,y1,x2,y2 in [0, 1] for meal routines")
    parser.add_argument("--bowl", type=parse_bowl, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized pet bowl area x1,y1,x2,y2 in [0, 1] for feeding times")
    parser.add_argument("--actions", type=Path, default=None, metavar="HISTORY.sqlite3",
                        help="Recognize the actions taught in this history file (opened read-only)")
    parser.add_argument("--action-encoder", choices=action_learning.ENCODER_CHOICES,
                        default=action_learning.DEFAULT_ENCODER, help="How movement is compared with demonstrations")
    args = parser.parse_args()
    preview = args.preview or args.camera is not None
    if args.camera is not None and (args.camera < 0 or args.videos):
        parser.error("--camera requires a nonnegative index and no video paths")
    if args.preview and len(args.videos) != 1:
        parser.error("--preview requires exactly one video path")
    if not preview and not args.videos:
        parser.error("Provide video paths or --camera INDEX")
    if preview and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("Preview needs a graphical display. Run from a desktop terminal.")
    if preview and hasattr(cv2, "currentUIFramework") and not cv2.currentUIFramework():
        parser.error("Preview needs an OpenCV build with window support.")
    if len({video.stem for video in args.videos}) != len(args.videos):
        parser.error("Video filenames must have distinct stems")
    pipeline = args.pipeline or preview
    if not pipeline and args.detector != POSE_GATE_MODEL:
        parser.error("--detector is available for single-view processing and previews")
    output = None
    if not preview:
        output = PROJECT_ROOT / ("pipeline_results" if pipeline else "video_posture")
        if args.detector != POSE_GATE_MODEL:
            output = output / args.detector
        try:
            check_output_paths(args.videos, output, pipeline)
        except ValueError as error:
            parser.error(str(error))
        output.mkdir(parents=True, exist_ok=True)
    action_library = None
    if args.actions is not None:
        if not args.actions.is_file():
            parser.error(f"{args.actions} not found")
        encoder, note = action_learning.load_encoder(args.action_encoder)
        if note:
            print(note, flush=True)
        action_library, incompatible = read_only_library(args.actions, encoder)
        if incompatible:
            print(f"{incompatible} demonstrations were saved in a format this version can't read", flush=True)
        if not action_library.actions:
            parser.error(f"{args.actions} has no taught actions")
    models = load_models((args.detector, MODELS[-1]) if pipeline else MODELS)
    sources = [args.camera] if args.camera is not None else args.videos
    for source in sources:
        try:
            compare(source, output, models, pipeline=pipeline, preview=preview, detector=args.detector,
                    vacancy_grace=args.vacancy_grace, doorway=args.doorway, tv=args.tv, tv_state=args.tv_state,
                    bed=args.bed, table=args.table, bowl=args.bowl, action_library=action_library)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
