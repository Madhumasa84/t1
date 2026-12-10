"""Serve a local browser webcam preview using the Home Tower pipeline."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from time import monotonic, time
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import cv2
import numpy as np
from PIL.JpegImagePlugin import JpegImageFile

if __package__:
    from . import arrivals, faces, feeding, household, meals, pets, presence, review, sleep, summary, tv
    from . import compare_video as video
else:
    import arrivals
    import faces
    import feeding
    import household
    import meals
    import pets
    import presence
    import review
    import sleep
    import summary
    import tv
    import compare_video as video


MAX_BYTES = 512 * 1024
MAX_JSON_BYTES = 4096
HISTORY_HOURS = 24
MAX_EDGE = 640
# The live preview draws on a blank canvas of this colour, and every pixel left this colour is sent transparent, so the
# page shows the camera video itself and only the drawings on top. Drawn colours, black outlines included, never equal it.
OVERLAY_KEY = (1, 2, 3)
PAGE = Path(__file__).with_name("camera.html").read_bytes()


def utc_text(moment):
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def record_id(value):
    """A positive SQLite row ID from JSON, where true and 1.0 are not IDs."""
    return type(value) is int and 0 < value < 2 ** 63


_UNSET = object()


class CameraPreview:
    def __init__(self, detector, history, grace, doorway=None, tv_box=None, tv_state=None, bed=None, table=None,
                 bowl=None, face_models=None):
        self.detection, self.pose = video.load_models((detector, video.MODELS[-1]))
        self._warm_up()
        self.room = presence.RoomPresence(grace)
        self.history = history
        self.household = household.Household(history)
        self.face_models = face_models  # None: nobody is named by face
        self.known_faces = self._saved_faces()
        if doorway is not None:
            self.household.set_doorway(arrivals.parse_doorway(doorway))
        if tv_box is not None:
            self.household.set_tv(tv.parse_tv(tv_box))
        if tv_state is not None:
            self.household.set_tv_state(tv.parse_tv_state(tv_state))
        if bed is not None:
            self.household.set_bed(sleep.parse_bed(bed))
        if table is not None:
            self.household.set_table(meals.parse_table(table))
        if bowl is not None:
            self.household.set_bowl(feeding.parse_bowl(bowl))
        self.history.record(presence.UNAVAILABLE)
        self.session = None
        self.last_frame = 0
        self.last_observation = 0
        self.start_tracking(monotonic())

    def _warm_up(self):
        """Run one blank frame through both models before ready so the first request does not exceed LIVE_GAP_SECONDS."""
        if self.detection is None or self.pose is None:
            return
        blank = np.zeros((480, MAX_EDGE, 3), dtype=np.uint8)
        for _, model, class_ids in (self.detection, self.pose):
            video.predict_frame(model, blank, class_ids, video.DETECTION_CONFIDENCE)

    def start_tracking(self, now):
        """A new tracker restarts track IDs, so its intervals get a new run ID."""
        self.tracker = video.new_tracker()
        self.display_ids = {}
        self.posture = video.PostureHold(1)
        self.intervals = video.PostureIntervals()
        self.tracker_run = uuid4().hex
        self.saved_intervals = 0
        self.segments = household.TrackSegments()
        self.segment_rows = {}  # open segment number -> track_segments row
        self.saved_segments = 0
        self.arrivals = arrivals.DoorwayArrivals(self.household.doorway())
        self.tv_tracker = tv.TvWatchTracker(self.household.tv(), self.household.tv_state())
        self.saved_tv_intervals = 0
        self.bed_timeline = sleep.BedTimeline(self.household.bed())
        self.saved_epochs = 0
        self.table_timeline = meals.TableTimeline(self.household.table())
        self.saved_meal_epochs = 0
        self.pet_activity = pets.PetActivity(video.new_tracker())
        self.saved_pet_segments = 0
        self.saved_pet_intervals = 0
        self.bowl_visits = feeding.BowlVisits(self.household.bowl())
        self.saved_visits = 0
        self.unexplained = review.UnexplainedActivity()
        self.saved_review_items = 0
        self.face_names = faces.FaceNames(self.face_models) if self.face_models is not None else None
        self.named_by_face = set()  # segment rows named from a face this run
        self.track_names = {}  # track -> its profile's name, as of the last frame, for the labels
        self.camera_frame, self.camera_boxes, self.camera_rows = None, [], {}
        self.in_view = []
        self.utc_offset = time() - now

    def _saved_faces(self):
        return {profile: [faces.code_from_bytes(code) for code in codes]
                for profile, codes in self.household.face_codes().items()}

    def save_face(self, segment):
        """Save the face of the person in view holding segment as the face of the segment's profile."""
        if self.face_models is None:
            raise ValueError("Face recognition is not installed")
        profile = self.household.assignments([segment]).get(segment)
        if profile is None:
            raise ValueError("Choose who this person is first")
        track = next((track for track, row in self.camera_rows.items() if row == segment), None)
        if self.session is None or track is None:
            raise ValueError("That person is not in view now")
        face = faces.faces_by_track(self.face_models.detect(self.camera_frame), self.camera_boxes).get(track)
        if face is None or face[2] < faces.SAVE_WIDTH:
            raise ValueError("No clear face: look at the camera from closer, in good light, and try again")
        code = faces.code_bytes(self.face_models.code(self.camera_frame, face))
        count = self.household.save_face(profile, code, faces.MAX_CODES)
        self.known_faces = self._saved_faces()
        return {"profile": profile, "faces": count}

    def forget_faces(self, profile):
        forgotten = self.household.forget_faces(profile)
        self.known_faces = self._saved_faces()
        return {"profile": profile, "forgotten": forgotten}

    def set_doorway(self, box):
        parsed = arrivals.parse_doorway(box)
        self.household.set_doorway(parsed)
        self.arrivals.set_doorway(parsed)
        return parsed

    def set_tv(self, box=_UNSET, state=_UNSET):
        if box is not _UNSET:
            self.household.set_tv(tv.parse_tv(box))
        if state is not _UNSET:
            self.household.set_tv_state(tv.parse_tv_state(state))
        self.tv_tracker.set_tv(self.household.tv(), self.household.tv_state())
        return self.household.tv(), self.household.tv_state()

    def set_bed(self, box):
        parsed = sleep.parse_bed(box)
        self.household.set_bed(parsed)
        self.bed_timeline.set_bed(parsed)
        self.save()
        return parsed

    def set_table(self, box):
        parsed = meals.parse_table(box)
        self.household.set_table(parsed)
        self.table_timeline.set_table(parsed)
        self.save()
        return parsed

    def set_bowl(self, box):
        parsed = feeding.parse_bowl(box)
        self.household.set_bowl(parsed)
        self.bowl_visits.set_bowl(parsed)
        self.save()
        return parsed

    def utc(self, seconds):
        return utc_text(datetime.fromtimestamp(self.utc_offset + seconds, timezone.utc))

    def save(self):
        ended = self.intervals.intervals[self.saved_intervals:]
        if ended:
            self.history.record_intervals(self.tracker_run, [
                (track, posture, self.utc(start), self.utc(end), end - start) for track, posture, start, end in ended])
            self.saved_intervals += len(ended)
        ended_tv = self.tv_tracker.intervals.intervals[self.saved_tv_intervals:]
        if ended_tv:
            self.history.record_tv_intervals(self.tracker_run, [
                (track, state, self.utc(start), self.utc(end), end - start) for track, state, start, end in ended_tv])
            self.saved_tv_intervals += len(ended_tv)
        epochs = self.bed_timeline.epochs[self.saved_epochs:]
        if epochs:
            self.household.record_sleep_epochs(self.tracker_run, [
                (self.utc(start), self.utc(end), kind, tracks) for start, end, kind, tracks in epochs])
            self.saved_epochs += len(epochs)
        meal_epochs = self.table_timeline.epochs[self.saved_meal_epochs:]
        if meal_epochs:
            self.household.record_meal_epochs(self.tracker_run, [
                (self.utc(start), self.utc(end), track, at_table, readable, gestures, ended)
                for start, end, track, at_table, readable, gestures, ended in meal_epochs])
            self.saved_meal_epochs += len(meal_epochs)
        pet_segments = self.pet_activity.segments.segments[self.saved_pet_segments:]
        if pet_segments:
            self.household.record_pet_segments(self.tracker_run, [
                (track, self.pet_activity.species[track], self.utc(start), self.utc(end), ended_by)
                for _, track, start, end, ended_by in pet_segments])
            self.saved_pet_segments += len(pet_segments)
        pet_intervals = self.pet_activity.intervals.intervals[self.saved_pet_intervals:]
        if pet_intervals:
            self.household.record_pet_intervals(self.tracker_run, [
                (track, activity, self.utc(start), self.utc(end)) for track, activity, start, end in pet_intervals])
            self.saved_pet_intervals += len(pet_intervals)
        visits = self.bowl_visits.visits[self.saved_visits:]
        if visits:
            self.household.record_feeding_visits(self.tracker_run, [
                (track, species, self.utc(start), self.utc(end), seconds) for track, species, start, end, seconds in visits])
            self.saved_visits += len(visits)
        items = self.unexplained.items[self.saved_review_items:]
        if items:
            self.household.record_review_items(self.tracker_run, self.household.room(), review.REASON, [
                (self.utc(start), self.utc(end), peak, area) for start, end, peak, area in items])
            self.saved_review_items += len(items)
        for segment, _, _, end, ended_by in self.segments.segments[self.saved_segments:]:
            self.household.end_segment(self.segment_rows.pop(segment), self.utc(end), ended_by)
        self.saved_segments = len(self.segments.segments)

    def end_coverage(self):
        self.intervals.close()
        self.segments.close()
        self.arrivals.reset_coverage()
        self.tv_tracker.reset_coverage()
        self.bed_timeline.close()
        self.table_timeline.close()
        self.pet_activity.close()
        self.bowl_visits.close()
        self.unexplained.close()
        self.save()
        self.in_view = []
        self.history.record(presence.UNAVAILABLE)
        self.room.disconnect()

    def disconnect(self):
        if self.session is not None:
            self.end_coverage()
            self.session = None

    def check_connection(self):
        if self.session is not None and monotonic() - self.last_frame > presence.LIVE_GAP_SECONDS:
            self.disconnect()

    def annotate(self, session, frame):
        now = monotonic()
        self.check_connection()
        if session != self.session:
            self.disconnect()
            self.session = session
            self.start_tracking(now)
        elif now - self.last_observation > presence.LIVE_GAP_SECONDS:
            self.end_coverage()
        _, detector, object_classes = self.detection
        _, pose, pose_classes = self.pose
        detection = video.predict_frame(detector, frame, object_classes, self.tracker.args.track_low_thresh)
        tv_boxes = video.tv_boxes(detection)
        detection = tv.filter_screen_people(detection, self.tv_tracker.active_tv_box(frame.shape[1], frame.shape[0]))
        people, track_ids = video.track_people(frame, detection, self.tracker)
        boxes = video.person_boxes(people, track_ids)
        segments = self.segments.observe(boxes, now)
        self.pet_activity.observe(frame, detection, boxes, now, self.tracker.args.track_low_thresh)
        self.bowl_visits.observe((frame.shape[1], frame.shape[0]), self.pet_activity.last_pets,
                                 self.pet_activity.travelling, now)
        self.unexplained.observe(frame, review.explaining_boxes(
            detection, self.tv_tracker.active_tv_box(frame.shape[1], frame.shape[0])), now)
        for track, segment in segments.items():
            if segment not in self.segment_rows:
                self.segment_rows[segment] = self.household.start_segment(self.tracker_run, track, self.utc(now))
        new_arrivals = self.arrivals.observe(boxes, now, (frame.shape[1], frame.shape[0]))
        self.display_ids = video.preview_ids(track_ids, self.display_ids)
        annotated = video.plot_detections(video.scene_detections(detection), np.full_like(frame, OVERLAY_KEY))
        if len(people) == 0:
            self.posture.update({}, now)
            self.intervals.observe({}, now)
            people_joints = []
            postures = {}
        else:
            joints = video.predict_frame(pose, frame, pose_classes, video.DETECTION_CONFIDENCE)
            annotated, _, _, _, postures = video.gated_pose_view(
                annotated, people, joints, track_ids, self.posture, now, self.display_ids, self.intervals, now,
                names=self.track_names)
            people_joints = video.matched_joints(people, joints, track_ids)
        watch_states = self.tv_tracker.observe(frame, people_joints, tv_boxes, now)
        video.draw_pets(annotated, self.pet_activity)
        video.draw_unexplained(annotated, self.unexplained)
        self.bed_timeline.observe(frame, boxes, postures, now)
        self.table_timeline.observe((frame.shape[1], frame.shape[0]), people_joints, postures, now)
        self.save()
        for track, arrived_at in new_arrivals:
            segment = segments.get(track)
            segment_row = self.segment_rows.get(segment) if segment is not None else None
            self.household.record_arrival(self.tracker_run, track, segment_row, self.utc(arrived_at))
        # A crowded track holds no segment, so it can't be assigned until it is clear of other people.
        rows = {track: self.segment_rows[segment] for track, segment in segments.items()}
        profiles = self.household.assignments(rows.values())
        self.camera_frame, self.camera_boxes, self.camera_rows = frame, boxes, rows
        if self.face_names is not None:
            waiting = {track: row for track, row in rows.items() if profiles.get(row) is None}
            for row, profile in self.face_names.observe(frame, boxes, waiting, self.known_faces).items():
                self.household.assign(row, profile)
                profiles[row] = profile
                self.named_by_face.add(row)
        names = {profile["id"]: profile["name"] for profile in self.household.profiles()} if profiles else {}
        self.track_names = {track: names[profiles[row]] for track, row in rows.items() if profiles.get(row) in names}
        self.in_view = [{"id": self.display_ids[track], "segment": rows.get(track), "profile": profiles.get(rows.get(track)),
                         "watch_state": watch_states.get(track),
                         "named_by_face": rows.get(track) in self.named_by_face}
                        for track in sorted(set(track_ids.values()), key=self.display_ids.get)]
        previous = self.room.state
        state = self.room.observe(len(people), now)
        if previous != state:
            self.history.record(state)
        else:
            self.history.touch()
        self.last_observation = now
        self.last_frame = monotonic()
        return annotated


def overlay_png(drawn):
    """The drawings of a frame annotated on the OVERLAY_KEY canvas, as a PNG that is transparent everywhere else."""
    alpha = np.where(np.any(drawn != OVERLAY_KEY, axis=2), 255, 0).astype(np.uint8)
    ok, png = cv2.imencode(".png", np.dstack([drawn, alpha]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return png.tobytes() if ok else None


class PreviewServer(HTTPServer):
    def service_actions(self):
        self.preview.check_connection()


class CameraHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def allowed_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

    def send_bytes(self, content, content_type, headers=(), status=200):
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, value, status=200):
        self.send_bytes(json.dumps(value).encode(), "application/json", status=status)

    def do_GET(self):
        if not self.allowed_host():
            self.send_error(403)
        elif self.path == "/":
            self.send_bytes(PAGE, "text/html; charset=utf-8")
        elif urlsplit(self.path).path == "/summary":
            now = datetime.now(timezone.utc)
            dates = parse_qs(urlsplit(self.path).query).get("date", [])
            try:
                day = summary.parse_day(dates[0]) if dates else now.astimezone().date()
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)
                return
            self.send_json(summary.daily_summary(self.server.preview.household, day, now))
        elif self.path == "/household":
            since_time = datetime.now(timezone.utc) - timedelta(hours=HISTORY_HOURS)
            since = utc_text(since_time)
            preview = self.server.preview
            records = preview.household
            self.send_json({"roles": household.ROLES, "hours": HISTORY_HOURS, "profiles": records.profiles(),
                            "segments": records.segments(since), "doorway": records.doorway(),
                            "arrivals": records.arrivals(since),
                            "tv": {"box": records.tv(), "state": records.tv_state(), "states": tv.TV_STATES,
                                   "detected_state": preview.tv_tracker.last_screen_state},
                            "bed": records.bed(), "bed_state": preview.bed_timeline.last_kind,
                            "sleep": sleep.household_episodes(records, since_time),
                            "table": records.table(), "at_table": preview.table_timeline.last_at_table,
                            **dict(zip(("meals", "meal_frequency"),
                                       meals.household_meals(records, since_time, datetime.now(timezone.utc)))),
                            "species": household.PET_SPECIES,
                            **dict(zip(("pets", "pet_segments"), pets.household_pets(records, since))),
                            "pet_sleep": pets.household_pet_sleep(records, since_time),
                            "pets_in_view": [{"species": species, "activity": preview.pet_activity.states.get(track)}
                                             for track, _, species in preview.pet_activity.last_pets],
                            "room": records.room(), "review_items": records.review_items(since),
                            "faces": {"available": preview.face_models is not None, "saved": records.face_counts()},
                            "bowl": records.bowl(), "at_bowl": len(preview.bowl_visits.at_bowl),
                            **dict(zip(("feeding", "feeding_habits"),
                                       feeding.household_feeding(records, since_time, datetime.now(timezone.utc))))})
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.allowed_host() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
            self.send_error(403)
        elif self.path == "/frame":
            self.post_frame()
        elif self.path in ("/profiles", "/assign", "/doorway", "/tv", "/bed", "/table", "/meals/confirm",
                           "/arrivals/assign", "/arrivals/visitor", "/pets", "/pets/assign", "/bowl", "/room",
                           "/review/dismiss", "/faces", "/faces/forget"):
            self.post_household()
        else:
            self.send_error(404)

    def post_household(self):
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(400, "Invalid length")
            return
        if not 0 < length <= MAX_JSON_BYTES:
            self.send_error(413)
            return
        try:
            body = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):  # bad JSON, bad UTF-8, or nesting deeper than the parser allows
            body = None
        if not isinstance(body, dict):
            self.send_json({"error": "Send a JSON object"}, 400)
            return
        records = self.server.preview.household
        try:
            if self.path == "/profiles":
                self.send_json({"id": records.create_profile(body.get("name"), body.get("role"))}, 201)
                return
            if self.path == "/pets":
                self.send_json({"id": records.create_pet(body.get("name"), body.get("species"))}, 201)
                return
            if self.path == "/faces":
                if not record_id(body.get("segment")):
                    raise ValueError("segment must be an ID")
                self.send_json(self.server.preview.save_face(body["segment"]))
                return
            if self.path == "/faces/forget":
                if not record_id(body.get("profile")):
                    raise ValueError("profile must be an ID")
                self.send_json(self.server.preview.forget_faces(body["profile"]))
                return
            if self.path == "/pets/assign":
                segment, pet = body.get("segment"), body.get("pet")
                if not record_id(segment) or not (pet is None or record_id(pet)):
                    raise ValueError("segment must be an ID, and pet an ID or null")
                records.assign_pet(segment, pet)
                self.send_json({"segment": segment, "pet": pet})
                return
            if self.path == "/doorway":
                if "doorway" not in body:
                    raise ValueError("Send doorway coordinates or null")
                self.send_json({"doorway": self.server.preview.set_doorway(body["doorway"])})
                return
            if self.path == "/bed":
                if "bed" not in body:
                    raise ValueError("Send bed coordinates or null")
                self.send_json({"bed": self.server.preview.set_bed(body["bed"])})
                return
            if self.path == "/table":
                if "table" not in body:
                    raise ValueError("Send table coordinates or null")
                self.send_json({"table": self.server.preview.set_table(body["table"])})
                return
            if self.path == "/room":
                name = review.room_name(body.get("room"))
                records.set_room(name)
                self.send_json({"room": name})
                return
            if self.path == "/review/dismiss":
                item, dismissed = body.get("item"), body.get("dismissed", True)
                if not record_id(item) or not isinstance(dismissed, bool):
                    raise ValueError("item must be an ID, and dismissed a boolean")
                records.dismiss_review_item(item, dismissed)
                self.send_json({"item": item, "dismissed": dismissed})
                return
            if self.path == "/bowl":
                if "bowl" not in body:
                    raise ValueError("Send bowl coordinates or null")
                self.send_json({"bowl": self.server.preview.set_bowl(body["bowl"])})
                return
            if self.path == "/meals/confirm":
                meal, confirmed = body.get("meal"), body.get("confirmed")
                if not isinstance(meal, str) or not (confirmed is None or isinstance(confirmed, bool)):
                    raise ValueError("meal must be a meal ID, and confirmed a boolean or null")
                now = datetime.now(timezone.utc)
                known, _ = meals.household_meals(records, now - timedelta(days=meals.FREQUENCY_DAYS), now,
                                                 include_rejected=True)
                if meal not in {item["id"] for item in known}:
                    raise LookupError("No such meal")
                records.confirm_meal(meal, confirmed)
                self.send_json({"meal": meal, "confirmed": confirmed})
                return
            if self.path == "/tv":
                if "tv" not in body and "state" not in body:
                    raise ValueError("Send tv coordinates, state, or both")
                box, state = self.server.preview.set_tv(
                    body["tv"] if "tv" in body else _UNSET,
                    body["state"] if "state" in body else _UNSET,
                )
                self.send_json({"tv": box, "state": state})
                return
            if self.path in ("/assign", "/arrivals/assign"):
                key = "segment" if self.path == "/assign" else "arrival"
                target, profile = body.get(key), body.get("profile")
                if not record_id(target) or not (profile is None or record_id(profile)):
                    raise ValueError(f"{key} must be an ID, and profile an ID or null")
                (records.assign if key == "segment" else records.assign_arrival)(target, profile)
                self.send_json({key: target, "profile": profile})
                return
            if self.path == "/arrivals/visitor":
                arrival, visitor = body.get("arrival"), body.get("visitor", True)
                if not record_id(arrival) or not isinstance(visitor, bool):
                    raise ValueError("arrival must be an ID, and visitor a boolean")
                records.mark_visitor(arrival, visitor)
                self.send_json({"arrival": arrival, "visitor": visitor})
                return
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except LookupError as error:
            self.send_json({"error": str(error)}, 404)

    def post_frame(self):
        if self.headers.get_content_type() != "image/jpeg":
            self.send_error(415)
            return
        try:
            session = UUID(self.headers.get("X-Camera-Session", ""))
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(400, "Invalid session or frame length")
            return
        if not 0 < length <= MAX_BYTES:
            self.send_error(413)
            return

        try:
            payload = self.rfile.read(length)
            with JpegImageFile(BytesIO(payload)) as image:
                if max(image.size) > MAX_EDGE:
                    self.send_error(413, "Frame dimensions exceed 640 pixels")
                    return
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, SyntaxError, ValueError):
            self.send_error(400, "Invalid JPEG frame")
            return
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        overlay = overlay_png(self.server.preview.annotate(session, frame))
        if overlay is None:
            self.send_error(500, "Could not encode preview")
            return
        preview = self.server.preview
        self.send_bytes(overlay, "image/png", [
            ("X-Room-Presence", preview.room.state), ("X-People", json.dumps(preview.in_view, separators=(",", ":")))])

    def log_request(self, code="-", size="-"):
        if self.path != "/frame" or str(code) != "200":
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--detector", choices=video.MODELS[:2], default=video.POSE_GATE_MODEL)
    parser.add_argument("--vacancy-grace", type=presence.grace_seconds, default=presence.DEFAULT_GRACE,
                        metavar="SECONDS")
    parser.add_argument("--history", type=Path, default=video.PROJECT_ROOT / "room-presence.sqlite3")
    parser.add_argument("--doorway", type=arrivals.parse_doorway, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized doorway box x1,y1,x2,y2 in [0, 1]")
    parser.add_argument("--tv", type=tv.parse_tv, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized TV box x1,y1,x2,y2 in [0, 1]")
    parser.add_argument("--tv-state", choices=tv.TV_STATES, default=None,
                        help="How to treat the TV power state (auto, on, off, uncertain)")
    parser.add_argument("--bed", type=sleep.parse_bed, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized bed area x1,y1,x2,y2 in [0, 1] for sleep and wake times")
    parser.add_argument("--table", type=meals.parse_table, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized table area x1,y1,x2,y2 in [0, 1] for meal routines")
    parser.add_argument("--bowl", type=feeding.parse_bowl, default=None, metavar="X1,Y1,X2,Y2",
                        help="Normalized pet bowl area x1,y1,x2,y2 in [0, 1] for feeding times")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    with PreviewServer(("127.0.0.1", args.port), CameraHandler) as server:
        history = presence.PresenceHistory(args.history)
        server.preview = CameraPreview(args.detector, history, args.vacancy_grace,
                                       doorway=args.doorway, tv_box=args.tv, tv_state=args.tv_state,
                                       bed=args.bed, table=args.table, bowl=args.bowl,
                                       face_models=faces.load_models())
        print(f"Home Tower is ready at http://localhost:{args.port}/ ({args.detector})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.preview.disconnect()
            history.db.close()


if __name__ == "__main__":
    main()
