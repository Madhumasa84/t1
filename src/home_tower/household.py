"""Household profiles, and the track segments that carry an assignment from a visible track to a person."""

import json
import sqlite3
import unicodedata

SEGMENT_GAP_SECONDS = .5
CROWDED_IOU = .5
NEIGHBOUR_OVERLAP = .25
FLICKER_SECONDS = .1
ROLES = ("parent", "grandparent", "child")
PET_SPECIES = ("cat", "dog")
MAX_NAME_LENGTH = 40


def overlap(a, b):
    """The intersection of two xyxy boxes as a share of the smaller box."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def iou(a, b):
    """The intersection of two xyxy boxes over their union: the measure the tracker matches boxes by."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    return intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


class TrackSegments:
    """Split each track into segments that hold one person, so that an assignment never outlives that certainty.

    Times are on PostureIntervals' clock: video timestamps for recordings, elapsed time for live input. The tracker
    can swap two people's IDs when their boxes look alike to it, or when one is hidden behind the other and
    reappears. So a track is crowded, and its segment ends at that observation, when:
    - its box and another person box overlap by CROWDED_IOU or more of their union;
    - a box beside it (overlapping by NEIGHBOUR_OVERLAP or more of the smaller box) is untracked, or belongs to a
      track that was not there in the previous observation.
    A track that vanishes beside others ends their segments and its own at the first observation without it,
    unless it is back within FLICKER_SECONDS: a detection that drops out for a frame or two hides nobody. Whether it
    is back is known only later, so those segments are ended then, back-dated to when it vanished.
    A box nested inside a much larger one, such as a carer standing behind a chair, is not crowded by itself.
    A newly appearing or untracked neighbour that vanishes within FLICKER_SECONDS without reaching CROWDED_IOU
    does not split an established segment; if it stays longer, the neighbour's segment ends back-dated to when
    it appeared.
    Otherwise a segment ends at the first observation without its track once the track has been missing for more
    than SEGMENT_GAP_SECONDS, or when coverage ends. A crowded track belongs to no segment; once it is clear it
    starts a new one. Segment numbers are unique for the life of the recorder; use a new recorder per tracker.
    """

    def __init__(self):
        self.segments = []  # (segment, track, start, end, ended_by), in the order they ended
        self.open = {}  # track -> [segment, start, missing since or None]
        self.previous = {}  # track -> box in the previous observation
        self.hidden = {}  # track that vanished beside others -> (when, those others)
        self.confirmed = set()  # tracks that did not just appear overlapping an open track
        self.appearing = {}  # new track (or None for untracked) beside open tracks -> [when, beside]
        self.started = 0
        self.last = None

    def observe(self, boxes, now):
        """Record every person box at time now as (track ID or None, xyxy). Returns {track: segment}."""
        present = {track for track, _ in boxes if track is not None}
        has_untracked = any(track is None for track, _ in boxes)
        back = set()
        for track, (since, beside) in list(self.hidden.items()):
            if track in present and now - since <= FLICKER_SECONDS:
                back.add(track)
                del self.hidden[track]
            elif now - since > FLICKER_SECONDS:
                self._end_hidden(track, since, beside)
        for track, box in self.previous.items():
            if track not in present and track not in self.hidden and track in self.confirmed:
                beside = {other for other, other_box in self.previous.items()
                          if other != track and overlap(box, other_box) >= NEIGHBOUR_OVERLAP}
                if beside:
                    self.hidden[track] = (now, beside)

        split_at = {}
        for key, (since, beside) in list(self.appearing.items()):
            still_here = has_untracked if key is None else key in present
            if now - since > FLICKER_SECONDS:
                del self.appearing[key]
                if key is not None and still_here:
                    self.confirmed.add(key)
                for other in beside:
                    if other in self.open:
                        split_at[other] = min(split_at.get(other, since), since)
            elif not still_here:
                del self.appearing[key]

        crowded = set()
        for index, (track, box) in enumerate(boxes):
            if track is not None and any(
                    iou(box, other_box) >= CROWDED_IOU
                    or (overlap(box, other_box) >= NEIGHBOUR_OVERLAP and other not in self.previous
                        and other not in back and other is not None
                        and (other in self.confirmed or self.last is None))
                    for other_index, (other, other_box) in enumerate(boxes) if other_index != index):
                crowded.add(track)

        if self.last is None:
            self.confirmed.update(present)
        else:
            for index, (track, box) in enumerate(boxes):
                if track is not None and track in self.confirmed:
                    continue
                beside = {other for other_index, (other, other_box) in enumerate(boxes)
                          if other_index != index and other is not None and other in self.open
                          and overlap(box, other_box) >= NEIGHBOUR_OVERLAP}
                if track is None:
                    if beside:
                        entry = self.appearing.setdefault(None, [now, set()])
                        entry[1].update(beside)
                elif track not in self.appearing:
                    if beside:
                        self.appearing[track] = [now, beside]
                    else:
                        self.confirmed.add(track)

        for track, entry in list(self.open.items()):
            missing_since = entry[2]
            if missing_since is not None and now - missing_since > SEGMENT_GAP_SECONDS:
                self._end(track, missing_since, "absent")
            elif track in split_at:
                self._end(track, max(split_at[track], entry[1]), "crowded")
            elif track in crowded:
                self._end(track, now, "crowded")
            elif track in present:
                entry[2] = None
            elif missing_since is None:
                entry[2] = now
        # Beside someone whose dropout is still undecided, a track may carry on its segment but not start one.
        waiting = set().union(*(beside for _, beside in self.hidden.values()))
        current = {}
        for track in sorted(present - crowded):
            if track not in self.open:
                if track in waiting:
                    continue
                self.started += 1
                self.open[track] = [self.started, now, None]
            current[track] = self.open[track][0]
        self.previous = {track: box for track, box in boxes if track is not None}
        self.last = now
        return current

    def _end_hidden(self, track, since, beside):
        """A track was hidden beside others for too long: end its and their segments from when it vanished."""
        del self.hidden[track]
        for other in beside | {track}:
            if other in self.open:
                self._end(other, max(since, self.open[other][1]), "crowded")

    def close(self, end=None):
        """End coverage. A missing track ends where it went missing; the rest at end, or the last observation."""
        close_at = self.last if end is None else end
        for key, (since, beside) in list(self.appearing.items()):
            del self.appearing[key]
            if close_at is not None and close_at - since > FLICKER_SECONDS:
                for other in beside:
                    if other in self.open:
                        self._end(other, max(since, self.open[other][1]), "crowded")
        for track, (since, beside) in list(self.hidden.items()):
            self._end_hidden(track, since, beside)
        for track, (_, _, missing_since) in list(self.open.items()):
            if missing_since is not None:
                self._end(track, missing_since, "absent")
            else:
                self._end(track, close_at, "coverage")
        self.previous = {}

    def _end(self, track, end, ended_by):
        segment, start, _ = self.open.pop(track)
        self.segments.append((segment, track, start, end, ended_by))

    def report(self):
        """Closed segments in start order, rounded to milliseconds."""
        return [{"segment": segment, "track_id": track, "start_seconds": round(start, 3),
                 "end_seconds": round(end, 3), "ended_by": ended_by}
                for segment, track, start, end, ended_by in sorted(self.segments, key=lambda row: (row[2], row[0]))]


def profile_name(value):
    """Collapse whitespace. Any script is allowed, control characters are not."""
    if not isinstance(value, str):
        raise ValueError("Name must be text")
    name = " ".join(value.split())
    if not 0 < len(name) <= MAX_NAME_LENGTH or any(unicodedata.category(c) == "Cc" for c in name):
        raise ValueError(f"Name must be 1-{MAX_NAME_LENGTH} characters with no control characters")
    return name


class Household:
    """Profiles and segment assignments, kept in a PresenceHistory's SQLite file beside its posture intervals.

    A person's activity is the overlap of their assigned segments with the posture intervals of the same tracker
    run and track. Time outside an assigned segment counts toward nobody.
    """

    def __init__(self, history):
        self.history = history
        self.db = db = history.db
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                role TEXT NOT NULL CHECK (role IN ('parent', 'grandparent', 'child')),
                created_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            )""")
            # A saved face is a code from faces.py, never a picture.
            db.execute("""CREATE TABLE IF NOT EXISTS face_codes (
                id INTEGER PRIMARY KEY, profile_id INTEGER NOT NULL REFERENCES profiles(id), code BLOB NOT NULL,
                saved_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            )""")
            # Times use the posture intervals' format, so they compare as text.
            db.execute("""CREATE TABLE IF NOT EXISTS track_segments (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL,
                started_at_utc TEXT NOT NULL, ended_at_utc TEXT, ended_by TEXT,
                profile_id INTEGER REFERENCES profiles (id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY, value TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS arrivals (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL,
                segment_id INTEGER REFERENCES track_segments (id),
                arrived_at_utc TEXT NOT NULL,
                profile_id INTEGER REFERENCES profiles (id),
                visitor INTEGER NOT NULL DEFAULT 0 CHECK (visitor IN (0, 1)),
                UNIQUE (tracker_run, track_id, arrived_at_utc)
            )""")
            # Closed sleep epochs of the bed area; tracks is a JSON list of the run's track IDs seen in bed.
            db.execute("""CREATE TABLE IF NOT EXISTS sleep_epochs (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, started_at_utc TEXT NOT NULL,
                ended_at_utc TEXT NOT NULL, kind TEXT NOT NULL, tracks TEXT NOT NULL
            )""")
            # Closed meal epochs of one track at the table area; coverage_ended marks the last before coverage ended.
            db.execute("""CREATE TABLE IF NOT EXISTS meal_epochs (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL,
                started_at_utc TEXT NOT NULL, ended_at_utc TEXT NOT NULL, at_table_seconds REAL NOT NULL,
                readable_seconds REAL NOT NULL, gestures INTEGER NOT NULL,
                coverage_ended INTEGER NOT NULL CHECK (coverage_ended IN (0, 1))
            )""")
            # The household's answer to a meal or possible meal, keyed by the id household_meals gives it.
            db.execute("""CREATE TABLE IF NOT EXISTS meal_confirmations (
                meal_id TEXT PRIMARY KEY, confirmed INTEGER NOT NULL CHECK (confirmed IN (0, 1))
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS pet_profiles (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                species TEXT NOT NULL CHECK (species IN ('cat', 'dog'))
            )""")
            # Closed pet track segments, saved once they end. Pet tracks come from their own tracker, so their IDs
            # are apart from people's.
            db.execute("""CREATE TABLE IF NOT EXISTS pet_segments (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL,
                species TEXT NOT NULL, started_at_utc TEXT NOT NULL, ended_at_utc TEXT NOT NULL,
                ended_by TEXT NOT NULL, pet_id INTEGER REFERENCES pet_profiles (id)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS pet_intervals (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL,
                activity TEXT NOT NULL, started_at_utc TEXT NOT NULL, ended_at_utc TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS feeding_visits (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL, species TEXT NOT NULL,
                started_at_utc TEXT NOT NULL, ended_at_utc TEXT NOT NULL, at_bowl_seconds REAL NOT NULL
            )""")
            # Sustained movement no feature explained, for the household to look at or dismiss.
            db.execute("""CREATE TABLE IF NOT EXISTS review_items (
                id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, room TEXT NOT NULL, started_at_utc TEXT NOT NULL,
                ended_at_utc TEXT NOT NULL, reason TEXT NOT NULL, peak_share REAL NOT NULL, area TEXT NOT NULL,
                dismissed INTEGER NOT NULL DEFAULT 0 CHECK (dismissed IN (0, 1))
            )""")
            # A segment left open by a crash ends at its last saved interval; nothing after that was saved.
            db.execute("""UPDATE track_segments SET ended_by = 'coverage', ended_at_utc = COALESCE(
                NULLIF(MAX(
                    COALESCE((SELECT MAX(i.ended_at_utc) FROM posture_intervals i
                        WHERE i.tracker_run = track_segments.tracker_run
                        AND i.track_id = track_segments.track_id AND i.ended_at_utc > track_segments.started_at_utc), ''),
                    COALESCE((SELECT MAX(t.ended_at_utc) FROM tv_intervals t
                        WHERE t.tracker_run = track_segments.tracker_run
                        AND t.track_id = track_segments.track_id AND t.ended_at_utc > track_segments.started_at_utc), '')
                ), ''),
                started_at_utc) WHERE ended_at_utc IS NULL""")

    def create_profile(self, name, role):
        name = profile_name(name)
        if role not in ROLES:
            raise ValueError(f"Role must be one of {', '.join(ROLES)}")
        try:
            with self.db:
                return self.db.execute("INSERT INTO profiles (name, role) VALUES (?, ?)", (name, role)).lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"A profile named {name} already exists") from None

    def profiles(self):
        return [{"id": row[0], "name": row[1], "role": row[2]}
                for row in self.db.execute("SELECT id, name, role FROM profiles ORDER BY name")]

    def start_segment(self, tracker_run, track, started_at_utc):
        with self.db:
            segment = self.db.execute("""INSERT INTO track_segments (tracker_run, track_id, started_at_utc)
                VALUES (?, ?, ?)""", (tracker_run, track, started_at_utc)).lastrowid
            self.db.execute(
                "UPDATE arrivals SET segment_id = ? WHERE tracker_run = ? AND track_id = ? AND segment_id IS NULL",
                (segment, tracker_run, track),
            )
            return segment

    def end_segment(self, segment, ended_at_utc, ended_by):
        with self.db:
            self.db.execute("UPDATE track_segments SET ended_at_utc = ?, ended_by = ? WHERE id = ?",
                            (ended_at_utc, ended_by, segment))

    def save_face(self, profile, code, keep):
        """Save a face code (bytes) for profile, keeping only its newest keep codes. Returns how many it has."""
        with self.db:
            self._require_profile(profile)
            self.db.execute("INSERT INTO face_codes (profile_id, code) VALUES (?, ?)", (profile, code))
            self.db.execute("""DELETE FROM face_codes WHERE profile_id = ? AND id NOT IN (
                SELECT id FROM face_codes WHERE profile_id = ? ORDER BY id DESC LIMIT ?)""", (profile, profile, keep))
        return self.face_counts().get(profile, 0)

    def face_codes(self):
        """{profile: [code bytes]} of every saved face."""
        codes = {}
        for profile, code in self.db.execute("SELECT profile_id, code FROM face_codes ORDER BY id"):
            codes.setdefault(profile, []).append(code)
        return codes

    def face_counts(self):
        return dict(self.db.execute("SELECT profile_id, COUNT(*) FROM face_codes GROUP BY profile_id"))

    def forget_faces(self, profile):
        """Delete every saved face of profile; returns how many were deleted."""
        with self.db:
            self._require_profile(profile)
            return self.db.execute("DELETE FROM face_codes WHERE profile_id = ?", (profile,)).rowcount

    def _require_profile(self, profile):
        if profile is not None and not self.db.execute("SELECT 1 FROM profiles WHERE id = ?", (profile,)).fetchone():
            raise LookupError("No such profile")

    def _arrival_segment(self, arrival):
        row = self.db.execute("SELECT segment_id FROM arrivals WHERE id = ?", (arrival,)).fetchone()
        if row is None:
            raise LookupError("No such arrival")
        return row[0]

    def assign(self, segment, profile):
        """Give a segment to a profile, or to nobody with None. Correcting an assignment is assigning again."""
        with self.db:
            self._require_profile(profile)
            if not self.db.execute("UPDATE track_segments SET profile_id = ? WHERE id = ?", (profile, segment)).rowcount:
                raise LookupError("No such segment")
            self.db.execute("""UPDATE arrivals SET profile_id = ?,
                visitor = CASE WHEN ? IS NOT NULL THEN 0 ELSE visitor END WHERE segment_id = ?""",
                            (profile, profile, segment))

    def _setting(self, key, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def _set_setting(self, key, value):
        with self.db:
            if value is None:
                self.db.execute("DELETE FROM settings WHERE key = ?", (key,))
            else:
                self.db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                                (key, json.dumps(value)))

    def doorway(self):
        """Saved normalized [x1, y1, x2, y2] doorway box, or None if not configured."""
        return self._setting("doorway")

    def set_doorway(self, box):
        """Persist or clear the normalized doorway coordinates."""
        self._set_setting("doorway", box)

    def tv(self):
        """Saved normalized [x1, y1, x2, y2] TV box, or None if not configured."""
        return self._setting("tv")

    def set_tv(self, box):
        """Persist or clear the normalized TV coordinates."""
        self._set_setting("tv", box)

    def tv_state(self):
        """Configured TV state override ('auto', 'on', 'off', or 'uncertain')."""
        return self._setting("tv_state", "auto")

    def set_tv_state(self, state):
        """Persist the configured TV state mode."""
        self._set_setting("tv_state", state)

    def bed(self):
        """Saved normalized [x1, y1, x2, y2] bed area, or None if not configured."""
        return self._setting("bed")

    def set_bed(self, box):
        """Persist or clear the normalized bed area."""
        self._set_setting("bed", box)

    def record_sleep_epochs(self, tracker_run, rows):
        """Save (started_at_utc, ended_at_utc, kind, [track IDs]) epochs."""
        if rows:
            with self.db:
                self.db.executemany("""INSERT INTO sleep_epochs (tracker_run, started_at_utc, ended_at_utc, kind, tracks)
                    VALUES (?, ?, ?, ?, ?)""", [(tracker_run, start, end, kind, json.dumps(tracks))
                                                for start, end, kind, tracks in rows])

    def sleep_epochs(self, since_utc):
        """Epochs that ended after since_utc in time order, as (started_at_utc, ended_at_utc, kind, [(run, track)])."""
        rows = self.db.execute("""SELECT tracker_run, started_at_utc, ended_at_utc, kind, tracks FROM sleep_epochs
            WHERE ended_at_utc > ? ORDER BY started_at_utc, id""", (since_utc,))
        return [(start, end, kind, [(run, track) for track in json.loads(tracks)])
                for run, start, end, kind, tracks in rows]

    def table(self):
        """Saved normalized [x1, y1, x2, y2] table area, or None if not configured."""
        return self._setting("table")

    def set_table(self, box):
        """Persist or clear the normalized table area."""
        self._set_setting("table", box)

    def record_meal_epochs(self, tracker_run, rows):
        """Save (started_at_utc, ended_at_utc, track, at_table, readable, gestures, coverage_ended) epochs."""
        if rows:
            with self.db:
                self.db.executemany("""INSERT INTO meal_epochs (tracker_run, track_id, started_at_utc, ended_at_utc,
                    at_table_seconds, readable_seconds, gestures, coverage_ended) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    [(tracker_run, track, start, end, at_table, readable, gestures, int(ended))
                     for start, end, track, at_table, readable, gestures, ended in rows])

    def meal_epochs(self, since_utc):
        """Epochs that ended after since_utc in time order, as
        (started_at_utc, ended_at_utc, (run, track), at_table, readable, gestures, coverage_ended)."""
        rows = self.db.execute("""SELECT started_at_utc, ended_at_utc, tracker_run, track_id, at_table_seconds,
            readable_seconds, gestures, coverage_ended FROM meal_epochs WHERE ended_at_utc > ?
            ORDER BY started_at_utc, id""", (since_utc,))
        return [(start, end, (run, track), at_table, readable, gestures, bool(ended))
                for start, end, run, track, at_table, readable, gestures, ended in rows]

    def meal_confirmations(self):
        """{meal id: True for a meal, False for not a meal}."""
        return {meal: bool(confirmed) for meal, confirmed in self.db.execute(
            "SELECT meal_id, confirmed FROM meal_confirmations")}

    def confirm_meal(self, meal_id, confirmed):
        """Record whether a meal or possible meal was a meal; None withdraws the answer."""
        with self.db:
            if confirmed is None:
                self.db.execute("DELETE FROM meal_confirmations WHERE meal_id = ?", (meal_id,))
            else:
                self.db.execute("INSERT OR REPLACE INTO meal_confirmations (meal_id, confirmed) VALUES (?, ?)",
                                (meal_id, int(bool(confirmed))))

    def create_pet(self, name, species):
        name = profile_name(name)
        if species not in PET_SPECIES:
            raise ValueError(f"Species must be one of {', '.join(PET_SPECIES)}")
        try:
            with self.db:
                return self.db.execute("INSERT INTO pet_profiles (name, species) VALUES (?, ?)",
                                       (name, species)).lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"A pet named {name} already exists") from None

    def pets(self):
        return [{"id": row[0], "name": row[1], "species": row[2]}
                for row in self.db.execute("SELECT id, name, species FROM pet_profiles ORDER BY name")]

    def record_pet_segments(self, tracker_run, rows):
        """Save closed (track, species, started_at_utc, ended_at_utc, ended_by) pet segments. A segment goes to the
        household's pet of its species when there is exactly one; otherwise it waits to be assigned."""
        if rows:
            with self.db:
                only = {species: ids[0] for species, ids in self._pets_by_species().items() if len(ids) == 1}
                self.db.executemany("""INSERT INTO pet_segments (tracker_run, track_id, species, started_at_utc,
                    ended_at_utc, ended_by, pet_id) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    [(tracker_run, track, species, start, end, ended_by, only.get(species))
                     for track, species, start, end, ended_by in rows])

    def _pets_by_species(self):
        by_species = {}
        for pet, species in self.db.execute("SELECT id, species FROM pet_profiles ORDER BY id"):
            by_species.setdefault(species, []).append(pet)
        return by_species

    def record_pet_intervals(self, tracker_run, rows):
        """Save closed (track, activity, started_at_utc, ended_at_utc) pet activity intervals."""
        if rows:
            with self.db:
                self.db.executemany("""INSERT INTO pet_intervals (tracker_run, track_id, activity, started_at_utc,
                    ended_at_utc) VALUES (?, ?, ?, ?, ?)""", [(tracker_run, *row) for row in rows])

    def assigned_pet_intervals(self, since_utc):
        """(pet, activity, started_at_utc, ended_at_utc) of every activity interval inside a pet's assigned segment
        that ended after since_utc, clipped to the segment, in time order."""
        return self.db.execute("""SELECT s.pet_id, i.activity, MAX(i.started_at_utc, s.started_at_utc),
                MIN(i.ended_at_utc, s.ended_at_utc) AS ended
            FROM pet_segments s JOIN pet_intervals i ON i.tracker_run = s.tracker_run AND i.track_id = s.track_id
                AND i.ended_at_utc > s.started_at_utc AND i.started_at_utc < s.ended_at_utc
            WHERE s.pet_id IS NOT NULL AND s.ended_at_utc > ? ORDER BY 3, i.id""", (since_utc,)).fetchall()

    def assign_pet(self, segment, pet):
        """Give a pet segment to a pet of the same species, or to nobody with None."""
        with self.db:
            row = self.db.execute("SELECT species FROM pet_segments WHERE id = ?", (segment,)).fetchone()
            if row is None:
                raise LookupError("No such pet segment")
            if pet is not None:
                species = self.db.execute("SELECT species FROM pet_profiles WHERE id = ?", (pet,)).fetchone()
                if species is None:
                    raise LookupError("No such pet")
                if species[0] != row[0]:
                    raise ValueError(f"That segment shows a {row[0]}")
            self.db.execute("UPDATE pet_segments SET pet_id = ? WHERE id = ?", (pet, segment))

    def pet_segments(self, since_utc):
        """Pet segments that ended after since_utc, newest first, with each activity's seconds inside the segment."""
        rows = self.db.execute("""SELECT s.id, s.species, s.started_at_utc, s.ended_at_utc, s.ended_by, s.pet_id,
                i.activity, SUM((julianday(MIN(i.ended_at_utc, s.ended_at_utc))
                    - julianday(MAX(i.started_at_utc, s.started_at_utc))) * 86400.0)
            FROM pet_segments s LEFT JOIN pet_intervals i ON i.tracker_run = s.tracker_run
                AND i.track_id = s.track_id AND i.ended_at_utc > s.started_at_utc
                AND i.started_at_utc < s.ended_at_utc
            WHERE s.ended_at_utc > ? GROUP BY s.id, i.activity
            ORDER BY s.started_at_utc DESC, s.id DESC""", (since_utc,))
        segments = {}
        for segment, species, start, end, ended_by, pet, activity, seconds in rows:
            item = segments.setdefault(segment, {"id": segment, "species": species, "started_at_utc": start,
                                                 "ended_at_utc": end, "ended_by": ended_by, "pet": pet,
                                                 "activity_seconds": {}})
            if activity is not None:
                item["activity_seconds"][activity] = round(seconds, 3)
        return list(segments.values())

    def room(self):
        """The camera's room name, "Room" until the household names it."""
        return self._setting("room", "Room")

    def set_room(self, name):
        self._set_setting("room", name)

    def record_review_items(self, tracker_run, room, reason, rows):
        """Save closed (started_at_utc, ended_at_utc, peak share, normalized area) review items for room."""
        if rows:
            with self.db:
                self.db.executemany("""INSERT INTO review_items (tracker_run, room, started_at_utc, ended_at_utc,
                    reason, peak_share, area) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    [(tracker_run, room, start, end, reason, peak, json.dumps(area)) for start, end, peak, area in rows])

    def review_items(self, since_utc):
        """Review items that ended after since_utc, newest first."""
        return [{"id": row[0], "room": row[1], "started_at_utc": row[2], "ended_at_utc": row[3], "reason": row[4],
                 "peak_share": row[5], "area": json.loads(row[6]), "dismissed": bool(row[7])}
                for row in self.db.execute("""SELECT id, room, started_at_utc, ended_at_utc, reason, peak_share, area,
                    dismissed FROM review_items WHERE ended_at_utc > ? ORDER BY started_at_utc DESC, id DESC""",
                                           (since_utc,))]

    def dismiss_review_item(self, item, dismissed=True):
        """Mark a review item as looked at, or bring it back."""
        if not isinstance(dismissed, bool):
            raise ValueError("dismissed must be a boolean")
        with self.db:
            if not self.db.execute("UPDATE review_items SET dismissed = ? WHERE id = ?", (int(dismissed), item)).rowcount:
                raise LookupError("No such review item")

    def bowl(self):
        """Saved normalized [x1, y1, x2, y2] bowl area, or None if not configured."""
        return self._setting("bowl")

    def set_bowl(self, box):
        """Persist or clear the normalized bowl area."""
        self._set_setting("bowl", box)

    def record_feeding_visits(self, tracker_run, rows):
        """Save closed (track, species, started_at_utc, ended_at_utc, at_bowl_seconds) feeding visits."""
        if rows:
            with self.db:
                self.db.executemany("""INSERT INTO feeding_visits (tracker_run, track_id, species, started_at_utc,
                    ended_at_utc, at_bowl_seconds) VALUES (?, ?, ?, ?, ?, ?)""", [(tracker_run, *row) for row in rows])

    def feeding_visits(self, since_utc):
        """Visits started at or after since_utc, newest first. A visit's pet is the one pet that the segments of its
        track overlapping the visit are assigned to, else None."""
        visits = []
        for visit, run, track, species, start, end, seconds in self.db.execute("""SELECT id, tracker_run, track_id,
                species, started_at_utc, ended_at_utc, at_bowl_seconds FROM feeding_visits
                WHERE started_at_utc >= ? ORDER BY started_at_utc DESC, id DESC""", (since_utc,)).fetchall():
            pets = {row[0] for row in self.db.execute("""SELECT pet_id FROM pet_segments WHERE tracker_run = ?
                AND track_id = ? AND started_at_utc < ? AND ended_at_utc > ?""", (run, track, end, start))}
            visits.append({"id": visit, "species": species, "started_at_utc": start, "ended_at_utc": end,
                           "at_bowl_seconds": round(seconds, 3), "pet": pets.pop() if len(pets) == 1 else None})
        return visits

    def tracks_profile(self, tracks, started_at_utc, ended_at_utc):
        """The one profile every segment of these (run, track) pairs overlapping the time is assigned to, else None."""
        profiles = set()
        for run, track in tracks:
            profiles.update(row[0] for row in self.db.execute("""SELECT profile_id FROM track_segments
                WHERE tracker_run = ? AND track_id = ? AND started_at_utc < ?
                AND (ended_at_utc IS NULL OR ended_at_utc > ?)""", (run, track, ended_at_utc, started_at_utc)))
        return profiles.pop() if len(profiles) == 1 else None

    def record_arrival(self, tracker_run, track, segment, arrived_at_utc):
        """Save a confirmed doorway arrival, linked to segment if one is already open."""
        with self.db:
            return self.db.execute("""INSERT INTO arrivals (tracker_run, track_id, segment_id, arrived_at_utc)
                VALUES (?, ?, ?, ?)""", (tracker_run, track, segment, arrived_at_utc)).lastrowid

    def assign_arrival(self, arrival, profile):
        """Assign an arrival (and its linked track segment, if any) to a profile or None."""
        with self.db:
            self._require_profile(profile)
            segment = self._arrival_segment(arrival)
            self.db.execute("""UPDATE arrivals SET profile_id = ?,
                visitor = CASE WHEN ? IS NOT NULL THEN 0 ELSE visitor END WHERE id = ?""",
                            (profile, profile, arrival))
            if segment is not None:
                self.db.execute("UPDATE track_segments SET profile_id = ? WHERE id = ?", (profile, segment))

    def mark_visitor(self, arrival, visitor=True):
        """Mark or unmark an arrival as a household visitor."""
        if not isinstance(visitor, bool):
            raise ValueError("visitor must be a boolean")
        with self.db:
            segment = self._arrival_segment(arrival)
            self.db.execute("""UPDATE arrivals SET visitor = ?,
                profile_id = CASE WHEN ? = 1 THEN NULL ELSE profile_id END WHERE id = ?""",
                            (int(visitor), int(visitor), arrival))
            if visitor and segment is not None:
                self.db.execute("UPDATE track_segments SET profile_id = NULL WHERE id = ?", (segment,))

    def arrivals(self, since_utc):
        """Arrivals confirmed at or after since_utc, newest first."""
        rows = self.db.execute("""SELECT a.id, a.arrived_at_utc, a.segment_id,
                COALESCE(s.profile_id, a.profile_id), a.visitor
            FROM arrivals a LEFT JOIN track_segments s ON s.id = a.segment_id
            WHERE a.arrived_at_utc >= ?1 ORDER BY a.arrived_at_utc DESC, a.id DESC""", (since_utc,))
        return [{"id": row[0], "arrived_at_utc": row[1], "segment": row[2],
                 "profile": row[3], "visitor": bool(row[4])} for row in rows]

    def assignments(self, segments):
        """{segment: profile or None} for the given segment IDs."""
        segments = list(segments)
        query = f"SELECT id, profile_id FROM track_segments WHERE id IN ({','.join('?' * len(segments))})"
        return dict(self.db.execute(query, segments).fetchall()) if segments else {}

    def person_activity(self, start_utc, end_utc):
        """[(profile or None, kind, state, seconds)]: seconds of each posture and TV state inside [start_utc, end_utc)
        and inside a segment, by the segment's profile, kind "posture" or "tv". A crowded track holds no segment, so
        its time counts toward nobody."""
        totals = []
        for kind, table, column in (("posture", "posture_intervals", "posture"), ("tv", "tv_intervals", "state")):
            totals += self.db.execute(f"""SELECT profile_id, ?3, state, SUM((julianday(ended) - julianday(started)) * 86400.0)
                FROM (SELECT s.profile_id, i.{column} AS state,
                        MAX(i.started_at_utc, s.started_at_utc, ?1) AS started,
                        MIN(i.ended_at_utc, COALESCE(s.ended_at_utc, i.ended_at_utc), ?2) AS ended
                    FROM track_segments s JOIN {table} i ON i.tracker_run = s.tracker_run AND i.track_id = s.track_id
                    WHERE i.ended_at_utc > ?1 AND i.started_at_utc < ?2)
                WHERE ended > started GROUP BY profile_id, state ORDER BY profile_id, state""",
                                      (start_utc, end_utc, kind)).fetchall()
        return [(profile, kind, state, seconds) for profile, kind, state, seconds in totals]

    def segments(self, since_utc):
        """Segments started at or after since_utc, newest first, with sitting, unclear, and TV watch seconds."""
        rows = self.db.execute("""WITH
            posture_sums AS (
                SELECT s.id AS segment,
                    COALESCE(SUM(CASE WHEN i.posture = 'sitting' THEN
                        (julianday(MIN(i.ended_at_utc, COALESCE(s.ended_at_utc, i.ended_at_utc)))
                        - julianday(MAX(i.started_at_utc, s.started_at_utc))) * 86400.0 END), 0) AS sitting_seconds,
                    COALESCE(SUM(CASE WHEN i.posture = 'unclear' THEN
                        (julianday(MIN(i.ended_at_utc, COALESCE(s.ended_at_utc, i.ended_at_utc)))
                        - julianday(MAX(i.started_at_utc, s.started_at_utc))) * 86400.0 END), 0) AS unclear_seconds
                FROM track_segments s JOIN posture_intervals i ON i.tracker_run = s.tracker_run
                    AND i.track_id = s.track_id AND i.ended_at_utc > s.started_at_utc
                    AND (s.ended_at_utc IS NULL OR i.started_at_utc < s.ended_at_utc)
                WHERE s.started_at_utc >= ?1 GROUP BY s.id),
            tv_sums AS (
                SELECT s.id AS segment,
                    COALESCE(SUM(CASE WHEN t.state = 'watching' THEN
                        (julianday(MIN(t.ended_at_utc, COALESCE(s.ended_at_utc, t.ended_at_utc)))
                        - julianday(MAX(t.started_at_utc, s.started_at_utc))) * 86400.0 END), 0) AS watch_seconds,
                    COALESCE(SUM(CASE WHEN t.state = 'uncertain' THEN
                        (julianday(MIN(t.ended_at_utc, COALESCE(s.ended_at_utc, t.ended_at_utc)))
                        - julianday(MAX(t.started_at_utc, s.started_at_utc))) * 86400.0 END), 0) AS watch_uncertain_seconds
                FROM track_segments s JOIN tv_intervals t ON t.tracker_run = s.tracker_run
                    AND t.track_id = s.track_id AND t.ended_at_utc > s.started_at_utc
                    AND (s.ended_at_utc IS NULL OR t.started_at_utc < s.ended_at_utc)
                WHERE s.started_at_utc >= ?1 GROUP BY s.id)
            SELECT s.id, s.started_at_utc, s.ended_at_utc, s.ended_by, s.profile_id,
                COALESCE(p.sitting_seconds, 0), COALESCE(p.unclear_seconds, 0),
                COALESCE(tv.watch_seconds, 0), COALESCE(tv.watch_uncertain_seconds, 0)
            FROM track_segments s
            LEFT JOIN posture_sums p ON p.segment = s.id
            LEFT JOIN tv_sums tv ON tv.segment = s.id
            WHERE s.started_at_utc >= ?1
            ORDER BY s.started_at_utc DESC, s.id DESC""", (since_utc,))
        return [{"id": row[0], "started_at_utc": row[1], "ended_at_utc": row[2], "ended_by": row[3],
                 "profile": row[4], "sitting_seconds": round(row[5], 3), "unclear_seconds": round(row[6], 3),
                 "watch_seconds": round(row[7], 3), "watch_uncertain_seconds": round(row[8], 3)}
                for row in rows]
