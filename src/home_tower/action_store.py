"""Learned actions in the history file: definitions, demonstrations, prototypes, recognized intervals, review
candidates and per-profile style, created by numbered migrations.

Only derived data is stored: a demonstration or review candidate keeps its pose sequence (joints as fractions of the
frame, float16; never pixels of the picture), which is personal information and is deleted on request or, for review
candidates and intervals, after the retention period. A profile's movement characteristics are computed when asked,
from the intervals and demonstrations whose segment is assigned to that profile now, so a corrected assignment moves
them and an unassigned segment counts toward nobody.
"""

import json
import math
from pathlib import Path
import sqlite3
import unicodedata

import numpy as np

if __package__:
    from . import actions, motion
else:
    import actions
    import motion

COMPONENT = "actions"
# Whose a demonstration is: its segment's profile as assigned now, so a corrected assignment moves it; a demonstration
# without a segment (an evaluation) keeps the profile it was stored with.
DEMONSTRATION_PROFILE = "CASE WHEN d.segment_id IS NOT NULL THEN s.profile_id ELSE d.profile_id END"
MAX_NAME_LENGTH = 40
MAX_REVIEW = 50
DEFAULT_RETENTION_DAYS = 30
MAX_RETENTION_DAYS = 365
MIN_STYLE_PERFORMANCES = 3
NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
# Each migration runs once, in order, in one transaction, and is recorded in schema_migrations.
MIGRATIONS = (
    (1, (
        """CREATE TABLE action_models (
            id INTEGER PRIMARY KEY, encoder TEXT NOT NULL, version TEXT NOT NULL, details TEXT NOT NULL,
            registered_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            UNIQUE (encoder, version))""",
        """CREATE TABLE actions (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            created_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))""",
        """CREATE TABLE action_demonstrations (
            id INTEGER PRIMARY KEY, action_id INTEGER NOT NULL REFERENCES actions (id),
            profile_id INTEGER REFERENCES profiles (id), segment_id INTEGER REFERENCES track_segments (id),
            source TEXT NOT NULL CHECK (source IN ('live', 'review', 'replay', 'evaluation')),
            approved_unassigned INTEGER NOT NULL DEFAULT 0 CHECK (approved_unassigned IN (0, 1)),
            recorded_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            duration_seconds REAL NOT NULL, quality REAL NOT NULL, frame_width INTEGER NOT NULL,
            frame_height INTEGER NOT NULL, sequence_format TEXT NOT NULL, sequence BLOB NOT NULL, style TEXT)""",
        """CREATE TABLE action_prototypes (
            id INTEGER PRIMARY KEY, demonstration_id INTEGER NOT NULL REFERENCES action_demonstrations (id),
            model_id INTEGER NOT NULL REFERENCES action_models (id), embedding BLOB, energy REAL NOT NULL,
            UNIQUE (demonstration_id, model_id))""",
        """CREATE TABLE action_intervals (
            id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL,
            segment_id INTEGER REFERENCES track_segments (id),
            state TEXT NOT NULL CHECK (state IN ('recognized', 'unknown')), action_id INTEGER REFERENCES actions (id),
            model_id INTEGER REFERENCES action_models (id), started_at_utc TEXT NOT NULL, ended_at_utc TEXT NOT NULL,
            score REAL NOT NULL, complete INTEGER NOT NULL CHECK (complete IN (0, 1)), style TEXT, context TEXT,
            correction TEXT CHECK (correction IN ('confirmed', 'rejected', 'relabelled')),
            corrected_action_id INTEGER REFERENCES actions (id),
            UNIQUE (tracker_run, track_id, state, started_at_utc))""",
        """CREATE TABLE action_review (
            id INTEGER PRIMARY KEY, interval_id INTEGER NOT NULL UNIQUE REFERENCES action_intervals (id),
            frame_width INTEGER NOT NULL, frame_height INTEGER NOT NULL, sequence_format TEXT NOT NULL,
            sequence BLOB NOT NULL)""",
        """CREATE TABLE action_style_profiles (
            profile_id INTEGER PRIMARY KEY REFERENCES profiles (id),
            enabled_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))""",
        "CREATE INDEX action_intervals_end ON action_intervals (ended_at_utc)",
    )),
)
# How a profile's median compares with everyone's, for the page: field, unit, words when higher, when lower, and the
# smallest difference worth saying.
COMPARISONS = (("mean_speed", "torso lengths/s", "moves faster", "moves more slowly", .15),
               ("duration_seconds", "s", "takes longer", "is quicker", .15),
               ("forward_lean_degrees", "°", "leans forward more", "stays more upright", 5.0),
               ("vertical_amplitude", "torso lengths", "moves through a larger range", "moves through a smaller range",
                .15),
               ("smoothness", "", "moves more smoothly", "moves less smoothly", .5))


def migrate(db):
    """Apply every migration of this component not yet recorded. Nothing existing is altered or dropped."""
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
            component TEXT NOT NULL, version INTEGER NOT NULL,
            applied_at_utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
            PRIMARY KEY (component, version))""")
    applied = {row[0] for row in db.execute("SELECT version FROM schema_migrations WHERE component = ?",
                                            (COMPONENT,))}
    for version, statements in MIGRATIONS:
        if version in applied:
            continue
        if db.in_transaction:
            db.commit()
        db.execute("BEGIN")
        try:
            for statement in statements:
                db.execute(statement)
            db.execute("INSERT INTO schema_migrations (component, version) VALUES (?, ?)", (COMPONENT, version))
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")


def action_name(value):
    """Collapse whitespace. Any script is allowed, control characters are not."""
    if not isinstance(value, str):
        raise ValueError("Action name must be text")
    name = " ".join(value.split())
    if not 0 < len(name) <= MAX_NAME_LENGTH or any(unicodedata.category(c) == "Cc" for c in name):
        raise ValueError(f"Action name must be 1-{MAX_NAME_LENGTH} characters with no control characters")
    return name


def _style(text):
    return json.loads(text) if text else None


def stored_demonstrations(db):
    """({action: name}, [(demonstration, action, Window)], incompatible): every stored demonstration this version can
    read, and how many it can't. Only reads, so a replay can use a history file opened read-only."""
    names = dict(db.execute("SELECT id, name FROM actions"))
    found, incompatible = [], 0
    for demonstration, action, width, height, form, sequence in db.execute(
            """SELECT id, action_id, frame_width, frame_height, sequence_format, sequence
            FROM action_demonstrations ORDER BY id"""):
        if form != motion.SEQUENCE_FORMAT:
            incompatible += 1
            continue
        found.append((demonstration, action, motion.unpack_window(sequence, (width, height))))
    return names, found, incompatible


def read_only_library(path, encoder):
    """The library of a history file, opened read-only: nothing is written, prototypes are encoded in memory."""
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'action_demonstrations'").fetchone():
            return actions.ActionLibrary(encoder, {}, []), 0
        names, demonstrations, incompatible = stored_demonstrations(db)
    finally:
        db.close()
    return actions.build_library(encoder, names, [(action, window, demonstration)
                                                  for demonstration, action, window in demonstrations]), incompatible


class ActionStore:
    """Action tables beside a Household's, in the same SQLite connection (one thread, as the server runs)."""

    def __init__(self, household):
        self.household = household
        self.db = household.db
        migrate(self.db)
        self.incompatible = 0  # demonstrations whose stored sequence this version can't read

    # Settings -------------------------------------------------------------------------------------------------
    def enabled(self):
        return bool(self.household._setting("actions_enabled", False))

    def set_enabled(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        self.household._set_setting("actions_enabled", enabled or None)

    def retention_days(self):
        return self.household._setting("action_retention_days", DEFAULT_RETENTION_DAYS)

    def set_retention_days(self, days):
        if type(days) is not int or not 1 <= days <= MAX_RETENTION_DAYS:
            raise ValueError(f"Retention must be 1-{MAX_RETENTION_DAYS} days")
        self.household._set_setting("action_retention_days", days)

    # Models ---------------------------------------------------------------------------------------------------
    def model_id(self, encoder):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO action_models (encoder, version, details) VALUES (?, ?, ?)",
                            (encoder.name, encoder.version, json.dumps(encoder.details())))
        return self.db.execute("SELECT id FROM action_models WHERE encoder = ? AND version = ?",
                               (encoder.name, encoder.version)).fetchone()[0]

    def models(self):
        return [{"id": row[0], "encoder": row[1], "version": row[2], "registered_at_utc": row[3]}
                for row in self.db.execute(
                    "SELECT id, encoder, version, registered_at_utc FROM action_models ORDER BY id")]

    # Actions --------------------------------------------------------------------------------------------------
    def create_action(self, name):
        name = action_name(name)
        try:
            with self.db:
                return self.db.execute("INSERT INTO actions (name) VALUES (?)", (name,)).lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"An action named {name} already exists") from None

    def action_named(self, name, create=False):
        """The ID of the action with this name (any case), created if asked; None if absent."""
        name = action_name(name)
        row = self.db.execute("SELECT id FROM actions WHERE name = ?", (name,)).fetchone()
        if row is not None:
            return row[0]
        return self.create_action(name) if create else None

    def _require_action(self, action):
        if not self.db.execute("SELECT 1 FROM actions WHERE id = ?", (action,)).fetchone():
            raise LookupError("No such action")

    def rename_action(self, action, name):
        name = action_name(name)
        try:
            with self.db:
                if not self.db.execute("UPDATE actions SET name = ? WHERE id = ?", (name, action)).rowcount:
                    raise LookupError("No such action")
        except sqlite3.IntegrityError:
            raise ValueError(f"An action named {name} already exists") from None

    def delete_action(self, action):
        """Delete an action with its demonstrations, prototypes and recognized intervals."""
        with self.db:
            self._require_action(action)
            self.db.execute("""DELETE FROM action_prototypes WHERE demonstration_id IN (
                SELECT id FROM action_demonstrations WHERE action_id = ?)""", (action,))
            self.db.execute("DELETE FROM action_demonstrations WHERE action_id = ?", (action,))
            self.db.execute("DELETE FROM action_intervals WHERE action_id = ? AND state = 'recognized'", (action,))
            self.db.execute("""UPDATE action_intervals SET corrected_action_id = NULL, correction = NULL
                WHERE corrected_action_id = ?""", (action,))
            self.db.execute("DELETE FROM actions WHERE id = ?", (action,))

    def actions(self):
        rows = self.db.execute("""SELECT a.id, a.name, a.created_at_utc, COUNT(d.id) FROM actions a
            LEFT JOIN action_demonstrations d ON d.action_id = a.id GROUP BY a.id ORDER BY a.name""").fetchall()
        demonstrations = {}
        for row in self.db.execute(f"""SELECT d.id, d.action_id, {DEMONSTRATION_PROFILE}, d.source, d.recorded_at_utc,
                d.duration_seconds, d.quality, d.approved_unassigned FROM action_demonstrations d
                LEFT JOIN track_segments s ON s.id = d.segment_id ORDER BY d.recorded_at_utc DESC, d.id DESC"""):
            demonstrations.setdefault(row[1], []).append(
                {"id": row[0], "profile": row[2], "source": row[3], "recorded_at_utc": row[4],
                 "duration_seconds": round(row[5], 2), "quality": round(row[6], 2), "unassigned": bool(row[7])})
        return [{"id": action, "name": name, "created_at_utc": created, "demonstration_count": count,
                 "demonstrations": demonstrations.get(action, [])} for action, name, created, count in rows]

    # Demonstrations -------------------------------------------------------------------------------------------
    def add_demonstration(self, action, window, profile, segment, source, approved=False, quality=None):
        """Store a confirmed demonstration. A demonstration by nobody known (profile None) needs approved=True: it
        then teaches the action for everyone and never describes anyone's style."""
        if profile is None and not approved:
            raise ValueError("This person is not assigned: approve using the recording for everyone's action, "
                             "not linked to a person, or assign them first")
        if quality is None:
            quality = motion.quality(window).readable_share
        steps = motion.read_steps(window)
        style = motion.style_statistics(steps, window.duration) if steps is not None else None
        with self.db:
            self._require_action(action)
            self.household._require_profile(profile)
            return self.db.execute("""INSERT INTO action_demonstrations (action_id, profile_id, segment_id, source,
                approved_unassigned, duration_seconds, quality, frame_width, frame_height, sequence_format, sequence,
                style) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (action, profile, segment, source, int(profile is None), window.duration, float(quality),
                 int(window.frame_size[0]), int(window.frame_size[1]), motion.SEQUENCE_FORMAT,
                 motion.pack_window(window), json.dumps(style) if style else None)).lastrowid

    def delete_demonstration(self, demonstration):
        with self.db:
            if not self.db.execute("DELETE FROM action_demonstrations WHERE id = ?", (demonstration,)).rowcount:
                raise LookupError("No such demonstration")
            self.db.execute("DELETE FROM action_prototypes WHERE demonstration_id = ?", (demonstration,))

    def relabel_demonstration(self, demonstration, action):
        with self.db:
            self._require_action(action)
            if not self.db.execute("UPDATE action_demonstrations SET action_id = ? WHERE id = ?",
                                   (action, demonstration)).rowcount:
                raise LookupError("No such demonstration")

    def library(self, encoder):
        """The library of every action for encoder. Demonstrations with no prototype for this encoder's version are
        encoded now, from their stored sequences, and their prototypes saved."""
        model = self.model_id(encoder)
        stored = {demonstration: (embedding, energy) for demonstration, embedding, energy in self.db.execute(
            "SELECT demonstration_id, embedding, energy FROM action_prototypes WHERE model_id = ?", (model,))}
        names, demonstrations, self.incompatible = stored_demonstrations(self.db)
        examples, new = [], []
        for demonstration, action, window in demonstrations:
            if demonstration in stored:
                data, energy = stored[demonstration]
                embedding = motion.unpack_array(data) if data is not None else None
                example = actions.Example(action, embedding, window.duration, demonstration, energy)
            else:
                example = actions.example(encoder, action, window, demonstration)
                new.append((demonstration, model, None if example.embedding is None
                            else motion.pack_array(example.embedding), example.energy))
            examples.append(example)
        if new:
            with self.db:
                self.db.executemany("""INSERT OR REPLACE INTO action_prototypes (demonstration_id, model_id, embedding,
                    energy) VALUES (?, ?, ?, ?)""", new)
        return actions.ActionLibrary(encoder, names, examples)

    # Intervals and review -------------------------------------------------------------------------------------
    def record_intervals(self, tracker_run, model, rows):
        """Save closed intervals as (track, segment row, Interval, started_at_utc, ended_at_utc). Unknown movement
        with a pose sequence also becomes a review candidate; the oldest beyond MAX_REVIEW are deleted."""
        with self.db:
            for track, segment, interval, start, end in rows:
                cursor = self.db.execute("""INSERT OR IGNORE INTO action_intervals (tracker_run, track_id, segment_id,
                    state, action_id, model_id, started_at_utc, ended_at_utc, score, complete, style, context)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (tracker_run, track, segment, interval.state, interval.action, model, start, end, interval.score,
                     int(interval.complete), json.dumps(interval.style) if interval.style else None,
                     json.dumps(list(interval.context)) if interval.context else None))
                if cursor.rowcount and interval.window is not None:
                    window = interval.window
                    self.db.execute("""INSERT INTO action_review (interval_id, frame_width, frame_height,
                        sequence_format, sequence) VALUES (?, ?, ?, ?, ?)""",
                        (cursor.lastrowid, int(window.frame_size[0]), int(window.frame_size[1]),
                         motion.SEQUENCE_FORMAT, motion.pack_window(window)))
            self.db.execute("""DELETE FROM action_review WHERE id NOT IN (
                SELECT id FROM action_review ORDER BY id DESC LIMIT ?)""", (MAX_REVIEW,))

    def intervals(self, since_utc):
        """Intervals that ended after since_utc, newest first, with the profile their segment is assigned to now."""
        rows = self.db.execute("""SELECT i.id, i.state, i.action_id, a.name, i.started_at_utc, i.ended_at_utc,
                i.score, i.complete, s.profile_id, i.segment_id, i.correction, i.corrected_action_id, c.name,
                r.id IS NOT NULL, i.context
            FROM action_intervals i LEFT JOIN actions a ON a.id = i.action_id
            LEFT JOIN actions c ON c.id = i.corrected_action_id
            LEFT JOIN track_segments s ON s.id = i.segment_id
            LEFT JOIN action_review r ON r.interval_id = i.id
            WHERE i.ended_at_utc > ? ORDER BY i.started_at_utc DESC, i.id DESC""", (since_utc,))
        found = []
        for row in rows:
            start, end = row[4], row[5]
            found.append({"id": row[0], "state": row[1], "action": row[2], "name": row[3], "started_at_utc": start,
                          "ended_at_utc": end, "score": row[6], "complete": bool(row[7]), "profile": row[8],
                          "segment": row[9], "correction": row[10], "corrected_action": row[11],
                          "corrected_name": row[12], "reviewable": bool(row[13]),
                          "context": json.loads(row[14]) if row[14] else []})
        return found

    def correct_interval(self, interval, action=None, rejected=False):
        """Confirm a recognized interval (action None, rejected False), reject it, or give it another action."""
        if not isinstance(rejected, bool):
            raise ValueError("rejected must be a boolean")
        with self.db:
            row = self.db.execute("SELECT action_id FROM action_intervals WHERE id = ?", (interval,)).fetchone()
            if row is None:
                raise LookupError("No such interval")
            if action is not None:
                self._require_action(action)
            correction = "rejected" if rejected else ("relabelled" if action not in (None, row[0]) else "confirmed")
            self.db.execute("UPDATE action_intervals SET correction = ?, corrected_action_id = ? WHERE id = ?",
                            (correction, action if correction == "relabelled" else None, interval))

    def review_window(self, interval):
        row = self.db.execute("""SELECT r.frame_width, r.frame_height, r.sequence_format, r.sequence, s.profile_id,
            i.segment_id FROM action_review r JOIN action_intervals i ON i.id = r.interval_id
            LEFT JOIN track_segments s ON s.id = i.segment_id WHERE r.interval_id = ?""", (interval,)).fetchone()
        if row is None:
            raise LookupError("No such movement to review")
        if row[2] != motion.SEQUENCE_FORMAT:
            raise ValueError("This movement was recorded by another version and can't be used")
        return motion.unpack_window(row[3], (row[0], row[1])), row[4], row[5]

    def teach_from_review(self, interval, action, approved=False):
        """Turn reviewed unfamiliar movement into a demonstration of action; the candidate's sequence moves with it."""
        window, profile, segment = self.review_window(interval)
        demonstration = self.add_demonstration(action, window, profile, segment, "review", approved)
        with self.db:
            self.db.execute("DELETE FROM action_review WHERE interval_id = ?", (interval,))
            self.db.execute("""UPDATE action_intervals SET correction = 'relabelled', corrected_action_id = ?
                WHERE id = ?""", (action, interval))
        return demonstration

    def dismiss_review(self, interval):
        """Drop a review candidate's pose sequence; the interval stays as a record of when it happened."""
        with self.db:
            if not self.db.execute("DELETE FROM action_review WHERE interval_id = ?", (interval,)).rowcount:
                raise LookupError("No such movement to review")

    # Style ----------------------------------------------------------------------------------------------------
    def style_profiles(self):
        return {row[0] for row in self.db.execute("SELECT profile_id FROM action_style_profiles")}

    def set_style_profile(self, profile, enabled):
        """Turn a profile's movement characteristics on, or off: off deletes every style reading attributed to it."""
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        with self.db:
            self.household._require_profile(profile)
            if profile is None:
                raise ValueError("Choose a profile")
            if enabled:
                self.db.execute("INSERT OR IGNORE INTO action_style_profiles (profile_id) VALUES (?)", (profile,))
                return
            self.db.execute("DELETE FROM action_style_profiles WHERE profile_id = ?", (profile,))
            self.db.execute("""UPDATE action_intervals SET style = NULL WHERE segment_id IN (
                SELECT id FROM track_segments WHERE profile_id = ?)""", (profile,))
            self.db.execute("""UPDATE action_demonstrations SET style = NULL WHERE profile_id = ?1 OR segment_id IN (
                SELECT id FROM track_segments WHERE profile_id = ?1)""", (profile,))

    def _performances(self):
        """(profile or None, action, style) of every recognized, uncorrected-away interval and every demonstration."""
        rows = self.db.execute("""SELECT s.profile_id, COALESCE(i.corrected_action_id, i.action_id), i.style
            FROM action_intervals i LEFT JOIN track_segments s ON s.id = i.segment_id
            WHERE i.state = 'recognized' AND i.complete = 1 AND i.style IS NOT NULL
                AND COALESCE(i.correction, '') != 'rejected'
            UNION ALL SELECT {DEMONSTRATION_PROFILE}, d.action_id, d.style FROM action_demonstrations d
                LEFT JOIN track_segments s ON s.id = d.segment_id WHERE d.style IS NOT NULL""".format(
            DEMONSTRATION_PROFILE=DEMONSTRATION_PROFILE))
        return [(profile, action, _style(style)) for profile, action, style in rows]

    def styles(self):
        """{profile: [{action, name, performances, median, others, comparisons}]} for profiles with style turned on:
        how the profile's median performance of each action compares with everyone else's (unassigned included)."""
        enabled = self.style_profiles()
        if not enabled:
            return {}
        names = dict(self.db.execute("SELECT id, name FROM actions"))
        performances = [(profile, action, style) for profile, action, style in self._performances() if action in names]
        result = {}
        for profile in sorted(enabled):
            mine, others = {}, {}
            for owner, action, style in performances:
                (mine if owner == profile else others).setdefault(action, []).append(style)
            rows = []
            for action, styles in sorted(mine.items(), key=lambda item: names[item[0]]):
                own, rest = _medians(styles), others.get(action, [])
                comparable = len(styles) >= MIN_STYLE_PERFORMANCES and len(rest) >= MIN_STYLE_PERFORMANCES
                rows.append({"action": action, "name": names[action], "performances": len(styles), "median": own,
                             "others": len(rest), "comparisons": _compare(own, _medians(rest)) if comparable else []})
            result[profile] = rows
        return result

    # Retention ------------------------------------------------------------------------------------------------
    def purge(self, before_utc):
        """Delete intervals and review candidates that ended before before_utc."""
        with self.db:
            self.db.execute("""DELETE FROM action_review WHERE interval_id IN (
                SELECT id FROM action_intervals WHERE ended_at_utc < ?)""", (before_utc,))
            return self.db.execute("DELETE FROM action_intervals WHERE ended_at_utc < ?", (before_utc,)).rowcount

    def forget_all(self):
        """Delete every action, demonstration, prototype, interval, review candidate and style setting."""
        with self.db:
            for table in ("action_review", "action_intervals", "action_prototypes", "action_demonstrations",
                          "actions", "action_style_profiles"):
                self.db.execute(f"DELETE FROM {table}")


def _medians(styles):
    values = {}
    for key in motion.STYLE_FIELDS:
        numbers = [style[key] for style in styles if style.get(key) is not None]
        values[key] = round(float(np.median(numbers)), 3) if numbers else None
    return values


def _compare(own, everyone):
    found = []
    for key, unit, higher, lower, smallest in COMPARISONS:
        mine, usual = own.get(key), everyone.get(key)
        if mine is None or usual is None:
            continue
        difference = mine - usual
        relative = key in ("mean_speed", "duration_seconds", "vertical_amplitude")
        big = abs(difference) >= (smallest * abs(usual) if relative else smallest)
        if big and math.isfinite(difference):
            found.append({"field": key, "words": higher if difference > 0 else lower, "value": mine, "usual": usual,
                          "unit": unit})
    return found
