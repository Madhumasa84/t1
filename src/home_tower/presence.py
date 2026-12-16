"""Room presence decisions shared by live cameras and recorded video."""

import math
import sqlite3
from time import monotonic

PRESENT = "Person present"
VACANT = "No one visible"
UNAVAILABLE = "Camera unavailable"
CHECKING = "Checking room"
DEFAULT_GRACE = 5.0
LIVE_GAP_SECONDS = 3.0
# How often the current state's last_seen_utc is refreshed while frames arrive. After a crash, coverage ends this long
# after the last refresh at most, instead of running on until the next start.
HEARTBEAT_SECONDS = 5.0


def grace_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("vacancy grace must be finite and positive")
    return seconds


class RoomPresence:
    def __init__(self, grace=DEFAULT_GRACE):
        self.grace = grace_seconds(grace)
        self.state = UNAVAILABLE
        self.empty_since = None

    def observe(self, people, now):
        if people:
            self.empty_since = None
            self.state = PRESENT
        else:
            if self.empty_since is None:
                self.empty_since = now
            if now - self.empty_since >= self.grace:
                self.state = VACANT
            elif self.state == UNAVAILABLE:
                self.state = CHECKING
        return self.state

    def disconnect(self):
        self.empty_since = None
        self.state = UNAVAILABLE


class PresenceHistory:
    """One local camera timeline. Persist state transitions even across restarts."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        # Deleted rows (poses, face codes) are overwritten with zeros, not left in free pages of the file, whatever
        # SQLite build is in use (some default this off).
        self.db.execute("PRAGMA secure_delete = ON")
        self.db.execute("""CREATE TABLE IF NOT EXISTS presence_events (
            id INTEGER PRIMARY KEY, observed_at_utc TEXT NOT NULL, state TEXT NOT NULL, last_seen_utc TEXT
        )""")
        # Histories made before the heartbeat have no last_seen_utc: their states run until the next event.
        if "last_seen_utc" not in {row[1] for row in self.db.execute("PRAGMA table_info(presence_events)")}:
            self.db.execute("ALTER TABLE presence_events ADD COLUMN last_seen_utc TEXT")
        self.touched_at = None
        # Closed posture and TV intervals. Track IDs are unique only within one tracker run.
        self.db.execute("""CREATE TABLE IF NOT EXISTS posture_intervals (
            id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL, posture TEXT NOT NULL,
            started_at_utc TEXT NOT NULL, ended_at_utc TEXT NOT NULL, seconds REAL NOT NULL
        )""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS tv_intervals (
            id INTEGER PRIMARY KEY, tracker_run TEXT NOT NULL, track_id INTEGER NOT NULL, state TEXT NOT NULL,
            started_at_utc TEXT NOT NULL, ended_at_utc TEXT NOT NULL, seconds REAL NOT NULL
        )""")

    def _record_timed_intervals(self, table, column, tracker_run, rows):
        if not rows:
            return
        with self.db:
            self.db.executemany(
                f"INSERT INTO {table} (tracker_run, track_id, {column}, started_at_utc, ended_at_utc, seconds)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [(tracker_run, *row) for row in rows],
            )

    def record_intervals(self, tracker_run, rows):
        """Save (track_id, posture, started_at_utc, ended_at_utc, seconds) rows."""
        self._record_timed_intervals("posture_intervals", "posture", tracker_run, rows)

    def record_tv_intervals(self, tracker_run, rows):
        """Save (track_id, state, started_at_utc, ended_at_utc, seconds) rows."""
        self._record_timed_intervals("tv_intervals", "state", tracker_run, rows)

    def record(self, state):
        with self.db:
            self.db.execute("""INSERT INTO presence_events (observed_at_utc, state, last_seen_utc)
                SELECT strftime('%Y-%m-%dT%H:%M:%fZ','now'), ?1, strftime('%Y-%m-%dT%H:%M:%fZ','now')
                WHERE (SELECT state FROM presence_events ORDER BY id DESC LIMIT 1) IS NOT ?1""", (state,))
        self.touched_at = monotonic()

    def touch(self):
        """Mark the current state as still seen now, at most every HEARTBEAT_SECONDS."""
        if self.touched_at is not None and monotonic() - self.touched_at < HEARTBEAT_SECONDS:
            return
        with self.db:
            self.db.execute("""UPDATE presence_events SET last_seen_utc = strftime('%Y-%m-%dT%H:%M:%fZ','now')
                WHERE id = (SELECT MAX(id) FROM presence_events)""")
        self.touched_at = monotonic()

    def events(self, start_utc, end_utc):
        """(observed_at_utc, state, last_seen_utc) of the event in force at start_utc, if any, and every later one
        before end_utc, in order."""
        return self.db.execute("""SELECT observed_at_utc, state, last_seen_utc FROM presence_events
            WHERE id >= COALESCE((SELECT MAX(id) FROM presence_events WHERE observed_at_utc <= ?1), 0)
                AND observed_at_utc < ?2 ORDER BY id""", (start_utc, end_utc)).fetchall()
