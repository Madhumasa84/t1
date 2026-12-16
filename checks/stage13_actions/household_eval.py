"""Stage 13.3, task 3: evaluate action learning in your own home, with the installed camera and real people.

Nothing here runs by itself or invents a result: an operator follows the prompts while household members perform, and
presses Enter when each activity starts and ends. That is the ground truth. The server and its page must be running,
with the camera on, people assigned to their profiles, and action learning turned on.

    .venv/bin/python checks/stage13_actions/household_eval.py new NAME --members Asha,Ravi \\
        --actions "sit down,stand up,wave" [--teach 5] [--trials 3] [--unfamiliar "stretch,tie a shoe"] [--port 8765]
        [--judge-only "lie down on a sofa or bed"] [--history PATH_OF_THE_SERVER'S_HISTORY_FILE]
    .venv/bin/python checks/stage13_actions/household_eval.py run NAME        walk through the plan (resumable)
    .venv/bin/python checks/stage13_actions/household_eval.py score NAME      metrics into NAME/results.json
    .venv/bin/python checks/stage13_actions/household_eval.py compare NAME1 NAME2    session-to-session consistency

The protocol, what each step tests and what counts as passing, is in household_protocol.md. Sessions are kept in
~/home_tower_household_eval/NAME (or --folder), outside the repository and apart from the public benchmark results:
the plan, a log of every step (times, the server's answers, the processing rate and the server's memory), and the
results. They hold profile names and timestamps, never pictures or poses. Nothing is recorded from the camera by
this tool: the poses the server keeps stay in its own history file, under its deletion controls.
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
from pathlib import Path
import subprocess
import sys
import threading
import urllib.error
import urllib.request

FOLDER = Path.home() / "home_tower_household_eval"
TOLERANCE = 1.0  # seconds: an interval matches an activity it overlaps within this (operator key presses lag)
TEMPORARY = "evaluation temporary"  # the only action the deletion test makes and deletes
UNFAMILIAR = ("stretch both arms up", "pick something up from the floor", "turn around on the spot", "tie a shoe")
SAMPLE_SECONDS = 5.0
JUDGE_ONLY = ("lie down on a sofa or bed",)  # recorded and judged, never taught: does enrollment refuse them?
JUDGE_TIMES = 3
FORGET = "delete all"  # what the operator types to let the last step delete every learned action
ACTION_TABLES = ("actions", "action_demonstrations", "action_prototypes", "action_intervals", "action_review",
                 "action_style_profiles")


# ---------------------------------------------------------------------------------------------------- the server
class Server:
    def __init__(self, port):
        self.base = f"http://localhost:{port}"

    def call(self, path, body=None):
        """(status, JSON answer) of a GET (body None) or POST to the server."""
        request = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "Origin": self.base})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")

    def get(self, path):
        status, answer = self.call(path)
        if status != 200:
            raise SystemExit(f"The server answered {status} to {path}: {answer}")
        return answer


def server_pid(port):
    """The camera server serving port, found by its command line, for its memory and CPU; None if not found."""
    try:
        lines = subprocess.run(["pgrep", "-af", "camera_server"], capture_output=True, text=True,
                               check=False).stdout.splitlines()
    except OSError:
        return None
    for line in lines:
        pid, _, command = line.partition(" ")
        words = command.split()
        if "pgrep" in command or not any(word.endswith(("camera_server.py", "home_tower.camera_server"))
                                         for word in words):
            continue
        given = words[words.index("--port") + 1] if "--port" in words[:-1] else "8765"
        if given == str(port):
            return int(pid)
    return None


def cpu_seconds(pid):
    """User plus system CPU seconds the process has used, from /proc; None if it can't be read."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def resident_mb(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError):
        return None
    return None


class Sampler(threading.Thread):
    """Every SAMPLE_SECONDS, the server's processing rate, its memory, the share of one CPU core it used since the
    last sample and the machine's load, appended to the log. The server is found again after a restart."""

    def __init__(self, server, log, port):
        super().__init__(daemon=True)
        self.server, self.log, self.port = server, log, port
        self.stopped = threading.Event()

    def run(self):
        pid, last = None, None
        while not self.stopped.wait(SAMPLE_SECONDS):
            try:
                rate = self.server.call("/actions")[1].get("frame_rate")
            except OSError:
                rate = None
            if pid is None or cpu_seconds(pid) is None:
                pid, last = server_pid(self.port), None
            used = cpu_seconds(pid) if pid else None
            cpu = round(100 * (used - last[0]) / (time_now() - last[1]), 1) if used is not None and last else None
            last = (used, time_now()) if used is not None else None
            self.log.write({"type": "sample", "at": now(), "frame_rate": rate, "pid": pid,
                            "memory_mb": resident_mb(pid) if pid else None, "cpu_percent_of_one_core": cpu,
                            "load_average": round(os.getloadavg()[0], 2)})


# ---------------------------------------------------------------------------------------------------- the session
def time_now():
    return datetime.now(timezone.utc).timestamp()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Log:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def write(self, entry):
        with self.lock, self.path.open("a") as out:
            out.write(json.dumps(entry) + "\n")

    def entries(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []


def plan(members, taught, teach, trials, unfamiliar, judge_only=JUDGE_ONLY):
    """The steps of a session, in order. Each step is a dict with a type; see household_protocol.md."""
    steps = [{"type": "check"}]
    for action in taught:
        for index in range(teach):
            steps.append({"type": "teach", "member": members[index % len(members)], "action": action})
    for round_ in range(trials):
        for member in members:
            for activity in taught:
                steps.append({"type": "trial", "member": member, "activity": activity, "round": round_})
            for activity in unfamiliar:
                steps.append({"type": "trial", "member": member, "activity": activity, "unfamiliar": True,
                              "round": round_})
            steps.append({"type": "trial", "member": member, "activity": "stand or sit still", "still": True,
                          "round": round_})
            steps.append({"type": "trial", "member": member, "activity": taught[round_ % len(taught)],
                          "partial": True, "round": round_})
        if len(members) > 1:
            first, second = members[round_ % 2], members[(round_ + 1) % 2]
            steps.append({"type": "trial", "member": first, "activity": taught[round_ % len(taught)],
                          "crossing": second, "round": round_})
    for activity in judge_only:
        steps.append({"type": "judge only", "member": members[0], "activity": activity})
    steps.append({"type": "trial", "member": None, "activity": taught[0], "visitor": True})
    steps.append({"type": "wrong label", "member": members[0], "action": taught[0],
                  "label": taught[1] if len(taught) > 1 else TEMPORARY})
    steps.append({"type": "unassigned teach"})
    steps.append({"type": "restart"})
    for member in members:
        steps.append({"type": "trial", "member": member, "activity": taught[0], "after_restart": True})
    steps.append({"type": "deletion"})
    steps.append({"type": "low fps", "member": members[0], "action": taught[0]})
    steps.append({"type": "end"})
    steps.append({"type": "forget all"})
    return steps


def ask(prompt):
    return input(f"\n{prompt}\n> ").strip()


def wait_enter(prompt):
    input(f"\n{prompt}  [Enter]")
    return now()


def person_in_view(server, profile):
    """The segment of the assigned person in view (profile None: an unassigned person), after the operator confirms."""
    while True:
        view = server.get("/actions")
        matches = [person for person in view.get("in_view", []) if person["profile"] == profile]
        if len(matches) == 1 and matches[0]["segment"] is not None:
            return matches[0]["segment"]
        who = "an unassigned person" if profile is None else f"profile {profile}"
        ask(f"Can't find exactly one {who} in view ({len(matches)} found). Fix it on the page, then press Enter.")


def record(server, profile, what):
    """Record one demonstration: Record when the operator says, Stop when they say. Returns the server's summary."""
    segment = person_in_view(server, profile)
    wait_enter(f"{what}. Ask them to stand still in view, then press Enter to start recording")
    status, answer = server.call("/actions/record", {"segment": segment})
    if status != 200:
        return {"error": answer.get("error", status)}
    wait_enter("Recording. Press Enter once they have finished and are still again")
    status, summary = server.call("/actions/record/stop", {})
    return summary if status == 200 else {"error": summary.get("error", status)}


def accepted(server, profile, what, tries=3):
    """A recording the server accepts, asking again after a refusal, as the operator would; (summary or None, the
    refusals on the way). A refused recording is discarded."""
    refusals = []
    for attempt in range(tries):
        summary = record(server, profile, what if not attempt else f"{what} (again: the last one was refused)")
        problems = [str(summary["error"])] if "error" in summary else summary["problems"]
        if not problems:
            return summary, refusals
        print("Refused:", " ".join(problems))
        server.call("/actions/teach/discard", {})
        refusals.append(problems)
    return None, refusals


def run(folder, server, log, profiles, history=None):
    steps = json.loads((folder / "plan.json").read_text())
    done = {entry["step"] for entry in log.entries() if "step" in entry}
    sampler = Sampler(server, log, server.base.rsplit(":", 1)[1])
    sampler.start()
    try:
        for index, step in enumerate(steps):
            if index in done:
                continue
            entry = perform(step, server, profiles, history)
            log.write({"step": index, **step, **entry})
    finally:
        sampler.stopped.set()


def perform(step, server, profiles, history=None):
    kind, member = step["type"], step.get("member")
    profile = profiles.get(member)
    if kind == "check":
        view = server.get("/actions")
        if not view["enabled"]:
            raise SystemExit("Turn action learning on in the page first.")
        return {"at": now(), "encoder": view["encoder"], "actions": snapshot(view)}
    if kind == "teach":
        summary = record(server, profile, f"Teach {step['action']}: {member} performs it once")
        if "error" in summary:
            return {"at": now(), "refused": True, "problems": [str(summary["error"])]}
        if summary["problems"]:
            print("Refused:", " ".join(summary["problems"]))
            server.call("/actions/teach/discard", {})
            return {"at": now(), "refused": True, "problems": summary["problems"], "quality": summary.get("quality")}
        print("Quality:", json.dumps(summary.get("quality")), "| looks like:", summary.get("looks_like"))
        if ask("Teach this recording? It is stored only if you answer y. [y/n]").lower() != "y":
            server.call("/actions/teach/discard", {})
            return {"at": now(), "refused": False, "declined": True, "quality": summary.get("quality")}
        status, answer = server.call("/actions/teach", {"name": step["action"]})
        if status == 200 and "warning" in answer:
            print(answer["warning"])
            confirmed = ask("Teach it anyway? [y/n]").lower() == "y"
            status, answer = server.call("/actions/teach", {"name": step["action"], "despite_warning": True}) \
                if confirmed else server.call("/actions/teach/discard", {})
            return {"at": now(), "refused": False, "warned": True, "taught": confirmed and status == 200,
                    "quality": summary.get("quality")}
        return {"at": now(), "refused": False, "taught": status == 200, "answer": answer,
                "quality": summary.get("quality")}
    if kind == "trial":
        who = "a visitor (someone not assigned to any profile)" if step.get("visitor") else member
        extra = f" right after walking past {step['crossing']}, crossing in front of each other" \
            if step.get("crossing") else ""
        activity = f"begin to {step['activity']} but stop halfway and go back" if step.get("partial") \
            else step["activity"]
        start = wait_enter(f"Trial: {who} will {activity}{extra}. Press Enter the moment they start")
        end = wait_enter("Press Enter the moment they finish")
        wait_enter("Ask them to stay still for 3 seconds, then press Enter")
        return {"start": start, "end": end, "profile": profile}
    if kind == "wrong label":
        return wrong_label(step, server, profile)
    if kind == "unassigned teach":
        summary, refusals = accepted(server, None, "Unassigned-person test: someone not assigned to any profile "
                                                   "performs any taught action")
        if summary is None:
            return {"at": now(), "recorded": False, "refusals": refusals}
        status, answer = server.call("/actions/teach", {"name": TEMPORARY})
        refused = status == 400 and "Choose who" in answer.get("error", "")
        server.call("/actions/teach/discard", {})
        return {"at": now(), "recorded": True, "refused_without_approval": refused, "answer": answer,
                "refusals": refusals}
    if kind == "judge only":
        outcomes = []
        for attempt in range(JUDGE_TIMES):
            summary = record(server, profile, f"Enrollment check {attempt + 1} of {JUDGE_TIMES} (judged, never "
                                              f"taught): {member} will {step['activity']}")
            server.call("/actions/teach/discard", {})
            outcomes.append({"problems": summary.get("problems", [str(summary.get("error"))]),
                             "quality": summary.get("quality")})
        return {"at": now(), "recordings": outcomes}
    if kind == "restart":
        before = server.get("/actions")
        restarted = now()
        ask("Restart test: stop the camera server (Ctrl+C in its terminal), start it again the same way, reopen the "
            "page and turn the camera on. Press Enter when people are in view again.")
        after = server.get("/actions")
        stored_before, stored_after = stored(before["intervals"], restarted), stored(after["intervals"], restarted)
        return {"at": now(), "before": snapshot(before), "after": snapshot(after),
                "encoder_before": before["encoder"], "encoder_after": after["encoder"],
                "intervals_before": len(stored_before), "intervals_unchanged": stored_before == stored_after,
                "same": snapshot(before) == snapshot(after) and before["encoder"] == after["encoder"]}
    if kind == "deletion":
        return deletion(server, profiles)
    if kind == "low fps":
        ask("Low frame-rate test: restart the server on one CPU core, with its usual options:\n"
            "  taskset -c 0 .venv/bin/python src/home_tower/camera_server.py ...\n"
            "The page should show about 2-3 frames a second while recording. (systemd-run -p CPUQuota=... is "
            "silently ignored where the CPU controller is not delegated to user services.) Press Enter when ready.")
        outcomes = []
        for attempt in range(5):
            summary = record(server, profile, f"Low-rate recording {attempt + 1} of 5: {member} performs "
                                              f"{step['action']}")
            server.call("/actions/teach/discard", {})  # judged only, never taught
            outcomes.append({"problems": summary.get("problems", [str(summary.get("error"))]),
                             "quality": summary.get("quality")})
        ask("Restart the server normally again, then press Enter.")
        return {"at": now(), "recordings": outcomes}
    if kind == "end":
        view = server.get("/actions")
        return {"at": now(), "intervals": view["intervals"], "actions": snapshot(view)}
    if kind == "forget all":
        return forget_all(server, history)
    raise ValueError(f"Unknown step {kind}")


def stored(intervals, before):
    """What the server had stored of the intervals that ended before a time, to compare across a restart."""
    keys = ("id", "state", "name", "score", "profile", "segment", "started_at_utc", "ended_at_utc", "complete",
            "correction")
    return sorted((tuple(entry.get(key) for key in keys) for entry in intervals
                   if entry["ended_at_utc"] < before), key=lambda row: row[0])


def table_counts(history):
    """Rows in each action table of the server's history file, opened read-only; None without the file."""
    if not history:
        return None
    db = sqlite3.connect(f"{Path(history).resolve().as_uri()}?mode=ro", uri=True)
    try:
        return {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in ACTION_TABLES}
    finally:
        db.close()


def forget_all(server, history):
    """Delete every learned action, only when the operator types FORGET; check the page and the history file."""
    answer = ask(f"Last step: delete ALL learned actions, demonstrations and action intervals from this history file "
                 f"(use a copy of the household's history if its actions should be kept). Type '{FORGET}' to "
                 f"delete, or anything else to skip.")
    if answer != FORGET:
        return {"at": now(), "completed": False, "skipped": True}
    before = table_counts(history)
    status, _ = server.call("/actions/forget", {"confirm": True})
    view = server.get("/actions")
    after = table_counts(history)
    return {"at": now(), "completed": status == 200, "rows_before": before, "rows_after": after,
            "page_empty": not view["actions"] and not view["intervals"],
            "tables_empty": None if after is None else not any(after.values())}


def wrong_label(step, server, profile):
    """Teach a recording of one action under another's name, as someone mistaken would: does the server warn, and
    can the mistake be moved to the right action? The demonstration is deleted at the end either way."""
    summary, refusals = accepted(server, profile, f"Wrong-label test: {step['member']} performs {step['action']}")
    if summary is None:
        return {"at": now(), "recorded": False, "refusals": refusals}
    before = server.get("/actions")
    status, answer = server.call("/actions/teach", {"name": step["label"]})
    warned = status == 200 and "warning" in answer
    if warned:
        status, answer = server.call("/actions/teach", {"name": step["label"], "despite_warning": True})
    if status != 200 or "demonstration" not in answer:
        server.call("/actions/teach/discard", {})
        return {"at": now(), "recorded": True, "warned": warned, "taught": False}
    demonstration = answer["demonstration"]
    right = next(action["id"] for action in before["actions"] if action["name"] == step["action"])
    moved = server.call("/actions/demonstrations/relabel", {"demonstration": demonstration, "action": right})[0] == 200
    held = snapshot(server.get("/actions"))
    relabelled = demonstration in held.get(step["action"], []) and demonstration not in held.get(step["label"], [])
    server.call("/actions/demonstrations/delete", {"demonstration": demonstration})
    if answer["action"] not in {action["id"] for action in before["actions"]}:
        server.call("/actions/delete", {"action": answer["action"]})
    return {"at": now(), "recorded": True, "warned": warned, "relabelled": moved and relabelled,
            "library_restored": snapshot(server.get("/actions")) == snapshot(before)}


def snapshot(view):
    """What the library holds: action names and their demonstration ids."""
    return {action["name"]: sorted(item["id"] for item in action["demonstrations"]) for action in view["actions"]}


def deletion(server, profiles):
    """Teach a temporary action twice, delete one demonstration, then the action; check each is gone."""
    member = next(iter(profiles))
    taught, refusals = [], []
    for attempt in range(2):
        summary, refused = accepted(server, profiles[member], f"Deletion test {attempt + 1} of 2: {member} waves or "
                                                              "does any short movement")
        refusals += refused
        if summary is None:
            continue
        status, answer = server.call("/actions/teach", {"name": TEMPORARY, "despite_warning": True})
        if status == 200 and "demonstration" in answer:
            taught.append(answer)
    if len(taught) < 2:
        return {"at": now(), "completed": False, "refusals": refusals}
    action = taught[0]["action"]
    server.call("/actions/demonstrations/delete", {"demonstration": taught[0]["demonstration"]})
    left = snapshot(server.get("/actions")).get(TEMPORARY, [])
    server.call("/actions/delete", {"action": action})
    view = server.get("/actions")
    return {"at": now(), "completed": True,
            "demonstration_deleted": taught[0]["demonstration"] not in left and taught[1]["demonstration"] in left,
            "action_deleted": TEMPORARY not in snapshot(view),
            "its_intervals_gone": not any(entry["action"] == action for entry in view["intervals"])}


# ---------------------------------------------------------------------------------------------------- scoring
def parse(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def overlaps(interval, start, end, tolerance=TOLERANCE):
    return parse(interval["started_at_utc"]) < end + timedelta(seconds=tolerance) and \
        parse(interval["ended_at_utc"]) > start - timedelta(seconds=tolerance)


def score(entries, intervals=None):
    """Metrics of one session's log. intervals default to the ones the server listed at the end of the session."""
    if intervals is None:
        ends = [entry for entry in entries if entry.get("type") == "end"]
        intervals = ends[-1]["intervals"] if ends else []
    recognized = [entry for entry in intervals if entry["state"] == "recognized"]
    trials = [entry for entry in entries if entry.get("type") == "trial" and "start" in entry]
    taught = sorted({entry["action"] for entry in entries if entry.get("type") == "teach"})
    results = {"actions": {}, "trials": len(trials)}
    matched = set()
    for action in taught:
        own = [trial for trial in trials if trial["activity"] == action and not trial.get("unfamiliar")
               and not trial.get("partial")]
        found = 0
        for trial in own:
            start, end = parse(trial["start"]), parse(trial["end"])
            hits = [entry for entry in recognized if entry["name"] == action and overlaps(entry, start, end)]
            found += bool(hits)
            matched.update(entry["id"] for entry in hits)
        named = [entry for entry in recognized if entry["name"] == action]
        right = [entry for entry in named if any(  # a half-done movement is not the action
            trial["activity"] == action and not trial.get("partial")
            and overlaps(entry, parse(trial["start"]), parse(trial["end"])) for trial in trials)]
        results["actions"][action] = {"trials": len(own), "found": found,
                                      "recall": round(found / len(own), 3) if own else None,
                                      "recognized_intervals": len(named),
                                      "precision": round(len(right) / len(named), 3) if named else None}
    def nearest(trial):  # the best score of any interval read during the trial: recognized at 0.5 and above
        scores = [entry["score"] for entry in intervals if entry["state"] in ("recognized", "unknown")
                  and entry.get("score") is not None and overlaps(entry, parse(trial["start"]), parse(trial["end"]))]
        return max(scores) if scores else None

    unfamiliar = [trial for trial in trials if trial.get("unfamiliar")]
    accepted = [trial for trial in unfamiliar if any(overlaps(entry, parse(trial["start"]), parse(trial["end"]))
                                                     for entry in recognized)]
    results["unknown_false_acceptance"] = round(len(accepted) / len(unfamiliar), 3) if unfamiliar else None
    partial = [trial for trial in trials if trial.get("partial")]
    results["partial_acceptance"] = round(sum(any(
        entry["name"] == trial["activity"] and overlaps(entry, parse(trial["start"]), parse(trial["end"]))
        for entry in recognized) for trial in partial) / len(partial), 3) if partial else None
    own_scores = [nearest(trial) for trial in trials if trial["activity"] in taught and not trial.get("unfamiliar")
                  and not trial.get("still") and not trial.get("partial") and not trial.get("visitor")]
    other_scores = [nearest(trial) for trial in unfamiliar]
    results["unknown_separation"] = separation([x for x in own_scores if x is not None],
                                               [x for x in other_scores if x is not None])
    still = [trial for trial in trials if trial.get("still")]
    results["still_false_acceptance"] = round(sum(any(
        overlaps(entry, parse(trial["start"]), parse(trial["end"]), 0.0) for entry in recognized)
        for trial in still) / len(still), 3) if still else None
    teaching = [entry for entry in entries if entry.get("type") == "teach"]
    results["demonstrations"] = {"recorded": len(teaching), "refused": sum(bool(entry.get("refused"))
                                                                          for entry in teaching),
                                 "declined_by_operator": sum(bool(entry.get("declined")) for entry in teaching),
                                 "taught": sum(bool(entry.get("taught")) for entry in teaching)}
    results["demonstration_refusal_rate"] = round(results["demonstrations"]["refused"] / len(teaching), 3) \
        if teaching else None
    # Attribution: a recognized interval matched to a trial should carry that member's profile (a visitor's: none).
    attribution = {}
    for trial in trials:
        if trial.get("unfamiliar") or trial.get("still") or trial.get("partial"):
            continue
        group = attribution.setdefault("crossing" if trial.get("crossing") else "visitor" if trial.get("visitor")
                                       else "other trials", {"matched": 0, "wrong_person": 0, "not_linked": 0})
        start, end = parse(trial["start"]), parse(trial["end"])
        for entry in recognized:
            if entry["name"] == trial["activity"] and overlaps(entry, start, end):
                group["matched"] += 1
                if entry["profile"] is None and trial.get("profile") is not None:
                    group["not_linked"] += 1
                elif entry["profile"] != trial.get("profile"):
                    group["wrong_person"] += 1
    results["attribution"] = attribution
    special = {}
    for flag in ("crossing", "visitor", "after_restart"):
        cases = [trial for trial in trials if trial.get(flag)]
        special[flag] = {"trials": len(cases), "found": sum(any(
            entry["name"] == trial["activity"] and overlaps(entry, parse(trial["start"]), parse(trial["end"]))
            for entry in recognized) for trial in cases)}
    for kind in ("wrong label", "unassigned teach", "restart", "deletion", "low fps", "judge only", "forget all"):
        cases = [entry for entry in entries if entry.get("type") == kind]
        special[kind] = cases[-1] if cases else None
        if special[kind]:
            special[kind] = {key: value for key, value in special[kind].items()
                             if key not in ("step", "type", "before", "after", "answer")}
    results["tests"] = special
    samples = [entry for entry in entries if entry.get("type") == "sample"]
    rates = sorted(entry["frame_rate"] for entry in samples if entry.get("frame_rate") is not None)
    memory = [entry["memory_mb"] for entry in samples if entry.get("memory_mb") is not None]
    cpu = sorted(entry["cpu_percent_of_one_core"] for entry in samples
                 if entry.get("cpu_percent_of_one_core") is not None)
    results["frame_rate"] = {"median": rates[len(rates) // 2], "lowest": rates[0]} if rates else None
    results["memory_mb"] = {"median": sorted(memory)[len(memory) // 2], "highest": max(memory)} if memory else None
    results["cpu_percent_of_one_core"] = {"median": cpu[len(cpu) // 2], "highest": cpu[-1]} if cpu else None
    judged = [item for entry in entries if entry.get("type") == "judge only" for item in entry.get("recordings", [])]
    results["judge_only_refused"] = f"{sum(bool(item['problems']) for item in judged)}/{len(judged)}" if judged \
        else None
    results["passes"] = {
        "crossing": bool(attribution.get("crossing", {}).get("matched"))
        and attribution["crossing"]["wrong_person"] == 0,
        "unassigned person": bool(special["unassigned teach"] and special["unassigned teach"].get(
            "refused_without_approval")) and attribution.get("visitor", {}).get("wrong_person", 0) == 0,
        "wrong label": bool(special["wrong label"] and special["wrong label"].get("warned")
                            and special["wrong label"].get("relabelled")
                            and special["wrong label"].get("library_restored")),
        "restart": bool(special["restart"] and special["restart"].get("same")
                        and special["restart"].get("intervals_unchanged")),
        "deletion": bool(special["deletion"] and special["deletion"].get("completed")
                         and special["deletion"].get("demonstration_deleted")
                         and special["deletion"].get("action_deleted")
                         and special["deletion"].get("its_intervals_gone")),
        "low fps": low_fps_passes(special["low fps"]),
        "delete all": bool(special["forget all"] and special["forget all"].get("completed")
                           and special["forget all"].get("page_empty")
                           and special["forget all"].get("tables_empty") is not False)}
    return results


def separation(own, other):
    """How well the nearest-match scores of taught actions' trials stand above unfamiliar movements' (the area under
    the curve: 1 is perfect, 0.5 chance), with how many unfamiliar movements came within 0.05 of acceptance."""
    if not own or not other:
        return None
    pairs = sum((a > b) + .5 * (a == b) for a in own for b in other)
    return {"auroc": round(pairs / (len(own) * len(other)), 3), "taught_trials": len(own),
            "unfamiliar_trials": len(other), "unfamiliar_near_acceptance": sum(.45 <= b < .5 for b in other)}


def low_fps_passes(entry):
    """At 2-3 fps, a recording should be refused only for a reason other than the frame count, or not at all. A
    recording refused before its quality was measured (a lost track) says nothing about the rate and is left out, but
    at least one must have been measured below 4 fps."""
    if not entry:
        return False
    measured = [item for item in entry.get("recordings", []) if (item.get("quality") or {}).get("frame_rate")]
    for item in measured:
        quality = item["quality"]
        if quality["frame_rate"] >= 4:
            return False  # the rate was not low enough to test anything
        if any("frames; at least" in problem and quality.get("poses", 0) >= 4 for problem in item["problems"]):
            return False
    return bool(measured)


def compare(first, second):
    """Per-action recall and precision of two sessions, and how far apart they are."""
    out = {}
    for action in sorted(set(first["actions"]) | set(second["actions"])):
        a, b = first["actions"].get(action, {}), second["actions"].get(action, {})
        out[action] = {"recall": [a.get("recall"), b.get("recall")], "precision": [a.get("precision"),
                                                                                  b.get("precision")]}
    for key in ("unknown_false_acceptance", "partial_acceptance", "still_false_acceptance",
                "demonstration_refusal_rate", "judge_only_refused"):
        out[key] = [first.get(key), second.get(key)]
    out["unknown_auroc"] = [(results.get("unknown_separation") or {}).get("auroc") for results in (first, second)]
    out["sessions"] = [first.get("session"), second.get("session")]
    return out


# ---------------------------------------------------------------------------------------------------- commands
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("new", "run", "score", "compare"))
    parser.add_argument("names", nargs="+")
    parser.add_argument("--members")
    parser.add_argument("--actions")
    parser.add_argument("--unfamiliar", default=",".join(UNFAMILIAR))
    parser.add_argument("--teach", type=int, default=5)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--judge-only", default=",".join(JUDGE_ONLY))
    parser.add_argument("--history", type=Path, help="the server's history file, to check the delete-all step")
    args = parser.parse_args()
    folders = [args.folder / name for name in args.names]
    if args.command == "compare":
        first, second = (json.loads((folder / "results.json").read_text()) for folder in folders[:2])
        print(json.dumps(compare(first, second), indent=1))
        return
    folder = folders[0]
    if args.command == "new":
        if folder.exists():
            raise SystemExit(f"{folder} exists already")
        members = [name.strip() for name in (args.members or "").split(",") if name.strip()]
        taught = [name.strip() for name in (args.actions or "").split(",") if name.strip()]
        if not members or len(taught) < 1:
            raise SystemExit("Give --members and --actions")
        server = Server(args.port)
        known = {profile["name"]: profile["id"] for profile in server.get("/household")["profiles"]}
        missing = [member for member in members if member not in known]
        if missing:
            raise SystemExit(f"Add these profiles on the page first: {', '.join(missing)}")
        folder.mkdir(parents=True)
        os.chmod(folder, 0o700)
        unfamiliar = [name.strip() for name in args.unfamiliar.split(",") if name.strip()]
        judge_only = [name.strip() for name in args.judge_only.split(",") if name.strip()]
        (folder / "plan.json").write_text(json.dumps(plan(members, taught, args.teach, args.trials, unfamiliar,
                                                          judge_only), indent=1) + "\n")
        (folder / "session.json").write_text(json.dumps({
            "name": folder.name, "date": datetime.now().date().isoformat(), "created": now(),
            "members": {m: known[m] for m in members}, "port": args.port,
            "history": str(args.history.resolve()) if args.history else None}, indent=1) + "\n")
        print(f"Plan written to {folder / 'plan.json'}: {len(json.loads((folder / 'plan.json').read_text()))} steps")
        return
    session = json.loads((folder / "session.json").read_text())
    log = Log(folder / "log.jsonl")
    if args.command == "run":
        run(folder, Server(session["port"]), log, session["members"], session.get("history"))
        print("Session complete. Score it with: household_eval.py score", folder.name)
        return
    results = {"session": {key: session.get(key) for key in ("name", "date", "created")}, **score(log.entries())}
    (folder / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
