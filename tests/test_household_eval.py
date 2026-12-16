"""The household evaluation's scoring, on a made-up session log: it measures, it never produces household results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks" / "stage13_actions"))
import household_eval  # noqa: E402

T0 = "2026-12-16T10:00:"


def at(second):
    return f"{T0}{second:06.3f}Z"


def interval(id_, name, start, end, profile, state="recognized", score=None):
    return {"id": id_, "state": state, "name": name, "action": 1, "started_at_utc": at(start),
            "ended_at_utc": at(end), "profile": profile, "score": score}


def test_scoring_counts_recall_false_acceptance_refusals_and_attribution():
    entries = [
        {"type": "teach", "action": "sit down", "refused": False, "taught": True},
        {"type": "teach", "action": "sit down", "refused": True, "problems": ["The body was not seen"]},
        {"type": "trial", "member": "Asha", "activity": "sit down", "start": at(1), "end": at(3), "profile": 1},
        {"type": "trial", "member": "Ravi", "activity": "sit down", "start": at(10), "end": at(12), "profile": 2},
        {"type": "trial", "member": "Asha", "activity": "tie a shoe", "unfamiliar": True, "start": at(20),
         "end": at(24), "profile": 1},
        {"type": "trial", "member": "Asha", "activity": "stand or sit still", "still": True, "start": at(30),
         "end": at(35), "profile": 1},
        {"type": "trial", "member": "Asha", "activity": "sit down", "crossing": "Ravi", "start": at(40),
         "end": at(42), "profile": 1},
        {"type": "unassigned teach", "refused_without_approval": True},
        {"type": "restart", "same": True, "intervals_unchanged": True},
        {"type": "deletion", "completed": True, "demonstration_deleted": True, "action_deleted": True,
         "its_intervals_gone": True},
        {"type": "low fps", "recordings": [{"problems": [], "quality": {"frame_rate": 2.4, "poses": 6}}]},
        {"type": "sample", "frame_rate": 3.0, "memory_mb": 900.0},
        {"type": "sample", "frame_rate": 5.0, "memory_mb": 950.0},
    ]
    intervals = [interval(1, "sit down", 1.2, 3.1, 1),  # found, right person
                 interval(2, "sit down", 21.0, 22.0, 1),  # an unfamiliar movement accepted
                 interval(3, "sit down", 40.5, 42.0, 2),  # found after crossing, but attributed to Ravi
                 interval(4, None, 10.0, 12.0, 2, state="unknown")]  # Ravi's sit-down read as unknown
    results = household_eval.score(entries, intervals)
    assert results["actions"]["sit down"] == {"trials": 3, "found": 2, "recall": .667, "recognized_intervals": 3,
                                              "precision": .667}
    assert results["unknown_false_acceptance"] == 1.0 and results["still_false_acceptance"] == 0.0
    assert results["demonstration_refusal_rate"] == .5
    assert results["attribution"]["crossing"] == {"matched": 1, "wrong_person": 1, "not_linked": 0}
    assert results["attribution"]["other trials"]["wrong_person"] == 0
    assert results["frame_rate"] == {"median": 5.0, "lowest": 3.0}
    assert results["memory_mb"] == {"median": 950.0, "highest": 950.0}
    passes = results["passes"]
    assert not passes["crossing"] and not passes["wrong label"]  # attributed to the wrong person; test not run
    assert passes["unassigned person"] and passes["restart"] and passes["deletion"] and passes["low fps"]


def test_low_fps_test_fails_when_the_rate_was_not_low_or_frames_were_counted_against_it():
    assert not household_eval.low_fps_passes({"recordings": [{"problems": [], "quality": {"frame_rate": 9.0}}]})
    refused = {"problems": ["The body was seen in only 5 frames; at least 4 are needed."],
               "quality": {"frame_rate": 2.0, "poses": 5}}
    assert not household_eval.low_fps_passes({"recordings": [refused]})
    assert not household_eval.low_fps_passes(None)
    lost = {"problems": ["The person left view or came too close to someone during the recording; record again"],
            "quality": None}
    assert not household_eval.low_fps_passes({"recordings": [lost]})  # nothing was measured
    assert household_eval.low_fps_passes({"recordings": [lost, {"problems": [], "quality": {"frame_rate": 2.3}}]})


def test_half_done_movements_unknown_separation_and_judged_recordings_are_scored_apart():
    entries = [
        {"type": "teach", "action": "sit down", "refused": False, "taught": True},
        {"type": "trial", "member": "Asha", "activity": "sit down", "start": at(1), "end": at(3), "profile": 1},
        {"type": "trial", "member": "Asha", "activity": "sit down", "start": at(5), "end": at(7), "profile": 1},
        {"type": "trial", "member": "Asha", "activity": "sit down", "partial": True, "start": at(10), "end": at(12),
         "profile": 1},
        {"type": "trial", "member": "Asha", "activity": "stretch", "unfamiliar": True, "start": at(20), "end": at(22),
         "profile": 1},
        {"type": "trial", "member": "Asha", "activity": "turn", "unfamiliar": True, "start": at(30), "end": at(32),
         "profile": 1},
        {"type": "judge only", "recordings": [{"problems": ["The body was seen in only 2 frames"]}, {"problems": []}]},
        {"type": "forget all", "completed": True, "page_empty": True, "tables_empty": True},
    ]
    intervals = [interval(1, "sit down", 1.0, 3.0, 1, score=.7),
                 interval(2, None, 5.0, 7.0, 1, state="unknown", score=.46),
                 interval(3, "sit down", 10.0, 12.0, 1, score=.55),  # a half-done sit-down accepted
                 interval(4, None, 20.0, 22.0, 1, state="unknown", score=.48),
                 interval(5, None, 30.0, 32.0, 1, state="unknown", score=.2)]
    results = household_eval.score(entries, intervals)
    assert results["actions"]["sit down"] == {"trials": 2, "found": 1, "recall": .5, "recognized_intervals": 2,
                                              "precision": .5}  # the half-done one is neither a trial nor right
    assert results["partial_acceptance"] == 1.0
    # own trials .7 and .46 against unfamiliar .48 and .2: three of four pairs in order
    assert results["unknown_separation"] == {"auroc": .75, "taught_trials": 2, "unfamiliar_trials": 2,
                                             "unfamiliar_near_acceptance": 1}
    assert results["judge_only_refused"] == "1/2"
    assert results["passes"]["delete all"] and not results["passes"]["restart"]  # restart not run


def test_plan_has_every_household_step_and_restart_compares_stored_intervals():
    steps = household_eval.plan(["Asha", "Ravi"], ["sit down", "stand up"], 2, 2, ["stretch"])
    kinds = [step["type"] for step in steps]
    for kind in ("check", "teach", "trial", "judge only", "wrong label", "unassigned teach", "restart", "deletion",
                 "low fps", "end"):
        assert kind in kinds
    assert kinds[-1] == "forget all"
    trials = [step for step in steps if step["type"] == "trial"]
    assert sum(bool(step.get("crossing")) for step in trials) == 2  # one per round, members taking turns
    assert sum(bool(step.get("partial")) for step in trials) == 4
    assert any(step.get("visitor") for step in trials) and sum(bool(step.get("after_restart")) for step in trials) == 2
    old = interval(1, "sit down", 1.0, 3.0, 1, score=.7)
    new = interval(2, "sit down", 50.0, 52.0, 1, score=.6)
    assert household_eval.stored([old, new], at(10)) == household_eval.stored([old], at(10))
    assert household_eval.stored([old], at(10)) != household_eval.stored([{**old, "profile": 2}], at(10))
