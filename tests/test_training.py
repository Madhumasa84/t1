"""training/ runs on its own, away from Home Tower, so these tests hold the two together: the same network, the same
preprocessing, and a checkpoint that goes from one to the other."""

import hashlib
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from home_tower import motion, stgcn
from skeletons import squat, wave, window

TRAINING = Path(__file__).resolve().parents[1] / "training"


@pytest.fixture
def training(monkeypatch):
    """The training directory's modules, importable as they are on Kaggle (by their plain names)."""
    monkeypatch.syspath_prepend(str(TRAINING))
    names = ("augment", "convert", "data", "evaluate", "export", "kaggle_run", "losses", "model", "train")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import augment, convert, data, evaluate, export, kaggle_run, losses, model, train
    yield type("Training", (), {"augment": augment, "convert": convert, "data": data, "evaluate": evaluate,
                                "export": export, "kaggle_run": kaggle_run, "losses": losses, "model": model,
                                "train": train})
    for name in names:
        sys.modules.pop(name, None)


def test_training_network_is_home_towers(training):
    torch.manual_seed(0)
    trained, product = training.model.STGCNPP(60).eval(), stgcn.STGCNPP(60).eval()
    assert {key: tuple(value.shape) for key, value in trained.state_dict().items()} == \
        {key: tuple(value.shape) for key, value in product.state_dict().items()}
    product.load_state_dict(training.model.product_state(trained))
    x = torch.randn(2, 1, stgcn.CLIP_LEN, stgcn.NUM_JOINTS, stgcn.IN_CHANNELS)
    with torch.inference_mode():
        assert torch.allclose(trained(x), product(x), atol=1e-6)
        embedding, pooled = trained.embed(x, (4, 7, 10))
    assert torch.allclose(embedding, product(x), atol=1e-6)
    assert [level.shape[1] for level in pooled] == [64, 128, 256]


@pytest.mark.parametrize("hz", [30.0, 10.0])
def test_training_input_without_augmentation_is_home_towers(training, hz):
    for movement in (wave, squat):
        seen = window(movement, 2.4, hz=hz, x=420, y=260, torso=70)
        prepared = training.augment.prepare(seen.joints[:, :, :2], seen.joints[:, :, 2], hz, boxes=seen.boxes)
        assert np.allclose(prepared, stgcn.prepare(seen), atol=1e-5)
    assert (training.augment.PERSON_HEIGHT, training.augment.MAX_FILL_GAP, training.augment.CLIP_LEN) == \
        (stgcn.PERSON_HEIGHT, motion.MAX_FILL_GAP, stgcn.CLIP_LEN)


def test_low_frame_rate_and_hidden_joints_are_simulated(training):
    rng = np.random.default_rng(0)
    times = training.augment.low_fps_times(4.0, rng, rate=4.0, jitter=.25, miss=0.0)
    assert 12 <= len(times) <= 18 and np.all(np.diff(times) > .15) and np.all(np.diff(times) < .35)
    seen = window(wave, 3.0, hz=30.0)
    options = training.augment.settings({"low_fps": 1.0, "mask": 1.0, "confidence": .2, "speed": [.7, 1.4],
                                         "mirror": 1.0, "random_frames": True})
    plain = training.augment.prepare(seen.joints[:, :, :2], seen.joints[:, :, 2], 30.0)
    changed = training.augment.prepare(seen.joints[:, :, :2], seen.joints[:, :, 2], 30.0, options, rng)
    assert changed.shape == plain.shape == (100, 17, 3) and np.isfinite(changed).all()
    assert changed[:, :, 2].min() < plain[:, :, 2].min()  # some joints lost confidence
    assert not np.allclose(changed, plain)
    with pytest.raises(ValueError):
        training.augment.settings({"sped": 1})


def test_people_are_never_in_two_parts_and_novel_actions_never_train(training):
    clips = training.data.synthetic(classes=4, subjects=6, repeats=2)
    parts = training.data.split_subjects(clips, ["synthetic:00", "synthetic:01", "synthetic:02"], ["synthetic:03"],
                                         ["synthetic:3"])
    people = {name: set(clips.subjects[indices]) for name, indices in parts.items()}
    assert people["train"] == {"synthetic:00", "synthetic:01", "synthetic:02"}
    assert people["validation"] == {"synthetic:03"} and people["test"] == {"synthetic:04", "synthetic:05"}
    assert "synthetic:3" not in {clips.classes[label] for label in clips.labels[parts["train"]]}
    assert "synthetic:3" in {clips.classes[label] for label in clips.labels[parts["test"]]}
    with pytest.raises(ValueError, match="not in the data"):
        training.data.split_subjects(clips, ["synthetic:99"], [])
    with pytest.raises(ValueError, match="both"):
        training.data.split_subjects(clips, ["synthetic:00"], ["synthetic:00"])


def test_clip_sets_round_trip_and_merge_by_label_map(training, tmp_path):
    clips = training.data.synthetic(classes=3, subjects=2, repeats=1)
    keypoints = [clips.frames(index)[0] for index in range(len(clips))]
    scores = [clips.frames(index)[1] for index in range(len(clips))]
    training.data.save(tmp_path / "a.npz", keypoints, scores, clips.labels, clips.classes, clips.subjects,
                       clips.sessions, clips.fps, clips.names)
    loaded = training.data.load(tmp_path / "a.npz")
    assert len(loaded) == len(clips) and np.allclose(loaded.frames(2)[0], clips.frames(2)[0])
    merged = training.data.merge([loaded, loaded], {"synthetic:0": "wave", "synthetic:1*": "wave",
                                                    "synthetic:2": None})
    assert merged.classes == ["wave"] and len(merged) == 2 * 4
    assert merged.offsets[-1] == len(merged.keypoint)
    with pytest.raises(ValueError, match="aren't in the data"):
        training.data.merge([loaded], {"synthetic:Sitdown": "sit_down"})
    # A set may name a class whose clips its converter left out: it isn't a class of the training data.
    training.data.save(tmp_path / "b.npz", keypoints, scores, clips.labels, clips.classes + ["synthetic:two people"],
                       clips.subjects, clips.sessions, clips.fps, clips.names)
    named = training.data.load(tmp_path / "b.npz")
    assert len(named.classes) == 4 and training.data.merge([named]).classes == clips.classes
    with pytest.raises(ValueError, match="aren't in the data"):
        training.data.merge([named], {"synthetic:two people": "together"})
    with pytest.raises(ValueError, match="Novel classes not in the data"):
        training.data.split_subjects(training.data.merge([named]), ["synthetic:00"], [], ["synthetic:two people"])


def test_a_file_is_under_its_name_only_once_it_is_whole(training, tmp_path, monkeypatch):
    """A session can end in the middle of a write: what is then on disk must still be what "run it again" needs."""
    clips = training.data.synthetic(classes=2, subjects=2, repeats=1)
    frames = [clips.frames(index) for index in range(len(clips))]
    arguments = ([item[0] for item in frames], [item[1] for item in frames], clips.labels, clips.classes,
                 clips.subjects, clips.sessions, clips.fps, clips.names)
    training.train.save_whole({"epoch": 0}, tmp_path / "last.pt")

    def interrupted(first, *values, **named):
        target = first if isinstance(first, Path) else values[0]  # np.savez_compressed(file, ...), torch.save(obj, f)
        target.write_bytes(b"half a file")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", interrupted)
        patch.setattr(torch, "save", interrupted)
        with pytest.raises(KeyboardInterrupt):
            training.data.save(tmp_path / "clips.npz", *arguments)
        with pytest.raises(KeyboardInterrupt):
            training.train.save_whole({"epoch": 1}, tmp_path / "last.pt")
    assert not (tmp_path / "clips.npz").exists()  # so the conversion is done again
    assert torch.load(tmp_path / "last.pt", weights_only=True) == {"epoch": 0}  # so the run goes on from epoch 0
    training.data.save(tmp_path / "clips.npz", *arguments)
    training.train.save_whole({"epoch": 1}, tmp_path / "last.pt")
    assert len(training.data.load(tmp_path / "clips.npz")) == len(clips)
    assert torch.load(tmp_path / "last.pt", weights_only=True) == {"epoch": 1}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["clips.npz", "last.pt"]


def test_losses_reward_what_home_tower_needs(training):
    torch.manual_seed(0)
    centres = torch.nn.functional.normalize(torch.randn(4, 16), dim=1)
    labels = torch.arange(4).repeat_interleave(4)
    tight = torch.nn.functional.normalize(centres[labels] + .05 * torch.randn(16, 16), dim=1)
    loose = torch.nn.functional.normalize(torch.randn(16, 16), dim=1)
    assert training.losses.supervised_contrastive(tight, labels) < training.losses.supervised_contrastive(loose, labels)
    loss, accuracy = training.losses.episode(tight, labels, shots=2)
    assert accuracy == 1.0 and loss < training.losses.episode(loose, labels, shots=2)[0]
    # Style: a person is compared only with people doing the same action.
    people = torch.tensor([0, 0, 1, 1] * 4)
    grouped = training.losses.supervised_contrastive(tight, labels * 2 + people, groups=labels)
    assert torch.isfinite(grouped)


def test_frozen_and_partial_training_leave_the_rest_untouched(training):
    model = training.model.STGCNPP(5)
    frozen = training.model.set_trainable(model, "frozen")
    assert [name for name, parameter in model.named_parameters() if parameter.requires_grad] == \
        ["cls_head.fc.weight", "cls_head.fc.bias"]
    assert len(frozen) == 11  # the input normalisation and all ten blocks
    training.model.set_trainable(model, "partial", blocks=3)
    learning = {name.split(".")[2] for name, parameter in model.named_parameters()
                if parameter.requires_grad and name.startswith("backbone.gcn.")}
    assert learning == {"7", "8", "9"}
    model.train()
    training.model.keep_frozen_eval(training.model.set_trainable(model, "partial", blocks=3))
    assert not model.backbone.gcn[0].training and model.backbone.gcn[9].training


def test_the_best_epoch_is_chosen_by_something_the_run_changes(training, tmp_path):
    score = training.train.selection_score
    validation = {"part": "validation", "full_rate": {"known_top1": .4, "known_few_shot": {"accuracy": .7},
                                                      "novel_few_shot": {"accuracy": .6}},
                  "5_fps": {"known_top1": .3, "known_few_shot": {"accuracy": .5}, "novel_few_shot": {"episodes": 0}}}
    assert score(validation, False) == .5  # at the camera's rate; its held-back classes gave no episode
    assert score(validation, False, frozen=True) == .3  # a frozen backbone's embedding is the same in every epoch
    assert score({"style": {"auroc": .8}, **validation}, True) == .8
    assert score({"full_rate": {"known_top1": .4}}, False) == .4 and score({}, False) == -float("inf")

    # A frozen run: the few-shot numbers can't move, and the epoch with the best classifier is the one kept.
    settings = [f"output={tmp_path / 'frozen'}", "model.mode=frozen", "train.epochs=3",
                'data.validation_subjects=["synthetic:05", "synthetic:06"]']
    output, _ = training.train.run(training.train.read_config(TRAINING / "configs" / "smoke.json", settings),
                                   torch.device("cpu"))
    lines = [json.loads(line)["validation"]["4_fps"] for line in (output / "log.jsonl").read_text().splitlines()]
    assert lines[0]["known_few_shot"]["episodes"] and all(line["known_few_shot"] == lines[0]["known_few_shot"]
                                                          for line in lines)
    chosen = [line["known_top1"] for line in lines]
    best, last = (torch.load(output / name, weights_only=True) for name in ("best.pt", "last.pt"))
    assert last["best"] == max(chosen) and chosen[best["epoch"]] == max(chosen)
    assert best["epoch"] == max(epoch for epoch, value in enumerate(chosen) if value == max(chosen))  # the later one
    # Nobody to validate on: nothing to choose by, so the last epoch is kept, not the first.
    settings = [f"output={tmp_path / 'unvalidated'}", "data.validation_subjects=[]", "train.epochs=2"]
    output, _ = training.train.run(training.train.read_config(TRAINING / "configs" / "smoke.json", settings),
                                   torch.device("cpu"))
    assert torch.load(output / "best.pt", weights_only=True)["epoch"] == 1


def test_pyskl_checkpoint_names_are_accepted_and_other_skeletons_refused(training, tmp_path):
    model = training.model.STGCNPP(120)
    state = {key.replace("cls_head.fc.", "cls_head.fc_cls."): value for key, value in model.state_dict().items()}
    torch.save({"state_dict": state}, tmp_path / "pyskl.pth")
    loaded, digest = training.model.load_pretrained(tmp_path / "pyskl.pth")
    assert loaded.cls_head.fc.weight.shape[0] == 120 and len(digest) == 64
    fewer, _ = training.model.load_pretrained(tmp_path / "pyskl.pth", classes=7)
    assert fewer.cls_head.fc.weight.shape[0] == 7
    assert torch.equal(fewer.backbone.gcn[3].gcn.A, model.backbone.gcn[3].gcn.A)
    state["backbone.gcn.0.gcn.A"] = torch.zeros(3, 25, 25)
    torch.save(state, tmp_path / "kinect.pth")
    with pytest.raises(training.model.CheckpointError, match="17-joint"):
        training.model.load_pretrained(tmp_path / "kinect.pth")


def test_a_short_run_trains_resumes_and_exports_what_home_tower_loads(training, tmp_path, monkeypatch, capsys):
    def command(script, *arguments):
        monkeypatch.setattr(sys, "argv", [script, *map(str, arguments)])

    smoke, settings = TRAINING / "configs" / "smoke.json", [f"output={tmp_path / 'run'}", "train.epochs=2"]
    # Out of time after the first epoch: the command says so by its exit status, and the same command goes on.
    command("train.py", smoke, *[item for setting in settings + ["train.max_hours=0"] for item in ("--set", setting)])
    with pytest.raises(SystemExit) as stopped:
        training.train.main()
    assert stopped.value.code == training.train.UNFINISHED
    output, finished = training.train.run(training.train.read_config(smoke, settings), torch.device("cpu"))
    assert finished and "resuming after epoch 0" in capsys.readouterr().out
    lines = [json.loads(line) for line in (output / "log.jsonl").read_text().splitlines()]
    assert [line["epoch"] for line in lines] == [0, 1]
    assert {"classify", "contrastive", "episode", "validation"} <= set(lines[-1])
    assert lines[-1]["validation"]["subjects"] == 1 and "4_fps" in lines[-1]["validation"]
    saved = torch.load(output / "best.pt", weights_only=True)
    assert saved["classes"] == [f"synthetic:{label}" for label in range(6)]  # two classes were held back
    assert training.train.run(training.train.read_config(smoke, settings), torch.device("cpu")) == (output, True)
    assert len((output / "log.jsonl").read_text().splitlines()) == 2  # nothing was left to train

    # Another run keeps this one's classifier only when its classes are the same ones, not merely as many.
    kept, _ = training.train.load_model({"model": {"checkpoint": output / "best.pt"}}, saved["classes"])
    other, _ = training.train.load_model({"model": {"checkpoint": output / "best.pt"}},
                                         [f"other:{label}" for label in range(6)])
    assert torch.equal(kept.cls_head.fc.weight, saved["model"]["cls_head.fc.weight"])
    assert not torch.equal(other.cls_head.fc.weight, saved["model"]["cls_head.fc.weight"])
    assert torch.equal(other.backbone.gcn[9].gcn.A, saved["model"]["backbone.gcn.9.gcn.A"])

    command("evaluate.py", output, "--part", "test")
    training.evaluate.main()
    metrics = json.loads((output / "test_metrics.json").read_text())
    assert metrics["subjects"] == 2 and metrics["4_fps"]["novel_few_shot"]["way"] == 1  # the two held-back classes

    command("export.py", output, "--name", "exported")
    training.export.main()
    target, details = output / "exported.pth", json.loads((output / "exported.json").read_text())
    assert details["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert details["classes"] == saved["classes"] and details["epoch"] == saved["epoch"]
    with pytest.raises(stgcn.CheckpointError, match="Unknown checkpoint"):
        stgcn.load_model(target)  # Home Tower loads only checkpoints it was told about
    product, _ = stgcn.load_model(target, allow_unknown=True)
    model = training.model.STGCNPP(6)
    model.load_state_dict(saved["model"])
    x = torch.randn(1, 1, 100, 17, 3)
    with torch.inference_mode():
        assert torch.allclose(product(x), model.eval()(x), atol=1e-6)

    style = training.train.read_config(smoke, [
        f"output={tmp_path / 'style'}", "task=style", f"model.checkpoint={output / 'best.pt'}", "train.shots=2"])
    styled, _ = training.train.run(style, torch.device("cpu"))
    assert "style" in torch.load(styled / "best.pt", weights_only=True)
    before = torch.load(output / "best.pt", weights_only=True)["model"]
    after = torch.load(styled / "best.pt", weights_only=True)["model"]
    assert all(torch.equal(before[key], after[key]) for key in before if key.startswith("backbone."))
    command("evaluate.py", styled, "--part", "validation")
    training.evaluate.main()
    measured = json.loads((styled / "validation_metrics.json").read_text())
    assert measured["style"]["people"] == 1 and "full_rate" not in measured  # the action measures are the action run's


def test_converters_read_each_datasets_own_files(training, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    (tmp_path / "labels.txt").write_text("".join(f"action {index}\n" for index in range(60)))

    def annotation(name, label, people, best=0, frames=12):
        score = np.full((people, frames, 17), .3, np.float16)
        score[best] = .9
        return {"frame_dir": name, "label": label, "img_shape": (1080, 1920), "original_shape": (1080, 1920),
                "total_frames": frames, "keypoint_score": score,
                "keypoint": rng.uniform(0, 1000, (people, frames, 17, 2)).astype(np.float16)}

    listed = [annotation("S001C002P003R001A001", 0, 1), annotation("S017C001P045R002A010", 9, 2, best=1),
              annotation("S001C001P003R001A050", 49, 2)]  # A050 is one of the two-person classes
    with open(tmp_path / "ntu.pkl", "wb") as handle:
        pickle.dump({"split": {"xsub_train": []}, "annotations": listed}, handle)
    monkeypatch.setattr(sys, "argv", ["convert.py", "ntu", str(tmp_path / "ntu.pkl"), str(tmp_path / "ntu.npz"),
                                      "--labels", str(tmp_path / "labels.txt")])
    training.convert.main()
    ntu = training.data.load(tmp_path / "ntu.npz")
    assert [str(name) for name in ntu.names] == ["S001C002P003R001A001", "S017C001P045R002A010"]
    assert len(ntu.classes) == 60 and ntu.classes[9] == "ntu:action 9" and ntu.labels.tolist() == [0, 9]
    assert ntu.subjects.tolist() == ["ntu:003", "ntu:045"] and ntu.sessions.tolist() == ["S001", "S017"]
    keypoint, score = ntu.frames(1)  # of the two people found, the one seen better
    assert np.array_equal(keypoint, listed[1]["keypoint"][1].astype(np.float32)) and np.allclose(score, .9, atol=1e-3)
    assert ntu.seconds(1) == pytest.approx(12 / 30)

    pose = rng.uniform(100, 400, (13, 2))  # LCRNet's order: right and left ankle, knee, hip, wrist, elbow, shoulder, head
    person = {"pose2d": pose[:, 0].tolist() + pose[:, 1].tolist(), "pose3d": [0.0] * 39}

    def clip(*frames):
        return json.dumps({"njts": 13, "K": 5, "frames": list(frames)})

    with zipfile.ZipFile(tmp_path / "smarthome.zip", "w") as archive:
        archive.writestr("skeletons/Drink.Fromcup_p02_r03_v04_c05_pose3d.json", clip([person], [], [person], [person]))
        archive.writestr("skeletons/Walk_p19_r00_v11_c01_pose3d.json", clip(*[[person]] * 5))
        archive.writestr("skeletons/Walk_p19_r00_v12_c01_pose3d.json", clip([], [person], []))  # one frame: no clip
        archive.writestr("skeletons/notes.txt", "not a clip")
    monkeypatch.setattr(sys, "argv", ["convert.py", "smarthome", str(tmp_path / "smarthome.zip"),
                                      str(tmp_path / "home.npz")])
    training.convert.main()
    home = training.data.load(tmp_path / "home.npz")
    assert home.classes == ["smarthome:Drink.Fromcup", "smarthome:Walk"] and home.labels.tolist() == [0, 1]
    assert home.subjects.tolist() == ["smarthome:p02", "smarthome:p19"]
    assert home.sessions.tolist() == ["r03v04", "r00v11"] and home.seconds(0) == pytest.approx(4 / 20)
    keypoint, score = home.frames(0)
    assert np.allclose(keypoint[0, 16], pose[0], atol=.3) and np.allclose(keypoint[0, 5], pose[11], atol=.3)
    assert np.allclose(keypoint[0, :5], pose[12], atol=.3)  # the nose, and the eyes and ears it has no joints for
    assert score[0].tolist() == [1.0] + [0.0] * 4 + [1.0] * 12 and not score[1].any()  # and a frame with nobody


def test_few_shot_reading_and_style_consistency_measure_what_they_say(training):
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(6), 20)  # 6 actions, each done 5 times by each of 4 people, on 5 occasions
    subjects = np.tile(np.repeat([f"p{index}" for index in range(4)], 5), 6)
    sessions = np.tile(np.array(["a", "b", "c", "d", "e"]), 24)
    by_action = torch.from_numpy(rng.normal(size=(6, 16))[labels] + rng.normal(0, .05, (120, 16))).float()
    noise = torch.from_numpy(rng.normal(size=(120, 16))).float()
    taught = training.evaluate.few_shot(by_action, labels, subjects, way=3, shots=2, episodes=10)
    assert taught["episodes"] == 10 and taught["accuracy"] == 1.0 and taught["unknown_auroc"] > .99
    assert training.evaluate.few_shot(noise, labels, subjects, way=3, shots=2, episodes=30)["accuracy"] < .6
    # Nothing to teach, nothing left untaught, or nobody else to read: no episodes, not an error.
    for way, people in ((0, subjects), (6, subjects), (3, np.full(120, "p0"))):
        assert training.evaluate.few_shot(by_action, labels, people, way=way, shots=2) == {"episodes": 0}

    person = np.unique(subjects, return_inverse=True)[1]
    by_person = torch.from_numpy(np.eye(4)[person] + rng.normal(0, .05, (120, 4))).float()
    told = training.evaluate.style_consistency(by_person, labels, subjects, sessions)
    assert told["auroc"] > .99 and told["nearest_is_same_person"] == 1.0 and told["people"] == 4
    assert .4 < training.evaluate.style_consistency(noise, labels, subjects, sessions)["auroc"] < .6


def test_kaggle_sequence_stops_at_an_unfinished_or_failed_step(training, tmp_path, monkeypatch):
    run = training.kaggle_run
    source = tmp_path / "source.bin"
    source.write_bytes(b"abc")
    fetched = run.fetch(source.as_uri(), tmp_path / "got" / "file.bin", size=3, sha256=hashlib.sha256(b"abc").hexdigest())
    assert fetched.read_bytes() == b"abc"
    with pytest.raises(SystemExit, match="expected 4"):
        run.fetch(source.as_uri(), fetched, size=4)
    with pytest.raises(SystemExit, match="SHA-256"):
        run.fetch(source.as_uri(), fetched, sha256="0" * 64)

    script = tmp_path / "step.py"
    script.write_text("import sys\nsys.exit(int(sys.argv[2]))\n")
    run.python(script, "ntu120_frozen.json", 0, cwd=tmp_path, unfinished=3)
    with pytest.raises(SystemExit, match="ntu120_frozen stopped at train.max_hours"):
        run.python(script, "ntu120_frozen.json", 3, cwd=tmp_path, unfinished=3)
    with pytest.raises(SystemExit, match=r"step.py failed \(exit status 1\)"):
        run.python(script, "ntu120_frozen.json", 1, cwd=tmp_path, unfinished=3)

    calls = []
    monkeypatch.setattr(run, "python", lambda *arguments, cwd, unfinished=None: calls.append(
        ([Path(item).name for item in arguments[:2]] + list(arguments[2:]), unfinished)))
    monkeypatch.setattr(sys, "argv", ["kaggle_run.py", "--work", str(tmp_path), "--steps", "frozen", "partial",
                                      "evaluate", "export", "--set", "train.max_hours=1"])
    with pytest.raises(SystemExit, match="Nothing to export yet"):
        run.main()  # no stage has written a checkpoint: nothing to evaluate either
    assert calls == [(["train.py", name, "--set", "train.max_hours=1"], training.train.UNFINISHED)
                     for name in ("ntu120_frozen.json", "ntu120_partial.json")]


def test_every_config_is_valid_and_keeps_people_apart(training):
    for path in sorted((TRAINING / "configs").glob("*.json")):
        config = training.train.read_config(path)
        listed = config["data"]["train_subjects"], config["data"]["validation_subjects"]
        assert listed[0] and listed[1] and not set(listed[0]) & set(listed[1]), path.name
        held_back = config["data"]["novel_classes"] + config["data"]["validation_novel_classes"]
        assert len(set(held_back)) == len(held_back), path.name
