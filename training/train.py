"""Fine-tune ST-GCN++ for Home Tower's action embedding, or train the style head on a frozen one.

    python train.py configs/ntu120_frozen.json
    python train.py configs/ntu120_partial.json --set model.checkpoint=runs/ntu120_frozen/best.pt

A run writes config.json, log.jsonl (one line per epoch), last.pt (to resume from: run the same command again) and
best.pt (the best epoch by validation) into its output directory. It stops by itself before train.max_hours, so a
Kaggle session ends with a checkpoint; the exit status is then UNFINISHED, not 0. export.py turns best.pt into the
checkpoint Home Tower loads.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import augment
import data
import evaluate
import losses
import model as network

UNFINISHED = 3  # exit status when train.max_hours stopped the run before its last epoch: run again to go on
DEFAULTS = {
    "note": "",  # what the config is for
    "task": "actions",  # or "style"
    "seed": 0,
    "data": {"sets": [], "label_map": {}, "train_subjects": [], "validation_subjects": [], "novel_classes": [],
             "validation_novel_classes": [], "synthetic": None},
    "model": {"checkpoint": None, "mode": "frozen", "blocks": 3, "projection": 128},
    "train": {"epochs": 10, "batches_per_epoch": 500, "classes_per_batch": 16, "shots": 4, "support": 2, "views": 1,
              "lr": .01, "backbone_lr": .001, "weight_decay": 5e-4, "warmup_batches": 100, "temperature": .1,
              "losses": {"classify": 1.0, "contrastive": .5, "episode": .5}, "amp": True, "workers": 4,
              "max_hours": 8.0, "people": 4},
    "augment": {},
    "style": {"head": {"levels": [4, 7, 10], "width": 32, "action_width": 32}},
    "eval": {"way": 5, "shots": 3, "episodes": 300, "low_fps": [4.0]},
    "output": "runs/run",
}


def merged(base, extra):
    out = dict(base)
    for key, value in (extra or {}).items():
        if key not in base:
            raise ValueError(f"Unknown setting {key!r}")
        out[key] = merged(base[key], value) if isinstance(base[key], dict) and base[key] and key != "label_map" \
            else value
    return out


def read_config(path, overrides=()):
    config = merged(DEFAULTS, json.loads(Path(path).read_text()))
    for item in overrides:
        dotted, _, value = item.partition("=")
        target = config
        *parents, last = dotted.split(".")
        for name in parents:
            target = target[name]
        if last not in target:
            raise ValueError(f"Unknown setting {dotted!r}")
        try:
            target[last] = json.loads(value)
        except json.JSONDecodeError:
            target[last] = value  # plain text, such as a path
    augment.settings(config["augment"])
    return config


def load_data(config):
    """The clips and their subject-disjoint parts."""
    settings = config["data"]
    if settings.get("synthetic"):
        clips = data.synthetic(**settings["synthetic"])
    else:
        if not settings["sets"]:
            raise ValueError("data.sets is empty: list the .npz clip sets convert.py wrote")
        clips = data.merge([data.load(path) for path in settings["sets"]], settings["label_map"])
    parts = data.split_subjects(clips, settings["train_subjects"], settings["validation_subjects"],
                                settings["novel_classes"] + settings["validation_novel_classes"])
    return clips, parts


def load_model(config, classes):
    """The network for a config and its classes: from a pretrained checkpoint (MMAction2 or PYSKL), or from an
    earlier run's best.pt or last.pt, whose classifier is kept when it has the same classes."""
    path = config["model"]["checkpoint"]
    if path is None:
        return network.STGCNPP(len(classes)), "none"
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and "model" in loaded:  # one of our own runs
        model = network.STGCNPP(len(classes))
        state = loaded["model"]
        if loaded.get("classes") != list(classes):
            state = {key: value for key, value in state.items() if key.startswith("backbone.")}
        missing = model.load_state_dict(state, strict=False)
        if any(key.startswith("backbone.") for key in missing.missing_keys) or missing.unexpected_keys:
            raise network.CheckpointError(f"{path} doesn't match ST-GCN++")
        return model, loaded.get("pretrained", "run")
    return network.load_pretrained(path, len(classes))


def schedule(optimizer, warmup, total):
    """Linear warm-up, then a cosine down to nothing."""
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return .5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run(config, device=None):
    """Train as config says, from last.pt on when the run's directory has one. Returns the directory and whether
    the last epoch is done: False when max_hours stopped it first."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config["seed"])
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    clips, parts = load_data(config)
    settings = config["train"]
    style_task = config["task"] == "style"
    known = data.known_classes(clips, config["data"]["novel_classes"] + config["data"]["validation_novel_classes"])
    # Style is conditioned on any action in the data; action training sees the known classes only.
    train_set = data.Subset(clips, parts["train"], None if style_task else known)
    print(f"{len(train_set)} training clips of {len(np.unique(train_set.labels))} classes by "
          f"{len(np.unique(train_set.subjects))} people; validation {len(parts['validation'])} clips, "
          f"test {len(parts['test'])} clips; device {device}", flush=True)

    model, pretrained = load_model(config, known)
    frozen = network.set_trainable(model, "frozen" if style_task else config["model"]["mode"],
                                   config["model"]["blocks"])
    model.to(device)
    projection = network.Projection(config["model"]["projection"]).to(device) \
        if not style_task and settings["losses"]["contrastive"] else None
    style = network.StyleHead(len(clips.classes), **config["style"]["head"]).to(device) if style_task else None

    groups = []
    if style_task:
        for parameter in model.parameters():
            parameter.requires_grad = False
        groups.append({"params": list(style.parameters()), "lr": settings["lr"]})
    else:
        backbone = [parameter for parameter in model.backbone.parameters() if parameter.requires_grad]
        if backbone:
            groups.append({"params": backbone, "lr": settings["backbone_lr"]})
        heads = list(model.cls_head.parameters()) + (list(projection.parameters()) if projection else [])
        groups.append({"params": heads, "lr": settings["lr"]})
    optimizer = torch.optim.SGD(groups, momentum=.9, nesterov=True, weight_decay=settings["weight_decay"])
    total = settings["epochs"] * settings["batches_per_epoch"]
    scheduler = schedule(optimizer, settings["warmup_batches"], total)
    scaler = torch.amp.GradScaler(device.type, enabled=settings["amp"] and device.type == "cuda")

    first_epoch, best = 0, -math.inf
    if (output / "last.pt").exists():
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        for module, key in ((projection, "projection"), (style, "style")):
            if module is not None:
                module.load_state_dict(saved[key])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first_epoch, best = saved["epoch"] + 1, saved["best"]
        print(f"resuming after epoch {saved['epoch']}", flush=True)

    views = 1 if style_task else settings["views"]
    dataset = augment.Prepared(train_set, config["augment"], config["seed"], views)
    started, weights = time.time(), settings["losses"]
    for epoch in range(first_epoch, settings["epochs"]):
        dataset.epoch = epoch
        sampler = data.ClassBatches(
            train_set.labels, settings["classes_per_batch"], settings["shots"], settings["batches_per_epoch"],
            seed=config["seed"] * 1000 + epoch, subjects=train_set.subjects if style_task else None,
            sessions=train_set.sessions if style_task else None, people=settings["people"] if style_task else 0)
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=settings["workers"])
        model.train()
        network.keep_frozen_eval(frozen if not style_task else [model])
        sums, clips_seen, epoch_started = {}, 0, time.time()
        for inputs, labels, indices in loader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device)
            if views > 1:  # (B, views, 1, T, V, C) -> the views one after another
                inputs = inputs.transpose(0, 1).reshape((-1,) + inputs.shape[2:])
                labels = labels.repeat(views)
            parts_of_loss = {}
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                if style_task:
                    with torch.no_grad():
                        _, pooled = model.embed(inputs, style.levels)
                    vectors = style(pooled, labels)
                    people = torch.from_numpy(np.unique(train_set.subjects[indices.numpy()],
                                                        return_inverse=True)[1]).to(device)
                    # Same action only: a person is told from the others doing what they are doing.
                    pair = labels * (int(people.max()) + 1) + people
                    parts_of_loss["style"] = losses.supervised_contrastive(
                        vectors.float(), pair, settings["temperature"], groups=labels)
                else:
                    embeddings = model(inputs)
                    if weights["classify"]:
                        parts_of_loss["classify"] = weights["classify"] * torch.nn.functional.cross_entropy(
                            model.cls_head.fc(embeddings).float(), labels)
                    if projection is not None:
                        parts_of_loss["contrastive"] = weights["contrastive"] * losses.supervised_contrastive(
                            projection(embeddings).float(), labels, settings["temperature"])
                    if weights["episode"]:
                        loss, accuracy = losses.episode(embeddings.float(), labels, settings["support"],
                                                        settings["temperature"])
                        parts_of_loss["episode"] = weights["episode"] * loss
                        sums["episode_accuracy"] = sums.get("episode_accuracy", 0) + accuracy
            loss = sum(parts_of_loss.values())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            for name, value in parts_of_loss.items():
                sums[name] = sums.get(name, 0) + float(value.detach())
            clips_seen += len(labels)
        batches = len(sampler)
        line = {"epoch": epoch, **{name: value / batches for name, value in sums.items()},
                "clips_per_second": clips_seen / (time.time() - epoch_started)}
        validation = evaluate.report(model, clips, parts, "validation", config, device, style) \
            if len(parts["validation"]) else {}
        line["validation"] = validation
        score = selection_score(validation, style_task, config["model"]["mode"] == "frozen")
        saved = {"model": model.state_dict(), "epoch": epoch, "best": max(best, score), "pretrained": pretrained,
                 "classes": known, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
        for module, key in ((projection, "projection"), (style, "style")):
            if module is not None:
                saved[key] = module.state_dict()
        if score >= best:  # epochs that validation can't tell apart, or no validation people: the later one
            best = score
            save_whole({key: value for key, value in saved.items() if key not in ("optimizer", "scheduler")},
                       output / "best.pt")
        save_whole(saved, output / "last.pt")  # after best.pt, so it never records a best epoch that wasn't kept
        with open(output / "log.jsonl", "a") as log:
            log.write(json.dumps(line) + "\n")
        print(json.dumps({key: value for key, value in line.items() if key != "validation"}),
              f"selection {score:.4f}", flush=True)
        hours = (time.time() - started) / 3600
        if hours + hours / (epoch - first_epoch + 1) > settings["max_hours"] and epoch + 1 < settings["epochs"]:
            print(f"stopping after epoch {epoch}: the next would pass max_hours; run again to resume", flush=True)
            return output, False
    return output, True


def save_whole(value, path):
    """torch.save that puts the file under its name only once it is whole: a session can end at any moment, and the
    run must still go on from what is there."""
    part = path.with_name(path.name + ".part")
    torch.save(value, part)
    part.replace(path)


def selection_score(validation, style_task, frozen=False):
    """What the best epoch is chosen by, on validation people only, and always something the run changes: style
    consistency for the style head; the classifier's accuracy while the backbone is frozen, since the embedding, and
    with it every few-shot measure, is then the same in every epoch; else few-shot accuracy on held-back classes
    when there are any, else on known classes. A camera's frame rate comes before the full rate."""
    if style_task:
        value = validation.get("style", {}).get("auroc", math.nan)
        return -math.inf if math.isnan(value) else value
    views = [validation[view] for view in validation if view.endswith("_fps")] + [validation.get("full_rate", {})]
    for measured in views:
        for kind in ("known_top1",) if frozen else ("novel_few_shot", "known_few_shot"):
            value = measured.get(kind)
            value = value.get("accuracy") if isinstance(value, dict) else value
            if value is not None:
                return value
    return validation.get("full_rate", {}).get("known_top1", -math.inf)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a setting, e.g. train.epochs=1")
    args = parser.parse_args()
    _, finished = run(read_config(args.config, args.set))
    sys.exit(0 if finished else UNFINISHED)


if __name__ == "__main__":
    main()
