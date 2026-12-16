"""Everything for one Kaggle session, in order: fetch the data and checkpoint, convert, train, evaluate, export.

In a Kaggle notebook with a T4 GPU and Internet switched on, after adding this directory as a dataset or cloning the
repository:

    !python kaggle_run.py --work /kaggle/working                 # stages 1 and 2 on NTU RGB+D 120, then export
    !python kaggle_run.py --work /kaggle/working --steps style   # the style head, in a later session

Nothing is downloaded or converted twice, and training goes on from last.pt, so a session that ran out of time is
continued by running the same command again (keep /kaggle/working, or save it as a dataset and copy it back). When
train.max_hours stops a stage before its last epoch, the script ends there and says so: the steps after it wait for
the next run. Read README.md first: NTU RGB+D is for academic, non-commercial research only, and by downloading it
here you are the one accepting its terms.
"""

import argparse
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

from train import UNFINISHED

HERE = Path(__file__).resolve().parent
NTU120 = "https://download.openmmlab.com/mmaction/v1.0/skeleton/data/ntu120_2d.pkl"
NTU120_BYTES = 1_238_461_428
# The class names in label order, at a fixed commit: the configs name classes by these spellings.
NTU120_LABELS = ("https://raw.githubusercontent.com/kennymckormick/pyskl/4ddb7ac384e231694fd2b4b7774144e5762862ab/"
                 "tools/data/label_map/nturgbd_120.txt")
NTU120_LABELS_SHA256 = "9ef3dce31dc1a3bd5e83c90e1d218d09334929a360562a81d3f630492541ef57"
CHECKPOINT = ("https://download.openmmlab.com/mmaction/v1.0/skeleton/stgcnpp/"
              "stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/"
              "stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221228-86e1e77a.pth")
CHECKPOINT_SHA256 = "86e1e77a7b27dd53c6ccc1600a4cc3c321ec8e04d17f25a41fbbb7896026945a"
STEPS = ("data", "frozen", "partial", "evaluate", "export", "style")


def fetch(url, target, size=None, sha256=None):
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}", flush=True)
        part = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(target)
    if size is not None and target.stat().st_size != size:
        raise SystemExit(f"{target} is {target.stat().st_size} bytes, expected {size}: delete it and run again")
    if sha256 is not None and hashlib.sha256(target.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"{target} doesn't have the expected SHA-256: delete it and run again")
    return target


def python(*arguments, cwd, unfinished=None):
    """Run one of this directory's scripts. A failure ends this script too; the exit status `unfinished` ends it
    with the reason why."""
    print("+ python " + " ".join(str(item) for item in arguments), flush=True)
    status = subprocess.run([sys.executable, *map(str, arguments)], cwd=cwd).returncode
    if unfinished is not None and status == unfinished:
        raise SystemExit(f"{Path(arguments[1]).stem} stopped at train.max_hours before its last epoch. Run the same "
                         "command again to go on from there.")
    if status:
        raise SystemExit(f"{Path(arguments[0]).name} failed (exit status {status}); see its output above")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"), help="where data, weights and runs go")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=["data", "frozen", "partial", "evaluate", "export"])
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="passed to every training step, e.g. train.max_hours=3")
    args = parser.parse_args()
    work = args.work.resolve()
    overrides = [item for pair in args.set for item in ("--set", pair)]

    def train(config):
        python(HERE / "train.py", HERE / "configs" / config, *overrides, cwd=work, unfinished=UNFINISHED)

    if "data" in args.steps:
        fetch(CHECKPOINT, work / "weights" / CHECKPOINT.rsplit("/", 1)[1], sha256=CHECKPOINT_SHA256)
        if not (work / "data" / "ntu120.npz").exists():
            labels = fetch(NTU120_LABELS, work / "data" / "nturgbd_120.txt", sha256=NTU120_LABELS_SHA256)
            source = fetch(NTU120, work / "data" / "ntu120_2d.pkl", size=NTU120_BYTES)
            python(HERE / "convert.py", "ntu", source, work / "data" / "ntu120.npz", "--labels", labels, cwd=work)
            source.unlink()  # 1.2 GB that the clip set replaces
    if "frozen" in args.steps:
        train("ntu120_frozen.json")
    if "partial" in args.steps:
        train("ntu120_partial.json")
    if "evaluate" in args.steps:
        for run in ("ntu120_frozen", "ntu120_partial"):
            if (work / "runs" / run / "best.pt").exists():
                python(HERE / "evaluate.py", work / "runs" / run, "--part", "test", cwd=work)
    if "export" in args.steps:
        if not (work / "runs" / "ntu120_partial" / "best.pt").exists():
            raise SystemExit("Nothing to export yet: the partial step has not written runs/ntu120_partial/best.pt")
        python(HERE / "export.py", work / "runs" / "ntu120_partial", "--name", "stgcnpp-hometower-ntu120", cwd=work)
    if "style" in args.steps:
        train("style_ntu120.json")
        python(HERE / "evaluate.py", work / "runs" / "style_ntu120", "--part", "test", cwd=work)


if __name__ == "__main__":
    main()
