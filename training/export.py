"""Turn a run's best epoch into the checkpoint Home Tower loads, and optionally into ONNX.

    python export.py runs/ntu120_partial --name stgcnpp-hometower-ntu120
    python export.py runs/ntu120_partial --name stgcnpp-hometower-ntu120 --onnx

Writes <name>.pth (the backbone and classifier under MMAction2's parameter names) and <name>.json (its SHA-256, the
classes, and what it was trained from). Home Tower refuses checkpoints it doesn't know: add the SHA-256 to
KNOWN_CHECKPOINTS in src/home_tower/stgcn.py, then choose the rejection threshold again on development subjects
(checks/stage13_actions/action_eval.py), since a new embedding has its own distances.
--onnx also writes <name>.onnx and, when onnxruntime is installed, compares it with PyTorch on random input.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import model as network


def onnx_check(model, path, batches=20, batch=4, seed=0):
    """Largest difference between PyTorch's and ONNX Runtime's embeddings, their cosine, and milliseconds a clip."""
    import onnxruntime
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    worst, cosine, torch_seconds, onnx_seconds = 0.0, 1.0, 0.0, 0.0
    for _ in range(batches):
        x = rng.normal(0, .3, (batch, 1, network.CLIP_LEN, network.NUM_JOINTS, network.IN_CHANNELS))
        x = x.astype(np.float32)
        x[..., 2] = rng.uniform(0, 1, x.shape[:-1])
        started = time.perf_counter()
        with torch.inference_mode():
            expected = model(torch.from_numpy(x)).numpy()
        torch_seconds += time.perf_counter() - started
        started = time.perf_counter()
        got = session.run(["embedding"], {"skeleton": x})[0]
        onnx_seconds += time.perf_counter() - started
        worst = max(worst, float(np.abs(expected - got).max()))
        both = (expected * got).sum(axis=1) / (np.linalg.norm(expected, axis=1) * np.linalg.norm(got, axis=1))
        cosine = min(cosine, float(both.min()))
    clips = batches * batch
    return {"largest_difference": worst, "lowest_cosine": cosine, "torch_ms_per_clip": 1000 * torch_seconds / clips,
            "onnx_ms_per_clip": 1000 * onnx_seconds / clips}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--onnx", action="store_true")
    args = parser.parse_args()
    saved = torch.load(args.run / args.checkpoint, map_location="cpu", weights_only=True)
    model = network.STGCNPP(saved["model"]["cls_head.fc.weight"].shape[0])
    model.load_state_dict(saved["model"])
    model.eval()
    target = args.run / f"{args.name}.pth"
    torch.save({"state_dict": network.product_state(model)}, target)
    details = {"sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "classes": saved.get("classes"),
               "epoch": saved.get("epoch"), "initialised_from_sha256": saved.get("pretrained"),
               "run": str(args.run)}
    if args.onnx:
        path = args.run / f"{args.name}.onnx"
        example = torch.zeros(1, 1, network.CLIP_LEN, network.NUM_JOINTS, network.IN_CHANNELS)
        try:
            torch.onnx.export(model, (example,), str(path), input_names=["skeleton"], output_names=["embedding"],
                              dynamic_axes={"skeleton": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17,
                              dynamo=False)
        except (ImportError, torch.onnx.errors.OnnxExporterError) as error:
            raise SystemExit(f"ONNX export needs the onnx package (pip install onnx onnxruntime): {error}")
        details["onnx"] = path.name
        try:
            details["onnx_check"] = onnx_check(model, path)
        except ImportError:
            details["onnx_check"] = "onnxruntime is not installed"
    (args.run / f"{args.name}.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
