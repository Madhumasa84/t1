"""Check the ONNX export of the ST-GCN++ encoder against PyTorch: the same embeddings, the same decisions, and how
long each takes.

Home Tower doesn't install onnx. Run this from an environment that has onnx and onnxruntime beside the project's
packages, without installing anything into .venv:

    python -m venv /tmp/onnx_env
    echo "$PWD/.venv/lib/python3.10/site-packages" > /tmp/onnx_env/lib/python3.10/site-packages/project.pth
    /tmp/onnx_env/bin/python -m pip install onnx onnxruntime
    /tmp/onnx_env/bin/python checks/stage13_actions/onnx_check.py

It exports the network, validates the file, embeds every labelled GMDCSA24 segment both ways, and repeats the
segment-level evaluation of action_eval.py with each set of embeddings. Both run on one thread. Writes
onnx_results.json.
"""

import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import action_eval  # noqa: E402
import dataset  # noqa: E402
from home_tower import actions, stgcn  # noqa: E402

RESULTS = HERE / "onnx_results.json"
REPEATS = 40


def milliseconds(call, repeats=REPEATS):
    """Median and 90th percentile milliseconds of call(), after three calls to warm up."""
    for _ in range(3):
        call()
    taken = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        taken.append(1000 * (time.perf_counter() - started))
    return {"median": round(statistics.median(taken), 2), "p90": round(float(np.percentile(taken, 90)), 2)}


def main():
    import onnx
    import onnxruntime
    import torch
    torch.set_num_threads(1)
    encoder, why = stgcn.load_encoder()
    if encoder is None:
        sys.exit(why)
    segments, _, _ = dataset.load()
    codes = action_eval.encode(encoder, [segment.window for segment in segments])
    inputs = {i: stgcn.prepare(segment.window) for i, segment in enumerate(segments)
              if codes[i].embedding is not None}
    out = {"onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__, "torch": torch.__version__,
           "encoder": encoder.key, "segments_embedded": len(inputs)}
    with tempfile.TemporaryDirectory() as folder:
        path = stgcn.export_onnx(encoder.model, Path(folder) / "stgcnpp.onnx")
        onnx.checker.check_model(onnx.load(str(path)))
        out["file_megabytes"] = round(path.stat().st_size / 1e6, 2)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

        def run_onnx(batch):
            return session.run(["embedding"], {"skeleton": batch})[0]

        def run_torch(batch):
            with torch.inference_mode():
                return encoder.model(torch.from_numpy(batch)).numpy()

        exported = list(codes)
        worst, lowest = 0.0, 1.0
        for i, prepared in inputs.items():
            got = run_onnx(prepared[None, None])[0].astype(np.float64)
            expected = codes[i].embedding
            worst = max(worst, float(np.abs(got - expected).max()))
            lowest = min(lowest, float(got @ expected / (np.linalg.norm(got) * np.linalg.norm(expected))))
            exported[i] = actions.Encoding(got, codes[i].steps)
        out["embeddings"] = {"largest_absolute_difference": worst, "lowest_cosine_similarity": lowest,
                             "typical_magnitude": round(float(np.mean([np.abs(codes[i].embedding).mean()
                                                                      for i in inputs])), 4)}
        # The batch sizes a reading encodes: one window, or one per window length.
        one = next(iter(inputs.values()))[None, None]
        three = np.concatenate([one, one, one])
        out["latency_ms_one_thread"] = {
            "one_window": {"torch": milliseconds(lambda: run_torch(one)), "onnx": milliseconds(lambda: run_onnx(one))},
            "three_windows": {"torch": milliseconds(lambda: run_torch(three)),
                              "onnx": milliseconds(lambda: run_onnx(three))}}

    dev = [i for i, segment in enumerate(segments) if segment.subject in dataset.DEV_SUBJECTS]
    test = [i for i, segment in enumerate(segments) if segment.subject in dataset.TEST_SUBJECTS]
    train = action_eval.actions_of(segments, dev)
    keys = ("known_recognized_correctly", "known_recognized_wrongly", "closed_set_accuracy", "unknown_auroc_other",
            "unknown_auroc_static", "false_acceptance_other", "false_acceptance_static")
    accuracy = {}
    for name, used in (("torch", codes), ("onnx", exported)):
        measured = action_eval.evaluate(encoder, used, train, test, segments)
        accuracy[name] = {key: measured[key] for key in keys}
    library = {name: action_eval.library(encoder, used, train) for name, used in (("torch", codes), ("onnx", exported))}
    differing = sum(
        (library["torch"].classify(codes[i]).state, library["torch"].classify(codes[i]).name)
        != (library["onnx"].classify(exported[i]).state, library["onnx"].classify(exported[i]).name) for i in test)
    out["held_out_person"] = {**accuracy, "segments": len(test), "readings_that_differ": differing}
    RESULTS.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
