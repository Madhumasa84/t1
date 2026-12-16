"""Optional ST-GCN++ skeleton encoder: MMAction2's model in plain PyTorch, for action embeddings on CPU.

The network is MMAction2's `STGCN` backbone with gcn_adaptive='init', gcn_with_res=True and tcn_type='mstcn', and its
`GCNHead` (config stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d). Parameter names match MMAction2's, so its
checkpoint loads directly, and only if every name and shape matches. That checkpoint was trained on NTU60 with HRNet's
17 COCO keypoints, which is YOLO11n-pose's layout and order, so joints map one to one and none are discarded. The 3D NTU
checkpoints use the 25-joint Kinect layout and are refused.

Preprocessing follows the checkpoint's test pipeline: PreNormalize2D (x and y in half-frames of NTU60's 1920 x 1080
picture), joint confidence as the third channel, UniformSampleFrames(clip_len=100) (a short sequence is looped, a long
one sampled), and FormatGCNInput(num_person=2) (a zero second person). Unlike that pipeline, the person is first moved
to the middle of the picture and scaled to PERSON_HEIGHT, so where they stand in the room and how far from the camera
never enter the embedding. NTU60 was filmed at 30 frames a second, so a window is first resampled onto a 30 Hz grid,
never across a gap longer than motion.fill_gap allows (the same as motion.read_steps).
"""

import hashlib
import importlib.util
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__:
    from . import motion
    from .actions import NEURAL, Encoding, cosine_distance
else:
    import motion
    from actions import NEURAL, Encoding, cosine_distance

CHECKPOINT = "stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221228-86e1e77a.pth"
CHECKPOINT_URL = ("https://download.openmmlab.com/mmaction/v1.0/skeleton/stgcnpp/"
                  "stgcnpp_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/" + CHECKPOINT)
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[3] / "weights" / "stgcnpp" / CHECKPOINT
# SHA-256 of checkpoints whose layout and preprocessing this module reproduces.
KNOWN_CHECKPOINTS = {"86e1e77a7b27dd53c6ccc1600a4cc3c321ec8e04d17f25a41fbbb7896026945a": "ntu60-xsub-2d-joint"}
NUM_JOINTS, IN_CHANNELS, CLIP_LEN, SOURCE_HZ, EMBEDDING = 17, 3, 100, 30.0, 256
SOURCE_SIZE = (1920, 1080)  # NTU60's picture: one pixel is 1/960 across and 1/540 down in the network's units
# The height the person's box is given, in half-pictures. Chosen on development subjects 1-3 with the encoder's other
# settings (checks/stage13_actions/README.md): .7 to .9 did equally well, as shown or larger did worse.
PERSON_HEIGHT = .8
# Windows put through the network at once. On a CPU more is no faster (about 40 ms a window from 8 on) and every
# window more takes about 11 MB while the pass runs; a stream never gives this many at once.
MAX_BATCH = 16
NTU60 = ("drink water", "eat meal", "brush teeth", "brush hair", "drop", "pick up", "throw", "sit down", "stand up",
         "clapping", "reading", "writing", "tear up paper", "put on jacket", "take off jacket", "put on a shoe",
         "take off a shoe", "put on glasses", "take off glasses", "put on a hat", "take off a hat", "cheer up",
         "hand waving", "kicking something", "reach into pocket", "hopping", "jump up", "phone call",
         "play with phone", "type on a keyboard", "point to something", "take a selfie", "check time", "rub two hands",
         "nod head", "shake head", "wipe face", "salute", "put palms together", "cross hands in front",
         "sneeze or cough", "staggering", "falling down", "headache", "chest pain", "back pain", "neck pain",
         "nausea", "fan self", "punch or slap", "kick someone", "push someone", "pat someone's back",
         "point at someone", "hug", "give something", "touch someone's pocket", "shake hands", "walk towards",
         "walk apart")


class CheckpointError(ValueError):
    """A checkpoint that this module can't load faithfully."""


class UnitTCN(nn.Module):
    def __init__(self, channels_in, channels_out, kernel_size=9, stride=1, dilation=1, norm=True):
        super().__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(channels_in, channels_out, (kernel_size, 1), padding=(pad, 0), stride=(stride, 1),
                              dilation=(dilation, 1))
        self.bn = nn.BatchNorm2d(channels_out) if norm else nn.Identity()

    def forward(self, x):
        return self.bn(self.conv(x))


class MSTCN(nn.Module):
    """Multi-scale temporal convolution: dilations 1 to 4, a max pool and a 1x1 branch."""

    def __init__(self, channels_in, channels_out, stride=1):
        super().__init__()
        config = ((3, 1), (3, 2), (3, 3), (3, 4), ("max", 3), "1x1")
        mid = channels_out // len(config)
        first = channels_out - mid * (len(config) - 1)
        branches = []
        for index, kind in enumerate(config):
            width = first if index == 0 else mid
            if kind == "1x1":
                branches.append(nn.Conv2d(channels_in, width, 1, stride=(stride, 1)))
            elif kind[0] == "max":
                branches.append(nn.Sequential(nn.Conv2d(channels_in, width, 1), nn.BatchNorm2d(width), nn.ReLU(),
                                              nn.MaxPool2d((kind[1], 1), stride=(stride, 1), padding=(1, 0))))
            else:
                branches.append(nn.Sequential(nn.Conv2d(channels_in, width, 1), nn.BatchNorm2d(width), nn.ReLU(),
                                              UnitTCN(width, width, kind[0], stride, kind[1], norm=False)))
        self.branches = nn.ModuleList(branches)
        total = mid * (len(config) - 1) + first
        self.transform = nn.Sequential(nn.BatchNorm2d(total), nn.ReLU(), nn.Conv2d(total, channels_out, 1))
        self.bn = nn.BatchNorm2d(channels_out)

    def forward(self, x):
        return self.bn(self.transform(torch.cat([branch(x) for branch in self.branches], dim=1)))


class UnitGCN(nn.Module):
    """Graph convolution with a learned adjacency initialised from the skeleton (adaptive='init') and a residual."""

    def __init__(self, channels_in, channels_out, subsets=3):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(subsets, NUM_JOINTS, NUM_JOINTS))
        self.conv = nn.Conv2d(channels_in, channels_out * subsets, 1)
        self.bn = nn.BatchNorm2d(channels_out)
        self.down = (nn.Sequential(nn.Conv2d(channels_in, channels_out, 1), nn.BatchNorm2d(channels_out))
                     if channels_in != channels_out else nn.Identity())
        self.act = nn.ReLU()

    def forward(self, x):
        n, _, t, v = x.shape
        subsets = self.A.shape[0]
        res = self.down(x)
        x = self.conv(x).view(n, subsets, -1, t, v)
        # MMAction2's einsum('nkctv,kvw->nctw') as one matrix product, which every ONNX runtime supports.
        x = x.permute(0, 2, 3, 1, 4).reshape(n, x.shape[2], t, subsets * v) @ self.A.reshape(subsets * v, -1)
        return self.act(self.bn(x) + res)


class Block(nn.Module):
    def __init__(self, channels_in, channels_out, stride=1, residual=True):
        super().__init__()
        self.gcn = UnitGCN(channels_in, channels_out)
        self.tcn = MSTCN(channels_out, channels_out, stride)
        self.relu = nn.ReLU()
        self.residual_kind = "none" if not residual else (
            "identity" if channels_in == channels_out and stride == 1 else "conv")
        if self.residual_kind == "conv":
            self.residual = UnitTCN(channels_in, channels_out, kernel_size=1, stride=stride)

    def forward(self, x):
        out = self.tcn(self.gcn(x))
        if self.residual_kind == "identity":
            out = out + x
        elif self.residual_kind == "conv":
            out = out + self.residual(x)
        return self.relu(out)


class Backbone(nn.Module):
    def __init__(self, base=64, stages=10, inflate=(5, 8), down=(5, 8)):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(IN_CHANNELS * NUM_JOINTS)
        blocks = [Block(IN_CHANNELS, base, residual=False)]
        channels, inflated = base, 0
        for stage in range(2, stages + 1):
            inflated += stage in inflate
            out = base * 2 ** inflated
            blocks.append(Block(channels, out, stride=1 + (stage in down)))
            channels = out
        self.gcn = nn.ModuleList(blocks)

    def forward(self, x):
        n, m, t, v, c = x.shape
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = self.data_bn(x.view(n * m, v * c, t))
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, c, t, v)
        for block in self.gcn:
            x = block(x)
        return x.reshape((n, m) + x.shape[1:])


class Head(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.fc = nn.Linear(EMBEDDING, classes)


class STGCNPP(nn.Module):
    """forward(x) takes (N, M, T, V, C) skeletons and returns the first person's pooled 256-number embedding."""

    def __init__(self, classes=60):
        super().__init__()
        self.backbone = Backbone()
        self.cls_head = Head(classes)

    def forward(self, x):
        return self.backbone(x)[:, 0].mean(dim=(2, 3))

    def logits(self, x):
        """Class scores as GCNHead gives them: every person pooled, then averaged over people."""
        return self.cls_head.fc(self.backbone(x).mean(dim=(3, 4)).mean(dim=1))


def check_layout(state):
    """Refuse a state dict whose skeleton or input channels differ from YOLO's 17 joints with x, y and confidence."""
    graph = state.get("backbone.gcn.0.gcn.A")
    if graph is None or graph.ndim != 3:
        raise CheckpointError("Not an ST-GCN++ checkpoint with an adaptive graph (backbone.gcn.0.gcn.A is missing)")
    if tuple(graph.shape[1:]) != (NUM_JOINTS, NUM_JOINTS):
        raise CheckpointError(f"The checkpoint's skeleton has {graph.shape[1]} joints; YOLO11n-pose gives 17 COCO "
                              "joints. A 25-joint NTU (Kinect) checkpoint can't be used with 2D COCO poses.")
    norm = state.get("backbone.data_bn.weight")
    if norm is None or tuple(norm.shape) != (IN_CHANNELS * NUM_JOINTS,):
        raise CheckpointError("The checkpoint expects other input channels than x, y and confidence for 17 joints "
                              "(a bone or motion checkpoint, or a 3D one)")
    head = state.get("cls_head.fc.weight")
    if head is None or head.shape[1] != EMBEDDING:
        raise CheckpointError("The checkpoint's classifier doesn't take a 256-number embedding")
    return head.shape[0]


def load_model(path=DEFAULT_WEIGHTS, allow_unknown=False):
    """The model and the checkpoint's SHA-256. Loads tensors only (weights_only), and only a checkpoint whose hash is
    known unless allow_unknown, whose layout matches YOLO's joints, and whose every parameter name and shape match."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest not in KNOWN_CHECKPOINTS and not allow_unknown:
        raise CheckpointError(f"Unknown checkpoint {Path(path).name} (SHA-256 {digest[:12]}); expected {CHECKPOINT}")
    loaded = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    state = loaded.get("state_dict", loaded) if isinstance(loaded, dict) else None
    if not isinstance(state, dict):
        raise CheckpointError("The checkpoint holds no state dict")
    model = STGCNPP(check_layout(state))
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    wrong = sorted(key for key in set(expected) & set(state) if tuple(expected[key].shape) != tuple(state[key].shape))
    if missing or unexpected or wrong:
        raise CheckpointError(f"Parameters differ from ST-GCN++: missing {missing[:3]}, unexpected {unexpected[:3]}, "
                              f"wrong shape {wrong[:3]}")
    model.load_state_dict(state, strict=True)
    return model.eval(), digest


def prepare(window, start=None, end=None):
    """(CLIP_LEN, 17, 3) network input for one person from a window, or None without any pose in it. The person's
    median mid-hip point is put at the picture's centre and their median box height scaled to PERSON_HEIGHT, both
    over the whole window, so movement within the window is kept and the camera's framing is not."""
    if len(window.times) < 2:
        return None
    grid = motion.grid_for(window, SOURCE_HZ, start, end)
    gap = motion.fill_gap(window.times)
    joints = motion.resample(window.times, window.joints, grid, gap)
    posed = np.isfinite(joints).all(axis=(1, 2))
    if posed.sum() < 2:
        return None
    boxes = motion.resample(window.times, window.boxes, grid, gap)[posed]
    centre = np.median(joints[posed][:, [motion.L_HIP, motion.R_HIP], :2].mean(axis=1), axis=0)
    tall = float(np.median(boxes[:, 3] - boxes[:, 1]))
    if not tall > 0:
        return None
    scale = PERSON_HEIGHT * (SOURCE_SIZE[1] / 2) / tall  # pixels of NTU60's picture for one of this frame's
    out = np.zeros((len(grid), NUM_JOINTS, IN_CHANNELS), dtype=np.float32)
    out[posed, :, 0] = (joints[posed, :, 0] - centre[0]) * scale / (SOURCE_SIZE[0] / 2)
    out[posed, :, 1] = (joints[posed, :, 1] - centre[1]) * scale / (SOURCE_SIZE[1] / 2)
    out[posed, :, 2] = joints[posed, :, 2]
    steps = len(out)
    # UniformSampleFrames in test mode, without its random offsets: loop a short sequence, spread over a long one.
    indices = np.arange(CLIP_LEN) % steps if steps < CLIP_LEN else (np.arange(CLIP_LEN) * steps) // CLIP_LEN
    return out[indices]


def batch(inputs, people=1):
    """Stack prepared inputs into (N, people, T, V, C); people=2 adds the zero second person of FormatGCNInput."""
    x = torch.from_numpy(np.stack(inputs))[:, None]
    if people == 2:
        x = torch.cat([x, torch.zeros_like(x)], dim=1)
    return x


class NeuralEncoder:
    """Approach C: ST-GCN++ embeddings, compared by cosine distance. Readability and stillness still come from
    motion.py, so every encoder separates insufficient evidence the same way."""
    name, threshold, gate, spread, rounding = NEURAL, .138, .7, False, 1.0  # chosen as for actions.FeatureEncoder
    nearest = 3

    def __init__(self, model, digest):
        self.model = model
        self.digest = digest
        # 2: the person centred and scaled before the network; 3: gaps bridged by the camera's own frame rate
        self.version = f"3+{digest[:8]}"

    @property
    def key(self):
        return f"{self.name}/{self.version}"

    @classmethod
    def load(cls, path=DEFAULT_WEIGHTS, allow_unknown=False):
        return cls(*load_model(path, allow_unknown))

    def encode(self, window, start=None, end=None):
        return self.encode_many([(window, start, end)])[0]

    def encode_many(self, items):
        results, inputs, slots = [], [], []
        for window, start, end in items:
            steps = motion.read_steps(window, start=start, end=end)
            prepared = prepare(window, start, end) if steps is not None and \
                steps.readable_share >= motion.MIN_READABLE_SHARE else None
            results.append(Encoding(None, steps))
            if prepared is not None:
                inputs.append(prepared)
                slots.append(len(results) - 1)
        if inputs:
            with torch.inference_mode():
                embeddings = np.concatenate([self.model(batch(inputs[first:first + MAX_BATCH])).numpy()
                                             for first in range(0, len(inputs), MAX_BATCH)]).astype(np.float64)
            for slot, embedding in zip(slots, embeddings):
                results[slot].embedding = embedding
        return results

    distance = staticmethod(cosine_distance)

    def details(self):
        return {"checkpoint": CHECKPOINT, "sha256": self.digest, "layout": "coco-17", "clip_len": CLIP_LEN,
                "source_hz": SOURCE_HZ, "embedding": EMBEDDING, "person_height": PERSON_HEIGHT,
                "nearest": self.nearest}

    def classify(self, window, start=None, end=None, top=5):
        """NTU60's own top classes for a window, with probabilities: a check that joints and preprocessing match."""
        prepared = prepare(window, start, end)
        if prepared is None:
            return []
        with torch.inference_mode():
            probabilities = torch.softmax(self.model.logits(batch([prepared], people=2)), dim=1)[0]
        best = torch.topk(probabilities, top)
        return [(NTU60[index], round(float(value), 3)) for value, index in zip(best.values, best.indices)]


def load_encoder(path=DEFAULT_WEIGHTS):
    """The neural encoder, or (None, why) when its checkpoint is missing or can't be used."""
    try:
        return NeuralEncoder.load(path), None
    except FileNotFoundError:
        return None, f"ST-GCN++ checkpoint not found at {path}"
    except CheckpointError as error:
        return None, str(error)


def export_onnx(model, path):
    """Write the embedding network as ONNX taking (N, 1, CLIP_LEN, 17, 3) skeletons. Needs the optional onnx package,
    which Home Tower itself does not install."""
    if importlib.util.find_spec("onnx") is None:
        raise RuntimeError("ONNX export needs the onnx package (pip install onnx); inference does not")
    example = torch.zeros(1, 1, CLIP_LEN, NUM_JOINTS, IN_CHANNELS)
    torch.onnx.export(model, (example,), str(path), input_names=["skeleton"], output_names=["embedding"],
                      dynamic_axes={"skeleton": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    return Path(path)
