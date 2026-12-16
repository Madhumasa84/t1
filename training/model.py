"""ST-GCN++ for fine-tuning: the network of src/home_tower/stgcn.py with the same parameter names, so a checkpoint
trained here loads in Home Tower unchanged (tests/test_training.py holds the two together), plus what training adds:
loading MMAction2 and PYSKL checkpoints, freezing all or part of the backbone, a projection for the contrastive loss
and a style head. Nothing here imports Home Tower: this directory runs on its own on Kaggle.
"""

import hashlib
from pathlib import Path

import torch
from torch import nn

NUM_JOINTS, IN_CHANNELS, CLIP_LEN, SOURCE_HZ, EMBEDDING = 17, 3, 100, 30.0, 256
BLOCKS = 10
LEVEL_CHANNELS = {level: 64 if level <= 4 else 128 if level <= 7 else 256 for level in range(1, BLOCKS + 1)}


class CheckpointError(ValueError):
    """A checkpoint this network can't load faithfully."""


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

    def forward(self, x, levels=()):
        """The last block's output (N, M, C, T', V). With levels, also the pooled output (N, C_level) of those
        blocks (1-based) for the first person, which the style head reads."""
        n, m, t, v, c = x.shape
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        x = self.data_bn(x.view(n * m, v * c, t))
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, c, t, v)
        pooled = []
        for index, block in enumerate(self.gcn, start=1):
            x = block(x)
            if index in levels:
                pooled.append(x.reshape((n, m) + x.shape[1:])[:, 0].mean(dim=(2, 3)))
        x = x.reshape((n, m) + x.shape[1:])
        return (x, pooled) if levels else x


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

    def embed(self, x, levels=()):
        """The embedding, and with levels the pooled features of those blocks for the style head."""
        if not levels:
            return self.forward(x)
        out, pooled = self.backbone(x, levels)
        return out[:, 0].mean(dim=(2, 3)), pooled

    def logits(self, x):
        """Class scores as GCNHead gives them: every person pooled, then averaged over people."""
        return self.cls_head.fc(self.backbone(x).mean(dim=(3, 4)).mean(dim=1))


def read_state(path):
    """A checkpoint's state dict with MMAction2's names, and the file's SHA-256. PYSKL names the classifier
    cls_head.fc_cls; MMAction2 and Home Tower name it cls_head.fc. Tensors only are loaded (weights_only)."""
    data = Path(path).read_bytes()
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    state = loaded.get("state_dict", loaded) if isinstance(loaded, dict) else None
    if not isinstance(state, dict):
        raise CheckpointError(f"{path} holds no state dict")
    state = {key.replace("cls_head.fc_cls.", "cls_head.fc."): value for key, value in state.items()}
    graph, norm = state.get("backbone.gcn.0.gcn.A"), state.get("backbone.data_bn.weight")
    if graph is None or tuple(graph.shape[1:]) != (NUM_JOINTS, NUM_JOINTS):
        raise CheckpointError(f"{path} is not a 17-joint ST-GCN++ checkpoint (a 25-joint 3D one can't be used)")
    if norm is None or tuple(norm.shape) != (IN_CHANNELS * NUM_JOINTS,):
        raise CheckpointError(f"{path} expects other input than x, y and confidence for 17 joints")
    return state, hashlib.sha256(data).hexdigest()


def load_pretrained(path, classes=None):
    """The network with a checkpoint's backbone, every backbone parameter matched by name and shape. The classifier
    is the checkpoint's when classes is None or equal to its size, and otherwise a new one for classes labels."""
    state, digest = read_state(path)
    pretrained_classes = state["cls_head.fc.weight"].shape[0]
    model = STGCNPP(classes or pretrained_classes)
    backbone = {key: value for key, value in state.items() if key.startswith("backbone.")}
    expected = {key: value for key, value in model.state_dict().items() if key.startswith("backbone.")}
    wrong = sorted(set(expected) ^ set(backbone)) + sorted(
        key for key in set(expected) & set(backbone) if expected[key].shape != backbone[key].shape)
    if wrong:
        raise CheckpointError(f"{path} differs from ST-GCN++ in {wrong[:4]}")
    if model.cls_head.fc.weight.shape[0] == pretrained_classes:
        model.load_state_dict(state, strict=True)
    else:
        model.backbone.load_state_dict({key[len("backbone."):]: value for key, value in backbone.items()}, strict=True)
    return model, digest


def set_trainable(model, mode, blocks=3):
    """Choose what learns. "frozen": the classifier only. "partial": also the last `blocks` backbone blocks.
    "full": everything. Returns the names of frozen backbone modules, for keep_frozen_eval."""
    if mode not in ("frozen", "partial", "full"):
        raise ValueError(f"Unknown mode {mode!r}")
    first_trained = {"frozen": BLOCKS + 1, "partial": BLOCKS - blocks + 1, "full": 1}[mode]
    frozen = []
    for parameter in model.backbone.data_bn.parameters():
        parameter.requires_grad = mode == "full"
    if mode != "full":
        frozen.append(model.backbone.data_bn)
    for index, block in enumerate(model.backbone.gcn, start=1):
        for parameter in block.parameters():
            parameter.requires_grad = index >= first_trained
        if index < first_trained:
            frozen.append(block)
    for parameter in model.cls_head.parameters():
        parameter.requires_grad = True
    return frozen


def keep_frozen_eval(frozen):
    """Frozen blocks stay in eval mode while the rest trains, so their batch-norm statistics don't drift from the
    checkpoint's. Call after every model.train()."""
    for module in frozen:
        module.eval()


class Projection(nn.Module):
    """The contrastive loss's projection. It is used in training only: Home Tower compares the 256-number embedding
    itself, which is what the episodic loss trains directly."""

    def __init__(self, width=128):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(EMBEDDING, EMBEDDING), nn.ReLU(), nn.Linear(EMBEDDING, width))

    def forward(self, embedding):
        return nn.functional.normalize(self.layers(embedding), dim=1)


class StyleHead(nn.Module):
    """How an action was performed, as a unit vector: read from pooled backbone features at several depths together
    with the action's label, so that the same vector space is conditioned on which action it was. The backbone's
    features are detached: style never changes what the action embedding learns."""

    def __init__(self, actions, levels=(4, 7, 10), width=32, action_width=32):
        super().__init__()
        self.levels = tuple(levels)
        self.action = nn.Embedding(actions, action_width)
        features = sum(LEVEL_CHANNELS[level] for level in self.levels)
        self.layers = nn.Sequential(nn.Linear(features + action_width, 256), nn.ReLU(), nn.Linear(256, width))

    def forward(self, pooled, actions):
        features = torch.cat([level.detach() for level in pooled] + [self.action(actions)], dim=1)
        return nn.functional.normalize(self.layers(features), dim=1)


def product_state(model):
    """The state dict Home Tower's stgcn.load_model accepts: the backbone and classifier only."""
    return {key: value.detach().cpu() for key, value in model.state_dict().items()
            if key.startswith(("backbone.", "cls_head.fc."))}
