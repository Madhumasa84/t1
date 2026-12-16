"""ST-GCN++ adapter tests. They never download weights: checkpoints are made here from random initialisation."""

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from home_tower import actions, motion, stgcn  # noqa: E402
from skeletons import squat, wave, window  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return stgcn.STGCNPP().eval()


def save(tmp_path, state, name="checkpoint.pth"):
    path = tmp_path / name
    torch.save({"state_dict": state, "meta": {"epoch": 1}}, path)
    return path


def test_unknown_checkpoint_is_refused_unless_allowed(tmp_path, model):
    path = save(tmp_path, model.state_dict())
    with pytest.raises(stgcn.CheckpointError, match="Unknown checkpoint"):
        stgcn.load_model(path)
    loaded, digest = stgcn.load_model(path, allow_unknown=True)
    x = torch.randn(2, 1, stgcn.CLIP_LEN, 17, 3)
    with torch.inference_mode():
        assert torch.allclose(loaded(x), model(x), atol=1e-6)
    assert len(digest) == 64


def test_a_25_joint_or_bone_checkpoint_is_never_loaded(tmp_path, model):
    state = dict(model.state_dict())
    kinect = dict(state, **{"backbone.gcn.0.gcn.A": torch.zeros(3, 25, 25)})
    with pytest.raises(stgcn.CheckpointError, match="25 joints"):
        stgcn.load_model(save(tmp_path, kinect, "kinect.pth"), allow_unknown=True)
    three_d = dict(state, **{"backbone.data_bn.weight": torch.zeros(4 * 17)})
    with pytest.raises(stgcn.CheckpointError, match="input channels"):
        stgcn.load_model(save(tmp_path, three_d, "3d.pth"), allow_unknown=True)
    renamed = {key.replace("backbone.gcn.9.", "backbone.gcn.x."): value for key, value in state.items()}
    with pytest.raises(stgcn.CheckpointError, match="Parameters differ"):
        stgcn.load_model(save(tmp_path, renamed, "renamed.pth"), allow_unknown=True)


def test_checkpoint_with_code_is_refused(tmp_path):
    path = tmp_path / "pickled.pth"
    torch.save({"state_dict": {"x": object()}}, path)  # anything but tensors needs full unpickling
    with pytest.raises(pickle.UnpicklingError):
        stgcn.load_model(path, allow_unknown=True)


def test_graph_product_matches_the_reference_einsum(model):
    gcn = model.backbone.gcn[0].gcn
    x = torch.randn(2, 3, 8, 17)
    with torch.inference_mode():
        out = gcn(x)
        n, _, t, v = x.shape
        y = gcn.conv(x).view(n, gcn.A.shape[0], -1, t, v)
        reference = gcn.act(gcn.bn(torch.einsum("nkctv,kvw->nctw", y, gcn.A).contiguous()) + gcn.down(x))
    assert torch.allclose(out, reference, atol=1e-5)


def test_prepare_normalizes_by_frame_and_resamples_to_100_steps():
    clip = window(wave, 2.0, hz=4.0)  # a live-like rate
    prepared = stgcn.prepare(clip)
    assert prepared.shape == (stgcn.CLIP_LEN, 17, 3) and prepared.dtype == np.float32
    assert np.abs(prepared[..., :2]).max() <= 1.0
    assert np.allclose(prepared[..., 2], .9)
    hidden = window(wave, 2.0)
    hidden.joints[:] = np.nan
    assert stgcn.prepare(hidden) is None


def test_second_person_slot_does_not_change_the_first_persons_embedding(model):
    x = torch.from_numpy(stgcn.prepare(window(squat, 2.0)))[None, None]
    with torch.inference_mode():
        alone = model(x)
        padded = model(torch.cat([x, torch.zeros_like(x)], dim=1))
    assert torch.allclose(alone, padded, atol=1e-5)


def test_encoder_reads_and_rejects_like_the_others(model):
    encoder = stgcn.NeuralEncoder(model, "0" * 64)
    clips = [window(wave, 2.0), window(squat, 2.0)]
    hidden = window(wave, 2.0)
    hidden.joints[:, :, 2] = 0.0
    encodings = encoder.encode_many([(clip, None, None) for clip in clips + [hidden]])
    assert encodings[0].embedding.shape == (stgcn.EMBEDDING,)
    assert encodings[2].embedding is None  # unreadable: never encoded
    library = actions.build_library(encoder, {1: "wave", 2: "squat"},
                                    [(1, clips[0], 1), (2, clips[1], 2)])
    assert library.classify(encodings[2]).state == actions.INSUFFICIENT
    assert library.classify(encoder.encode(window(wave, 2.0))).name == "wave"
    assert encoder.details()["layout"] == "coco-17" and encoder.key.startswith(actions.NEURAL)


def test_many_windows_go_through_the_network_a_few_at_a_time(model, monkeypatch):
    """However many windows are asked for at once, the network's memory is that of MAX_BATCH of them."""
    given = []

    def counted(x):
        given.append(len(x))
        return model(x)

    clips = [window(movement, 2.0, speed=speed) for movement in (wave, squat) for speed in (.8, 1.0, 1.3)][:5]
    hidden = window(wave, 2.0)
    hidden.joints[:, :, 2] = 0.0
    one_by_one = [stgcn.NeuralEncoder(model, "0" * 64).encode(clip).embedding for clip in clips]
    monkeypatch.setattr(stgcn, "MAX_BATCH", 2)
    together = stgcn.NeuralEncoder(counted, "0" * 64).encode_many(
        [(clip, None, None) for clip in clips[:2] + [hidden] + clips[2:]])
    assert given == [2, 2, 1]
    assert together[2].embedding is None and len(together) == 6
    for alone, encoding in zip(one_by_one, together[:2] + together[3:]):
        assert np.allclose(alone, encoding.embedding, atol=1e-5)


def test_missing_weights_report_why(tmp_path):
    encoder, why = stgcn.load_encoder(tmp_path / "absent.pth")
    assert encoder is None and "not found" in why


def test_onnx_export_needs_its_optional_package(tmp_path, model, monkeypatch):
    monkeypatch.setattr(stgcn.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="onnx"):
        stgcn.export_onnx(model, tmp_path / "model.onnx")


def test_motion_steps_are_shared_with_the_feature_encoder(model):
    clip = window(wave, 2.0)
    neural = stgcn.NeuralEncoder(model, "0" * 64).encode(clip).steps
    features = actions.FeatureEncoder().encode(clip).steps
    assert np.array_equal(neural.readable, features.readable)
    assert motion.energy(neural) == motion.energy(features)
