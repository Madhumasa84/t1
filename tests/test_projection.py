import numpy as np
import pytest

torch = pytest.importorskip("torch")
from home_tower import projection  # noqa: E402


def features(seed=0, per=12):
    """Two actions by three people: the action moves dimension 0, the person dimension 1, the rest is noise."""
    rng = np.random.default_rng(seed)
    rows, action, person = [], [], []
    for a in range(2):
        for p in range(3):
            for _ in range(per):
                row = rng.normal(0, .3, 16)
                row[0] += 3 * a
                row[1] += 2 * p
                rows.append(row)
                action.append(a)
                person.append(p)
    return np.array(rows), action, person


def test_heads_are_unit_length_and_separate_their_own_labels():
    x, action, person = features()
    heads = projection.train(x, action, person, seed=0, epochs=150)
    action_z, style_z = projection.project(heads, x)
    assert action_z.shape == style_z.shape == (len(x), projection.OUTPUT)
    assert np.allclose(np.linalg.norm(action_z, axis=1), 1, atol=1e-5)
    test, a_test, p_test = features(seed=1, per=4)
    a_z, s_z = projection.project(heads, test)

    def nearest_centroid(train_z, labels, test_z, test_labels):
        centroids = {c: train_z[np.array(labels) == c].mean(axis=0) for c in set(labels)}
        guesses = [max(centroids, key=lambda c: float(z @ centroids[c])) for z in test_z]
        return np.mean(np.array(guesses) == np.array(test_labels))

    assert nearest_centroid(action_z, action, a_z, a_test) == 1.0
    assert nearest_centroid(style_z, person, s_z, p_test) > .8


def test_contrastive_loss_falls_when_classes_gather():
    labels = torch.tensor([0, 0, 1, 1])
    apart = torch.nn.functional.normalize(torch.tensor([[1., 0], [0, 1], [1, 0], [0, 1]]), dim=1)
    together = torch.nn.functional.normalize(torch.tensor([[1., 0], [1, .1], [0, 1], [.1, 1]]), dim=1)
    assert projection.supervised_contrastive(together, labels) < projection.supervised_contrastive(apart, labels)
    nobody_to_compare = torch.zeros(4, dtype=torch.bool)[:, None] & torch.zeros(4, dtype=torch.bool)[None, :]
    assert float(projection.supervised_contrastive(together, labels, nobody_to_compare)) == 0.0
