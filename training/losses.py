"""The training losses: supervised contrastive learning and few-shot episodes, both on unit vectors."""

import torch
from torch.nn import functional as F


def supervised_contrastive(vectors, labels, temperature=.1, groups=None):
    """SupCon (Khosla et al. 2020): every vector is pulled towards the others with its label and pushed from the
    rest. vectors (N, D) are unit length; with two views of each clip, pass both views with the labels repeated.
    With groups, a vector is compared only with those of its own group (style: the same action by other people).
    Vectors without any positive in the batch are left out. Returns 0 when no vector has a positive."""
    similarity = vectors @ vectors.T / temperature
    self_mask = torch.eye(len(vectors), dtype=torch.bool, device=vectors.device)
    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    excluded = self_mask if groups is None else self_mask | (groups[:, None] != groups[None, :])
    similarity = similarity.masked_fill(excluded, float("-inf"))
    log_probability = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    counts = positives.sum(dim=1)
    has = counts > 0
    if not has.any():
        return vectors.sum() * 0
    per_vector = -(log_probability.masked_fill(~positives, 0).sum(dim=1)[has] / counts[has])
    return per_vector.mean()


def episode(embeddings, labels, shots, temperature=.1):
    """A few-shot episode within a batch, as Home Tower uses the embedding: the first `shots` clips of each label
    are its demonstrations, their mean direction is the action's prototype, and every other clip must be nearest, by
    cosine, to its own action's prototype. Returns (loss, accuracy); (0, nan) when the batch has no queries."""
    vectors = F.normalize(embeddings, dim=1)
    classes = torch.unique(labels)
    support = torch.zeros(len(labels), dtype=torch.bool, device=labels.device)
    prototypes = []
    for label in classes:
        members = torch.nonzero(labels == label).flatten()
        support[members[:shots]] = True
        prototypes.append(F.normalize(vectors[members[:shots]].mean(dim=0), dim=0))
    queries = ~support
    if not queries.any():
        return embeddings.sum() * 0, float("nan")
    scores = vectors[queries] @ torch.stack(prototypes).T / temperature
    target = torch.searchsorted(classes, labels[queries])
    return F.cross_entropy(scores, target), float((scores.argmax(dim=1) == target).float().mean())
