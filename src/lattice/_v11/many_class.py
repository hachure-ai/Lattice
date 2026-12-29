"""Mixed-radix label embeddings and balanced hierarchical inference."""

import torch
from torch import Tensor

from .._model.class_partition import group_bounds, mixed_radix_bases, mixed_radix_digit

NATIVE_CLASSES = 10


def digit_embedding(embedding, y: Tensor, classes: int) -> Tensor:
    """Average the label embeddings before the interleaved column/row stack."""
    bases = mixed_radix_bases(classes, NATIVE_CLASSES)
    codes = torch.stack([mixed_radix_digit(y, i, bases) for i in range(len(bases))])
    return embedding(codes).mean(0)


def embed_targets(block, y, train_size=None, classes=None):
    """Encode support labels with the row or ICL block's own weights."""
    if block.y_emb is None:
        labels = block.y_lin(y.unsqueeze(-1))
    elif classes is None:
        labels = block.y_emb(y)
    else:
        labels = digit_embedding(block.y_emb, y, classes)
    if train_size is not None:
        valid = torch.arange(y.size(-1), device=y.device) < train_size[..., None]
        labels = labels.masked_fill(~valid[..., None], 0)
    return labels


def hierarchical_logits(icl, rows: Tensor, labels: Tensor, classes: int) -> Tensor:
    """Use the same group order, node temperature and log smoothing as 1.0."""

    def predict(context, query, y, k):
        bounds = group_bounds(k, NATIVE_CLASSES)
        groups = len(bounds) - 1
        if groups == 1:
            targets = y
            width = k
        else:
            targets = torch.bucketize(y.contiguous(), y.new_tensor(bounds[1:-1]), right=True)
            width = groups

        # The ICL block adds embeddings in place. Keep the original rows for children.
        logits = icl(x=torch.cat((context, query), dim=1), y=targets)
        probs = (logits[..., :width].float() / 0.9).softmax(-1)
        if groups == 1:
            return probs

        # Class permutations give different support counts in each member.
        children = []
        for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            members = []
            for r, q, labels_i, mask in zip(context, query, y, targets == i):
                local = predict(r[mask][None], q[None], (labels_i[mask] - lo)[None], hi - lo)
                members.append(local)
            children.append(probs[..., i : i + 1] * torch.cat(members))
        return torch.cat(children, dim=-1)

    n = labels.size(1)
    return (predict(rows[:, :n], rows[:, n:], labels, classes) + 1e-6).log()
