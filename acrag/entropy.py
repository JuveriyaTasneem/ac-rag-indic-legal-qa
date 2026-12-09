"""Length-normalized predictive entropy (paper Section 4.2).

U(q) tells the router how unsure the model is before it sees any passage. It is
the mean per-token Shannon entropy of the draft, divided by ln(V_norm), where
V_norm is the number of candidate tokens we normalize over (default 32). The
value is comparable across queries of different length and can exceed 1.0 when
the draft is flatter than the uniform-over-V_norm reference.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, Sequence

if TYPE_CHECKING:  # torch is optional for the mock / metric-only path
    import torch


def length_normalized_entropy(
    logits: "torch.Tensor",
    vocab_norm: int = 32,
    ignore_index: int | None = None,
) -> float:
    """Mean per-token entropy of a draft, normalized by ln(vocab_norm).

    Args:
        logits: (seq_len, vocab_size) float tensor of next-token logits.
        vocab_norm: reference vocabulary size for the normalization.
        ignore_index: optional token ids to skip (e.g. prompt positions).

    Returns:
        A scalar uncertainty score. Low (~0.2) means a confident draft.
    """
    import torch.nn.functional as F

    if logits.ndim != 2:
        raise ValueError(f"expected (seq_len, vocab) logits, got {tuple(logits.shape)}")
    if logits.shape[0] == 0:
        return 0.0

    logp = F.log_softmax(logits.float(), dim=-1)
    ent = -(logp.exp() * logp).sum(dim=-1)
    if ignore_index is not None:
        ent = ent[ent != ignore_index]
        if ent.numel() == 0:
            return 0.0
    return float(ent.mean().item()) / math.log(vocab_norm)


def entropy_from_probs(
    probs: Sequence[Sequence[float]] | Iterable[Sequence[float]],
    vocab_norm: int = 32,
) -> float:
    """Same score from explicit probability rows (useful for logging and tests)."""
    rows = [list(r) for r in probs]
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        s = sum(row)
        if s <= 0:
            continue
        total += -sum((p / s) * math.log(p / s) for p in row if p > 0)
    return total / len(rows) / math.log(vocab_norm)
