"""Confidence-weighted alignment objectives.

The alignment optimizer evaluates a tomogram in batches to keep the
reconstruction graph small.  This module implements the paper's global
confidence-weighted mean while still back-propagating one batch at a time.
"""

from collections.abc import Callable, Sequence

import torch


def backward_confidence_weighted_mean(
    batches: Sequence[torch.Tensor],
    evaluate_batch: Callable[
        [torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ],
) -> float:
    """Evaluate and back-propagate a global confidence-weighted mean.

    Confidence is treated as a detached attention weight.  A first, no-gradient
    pass records one weight per sub-volume and the global denominator.  A second
    pass reconstructs each batch with gradients enabled and back-propagates its
    normalized contribution immediately.  The two-pass evaluation avoids
    retaining every reconstruction graph in memory and ensures that the loss
    reported to L-BFGS has the same normalization as the accumulated gradient.

    Parameters
    ----------
    batches : sequence of torch.Tensor
        Reusable batch descriptors, normally batches of reconstruction positions.
    evaluate_batch : callable
        Function returning ``(scores, log_precisions)`` for one batch.

    Returns
    -------
    float
        The global confidence-weighted mean score.
    """
    if not batches:
        raise ValueError("At least one batch is required to evaluate alignment")

    precision_batches = []
    with torch.no_grad():
        for batch in batches:
            scores, log_precisions = evaluate_batch(batch)
            scores = scores.reshape(-1)
            precisions = log_precisions.reshape(-1).exp()
            if scores.shape != precisions.shape:
                raise ValueError(
                    "Scores and log-precisions must contain the same number "
                    "of elements"
                )
            precision_batches.append(precisions.detach())

    total_precision = torch.stack(
        [precisions.sum() for precisions in precision_batches]
    ).sum()
    if not torch.isfinite(total_precision) or total_precision <= 0:
        raise ValueError(
            f"Total precision must be finite and positive, got "
            f"{total_precision.item()}"
        )

    total_weighted_score = torch.zeros_like(total_precision)
    for batch, precisions in zip(batches, precision_batches):
        scores, _ = evaluate_batch(batch)
        scores = scores.reshape(-1)
        if scores.shape != precisions.shape:
            raise ValueError(
                "Scores and cached precisions must contain the same number "
                "of elements"
            )

        weighted_score = (scores * precisions).sum()
        (weighted_score / total_precision).backward()
        total_weighted_score += weighted_score.detach()

    objective = total_weighted_score / total_precision
    if not torch.isfinite(objective):
        raise ValueError(f"Alignment objective must be finite, got {objective.item()}")
    return objective.item()
