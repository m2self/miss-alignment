"""Confidence-weighted alignment objectives.

L-BFGS line search assumes that every closure evaluates one fixed scalar
function.  Confidence therefore has to be frozen before ``optimizer.step``;
recomputing it inside the closure would change the objective between line-search
probes even if gradients through confidence were detached.
"""

from collections.abc import Callable, Sequence

import torch

BatchEvaluator = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def freeze_confidence_weights(
    batches: Sequence[torch.Tensor],
    evaluate_batch: BatchEvaluator,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """Compute one globally normalized, detached weight per sub-volume.

    The stable softmax is equivalent to normalizing ``exp(log_precision)`` at
    temperature 1, while avoiding overflow for large logits.  Returned batches
    preserve the input partitioning but together sum to one.
    """
    if not batches:
        raise ValueError("At least one batch is required to evaluate alignment")
    if temperature <= 0:
        raise ValueError("confidence temperature must be greater than zero")

    logits = []
    batch_sizes = []
    with torch.no_grad():
        for batch in batches:
            scores, log_precisions = evaluate_batch(batch)
            scores = scores.reshape(-1)
            log_precisions = log_precisions.reshape(-1)
            if scores.shape != log_precisions.shape:
                raise ValueError(
                    "Scores and log-precisions must contain the same number "
                    "of elements"
                )
            if not torch.isfinite(log_precisions).all():
                raise ValueError("Log-precisions must be finite")
            logits.append(log_precisions.detach())
            batch_sizes.append(log_precisions.numel())

    all_logits = torch.cat(logits) / temperature
    all_weights = torch.softmax(all_logits, dim=0)
    return tuple(all_weights.split(batch_sizes))


def evaluate_fixed_confidence_objective(
    batches: Sequence[torch.Tensor],
    evaluate_batch: BatchEvaluator,
    weight_batches: Sequence[torch.Tensor],
    *,
    backward: bool = True,
) -> float:
    """Evaluate a fixed confidence-weighted score batch by batch.

    Graphs are released after each optional backward pass, so memory use remains
    bounded by one reconstruction batch.  Because weights are fixed and globally
    normalized, the reported scalar and accumulated gradient are the exact same
    objective and are independent of batch partitioning.
    """
    if len(batches) != len(weight_batches) or not batches:
        raise ValueError("Batches and confidence weights must be non-empty and align")

    total_weight = torch.stack([weights.sum() for weights in weight_batches]).sum()
    if not torch.isfinite(total_weight) or not torch.isclose(
        total_weight,
        torch.ones_like(total_weight),
        atol=1e-6,
        rtol=1e-6,
    ):
        raise ValueError("Frozen confidence weights must be finite and sum to one")

    objective = torch.zeros_like(total_weight)
    for batch, weights in zip(batches, weight_batches):
        scores, _ = evaluate_batch(batch)
        scores = scores.reshape(-1)
        if scores.shape != weights.shape:
            raise ValueError(
                "Scores and frozen weights must contain the same number of elements"
            )

        batch_objective = (scores * weights).sum()
        if backward:
            batch_objective.backward()
        objective += batch_objective.detach()

    if not torch.isfinite(objective):
        raise ValueError(f"Alignment objective must be finite, got {objective.item()}")
    return objective.item()
