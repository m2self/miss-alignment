import pytest
import torch

from miss_alignment.alignment.objective import (
    evaluate_fixed_confidence_objective,
    freeze_confidence_weights,
)


def _partition(values: torch.Tensor, batch_size: int) -> list[torch.Tensor]:
    return list(values.split(batch_size))


def _linear_objective(batch_size: int) -> tuple[float, float]:
    parameter = torch.tensor(2.0, requires_grad=True)
    values = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0])
    batches = _partition(values, batch_size)

    def evaluate_batch(batch):
        scores = parameter * batch
        log_precisions = batch / 10.0
        return scores, log_precisions

    weights = freeze_confidence_weights(batches, evaluate_batch)
    objective = evaluate_fixed_confidence_objective(
        batches,
        evaluate_batch,
        weights,
    )
    return objective, parameter.grad.item()


@pytest.mark.parametrize("batch_size", [1, 7])
def test_objective_and_gradient_are_batch_partition_invariant(batch_size):
    reference_objective, reference_gradient = _linear_objective(batch_size=3)
    objective, gradient = _linear_objective(batch_size=batch_size)

    assert objective == pytest.approx(reference_objective)
    assert gradient == pytest.approx(reference_gradient)


def test_equal_confidence_reduces_to_plain_mean_score():
    parameter = torch.tensor(1.5, requires_grad=True)
    values = torch.tensor([1.0, 2.0, 6.0, 11.0])
    batches = _partition(values, 3)

    def evaluate_batch(batch):
        return parameter * batch, torch.zeros_like(batch)

    weights = freeze_confidence_weights(batches, evaluate_batch)
    objective = evaluate_fixed_confidence_objective(
        batches,
        evaluate_batch,
        weights,
    )

    assert objective == pytest.approx((parameter.detach() * values).mean().item())
    assert parameter.grad.item() == pytest.approx(values.mean().item())
    torch.testing.assert_close(
        torch.cat(weights),
        torch.full_like(values, 1 / values.numel()),
    )


def test_confidence_is_frozen_across_objective_evaluations():
    parameter = torch.tensor(0.5, requires_grad=True)
    values = torch.tensor([1.0, 2.0, 4.0])
    batches = [values]

    def evaluate_batch(batch):
        return parameter * batch, parameter * batch

    weights = freeze_confidence_weights(batches, evaluate_batch)
    expected_weights = torch.softmax(parameter.detach() * values, dim=0)

    with torch.no_grad():
        parameter.fill_(2.0)
    evaluate_fixed_confidence_objective(batches, evaluate_batch, weights)

    torch.testing.assert_close(weights[0], expected_weights)
    expected_gradient = (expected_weights * values).sum()
    assert parameter.grad.item() == pytest.approx(expected_gradient.item())


def test_autograd_matches_finite_difference_for_fixed_weights():
    values = torch.tensor([-2.0, -0.5, 1.0, 3.0])
    batches = _partition(values, 3)
    parameter = torch.tensor(0.4, requires_grad=True)

    def evaluate_batch(batch):
        return (parameter - batch).square(), batch / 3.0

    weights = freeze_confidence_weights(batches, evaluate_batch)
    evaluate_fixed_confidence_objective(batches, evaluate_batch, weights)
    autograd_gradient = parameter.grad.item()

    def objective_at(value: float) -> float:
        probe = torch.tensor(value)

        def evaluate_probe(batch):
            return (probe - batch).square(), batch / 3.0

        return evaluate_fixed_confidence_objective(
            batches,
            evaluate_probe,
            weights,
            backward=False,
        )

    epsilon = 1e-3
    finite_difference = (
        objective_at(parameter.item() + epsilon)
        - objective_at(parameter.item() - epsilon)
    ) / (2 * epsilon)

    assert autograd_gradient == pytest.approx(finite_difference, rel=1e-3, abs=1e-4)


def test_lbfgs_solution_is_batch_partition_invariant():
    targets = torch.tensor([-2.0, -0.5, 1.0, 3.0, 7.0, 9.0, 12.0])

    def solve(batch_size):
        parameter = torch.tensor(0.0, requires_grad=True)
        batches = _partition(targets, batch_size)

        def evaluate_batch(batch):
            return (parameter - batch).square(), batch / 10.0

        weights = freeze_confidence_weights(batches, evaluate_batch)
        optimizer = torch.optim.LBFGS(
            [parameter],
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            value = evaluate_fixed_confidence_objective(
                batches,
                evaluate_batch,
                weights,
            )
            return torch.tensor(value)

        optimizer.step(closure)
        return parameter.detach().item()

    solutions = [solve(batch_size) for batch_size in (1, 3, 7)]
    assert solutions[0] == pytest.approx(solutions[1], abs=1e-5)
    assert solutions[0] == pytest.approx(solutions[2], abs=1e-5)


@pytest.mark.parametrize(
    "log_precision",
    [float("inf"), float("-inf"), float("nan")],
)
def test_freeze_confidence_rejects_nonfinite_logits(log_precision):
    parameter = torch.tensor(1.0, requires_grad=True)

    def evaluate_batch(batch):
        return parameter * batch, torch.full_like(batch, log_precision)

    with pytest.raises(ValueError, match="must be finite"):
        freeze_confidence_weights([torch.tensor([1.0])], evaluate_batch)


def test_freeze_confidence_rejects_nonpositive_temperature():
    def evaluate_batch(batch):
        return batch, torch.zeros_like(batch)

    with pytest.raises(ValueError, match="greater than zero"):
        freeze_confidence_weights(
            [torch.tensor([1.0])],
            evaluate_batch,
            temperature=0.0,
        )
