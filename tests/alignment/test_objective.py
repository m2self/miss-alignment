import pytest
import torch

from miss_alignment.alignment.objective import backward_confidence_weighted_mean


def test_confidence_weighted_mean_matches_value_and_gradient_across_batches():
    parameter = torch.tensor(2.0, requires_grad=True)
    batches = [torch.tensor([1.0, 3.0]), torch.tensor([5.0])]
    precisions = {
        1.0: 1.0,
        3.0: 2.0,
        5.0: 4.0,
    }
    call_count = 0

    def evaluate_batch(batch):
        nonlocal call_count
        call_count += 1
        scores = parameter * batch
        precision = torch.tensor([precisions[value.item()] for value in batch])
        return scores, precision.log()

    objective = backward_confidence_weighted_mean(batches, evaluate_batch)

    expected_mean = (1.0 * 1.0 + 3.0 * 2.0 + 5.0 * 4.0) / (1.0 + 2.0 + 4.0)
    assert objective == pytest.approx(2.0 * expected_mean)
    assert parameter.grad.item() == pytest.approx(expected_mean)
    assert call_count == 2 * len(batches)


def test_confidence_weights_are_detached_from_alignment_gradient():
    parameter = torch.tensor(0.5, requires_grad=True)
    batches = [torch.tensor([1.0, 2.0])]

    def evaluate_batch(batch):
        scores = parameter * batch
        log_precisions = parameter * batch
        return scores, log_precisions

    backward_confidence_weighted_mean(batches, evaluate_batch)

    detached_precisions = (parameter.detach() * batches[0]).exp()
    expected_gradient = (batches[0] * detached_precisions).sum() / (
        detached_precisions.sum()
    )
    assert parameter.grad.item() == pytest.approx(expected_gradient.item())


@pytest.mark.parametrize(
    "log_precision",
    [float("inf"), float("-inf"), float("nan")],
)
def test_confidence_weighted_mean_rejects_nonfinite_precision(log_precision):
    parameter = torch.tensor(1.0, requires_grad=True)

    def evaluate_batch(batch):
        return parameter * batch, torch.full_like(batch, log_precision)

    with pytest.raises(ValueError, match="finite and positive"):
        backward_confidence_weighted_mean([torch.tensor([1.0])], evaluate_batch)
