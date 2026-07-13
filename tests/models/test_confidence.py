import pytest
import torch

from miss_alignment.models import Compact3DConvNet, MissAlignment
from miss_alignment.models.models import TripletMarginRankingLoss


def test_bounded_confidence_cannot_explode():
    model = MissAlignment(
        confidence_mode="bounded",
        confidence_floor=0.05,
    )
    with torch.no_grad():
        model.net.log_precision_head.weight.zero_()
        model.net.log_precision_head.bias.fill_(100.0)

    _, log_confidence = model(torch.randn(2, 1, 16, 16, 16))
    confidence = log_confidence.exp()

    assert torch.all(confidence <= 1.0)
    assert torch.all(confidence >= 0.05)
    assert torch.isfinite(confidence).all()


def test_bounded_objective_has_no_infinite_confidence_direction():
    criterion = TripletMarginRankingLoss(
        margin=0.5,
        confidence_mode="bounded",
        confidence_floor=0.05,
        confidence_target=0.5,
        confidence_coverage_weight=0.1,
        confidence_entropy_weight=0.01,
    )
    # The ranking margin is already satisfied, so only confidence
    # regularization distinguishes these cases.
    scores = torch.tensor([[0.0, 10.0, 0.0]])
    labels = torch.tensor([[1, -1, 1]])
    target_confidence = torch.full((1, 3), 0.5).log()
    saturated_confidence = torch.full((1, 3), 1 - 1e-6).log()

    _, target_reg = criterion(scores, target_confidence, labels)
    _, saturated_reg = criterion(scores, saturated_confidence, labels)

    assert saturated_reg > target_reg


def test_confidence_head_does_not_distort_shared_score_features():
    network = Compact3DConvNet()
    _, confidence_logits = network(torch.randn(2, 1, 16, 16, 16))

    confidence_logits.sum().backward()

    assert network.log_precision_head.weight.grad is not None
    assert network.log_precision_head.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in network.conv.parameters())
    assert all(parameter.grad is None for parameter in network.features.parameters())


@pytest.mark.parametrize(
    ("floor", "target"),
    [(-0.1, 0.5), (1.0, 1.0), (0.6, 0.5), (0.1, 1.1)],
)
def test_bounded_confidence_rejects_invalid_budget(floor, target):
    with pytest.raises(ValueError):
        TripletMarginRankingLoss(
            confidence_mode="bounded",
            confidence_floor=floor,
            confidence_target=target,
        )
