import pytest
import torch

from miss_alignment.models.models import ListwiseSeverityRankingLoss


def test_listwise_loss_accepts_monotonic_physical_scores():
    criterion = ListwiseSeverityRankingLoss(
        margin_per_angstrom=0.05,
        precision_reg_weight=0.0,
    )
    severity = torch.tensor([[0.0, 5.0, 10.0, 20.0]])
    scores = severity * 0.05
    log_precision = torch.zeros_like(scores)

    ranking_loss, _ = criterion(scores, log_precision, severity)

    assert ranking_loss.item() == pytest.approx(0.0, abs=1e-7)


def test_listwise_loss_penalizes_reversed_energy_landscape():
    criterion = ListwiseSeverityRankingLoss(
        margin_per_angstrom=0.05,
        precision_reg_weight=0.0,
    )
    severity = torch.tensor([[0.0, 5.0, 10.0, 20.0]])
    reversed_scores = -severity * 0.05

    ranking_loss, _ = criterion(
        reversed_scores,
        torch.zeros_like(reversed_scores),
        severity,
    )

    assert ranking_loss.item() > 0


def test_listwise_margin_scales_with_physical_error_gap():
    criterion = ListwiseSeverityRankingLoss(
        margin_per_angstrom=0.1,
        precision_reg_weight=0.0,
    )
    scores = torch.zeros(1, 3)
    severity = torch.tensor([[0.0, 1.0, 10.0]])

    ranking_loss, _ = criterion(scores, torch.zeros_like(scores), severity)

    expected_pair_margins = torch.tensor([0.1, 1.0, 0.9])
    assert ranking_loss.item() == pytest.approx(expected_pair_margins.mean().item())


def test_listwise_loss_requires_strictly_ordered_severity():
    criterion = ListwiseSeverityRankingLoss()
    with pytest.raises(ValueError, match="strictly increasing"):
        criterion(
            torch.zeros(1, 3),
            torch.zeros(1, 3),
            torch.tensor([[0.0, 2.0, 2.0]]),
        )
