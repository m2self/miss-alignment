import json
from pathlib import Path

import pytest
import torch

from miss_alignment.validation import recovery as recovery_module
from miss_alignment.validation.recovery import (
    MacroConvergenceTracker,
    evaluate_recovery_checkpoints,
    generate_held_out_perturbation,
    normalized_recovery_error,
    select_best_recovery_checkpoint,
)


def test_held_out_perturbation_is_deterministic_centered_and_physical():
    angles = torch.linspace(-60, 60, 61)
    first = generate_held_out_perturbation(angles, 12.0, seed=7)
    second = generate_held_out_perturbation(angles, 12.0, seed=7)
    different = generate_held_out_perturbation(angles, 12.0, seed=8)

    torch.testing.assert_close(first, second)
    assert not torch.allclose(first, different)
    torch.testing.assert_close(first.mean(dim=0), torch.zeros(2), atol=1e-6, rtol=0)
    assert first.square().mean().sqrt().item() == pytest.approx(12.0)


def test_normalized_recovery_error_has_interpretable_endpoints():
    reference = torch.zeros(5, 2)
    perturbation = torch.tensor(
        [[-2.0, 1.0], [-1.0, 0.5], [0.0, 0.0], [1.0, -0.5], [2.0, -1.0]]
    )
    perturbed = reference + perturbation

    assert normalized_recovery_error(reference, perturbed, reference) == 0.0
    assert normalized_recovery_error(reference, perturbed, perturbed) == pytest.approx(
        1.0
    )
    halfway = reference + 0.5 * perturbation
    assert normalized_recovery_error(reference, perturbed, halfway) == pytest.approx(
        0.5
    )


def test_checkpoint_selection_uses_recovery_and_tolerates_one_failure():
    checkpoints = [Path("a.ckpt"), Path("b.ckpt"), Path("c.ckpt")]
    errors = {"a.ckpt": 0.8, "b.ckpt": 0.3}

    def evaluate(path):
        if path.name == "c.ckpt":
            raise RuntimeError("synthetic failure")
        return errors[path.name]

    best, results = select_best_recovery_checkpoint(checkpoints, evaluate)

    assert best == Path("b.ckpt")
    assert len(results) == 3
    assert results[-1]["recovery_error"] == float("inf")
    assert "synthetic failure" in results[-1]["failure"]


def test_persisted_recovery_report_uses_valid_json_for_failed_candidate(
    tmp_path,
    monkeypatch,
):
    def fake_evaluate(path, *_args, **_kwargs):
        if path.name == "bad.ckpt":
            raise RuntimeError("bad checkpoint")
        return 0.25

    monkeypatch.setattr(
        recovery_module,
        "evaluate_checkpoint_recovery",
        fake_evaluate,
    )
    output = tmp_path / "recovery.json"
    selected, error = evaluate_recovery_checkpoints(
        checkpoint_paths=[Path("good.ckpt"), Path("bad.ckpt")],
        tilt_series_paths=[],
        output_path=output,
    )

    report = json.loads(output.read_text())
    assert selected == Path("good.ckpt")
    assert error == 0.25
    assert report["candidates"][1]["recovery_error"] is None


def test_macro_convergence_requires_good_stable_recovery_and_small_updates():
    tracker = MacroConvergenceTracker(
        min_iterations=3,
        patience=2,
        max_update_angstrom=0.5,
        max_recovery_error=0.4,
        min_recovery_improvement=0.02,
    )

    assert not tracker.update(1, update_angstrom=2.0, recovery_error=0.8)
    assert not tracker.update(2, update_angstrom=0.4, recovery_error=0.39)
    assert not tracker.update(3, update_angstrom=0.4, recovery_error=0.38)
    assert tracker.update(4, update_angstrom=0.3, recovery_error=0.375)


def test_macro_convergence_patience_resets_when_alignment_moves_again():
    tracker = MacroConvergenceTracker(min_iterations=1, patience=2)

    assert not tracker.update(1, update_angstrom=0.1, recovery_error=0.2)
    assert not tracker.update(2, update_angstrom=0.1, recovery_error=0.2)
    assert not tracker.update(3, update_angstrom=2.0, recovery_error=0.2)
    assert not tracker.update(4, update_angstrom=0.1, recovery_error=0.2)
    assert tracker.update(5, update_angstrom=0.1, recovery_error=0.2)
