"""Ground-truth-free perturbation-recovery validation.

The current alignment acts as a local reference, not as claimed ground truth.
Known held-out perturbations are applied and a checkpoint is evaluated by how
well short alignment optimization returns to that reference.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from warpylib import TiltSeries
from warpylib.tilt_series.reconstruct_volume import preprocess_tilt_data

from miss_alignment.alignment.optimize_global import optimize_shifts
from miss_alignment.alignment.tilt_series import generate_position_grid
from miss_alignment.data.io import TiltSeriesData
from miss_alignment.models import MissAlignment


def generate_held_out_perturbation(
    angles: torch.Tensor,
    amplitude_angstrom: float,
    seed: int,
) -> torch.Tensor:
    """Create deterministic sinusoidal plus contiguous-block 2D corruption.

    These families are deliberately different from the trajectory, iid jitter,
    single outlier, and fracture generators used for training.
    """
    if angles.ndim != 1 or angles.numel() < 3:
        raise ValueError("Recovery validation needs at least three tilt angles")
    if amplitude_angstrom <= 0:
        raise ValueError("amplitude_angstrom must be greater than zero")

    generator = torch.Generator(device=angles.device)
    generator.manual_seed(seed)
    angle_min = angles.min()
    angle_range = (angles.max() - angle_min).clamp_min(1e-6)
    phase = (angles - angle_min) / angle_range

    random_phase = torch.rand(2, generator=generator, device=angles.device) * 2
    y = torch.sin(2 * torch.pi * (phase + random_phase[0]))
    x = torch.sin(3 * torch.pi * (phase + random_phase[1]))
    perturbation = 0.65 * torch.stack([y, x], dim=-1)

    block_length = max(2, angles.numel() // 10)
    max_start = angles.numel() - block_length
    block_start = int(
        torch.randint(
            low=0,
            high=max_start + 1,
            size=(1,),
            generator=generator,
            device=angles.device,
        ).item()
    )
    block_vector = torch.rand(
        2,
        generator=generator,
        device=angles.device,
    ) * 2 - 1
    perturbation[block_start : block_start + block_length] += 0.35 * block_vector

    perturbation -= perturbation.mean(dim=0, keepdim=True)
    rms = perturbation.square().mean().sqrt().clamp_min(1e-6)
    return perturbation * (amplitude_angstrom / rms)


def normalized_recovery_error(
    reference_offsets: torch.Tensor,
    perturbed_offsets: torch.Tensor,
    recovered_offsets: torch.Tensor,
) -> float:
    """Return residual RMS divided by the applied perturbation RMS.

    Per-axis means are removed to make the metric invariant to the unconstrained
    global 2D origin. Zero means perfect recovery; one means no recovery.
    """
    if not (
        reference_offsets.shape
        == perturbed_offsets.shape
        == recovered_offsets.shape
    ):
        raise ValueError("Reference, perturbed, and recovered offsets must match")
    if reference_offsets.ndim != 2 or reference_offsets.shape[-1] != 2:
        raise ValueError("Offsets must have shape (n_tilts, 2)")

    applied = perturbed_offsets - reference_offsets
    residual = recovered_offsets - reference_offsets
    applied -= applied.mean(dim=0, keepdim=True)
    residual -= residual.mean(dim=0, keepdim=True)
    denominator = applied.square().mean().sqrt()
    if denominator <= 0:
        raise ValueError("Applied perturbation must have non-zero magnitude")
    return (residual.square().mean().sqrt() / denominator).item()


def _subsample_positions(positions: torch.Tensor, max_patches: int) -> torch.Tensor:
    if max_patches <= 0:
        raise ValueError("max_patches must be greater than zero")
    if positions.shape[0] <= max_patches:
        return positions
    indices = torch.linspace(
        0,
        positions.shape[0] - 1,
        max_patches,
    ).round().long()
    return positions[indices]


def evaluate_checkpoint_recovery(
    checkpoint_path: Path,
    tilt_series_paths: Sequence[Path],
    *,
    patch_size: int,
    patch_overlap: float,
    batch_size: int,
    max_patches: int,
    downsample: int,
    apply_ctf: bool,
    amplitude_angstrom: float,
    seed: int,
    device: str | torch.device,
) -> float:
    """Evaluate one checkpoint on a small deterministic recovery benchmark."""
    model = MissAlignment.load_from_checkpoint(checkpoint_path, map_location="cpu")
    if hasattr(model.net, "_orig_mod"):
        model.net = model.net._orig_mod

    errors = []
    for index, path in enumerate(tilt_series_paths):
        data = TiltSeriesData(xml_metadata_path=path)
        tilt_series, images, pixel_size = data.load_metadata_and_stack(
            downsample=downsample
        )
        images = preprocess_tilt_data(
            tilt_data=images,
            normalize=True,
            invert=False,
            subvolume_size=patch_size,
        )
        positions = generate_position_grid(
            volume_dimensions_physical=tilt_series.volume_dimensions_physical,
            pixel_size=pixel_size,
            patch_size=patch_size,
            patch_overlap=patch_overlap,
        )
        positions = _subsample_positions(positions, max_patches=max_patches)

        reference = torch.stack(
            [
                tilt_series.tilt_axis_offset_y.clone(),
                tilt_series.tilt_axis_offset_x.clone(),
            ],
            dim=-1,
        )
        perturbation = generate_held_out_perturbation(
            angles=tilt_series.angles,
            amplitude_angstrom=amplitude_angstrom,
            seed=seed + index,
        )
        perturbed = reference + perturbation
        tilt_series.tilt_axis_offset_y = perturbed[:, 0]
        tilt_series.tilt_axis_offset_x = perturbed[:, 1]

        recovered, losses = optimize_shifts(
            model=model,
            tilt_series=tilt_series,
            images=images,
            pixel_size=pixel_size,
            positions=positions,
            setting="global",
            patch_size=patch_size,
            batch_size=batch_size,
            apply_ctf=apply_ctf,
            device=device,
            max_retries=1,
        )
        if not losses or not torch.isfinite(torch.tensor(losses[-1])):
            errors.append(float("inf"))
            continue

        recovered_offsets = torch.stack(
            [
                recovered.tilt_axis_offset_y,
                recovered.tilt_axis_offset_x,
            ],
            dim=-1,
        )
        errors.append(
            normalized_recovery_error(
                reference_offsets=reference.cpu(),
                perturbed_offsets=perturbed.cpu(),
                recovered_offsets=recovered_offsets.cpu(),
            )
        )

    return float(torch.tensor(errors).mean())


def select_best_recovery_checkpoint(
    checkpoint_paths: Sequence[Path],
    evaluate: Callable[[Path], float],
) -> tuple[Path, list[dict]]:
    """Evaluate candidates and select the lowest finite recovery error."""
    if not checkpoint_paths:
        raise ValueError("At least one recovery-validation checkpoint is required")

    results = []
    for path in checkpoint_paths:
        try:
            error = float(evaluate(path))
            failure = None
        except Exception as exc:  # keep other checkpoint candidates usable
            error = float("inf")
            failure = f"{type(exc).__name__}: {exc}"
        results.append(
            {
                "checkpoint": str(path),
                "recovery_error": error,
                "failure": failure,
            }
        )

    finite = [
        result
        for result in results
        if torch.isfinite(torch.tensor(result["recovery_error"]))
    ]
    if not finite:
        raise RuntimeError("Every perturbation-recovery checkpoint evaluation failed")
    best = min(finite, key=lambda result: result["recovery_error"])
    return Path(best["checkpoint"]), results


def evaluate_recovery_checkpoints(
    checkpoint_paths: Sequence[Path],
    tilt_series_paths: Sequence[Path],
    output_path: Path,
    **evaluation_kwargs,
) -> tuple[Path, float]:
    """Evaluate, persist, and return the selected checkpoint and metric."""
    best_path, results = select_best_recovery_checkpoint(
        checkpoint_paths,
        lambda checkpoint: evaluate_checkpoint_recovery(
            checkpoint,
            tilt_series_paths,
            **evaluation_kwargs,
        ),
    )
    best_error = next(
        result["recovery_error"]
        for result in results
        if result["checkpoint"] == str(best_path)
    )
    serializable_results = [
        {
            **result,
            "recovery_error": (
                result["recovery_error"]
                if torch.isfinite(torch.tensor(result["recovery_error"]))
                else None
            ),
        }
        for result in results
    ]
    output_path.write_text(
        json.dumps(
            {
                "selected_checkpoint": str(best_path),
                "selected_recovery_error": best_error,
                "candidates": serializable_results,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return best_path, best_error


def snapshot_global_offsets(paths: Sequence[Path]) -> dict[str, torch.Tensor]:
    """Read global y/x offsets without loading tilt stacks."""
    snapshots = {}
    for path in paths:
        tilt_series = TiltSeries(path)
        snapshots[path.name] = torch.stack(
            [tilt_series.tilt_axis_offset_y, tilt_series.tilt_axis_offset_x],
            dim=-1,
        ).cpu()
    return snapshots


def median_alignment_update_angstrom(
    before: dict[str, torch.Tensor],
    paths_after: Sequence[Path],
) -> float:
    """Calculate the median per-series RMS global-shift update."""
    updates = []
    for path in paths_after:
        if path.name not in before:
            continue
        tilt_series = TiltSeries(path)
        after = torch.stack(
            [tilt_series.tilt_axis_offset_y, tilt_series.tilt_axis_offset_x],
            dim=-1,
        ).cpu()
        delta = after - before[path.name]
        delta -= delta.mean(dim=0, keepdim=True)
        updates.append(delta.square().mean().sqrt())
    if not updates:
        raise ValueError("No matching tilt series were available for convergence")
    return torch.stack(updates).median().item()


@dataclass
class MacroConvergenceTracker:
    """Stop after recovery is good and both recovery and shifts have plateaued."""

    min_iterations: int = 3
    patience: int = 2
    max_update_angstrom: float = 0.5
    max_recovery_error: float = 0.5
    min_recovery_improvement: float = 0.01
    _previous_recovery_error: float | None = None
    _plateau_count: int = 0

    def update(
        self,
        iteration: int,
        update_angstrom: float,
        recovery_error: float,
    ) -> bool:
        """Return ``True`` when all convergence criteria meet patience."""
        if self.min_iterations < 1 or self.patience < 1:
            raise ValueError("min_iterations and patience must be positive")

        recovery_plateaued = (
            self._previous_recovery_error is not None
            and abs(self._previous_recovery_error - recovery_error)
            < self.min_recovery_improvement
        )
        criteria_met = (
            iteration >= self.min_iterations
            and update_angstrom <= self.max_update_angstrom
            and recovery_error <= self.max_recovery_error
            and recovery_plateaued
        )
        self._plateau_count = self._plateau_count + 1 if criteria_met else 0
        self._previous_recovery_error = recovery_error
        return self._plateau_count >= self.patience
