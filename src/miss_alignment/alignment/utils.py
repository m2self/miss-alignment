"""Utility functions for tilt-series alignment."""

import torch
from miss_alignment.data.shift_generation import project_shifts_3d_to_2d


def project_volume_shift_to_image_alignment(
    shift_3d: torch.Tensor,  # (3, )  zyx shift
    projection_matrices: torch.Tensor,  # (n_tilts, 2, 3)
) -> torch.Tensor:  # (n_tilts, 2)  yx shift
    """Project a 3D volume shift to 2D image alignment shifts.

    Takes a single 3D shift vector and projects it to 2D shifts for each tilt image
    using the tilt-series projection geometry.

    Parameters
    ----------
    shift_3d : torch.Tensor
        3D shift vector with shape (3,) in ZYX order
    projection_matrices : torch.Tensor
        Projection matrices for each tilt with shape (n_tilts, 2, 3)

    Returns
    -------
    torch.Tensor
        2D shifts for each tilt with shape (n_tilts, 2) in YX order
    """
    n_tilts = projection_matrices.shape[0]
    shift_3d = shift_3d.repeat(n_tilts, 1)

    shifts_2d = project_shifts_3d_to_2d(shift_3d, projection_matrices)
    return shifts_2d


def remove_global_translation_gauge(
    shifts_2d: torch.Tensor,
    projection_matrices: torch.Tensor,
    projection_pseudoinverse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Remove the component induced by an arbitrary global 3D translation.

    A global ZYX volume translation projects to one YX shift in every tilt but
    does not change relative alignment.  This function projects a proposed
    update onto the orthogonal complement of that three-dimensional gauge
    subspace.  The operation is linear and differentiable with respect to the
    shifts.

    Parameters
    ----------
    shifts_2d : torch.Tensor
        Per-tilt YX updates with shape ``(n_tilts, 2)``.
    projection_matrices : torch.Tensor
        Per-tilt projection matrices with shape ``(n_tilts, 2, 3)``.
    projection_pseudoinverse : torch.Tensor, optional
        Precomputed pseudoinverse of the flattened projection matrices. Passing
        it avoids recomputing a constant matrix in every optimizer closure.
    """
    if shifts_2d.ndim != 2 or shifts_2d.shape[-1] != 2:
        raise ValueError("shifts_2d must have shape (n_tilts, 2)")
    if projection_matrices.shape != (shifts_2d.shape[0], 2, 3):
        raise ValueError("projection_matrices must have shape (n_tilts, 2, 3)")

    design = projection_matrices.reshape(-1, 3)
    if projection_pseudoinverse is None:
        projection_pseudoinverse = torch.linalg.pinv(design)
    if projection_pseudoinverse.shape != (3, design.shape[0]):
        raise ValueError("projection_pseudoinverse has an incompatible shape")

    flattened = shifts_2d.reshape(-1)
    translation_3d = projection_pseudoinverse @ flattened
    gauge_component = design @ translation_3d
    return (flattened - gauge_component).reshape_as(shifts_2d)
