import torch
from torch_affine_utils.transforms_3d import Ry, Rz

from miss_alignment.alignment.utils import remove_global_translation_gauge


def _projection_matrices(angles):
    r0 = Ry(-angles, zyx=True)
    r1 = Rz(torch.zeros_like(angles), zyx=True)
    return (r1 @ r0)[..., 1:3, :3]


def test_xyz_translation_projects_to_zero_update():
    projections = _projection_matrices(torch.linspace(-60, 60, 31))
    translation_zyx = torch.tensor([8.0, -3.0, 5.0])
    pure_gauge = (projections @ translation_zyx[:, None]).squeeze(-1)

    gauge_fixed = remove_global_translation_gauge(pure_gauge, projections)

    torch.testing.assert_close(
        gauge_fixed,
        torch.zeros_like(gauge_fixed),
        atol=1e-5,
        rtol=0,
    )


def test_gauge_fixed_update_is_orthogonal_to_all_xyz_translations():
    projections = _projection_matrices(torch.linspace(-57, 63, 41))
    proposed = torch.randn(41, 2)

    gauge_fixed = remove_global_translation_gauge(proposed, projections)

    design = projections.reshape(-1, 3)
    overlap = design.T @ gauge_fixed.reshape(-1)
    torch.testing.assert_close(overlap, torch.zeros(3), atol=1e-4, rtol=0)


def test_gauge_projection_is_idempotent_and_differentiable():
    projections = _projection_matrices(torch.linspace(-60, 60, 21))
    proposed = torch.randn(21, 2, requires_grad=True)

    once = remove_global_translation_gauge(proposed, projections)
    twice = remove_global_translation_gauge(once, projections)
    torch.testing.assert_close(once, twice, atol=1e-5, rtol=1e-5)

    once.square().mean().backward()
    assert proposed.grad is not None
    assert torch.isfinite(proposed.grad).all()


def test_precomputed_pseudoinverse_matches_direct_projection():
    projections = _projection_matrices(torch.linspace(-60, 60, 17))
    proposed = torch.randn(17, 2)
    pseudoinverse = torch.linalg.pinv(projections.reshape(-1, 3))

    direct = remove_global_translation_gauge(proposed, projections)
    cached = remove_global_translation_gauge(
        proposed,
        projections,
        projection_pseudoinverse=pseudoinverse,
    )

    torch.testing.assert_close(direct, cached)
