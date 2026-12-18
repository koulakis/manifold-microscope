"""Finite-difference second fundamental form and Gauss scalar curvature."""

import numpy as np
import torch

from microscope.computations_grid._curvature_geometry import tangent_geometry, validate_tensor
from microscope.computations_grid.basic import (
    crop_dim_borders,
    partial_derivatives_across_all_dims,
)
from microscope.computations_grid.curvature import validate_curvature_grid
from microscope.computations_grid.polynomial import PolynomialFit, apply_polynomial_patches, iter_polynomial_jets
from microscope.patches import iter_patches_with_halo


def _normal_geometry_from_derivatives(
    tangent: torch.Tensor,
    second_derivatives: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project aligned embedding derivatives using the existing reduced-QR frame.

    Args:
        tangent: Jacobians, shape (... f d).
        second_derivatives: Hessians on the same grid, shape (... f d d).
    """
    metric, frame, inverse_factor = tangent_geometry(tangent)
    tangent_components = torch.einsum("...ar,...aij->...rij", frame, second_derivatives)
    form = second_derivatives - torch.einsum("...ar,...rij->...aij", frame, tangent_components)
    return form, metric, inverse_factor, frame


def _normal_geometry(
    tensor: torch.Tensor,
    difference_intervals: list[float],
    return_frame: bool = False
) -> tuple[torch.Tensor, ...]:
    """Compute the normal-valued form, metric and inverse QR factor.

    Args:
        tensor: Embedding tensor, shape (s1 ... sd f).
        difference_intervals: Coordinate spacing along each of the d grid axes.
        return_frame: Also return the orthonormal tangent frame.

    Returns:
        (form, metric, inverse_factor), optionally followed by frame. With ti = si - 4, form has shape
        (t1 ... td f d d), metric and inverse_factor have shape (t1 ... td d d), and frame has shape (t1 ... td f d).
    """
    validate_tensor(tensor, difference_intervals, border=2)
    intrinsic_dim = tensor.ndim - 1
    grid_axes = set(range(intrinsic_dim))

    # J[..., a, i] is the ambient component a of the i-th tangent vector.
    tangent = partial_derivatives_across_all_dims(
        tensor, intrinsic_dim, difference_intervals
    )
    second_derivatives = partial_derivatives_across_all_dims(
        tangent, intrinsic_dim, difference_intervals
    )
    tangent = crop_dim_borders(tangent, grid_axes)

    form, metric, inverse_factor, frame = _normal_geometry_from_derivatives(tangent, second_derivatives)
    if return_frame:
        return form, metric, inverse_factor, frame
    return form, metric, inverse_factor


def second_fundamental_form(
    tensor: torch.Tensor,
    difference_intervals: list[float]
) -> torch.Tensor:
    """Estimate the normal-valued second fundamental form of a grid embedding.

    Args:
        tensor: Embedded points of shape (s1, ..., sd, ambient_features).
        difference_intervals: One coordinate spacing per grid axis.

    Returns:
        A tensor of shape (s1 - 4, ..., sd - 4, ambient_features, d, d) on the input device. ``form[..., a, i, j]`` is
        the ambient component of B(∂i, ∂j). All grid axes are cropped by two at each end; pad periodic axes first. Full
        tangent rank is required.

    The projection uses a reduced QR tangent frame with d columns. No full ambient normal basis or ambient-by-ambient
    projector is constructed.
    """
    form, _, _ = _normal_geometry(tensor, difference_intervals)
    return form


def _scalar_curvature_from_form(
    form: torch.Tensor,
    metric: torch.Tensor,
    inverse_factor: torch.Tensor,
    normalize: bool
) -> torch.Tensor:
    """Contract sectional Gauss terms without subtracting diagonal self-contributions.

    Args:
        form: Normal-valued second fundamental form, shape (... f d d).
        metric: Aligned metric, shape (... d d).
        inverse_factor: Aligned inverse QR factor, shape (... d d).
        normalize: Divide scalar curvature by d * (d - 1).
    """
    intrinsic_dim = metric.shape[-1]
    orthonormal_form = torch.einsum("...pi,...apq,...qj->...aij", inverse_factor, form, inverse_factor)
    scalar = torch.zeros_like(metric[..., 0, 0])
    for i in range(intrinsic_dim):
        for j in range(i + 1, intrinsic_dim):
            scalar = scalar + 2*(
                (orthonormal_form[..., i, i]*orthonormal_form[..., j, j]).sum(-1)
                - (orthonormal_form[..., i, j]*orthonormal_form[..., j, i]).sum(-1)
            )
    if normalize:
        scalar = scalar / (intrinsic_dim * (intrinsic_dim - 1))
    return scalar


def scalar_curvature_batch(
    tensor: torch.Tensor,
    difference_intervals: list[float],
    normalize: bool = False,
    polynomial_fit: PolynomialFit | None = None
) -> torch.Tensor:
    """Estimate extrinsic scalar curvature via the Euclidean Gauss identity.

    The sign convention matches intrinsic ``curvature.scalar_curvature_batch``:
    a radius-r sphere has positive scalar curvature d(d-1)/r². ``normalize`` divides by d(d-1), and requires d >= 2. The
    output has shape (s1 - 6, ..., sd - 6), matching the intrinsic batch function.

    For the separable sin/cos and sinh/cosh parameterizations used by the analytic manifold examples, matched
    central-difference factors cancel in the Gauss contraction. Their errors can therefore be dominated by roundoff even
    on coarse grids and grow as spacing decreases. Generic smooth embeddings retain finite-difference truncation error.

    A reduced QR tangent frame avoids normal equations for projection. Sectional Gauss terms avoid subtracting large
    diagonal self-contributions. Numerical rank loss raises a LinAlgError with a batch-grid location; near-singular
    charts can still amplify input and differentiation errors.

    Args:
        tensor: Embedding tensor, shape (s1 ... sd f).
        difference_intervals: Coordinate spacing along each of the d grid axes.
        normalize: Divide scalar curvature by d * (d - 1).
        polynomial_fit: Optional fitted embedding Jacobians/Hessians; None preserves finite differences. Polynomial
            fits and QR/Gauss contractions are streamed in query batches on the input device.

    Returns:
        Scalar-curvature tensor of shape (s1 - 6, ..., sd - 6), with the input dtype and device.
    """
    validate_tensor(tensor, difference_intervals, border=3)
    intrinsic_dim = tensor.ndim - 1
    if normalize and intrinsic_dim < 2:
        raise ValueError("Normalized scalar curvature requires intrinsic dimension at least 2.")

    if polynomial_fit is not None:
        batches = []
        for _, tangent, second_derivatives in iter_polynomial_jets(tensor, difference_intervals, polynomial_fit):
            assert second_derivatives is not None
            form, metric, inverse_factor, _ = _normal_geometry_from_derivatives(tangent, second_derivatives)
            batches.append(_scalar_curvature_from_form(form, metric, inverse_factor, normalize))
        return torch.cat(batches).reshape(*(n - 6 for n in tensor.shape[:-1]))
    form, metric, inverse_factor = _normal_geometry(tensor, difference_intervals)
    scalar = _scalar_curvature_from_form(form, metric, inverse_factor, normalize)

    # B needs two finite differences; the public curvature API keeps the
    # intrinsic method's three-point border and patch halo.
    return crop_dim_borders(scalar, set(range(intrinsic_dim)))


def scalar_curvature(
    features_on_grid: np.ndarray,
    difference_intervals: list[float],
    cyclic_dimensions: list[int],
    patch_sizes: list[int],
    normalize: bool = False,
    device: str | torch.device | None = None,
    polynomial_fit: PolynomialFit | None = None
) -> np.ndarray:
    """Estimate extrinsic scalar curvature with the intrinsic NumPy grid API.

    For periodic axes, the output retains the input length; other axes lose three points at each end. ``device=None``
    selects CUDA if available, else CPU. Patches bound the memory used by the ambient-vector-valued form.

    Args:
        features_on_grid: Embedding array, shape (s1 ... sd f).
        difference_intervals: Coordinate spacing along each of the d grid axes.
        cyclic_dimensions: Zero-based periodic grid axes.
        patch_sizes: Patch size along each of the d grid axes.
        normalize: Divide scalar curvature by d * (d - 1).
        device: Torch device; None selects CUDA when available, otherwise CPU.
        polynomial_fit: Optional fitted embedding derivatives; None keeps finite differences. Output margins are
            unchanged; fits use genuine radius-three halos and are independent of tile size.

    Returns:
        Curvature array of shape (t1, ..., td), where ti = si on cyclic axes and si - 6 otherwise; dtype matches the
        input.
    """
    if polynomial_fit is not None:
        return apply_polynomial_patches(
            features_on_grid,
            difference_intervals,
            patch_sizes,
            cyclic_dimensions,
            device,
            lambda tensor: scalar_curvature_batch(tensor, difference_intervals, normalize, polynomial_fit)
        )
    validate_curvature_grid(
        features_on_grid,
        difference_intervals,
        cyclic_dimensions,
        patch_sizes
    )
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    output_shape = tuple(
        s if i in cyclic_dimensions else s - 6
        for i, s in enumerate(features_on_grid.shape[:-1])
    )
    curvature_array = np.empty(output_shape, dtype=features_on_grid.dtype)
    for destination, patch in iter_patches_with_halo(
        features_on_grid,
        patch_sizes,
        3,
        cyclic_dimensions
    ):
        if any(stride < 0 for stride in patch.strides):
            patch = np.ascontiguousarray(patch)
        points_pt_patch = torch.from_numpy(patch).to(device)
        curvature_array[destination] = scalar_curvature_batch(
            points_pt_patch,
            difference_intervals=difference_intervals,
            normalize=normalize
        ).cpu().detach().numpy()
    return curvature_array
