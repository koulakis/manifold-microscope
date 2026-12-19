"""Optional value-only half-spacing Richardson tangents for sampled reach queries."""

import numpy as np
import torch

from microscope._grid_validation import validate_cyclic_axes, validate_integer_list


def half_spacing_queries(
    grid_shape: list[int],
    cyclic_dimensions: list[int],
    subsample_points: int | None = None
) -> np.ndarray:
    """Return original-grid indices of radius-three reach queries, in C order.

    Args:
        grid_shape: Number of original samples per parameter axis.
        cyclic_dimensions: Periodic parameter axes, which retain every boundary sample.
        subsample_points: Query stride after cropping; None selects every query.
    """
    validate_integer_list(grid_shape, "grid shape", minimum=7)
    validate_cyclic_axes(cyclic_dimensions, len(grid_shape))
    if subsample_points is not None:
        validate_integer_list([subsample_points], "subsample stride", minimum=1)
    axes = [np.arange(0 if axis in cyclic_dimensions else 3,
                      size if axis in cyclic_dimensions else size - 3, subsample_points or 1)
            for axis, size in enumerate(grid_shape)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(grid_shape))


def half_spacing_coordinates(
    grid_shape: list[int],
    cyclic_dimensions: list[int] | None = None,
    subsample_points: int | None = None
) -> np.ndarray:
    """Locate the four extra values per axis needed by half-spacing FD6.

    Args:
        grid_shape: Original grid axis sizes, each at least seven.
        cyclic_dimensions: Periodic axes; their sample indices wrap modulo the axis size.
        subsample_points: Reach query stride, applied after the three-point boundary crop.

    Returns:
        Fractional original-grid indices of shape (queries, dimensions, 4, dimensions).
        Extra offsets are (-1.5, -0.5, 0.5, 1.5) on one axis at a time. Queries use
        half_spacing_queries order. These are sample locations, not derivatives or additional reach candidates.
    """
    cyclic_dimensions = [] if cyclic_dimensions is None else cyclic_dimensions
    queries = half_spacing_queries(grid_shape, cyclic_dimensions, subsample_points)
    dimensions = len(grid_shape)
    coordinates = np.broadcast_to(queries[:, None, None], (len(queries), dimensions, 4, dimensions)).astype(float)
    for axis in range(dimensions):
        coordinates[:, axis, :, axis] += [-1.5, -0.5, 0.5, 1.5]
        if axis in cyclic_dimensions:
            coordinates[..., axis] %= grid_shape[axis]
    return coordinates


def validate_half_spacing_points(
    grid: np.ndarray,
    extra: np.ndarray,
    queries: np.ndarray
) -> None:
    """Check supplied half-spacing values against the selected reach queries.

    Args:
        grid: Original embedding grid, shape (s1, ..., sd, features).
        extra: Values at half_spacing_coordinates, shape (queries, d, 4, features).
        queries: Selected original-grid indices, shape (queries, d).
    """
    if extra.dtype not in (np.float32, np.float64):
        raise TypeError("Half-spacing reach values require float32 or float64 inputs.")
    if extra.shape != (len(queries), grid.ndim - 1, 4, grid.shape[-1]):
        raise ValueError("Half-spacing values must match (queries, dimensions, 4, features) in query order.")
    if not np.isfinite(extra).all():
        raise ValueError("Half-spacing reach values must contain only finite values.")


def refined_tangents(
    grid: np.ndarray,
    queries: np.ndarray,
    extra: np.ndarray,
    difference_intervals: list[float],
    cyclic_dimensions: list[int],
    device: str | torch.device
) -> torch.Tensor:
    """Compute FD6 Richardson tangents for one bounded query batch on the requested device.

    Args:
        grid: Original values, shape (s1, ..., sd, features), retained on the host.
        queries: Original-grid indices, shape (batch, d).
        extra: Half-integer values for this batch, shape (batch, d, 4, features).
        difference_intervals: Original physical parameter spacings.
        cyclic_dimensions: Periodic parameter axes.
        device: Torch device for the parallel derivative arithmetic.

    Returns:
        Tangents of shape (batch, features, d), using (64 * J_half - J_coarse) / 63.
        Sixth-order centered differences at h and h/2 use only value samples.
    """
    dtype = torch.float64 if grid.dtype == np.float64 or extra.dtype == np.float64 else torch.float32
    half = torch.as_tensor(np.ascontiguousarray(extra), dtype=dtype, device=device)
    result = []
    for axis, spacing in enumerate(difference_intervals):
        offsets = np.array([-3, -2, -1, 1, 2, 3])
        indices = np.broadcast_to(queries[:, None], (len(queries), 6, queries.shape[1])).copy()
        indices[..., axis] += offsets
        if axis in cyclic_dimensions:
            indices[..., axis] %= grid.shape[axis]
        coarse = torch.as_tensor(grid[tuple(indices[..., a] for a in range(queries.shape[1]))],
                                 dtype=dtype, device=device)
        one = coarse[:, 3] - coarse[:, 2]
        derivative = (45 * one - 9 * (coarse[:, 4] - coarse[:, 1]) + coarse[:, 5] - coarse[:, 0]) / (60 * spacing)
        fine = (45 * (half[:, axis, 2] - half[:, axis, 1]) - 9 * one
                + half[:, axis, 3] - half[:, axis, 0]) / (30 * spacing)
        result.append((64 * fine - derivative) / 63)
    return torch.stack(result, dim=-1)
