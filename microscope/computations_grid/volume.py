import numpy as np
import torch

from microscope.computations_grid.basic import riemannian_metric
from microscope.computations_grid.polynomial import PolynomialFit, apply_polynomial_patches
from microscope.patches import extract_patches, stack_patches


def volume_element_batch(
    features_on_grid: torch.Tensor,
    difference_intervals: list[float],
    polynomial_fit: PolynomialFit | None = None
) -> torch.Tensor:
    """Estimate sqrt(det(g)) from central finite differences.

    Args:
        features_on_grid: Tensor of shape (s1, ..., sk, features).
        difference_intervals: One coordinate spacing per grid axis.
        polynomial_fit: Optional polynomial tangents; None keeps central differences. Polynomial mode crops three
            points per grid axis instead of one.

    Returns:
        A tensor of shape (s1 - 2, ..., sk - 2) on the input device. All grid axes are cropped; pad periodic axes first.
        With polynomial_fit, each si becomes si - 6 instead.
    """
    metric = riemannian_metric(features_on_grid, difference_intervals, polynomial_fit)

    return torch.sqrt(torch.linalg.det(metric))


def volume_element(
    features_on_grid: np.ndarray,
    difference_intervals: list[float],
    cyclic_dimensions: list[int],
    patch_sizes: list[int],
    device: str | torch.device | None = None,
    polynomial_fit: PolynomialFit | None = None
) -> np.ndarray:
    """Estimate the volume element of a NumPy grid in patches.

    Args:
        features_on_grid: Floating array of shape (s1, ..., sk, features).
        difference_intervals: One coordinate spacing per grid axis.
        cyclic_dimensions: Zero-based periodic grid-axis indices.
        patch_sizes: One patch size per grid axis, each greater than two.
        device: Torch device; None selects CUDA when available, otherwise CPU.
        polynomial_fit: Optional polynomial tangents. None preserves the original calculation; when enabled,
            nonperiodic axes lose six samples and patch sizes must exceed six.

    Returns:
        A NumPy array of shape (s1_out, ..., sk_out), where s_i_out = s_i for periodic axes and s_i - 2 otherwise: one
        volume element per point. With polynomial_fit, nonperiodic lengths are s_i - 6 instead.
    """
    if polynomial_fit is not None:
        return apply_polynomial_patches(
            features_on_grid,
            difference_intervals,
            patch_sizes,
            cyclic_dimensions,
            device,
            lambda tensor: volume_element_batch(tensor, difference_intervals, polynomial_fit)
        )
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    dims = len(patch_sizes)
    overlaps = dims * [2]

    patches = extract_patches(
        features_on_grid,
        patch_sizes,
        overlaps,
        cyclic_dimensions=cyclic_dimensions
    )

    volume_patches = []
    # Index the view directly instead of materializing all overlapping patches.
    for index in np.ndindex(*patches.shape[:dims]):
        patch = patches[index]
        points_pt_patch = torch.from_numpy(patch).to(device)

        volume_pred = volume_element_batch(
            points_pt_patch,
            difference_intervals=difference_intervals
        ).cpu().detach().numpy()
        volume_patches.append(volume_pred)

    volume_patches = np.stack(volume_patches, axis=0).reshape(
        *patches.shape[:dims],
        *list(np.array(patches.shape[dims:2*dims]) - np.array(overlaps)),
        *patches.shape[2*dims:-1],
    )

    volume_element_array = stack_patches(volume_patches, n_features=0)

    # Truncate any padded zeros introduced in the patch extraction.
    expected_array_shape = tuple(
        slice(
            0,
            s if i in cyclic_dimensions else s - 2
        )
        for i, s in enumerate(features_on_grid.shape[:-1])
    )

    return volume_element_array[expected_array_shape]


def compute_total_volume(element: np.ndarray, range_sizes: list[float]) -> float:
    """Integrate a volume-element grid over its parameter domain.

    Args:
        element: Volume-element grid, shape (s1 ... sd).
        range_sizes: Parameter-range length along each of the d grid axes.

    Returns:
        Estimated manifold volume, integrating the volume element over the parameter domain.
    """
    grid_volume = np.prod(range_sizes)

    # Note that the total area = sum(element) * (grid_vol / N^2) = sum(element) / N^2 * grid_vol
    # = mean(element) * grid_vol.
    return element.mean() * grid_volume
