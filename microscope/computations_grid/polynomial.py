"""Optional Gaussian-weighted polynomial derivatives on radius-three grid neighborhoods."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import isfinite, prod
from numbers import Integral, Real

import numpy as np
import torch

from microscope._grid_validation import validate_cyclic_axes, validate_spacings
from microscope.computations_grid._curvature_geometry import validate_tensor
from microscope.patches import iter_patches_with_halo

_MAX_NEIGHBOR_BYTES = 256 * 1024**2


@dataclass(frozen=True)
class PolynomialFit:
    """Opt in to total-degree polynomial derivatives instead of finite differences.

    Args:
        degree: Total polynomial degree, from two through six, on a fixed seven-sample window per axis.
        sigma: Positive Gaussian bandwidth in grid samples, not physical coordinate units.
        batch_size: Maximum simultaneous query points; reduced further to limit neighborhood storage.

    The Gaussian sample weight is exp(-||offset||² / (2 sigma²)). Defaults reproduce the degree-six, sigma1.5
    experimental estimator; these parameters are not universally optimal. Constructing this object enables nothing
    until it is passed as ``polynomial_fit`` to a measure function.
    """

    degree: int = 6
    sigma: float = 1.5
    batch_size: int = 64

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, Integral) or not 2 <= self.degree <= 6:
            raise ValueError("Polynomial degree must be an integer from two through six.")
        if (isinstance(self.sigma, bool) or not isinstance(self.sigma, Real)
                or not isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError("Polynomial sigma must be finite and positive.")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, Integral) or self.batch_size < 1:
            raise ValueError("Polynomial batch_size must be a positive integer.")


@lru_cache(maxsize=8)
def _derivative_weights(
    dimensions: int,
    degree: int,
    sigma: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache float64 CPU SVD weights; columns are shared by every point and ambient channel.

    Args:
        dimensions: Number of grid axes.
        degree: Total polynomial degree.
        sigma: Gaussian bandwidth in grid samples.
    """
    offsets = torch.tensor(list(product(range(-3, 4), repeat=dimensions)), dtype=torch.int64, device="cpu")
    exponents = []
    for order in range(degree + 1):
        for axes in combinations_with_replacement(range(dimensions), order):
            exponents.append(tuple(axes.count(axis) for axis in range(dimensions)))
    powers = torch.tensor(exponents, device="cpu")
    design = torch.prod((offsets.double()[:, None] / 3) ** powers[None], dim=-1)
    root_weight = torch.exp(-(offsets.double() / sigma).square().sum(-1) / 4)
    left, singular, right = torch.linalg.svd(root_weight[:, None] * design, full_matrices=False)
    if singular[-1] <= 1e-12 * singular[0]:
        raise ValueError("Polynomial fit is numerically rank deficient; increase sigma or reduce degree.")
    inverse = (right.T / singular) @ left.T * root_weight[None]
    orders = [tuple(int(axis == i) for axis in range(dimensions)) for i in range(dimensions)]
    orders += [tuple(2 * int(axis == i) for axis in range(dimensions)) for i in range(dimensions)]
    orders += [tuple(int(axis in (i, j)) for axis in range(dimensions))
               for i in range(dimensions) for j in range(i)]
    evaluation = torch.zeros((len(orders), len(exponents)), dtype=torch.float64, device="cpu")
    for row, order in enumerate(orders):
        evaluation[row, exponents.index(order)] = (2 if 2 in order else 1) / 3 ** sum(order)
    return offsets, evaluation @ inverse


def iter_polynomial_jets(
    tensor: torch.Tensor,
    difference_intervals: list[float],
    polynomial_fit: PolynomialFit,
    second_order: bool = True
) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor | None]]:
    """Yield flat output slices, fitted Jacobians and optionally symmetric Hessians.

    Args:
        tensor: Embedding tensor, shape (s1 ... sd f), on the calculation device.
        difference_intervals: Physical coordinate spacing per grid axis; signed spacings are supported.
        polynomial_fit: Polynomial degree, Gaussian bandwidth and maximum query batch size.
        second_order: Also fit second derivatives; otherwise Hessians are None.

    Every axis loses three samples at each end. Neighborhood contractions parallelize over query points, derivatives
    and channels on the input device. Adaptive query/channel chunks cap each gathered neighborhood at 256 MiB;
    input, outputs and autograd storage are additional. Cached weights use float64, application preserves input dtype.
    """
    if not isinstance(polynomial_fit, PolynomialFit):
        raise TypeError("polynomial_fit must be a PolynomialFit configuration or None.")
    validate_tensor(tensor, difference_intervals, border=3)
    dimensions = tensor.ndim - 1
    shape = tuple(n - 6 for n in tensor.shape[:-1])
    offsets, weights = _derivative_weights(dimensions, polynomial_fit.degree, polynomial_fit.sigma)
    weights = weights.to(device=tensor.device, dtype=tensor.dtype)
    if not second_order:
        weights = weights[:dimensions]
    strides = [prod(tensor.shape[axis + 1:-1]) for axis in range(dimensions)]
    shifts = (offsets.to(tensor.device) * torch.tensor(strides, device=tensor.device)).sum(-1)
    points = tensor.reshape(-1, tensor.shape[-1])
    spacing = tensor.new_tensor(difference_intervals)
    capacity = _MAX_NEIGHBOR_BYTES // (len(offsets) * tensor.element_size())
    batch_size = min(polynomial_fit.batch_size, max(1, capacity // points.shape[-1]))
    for start in range(0, prod(shape), batch_size):
        stop = min(start + batch_size, prod(shape))
        ids = torch.arange(start, stop, device=tensor.device)
        centers = torch.stack([((ids // prod(shape[axis + 1:])) % shape[axis] + 3) * strides[axis]
                               for axis in range(dimensions)], dim=-1).sum(-1)
        indices = centers[:, None] + shifts
        channel_chunk = max(1, capacity // (stop - start))
        coefficients = []
        for channel in range(0, points.shape[-1], channel_chunk):
            neighbors = points[indices, channel:channel + channel_chunk]
            neighbors = neighbors - points[centers, channel:channel + channel_chunk][:, None]
            coefficients.append(torch.einsum("kn,bnf->bfk", weights, neighbors))
        fitted = torch.cat(coefficients, dim=1)
        jacobian = fitted[..., :dimensions] / spacing
        hessian = None
        if second_order:
            hessian = tensor.new_zeros((*jacobian.shape, dimensions))
            for axis in range(dimensions):
                hessian[..., axis, axis] = fitted[..., dimensions + axis] / spacing[axis]**2
            row = 2 * dimensions
            for axis in range(dimensions):
                for other in range(axis):
                    hessian[..., axis, other] = fitted[..., row] / (spacing[axis] * spacing[other])
                    hessian[..., other, axis] = hessian[..., axis, other]
                    row += 1
        yield slice(start, stop), jacobian, hessian


def polynomial_jacobian(
    tensor: torch.Tensor,
    difference_intervals: list[float],
    polynomial_fit: PolynomialFit
) -> torch.Tensor:
    """Return fitted tangents, cropping three samples from each grid axis.

    Args:
        tensor: Embedding tensor, shape (s1 ... sd f).
        difference_intervals: Physical coordinate spacing per grid axis.
        polynomial_fit: Polynomial fit configuration.
    """
    batches = [j for _, j, _ in iter_polynomial_jets(tensor, difference_intervals, polynomial_fit, False)]
    return torch.cat(batches).reshape(*(n - 6 for n in tensor.shape[:-1]), tensor.shape[-1], tensor.ndim - 1)


def _validate_polynomial_grid(
    features_on_grid: np.ndarray,
    difference_intervals: list[float],
    patch_sizes: list[int],
    cyclic_dimensions: list[int]
) -> None:
    """Require valid spacings, axes, integer tiles and a nonempty polynomial interior.

    Args:
        features_on_grid: Embedding array, shape (s1 ... sd f).
        difference_intervals: One finite nonzero spacing per grid axis.
        patch_sizes: Integer tile sizes greater than six.
        cyclic_dimensions: Unique valid periodic grid axes.
    """
    dimensions = features_on_grid.ndim - 1
    validate_spacings(difference_intervals, dimensions)
    validate_cyclic_axes(cyclic_dimensions, dimensions)
    if len(patch_sizes) != dimensions or any(isinstance(p, bool) or not isinstance(p, Integral) or p <= 6
                                            for p in patch_sizes):
        raise ValueError("Polynomial patch sizes must be integers greater than six, one per grid axis.")
    if any(n <= (0 if axis in cyclic_dimensions else 6)
           for axis, n in enumerate(features_on_grid.shape[:-1])):
        raise ValueError("Polynomial grids need a nonempty interior after removing the three-point margin.")


def apply_polynomial_patches(
    features_on_grid: np.ndarray,
    difference_intervals: list[float],
    patch_sizes: list[int],
    cyclic_dimensions: list[int],
    device: str | torch.device | None,
    compute: Callable[[torch.Tensor], torch.Tensor],
    trailing_shape: tuple[int, ...] = ()
) -> np.ndarray:
    """Apply a tensor calculation to disjoint output tiles with genuine polynomial halos.

    Args:
        features_on_grid: NumPy embedding grid, shape (s1 ... sd f).
        difference_intervals: Physical spacing per grid axis.
        patch_sizes: Input tile sizes, each an integer greater than six.
        cyclic_dimensions: Periodic grid axes; others must have more than six samples.
        device: Calculation device; None selects CUDA if available, otherwise CPU.
        compute: Tensor calculation that crops exactly three samples per grid axis.
        trailing_shape: Extra dimensions after the output grid, for example (f, d) for tangents.
    """
    _validate_polynomial_grid(features_on_grid, difference_intervals, patch_sizes, cyclic_dimensions)
    shape = tuple(n if axis in cyclic_dimensions else n - 6
                  for axis, n in enumerate(features_on_grid.shape[:-1]))
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    result = np.empty((*shape, *trailing_shape), dtype=features_on_grid.dtype)
    with torch.no_grad():
        for destination, patch in iter_patches_with_halo(features_on_grid, patch_sizes, 3, cyclic_dimensions):
            tensor = torch.from_numpy(np.ascontiguousarray(patch)).to(device)
            result[destination] = compute(tensor).cpu().numpy()
    return result
