"""Supplied tangents preserve the candidate grid and the existing exhaustive pair score."""

import numpy as np
import pytest

from microscope.computations_grid.polynomial import PolynomialFit
from microscope.computations_grid.reach import reach_per_point


@pytest.mark.parametrize("full_candidates", [False, True])
def test_supplied_tangents_match_independent_parabola_pairs(full_candidates: bool) -> None:
    t = np.linspace(-1, 1, 11)
    points = np.column_stack((t, t**2))
    stride = 3
    tangents = np.stack((np.ones_like(t[::stride]), 2*t[::stride]), axis=-1)[..., None]
    actual, witnesses = reach_per_point(
        points, [2.], [7], subsample_points=stride, device="cpu",
        query_tangents=tangents, full_candidates=full_candidates,
        batch_size=2, candidate_batch_size=4, return_witnesses=True,
    )
    candidates = points if full_candidates else points[::stride]
    difference = candidates[None] - points[::stride, None]
    normals = np.column_stack((-2*t[::stride], np.ones_like(t[::stride])))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    squared = (difference**2).sum(-1)
    normal_distance = abs(np.einsum("bcf,bf->bc", difference, normals))
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.where(squared > 0, squared / (2*normal_distance), np.inf).min(-1)
    np.testing.assert_allclose(actual, np.repeat(expected, stride)[:len(t)], rtol=2e-13)
    assert actual.shape == t.shape
    assert witnesses.shape == (len(t[::stride]),)
    # Tangent bases may be reparameterized without changing the tangent plane.
    scaled = reach_per_point(
        points, [2.], [7], subsample_points=stride, device="cpu",
        query_tangents=-13*tangents, full_candidates=full_candidates,
    )
    np.testing.assert_allclose(scaled, actual, rtol=2e-13)


@pytest.mark.parametrize("case", ["shape", "dtype", "nonfinite", "polynomial", "refinement"])
def test_supplied_tangents_reject_incompatible_inputs(case: str) -> None:
    points = np.column_stack((np.arange(9.), np.arange(9.)**2))
    tangent: np.ndarray = np.ones((9, 2, 1))
    polynomial_fit = None
    half_spacing_points = None
    if case == "shape":
        tangent = tangent[:-1]
    elif case == "dtype":
        tangent = tangent.astype(np.float32)
    elif case == "nonfinite":
        tangent[0] = np.nan
    elif case == "polynomial":
        polynomial_fit = PolynomialFit()
    else:
        half_spacing_points = np.zeros((3, 1, 4, 2))
    with pytest.raises(ValueError, match="tangent"):
        reach_per_point(
            points,
            [8.],
            [9],
            device="cpu",
            query_tangents=tangent,
            polynomial_fit=polynomial_fit,
            half_spacing_points=half_spacing_points,
        )
