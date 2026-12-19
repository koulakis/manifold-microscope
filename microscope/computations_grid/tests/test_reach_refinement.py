"""Independent derivative, candidate-domain and normalization checks for optional reach refinement."""

import numpy as np
import pytest

from microscope.computations_grid.data_analysis.data_analysis import compute_measures_multiclass
from microscope.computations_grid.polynomial import PolynomialFit
from microscope.computations_grid.reach import reach_per_point
from microscope.computations_grid.reach_refinement import (
    half_spacing_coordinates, half_spacing_queries, refined_tangents,
)


def graph(coordinates):
    u, v = np.moveaxis(coordinates, -1, 0)
    return np.stack((u, v, .3*u**2 + .2*u*v + .1*v**4), axis=-1)


def test_coordinate_order_margins_and_periodic_wrap():
    queries = half_spacing_queries([13, 11], [1], 3)
    np.testing.assert_array_equal(queries[:5], [[3, 0], [3, 3], [3, 6], [3, 9], [6, 0]])
    extra = half_spacing_coordinates([13, 11], [1], 3)
    np.testing.assert_array_equal(extra[0, 0], [[1.5, 0], [2.5, 0], [3.5, 0], [4.5, 0]])
    np.testing.assert_array_equal(extra[0, 1], [[3, 9.5], [3, 10.5], [3, .5], [3, 1.5]])


def test_anisotropic_polynomial_jacobian(device):
    shape, steps, origin = [13, 11], np.array([.07, .11]), np.array([-.4, -.5])
    grid = graph(origin + np.stack(np.meshgrid(*map(np.arange, shape), indexing='ij'), -1) * steps)
    queries = half_spacing_queries(shape, [], 2)
    points = origin + queries * steps
    extra = graph(origin + half_spacing_coordinates(shape, [], 2) * steps)
    actual = refined_tangents(grid, queries, extra, steps.tolist(), [], device).cpu().numpy()
    expected = np.zeros_like(actual)
    expected[:, 0, 0] = expected[:, 1, 1] = 1
    expected[:, 2, 0] = .6*points[:, 0] + .2*points[:, 1]
    expected[:, 2, 1] = .2*points[:, 0] + .4*points[:, 1]**3
    np.testing.assert_allclose(actual, expected, atol=6e-14)


def test_richardson_eighth_order_on_exponential_graph():
    errors = []
    for step in [.5, .4, .32]:
        coords = np.arange(7)[:, None]
        values = np.c_[step*(coords[:, 0]-3), np.exp(step*(coords[:, 0]-3))]
        extra_x = step * (half_spacing_coordinates([7]) - 3)
        extra = np.concatenate((extra_x, np.exp(extra_x)), axis=-1)
        derivative = refined_tangents(values, np.array([[3]]), extra, [step], [], 'cpu').numpy()[0, 1, 0]
        errors.append(abs(derivative - 1))
    assert min(np.array(errors[:-1]) / errors[1:]) > 5.8  # (1/.8)^8 = 5.96, versus FD6's 3.81.


@pytest.mark.parametrize('periodic', [False, True])
def test_circle_reach_full_candidates_witnesses_and_scaling(device, periodic):
    n, radius, stride = 25, 2.3, 4
    angles = np.linspace(0, 2*np.pi if periodic else np.pi, n, endpoint=not periodic)
    step = angles[1]-angles[0]
    cyclic = [0] if periodic else []
    values = radius * np.stack((np.cos(angles), np.sin(angles)), -1)
    extra_angles = half_spacing_coordinates([n], cyclic, stride)[..., 0] * step
    extra = radius * np.stack((np.cos(extra_angles), np.sin(extra_angles)), -1)
    ranges = [2*np.pi if periodic else np.pi]
    actual, witnesses = reach_per_point(values, ranges, [10], cyclic, stride, 3, True, device,
                                        candidate_batch_size=7, half_spacing_points=extra, full_candidates=True)
    np.testing.assert_allclose(actual, radius, atol=2e-10)
    size = n if periodic else n-6
    assert actual.shape == (size,) and witnesses.shape == ((size+stride-1)//stride,)
    assert np.all((witnesses >= 0) & (witnesses < size))
    assert np.all(witnesses != np.arange(0, size, stride))
    scaled = reach_per_point(3*values, ranges, [10], cyclic, stride, device=device,
                              half_spacing_points=3*extra, full_candidates=True)
    np.testing.assert_allclose(scaled, 3*actual, atol=1e-10)


def test_multiclass_refinement_scales_with_the_embedding(device):
    shape, step = [11, 10], .1
    coordinates = np.stack(np.meshgrid(*map(np.arange, shape), indexing='ij'), -1) * step
    values = graph(coordinates)
    extra = graph(half_spacing_coordinates(shape, [], 2) * step)[None]
    options: dict = dict(class_names=['graph'], range_sizes=[1., .9], cyclic_dimensions=[], patch_sizes=[9, 9],
                   reach_subsample=2, device=device, polynomial_fit=PolynomialFit(),
                   reach_full_candidates=True)
    raw = compute_measures_multiclass(values[None], normalize_for_volume=False,
                                      reach_half_spacing_points=extra, **options)
    normalized = compute_measures_multiclass(values[None], normalize_for_volume=True,
                                             reach_half_spacing_points=extra, **options)
    scale = np.sqrt(raw.measures.total_volumes['graph'])
    np.testing.assert_allclose(normalized.measures.normalized_reaches['graph'],
                               raw.measures.normalized_reaches['graph']/scale, rtol=2e-12)
    assert raw.measures.normalized_reaches['graph'].shape == raw.measures.normalized_curvatures['graph'].shape


def test_extra_value_shape_and_finiteness_are_checked():
    values = graph(np.stack(np.meshgrid(np.arange(9), np.arange(9), indexing='ij'), -1).astype(float))
    extra = graph(half_spacing_coordinates([9, 9]))
    for bad in [extra[:-1], extra.astype(int), extra * np.nan]:
        with pytest.raises((ValueError, TypeError)):
            reach_per_point(values, [8, 8], [9, 9], device='cpu', half_spacing_points=bad)


def test_none_preserves_default_reach_exactly():
    angles = np.linspace(0, np.pi, 16)
    values = np.stack((np.cos(angles), np.sin(angles)), -1)
    old = reach_per_point(values, [np.pi], [9], device='cpu')
    explicit = reach_per_point(values, [np.pi], [9], device='cpu',
                                half_spacing_points=None, full_candidates=False)
    np.testing.assert_array_equal(old, explicit)
