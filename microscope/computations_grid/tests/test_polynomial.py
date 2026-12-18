"""Independent polynomial/geometry references and opt-in grid API contracts."""

from itertools import product

import numpy as np
import pytest
import torch

from microscope.computations_grid.basic import partial_derivatives_across_all_dims_batched, riemannian_metric
from microscope.computations_grid.curvature import scalar_curvature, scalar_curvature_batch
from microscope.computations_grid.curvature_extrinsic import scalar_curvature_batch as extrinsic_curvature
from microscope.computations_grid.data_analysis.data_analysis import compute_measures_multiclass
from microscope.computations_grid import polynomial
from microscope.computations_grid.polynomial import PolynomialFit, iter_polynomial_jets
from microscope.computations_grid.reach import reach_per_point
from microscope.computations_grid.volume import volume_element, volume_element_batch

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))]


def saddle(dtype=np.float64):
    u, v = np.meshgrid(np.linspace(-.4, .4, 13), np.linspace(-.6, .6, 14), indexing="ij")
    return np.stack([u, v, .5*(u*u - v*v)], -1).astype(dtype), [.8/12, 1.2/13]


def test_every_total_degree_six_monomial_with_signed_unequal_spacings():
    exponents = np.array([b for b in product(range(7), repeat=4) if sum(b) <= 6])
    steps = np.array([.13, -.17, .23, .09])
    center = np.array([.11, -.07, .19, -.13])
    points = np.stack(np.meshgrid(*[center[i] + np.arange(-3, 4)*h for i, h in enumerate(steps)], indexing="ij"), -1)
    values = np.prod(points[..., None, :] ** exponents, axis=-1)
    _, j, h = next(iter_polynomial_jets(torch.from_numpy(values), steps.tolist(), PolynomialFit()))
    assert h is not None
    expected_j = np.zeros((len(exponents), 4))
    expected_h = np.zeros((len(exponents), 4, 4))
    for row, beta in enumerate(exponents):
        for i in range(4):
            if beta[i]:
                alpha = beta.copy()
                alpha[i] -= 1
                expected_j[row, i] = beta[i] * np.prod(center**alpha)
            for other in range(4):
                alpha = beta.copy()
                coefficient = alpha[i]
                alpha[i] -= 1
                coefficient *= alpha[other]
                alpha[other] -= 1
                if coefficient and np.all(alpha >= 0):
                    expected_h[row, i, other] = coefficient * np.prod(center**alpha)
    np.testing.assert_allclose(j[0], expected_j, atol=2e-13, rtol=2e-12)
    np.testing.assert_allclose(h[0], expected_h, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("batch_size", [1, 17])
def test_saddle_metric_volume_curvature_and_gradients(device, dtype, batch_size):
    points, intervals = saddle(dtype)
    tensor = torch.tensor(points, device=device, requires_grad=True)
    fit = PolynomialFit(batch_size=batch_size)
    metric = riemannian_metric(tensor, intervals, fit)
    volume = volume_element_batch(tensor, intervals, fit)
    curvature = scalar_curvature_batch(tensor, intervals, polynomial_fit=fit)
    u, v = points[3:-3, 3:-3, :2].transpose(2, 0, 1)
    expected_metric = np.stack([1+u*u, -u*v, -u*v, 1+v*v], -1).reshape(*u.shape, 2, 2)
    tolerance = 4e-4 if dtype == np.float32 else 2e-11
    np.testing.assert_allclose(metric.detach().cpu(), expected_metric, atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(volume.detach().cpu(), np.sqrt(1+u*u+v*v), atol=tolerance, rtol=tolerance)
    np.testing.assert_allclose(curvature.detach().cpu(), -2/(1+u*u+v*v)**2, atol=tolerance, rtol=tolerance)
    normalized = scalar_curvature_batch(tensor, intervals, normalize=True, polynomial_fit=fit)
    torch.testing.assert_close(normalized, curvature / 2)
    torch.testing.assert_close(extrinsic_curvature(tensor, intervals, polynomial_fit=fit), curvature)
    assert metric.device == volume.device == curvature.device == tensor.device
    assert metric.dtype == volume.dtype == curvature.dtype == tensor.dtype
    (volume.sum() + curvature.sum()).backward()
    assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_sphere_reference_and_flat_product_geometry():
    u, v = np.meshgrid(np.linspace(-.3, .3, 13), np.linspace(-.3, .3, 13), indexing="ij")
    sphere = np.stack([u, v, np.sqrt(4-u*u-v*v)], -1)
    result = scalar_curvature_batch(torch.from_numpy(sphere), [.05, .05], polynomial_fit=PolynomialFit())
    np.testing.assert_allclose(result, .5, atol=2e-7, rtol=0)
    u, v = np.meshgrid(np.arange(13)*2*np.pi/13, np.arange(14)*2*np.pi/14, indexing="ij")
    torus = np.stack([np.cos(u), np.sin(u), 2*np.cos(v), 2*np.sin(v)], -1)
    result = scalar_curvature(torus, [2*np.pi/13, 2*np.pi/14], [0, 1], [9, 10], device="cpu",
                              polynomial_fit=PolynomialFit())
    assert result.shape == (13, 14)
    np.testing.assert_allclose(result, 0, atol=2e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_query_and_channel_chunking_preserve_geometry(monkeypatch, device):
    points, intervals = saddle()
    tensor = torch.tensor(points, device=device)
    fit = PolynomialFit(batch_size=64)
    expected_volume = volume_element_batch(tensor, intervals, fit)
    expected_scalar = scalar_curvature_batch(tensor, intervals, polynomial_fit=fit)
    # Enough for two channels of one query: this forces both forms of chunking.
    monkeypatch.setattr(polynomial, "_MAX_NEIGHBOR_BYTES", 49 * 8 * 2)
    torch.testing.assert_close(volume_element_batch(tensor, intervals, fit), expected_volume, rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(scalar_curvature_batch(tensor, intervals, polynomial_fit=fit), expected_scalar,
                               rtol=2e-11, atol=2e-11)


def test_embedding_translation_and_ambient_isometry():
    points, intervals = saddle()
    rotation = np.linalg.qr(np.random.default_rng(42).normal(size=(5, 3)))[0]
    shifted = points @ rotation.T + np.array([100., -200., 300., -400., 500.])
    fit = PolynomialFit()
    original = scalar_curvature_batch(torch.from_numpy(points), intervals, polynomial_fit=fit)
    transformed = scalar_curvature_batch(torch.from_numpy(shifted), intervals, polynomial_fit=fit)
    np.testing.assert_allclose(transformed, original, rtol=2e-9, atol=2e-9)


@pytest.mark.parametrize("patches", [[8, 9], [10, 11], [13, 17]])
def test_mixed_periodic_tiles_match_explicit_halos_and_handle_negative_strides(patches):
    u, v = np.meshgrid(np.linspace(-.4, .4, 13), np.arange(17)*2*np.pi/17, indexing="ij")
    points = np.stack([u, np.cos(v), np.sin(v), .1*u*np.sin(v)], -1)[::-1]
    intervals = [-.8/12, 2*np.pi/17]
    padded = torch.from_numpy(np.pad(points, ((0, 0), (3, 3), (0, 0)), mode="wrap"))
    fit = PolynomialFit(batch_size=7)
    expected_curvature = scalar_curvature_batch(padded, intervals, polynomial_fit=fit).numpy()
    expected_volume = volume_element_batch(padded, intervals, fit).numpy()
    actual_curvature = scalar_curvature(points, intervals, [1], patches, device="cpu", polynomial_fit=fit)
    actual_volume = volume_element(points, intervals, [1], patches, device="cpu", polynomial_fit=fit)
    np.testing.assert_allclose(actual_curvature, expected_curvature, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(actual_volume, expected_volume, rtol=2e-12, atol=2e-12)
    j = partial_derivatives_across_all_dims_batched(points, intervals, patches, [1], device="cpu", polynomial_fit=fit)
    np.testing.assert_allclose(np.swapaxes(j, -1, -2) @ j, riemannian_metric(padded, intervals, fit), atol=2e-12)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("stride", [None, 2])
@pytest.mark.parametrize("device", DEVICES)
def test_reach_tangents_witnesses_and_subsampling(periodic, stride, device):
    n = 25
    angle = np.linspace(0, 2*np.pi if periodic else np.pi, n, endpoint=not periodic)
    points = 2*np.stack([np.cos(angle), np.sin(angle)], -1)
    result, witnesses = reach_per_point(
        points, [2*np.pi if periodic else np.pi], [10], [0] if periodic else [],
        subsample_points=stride, batch_size=7, return_witnesses=True, device=device, polynomial_fit=PolynomialFit()
    )
    size = n if periodic else n - 6
    assert result.shape == (size,)
    np.testing.assert_allclose(result, 2., atol=3e-11)
    assert witnesses.shape == ((size + (stride or 1) - 1) // (stride or 1),)
    assert (witnesses >= 0).all() and (witnesses < len(witnesses)).all()
    assert (witnesses != np.arange(len(witnesses))).all()


@pytest.mark.parametrize("device", DEVICES)
def test_multiclass_fit_reaches_every_measure_and_normalizes_volume(device):
    points, intervals = saddle()
    fit = PolynomialFit(degree=4, sigma=1.2, batch_size=9)
    raw = compute_measures_multiclass(points[None], ["saddle"], [.8, 1.2], [], [9, 10], False,
                                      reach_subsample=2, device=device, polynomial_fit=fit)
    measures = raw.measures
    expected_volume = volume_element(points, intervals, [], [9, 10], device="cpu", polynomial_fit=fit)
    np.testing.assert_allclose(measures.volume_elements["saddle"], expected_volume)
    np.testing.assert_allclose(measures.normalized_volume_elements["saddle"], expected_volume)
    assert measures.normalized_curvatures["saddle"].shape == measures.normalized_reaches["saddle"].shape == (7, 8)
    assert points[None][raw.trim_slices_data].shape == (1, 7, 8, 3)
    normalized = compute_measures_multiclass(points[None], ["saddle"], [.8, 1.2], [], [9, 10], True,
                                             reach_subsample=2, device=device, polynomial_fit=fit)
    np.testing.assert_allclose(normalized.measures.normalized_volume_elements["saddle"].mean() * .8 * 1.2, 1., atol=1e-12)


def test_none_preserves_existing_defaults():
    points, intervals = saddle()
    tensor = torch.from_numpy(points)
    for function in [riemannian_metric, volume_element_batch, scalar_curvature_batch, extrinsic_curvature]:
        torch.testing.assert_close(function(tensor, intervals), function(tensor, intervals, polynomial_fit=None),
                                   atol=0, rtol=0)


@pytest.mark.parametrize("arguments", [{"degree": 1}, {"degree": 7}, {"degree": True}, {"degree": 3.5},
                                      {"sigma": 0}, {"sigma": float("nan")}, {"sigma": float("inf")},
                                      {"sigma": True}, {"batch_size": 0}, {"batch_size": 1.5}])
def test_invalid_configuration(arguments):
    with pytest.raises(ValueError):
        PolynomialFit(**arguments)


def test_invalid_grids_and_numerical_rank_are_explicit():
    points, intervals = saddle()
    fit = PolynomialFit()
    with pytest.raises(ValueError, match="greater than six"):
        volume_element(points, intervals, [], [6, 10], polynomial_fit=fit)
    with pytest.raises(ValueError, match="nonempty interior"):
        volume_element(points[:6], intervals, [], [9, 10], polynomial_fit=fit)
    with pytest.raises(ValueError, match="seven samples"):
        reach_per_point(points[:5], [.8, 1.2], [9, 10], polynomial_fit=fit)
    with pytest.raises(TypeError, match="float32 or float64"):
        volume_element_batch(torch.ones((7, 7, 3), dtype=torch.int64), intervals, fit)
    with pytest.raises(ValueError, match="rank deficient"):
        volume_element_batch(torch.from_numpy(points), intervals, PolynomialFit(sigma=.001))
    with pytest.raises(torch.linalg.LinAlgError, match="rank deficient"):  # pyright: ignore[reportPrivateImportUsage]
        scalar_curvature_batch(torch.zeros((7, 7, 3), dtype=torch.float64), intervals, polynomial_fit=fit)
    with pytest.raises(TypeError, match="PolynomialFit"):
        scalar_curvature_batch(torch.from_numpy(points), intervals, polynomial_fit=True)  # pyright: ignore[reportArgumentType]
