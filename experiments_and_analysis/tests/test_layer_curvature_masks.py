"""Independent weighted aggregates and cached rendering with pointwise curvature exclusions."""

import copy
import json
import pickle
from dataclasses import fields

import numpy as np
import pytest

from experiments_and_analysis.plotting.layers import _layer_aggregates, create_layer_plots
from experiments_and_analysis.plotting.render import render
from microscope.computations_grid.data_analysis.data_analysis import (
    AnalysisResults,
    Measures,
    clip_results_multiclass,
    compute_measure_aggregates_multiclass,
)


@pytest.fixture
def result():
    scalar = np.array([-10., -10., 2., 2., 2., 2., 8., 8., 1e12]).reshape(3, 3)
    volume = np.array([1., 1., 1., 1., 2., 2., 3., 3., 100.]).reshape(3, 3)
    measures = Measures(
        {'fixture': volume}, {'fixture': 30.}, {'fixture': volume}, {'fixture': scalar},
        {'fixture': np.arange(9.).reshape(3, 3) + 1}, {},
    )
    return AnalysisResults(measures, compute_measure_aggregates_multiclass(measures, [2.]), [2.], (slice(None),))


def test_exclusion_precedes_clipping_and_uses_retained_denominator(result):
    original = copy.deepcopy(result)
    excluded = np.array([False] * 8 + [True])
    values, report = _layer_aggregates(result, {'fixture': excluded})
    assert values.normalized_total_curvatures['fixture'] == 10.
    assert values.normalized_total_curvatures_positive['fixture'] == 20.
    assert values.normalized_total_curvatures_negative['fixture'] == -20.
    assert report['fixture'] == dict(
        total_points=9, excluded_points=1, retained_points=8,
        curvature=10., curvature_positive=20., curvature_negative=-20.,
    )
    clipped = clip_results_multiclass(result).measure_aggregates
    for field in fields(values):
        if 'curvature' not in field.name:
            assert getattr(values, field.name) == getattr(clipped, field.name)
    for field in fields(result.measures):
        for name, value in getattr(result.measures, field.name).items():
            np.testing.assert_array_equal(value, getattr(original.measures, field.name)[name])


def test_no_exclusion_preserves_historical_clipped_values(result):
    expected = clip_results_multiclass(result).measure_aggregates
    default, report = _layer_aggregates(result)
    assert default == expected and not report
    unmasked, report = _layer_aggregates(result, {'fixture': np.zeros((3, 3), dtype=bool)})
    assert unmasked == expected
    assert report['fixture']['excluded_points'] == 0


def test_all_excluded_curvature_is_undefined_and_plot_remains_valid(result, tmp_path):
    masks = {'fixture': np.ones(9, dtype=bool)}
    values, report = _layer_aggregates(result, masks)
    assert np.isnan(values.normalized_total_curvatures['fixture'])
    assert np.isnan(values.normalized_total_curvatures_positive['fixture'])
    assert np.isnan(values.normalized_total_curvatures_negative['fixture'])
    assert report['fixture']['curvature'] is None
    report = create_layer_plots(
        {'input': result, 'latent': result}, output_dir=tmp_path, bottleneck='latent',
        measures=['Volume', 'Curvature', 'Reach'], curvature_masks={'input': masks, 'latent': masks},
    )
    assert report is not None
    assert report['latent']['fixture']['retained_points'] == 0
    assert (tmp_path / 'layers_dsprites.png').is_file()


@pytest.mark.parametrize('mask', [np.ones(9), np.ones(8, dtype=bool), np.ones((1, 9), dtype=bool)])
def test_invalid_masks_are_rejected(result, mask):
    with pytest.raises(ValueError, match='Boolean.*grid'):
        _layer_aggregates(result, {'fixture': mask})


def test_masks_must_cover_selected_classes_and_layers(result, tmp_path):
    with pytest.raises(ValueError, match='every class'):
        _layer_aggregates(result, {})
    with pytest.raises(ValueError, match='every selected layer'):
        create_layer_plots({'input': result}, output_dir=tmp_path, curvature_masks={})


def test_render_saves_filter_report_reuses_and_invalidates_changed_masks(result, tmp_path):
    analysis = tmp_path / 'analysis'
    analysis.mkdir()
    with (analysis / 'measures.pkl').open('wb') as stream:
        pickle.dump(result, stream)
    mask_file = analysis / 'mask.npz'
    np.savez(mask_file, fixture=np.array([False] * 8 + [True]), extra_diagnostics=np.arange(9))
    records = [dict(id='fixture', name='geometry', model='external', representation='input', directory=str(analysis))]
    request = dict(name='layers', filename='filtered', panels=[dict(
        label='fixture', where=dict(model='external'), measures=['Volume', 'Curvature', 'Reach'],
        curvature_mask_files={'input': str(mask_file)},
    )])
    directory = render(records, request, tmp_path)
    report = json.loads((directory / 'curvature_filtering.json').read_text())
    assert report['panels']['fixture']['input']['fixture']['curvature'] == 10.
    assert (directory / 'filtered.png').is_file() and (directory / 'filtered.pdf').is_file()
    before = {path.name: path.stat().st_mtime_ns for path in directory.iterdir()}
    assert render(records, request, tmp_path) == directory
    assert before == {path.name: path.stat().st_mtime_ns for path in directory.iterdir()}
    np.savez(mask_file, fixture=np.zeros(9, dtype=bool))
    changed = render(records, request, tmp_path)
    assert changed != directory
    report = json.loads((changed / 'curvature_filtering.json').read_text())
    assert report['panels']['fixture']['input']['fixture']['excluded_points'] == 0
    assert report['panels']['fixture']['input']['fixture']['curvature'] > 1e9


def test_render_rejects_missing_layer_masks(result, tmp_path):
    analysis = tmp_path / 'analysis'
    analysis.mkdir()
    with (analysis / 'measures.pkl').open('wb') as stream:
        pickle.dump(result, stream)
    with pytest.raises(ValueError, match='every selected layer'):
        render(
            [dict(id='fixture', name='geometry', representation='input', directory=str(analysis))],
            dict(name='layers', filename='invalid', panels=[dict(label='fixture', where={}, curvature_mask_files={})]),
            tmp_path,
        )
