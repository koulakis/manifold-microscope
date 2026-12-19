"""Extra reach values share the main grid's model, representation and normalization."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from microscope.computations_grid.reach_refinement import half_spacing_coordinates
from experiments_and_analysis.config import resolve
from experiments_and_analysis.data.preparation import Dataset
from experiments_and_analysis.scripts import run as pipeline
from experiments_and_analysis.tests.test_external_models import IdentityAdapter


def graph(locations):
    u, v = np.moveaxis(locations*.1, -1, 0)
    return np.stack((u, v, .3*u*u+.2*v*v), -1)


class ScaledAdapter(IdentityAdapter):
    def batches(self, data, representation, batch_size, seed):
        for start in range(0, len(data), batch_size):
            yield start, 2*data[start:start+batch_size]


def test_extra_features_use_selected_model_and_class_order():
    dataset = Dataset(np.zeros((2, 9, 10, 3)), [.8, .9], [], [9, 9], ['a', 'b'], feature_ndim=1,
                      reach_sample_provider=lambda index, points: graph(points)+index)
    config = resolve(dict(dataset=dict(name='graph', normalize=False),
                          model=dict(name='external', adapter='test/identity/v1'), inference=dict(batch_size=3)))
    actual = pipeline.reach_extra_features(config, dataset, ScaledAdapter(), 'output', 2)
    locations = half_spacing_coordinates([9, 10], [], 2)
    np.testing.assert_array_equal(actual[0], 2*graph(locations))
    np.testing.assert_array_equal(actual[1], 2*(graph(locations)+1))
    dataset.reach_sample_provider = None
    with pytest.raises(ValueError, match='provider'):
        pipeline.reach_extra_features(config, dataset, ScaledAdapter(), 'output', 2)


def test_full_generic_geometry_pipeline_and_complete_stage_reuse(tmp_path):
    shape = [9, 10]
    indices = np.stack(np.meshgrid(*map(np.arange, shape), indexing='ij'), -1)
    dataset = Dataset(graph(indices)[None], [.8, .9], [], [9, 9], ['graph'], feature_ndim=1,
                      reach_sample_provider=lambda index, points: graph(points))
    config = dict(dataset=dict(name='graph', dimension=2, normalize=False),
                  split=dict(method='full', weighted=False),
                  model=dict(name='external', adapter=IdentityAdapter.identifier), device='cpu',
                  inference=dict(batch_size=16, domain='grid'), analyses=[dict(
                      name='geometry', domain='grid', representations=['input', 'output'],
                      polynomial_fit=dict(degree=6), reach_half_spacing=True, reach_subsample=2,
                      reach_full_candidates=True, computation_dtype='float64')])
    adapter = ScaledAdapter()
    result = pipeline.run(config, tmp_path, dataset=dataset, model_adapter=adapter)
    assert len(result['analyses']) == 2
    fields = []
    for record in result['analyses']:
        with (Path(record['directory'])/'measures.pkl').open('rb') as stream:
            fields.append(pickle.load(stream))
    # Unit-volume normalization removes a global representation scaling, including the extra samples.
    np.testing.assert_allclose(fields[0].measures.normalized_reaches['graph'],
                               fields[1].measures.normalized_reaches['graph'], atol=1e-12)
    dataset.reach_sample_provider = lambda *_: pytest.fail('A complete analysis rerendered reach inputs')
    assert pipeline.run(config, tmp_path, dataset=dataset, model_adapter=adapter) == result
    assert adapter.fit_calls == 1
