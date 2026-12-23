"""IO wrappers for plot-ready results and the retained paper styles."""
import pickle
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
from PIL import Image

from microscope.computations_grid.data_analysis.data_analysis import AnalysisResults

from ..analyses.bounds import _curve
from ..outputs import artifact_path, begin, finish, identity, read_json, stage_directory, write_json


def matches(record: dict, selection: dict) -> bool:
    """Check dotted-key selection rules against a result record.

    Args:
        record: Configuration or result dictionary to inspect.
        selection: Dotted configuration keys and values to match.

    Returns:
        True if the record satisfies every selection rule; otherwise False.
    """
    for path, expected in selection.items():
        value = record
        for key in path.split('.'):
            if not isinstance(value, dict) or key not in value:
                return False
            value = value[key]
        if value != expected:
            return False
    return True


def bound_data(records: list[dict], panels: list[dict]) -> tuple[dict, dict]:
    """Aggregate only the explicitly selected experiment results.

    Args:
        records: Completed analysis records.
        panels: Panel labels, dimensions and experiment-selection rules.

    Returns:
        (curves, summaries), dictionaries of selected curve data and aggregate error summaries.
    """
    curves, summaries = {}, {}
    for panel in panels:
        selected = [record for record in records if record['name'] == 'errors'
                    and matches(record, panel.get('where', {}))]
        # An analysis can be referenced by several experiment configurations.
        selected = {record['id']: record for record in selected}.values()
        rows = [read_json(artifact_path(record['directory']) / 'metrics.json') for record in selected]
        curves[panel['label']], summaries[panel['label']] = _curve(rows, panel['dimension'])
    return curves, summaries


def layer_data(records: list[dict], selection: dict) -> dict[str, AnalysisResults]:
    """Load one matching geometry result for each selected layer.

    Args:
        records: Completed analysis records.
        selection: Dotted configuration keys and values to match.

    Returns:
        Dictionary mapping selected layer names to their AnalysisResults.
    """
    selected = [record for record in records if record['name'] == 'geometry'
                and matches(record, selection)]
    results = {}
    selected_ids = {}
    for record in selected:
        name = record['representation']
        if name in results:
            if selected_ids[name] == record['id']:
                continue
            raise ValueError('Select one model trial and geometry configuration per layer panel.')
        with (Path(record['directory']) / 'measures.pkl').open('rb') as stream:
            results[name] = pickle.load(stream)
            selected_ids[name] = record['id']
    if not results:
        raise ValueError(f'No geometry results match {selection}')
    return results


def render(
    records: list[dict],
    request: dict,
    output_dir: str | Path
) -> Path:
    """Named aggregation/rendering selection, with no callback dispatch.

    Args:
        records: Completed analysis records.
        request: Plot type, output filename and selected panels.
        output_dir: Directory for generated outputs.

    Returns:
        Directory containing the generated plot artifacts.
    """
    from .bounds import create_repetitions_shaded_plot
    from .layers import create_layer_plots
    root = Path(output_dir)
    config = dict(request=request, results=sorted({r['id'] for r in records}))
    mask_files = {path for panel in request.get('panels', [])
                  for path in panel.get('curvature_mask_files', {}).values()}
    if mask_files:
        config['curvature_mask_sha256'] = {path: sha256(Path(path).read_bytes()).hexdigest()
                                           for path in sorted(mask_files)}
        config['plotting_source_sha256'] = {
            name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('render.py', 'layers.py')
        }
    plot_id = identity(config)
    directory = cast(Path, stage_directory(root / 'plots', plot_id, request['filename']))
    if not begin(directory, config):
        return directory
    files = [f"{request['filename']}.{extension}" for extension in ('png', 'pdf')]
    match request['name']:
        case 'bounds':
            curves, summaries = bound_data(records, request['panels'])
            aggregate_dir = cast(
                Path,
                stage_directory(
                    root / 'analysis-outputs',
                    plot_id,
                    f"aggregate__{request['filename']}__bounds"
                )
            )
            if begin(aggregate_dir, config):
                np.savez(aggregate_dir / 'curves.npz', **curves)
                write_json(aggregate_dir / 'regression.json', summaries)
                finish(aggregate_dir, ['curves.npz', 'regression.json'])
            create_repetitions_shaded_plot(
                curves,
                directory,
                name=request['filename'],
                log_scale=request.get('log_scale', False)
            )
            suffix = 'log' if request.get('log_scale', False) else 'absolute'
            for extension in ('png', 'pdf'):
                (directory / f"{request['filename']}_shaded_{suffix}.{extension}").rename(
                    directory / f"{request['filename']}.{extension}")
        case 'layers':
            rows = []
            curvature_reports = {}
            for panel in request['panels']:
                measures = layer_data(records, panel['where'])
                label = panel['label']
                mask_options = {}
                if 'curvature_mask_files' in panel:
                    paths = panel['curvature_mask_files']
                    if paths.keys() != measures.keys():
                        raise ValueError('Curvature mask files must cover every selected layer.')
                    masks = {}
                    for layer, result in measures.items():
                        with np.load(paths[layer], allow_pickle=False) as arrays:
                            masks[layer] = {name: arrays[name] for name in result.measures.normalized_curvatures}
                    mask_options['curvature_masks'] = masks
                report = create_layer_plots(
                    measures,
                    dataset_type=label,
                    output_dir=directory,
                    aggregate=panel.get('aggregate', False),
                    legend_title=panel.get('legend_title'),
                    bottleneck=panel.get('bottleneck', 'mu'),
                    measures=panel.get('measures'),
                    **mask_options
                )
                if report is not None:
                    curvature_reports[label] = report
                rows.append(directory / f'layers_{label}.png')
            images = []
            for path in rows:
                with Image.open(path) as image:
                    images.append(image.convert('RGB'))
            width = max(image.width for image in images)
            images = [image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
                      for image in images]
            figure = Image.new('RGB', (width, sum(image.height for image in images)), 'white')
            offset = 0
            for image in images:
                figure.paste(image, (0, offset))
                offset += image.height
            figure.save(directory / f"{request['filename']}.png", dpi=(300, 300))
            figure.save(directory / f"{request['filename']}.pdf", resolution=300)
            if curvature_reports:
                write_json(directory / 'curvature_filtering.json', dict(
                    panels=curvature_reports,
                    quantile_margin=0.01,
                    policy='Exclude masked curvatures before clipping and averaging; retain original volume weights, '
                           'volume normalization and full parameter-volume factor. '
                           'Sign means use retained sign subsets.',
                ))
                files.append('curvature_filtering.json')
        case _:
            raise ValueError(f"Unknown plot: {request['name']}")
    finish(directory, files)
    return directory
