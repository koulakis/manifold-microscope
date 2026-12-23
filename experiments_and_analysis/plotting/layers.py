"""Paper layer styles, receiving explicitly selected in-memory analysis results."""
import os
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.axes import Axes

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from microscope.computations_grid.curvature import compute_total_curvature
from microscope.computations_grid.data_analysis.data_analysis import (
    AnalysisResults,
    MeasureAggregates,
    clip_measure_multiclass,
    clip_results_multiclass,
)


def format_two_decimals(y: float, _: int | None) -> str:
    """Format y-axis values with at most 2 decimal places (or scientific notation for extremes).

    This ensures labels show at most 2 numbers behind the decimal point.

    Args:
        y: Axis value to format.
        _: Tick position supplied by Matplotlib, unused.

    Returns:
        Tick-label string with at most two decimal places, using scientific notation for extreme values.
    """
    if y == 0:
        return '0'

    sign = '-' if y < 0 else ''
    ay = abs(y)

    # Use scientific notation for very small or very large values
    if ay < 1e-3 or ay >= 1e4:
        return sign + f'{ay:.2e}'

    # Otherwise use at most 2 decimal places, strip trailing zeros
    s = f'{ay:.2f}'.rstrip('0').rstrip('.')
    if s == '':
        s = '0'
    return sign + s


def format_three_decimals(y: float, _: int | None) -> str:
    """Format axis values with up to three decimal places.

    Args:
        y: Axis value to format.
        _: Tick position supplied by Matplotlib, unused.

    Returns:
        Tick-label string with at most three decimal places, using scientific notation for extreme values.
    """
    if y == 0:
        return '0'

    sign = '-' if y < 0 else ''
    ay = abs(y)

    if ay < 1e-4 or ay >= 1e4:
        return sign + f'{ay:.3e}'

    s = f'{ay:.3f}'.rstrip('0').rstrip('.')
    if s == '':
        s = '0'
    return sign + s


def assign_colors_by_group(measure_names: list[str]) -> dict[str, str]:
    """Assign colors to measures, using consistent color scheme.

    Args:
        measure_names: Measure names in plotting order.

    Returns:
        Dictionary mapping each measure name to its plotting color.
    """
    colors = ['tab:blue', 'tab:green', 'tab:orange', 'tab:red', 'tab:purple',
              'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']

    color_map = {}
    for i, measure_name in enumerate(measure_names):
        color_map[measure_name] = colors[i % len(colors)]

    return color_map


def determine_scale(
    values: list[float] | np.ndarray,
    threshold_small: float = 1e-3,
    threshold_large: float = 1e3
) -> bool:
    """Determine if log scale should be used based on value ranges.

    Args:
        values: Values of shape (n) to inspect for plotting scale.
        threshold_small: Smallest positive value triggering a logarithmic axis.
        threshold_large: Largest value triggering a logarithmic axis.

    Returns:
        True when the nonzero value range warrants a logarithmic axis; otherwise False.
    """
    if len(values) == 0:
        return False

    # Get all non-zero values
    non_zero_values = [v for v in values if np.isfinite(v) and v > 0]
    if not non_zero_values:
        return False

    min_val = min(non_zero_values)
    max_val = max(non_zero_values)

    # Use log scale if values span very large range or include very small/large values
    return (min_val < threshold_small or max_val > threshold_large or
            (max_val / min_val) > 1000)


# Faint background tints for the encoder / decoder halves of the network.
# Kept near-white so they never clash with the saturated class line colors.
ENCODER_TINT = '#ECF2F9'
DECODER_TINT = '#FBF1EA'


def shade_encoder_decoder(
    ax: Axes,
    layer_names: list[str],
    label: bool = True,
    fontsize: float | None = None,
    bottleneck: str = 'mu'
) -> None:
    """Tint the encoder vs decoder x-ranges and mark the bottleneck.

    Encoder spans input..mu, decoder spans mu..output. The latent layer ('mu') sits on the seam. Adds
    'Encoder'/'Decoder' labels when requested.

    Args:
        ax: Matplotlib axes to update.
        layer_names: Layer names in plotted order.
        label: Add encoder and decoder text labels.
        fontsize: Global font size; None keeps the default.
        bottleneck: Representation name at the encoder/decoder boundary.

    Returns:
        None.
    """
    boundary = layer_names.index(bottleneck) if bottleneck in layer_names else (len(layer_names) - 1) / 2
    xmin, xmax = ax.get_xlim()

    ax.axvspan(
        xmin,
        boundary,
        color=ENCODER_TINT,
        zorder=0
    )
    ax.axvspan(
        boundary,
        xmax,
        color=DECODER_TINT,
        zorder=0
    )
    ax.axvline(
        boundary,
        color='gray',
        linestyle='--',
        linewidth=1.5,
        alpha=0.7,
        zorder=1
    )

    if label:
        trans = ax.get_xaxis_transform()  # x in data coords, y in axes fraction
        label_fontsize = fontsize if fontsize is not None else 16
        ax.text(
            (xmin + boundary) / 2,
            0.97,
            'Encoder',
            transform=trans,
            ha='center',
            va='top',
            fontsize=label_fontsize,
            fontstyle='italic',
            color='dimgray'
        )
        ax.text(
            (boundary + xmax) / 2,
            0.97,
            'Decoder',
            transform=trans,
            ha='center',
            va='top',
            fontsize=label_fontsize,
            fontstyle='italic',
            color='dimgray'
        )


def prettify_layer_name(name: str) -> str:
    """Short x-tick labels so rotated ticks don't collide with the legend.

    Args:
        name: Name used for labels or output files.

    Returns:
        Short encoder/decoder label, or the original name for other representations.
    """
    if name.startswith('encoder_relu_'):
        return f"enc {name.split('_')[-1]}"
    if name.startswith('decoder_relu_'):
        return f"dec {name.split('_')[-1]}"
    return name


measure_names_fns = {
        "Volume": lambda a: a.total_volumes,
        # "Normalized volume": lambda a: a.normalized_total_volumes,
        "Curvature": lambda a: a.normalized_total_curvatures,
        "Curvature negative": lambda a: a.normalized_total_curvatures_negative,
        "Curvature positive": lambda a: a.normalized_total_curvatures_positive,
        "Reach": lambda a: a.normalized_min_reaches,
        # "Average reach": lambda a: a.normalized_total_reaches,
        # "Total distances": lambda a: a.normalized_total_distances,
        "Average distances": lambda a: a.normalized_average_distances
    }


def _validate_curvature_masks(
    result: AnalysisResults,
    masks: dict[str, np.ndarray]
) -> None:
    """Require one Boolean exclusion mask per class, in native or flattened grid shape."""
    curvatures = result.measures.normalized_curvatures
    if masks.keys() != curvatures.keys():
        raise ValueError('Curvature masks must cover every class in the layer.')
    for name, mask in masks.items():
        if mask.dtype != np.bool_ or mask.shape not in (curvatures[name].shape, (curvatures[name].size,)):
            raise ValueError(f'Curvature mask for {name} must be Boolean and match the measure grid.')


def _layer_aggregates(
    result: AnalysisResults,
    curvature_masks: dict[str, np.ndarray] | None = None
) -> tuple[MeasureAggregates, dict]:
    """Keep historical clipping, excluding masked curvatures before clipping and averaging.

    Args:
        result: Saved pointwise fields and unchanged parameter ranges.
        curvature_masks: Per-class Boolean grids; True excludes a curvature from every curvature aggregate.
    """
    if curvature_masks is not None:
        _validate_curvature_masks(result, curvature_masks)
    clipped = clip_results_multiclass(result)
    aggregates = clipped.measure_aggregates
    report = {}
    if curvature_masks is None:
        return aggregates, report
    for name, mask in curvature_masks.items():
        keep = ~mask.reshape(-1)
        scalar = result.measures.normalized_curvatures[name].ravel()[keep]
        weights = clipped.measures.normalized_volume_elements[name].ravel()[keep]
        if scalar.size:
            scalar = clip_measure_multiclass({name: scalar}, quantile_margin=0.01)[name]
        values = []
        for selected, target in (
            (np.ones(scalar.size, dtype=bool), aggregates.normalized_total_curvatures),
            (scalar >= 0, aggregates.normalized_total_curvatures_positive),
            (scalar < 0, aggregates.normalized_total_curvatures_negative),
        ):
            value = (float(compute_total_curvature(scalar[selected], weights[selected], result.range_sizes))
                     if selected.any() else float('nan'))
            target[name] = value
            values.append(value if np.isfinite(value) else None)
        report[name] = dict(
            total_points=int(mask.size),
            excluded_points=int(mask.sum()),
            retained_points=int(keep.sum()),
            curvature=values[0],
            curvature_positive=values[1],
            curvature_negative=values[2],
        )
    return aggregates, report


def create_layer_plots(
    layer_results: dict[str, AnalysisResults],
    dataset_type: str = 'dsprites',
    output_dir: str | Path = '.',
    aggregate: bool = False,
    output_suffix: str = '',
    legend_title: str | None = None,
    suptitle: str | None = None,
    sample_classes: int | None = None,
    omit_positive_negative_curvature: bool = False,
    fontsize: float | None = None,
    title_fontsize: float | None = None,
    text_fontsize: float | None = None,
    plot_height_percentage: float | None = None,
    legend_y: float | None = None,
    bottleneck: str = 'mu',
    measures: list[str] | None = None,
    curvature_masks: dict[str, dict[str, np.ndarray]] | None = None
) -> dict | None:
    """Create layer analysis plots for the specified dataset.

    Args:
        layer_results: Layer names mapped to full-grid analysis results.
        dataset_type: Dataset label used in the output filename.
        output_dir: Directory for generated outputs.
        aggregate: Plot a class mean and standard-deviation band instead of class-wise lines.
        output_suffix: Suffix appended to output filenames.
        legend_title: Shared legend title, if supplied.
        suptitle: Overall figure title, if supplied.
        sample_classes: Number of evenly spaced classes to show; ignored for aggregate plots.
        omit_positive_negative_curvature: Omit the separate positive and negative curvature panels.
        fontsize: Global font size; None keeps the default.
        title_fontsize: Title font size, overriding the global setting.
        text_fontsize: Axis, tick and legend font size, overriding the global setting.
        plot_height_percentage: Figure height as a positive percentage of the default, or None for the default.
        legend_y: Vertical legend position in figure coordinates; None uses the default.
        bottleneck: Representation name at the encoder/decoder boundary.
        measures: Optional ordered measure names; None preserves the existing panel selection.
        curvature_masks: Optional layer/class Boolean exclusion grids, applied only to curvature aggregates.

    Returns:
        Per-layer/class exclusion counts and curvature aggregates when masks are provided; otherwise None.
    """
    print(f"Processing {dataset_type} dataset (aggregate={aggregate})...")

    effective_title_fontsize = title_fontsize if title_fontsize is not None else fontsize
    effective_text_fontsize = text_fontsize if text_fontsize is not None else fontsize

    if curvature_masks is not None and curvature_masks.keys() != layer_results.keys():
        raise ValueError('Curvature masks must cover every selected layer.')
    aggregates, curvature_report = [], {}
    for layer, result in layer_results.items():
        values, report = _layer_aggregates(result, None if curvature_masks is None else curvature_masks[layer])
        aggregates.append(values)
        curvature_report[layer] = report
    layer_names = list(layer_results)
    if not aggregates:
        print(f"No data found for {dataset_type} dataset")
        return

    # Get actual class names and sprite combinations from the data
    actual_class_names = list(aggregates[0].total_volumes.keys())
    sprites_combinations = list(aggregates[0].normalized_total_distances.keys())

    # Optionally keep only N evenly-spaced classes (deterministic) for a lighter view.
    if sample_classes and sample_classes < len(actual_class_names):
        idx = np.linspace(0, len(actual_class_names) - 1, sample_classes)
        idx = sorted(set(int(round(i)) for i in idx))
        kept = {actual_class_names[i] for i in idx}
        actual_class_names = [c for c in actual_class_names if c in kept]
        sprites_combinations = [p for p in sprites_combinations
                                if p[0] in kept and p[1] in kept]
        print(f"Sampled {len(actual_class_names)} classes: {actual_class_names}")

    print(f"Found classes in data: {actual_class_names}")
    print(f"Found sprite combinations: {sprites_combinations[:3]}...")  # Show first few

    # Assign colors to measures
    current_measure_names_fns = dict(measure_names_fns)
    if measures is not None:
        if not measures or not set(measures).issubset(current_measure_names_fns):
            raise ValueError('Select a nonempty list of recognized layer measures.')
        current_measure_names_fns = {name: current_measure_names_fns[name] for name in measures}
    if omit_positive_negative_curvature:
        current_measure_names_fns.pop("Curvature negative", None)
        current_measure_names_fns.pop("Curvature positive", None)

    measure_names = list(current_measure_names_fns.keys())
    color_map = assign_colors_by_group(measure_names)

    # Create the plot
    cols = len(current_measure_names_fns)
    base_fig_height = 8
    if plot_height_percentage is None:
        fig_height = base_fig_height
    else:
        if plot_height_percentage <= 0:
            raise ValueError("plot_height_percentage must be positive when set.")
        fig_height = base_fig_height * plot_height_percentage / 100.0

    fig, axes = plt.subplots(1, cols, figsize=(7*cols, fig_height))
    if cols == 1:
        axes = [axes]

    # Store all handles and labels for shared legend
    all_handles = []
    all_labels = []

    def axis_coord_to_data_y(ax: Axes, y_axis_coord: float) -> float:
        """Convert a y coordinate in axes fraction (0..1) to data coordinate using transforms.

        Args:
            ax: Matplotlib axes to update.
            y_axis_coord: Vertical position in axes coordinates, from zero to one.

        Returns:
            Vertical coordinate in data units corresponding to y_axis_coord.
        """
        disp = ax.transAxes.transform([(0, y_axis_coord)])
        data = ax.transData.inverted().transform(disp)
        return data[0][1]

    for i, (measure_name, measure_fn) in enumerate(current_measure_names_fns.items()):
        # Determine which classes to use (sprite combinations for distances, actual class names for others)
        classes_to_plot = sprites_combinations if "distances" in measure_name.lower() else actual_class_names

        if aggregate:
            # Collapse all classes into one mean curve +/- one standard deviation.
            stacked = np.array([[measure_fn(a)[sprite] for a in aggregates]
                                for sprite in classes_to_plot])  # (n_classes, n_layers)
            mean = np.mean(stacked, axis=0)
            std = np.std(stacked, axis=0)
            lower, upper = mean - std, mean + std
            # Scale on the band extent so the summary fills the panel.
            all_values = list(lower) + list(upper) + list(mean)
            use_log = determine_scale(all_values)

            x = range(len(layer_names))
            axes[i].fill_between(
                x,
                lower,
                upper,
                color='tab:blue',
                alpha=0.25,
                zorder=2
            )
            axes[i].plot(
                x,
                mean,
                color='tab:blue',
                marker='o',
                linewidth=3,
                markersize=8,
                zorder=3
            )

            if i == 0:
                all_handles.append(Line2D(
                    [0],
                    [0],
                    color='tab:blue',
                    lw=3,
                    marker='o',
                    markersize=8
                ))
                all_labels.append(f'Mean over {len(classes_to_plot)} classes')
                all_handles.append(Patch(facecolor='tab:blue', alpha=0.25))
                all_labels.append(r'$\pm\,1$ std. dev. ($\sigma$)')
        else:
            # Collect ALL values (including negative) to ensure proper scaling
            all_values = []
            for sprite in classes_to_plot:
                values = [measure_fn(a)[sprite] for a in aggregates]
                all_values.extend(values)  # Include ALL values, not just positive ones

            use_log = determine_scale(all_values)

            # Plot each class/sprite combination as its own line
            for j, sprite in enumerate(classes_to_plot):
                values = [measure_fn(a)[sprite] for a in aggregates]

                # Use consistent colors across subplots for same classes
                color_key = str(sprite)
                if color_key not in color_map:
                    colors = ['tab:blue', 'tab:green', 'tab:orange', 'tab:red', 'tab:purple',
                             'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']
                    color_map[color_key] = colors[j % len(colors)]

                line = axes[i].plot(
                    range(len(layer_names)),
                    values,
                    color=color_map[color_key],
                    marker='o',
                    linewidth=3,
                    markersize=8,
                    label=str(sprite) if i == 0 else ""
                )

                # Collect handles and labels from first subplot only
                if i == 0:
                    all_handles.extend(line)
                    all_labels.append(str(sprite))

        # Undefined sign-subset means remain gaps in the lines and cannot set axis limits.
        all_values = [value for value in all_values if np.isfinite(value)]

        # Configure axes
        axes[i].set_title(
            measure_name,
            fontsize=effective_title_fontsize if effective_title_fontsize is not None else 28,
            # fontweight='bold',
            pad=15
        )

        if i == 0:
            axes[i].set_ylabel(
                'Measure Value',
                fontsize=effective_text_fontsize if effective_text_fontsize is not None else 24,
                labelpad=8
            )

        axes[i].grid(True, alpha=0.3)
        axes[i].tick_params(
            axis='both',
            which='major',
            labelsize=effective_text_fontsize if effective_text_fontsize is not None else 20
        )
        axes[i].set_xticks(range(len(layer_names)))
        axes[i].set_xticklabels([prettify_layer_name(n) for n in layer_names],
                                rotation=45, ha='right')

        # Set x-axis limits to ensure all layer names are visible
        axes[i].set_xlim(-0.5, len(layer_names) - 0.5)

        # Set scale and formatter with proper limits to ensure all values are visible
        if use_log:
            # For log-like scale, set symlog so both positive/negative values can be shown
            y_min = min(all_values)
            y_max = max(all_values)
            axes[i].set_yscale('symlog')
            # Add some padding while respecting sign
            pad_low = y_min * 0.5 if y_min < 0 else y_min * 0.5
            pad_high = y_max * 1.5
            # If y_min is negative and small in magnitude, ensure lower limit is less than upper
            axes[i].set_ylim(pad_low, pad_high)
            # Use our two-decimal formatter
            axes[i].yaxis.set_major_formatter(FuncFormatter(format_two_decimals))

        else:
            axes[i].yaxis.set_major_formatter(FuncFormatter(format_two_decimals))
            # For linear scale, set explicit limits to ensure all values are visible
            if all_values:
                y_min = min(all_values)
                y_max = max(all_values)
                if y_min == y_max:
                    # Handle case where all values are identical
                    if y_min == 0:
                        axes[i].set_ylim(-0.1, 0.1)
                    else:
                        padding = abs(y_min) * 0.1
                        axes[i].set_ylim(y_min - padding, y_min + padding)
                else:
                    # Add 10% padding to ensure values don't touch plot edges
                    y_range = y_max - y_min
                    padding = y_range * 0.1
                    axes[i].set_ylim(y_min - padding, y_max + padding)

        # Force a draw so transforms are correct (needed for converting axis coords to data coords)
        fig.canvas.draw()

        # Set exactly 5 equidistant visual ticks (in axis fraction space) and map back to data coords
        n_ticks = 5
        axis_positions = np.linspace(0.0, 1.0, n_ticks)
        tick_values = [axis_coord_to_data_y(axes[i], a) for a in axis_positions]
        axes[i].set_yticks(tick_values)
        # Ensure labels respect our 2-decimal formatter
        if measure_name == "Reach":
            axes[i].yaxis.set_major_formatter(FuncFormatter(format_three_decimals))
        else:
            axes[i].yaxis.set_major_formatter(FuncFormatter(format_two_decimals))

        # Tint encoder vs decoder halves and label the bottleneck.
        shade_encoder_decoder(axes[i], layer_names, fontsize=effective_text_fontsize, bottleneck=bottleneck)

    # Explain the encoder/decoder shading once in the shared legend.
    all_handles.append(Patch(facecolor=ENCODER_TINT))
    all_labels.append('Encoder (input → latent)')
    all_handles.append(Patch(facecolor=DECODER_TINT))
    all_labels.append('Decoder (latent → output)')

    # Calculate columns before the separate legend and layout branches.
    max_cols = len(all_labels)
    if max_cols <= 6:
        optimal_cols = max_cols
    elif max_cols <= 12:
        optimal_cols = (max_cols + 1) // 2
    else:
        optimal_cols = (max_cols + 2) // 3

    # Add shared legend below the plots, aligned horizontally with the plot area.
    if all_handles:
        effective_legend_y = -0.11 if legend_y is None else legend_y
        legend = fig.legend(
            all_handles,
            all_labels,
            loc='lower center',
            ncol=optimal_cols,
            bbox_to_anchor=(0.5, effective_legend_y),  # Just below the rotated x-axis labels
            fontsize=effective_text_fontsize if effective_text_fontsize is not None else 18,
            markerscale=1.8,
            columnspacing=0.8,  # Reduced space between columns
            handletextpad=0.4,  # Reduced space between marker and text
            title=legend_title,
            frameon=True  # Keep legend frame
        )
        if legend_title:
            legend.get_title().set_fontsize(effective_text_fontsize if effective_text_fontsize is not None else 18)

    # Adjust layout with proper spacing for horizontally aligned legend
    plt.tight_layout()
    if all_handles:
        # Calculate bottom margin based on number of legend rows
        num_rows = (len(all_labels) + optimal_cols - 1) // optimal_cols
        bottom_margin = 0.14 + (num_rows - 1) * 0.03  # Room for rotated ticks + legend
        plt.subplots_adjust(bottom=bottom_margin)

    if suptitle:
        # Reserve headroom so the suptitle clears the per-panel titles.
        plt.subplots_adjust(top=0.84)
        fig.suptitle(
            suptitle,
            fontsize=effective_title_fontsize if effective_title_fontsize is not None else 26,
            fontweight='bold',
            y=0.97
        )

    # Save the plot
    os.makedirs(output_dir, exist_ok=True)
    output_filename = f"layers_{dataset_type}{output_suffix}.png"
    output_path = os.path.join(output_dir, output_filename)

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches='tight',
        facecolor='white'
    )
    print(f"Saved plot: {output_path}")

    # Also save as PDF
    pdf_path = output_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f"Saved PDF: {pdf_path}")

    plt.close()
    return curvature_report if curvature_masks is not None else None


