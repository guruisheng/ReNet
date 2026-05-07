#!/usr/bin/env python
# plot_kde_minus_only_publish_ready.py

import os
import sys
import pickle
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Publication-Ready Style Configuration ---
STYLE_CONFIG = {
    'font_family': 'Arial',
    'font_size_title': 18,
    'font_size_label': 16,
    'font_size_ticks': 14,
    'font_size_legend': 15,
    'line_width': 2,
    'colors': {
        'green': '#4DAF4A', # Color for Below Threshold (Failure/Low)
    },
    'grid_alpha': 0.5,
    'figure_dpi': 1200,
    'output_format': 'svg'
}

# Apply global font settings
matplotlib.rcParams['font.family'] = STYLE_CONFIG['font_family']
matplotlib.rcParams['axes.unicode_minus'] = False


def setup_ax_style(ax, title, xlabel, ylabel):
    """Applies a professional and clean style to a Matplotlib Axes object."""
    ax.set_title(title, fontsize=STYLE_CONFIG['font_size_title'], fontweight='bold', pad=20)
    ax.set_xlabel(xlabel, fontsize=STYLE_CONFIG['font_size_label'])
    ax.set_ylabel(ylabel, fontsize=STYLE_CONFIG['font_size_label'])
    ax.tick_params(axis='both', which='major', labelsize=STYLE_CONFIG['font_size_ticks'])

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # # Use a subtle grid
    # ax.grid(True, linestyle='--', alpha=STYLE_CONFIG['grid_alpha'])


def main():
    start_time = time.time()

    # --- 2. File Paths ---
    # Ensure this matches your actual file name
    input_file = 'mech1_model_guided_simulation_results.pkl'
    output_dir = 'publication_figures_guided'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- 3. Load and Process Data ---
    print(f"Loading data from {input_file}...")
    try:
        with open(input_file, 'rb') as f:
            results_data = pickle.load(f)
    except Exception as e:
        sys.exit(f"Error loading data file: {e}")

    detailed_results = results_data.get('detailed_simulation_results', [])
    if not detailed_results:
        sys.exit("No detailed results found in the data file.")

    # Extract data ONLY for class0_minus
    # Category: Below Threshold (delta = predicted - 0.5)
    # Represents insufficient force (Failure state)
    data_class0_minus = [
        r['actual_xeffs_final_norm']
        for r in detailed_results
        if r['simulation_type'] == 'class0_minus'
    ]

    # Convert to numpy arrays and filter finite values
    data_class0_minus = np.array(data_class0_minus, dtype=float)
    data_class0_minus = data_class0_minus[np.isfinite(data_class0_minus)]

    print(f"Processed {len(data_class0_minus)} samples for Below Threshold (delta=thr-0.5) case.")

    if len(data_class0_minus) == 0:
        sys.exit("Error: No data found for class0_minus.")

    # --- 4. Plotting ---
    print("Generating publication-quality KDE plot...")
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot KDE for Below Threshold (Green)
    sns.kdeplot(
        data_class0_minus,
        ax=ax,
        label=r'$\delta_i=\hat{\delta}_{c,i} - 0.5$ (Below-threshold forcing)',
        color=STYLE_CONFIG['colors']['green'],
        linewidth=STYLE_CONFIG['line_width'],
        fill=True,
        alpha=0.2
    )

    # Apply professional styling
    setup_ax_style(
        ax,
        title='Predicted feasible reignition: Below-threshold forcing',
        xlabel=r'Normalized post-recovery $x_{\mathrm{eff}}$',
        ylabel='Probability density'
    )

    # # Adjust x-axis limits dynamically based on the single dataset
    # xmin, xmax = data_class0_minus.min(), data_class0_minus.max()
    # # Add some padding to the axis
    # padding = 0.05 * (xmax - xmin) if xmax != xmin else 0.1
    # ax.set_xlim(0, xmax + padding)

    # Legend
    ax.legend(frameon=False, fontsize=STYLE_CONFIG['font_size_legend'], loc='upper right')

    # --- 5. Save Figure ---
    filename = f"figure_kde_sensitivity_minus_only.{STYLE_CONFIG['output_format']}"
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=STYLE_CONFIG['figure_dpi'], bbox_inches='tight')

    end_time = time.time()
    print(f"\nPlot saved successfully to: {output_path}")
    print(f"Total time elapsed: {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()