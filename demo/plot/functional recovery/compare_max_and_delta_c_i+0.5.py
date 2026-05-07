#!/usr/bin/env python
# plot_kde_feasible_comparison_publish_ready.py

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
        'blue': '#80B1D3',  # Color for Minimal Precision Force
        'yellow': '#FDB462',  # Color for Max Brute Force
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

    # Use a subtle grid
    # ax.grid(True, linestyle='--', alpha=STYLE_CONFIG['grid_alpha'])


def main():
    start_time = time.time()

    # --- 2. File Paths ---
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

    # Extract data for the two categories on Predicted FEASIBLE Nodes (Class 0)

    # Category A: Feasible Nodes forced with MAX Value (20)
    # This represents the "Robustness Check" or "Upper Bound" of recovery
    data_class0_max = [
        r['actual_xeffs_final_norm']
        for r in detailed_results
        if r['simulation_type'] == 'class0_max_reignite_val'
    ]

    # Category B: Feasible Nodes forced with Precision Threshold (Predicted + 0.5)
    # This represents the "Efficiency" of your model
    data_class0_plus = [
        r['actual_xeffs_final_norm']
        for r in detailed_results
        if r['simulation_type'] == 'class0_plus'
    ]

    # Convert to numpy arrays and filter finite values
    data_class0_max = np.array(data_class0_max, dtype=float)
    data_class0_max = data_class0_max[np.isfinite(data_class0_max)]

    data_class0_plus = np.array(data_class0_plus, dtype=float)
    data_class0_plus = data_class0_plus[np.isfinite(data_class0_plus)]

    print(f"Processed {len(data_class0_max)} samples for Max Force (delta=20) case.")
    print(f"Processed {len(data_class0_plus)} samples for Precision Force (delta=thr+0.5) case.")

    if len(data_class0_max) == 0 or len(data_class0_plus) == 0:
        print("Warning: One of the data categories is empty. Plot might be incomplete.")

    # --- 4. Plotting ---
    print("Generating publication-quality KDE plot...")
    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot KDE for Max Force (Yellow)
    if len(data_class0_max) > 1:
        sns.kdeplot(
            data_class0_max,
            ax=ax,
            label=r'$\delta_i=20.0$ (Maximum forcing)',
            color=STYLE_CONFIG['colors']['yellow'],
            linewidth=STYLE_CONFIG['line_width'],
            fill=True,
            alpha=0.2
        )

    # Plot KDE for Precision Force (Blue)
    if len(data_class0_plus) > 1:
        sns.kdeplot(
            data_class0_plus,
            ax=ax,
            label=r'$\delta_i=\hat{\delta}_{c,i} + 0.5$ (Above-threshold forcing)',
            color=STYLE_CONFIG['colors']['blue'],
            linewidth=STYLE_CONFIG['line_width'],
            fill=True,
            alpha=0.2
        )

    # Apply professional styling
    setup_ax_style(
        ax,
        title='Predicted feasible reignition: Above-threshold vs. Maximum forcing',  # Updated Title
        xlabel=r'Normalized post-recovery $x_{\mathrm{eff}}$',
        ylabel='Probability density'
    )

    # Adjust x-axis limits dynamically
    # all_data = np.concatenate([data_class0_max, data_class0_plus])
    # if len(all_data) > 0:
    #     xmin, xmax = all_data.min(), all_data.max()
    #     padding = 0.05 * (xmax - xmin) if xmax != xmin else 0.1
    #     ax.set_xlim(-0.1, xmax + padding)

    # Legend
    ax.legend(frameon=False, fontsize=STYLE_CONFIG['font_size_legend'], loc='upper left')

    # --- 5. Save Figure ---
    # Updated filename to reflect the new comparison
    filename = f"figure_kde_feasible_efficiency_comparison.{STYLE_CONFIG['output_format']}"
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=STYLE_CONFIG['figure_dpi'], bbox_inches='tight')

    end_time = time.time()
    print(f"\nPlot saved successfully to: {output_path}")
    print(f"Total time elapsed: {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()