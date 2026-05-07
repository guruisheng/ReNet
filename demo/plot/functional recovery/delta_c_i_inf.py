#!/usr/bin/env python
# plot_violin_class1_inf_publish_ready.py

import os
import sys
import pickle
import time
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Publication-Ready Style Configuration ---
# Keeping consistent fonts/sizes, but using the specific plot logic from the reference
STYLE_CONFIG = {
    'font_family': 'Arial',
    'font_size_title': 18,
    'font_size_label': 16,
    'font_size_ticks': 14,
    'grid_alpha': 0.6,
    'figure_dpi': 1200,
    'output_format': 'svg'
}

# Apply global font settings
matplotlib.rcParams['font.family'] = STYLE_CONFIG['font_family']
matplotlib.rcParams['axes.unicode_minus'] = False


def setup_ax_style(ax, title, ylabel):
    """Applies the clean style from the reference script."""
    ax.set_title(title, fontsize=STYLE_CONFIG['font_size_title'], fontweight='bold', pad=15)
    ax.set_ylabel(ylabel, fontsize=STYLE_CONFIG['font_size_label'])
    ax.tick_params(axis='both', which='major', labelsize=STYLE_CONFIG['font_size_ticks'])

    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Dashed grid as per reference
    # ax.grid(True, linestyle='--', alpha=STYLE_CONFIG['grid_alpha'])


def main():
    start_time = time.time()

    # --- 2. File Paths ---
    input_file = 'mech1_model_guided_simulation_results.pkl'
    output_dir = 'publication_figures_guided'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- 3. Load Data ---
    print(f"Loading data from {input_file}...")
    try:
        with open(input_file, 'rb') as f:
            results_data = pickle.load(f)
    except Exception as e:
        sys.exit(f"Error loading data file: {e}")

    detailed_results = results_data.get('detailed_simulation_results', [])
    if not detailed_results:
        sys.exit("No detailed results found in the data file.")

    # --- 4. Extract Data for Class 1 (Infeasible) ---
    # We extract 'actual_xeffs_final_norm' (Effective Activity)
    # This corresponds to 'plot2_x_effs_all' in your reference script
    data_class1_inf = [
        r['actual_xeffs_final_norm']
        for r in detailed_results
        if r['simulation_type'] == 'class1_inf'
    ]

    # Clean data (remove Infs/NaNs)
    data_class1_inf = np.array(data_class1_inf, dtype=float)
    data_class1_inf = data_class1_inf[np.isfinite(data_class1_inf)]

    print(f"Processed {len(data_class1_inf)} samples for Predicted Infeasible (Class 1).")

    if len(data_class1_inf) == 0:
        sys.exit("Error: No data found for class1_inf.")

    # --- 5. Plotting (Strictly following reference style) ---
    print("Generating violin plot...")

    # Reference size is (8, 6)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Using sns.violinplot directly as in the reference
    # Reference uses 'lightblue' for Effective Activity (Fig2 in the reference block)
    sns.violinplot(y=data_class1_inf, ax=ax, color='lightpink')

    # Set X-ticks to show the intervention type
    ax.set_xticks([0])
    ax.set_xticklabels([r'Reignition attempts with $\delta_i=20$'],
                       fontsize=STYLE_CONFIG['font_size_ticks'])

    # Apply Labels and Title
    setup_ax_style(
        ax,
        title='Predicted infeasible reignition',
        ylabel=r'Normalized post-recovery $x_{\mathrm{eff}}$'
    )

    # --- 6. Save Figure ---
    filename = f"figure_violin_class1_inf.{STYLE_CONFIG['output_format']}"
    output_path = os.path.join(output_dir, filename)

    # Using bbox_inches='tight' as in reference
    plt.savefig(output_path, dpi=STYLE_CONFIG['figure_dpi'], bbox_inches='tight')

    end_time = time.time()
    print(f"\nPlot saved successfully to: {output_path}")
    print(f"Total time elapsed: {end_time - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()