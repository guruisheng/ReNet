#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Directed‑graph version of the quantitative analysis script (replaces *final_定量分析_deltaci_colored_fixed.py*).

Key changes
-----------
1. **Directed support**
   * All graphs are loaded as `nx.DiGraph`.
   * For each node we compute **in/out** versions of:
     - unweighted degree  (`deg_in`, `deg_out`)
     - weighted strength  (`str_in`, `str_out`)
     - weighted nearest‑neighbour degree (`wnnd_in`, `wnnd_out`).
2. **Betweenness** – unchanged (NetworkX handles direction natively).
3. **Closeness** – compute both *out‑closeness* (distances *from* node) and *in‑closeness* (distances *to* node).
4. **Eigenvector centrality**
   * Abort if either *A* or *Aᵀ* is **not** strongly connected.
   * Out‑centrality =`eigvec_out` = right eigenvector of *A* (use `G.reverse()` trick).
   * In‑centrality  =`eigvec_in`  = right eigenvector of *Aᵀ` (NetworkX default for DiGraph).
5. **Core number** – via *igraph* `coreness(mode="in"|"out")` → `core_in`, `core_out`.
6. **Resilience centrality** – directed form (Eq. (12) of Zhang *et al.* 2020):

       R_i = [ Σ_j (A_ij d_in_i + A_ji d_out_i) + d_in_i d_out_i ] / Σ_j d_in_j d_out_j

              − d_in_i / Σ_j d_in_j

   In code this simplifies to

       num  = 3 * d_in_i * d_out_i
       R_i  = num / denom1  -  d_in_i / denom2

   where `denom1 = (d_in * d_out).sum()` and `denom2 = d_in.sum()`.

All original plotting & bootstrap code is retained; new metrics are appended with suffixes `_in` / `_out`.
"""

from __future__ import annotations

import igraph as ig
from typing import Dict, List, Tuple
from scipy.stats import norm
from numpy.random import default_rng
import os
import pickle
from typing import Dict, List
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import sparse, linalg
from scipy.stats import kendalltau
from numpy.linalg import eigvals  # ⬅︎ 新增，用来取 λmax
import networkx as nx
from networkx.algorithms.centrality import katz_centrality_numpy  # ⬅︎ 新增显式引用

# ---------------------------------------------------------------------------
# 0. Configuration & Utility Functions
# ---------------------------------------------------------------------------

# --- 全局出版级样式配置 (Style adopted from plot_simulation_results_new_CAC论文图.py) ---
STYLE_CONFIG = {
    'font_family': 'Arial',
    'font_size_title': 18,
    'font_size_label': 16,
    'font_size_ticks': 14,
    'font_size_legend': 14,
    'marker_size': 45,
    'marker_alpha': 0.5,  # Kept at 0.5 for better visibility with dense data
    'grid_alpha': 0.5,
    'line_width': 2.0,
    'colors': {
        'blue': '#377EB8',  # Professional blue
        'red': '#E41A1C',  # Professional red
    },
    'figure_dpi': 600,
    'output_format': 'png'  # Vector format for publication
}

# Apply global font settings
matplotlib.rcParams['font.family'] = STYLE_CONFIG['font_family']
matplotlib.rcParams['axes.unicode_minus'] = False  # Ensure minus sign displays correctly


def _jackknife_stat(x: np.ndarray, y: np.ndarray):
    """Utility for BCa confidence intervals (unchanged)."""
    n = len(x)
    tau_j = np.empty(n, float)
    for i in range(n):
        mask = np.ones(n, bool)
        mask[i] = False
        tau_j[i] = kendalltau(x[mask], y[mask], nan_policy="omit").correlation
    tau_bar = tau_j.mean()
    a_num = ((tau_bar - tau_j) ** 3).sum()
    a_den = 6.0 * (((tau_bar - tau_j) ** 2).sum() ** 1.5 + 1e-30)
    a = a_num / a_den
    return a


def bootstrap_kendall_bca(x, y, *, B: int = 5000, alpha: float = 0.05, rng=None):
    """Utility for BCa confidence intervals (unchanged)."""
    if rng is None:
        rng = default_rng()
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 5:
        raise ValueError("Need ≥5 observations for bootstrap CI.")

    tau_obs = kendalltau(x, y, nan_policy="omit").correlation
    boot = np.empty(B, float)
    idx = np.arange(n)
    for b in range(B):
        samp = rng.choice(idx, size=n, replace=True)
        boot[b] = kendalltau(x[samp], y[samp], nan_policy="omit").correlation
    boot.sort()

    z0 = norm.ppf(max(np.mean(boot < tau_obs), 1e-10))
    a = _jackknife_stat(x, y)
    z_low = norm.ppf(alpha / 2)
    z_high = norm.ppf(1 - alpha / 2)
    adj_low = norm.cdf(z0 + (z0 + z_low) / (1 - a * (z0 + z_low)))
    adj_hi = norm.cdf(z0 + (z0 + z_high) / (1 - a * (z0 + z_high)))
    lo_idx = int(np.floor(adj_low * (B - 1)))
    hi_idx = int(np.ceil(adj_hi * (B - 1)))
    return tau_obs, boot[lo_idx], boot[hi_idx]


# ---------------------------------------------------------------------------
# 1. Load data (same paths as before)
# ---------------------------------------------------------------------------

data_dir = "F:/Python_code/02程序和数据/02数据/mech_2"
paths = {
    "As": os.path.join(data_dir, "As.pkl"),
    "rs": os.path.join(data_dir, "rs.pkl"),
    "delta_c": os.path.join(data_dir, "node_regression_label.pkl"),
    "node_class": os.path.join(data_dir, "node_classification_label.pkl"),
    "node_binary": os.path.join(data_dir, "node_classification_label.pkl"),
}
try:
    As_orig = pickle.load(open(paths["As"], "rb"))
    rs_list = pickle.load(open(paths["rs"], "rb"))
    delta_c_all = pickle.load(open(paths["delta_c"], "rb"))
    node_class_all = pickle.load(open(paths["node_class"], "rb"))
    node_bin_all = pickle.load(open(paths["node_binary"], "rb"))
except Exception as exc:
    raise SystemExit(f"Data loading error → {exc}")

n_net = len(As_orig)
assert all(len(lst) == n_net for lst in
           (rs_list, delta_c_all, node_class_all, node_bin_all)), "Length mismatch among pkl files."


# ---------------------------------------------------------------------------
# 2. Container helpers
# ---------------------------------------------------------------------------

def _init_dict() -> Dict[str, List[float]]:
    keys = [
        # degree / strength / wnnd
        "deg_in", "deg_out", "str_in", "str_out", "wnnd_in", "wnnd_out",
        "norm_deg_in", "norm_deg_out", "norm_str_in", "norm_str_out", "norm_wnnd_in", "norm_wnnd_out",
        # betweenness
        "bc", "norm_bc",
        # closeness
        "cl_in", "cl_out", "norm_cl_in", "norm_cl_out",
        # katz
        "katz_in", "katz_out", "norm_katz_in", "norm_katz_out",
        # core number
        "core_in", "core_out", "norm_core_in", "norm_core_out",
        # resilience
        "resilience", "norm_resilience",
        # plotting auxiliaries
        "threshold", "color",
    ]
    return {k: [] for k in keys}


plot_fin = _init_dict()  # finite threshold nodes
plot_inf = _init_dict()  # infinite threshold nodes
Y_INF = 20.0
INF_PLOT_Y = Y_INF

# ---------------------------------------------------------------------------
# 3. Main loop over directed networks
# ---------------------------------------------------------------------------
processed_nodes, skipped_nets = 0, 0
for g_idx, A_raw in enumerate(As_orig):
    if rs_list[g_idx] != 1:  # only unsustainable networks, as before
        skipped_nets += 1
        continue
    try:
        A = np.asarray(A_raw, float).T  # <— 关键：转置！
        if A.shape[0] != A.shape[1]:
            raise ValueError("Adjacency matrix must be square.")
        N = A.shape[0]

        delta_c = np.asarray(delta_c_all[g_idx])
        node_class = np.asarray(node_class_all[g_idx])  # 0 finite, 1 infinite
        node_bin = np.asarray(node_bin_all[g_idx])  # 0 easy, 1 hard
        if not (len(delta_c) == len(node_class) == len(node_bin) == N):
            raise ValueError("Label length mismatch with adjacency size.")

        # 3.1 Basic directional metrics
        mask_pos = (A > 1e-12)
        str_out = A.sum(axis=1)
        wnnd_out = A @ str_out



        # 3.9 Collect features
        for i in range(N):
            tgt = plot_inf if node_class[i] == 1 else plot_fin
            col = "blue" if node_bin[i] == 0 else "red"
            # (collection logic remains the same)
            tgt["wnnd_out"].append(wnnd_out[i])
            tgt["threshold"].append(Y_INF if node_class[i] == 1 else float(delta_c[i]))
            tgt["color"].append(col)
            processed_nodes += 1

    except Exception as e:
        print(f"Network {g_idx} skipped: {e}")
        skipped_nets += 1
        continue

print(f"Networks processed: {n_net - skipped_nets}/{n_net}; total nodes: {processed_nodes}")


# ---------------------------------------------------------------------------
# 4. Publication-Quality Plotting Functions
# ---------------------------------------------------------------------------

def setup_ax_style(ax, title, xlabel, ylabel):
    """Set professional and clean axis styles."""
    ax.set_title(title, fontsize=STYLE_CONFIG['font_size_title'], fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=STYLE_CONFIG['font_size_label'])
    ax.set_ylabel(ylabel, fontsize=STYLE_CONFIG['font_size_label'])
    ax.tick_params(axis='both', which='major', labelsize=STYLE_CONFIG['font_size_ticks'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # ax.grid(True, linestyle='--', alpha=STYLE_CONFIG['grid_alpha'])


def _scatter_subset(ax, x, y, mask, color, marker):
    """Helper to plot a subset of data without an individual legend entry."""
    if np.any(mask):
        ax.scatter(np.asarray(x)[mask], np.asarray(y)[mask],
                   c=color, marker=marker, alpha=STYLE_CONFIG['marker_alpha'],
                   s=STYLE_CONFIG['marker_size'], label='_nolegend_')


def scatter_colored(x_f, y_f, c_f,
                    x_i, c_i,
                    xlabel, title, fname,
                    *, xlim=None):
    """Generate and save a scatter plot with publication-ready styling."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Use professional color palette from config
    color_map = {
        'blue': STYLE_CONFIG['colors']['blue'],
        'red': STYLE_CONFIG['colors']['red']
    }

    # Convert color names from data to hex codes for plotting
    c_f_mask_blue = (np.array(c_f) == "blue")
    c_f_mask_red = (np.array(c_f) == "red")
    c_i_mask_blue = (np.array(c_i) == "blue")
    c_i_mask_red = (np.array(c_i) == "red")

    # Plot data subsets
    _scatter_subset(ax, x_f, y_f, c_f_mask_blue, color_map["blue"], "o")
    _scatter_subset(ax, x_f, y_f, c_f_mask_red, color_map["red"], "o")
    _scatter_subset(ax, x_i, [INF_PLOT_Y] * len(x_i), c_i_mask_blue, color_map["blue"], "x")
    _scatter_subset(ax, x_i, [INF_PLOT_Y] * len(x_i), c_i_mask_red, color_map["red"], "x")

    # Apply professional styling to axes and labels
    setup_ax_style(ax, title, xlabel, r"Node intervention threshold ($\delta_{c,i}$)")
    ax.set_ylim(0, INF_PLOT_Y + 2)
    if xlim:
        ax.set_xlim(*xlim)

    # Create a custom, clean legend and place it outside the plot area
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=color_map['blue'], markersize=10,
               label=r'finite $\delta_{c,i}$'),
        # Line2D([0], [0], marker='o', color='w', markerfacecolor=color_map['red'], markersize=10,
        #        label='难重燃 (finite)'),
        # Line2D([0], [0], marker='x', color=color_map['blue'], linestyle='None', markersize=10, label='易重燃 (∞)'),
        Line2D([0], [0], marker='x', color=color_map['red'], linestyle='None', markersize=10, label=r'infinite $\delta_{c,i}$')
    ]
    ax.legend(
        handles=legend_elements,
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        fontsize=STYLE_CONFIG['font_size_legend']
    )

    # Save the figure in the specified high-resolution format
    base_fname, _ = os.path.splitext(fname)
    output_path = f"{base_fname}.{STYLE_CONFIG['output_format']}"
    plt.savefig(output_path, dpi=STYLE_CONFIG['figure_dpi'], bbox_inches='tight')
    plt.close(fig)
    print(f"Saved figure to {output_path}")


# ---------------------------------------------------------------------------
# 5. Plotting Execution
# ---------------------------------------------------------------------------

# ------ 5.1 List of metrics to plot ------
# Each entry: (data_key_fin, data_key_inf, xlabel, title, base_filename, xlim)
plot_specs = [
    ("wnnd_out", "wnnd_out", "Weighted nearest-neighbor degree ($D^{out}_i$)", "Mutualistic dynamics", "scatter_wnnd_out_vs_threshold.png",
     None)
]

# ------ 5.2 Main plotting loop ------
for key_fin, key_inf, xlabel, title, fname, xl in plot_specs:
    if key_fin not in plot_fin:
        print(f"[warn] key '{key_fin}' was not collected, skipping plot {fname}")
        continue
    scatter_colored(
        x_f=plot_fin[key_fin],
        y_f=plot_fin["threshold"],
        c_f=plot_fin["color"],
        x_i=plot_inf[key_inf],
        c_i=plot_inf["color"],
        xlabel=xlabel,
        title=title,
        fname=fname,
        xlim=xl
    )