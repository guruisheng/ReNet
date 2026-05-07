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
import matplotlib.pyplot as plt
from scipy import sparse, linalg
from scipy.stats import kendalltau
from numpy.linalg import eigvals          # ⬅︎ 新增，用来取 λmax
import networkx as nx
from networkx.algorithms.centrality import katz_centrality_numpy   # ⬅︎ 新增显式引用


# ---------------------------------------------------------------------------
# 0. Utility: BCa CI for Kendall τ  (identical to original)
# ---------------------------------------------------------------------------

def _jackknife_stat(x: np.ndarray, y: np.ndarray):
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
        # eigenvector
        # "eig_in", "eig_out", "norm_eig_in", "norm_eig_out",
        # eigenvector  -> katz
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
Y_INF = 20.0  # y‑coord for ∞ nodes in scatter
# a) 常量修正
INF_PLOT_Y = Y_INF  # 或直接把函数里改成 Y_INF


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

        # 3.1 Basic directional metrics --------------------------------------------------
        mask_pos = (A > 1e-12)  # sparsity mask for unweighted deg
        deg_out = mask_pos.sum(axis=1).astype(float)
        str_out = A.sum(axis=1)
        str_in = A.sum(axis=0)
        # wnnd (weighted NN degree) – follow outgoing & incoming directions
        wnnd_out = A @ str_out  # Σ_j A_ij * k_out_j

        # 3.2 NetworkX directed graph ---------------------------------------------------
        G = nx.from_numpy_array(A, create_using=nx.DiGraph())
        G.remove_edges_from(nx.selfloop_edges(G))

        # 3.3 Betweenness (directed OK) -------------------------------------------------
        bc_dict = nx.betweenness_centrality(G, weight="weight", normalized=False) if G.number_of_edges() else {i: 0 for
                                                                                                               i in
                                                                                                               range(N)}
        bc = np.array([bc_dict[i] for i in range(N)])

        # 3.4 Closeness (distance = 1/weight) -------------------------------------------
        dist_attr = {(u, v): 1 / w for u, v, w in G.edges(data="weight", default=1.0)}
        nx.set_edge_attributes(G, dist_attr, "dist")
        cl_out_dict = nx.closeness_centrality(G.reverse(copy=False), distance="dist")
        cl_out = np.array([cl_out_dict[i] for i in range(N)])

        # -----------------------------------------------------------------
        # 3.5 Katz centrality  (替换原 eigenvector 部分)
        # -----------------------------------------------------------------
        # Katz 要求 α < 1/λ_max ；取 0.9/λ_max 保险
        lambda_max = max(abs(eigvals(A))) + 1e-12
        alpha_val = 0.9 / lambda_max

        # out-Katz：正常方向 (行 = out)
        katz_out_dict = katz_centrality_numpy(
            G.reverse(copy=False), alpha=alpha_val, beta=1.0, normalized=False, weight="weight"
        )

        katz_out = np.array([katz_out_dict[i] for i in range(N)], dtype=float)

        # 3.7 Resilience centrality (directed) ------------------------------------------
        din, dout = str_in, str_out  # use weighted degrees (strengths)
        num = 3.0 * din * dout
        denom1 = np.dot(din, dout) + 1e-12
        denom2 = din.sum() + 1e-12
        Ri = num / denom1 - (din + dout) / denom2
        norm_Ri = Ri / (Ri.max() + 1e-12)

        # 3.9 Collect features -----------------------------------------------------------
        for i in range(N):
            tgt = plot_inf if node_class[i] == 1 else plot_fin
            col = "blue" if node_bin[i] == 0 else "red"
            # raw
            tgt["deg_out"].append(deg_out[i])
            tgt["str_out"].append(str_out[i])
            tgt["wnnd_out"].append(wnnd_out[i])
            # betweenness
            tgt["bc"].append(bc[i])
            # closeness
            tgt["cl_out"].append(cl_out[i])
            # --- katz centrality -------------------------------------------------
            tgt["katz_out"].append(katz_out[i])
            # resilience
            tgt["resilience"].append(Ri[i])
            tgt["norm_resilience"].append(norm_Ri[i])
            # misc
            tgt["threshold"].append(Y_INF if node_class[i] == 1 else float(delta_c[i]))
            tgt["color"].append(col)
            processed_nodes += 1

    except Exception as e:
        print(f"Network {g_idx} skipped: {e}")
        skipped_nets += 1
        continue

print(f"Networks processed: {n_net - skipped_nets}/{n_net}; total nodes: {processed_nodes}")

# ---------------------------------------------------------------------------
# 4. Plotting unchanged – call original scatter_colored(...) functions here
#     (omitted for brevity – reuse the definitions from the undirected script).
# ---------------------------------------------------------------------------


# ---------- 4. 绘图函数（更新版，带 BCa‑CI） ----------
plt.style.use("seaborn-v0_8-whitegrid")


def _scatter_subset(x, y, mask, color, marker, label):
    if np.any(mask):
        plt.scatter(np.asarray(x)[mask], np.asarray(y)[mask],
                    c=color, marker=marker, alpha=0.5, s=20, label=label)


def scatter_colored(x_f, y_f, c_f,
                    x_i, c_i,
                    xlabel, title, fname,
                    *, xlim=None, B: int = 5000):
    """绘制散点并在 legend 中展示 Kendall τ、p 值与 BCa‑CI。"""
    # ---------- 1. 统计量 ----------
    tau_obs, ci_low, ci_high = bootstrap_kendall_bca(np.asarray(x_f), np.asarray(y_f), B=B)
    pval = kendalltau(x_f, y_f, nan_policy="omit").pvalue

    tau_label = (f"τ = {tau_obs:.3f}  CI95% [ {ci_low:.3f}, {ci_high:.3f} ]  "
                 f"p = {pval:.1e}")

    # ---------- 2. 绘图 ----------
    plt.figure(figsize=(12, 8))

    _scatter_subset(x_f, y_f, (c_f == "blue"), "blue", "o", "易重燃 (finite)")
    _scatter_subset(x_f, y_f, (c_f == "red"), "red", "o", "难重燃 (finite)")
    _scatter_subset(x_i, [INF_PLOT_Y]*len(x_i), (c_i == "blue"), "blue", "x", "易重燃 (∞)")
    _scatter_subset(x_i, [INF_PLOT_Y]*len(x_i), (c_i == "red"), "red", "x", "难重燃 (∞)")

    plt.plot([], [], ' ', label=tau_label)

    plt.xlabel(xlabel)
    plt.ylabel(r"Node reigniting threshold ($\delta_{c,i}$)")
    plt.title(title)
    plt.ylim(0, INF_PLOT_Y + 2)
    if xlim:
        plt.xlim(*xlim)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    print(f"Saved {fname}  |  {tau_label}")


# ---------- 5. 散点图示例 ----------
# ------ 4.1 待绘制指标清单 ------
# 每个条目: ( data_key_in_plot_fin,     # 1
#             data_key_in_plot_inf,     # 2 (通常同名)
#             xlabel(横轴标签),          # 3
#             title,                    # 4
#             filename,                 # 5
#             xlim )                    # 6  (None = 不限定)
plot_specs = [
    # --- 度 / strength / WNND -------------------------------------------------
    ("deg_out",       "deg_out",       "Out-degree $k^{out}_i$",              "Out-degree vs. threshold",              "scatter_deg_out_vs_threshold.png",       None),
    ("str_out",       "str_out",       "Out-strength $s^{out}_i$",            "Out-strength vs. threshold",            "scatter_strength_out_vs_threshold.png",  None),
    ("wnnd_out",      "wnnd_out",      "WNND-out $D^{out}_i$",                "WNND-out vs. threshold",                "scatter_wnnd_out_vs_threshold.png",      None),
    # --- Betweenness -----------------------------------------------------------
    ("bc",            "bc",            "Betweenness $B_i$",                   "Betweenness vs. threshold",             "scatter_bc_vs_threshold.png",            None),
    # --- Closeness -------------------------------------------------------------
    ("cl_out",        "cl_out",        "Out-closeness $C^{out}_i$",           "Out-closeness vs. threshold",           "scatter_closeness_out_vs_threshold.png", None),
    # --- Katz ------------------------------------------------------------
    ("katz_out",       "katz_out",       "Out-Katz $K^{out}_i$",    "Out-Katz vs. threshold",     "scatter_katz_out_vs_threshold.png",     None),
    # --- Resilience ------------------------------------------------------------
    ("resilience",       "resilience",       "Resilience centrality $R_i$",        "Resilience vs. threshold",               "scatter_resilience_vs_threshold.png",     None),
]

# ------ 4.2 主循环绘图 ------
for key_fin, key_inf, xlabel, title, fname, xl in plot_specs:
    if key_fin not in plot_fin:          # 避免忘记收集导致 KeyError
        print(f"[warn] key '{key_fin}' 未收集，跳过绘图 {fname}")
        continue
    scatter_colored(
        plot_fin[key_fin], plot_fin["threshold"], np.array(plot_fin["color"]),
        plot_inf[key_inf], np.array(plot_inf["color"]),
        xlabel, title, fname,
        xlim=xl
    )