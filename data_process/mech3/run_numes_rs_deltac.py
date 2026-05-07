import math
import pickle
import os
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.nn.functional as F
import networkx as nx
import torchdiffeq as ode
import sys
import functools
import scipy.io as scio
from utils import *
import argparse
from tqdm import tqdm
import json
import random
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import pickle
from functools import partial
from src.functions.BuildNetwork import build_network
from src.functions.onlyGCC import only_gcc_function
from scipy.integrate import solve_ivp


parser = argparse.ArgumentParser()
parser.add_argument('--method', type=str,
                    choices=['dopri5', 'adams', 'explicit_adams', 'fixed_adams', 'tsit5', 'euler', 'midpoint',
                             'rk4'],
                    default='euler')
parser.add_argument('--rtol', type=float, default=0.01,
                    help='optional float64 Tensor specifying an upper bound on relative error, per element of y')
parser.add_argument('--atol', type=float, default=0.001,
                    help='optional float64 Tensor specifying an upper bound on absolute error, per element of y')
parser.add_argument('--T', type=float, default=200., help='Terminal Time')
parser.add_argument('--time_tick', type=int, default=100)
parser.add_argument('--mech', type=int, default=3)
parser.add_argument('--noise', type=int, default=0)
parser.add_argument('--eta', type=float, default=0)
parser.add_argument('--mu', type=float, default=3.5)
parser.add_argument('--delta', type=float, default=2)
parser.add_argument('--idx', type=int, default=0)
parser.add_argument('--release', type=bool, default=True)
args = parser.parse_args()

if args.idx == 0:
    args.mu = 3.5
    args.delta = 2

def run_ode(x0, A, mu, d, t_eval, T=200.):

    sol_unforced = solve_ivp(
        fun=neuronal_dynamics_equations,
        t_span=(0, T),
        y0=x0,
        args=(A, mu, d),
        method='RK45',
        t_eval=t_eval,
        rtol=1e-2,
        atol=1e-3
    )

    X_final = sol_unforced.y[:, -1]
    x_eff_val = x_eff_i(A, X_final)

    return x_eff_val, X_final, sol_unforced.y[:, :]


def process_single_network(network_data):
    """Process a single network in parallel"""
    i, A_i, mu, d, t_eval, args_obj = network_data

    X_last_mean_list = []
    numerical_all_list = []
    num_nodes = len(A_i)

    print(f"\n===== Network {i + 1} =====")
    print(f"A_i shape={A_i.shape}")

    beta_eff = beta_eff_i(A_i)

    x0 = np.zeros(num_nodes, dtype=np.float32)
    x_eff_val_zero, X_unforced_last, numerical_all = run_ode(
        x0, A=A_i, mu=mu, d=d, t_eval=t_eval
    )
    X_last_mean_list.append(np.mean(X_unforced_last))
    numerical_all_list.append(numerical_all.T)

    threshold_zero = 10 * x_eff_val_zero

    for _ in range(14):
        x = random.uniform(-2, 1)
        x0 = np.ones(num_nodes, dtype=np.float32) * 10 ** x

        _, X_unforced_last, numerical_all = run_ode(
            x0, A=A_i, mu=mu, d=d, t_eval=t_eval
        )
        X_last_mean_list.append(np.mean(X_unforced_last))
        numerical_all_list.append(numerical_all.T)


    x0 = np.ones(num_nodes, dtype=np.float32) * 5
    x_eff_val_five, X_unforced_last, numerical_all = run_ode(
        x0, A=A_i, mu=mu, d=d, t_eval=t_eval
    )
    X_last_mean_list.append(np.mean(X_unforced_last))
    numerical_all_list.append(numerical_all.T)

    threshold_five = 0.6 * x_eff_val_five

    numerical_all = np.stack(numerical_all_list, axis=0)


    max_X_last_mean = max(X_last_mean_list)
    min_X_last_mean = min(X_last_mean_list)

    if abs(max_X_last_mean - min_X_last_mean) > 3:

        resilience = 1

        tolerance = 1e-1
        max_iterations = 50

        conditions = {
            'type': 'BC',
            'T': args.T,
            'time_tick': args.time_tick

        }

        max_nested_workers = max(1, min(10, multiprocessing.cpu_count() // 10))

        args_list = [
            (node_index, A_i, args_obj, conditions, 0, args_obj.release, 'Neuronal dynamics',
             threshold_zero, threshold_five, tolerance, max_iterations)
            for node_index in range(num_nodes)
        ]

        with ProcessPoolExecutor(max_workers=max_nested_workers) as executor:
            delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
        delta_c = np.array(delta_c)
    else:
        if min_X_last_mean > 3.5:
            resilience = 2

            delta_c = np.zeros(num_nodes)
        else:
            resilience = 0

            delta_c = np.full(num_nodes, np.inf)

    return i, numerical_all, resilience, delta_c, beta_eff


if __name__ == "__main__":

    paths = [
        './As.pkl'
    ]


    with open(paths[0], 'rb') as f:
        As = pickle.load(f)

    T = 200.
    t_eval = torch.linspace(0., 200., 100)

    parallel_args = []
    for i in range(len(As)):
        A_i = np.array(As[i])
        parallel_args.append((i, A_i, args.mu, args.delta, t_eval, args))


    total_networks = len(As)
    available_cores = multiprocessing.cpu_count()
    print(f"Available CPU cores: {available_cores}")

    max_workers = min(total_networks, max(1, int(available_cores * 0.6)))
    print(f"Using {max_workers} parallel workers for network processing")


    numerical_alls_new = [None] * total_networks
    rs_new = [None] * total_networks
    delta_cs_new = [None] * total_networks
    beta_effs = [None] * total_networks

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_single_network, parallel_args))


    for i, numerical_all, resilience, delta_c, beta_eff in results:
        numerical_alls_new[i] = numerical_all
        rs_new[i] = resilience
        delta_cs_new[i] = delta_c
        beta_effs[i] = beta_eff

    if args.mech == 3:

        beta_eff_c = 6.61
        b_eff = np.array(beta_effs)
        basers = (b_eff > beta_eff_c).astype(int)
        basers_list = basers.tolist()


    if not os.path.exists('./mech_{}_new/'.format(args.mech)):
        os.mkdir('./mech_{}_new/'.format(args.mech))

    with open('./mech_{}_new/numes_{}.pkl'.format(args.mech, args.idx), 'wb') as f:
        pickle.dump(numerical_alls_new, f)

    with open('./mech_{}_new/rs_{}.pkl'.format(args.mech, args.idx), 'wb') as f:
        pickle.dump(rs_new, f)

    with open('./mech_{}_new/delta_c_{}.pkl'.format(args.mech, args.idx), 'wb') as f:
        pickle.dump(delta_cs_new, f)

    with open('./mech_{}_new/basers_{}.pkl'.format(args.mech, args.idx), 'wb') as f:
        pickle.dump(basers_list, f)
