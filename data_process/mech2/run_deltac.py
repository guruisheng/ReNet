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
parser.add_argument('--rtol', type=float, default=0.01,
                    help='optional float64 Tensor specifying an upper bound on relative error, per element of y')
parser.add_argument('--atol', type=float, default=0.001,
                    help='optional float64 Tensor specifying an upper bound on absolute error, per element of y')
parser.add_argument('--T', type=float, default=200., help='Terminal Time')
parser.add_argument('--time_tick', type=int, default=100)
parser.add_argument('--mech', type=int, default=2)
parser.add_argument('--noise', type=int, default=0)
parser.add_argument('--eta', type=float, default=0)
parser.add_argument('--f', type=float, default=1)
parser.add_argument('--h', type=float, default=2)
parser.add_argument('--B', type=float, default=1)
parser.add_argument('--idx', type=int, default=0)
parser.add_argument('--release', type=bool, default=True)
args = parser.parse_args()
cores = multiprocessing.cpu_count()

if args.idx == 0:
    args.f = 1
    args.h = 2
    args.B = 1
elif args.idx == 1:
    args.f = 1
    args.h = 2
    args.B = 2
elif args.idx == 2:
    args.f = 1
    args.h = 3
    args.B = 2.3
elif args.idx == 3:
    args.f = 1
    args.h = 2
    args.B = 2.3
elif args.idx == 4:
    args.f = 1
    args.h = 2
    args.B = 1.7
elif args.idx == 5:
    args.f = 1
    args.h = 3
    args.B = 2.5
elif args.idx == 6:
    args.f = 1
    args.h = 3
    args.B = 2
elif args.idx == 7:
    args.f = 1
    args.h = 2
    args.B = 2.8
elif args.idx == 8:
    args.f = 1
    args.h = 3
    args.B = 2.8
elif args.idx == 9:
    args.f = 1
    args.h = 3
    args.B = 3.5
elif args.idx == 10:
    args.f = 1
    args.h = 2
    args.B = 3.5
elif args.idx == 11:
    args.f = 1
    args.h = 2
    args.B = 4.25
elif args.idx == 12:
    args.f = 1
    args.h = 3
    args.B = 4.7

else:
    raise NotImplementedError


def run_ode(x0, A, b, f, h, t_eval, T=200.):

    sol_unforced = solve_ivp(
        fun=gene_regulatory_dynamics_equations,
        t_span=(0, T),
        y0=x0,
        args=(A, b, f, h),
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
    i, A_i, rs_i, f, h, B, args_obj = network_data

    X_last_mean_list = []
    
    num_nodes = len(A_i)

    print(f"\n===== Network {i + 1} =====")
    print(f"A_i shape={A_i.shape}, resilience_label_odeint={rs_i}")

    threshold_zero = 0.1

    if rs_i == 0:
        print(f"Network {i + 1}, non-resilience, set delta_c = inf.")
        delta_c = np.full(num_nodes, np.inf)

    else:
        print(f"Network {i + 1}, resilience, calculating delta_c.")

        x0 = np.ones(num_nodes, dtype=np.float32) * 10
        xeff_val_ten, X_unforced_last, numerical_all = run_ode(
            x0, A=A_i, b=B, f=f, h=h, t_eval=torch.linspace(0., 200., 100)
        )
        
        threshold_ten = 0.6 * xeff_val_ten

        tolerance = 1e-1
        max_iterations = 50

        conditions = {
            'T': 200.,
            'time_tick': 100
        }

        max_nested_workers = max(1, min(10, multiprocessing.cpu_count() // 10))

        args_list = [
            (node_index, A_i, args_obj, conditions, 0, args_obj.release, 'Gene regulatory dynamics',
             threshold_zero, threshold_ten, tolerance, max_iterations)
            for node_index in range(num_nodes)
        ]

        with ProcessPoolExecutor(max_workers=max_nested_workers) as executor:
            delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
        delta_c = np.array(delta_c)

    return i, delta_c


if __name__ == "__main__":
    
    paths = [
        './As.pkl',
        './rs.pkl'
    ]

    
    with open(paths[0], 'rb') as f:
        As = pickle.load(f)
    with open(paths[1], 'rb') as f:
        rs = pickle.load(f)

    T = 200.

    parallel_args = []
    for i in range(len(As)):
        A_i = np.array(As[i])
        parallel_args.append((i, A_i, rs[i], args.f, args.h, args.B, args))

    total_networks = len(As)
    available_cores = multiprocessing.cpu_count()
    print(f"Available CPU cores: {available_cores}")

    max_workers = min(total_networks, max(1, int(available_cores * 0.6)))
    print(f"Using {max_workers} parallel workers for network processing")

    delta_cs = [None] * total_networks

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_single_network, parallel_args))

    for i, delta_c in results:
        delta_cs[i] = delta_c

    with open('./delta_c_mech_2_idx_{}.pkl'.format(args.idx), 'wb') as f:
        pickle.dump(delta_cs, f)


