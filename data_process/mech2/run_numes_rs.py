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
cores = multiprocessing.cpu_count() // 2

if args.idx == 0:
    args.f = 1
    args.h = 2
    args.B = 1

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
    i, A_i, f, h, B, args_obj, t_eval = network_data

    X_last_mean_list = []
    numerical_all_list = []
    num_nodes = len(A_i)

    print(f"\n===== Network {i + 1} =====")
    print(f"A_i shape={A_i.shape}")
    x0 = np.ones(num_nodes, dtype=np.float32) * random.randint(3, 10)
    _, X_unforced_last, numerical_all = run_ode(
        x0, A=A_i, b=B, f=f, h=h, t_eval=t_eval
    )
    X_last_mean_list.append(np.mean(X_unforced_last))
    numerical_all_list.append(numerical_all.T)

    for _ in range(14):
        x0 = np.ones(num_nodes, dtype=np.float32) * random.randint(3, 10)

        _, X_unforced_last, numerical_all = run_ode(
            x0, A=A_i, b=B, f=f, h=h, t_eval=t_eval
        )
        X_last_mean_list.append(np.mean(X_unforced_last))
        numerical_all_list.append(numerical_all.T)

    
    x0 = np.ones(num_nodes, dtype=np.float32) * random.randint(3, 10)
    _, X_unforced_last, numerical_all = run_ode(
        x0, A=A_i, b=B, f=f, h=h, t_eval=t_eval
    )
    X_last_mean_list.append(np.mean(X_unforced_last))
    numerical_all_list.append(numerical_all.T)

    numerical_all = np.stack(numerical_all_list, axis=0)

    final_mean = np.mean(X_last_mean_list)

    if final_mean < 1e-3:
        resilience = 0

    else:
        resilience = 1

    return i, numerical_all, resilience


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
        parallel_args.append((i, A_i, args.f, args.h, args.B, args, t_eval))

    total_networks = len(As)
    available_cores = multiprocessing.cpu_count()
    print(f"Available CPU cores: {available_cores}")

    max_workers = min(total_networks, max(1, int(available_cores * 0.6)))
    print(f"Using {max_workers} parallel workers for network processing")

    numerical_alls_new = [None] * total_networks
    rs_new = [None] * total_networks

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_single_network, parallel_args))

    for i, numerical_all, resilience in results:
        numerical_alls_new[i] = numerical_all
        rs_new[i] = resilience

    with open('./numes.pkl', 'wb') as f:
        pickle.dump(numerical_alls_new, f)

    with open('./rs.pkl', 'wb') as f:
        pickle.dump(rs_new, f)

    