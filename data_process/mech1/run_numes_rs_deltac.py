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
parser.add_argument('--type', type=str, default='node')
parser.add_argument('--filename', type=str, default='net1_2', help='File Name')
parser.add_argument('--low', type=int, default=1)
parser.add_argument('--high', type=int, default=6)
parser.add_argument('--per', type=int, default=21)
parser.add_argument('--usenet', type=int, default=1)
parser.add_argument('--mech', type=int, default=1)
parser.add_argument('--noise', type=int, default=0)
parser.add_argument('--eta', type=float, default=0)
parser.add_argument('--B', type=float, default=0.1)
parser.add_argument('--C', type=float, default=1)
parser.add_argument('--K', type=float, default=5)
parser.add_argument('--D', type=float, default=5)
parser.add_argument('--E', type=float, default=0.9)
parser.add_argument('--H', type=float, default=0.1)
parser.add_argument('--idx', type=int, default=0)
parser.add_argument('--observation_number', type=int, default=15)  
parser.add_argument('--name_of_model', type=str, default='MM')  
parser.add_argument('--release', type=bool, default=True)  
args = parser.parse_args()
cores = multiprocessing.cpu_count()

if args.idx == 0:
    args.B = 0.1
    args.C = 1
    args.K = 5
    args.D = 5
    args.E = 0.9
    args.H = 0.1
elif args.idx == 1:
    args.B = 0.13
    args.C = 1
    args.K = 5
    args.D = 5
    args.E = 0.9
    args.H = 0.1
elif args.idx == 2:
    args.B = 0.1
    args.C = 1.5
    args.K = 4.5
    args.D = 5
    args.E = 0.9
    args.H = 0.1
elif args.idx == 3:
    args.B = 0.1
    args.C = 1.2
    args.K = 10
    args.D = 5
    args.E = 0.9
    args.H = 0.1
elif args.idx == 4:
    args.B = 0.1
    args.C = 0.6
    args.K = 8
    args.D = 5
    args.E = 0.9
    args.H = 0.1
elif args.idx == 5:
    args.B = 0.1
    args.C = 1
    args.K = 5
    args.D = 6.5
    args.E = 0.3
    args.H = 1.2
elif args.idx == 6:
    args.B = 0.1
    args.C = 1
    args.K = 5
    args.D = 3.5
    args.E = 0.6
    args.H = 1.8
elif args.idx == 7:
    args.B = 0.1
    args.C = 1
    args.K = 5
    args.D = 5.7
    args.E = 1
    args.H = 0.5
elif args.idx == 8:
    args.B = 0.1
    args.C = 1.5
    args.K = 4.5
    args.D = 3.5
    args.E = 0.6
    args.H = 1.8
elif args.idx == 9:
    args.B = 0.1
    args.C = 0.6
    args.K = 8
    args.D = 6.5
    args.E = 0.3
    args.H = 1.2
elif args.idx == 10:
    args.B = 0.1
    args.C = 1.2
    args.K = 10
    args.D = 5.7
    args.E = 1
    args.H = 0.5


def node_remove_data(args, remove_num, type_net):

    ori_path = '../ori_empirical_networks/'
    filename = args.filename
    filepath = ori_path + filename + '.mat'
    if type_net == 1:
        A = loadmat(filepath, mat_name='A')  
    elif type_net == 2:
        A = loadmat(filepath, mat_name='B')  
    else:
        raise NotImplementedError
    A = torch.from_numpy(A).to(torch.float32)
    
    t = torch.linspace(0., args.T, args.time_tick)
    A = node_removal(remove_num, A)  

    A2 = A.numpy()
    G2 = nx.from_numpy_array(A2)
    degree_correlation_coefficient = nx.degree_pearson_correlation_coefficient(G2, weight='weight')

    num_nodes = len(A)
    idx = torch.nonzero(A).T
    data = A[idx[0], idx[1]]
    A = torch.sparse_coo_tensor(idx, data, A.shape)

    if args.mech == 1:
        
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)  
            numerical_all = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)

            y_0_threshold_final = numerical_all[:, -1, :].squeeze(0)
            y_0_threshold_final_np = y_0_threshold_final.cpu().numpy()
            
            threshold = 10 * x_eff_i(A.to_dense().numpy(), y_0_threshold_final_np)

            for i in range(args.observation_number - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)  

                numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)

            x_0 = (torch.ones((num_nodes,1)) * 10).to(torch.float32)
            numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)

            numerical_all_mean = numerical_all.mean(dim=2)

            max = numerical_all_mean.max(dim=0)[0][-1].item()  
            min = numerical_all_mean.min(dim=0)[0][-1].item()  
            if abs(max - min) > 4:
                resilience = 0  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())
                tolerance = 1e-1
                max_iterations = 50

                conditions = {
                    'type': 'BC',  
                    'free_value': 0.1,
                    'T': args.T,
                    'time_tick': args.time_tick,
                    'name_of_model': args.name_of_model
                }

                args_list = [
                    (i, A, args, conditions, 0, args.release, 'Mutualistic dynamics', threshold, tolerance,
                     max_iterations)
                    for i in range(num_nodes)
                ]

                with ProcessPoolExecutor(max_workers=cores) as executor:
                    delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
                delta_c = np.array(delta_c)

            else:
                resilience = 1  

                A = A.to_dense()  
                beta_eff = beta_eff_i(A.numpy())
                delta_c = np.zeros(num_nodes)

    elif args.mech == 2:
        
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
            numerical_all = ode.odeint(GeneDynamics(A,1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((args.observation_number - 1) / 2)):
                x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
                numerical_res = ode.odeint(GeneDynamics(A,1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0) 
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:,-1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    elif args.mech == 3:
        
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 5).to(torch.float32)
            numerical_all = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(args.observation_number - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)
                numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)
            numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 3:
                resilience = 0
            else:
                if min > 3.5:
                    resilience = 1
                else:
                    resilience = 0

    elif args.mech == 4:
        
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * random.uniform(0.01, 0.5)).to(torch.float32)
            numerical_all = ode.odeint(SISDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(args.observation_number - 1):
                x_0 = (torch.ones((num_nodes, 1)) * random.uniform(0.01, 0.5)).to(torch.float32)
                numerical_res = ode.odeint(SISDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:,-1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    A = A.to_dense()  
    return A, numerical_all, resilience, degree_correlation_coefficient, delta_c, beta_eff


def link_remove_data_highk(args, remove_num, type_net):
    ori_path = '../ori_empirical_networks/'
    filename = args.filename
    filepath = ori_path + filename + '.mat'

    if type_net == 1:
        A = loadmat(filepath, mat_name='A')  
    elif type_net == 2:
        A = loadmat(filepath, mat_name='B')  
    else:
        raise NotImplementedError
    A = torch.from_numpy(A).to(torch.float32)
    t = torch.linspace(0., args.T, args.time_tick)
    A = link_remove_highk(remove_num, A)  

    A2 = A.numpy()  
    
    G2 = nx.from_numpy_array(A2)  
    
    degree_correlation_coefficient = nx.degree_pearson_correlation_coefficient(G2, weight='weight')

    num_nodes = len(A)
    idx = torch.nonzero(A).T
    data = A[idx[0], idx[1]]
    A = torch.sparse_coo_tensor(idx, data, A.shape)
    if args.mech == 1:

        with torch.no_grad():
            
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)
            numerical_all = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)

            y_0_threshold_final = numerical_all[:, -1, :].squeeze(0)  
            y_0_threshold_final_np = y_0_threshold_final.cpu().numpy()
            
            threshold = 10 * x_eff_i(A.to_dense().numpy(), y_0_threshold_final_np)

            for i in range(args.observation_number - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)
                numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            x_0 = (torch.ones((num_nodes,1)) * 10).to(torch.float32)
            numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 4:
                resilience = 0  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())
                tolerance = 1e-1
                max_iterations = 50

                conditions = {
                    'type': 'BC',  
                    'free_value': 0.1,
                    'T': args.T,
                    'time_tick': args.time_tick,
                    'name_of_model': args.name_of_model
                }


                args_list = [
                    (i, A, args, conditions, 0, args.release, 'Mutualistic dynamics', threshold, tolerance,
                     max_iterations)
                    for i in range(num_nodes)
                ]

                with ProcessPoolExecutor(max_workers=cores) as executor:
                    delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
                delta_c = np.array(delta_c)

            else:
                resilience = 1  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())

                
                delta_c = np.zeros(num_nodes)

    elif args.mech == 2:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 2).to(torch.float32)
            numerical_all = ode.odeint(GeneDynamics(A,1), x_0, t, method='rk4').unsqueeze(0).squeeze(-1)
            for i in range(int((initial_condition_number - 1) / 2)):
                x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
                numerical_res = ode.odeint(GeneDynamics(A,1), x_0, t, method='rk4').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0) 
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:,-1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    elif args.mech == 3:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 5).to(torch.float32)
            numerical_all = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((initial_condition_number - 1) / 2) - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)
                numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)
            numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 3:
                resilience = 0
            else:
                if min > 3.5:
                    resilience = 1
                else:
                    resilience = 0
    A = A.to_dense()
    return A, numerical_all, resilience, degree_correlation_coefficient, delta_c, beta_eff


def link_remove_data_highk_2(args, remove_num, type_net):
    ori_path = '../ori_empirical_networks/'
    filename = args.filename
    filepath = ori_path + filename + '.mat'

    if type_net == 1:
        A = loadmat(filepath, mat_name='A')  
    elif type_net == 2:
        A = loadmat(filepath, mat_name='B')  
    else:
        raise NotImplementedError
    A = torch.from_numpy(A).to(torch.float32)
    t = torch.linspace(0., args.T, args.time_tick)
    A = link_remove_highk_2(remove_num, A)  

    
    A2 = A.numpy()  
    
    G2 = nx.from_numpy_array(A2)  
    
    degree_correlation_coefficient = nx.degree_pearson_correlation_coefficient(G2, weight='weight')

    num_nodes = len(A)
    idx = torch.nonzero(A).T
    data = A[idx[0], idx[1]]
    A = torch.sparse_coo_tensor(idx, data, A.shape)
    if args.mech == 1:

        with torch.no_grad():
            
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)
            numerical_all = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)

            y_0_threshold_final = numerical_all[:, -1, :].squeeze(0)  
            y_0_threshold_final_np = y_0_threshold_final.cpu().numpy()
            
            threshold = 10 * x_eff_i(A.to_dense().numpy(), y_0_threshold_final_np)

            for i in range(args.observation_number - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)
                numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            x_0 = (torch.ones((num_nodes,1)) * 10).to(torch.float32)
            numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 4:
                resilience = 0  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())

                tolerance = 1e-1
                max_iterations = 50

                conditions = {
                    'type': 'BC',  
                    'free_value': 0.1,
                    'T': args.T,
                    'time_tick': args.time_tick,
                    'name_of_model': args.name_of_model
                }

                args_list = [
                    (i, A, args, conditions, 0, args.release, 'Mutualistic dynamics', threshold, tolerance,
                     max_iterations)
                    for i in range(num_nodes)
                ]

                with ProcessPoolExecutor(max_workers=cores) as executor:
                    delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
                delta_c = np.array(delta_c)

            else:
                resilience = 1  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())

                delta_c = np.zeros(num_nodes)

    elif args.mech == 2:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 2).to(torch.float32)
            numerical_all = ode.odeint(GeneDynamics(A,1), x_0, t, method='rk4').unsqueeze(0).squeeze(-1)
            for i in range(int((initial_condition_number - 1) / 2)):
                x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
                numerical_res = ode.odeint(GeneDynamics(A,1), x_0, t, method='rk4').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0) 
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:,-1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    elif args.mech == 3:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 5).to(torch.float32)
            numerical_all = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((initial_condition_number - 1) / 2) - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)
                numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)
            numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 3:
                resilience = 0
            else:
                if min > 3.5:
                    resilience = 1
                else:
                    resilience = 0
    A = A.to_dense()
    return A, numerical_all, resilience, degree_correlation_coefficient, delta_c, beta_eff


def link_remove_data(args, remove_num, type_net):
    ori_path = '../ori_empirical_networks/'
    filename = args.filename
    filepath = ori_path + filename + '.mat'
    M = loadmat(filepath, mat_name='M')  
    t = torch.linspace(0., args.T, args.time_tick)
    if type_net == 1:  
        A = link_removal(remove_num, 1, M)
    elif type_net == 2:  
        A = link_removal(remove_num, 2, M)

    
    A2 = A.numpy()
    
    G2 = nx.from_numpy_array(A2)  
    
    degree_correlation_coefficient = nx.degree_pearson_correlation_coefficient(G2, weight='weight')

    
    num_nodes = len(A)
    idx = torch.nonzero(A).T
    data = A[idx[0], idx[1]]
    A = torch.sparse_coo_tensor(idx, data, A.shape)

    if args.mech == 1:
        
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * 0).to(torch.float32)  
            numerical_all = ode.odeint(MutualDynamics(A, args.B, args.K, args.C, args.D, args.E, args.H), x_0, t,
                                       method='dopri5').unsqueeze(0).squeeze(-1)

            y_0_threshold_final = numerical_all[:, -1, :].squeeze(0)  
            y_0_threshold_final_np = y_0_threshold_final.cpu().numpy()
            
            threshold = 10 * x_eff_i(A.to_dense().numpy(), y_0_threshold_final_np)

            for i in range(args.observation_number - 1):
                
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes, 1)) * 10 ** x).to(torch.float32)  

                numerical_res = ode.odeint(MutualDynamics(A, args.B, args.K, args.C, args.D, args.E, args.H), x_0, t,
                                           method='dopri5').unsqueeze(0).squeeze(-1)

                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)  

            
            x_0 = (torch.ones((num_nodes, 1)) * 10).to(torch.float32)
            numerical_res = ode.odeint(MutualDynamics(A, args.B, args.K, args.C, args.D, args.E, args.H), x_0, t,
                                       method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res), dim=0)

            numerical_all_mean = numerical_all.mean(dim=2)

            max = numerical_all_mean.max(dim=0)[0][-1].item()  
            min = numerical_all_mean.min(dim=0)[0][-1].item()  
            if abs(max - min) > 4:
                resilience = 0  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())

                tolerance = 1e-1
                max_iterations = 50

                conditions = {
                    'type': 'BC',  
                    'free_value': 0.1,
                    'T': args.T,
                    'time_tick': args.time_tick,
                    'name_of_model': args.name_of_model
                }

                
                args_list = [
                    (i, A, args, conditions, 0, args.release, 'Mutualistic dynamics', threshold, tolerance,
                     max_iterations)
                    for i in range(num_nodes)
                ]

                
                with ProcessPoolExecutor(max_workers=cores) as executor:
                    delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
                delta_c = np.array(delta_c)

            else:
                resilience = 1  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())

                
                delta_c = np.zeros(num_nodes)

    elif args.mech == 2:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * random.randint(3, 10)).to(torch.float32)
            numerical_all = ode.odeint(GeneDynamics(A, 1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((max_time - 1) / 2)):
                x_0 = (torch.ones((num_nodes, 1)) * random.randint(3, 10)).to(torch.float32)
                numerical_res = ode.odeint(GeneDynamics(A, 1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)  
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:, -1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    elif args.mech == 3:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * 5).to(torch.float32)
            numerical_all = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((max_time - 1) / 2) - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes, 1)) * 10 ** x).to(torch.float32)
                numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)
            x_0 = (torch.ones((num_nodes, 1)) * 0).to(torch.float32)
            numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res), dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 3:
                resilience = 0
            else:
                if min > 3.5:
                    resilience = 1
                else:
                    resilience = 0

    A = A.to_dense()  
    return A, numerical_all, resilience, degree_correlation_coefficient, delta_c, beta_eff


def weight_change_data(args, type_net, change_rate, initial_condition_number=10):

    ori_path = '../ori_empirical_networks/'
    filename = args.filename
    filepath = ori_path + filename + '.mat'
    if type_net == 1:
        A = loadmat(filepath, mat_name='A')
    elif type_net == 2:
        A = loadmat(filepath, mat_name='B')
    else:
        raise NotImplementedError
    A = torch.from_numpy(A).to(torch.float32)
    t = torch.linspace(0., args.T, args.time_tick)
    A = weight_change(change_rate, A)  

    A2 = A.numpy()
    
    G2 = nx.from_numpy_array(A2)  
    
    degree_correlation_coefficient = nx.degree_pearson_correlation_coefficient(G2, weight='weight')

    num_nodes = len(A)
    idx = torch.nonzero(A).T
    data = A[idx[0], idx[1]]
    A = torch.sparse_coo_tensor(idx, data, A.shape)

    if args.mech == 1:
        
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)  

            numerical_all = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)

            y_0_threshold_final = numerical_all[:, -1, :].squeeze(0)  
            y_0_threshold_final_np = y_0_threshold_final.cpu().numpy()
            
            threshold = 10 * x_eff_i(A.to_dense().numpy(), y_0_threshold_final_np)

            for i in range(args.observation_number - 1):
                
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)  

                numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)

                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)  

            
            x_0 = (torch.ones((num_nodes,1)) * 10).to(torch.float32)
            numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)

            numerical_all_mean = numerical_all.mean(dim=2)

            max = numerical_all_mean.max(dim=0)[0][-1].item()  
            min = numerical_all_mean.min(dim=0)[0][-1].item()  
            if abs(max - min) > 4:
                resilience = 0  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())

                tolerance = 1e-1
                max_iterations = 50

                conditions = {
                    'type': 'BC',  
                    'free_value': 0.1,
                    'T': args.T,
                    'time_tick': args.time_tick,
                    'name_of_model': args.name_of_model
                }

                args_list = [
                    (i, A, args, conditions, 0, args.release, 'Mutualistic dynamics', threshold, tolerance,
                     max_iterations)
                    for i in range(num_nodes)
                ]

                with ProcessPoolExecutor(max_workers=cores) as executor:
                    delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
                delta_c = np.array(delta_c)

            else:
                resilience = 1  

                A = A.to_dense()  

                beta_eff = beta_eff_i(A.numpy())

                delta_c = np.zeros(num_nodes)

    elif args.mech == 2:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
            numerical_all = ode.odeint(GeneDynamics(A,1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((initial_condition_number - 1) / 2)):
                x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
                numerical_res = ode.odeint(GeneDynamics(A,1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0) 
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:,-1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    elif args.mech == 3:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 5).to(torch.float32)
            numerical_all = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((initial_condition_number - 1) / 2) - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)
                numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)
            numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 3:
                resilience = 0
            else:
                if min > 3.5:
                    resilience = 1
                else:
                    resilience = 0

    A = A.to_dense()  
    return A, numerical_all, resilience, degree_correlation_coefficient, delta_c, beta_eff


def configuration_model_network(args, N):
    t = torch.linspace(0., args.T, args.time_tick)

    if random.random() < 0.5:
        
        NetStruct = 'SF'
        randNum = random.random() < 0.3  
        gamma = randNum * (random.random() + 3) + (1 - randNum) * (
                    0.5 * random.random() + 2.5)  
        k0 = random.random() * 1.5 + 1.5
        parameters = [gamma, k0]
    else:
        
        NetStruct = 'ER'  
        k0 = random.random() * 2 + 1
        parameters = k0

    Anw = build_network(N, NetStruct, parameters, 'gcc')  

    w = random.uniform(1e-10, 50)  
    A = w * Anw
    
    A_numpy = A.toarray()  
    A = torch.from_numpy(A_numpy).to(torch.float32)  

    A2 = A.numpy()
    
    G2 = nx.from_numpy_array(A2)  
    degree_correlation_coefficient = nx.degree_pearson_correlation_coefficient(G2)

    num_nodes = len(A)
    idx = torch.nonzero(A).T
    data = A[idx[0], idx[1]]
    A = torch.sparse_coo_tensor(idx, data, A.shape)

    if args.mech == 1:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)  

            numerical_all = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)

            for i in range(args.observation_number - 1):
                
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)  

                numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)

                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)  

            
            x_0 = (torch.ones((num_nodes,1)) * 10).to(torch.float32)
            numerical_res = ode.odeint(MutualDynamics(A,args.B, args.K, args.C, args.D, args.E, args.H), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)

            numerical_all_mean = numerical_all.mean(dim=2)

            max = numerical_all_mean.max(dim=0)[0][-1].item()  
            min = numerical_all_mean.min(dim=0)[0][-1].item()  
            if abs(max - min) > 4:
                resilience = 0  
            else:
                resilience = 1  

            A = A.to_dense()  

            beta_eff = beta_eff_i(A.numpy())

            
            tolerance = 1e-1
            max_iterations = 50

            
            conditions = {
                'type': 'BC',  
                'free_value': 0.1,
                'T': args.T,
                'time_tick': args.time_tick,
                'name_of_model': args.name_of_model
            }

            args_list = [
                (i, A, args, conditions, 0, args.release, 'Mutualistic dynamics', tolerance, max_iterations, 5.0)
                for i in range(num_nodes)
            ]

            with ProcessPoolExecutor(max_workers=cores) as executor:
                delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
            delta_c = np.array(delta_c)  


    elif args.mech == 2:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
            numerical_all = ode.odeint(GeneDynamics(A,1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((args.observation_number - 1) / 2)):
                x_0 = (torch.ones((num_nodes,1)) * random.randint(3,10)).to(torch.float32)
                numerical_res = ode.odeint(GeneDynamics(A,1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0) 
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:,-1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    elif args.mech == 3:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes,1)) * 5).to(torch.float32)
            numerical_all = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(args.observation_number - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes,1)) * 10**x).to(torch.float32)
                numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            x_0 = (torch.ones((num_nodes,1)) * 0).to(torch.float32)
            numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res),dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 3:
                resilience = 0
            else:
                if min > 3.5:
                    resilience = 1
                else:
                    resilience = 0

    elif args.mech == 4:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * random.uniform(0.01, 0.5)).to(torch.float32)
            numerical_all = ode.odeint(SISDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(args.observation_number - 1):
                x_0 = (torch.ones((num_nodes, 1)) * random.uniform(0.01, 0.5)).to(torch.float32)
                numerical_res = ode.odeint(SISDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:,-1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    A = A.to_dense()  
    return A, numerical_all, resilience, degree_correlation_coefficient, delta_c, beta_eff


def designated_assortativity_coefficient_network(args, N, target_r):
    t = torch.linspace(0., args.T, args.time_tick)

    if random.random() < 0.5:
        
        NetStruct = 'SF'
        randNum = random.random() < 0.3
        gamma = randNum * (random.random() + 3) + (1 - randNum) * (0.5 * random.random() + 2.5)
        k0 = random.random() * 1.5 + 1.5
        parameters = [gamma, k0]
    else:
        
        NetStruct = 'ER'  
        k0 = random.random() * 2 + 1
        parameters = k0

    Anw = build_network(N, NetStruct, parameters, 'gcc')  

    
    Anw = xbs_rewire(Anw, target_r, max_iterations=30, tol=1e-1)
    
    A_gcc, gcc = only_gcc_function(Anw)  
    Anw = torch.from_numpy(A_gcc.toarray()).to(torch.float32)  

    w = random.uniform(1e-10, 50)  
    A = w * Anw  

    A2 = A.numpy()    
    G2 = nx.from_numpy_array(A2)  
    degree_correlation_coefficient = nx.degree_pearson_correlation_coefficient(G2)

    num_nodes = len(A)
    idx = torch.nonzero(A).T
    data = A[idx[0], idx[1]]
    A = torch.sparse_coo_tensor(idx, data, A.shape)

    if args.mech == 1:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * 0).to(torch.float32)  

            numerical_all = ode.odeint(MutualDynamics(A, args.B, args.K, args.C, args.D, args.E, args.H), x_0, t,
                                       method='dopri5').unsqueeze(0).squeeze(-1)

            for i in range(args.observation_number - 1):
                
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes, 1)) * 10 ** x).to(torch.float32)  

                numerical_res = ode.odeint(MutualDynamics(A, args.B, args.K, args.C, args.D, args.E, args.H), x_0, t,
                                           method='dopri5').unsqueeze(0).squeeze(-1)

                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)  

            
            x_0 = (torch.ones((num_nodes, 1)) * 10).to(torch.float32)
            numerical_res = ode.odeint(MutualDynamics(A, args.B, args.K, args.C, args.D, args.E, args.H), x_0, t,
                                       method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res), dim=0)

            numerical_all_mean = numerical_all.mean(dim=2)

            max = numerical_all_mean.max(dim=0)[0][-1].item()  
            min = numerical_all_mean.min(dim=0)[0][-1].item()  
            if abs(max - min) > 4:
                resilience = 0  
            else:
                resilience = 1  

            A = A.to_dense()  

            
            beta_eff = beta_eff_i(A.numpy())

            
            tolerance = 1e-1
            max_iterations = 50
            delta_c = np.zeros(num_nodes)

            
            conditions = {
                'type': 'BC',  
                'free_value': 0.1,
                'T': args.T,
                'time_tick': args.time_tick,
                'name_of_model': args.name_of_model
            }

            args_list = [
                (i, A, args, conditions, 0, args.release, 'Mutualistic dynamics', tolerance, max_iterations, 5.0)
                for i in range(num_nodes)
            ]

            
            with ProcessPoolExecutor(max_workers=cores) as executor:
                delta_c = list(executor.map(find_delta_c_i_wrapper, args_list))
            delta_c = np.array(delta_c)  


    elif args.mech == 2:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * random.randint(3, 10)).to(torch.float32)
            numerical_all = ode.odeint(GeneDynamics(A, 1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(int((args.observation_number - 1) / 2)):
                x_0 = (torch.ones((num_nodes, 1)) * random.randint(3, 10)).to(torch.float32)
                numerical_res = ode.odeint(GeneDynamics(A, 1), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)  
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:, -1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    elif args.mech == 3:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * 5).to(torch.float32)
            numerical_all = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(args.observation_number - 1):
                x = random.uniform(-2, 1)
                x_0 = (torch.ones((num_nodes, 1)) * 10 ** x).to(torch.float32)
                numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)
            x_0 = (torch.ones((num_nodes, 1)) * 0).to(torch.float32)
            numerical_res = ode.odeint(NeuronalDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            numerical_all = torch.cat((numerical_all, numerical_res), dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            max = numerical_all_mean.max(dim=0)[0][-1].item()
            min = numerical_all_mean.min(dim=0)[0][-1].item()
            if abs(max - min) > 3:
                resilience = 0
            else:
                if min > 3.5:
                    resilience = 1
                else:
                    resilience = 0

    elif args.mech == 4:
        with torch.no_grad():
            x_0 = (torch.ones((num_nodes, 1)) * random.uniform(0.01, 0.5)).to(torch.float32)
            numerical_all = ode.odeint(SISDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
            for i in range(args.observation_number - 1):
                x_0 = (torch.ones((num_nodes, 1)) * random.uniform(0.01, 0.5)).to(torch.float32)
                numerical_res = ode.odeint(SISDynamics(A), x_0, t, method='dopri5').unsqueeze(0).squeeze(-1)
                numerical_all = torch.cat((numerical_all, numerical_res), dim=0)
            numerical_all_mean = numerical_all.mean(dim=2)
            final_mean = numerical_all_mean[:, -1].mean()
            if final_mean < 1e-5:
                resilience = 0
            else:
                resilience = 1

    A = A.to_dense()  

    return A, numerical_all, resilience, degree_correlation_coefficient, delta_c, beta_eff

def main():
        
        start_time = time.time()  
        print(start_time)
        As = []
        numerical_alls = []  
        rs = []  
        degree_correlation_coefficients = []  
        delta_c = []
        beta_eff = []

        flag = True

        
        while flag:  

            for i in tqdm(range(args.low, args.high)):
                time4 = time.time()
                
                if args.type == 'node':

                    link_partial = partial(node_remove_data, args, i)
                elif args.type == 'link':
                    link_partial = partial(link_remove_data_highk, args,
                                           i)  
                    
                else:
                    raise NotImplementedError

                data_list = [args.usenet] * args.per

                if args.type == 'node':
                    if data_list[0] == 1:  
                        use_net = args.filename + '_A'  
                    elif data_list[0] == 2:
                        use_net = args.filename + '_B'  
                elif args.type == 'link':
                    if data_list[0] == 1:
                        use_net = args.filename + '_A'
                    elif data_list[0] == 2:
                        use_net = args.filename + '_B'
                else:
                    raise NotImplementedError

                with ProcessPoolExecutor(max_workers=cores) as executor:
                    results = list(executor.map(link_partial, data_list))

                for re in results:
                    A = re[0]
                    numerical_all = re[1]
                    r = re[2]
                    d = re[3]  
                    d_c = re[4]  
                    b_e_i = re[5]  

                    A = A.cpu().numpy().tolist()
                    numerical_all = numerical_all.cpu().numpy().tolist()
                    As.append(A)
                    numerical_alls.append(numerical_all)
                    rs.append(r)
                    degree_correlation_coefficients.append(d)
                    delta_c.append(d_c)
                    beta_eff.append(b_e_i)

                print(f"Finished processing iteration {i}, current length of As = {len(As)}, time = {time.time() - time4:.2f}s")  

            if args.mech == 1:
                
                beta_eff_c = 6.97  
                b_eff = np.array(beta_eff)  
                basers = (b_eff > beta_eff_c).astype(int)  
                basers_list = basers.tolist()  
            elif args.mech == 2:
                
                pass
            elif args.mech == 3:
                
                pass

            pos_rate = sum(rs) / len(rs)

            de_co_coefficients = np.array(degree_correlation_coefficients)  
            
            valid_coefficients = de_co_coefficients[~np.isnan(de_co_coefficients)]  
            
            average_degree_correlation_coefficient = np.mean(valid_coefficients)

            average_beta_eff = sum(beta_eff) / len(beta_eff)

            print(f"Positive rate: {pos_rate:.3f}")
            print(f"Average_degree_correlation_coefficient: {average_degree_correlation_coefficient:.3f}")
            print(f"Average_beta_eff: {average_beta_eff:.3f}")

            flag = False

        if not os.path.exists('./mech_{}_{}/'.format(args.mech, args.type)):
            os.mkdir('./mech_{}_{}/'.format(args.mech, args.type))
        
        with open('./mech_{}_{}/As_{}_{}_{}_{}_{}.pkl'.format(args.mech, args.type, use_net,
                                                                                   args.low, args.high, args.per,
                                                                                   args.idx), 'wb') as f:
            pickle.dump(As, f)
        with open('./mech_{}_{}/numes_{}_{}_{}_{}_{}.pkl'.format(args.mech, args.type, use_net,
                                                                                      args.low, args.high, args.per,
                                                                                      args.idx), 'wb') as f:
            pickle.dump(numerical_alls, f)
        with open('./mech_{}_{}/rs_{}_{}_{}_{}_{}_{:.3f}.pkl'.format(args.mech, args.type, use_net,
                                                                                          args.low, args.high, args.per,
                                                                                          args.idx, pos_rate),
                  'wb') as f:
            pickle.dump(rs, f)
        with open('./mech_{}_{}/degree_correlation_coefficient_{}_{}_{}_{}_{}_{:.3f}.pkl'.format(args.mech, args.type, use_net,
                                                                                          args.low, args.high, args.per,
                                                                                          args.idx, average_degree_correlation_coefficient),
                  'wb') as f:
            pickle.dump(degree_correlation_coefficients, f)
        with open('./mech_{}_{}/delta_c_{}_{}_{}_{}_{}.pkl'.format(args.mech, args.type, use_net,
                                                                                      args.low, args.high, args.per,
                                                                                      args.idx), 'wb') as f:
            pickle.dump(delta_c, f)
        with open('./mech_{}_{}/beta_eff_{}_{}_{}_{}_{}_{:.3f}.pkl'.format(args.mech, args.type, use_net,
                                                                                          args.low, args.high, args.per,
                                                                                          args.idx, average_beta_eff),
                  'wb') as f:
            pickle.dump(beta_eff, f)

        with open('./mech_{}_{}/basers_{}_{}_{}_{}_{}.pkl'.format(args.mech, args.type, use_net,
                                                                                          args.low, args.high, args.per,
                                                                                          args.idx),
                  'wb') as f:
            pickle.dump(basers_list, f)

        
        print('\nProperties of the final dataset:')
        print('1.pos_rate:', pos_rate)
        print('2.average_degree_correlation_coefficient:', average_degree_correlation_coefficient)
        print('3.average_beta_eff:', average_beta_eff)

        end_time = time.time()
        print(end_time)
        print("Total time:", end_time - start_time)  

if __name__ == '__main__':
    main()