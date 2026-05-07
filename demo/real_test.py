#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
real_test.py

Loads a trained node-centric model, uses its predictions to guide
simulated reignition attempts on a test set of networks, and evaluates
the actual outcomes based on recovery metrics.
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import random
import os
import pickle
import datetime
from tqdm import tqdm
from sklearn import metrics
import math # For math.isinf

# --- Import necessary components ---
# Assume these files are structured correctly in your project
from ReNet import ReNet
from dynamics_solvers import solve_ode, test_reignite_success # Core simulation functions
from utils import neuronal_dynamics_equations, mutual_dynamics_equations, gene_regulatory_dynamics_equations # Import specific dynamics
from utils import x_eff_i # Metric calculation

# --- Helper Functions ---

def get_activation_class(name_str):
    name_str = name_str.lower()
    if name_str == 'relu':
        return nn.ReLU
    elif name_str == 'gelu':
        return nn.GELU
    elif name_str == 'elu':
        return nn.ELU
    elif name_str == 'leaky_relu':
        return nn.LeakyReLU
    elif name_str == 'sigmoid':
        return nn.Sigmoid
    elif name_str == 'tanh':
        return nn.Tanh
    elif name_str == 'mish':
        return nn.Mish
    else:
        print(f"Warning: Activation '{name_str}' not explicitly mapped, defaulting to ReLU.")
        return nn.ReLU

def select_dynamics_functions(mech_id):
    """ Selects the appropriate NumPy ODE functions based on mech_id """
    if mech_id == 1: # Mutualistic
        print("Using Mutualistic Dynamics for simulation.")
        return mutual_dynamics_equations
    elif mech_id == 2: # Gene Regulatory
        print("Using Gene Regulatory Dynamics for simulation.")
        return gene_regulatory_dynamics_equations
    elif mech_id == 3: # Neuronal
        print("Using Neuronal Dynamics for simulation.")
        return neuronal_dynamics_equations
    else:
        raise ValueError(f"Unsupported mech ID: {mech_id}")

# --- Main Evaluation Script ---

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model's reignition guidance on a test set.")

    # --- Paths and Setup ---
    parser.add_argument('--model_path', type=str, default='./tested_model_epoch_99.pt',
                        help='Path to the saved .pt model file.')
    parser.add_argument('--test_data_dir', type=str, default='./test_dataset',
                        help='Path to the directory containing the test dataset .pkl files (As.pkl, numes.pkl, rs.pkl).')
    parser.add_argument('--output_file', type=str, default='new_mech1_model_guided_simulation_results.pkl',
                        help='Name for the output .pkl file containing simulation results.')
    parser.add_argument('--gpu', type=int, default=-1, help='GPU ID to use. -1 for CPU.')

    # --- Simulation Parameters ---
    parser.add_argument('--mech', type=int, default=1, choices=[1, 2, 3],
                        help='Mechanism ID (1: Mutualistic, 2: Gene Regulatory, 3: Neuronal) to select ODEs.')
    # Dynamics parameters (Add defaults or make required based on your common use cases)
    # Example for Mutualistic (mech=1)
    parser.add_argument('--B_mutualistic', type=float, default=0.1, help='Dynamics parameter B (Mutualistic)')
    parser.add_argument('--C_mutualistic', type=float, default=1.0, help='Dynamics parameter C (Mutualistic)')
    parser.add_argument('--K_mutualistic', type=float, default=5.0, help='Dynamics parameter K (Mutualistic)')
    parser.add_argument('--D_mutualistic', type=float, default=5.0, help='Dynamics parameter D (Mutualistic)')
    parser.add_argument('--E_mutualistic', type=float, default=0.9, help='Dynamics parameter E (Mutualistic)')
    parser.add_argument('--H_mutualistic', type=float, default=0.1, help='Dynamics parameter H (Mutualistic)')
    # Example for Gene Regulatory (mech=2) - Need B, f, h from utils or args
    # Ensure you add args for f and h if using mech=2
    parser.add_argument('--B_gene', type=int, default=1, help='Dynamics parameter B (Gene)')
    parser.add_argument('--f_gene', type=int, default=1, help='Dynamics parameter f (Gene)')
    parser.add_argument('--h_gene', type=int, default=2, help='Dynamics parameter h (Gene)')
    # Example for Neuronal (mech=3)
    parser.add_argument('--mu', type=float, default=3.5, help='Dynamics parameter mu (Neuronal)')
    parser.add_argument('--delta', type=float, default=2.0, help='Dynamics parameter delta (Neuronal)')

    parser.add_argument('--T_force', type=float, default=200., help='Duration for the forcing phase.')
    parser.add_argument('--T_release', type=float, default=200., help='Duration for the release phase.')
    parser.add_argument('--high_state_init', type=float, default=10.0,
                        help='Initial condition value for calculating reference high state.')
    parser.add_argument('--max_reignite_val', type=float, default=20.0,
                        help='Value to use for reignition when model predicts Class 1 (inf).')
    parser.add_argument('--recovery_threshold_factor', type=float, default=0.6,
                        help='Factor (e.g., 0.6 for 60%) of high state activity to consider a node recovered.')

    # --- Model Architecture & Input Args (MUST match the loaded model) ---
    parser.add_argument('--K', type=int, default=14, help='Number of trajectories sampled for model input.')
    parser.add_argument('--hidden', type=int, default=9, help='Number of time steps used for model input (seq_len).')
    # Transformer Args
    parser.add_argument('--trans_layers', type=int, default=10)
    parser.add_argument('--trans_emb_size', type=int, default=128)
    parser.add_argument('--trans_hidden_dim', type=int, default=256)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--transformer_activation_str', type=str, default='gelu')
    # --- MoE Parameters ---
    moe_parser = parser.add_argument_group('MoE Parameters')
    moe_parser.add_argument('--global_moe_intermediate_size', type=int, default=256,
                            help='Intermediate hidden size of MLP experts.同理这个相当于上面的trans_hidden_dim，因为MoE层只是把transformer encoder里的ffn换成了多个混合专家')
    moe_parser.add_argument('--global_moe_n_routed_experts', type=int, default=8,
                            help='Number of routed experts in each MoE layer.')
    moe_parser.add_argument('--global_moe_n_shared_experts', type=int, default=1,
                            help='Number of shared experts in each MoE layer.')
    moe_parser.add_argument('--global_moe_num_experts_per_tok', type=int, default=3,
                            help='Number of experts to route to for each token (K in Top-K).')

    moe_parser.add_argument('--task_moe_cls_intermediate_size', type=int, default=256,
                            help='Intermediate hidden size of MLP experts.同理这个相当于上面的trans_hidden_dim，因为MoE层只是把transformer encoder里的ffn换成了多个混合专家')
    moe_parser.add_argument('--task_moe_cls_n_routed_experts', type=int, default=8,
                            help='Number of routed experts in each MoE layer.')
    moe_parser.add_argument('--task_moe_cls_n_shared_experts', type=int, default=1,
                            help='Number of shared experts in each MoE layer.')
    moe_parser.add_argument('--task_moe_cls_num_experts_per_tok', type=int, default=3,
                            help='Number of experts to route to for each token (K in Top-K).')

    moe_parser.add_argument('--task_moe_thr_intermediate_size', type=int, default=256,
                            help='Intermediate hidden size of MLP experts.同理这个相当于上面的trans_hidden_dim，因为MoE层只是把transformer encoder里的ffn换成了多个混合专家')
    moe_parser.add_argument('--task_moe_thr_n_routed_experts', type=int, default=8,
                            help='Number of routed experts in each MoE layer.')
    moe_parser.add_argument('--task_moe_thr_n_shared_experts', type=int, default=1,
                            help='Number of shared experts in each MoE layer.')
    moe_parser.add_argument('--task_moe_thr_num_experts_per_tok', type=int, default=3,
                            help='Number of experts to route to for each token (K in Top-K).')

    moe_parser.add_argument('--task_moe_xeff_intermediate_size', type=int, default=256,
                            help='Intermediate hidden size of MLP experts.同理这个相当于上面的trans_hidden_dim，因为MoE层只是把transformer encoder里的ffn换成了多个混合专家')
    moe_parser.add_argument('--task_moe_xeff_n_routed_experts', type=int, default=8,
                            help='Number of routed experts in each MoE layer.')
    moe_parser.add_argument('--task_moe_xeff_n_shared_experts', type=int, default=1,
                            help='Number of shared experts in each MoE layer.')
    moe_parser.add_argument('--task_moe_xeff_num_experts_per_tok', type=int, default=3,
                            help='Number of experts to route to for each token (K in Top-K).')

    moe_parser.add_argument('--aux_loss_alpha', type=float, default=0.0,
                            help='Weight for MoE auxiliary load-balancing loss.')
    # Head Args
    parser.add_argument('--head_cls_mlp_head_layers', type=int, default=5)
    parser.add_argument('--head_thr_mlp_head_layers', type=int, default=5)
    parser.add_argument('--head_xeff_mlp_head_layers', type=int, default=5)
    # Add seed if needed, though less critical for evaluation
    parser.add_argument('--seed', type=int, default=2024, help='Random Seed.')

    args = parser.parse_args()

    # --- Seed and Device ---
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.gpu >= 0 and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    # --- Select Dynamics ---
    standard_dynamics_func = select_dynamics_functions(args.mech)

    # --- 1. Load Model ---
    print(f"Loading model from: {args.model_path}")
    try:
        # 6) Initialize Model (no change)
        model = ReNet(
            input_plane=args.K, seq_len=args.hidden,
            trans_layers=args.trans_layers, trans_emb_size=args.trans_emb_size,
            trans_hidden_dim=args.trans_hidden_dim, n_heads=args.n_heads,

            global_moe_intermediate_size=args.global_moe_intermediate_size,
            global_moe_n_routed_experts=args.global_moe_n_routed_experts,
            global_moe_n_shared_experts=args.global_moe_n_shared_experts,
            global_moe_num_experts_per_tok=args.global_moe_num_experts_per_tok,

            task_moe_cls_intermediate_size=args.task_moe_cls_intermediate_size,
            task_moe_cls_n_routed_experts=args.task_moe_cls_n_routed_experts,
            task_moe_cls_n_shared_experts=args.task_moe_cls_n_shared_experts,
            task_moe_cls_num_experts_per_tok=args.task_moe_cls_num_experts_per_tok,

            task_moe_thr_intermediate_size=args.task_moe_thr_intermediate_size,
            task_moe_thr_n_routed_experts=args.task_moe_thr_n_routed_experts,
            task_moe_thr_n_shared_experts=args.task_moe_thr_n_shared_experts,
            task_moe_thr_num_experts_per_tok=args.task_moe_thr_num_experts_per_tok,

            task_moe_xeff_intermediate_size=args.task_moe_xeff_intermediate_size,
            task_moe_xeff_n_routed_experts=args.task_moe_xeff_n_routed_experts,
            task_moe_xeff_n_shared_experts=args.task_moe_xeff_n_shared_experts,
            task_moe_xeff_num_experts_per_tok=args.task_moe_xeff_num_experts_per_tok,

            aux_loss_alpha=args.aux_loss_alpha,
            head_cls_mlp_head_layers=args.head_cls_mlp_head_layers,
            head_thr_mlp_head_layers=args.head_thr_mlp_head_layers,
            head_xeff_mlp_head_layers=args.head_xeff_mlp_head_layers,
            args=args,
            transformer_activation_fn_class=get_activation_class(args.transformer_activation_str),
        ).to(device)

        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # --- 2. Load Test Dataset ---
    print(f"Loading test data from: {args.test_data_dir}")
    try:
        with open(os.path.join(args.test_data_dir, 'As.pkl'), 'rb') as f: As_test = pickle.load(f)
        with open(os.path.join(args.test_data_dir, 'numes.pkl'), 'rb') as f: numes_test = pickle.load(f)
        with open(os.path.join(args.test_data_dir, 'rs.pkl'), 'rb') as f: rs_test = pickle.load(f)
        # Optionally load ground truth node labels for direct comparison if needed
        gt_node_class_path = os.path.join(args.test_data_dir, 'node_classification_label.pkl')
        gt_node_thresh_path = os.path.join(args.test_data_dir, 'node_regression_label.pkl')
        gt_node_xeff_path = os.path.join(args.test_data_dir, 'target_xeff_labels.pkl')
        has_gt_node_labels = os.path.exists(gt_node_class_path) and os.path.exists(gt_node_thresh_path) and os.path.exists(gt_node_xeff_path)
        if has_gt_node_labels:
             with open(gt_node_class_path, 'rb') as f: node_class_gt = pickle.load(f)
             with open(gt_node_thresh_path, 'rb') as f: node_thresh_gt = pickle.load(f)
             with open(gt_node_xeff_path, 'rb') as f: node_xeff_gt = pickle.load(f)
             print("Loaded ground truth node labels for comparison.")
        else:
             print("Ground truth node label files not found, proceeding without them.")


        assert len(As_test) == len(numes_test) == len(rs_test), "Test data length mismatch."
        print(f"Loaded {len(As_test)} test network instances.")
    except FileNotFoundError as e:
        print(f"Error loading test data file: {e}")
        return
    except Exception as e:
        print(f"An error occurred loading test data: {e}")
        return

    # --- 3. Initialize Results Storage ---
    detailed_results = [] # List to store dicts for each simulation
    aggregated_metrics = {
        'total_networks_processed': 0,
        'total_nodes_processed': 0,
        'networks_needing_reignition': 0,
        'avg_reference_xeff_high': [],
        'avg_reference_mean_x_high': [],
        'simulations': {
            'class1_inf': {'count': 0, 'recovery_rates': [], 'actual_xeffs': [], 'actual_xeffs_norm': [],
                           'actual_x_means': [], 'actual_x_means_norm': []},
            'class0_plus': {'count': 0, 'recovery_rates': [], 'actual_xeffs': [], 'actual_xeffs_norm': [],
                           'actual_x_means': [], 'actual_x_means_norm': [], 'pred_xeffs': []},
            'class0_minus': {'count': 0, 'recovery_rates': [], 'actual_xeffs': [], 'actual_xeffs_norm': [],
                           'actual_x_means': [], 'actual_x_means_norm': []},
            'class0_max_reignite_val': {'count': 0, 'recovery_rates': [], 'actual_xeffs': [], 'actual_xeffs_norm': [],
                           'actual_x_means': [], 'actual_x_means_norm': []}
        }
    }

    # --- 4. Main Loop - Iterate Through Test Networks ---
    print("Starting model-guided reignition simulations...")
    for i in tqdm(range(len(As_test)), desc="Processing Networks"):
        # Filter: Only process networks needing reignition (e.g., rs=1)
        # Adjust this condition based on your rs.pkl label meaning
        if rs_test[i] != 1:
            continue

        aggregated_metrics['networks_needing_reignition'] += 1

        # Get Network Data
        A_i = np.array(As_test[i])
        numes_i_np = np.array(numes_test[i]) # Shape (M, d, N)
        num_nodes = A_i.shape[0]

        if num_nodes == 0 or not np.any(A_i):
            print(f"Skipping network {i} (empty or no edges).")
            continue

        aggregated_metrics['total_networks_processed'] += 1

        # Calculate Reference High State
        try:
            x0_high = np.ones(num_nodes, dtype=np.float32) * args.high_state_init
            # Select correct dynamics parameters based on mech
            if args.mech == 1:
                 dyn_args = (A_i, args.B_mutualistic, args.K_mutualistic,
                             args.C_mutualistic, args.D_mutualistic, args.E_mutualistic, args.H_mutualistic)
            elif args.mech == 2:
                 # Ensure f_gene and h_gene are defined in args
                 dyn_args = (A_i, args.B_gene, args.f_gene, args.h_gene)
            elif args.mech == 3:
                 dyn_args = (A_i, args.mu, args.delta)
            else: # Should not happen due to earlier check
                 raise ValueError("Invalid mech ID during simulation setup.")

            print(f"Solving ODE for mech {args.mech}...")
            xeff_high_ref, x_high_ref = solve_ode(args.mech, x0_high, A_i, *dyn_args[1:], T=args.T_release) # Pass A and dynamics params
            mean_x_high_ref = np.mean(x_high_ref)
            aggregated_metrics['avg_reference_xeff_high'].append(xeff_high_ref)
            aggregated_metrics['avg_reference_mean_x_high'].append(mean_x_high_ref)
        except Exception as e:
            print(f"Error calculating reference high state for network {i}: {e}. Skipping network.")
            continue

        # Model Inference
        try:
            with torch.no_grad():
                numericals_i_torch = torch.from_numpy(numes_i_np).to(torch.float32).to(device)
                # Prepare input: (N, M, d) -> Sample K -> Slice hidden -> (N, K, hidden)
                numericals_permuted = numericals_i_torch.permute(2, 0, 1) # (N, M, d)

                if numericals_permuted.shape[1] < args.K or numericals_permuted.shape[2] < args.hidden + 1:
                    print(f"Skipping network {i}: Not enough trajectories/timesteps for model input.")
                    continue

                indices_for_seq = torch.tensor(random.sample(range(numericals_permuted.shape[1]), k=args.K)).to(device)
                numericals_use = numericals_permuted.index_select(1, indices_for_seq)[:, :, 1:1 + args.hidden] # (N, K, hidden)

                logits_cls_pred, values_thr_pred, values_xeff_pred = model(numericals_use)
                node_class_pred = logits_cls_pred.argmax(dim=-1).cpu().numpy() # (N,)
                values_thr_pred = values_thr_pred.squeeze(-1).cpu().numpy()    # (N,)
                values_xeff_pred = values_xeff_pred.squeeze(-1).cpu().numpy()  # (N,)

        except Exception as e:
            print(f"Error during model inference for network {i}: {e}. Skipping network.")
            continue

        # Node-by-Node Simulation Loop
        for node_idx in range(num_nodes):
            aggregated_metrics['total_nodes_processed'] += 1
            pred_class = node_class_pred[node_idx]
            pred_thr = values_thr_pred[node_idx]
            pred_xeff = values_xeff_pred[node_idx] # Model's prediction of final xeff

            # Determine Intervention(s)
            intervention_deltas = []
            intervention_types = [] # To track '+0.5', '-0.5', 'inf_case'
            if pred_class == 1:
                intervention_deltas.append(args.max_reignite_val)
                intervention_types.append('class1_inf')
            elif pred_class == 0:
                # Clip predicted threshold before adding/subtracting offset
                pred_thr_clipped = max(0, pred_thr) # Ensure threshold isn't negative
                delta_minus = max(0, pred_thr_clipped - 0.5)
                delta_plus = pred_thr_clipped + 0.5
                intervention_deltas.extend([delta_plus, delta_minus, args.max_reignite_val])
                intervention_types.extend(['class0_plus', 'class0_minus', 'class0_max_reignite_val'])
            else: # Should not happen for binary classification
                print(f"Warning: Unexpected predicted class {pred_class} for node {node_idx} in network {i}.")
                continue

            # Run Simulation(s)
            for idx, delta in enumerate(intervention_deltas):
                sim_type = intervention_types[idx]
                try:
                    print(f"Testing reignition for mech {args.mech} on node {node_idx}...")
                    # Use test_reignite_success which handles the 2-step simulation
                    # --- This is the corrected call ---
                    xeff_final_actual, x_final_actual = test_reignite_success(
                        args.mech,  # 1. mech_id
                        A_i,  # 2. A
                        node_idx,  # 3. node_index
                        delta,  # 4. delta_mid
                        # Pass correct dynamics params based on args.mech
                        *(dyn_args[1:]),  # 5. *dyn_params (mu, delta etc.)
                        T_force=args.T_force,
                        T_release=args.T_release
                    )
                    mean_x_final_actual = np.mean(x_final_actual)

                    # Calculate the "norm" metric
                    xeff_final_actual_norm = xeff_final_actual / xeff_high_ref
                    mean_x_final_actual_norm = mean_x_final_actual / mean_x_high_ref

                    # Calculate Node Recovery Rate
                    recovered_nodes = np.sum(x_final_actual > (args.recovery_threshold_factor * x_high_ref))
                    node_recovery_rate = recovered_nodes / num_nodes if num_nodes > 0 else 0.0

                    # Store Detailed Results
                    result_record = {
                        'network_index': i,
                        'node_index': node_idx,
                        'predicted_class': pred_class,
                        'predicted_thr': float(pred_thr) if not math.isinf(pred_thr) else 'inf', # Store inf as string
                        'predicted_xeff': float(pred_xeff),
                        'intervention_delta': float(delta),
                        'simulation_type': sim_type,
                        'actual_xeff_final': float(xeff_final_actual),
                        'actual_xeffs_final_norm': float(xeff_final_actual_norm),
                        'actual_mean_x_final': float(mean_x_final_actual),
                        'actual_mean_x_final_norm': float(mean_x_final_actual_norm),
                        'node_recovery_rate': float(node_recovery_rate),
                        'reference_xeff_high': float(xeff_high_ref),
                        'reference_mean_x_high': float(mean_x_high_ref),
                        # Optionally add ground truth node labels if loaded
                        'gt_node_class': int(node_class_gt[i][node_idx]) if has_gt_node_labels else None,
                        'gt_node_thresh': float(node_thresh_gt[i][node_idx]) if has_gt_node_labels and not np.isinf(node_thresh_gt[i][node_idx]) else 'inf' if has_gt_node_labels else None,
                        'gt_node_xeff': float(node_xeff_gt[i][node_idx]) if has_gt_node_labels else None,
                    }
                    detailed_results.append(result_record)

                    # Update Aggregated Metrics
                    aggregated_metrics['simulations'][sim_type]['count'] += 1
                    aggregated_metrics['simulations'][sim_type]['recovery_rates'].append(node_recovery_rate)
                    aggregated_metrics['simulations'][sim_type]['actual_xeffs'].append(xeff_final_actual)
                    aggregated_metrics['simulations'][sim_type]['actual_xeffs_norm'].append(xeff_final_actual_norm)
                    aggregated_metrics['simulations'][sim_type]['actual_x_means'].append(mean_x_final_actual)
                    aggregated_metrics['simulations'][sim_type]['actual_x_means_norm'].append(mean_x_final_actual_norm)
                    # Only store predicted xeff for class 0 cases for direct comparison
                    if sim_type in ['class0_plus']:
                         aggregated_metrics['simulations'][sim_type]['pred_xeffs'].append(pred_xeff)


                except Exception as e:
                    print(f"  Error during simulation for Network {i}, Node {node_idx}, Delta {delta:.2f}: {e}")
                    # Optionally store error record
                    # detailed_results.append({'network_index': i, 'node_index': node_idx, 'error': str(e)})

    # --- 5. Post-Processing and Metric Calculation ---
    print("\nSimulations finished. Calculating final metrics...")

    # Calculate overall averages for reference high states
    final_avg_ref_xeff = np.mean(aggregated_metrics['avg_reference_xeff_high']) if aggregated_metrics['avg_reference_xeff_high'] else 0.0
    final_avg_ref_mean_x = np.mean(aggregated_metrics['avg_reference_mean_x_high']) if aggregated_metrics['avg_reference_mean_x_high'] else 0.0
    aggregated_metrics['final_avg_reference_xeff_high'] = final_avg_ref_xeff
    aggregated_metrics['final_avg_reference_mean_x_high'] = final_avg_ref_mean_x

    # Calculate average recovery rates and Xeff prediction metrics
    for sim_type, data in aggregated_metrics['simulations'].items():
        data['avg_recovery_rate'] = np.mean(data['recovery_rates']) if data['recovery_rates'] else 0.0
        data['var_recovery_rate'] = np.var(data['recovery_rates']) if data['recovery_rates'] else 0.0  # 求方差
        data['std_recovery_rate'] = np.std(data['recovery_rates']) if data['recovery_rates'] else 0.0  # 求标准差

        data['avg_actual_xeffs'] = np.mean(data['actual_xeffs']) if data['actual_xeffs'] else 0.0
        data['var_actual_xeffs'] = np.var(data['actual_xeffs']) if data['actual_xeffs'] else 0.0
        data['std_actual_xeffs'] = np.std(data['actual_xeffs']) if data['actual_xeffs'] else 0.0
        data['avg_actual_xeffs_norm'] = np.mean(data['actual_xeffs_norm']) if data['actual_xeffs_norm'] else 0.0
        data['var_actual_xeffs_norm'] = np.var(data['actual_xeffs_norm']) if data['actual_xeffs_norm'] else 0.0
        data['std_actual_xeffs_norm'] = np.std(data['actual_xeffs_norm']) if data['actual_xeffs_norm'] else 0.0

        data['avg_actual_x_mean'] = np.mean(data['actual_x_means']) if data['actual_x_means'] else 0.0
        data['var_actual_x_mean'] = np.var(data['actual_x_means']) if data['actual_x_means'] else 0.0
        data['std_actual_x_mean'] = np.std(data['actual_x_means']) if data['actual_x_means'] else 0.0
        data['avg_actual_x_mean_norm'] = np.mean(data['actual_x_means_norm']) if data['actual_x_means_norm'] else 0.0
        data['var_actual_x_mean_norm'] = np.var(data['actual_x_means_norm']) if data['actual_x_means_norm'] else 0.0
        data['std_actual_x_mean_norm'] = np.std(data['actual_x_means_norm']) if data['actual_x_means_norm'] else 0.0

        # Calculate RMSE/MAE for predicted vs actual xeff for class 0 interventions
        if sim_type in ['class0_plus'] and data['actual_xeffs_norm'] and data['pred_xeffs']:
             # Ensure lists are of equal length (should be)
             if len(data['actual_xeffs_norm']) != len(data['pred_xeffs']):
                 raise NotImplementedError("xeff长度不匹配，无法计算RMSE和MAE")

             actual = np.array(data['actual_xeffs_norm'])
             pred = np.array(data['pred_xeffs'])
             data['xeff_rmse'] = np.sqrt(metrics.mean_squared_error(actual, pred))
             data['xeff_mae'] = metrics.mean_absolute_error(actual, pred)
        else:
             data['xeff_rmse'] = None
             data['xeff_mae'] = None

    # Structure final results
    final_results = {
        'simulation_parameters': vars(args), # Store args used for this run
        'aggregated_metrics': aggregated_metrics,
        'detailed_simulation_results': detailed_results
    }

    # --- 6. Save Results ---
    print(f"Saving detailed simulation results and metrics to: {args.output_file}")
    try:
        with open(args.output_file, 'wb') as f:
            pickle.dump(final_results, f)
        print("Results saved successfully.")
    except Exception as e:
        print(f"Error saving results: {e}")

    # --- 7. Output Summary ---
    print("\n" + "="*20 + " Evaluation Summary " + "="*20)
    print(f"Total Networks Processed: {aggregated_metrics['total_networks_processed']}")
    print(f"Networks Needing Reignition (rs=1): {aggregated_metrics['networks_needing_reignition']}")
    print(f"Total Node Simulations Performed: {aggregated_metrics['total_nodes_processed']}")
    print(f"Avg. Reference High State (Xeff): {final_avg_ref_xeff:.4f}")
    print(f"Avg. Reference High State (Mean X): {final_avg_ref_mean_x:.4f}")
    print("-"*50)
    for sim_type, data in aggregated_metrics['simulations'].items():
        print(f"Results for Simulation Type: '{sim_type}' ({data['count']} attempts)")
        print(f"  Avg. Node Recovery Rate: {data['avg_recovery_rate']:.4f} ; "
              f"Var. Node Recovery Rate: {data['var_recovery_rate']:.4f} ; "
              f"Std. Node Recovery Rate: {data['std_recovery_rate']:.4f}")
        print(f"  Avg. Xeffs: {data['avg_actual_xeffs']:.4f} ; "
              f"Var. Xeffs: {data['var_actual_xeffs']:.4f} ; "
              f"Std. Xeffs: {data['std_actual_xeffs']:.4f}")
        print(f"  Avg. norm Xeffs: {data['avg_actual_xeffs_norm']:.4f} ; "
              f"Var. norm Xeffs: {data['var_actual_xeffs_norm']:.4f} ; "
              f"Std. norm Xeffs: {data['std_actual_xeffs_norm']:.4f}")
        print(f"  Avg. X_means: {data['avg_actual_x_mean']:.4f} ; "
              f"Var. X_means: {data['var_actual_x_mean']:.4f} ; "
              f"Std. X_means: {data['std_actual_x_mean']:.4f}")
        print(f"  Avg. norm X_means: {data['avg_actual_x_mean_norm']:.4f} ; "
              f"Var. norm X_means: {data['var_actual_x_mean_norm']:.4f} ; "
              f"Std. norm X_means: {data['std_actual_x_mean_norm']:.4f}")

        if data['xeff_rmse'] is not None:
             print(f"  Xeff Prediction RMSE: {data['xeff_rmse']:.4f}")
             print(f"  Xeff Prediction MAE:  {data['xeff_mae']:.4f}")
    print("="*58)

if __name__ == '__main__':
    main()