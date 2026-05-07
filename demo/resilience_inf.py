#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
resilience_inf.py

Loads a trained model and test dataset, performs inference network-by-network,
calculates node-level and inferred graph-level predictions and metrics,
and prints a summary table.
"""

import argparse
import numpy as np
import torch
import torch.nn as nn  # For nn.ReLU used in graph label inference
import random
from torch.utils.data import DataLoader
import os
import pickle
from tqdm import tqdm
from sklearn import metrics
from prettytable import PrettyTable
import math  # For math.isinf
from collections import Counter

# --- Import necessary components ---
# Assume these files are structured correctly in your project
from ReNet import ReNet
# Import the specific dataset class needed
from data_loader_hyper import NetDatasetNetworkCentric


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


# --- Main Evaluation Script ---

@torch.no_grad()  # Ensure no gradients are calculated during evaluation
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate model predictions on the test set network-by-network.")

    # --- Paths and Setup ---
    parser.add_argument('--model_path', type=str,
                        default='./tested_model_epoch_99.pt',
                        help='Path to the saved .pt model file.')
    parser.add_argument('--test_data_dir', type=str,
                        default='./test_dataset',
                        help='Path to the directory containing the test dataset .pkl files (As.pkl, numes.pkl, rs.pkl).')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                        help='Directory to save the prediction results.')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save detailed predictions to a pickle file.')
    parser.add_argument('--gpu', type=int, default=1, help='GPU ID to use. -1 for CPU.')

    # --- Simulation Parameters ---
    parser.add_argument('--mech', type=int, default=1, choices=[1, 2, 3],
                        help='Mechanism ID (1: Mutualistic, 2: Gene Regulatory, 3: Neuronal) to select ODEs.')
    parser.add_argument('--test_batch_size', type=int, default=1,  # Should always be 1 for network-centric
                        help='Batch size for the test dataloader (must be 1).')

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

    parser.add_argument('--seed', type=int, default=2, help='Random Seed.')

    args = parser.parse_args()

    # --- Assertions ---
    if args.test_batch_size != 1:
        print("Warning: Test batch size must be 1 for network-centric evaluation. Forcing batch size to 1.")
        args.test_batch_size = 1

    # _JGM_ Check for mech 1 (Mutualistic)
    if args.mech != 1:
        print(
            f"Warning: JGM threshold 6.97 is specific to mech=1 (Mutualistic). This script is running mech={args.mech}.")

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
        model.eval()  # Set model to evaluation mode
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file not found at {args.model_path}")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # --- 2. Load Test Dataset Components ---
    print(f"Loading test data from: {args.test_data_dir}")
    try:
        with open(os.path.join(args.test_data_dir, 'As.pkl'), 'rb') as f:
            As_test = pickle.load(f)
        with open(os.path.join(args.test_data_dir, 'numes.pkl'), 'rb') as f:
            numes_test = pickle.load(f)
        with open(os.path.join(args.test_data_dir, 'rs.pkl'), 'rb') as f:
            rs_test = pickle.load(f)
        with open(os.path.join(args.test_data_dir, 'basers.pkl'), 'rb') as f:
            basers_test = pickle.load(f)
        # Load ground truth node labels
        with open(os.path.join(args.test_data_dir, 'node_classification_label.pkl'), 'rb') as f:
            node_class_gt = pickle.load(f)
        with open(os.path.join(args.test_data_dir, 'node_regression_label.pkl'), 'rb') as f:
            node_thresh_gt = pickle.load(f)
        with open(os.path.join(args.test_data_dir, 'target_xeff_labels.pkl'), 'rb') as f:
            node_xeff_gt = pickle.load(f)

        # Basic validation
        assert len(As_test) == len(numes_test) == len(rs_test) == len(basers_test) == \
               len(node_class_gt) == len(node_thresh_gt) == len(node_xeff_gt), \
            "Test data component length mismatch."
        print(f"Loaded {len(As_test)} test network instances.")

    except FileNotFoundError as e:
        print(f"Error loading test data file: {e}. Ensure all .pkl files are present in {args.test_data_dir}")
        return
    except Exception as e:
        print(f"An error occurred loading test data: {e}")
        return

    # --- 3. Create Test Dataloader ---
    test_dataset = NetDatasetNetworkCentric(
        args=args,  # Pass args if needed by dataset constructor
        As_list=As_test,
        numes_list=numes_test,
        rs_list=rs_test,
        basers_list=basers_test,
        node_class_labels_list=node_class_gt,  # Pass GT lists
        node_threshold_labels_list=node_thresh_gt,
        node_xeff_labels_list=node_xeff_gt
    )
    test_loader = DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False,
                             num_workers=0)  # num_workers=0 might be safer for debugging

    # --- 4. Initialize Metric Accumulators ---
    all_node_preds_cls_test, all_node_truths_cls_test = [], []
    all_node_preds_thr_test, all_node_truths_thr_test = [], []  # For finite threshold nodes only
    all_node_preds_xeff_test, all_node_truths_xeff_test = [], []  # Store all xeff predictions and truths

    all_count_test = 0
    correct_graph_my_model_count_test, correct_graph_gbb_count_test = 0, 0
    graph_truths_test, gbb_preds_test, pred_labels_my_model_test = [], [], []

    # _JGM_ Initialize JGM accumulators
    correct_graph_jgm_count_test = 0
    jgm_preds_test = []

    # Store raw predictions if saving
    raw_predictions = []

    # --- 5. Evaluation Loop (Network-by-Network) ---
    pbar_test = tqdm(
        enumerate(test_loader),
        total=len(test_loader),
        desc="Evaluating Network-by-Network"
    )

    for batch_i, (
            A_np_batch, numericals_np_batch, r_truth_batch, r_base_batch,
            node_class_labels_np_batch, node_reg_label_np_batch, node_xeff_label_np_batch
    ) in pbar_test:

        # --- Data preprocessing (batch size is 1) ---
        A_np = A_np_batch.squeeze(0).numpy()
        numericals_np = numericals_np_batch.squeeze(0).numpy()
        node_class_labels_np = node_class_labels_np_batch.squeeze(0).numpy()
        node_reg_label_np = node_reg_label_np_batch.squeeze(0).numpy()
        node_xeff_label_np = node_xeff_label_np_batch.squeeze(0).numpy()
        r_truth_val = r_truth_batch.squeeze(0).item()  # Get scalar value
        r_base_val = r_base_batch.squeeze(0).item()  # Get scalar value

        num_nodes = A_np.shape[0]
        if num_nodes == 0 or not np.any(A_np):
            print(f"Skipping network {batch_i} (empty or no edges).")
            continue
        all_count_test += 1

        # _JGM_ Calculate true weighted in/out degrees for the *full* network
        # s_in[i] = sum_j A[i, j] (sum over columns for each row)
        s_in_true_all_nodes = A_np.sum(axis=1)
        # s_out[i] = sum_j A[j, i] (sum over rows for each column)
        s_out_true_all_nodes = A_np.sum(axis=0)

        # Move ground truths needed later to CPU lists/arrays
        current_node_truths_cls = node_class_labels_np
        current_node_truths_thr = node_reg_label_np
        current_node_truths_xeff = node_xeff_label_np

        # Convert numericals for model input
        numericals = torch.from_numpy(numericals_np).to(torch.float32).to(device)

        # --- On-the-fly Node-ification & Input Prep ---
        numericals_permuted = numericals.permute(2, 0, 1)  # Shape: (N, M, d)

        if numericals_permuted.shape[1] < args.K or numericals_permuted.shape[2] < args.hidden + 1:
            print(f"Warning: Not enough trajectories/timesteps in test network {batch_i}. Skipping.")
            continue

        indices_for_seq = torch.tensor(random.sample(range(numericals_permuted.shape[1]), k=args.K)).to(device)
        # 修改为:
        # indices_for_seq = torch.arange(args.K, device=device)  # 确定地选择 0, 1, ..., K-1 条轨迹
        numericals_use = numericals_permuted.index_select(1, indices_for_seq)[:, :, 1:1 + args.hidden]  # (N, K, hidden)

        # --- Model Forward Pass ---
        node_logits_cls_pred, node_values_thr_pred, node_values_xeff_pred = model(numericals_use)

        # --- Get Predictions (Move to CPU for storage/metrics) ---
        node_preds_cls_i = node_logits_cls_pred.argmax(dim=-1).cpu().numpy()
        node_preds_thr_i = node_values_thr_pred.squeeze(-1).cpu().numpy()
        node_preds_xeff_i = node_values_xeff_pred.squeeze(-1).cpu().numpy()

        # --- Infer Graph-Level Label (using 50% sample heuristic) ---
        num_nodes_total = node_logits_cls_pred.shape[0]
        num_to_sample = max(1, int(num_nodes_total * 0.95))
        # num_to_sample = 1
        shuffled_indices_gpu = torch.randperm(num_nodes_total, device=device)
        sampled_indices_gpu = shuffled_indices_gpu[:num_to_sample]

        # Use sampled indices on the GPU tensors before moving to CPU
        sampled_logits_cls = node_logits_cls_pred[sampled_indices_gpu]
        sampled_values_thr = node_values_thr_pred[sampled_indices_gpu]  # Shape: (num_sample, 1)

        # --- _JGM_ START: Calculate JGM Prediction ---

        # 1. Get the same sampled indices on CPU
        sampled_indices_cpu = sampled_indices_gpu.cpu().numpy()

        # 2. Get true degrees for *only* the sampled nodes
        s_in_sampled = s_in_true_all_nodes[sampled_indices_cpu]
        s_out_sampled = s_out_true_all_nodes[sampled_indices_cpu]

        # 3. Calculate beta_VS (as discussed)
        beta_numerator = np.sum(s_out_sampled * s_in_sampled)
        beta_denominator = np.sum(s_out_sampled)

        graph_label_pred_jgm = -1  # Default/error

        if beta_denominator > 1e-9:  # Avoid division by zero
            beta_vs = beta_numerator / beta_denominator

            # 4. Apply JGM classification rule (mech=1 threshold 6.97)
            if beta_vs > 6.97:
                graph_label_pred_jgm = 2  # Sustainable
            else:
                graph_label_pred_jgm = 1  # Unsustainable

        else:
            # If sum of sampled out-degrees is zero (e.g., all sampled nodes are sources)
            # # Default to Unsustainable
            # graph_label_pred_jgm = 1  # Unsustainable
            print(f"Warning: sum of sampled in-degrees is zero (e.g., all sampled nodes are sources)."
                  f"JGM predict graph label is -1")

        # --- _JGM_ END ---

        # --- 3.5. (Continued) Get sampled xeff values ---
        # sampled_xeff_values = node_values_xeff_pred[sampled_indices_gpu]  # Shape: (num_sample, 1)

        # Apply ReLU and check conditions for xeff
        # temp_xeff_preds = torch.relu(sampled_xeff_values.detach())  # Shape: (num_sample, 1)
        # all_zero_xeff = (temp_xeff_preds < 1e-1).all()
        # all_one_xeff = (temp_xeff_preds > 0.95).all()  # Check if all are high

        # --- 4. Calculate Graph-Level Label from SAMPLED node predictions (NEW RULES) ---
        node_predicted_class_for_graph = sampled_logits_cls.argmax(dim=-1)  # Tensor on GPU
        graph_label_pred_i = -1  # Default/error value

        # Rule for Inactive (Class 0)
        if (node_predicted_class_for_graph == 1).all():
            graph_label_pred_i = 0  # Inactive
        else:
            # Apply ReLU equivalent for threshold check (only needed for Sustainable rule)
            temp_preds_thr = torch.relu(sampled_values_thr.detach())  # Apply ReLU, shape (num_sample, 1)

            # Check if all relevant threshold predictions are near zero
            sampled_preds_cls_cpu = node_predicted_class_for_graph.cpu().numpy()
            sampled_values_thr_cpu = temp_preds_thr.cpu().numpy().flatten()  # Flatten to 1D
            sampled_class0_indices = np.where(sampled_preds_cls_cpu == 0)[0]

            all_zero_reg = True  # Assume true initially
            if len(sampled_class0_indices) > 0:  # Only check if there are class 0 predictions
                if not (sampled_values_thr_cpu[sampled_class0_indices] < 1e-1).all():
                    all_zero_reg = False
            elif not (
                    node_predicted_class_for_graph == 1).all():  # If no class 0 were sampled, but not all nodes are class 1
                all_zero_reg = False
            # else: if all sampled are class 1, all_zero_reg remains True but won't trigger sustainable rule

            # Rule for Sustainable (Class 2)
            if (node_predicted_class_for_graph == 0).all() and all_zero_reg:
                graph_label_pred_i = 2  # Sustainable
            # Rule for Unsustainable (Class 1) - All other cases
            else:
                # Need to handle the case where graph_label was not set yet (e.g. if inactive rule failed)
                if graph_label_pred_i == -1:  # Check if not already set to Inactive
                    graph_label_pred_i = 1  # Unsustainable

        # --- Store Predictions and Ground Truths ---
        # Node-level
        all_node_preds_cls_test.extend(node_preds_cls_i)
        all_node_truths_cls_test.extend(current_node_truths_cls)
        all_node_preds_xeff_test.extend(node_preds_xeff_i)
        all_node_truths_xeff_test.extend(current_node_truths_xeff)

        # For threshold regression (only non-infinite ground truth)
        finite_mask_gt = ~np.isinf(current_node_truths_thr)
        all_node_preds_thr_test.extend(node_preds_thr_i[finite_mask_gt])
        all_node_truths_thr_test.extend(current_node_truths_thr[finite_mask_gt])

        # Graph-level
        graph_truths_test.append(r_truth_val)
        gbb_preds_test.append(r_base_val)
        pred_labels_my_model_test.append(graph_label_pred_i)
        if graph_label_pred_i == r_truth_val: correct_graph_my_model_count_test += 1
        if r_base_val == r_truth_val: correct_graph_gbb_count_test += 1

        # _JGM_ Store JGM graph-level results
        jgm_preds_test.append(graph_label_pred_jgm)
        if graph_label_pred_jgm == r_truth_val:
            correct_graph_jgm_count_test += 1

        # Store raw predictions for this network if requested
        if args.save_predictions:
            raw_predictions.append({
                'network_index': batch_i,
                'A_shape': A_np.shape,
                'rs_truth': r_truth_val,
                'rs_base': r_base_val,
                'rs_model_pred': graph_label_pred_i,
                'rs_jgm_pred': graph_label_pred_jgm,  # _JGM_ Added JGM prediction
                'node_class_pred': node_preds_cls_i.tolist(),
                'node_thresh_pred': node_preds_thr_i.tolist(),
                'node_xeff_pred': node_preds_xeff_i.tolist(),
                'node_class_truth': current_node_truths_cls.tolist(),
                'node_thresh_truth': [float(x) if not np.isinf(x) else 'inf' for x in current_node_truths_thr],
                'node_xeff_truth': current_node_truths_xeff.tolist()
            })

    # --- 6. Calculate Final Metrics ---
    print("\nInference finished. Calculating final metrics...")

    # Node classification metrics
    node_class_acc_test = metrics.accuracy_score(all_node_truths_cls_test, all_node_preds_cls_test)
    node_f1_test = metrics.f1_score(all_node_truths_cls_test, all_node_preds_cls_test, average='macro', zero_division=0)
    # Check unique labels present before calculating per-class metrics
    unique_labels_present = np.unique(all_node_truths_cls_test + all_node_preds_cls_test)
    labels_for_metric = [l for l in [0, 1] if l in unique_labels_present]
    if len(labels_for_metric) < 2:
        print(
            "Warning: Only one class present in test results for node classification. Per-class F1 might be misleading.")
        p_per_class_t, r_per_class_t, f_per_class_t, s_per_class_t = metrics.precision_recall_fscore_support(
            all_node_truths_cls_test, all_node_preds_cls_test, labels=labels_for_metric, average=None, zero_division=0)
        # Manually create F1 array for printing
        f_per_class_t_full = [0.0, 0.0]
        for idx, label in enumerate(labels_for_metric):
            f_per_class_t_full[label] = f_per_class_t[idx]
        f_per_class_t = f_per_class_t_full
    else:
        p_per_class_t, r_per_class_t, f_per_class_t, s_per_class_t = metrics.precision_recall_fscore_support(
            all_node_truths_cls_test, all_node_preds_cls_test, labels=[0, 1], average=None, zero_division=0)

    # Node regression metrics (RMSE, MAE)
    # Use the filtered lists containing only finite threshold values
    node_rmse_value_test = np.sqrt(
        metrics.mean_squared_error(all_node_truths_thr_test,
                                   all_node_preds_thr_test)) if all_node_truths_thr_test else 0.0
    node_mae_value_test = metrics.mean_absolute_error(all_node_truths_thr_test,
                                                      all_node_preds_thr_test) if all_node_truths_thr_test else 0.0

    # Use the complete xeff lists
    node_xeff_rmse_value_test = np.sqrt(
        metrics.mean_squared_error(all_node_truths_xeff_test,
                                   all_node_preds_xeff_test)) if all_node_truths_xeff_test else 0.0
    node_xeff_mae_value_test = metrics.mean_absolute_error(all_node_truths_xeff_test,
                                                           all_node_preds_xeff_test) if all_node_truths_xeff_test else 0.0

    # Graph-level metrics
    graph_acc_my_model_test = correct_graph_my_model_count_test / all_count_test if all_count_test > 0 else 0.0
    graph_acc_gbb_test = correct_graph_gbb_count_test / all_count_test if all_count_test > 0 else 0.0
    my_f1_test = metrics.f1_score(graph_truths_test, pred_labels_my_model_test, average='weighted', zero_division=0)
    base_gbb_f1_test = metrics.f1_score(graph_truths_test, gbb_preds_test, average='weighted', zero_division=0)
    my_mcc_test = metrics.matthews_corrcoef(graph_truths_test, pred_labels_my_model_test)
    base_gbb_mcc_test = metrics.matthews_corrcoef(graph_truths_test, gbb_preds_test)

    # _JGM_ Calculate JGM graph-level metrics
    graph_acc_jgm_test = correct_graph_jgm_count_test / all_count_test if all_count_test > 0 else 0.0
    jgm_f1_test = metrics.f1_score(graph_truths_test, jgm_preds_test, average='weighted', zero_division=0)
    jgm_mcc_test = metrics.matthews_corrcoef(graph_truths_test, jgm_preds_test)

    # --- ADDED: Count Graph Label Distribution ---
    print("\nCalculating graph label distributions...")

    total_valid_graphs = all_count_test  # Use the counter from the loop

    # Count ground truth labels
    truth_counts = Counter(graph_truths_test)
    truth_proportions = {label: count / total_valid_graphs if total_valid_graphs > 0 else 0
                         for label, count in truth_counts.items()}
    print(f"Ground Truth Graph Labels (Total: {total_valid_graphs}):")
    print(f"  Inactive (0): {truth_counts.get(0, 0)} ({truth_proportions.get(0, 0):.2%})")
    print(f"  Unsustainable (1): {truth_counts.get(1, 0)} ({truth_proportions.get(1, 0):.2%})")
    print(f"  Sustainable (2): {truth_counts.get(2, 0)} ({truth_proportions.get(2, 0):.2%})")

    # Count predicted labels
    pred_counts = Counter(pred_labels_my_model_test)
    pred_proportions = {label: count / total_valid_graphs if total_valid_graphs > 0 else 0
                        for label, count in pred_counts.items()}
    print(f"Model Predicted Graph Labels (Total: {total_valid_graphs}):")
    print(f"  Inactive (0): {pred_counts.get(0, 0)} ({pred_proportions.get(0, 0):.2%})")
    print(f"  Unsustainable (1): {pred_counts.get(1, 0)} ({pred_proportions.get(1, 0):.2%})")
    print(f"  Sustainable (2): {pred_counts.get(2, 0)} ({pred_proportions.get(2, 0):.2%})")

    # _JGM_ Count JGM predicted labels
    jgm_pred_counts = Counter(jgm_preds_test)
    jgm_pred_proportions = {label: count / total_valid_graphs if total_valid_graphs > 0 else 0
                            for label, count in jgm_pred_counts.items()}
    print(f"JGM Predicted Graph Labels (Total: {total_valid_graphs}):")
    print(f"  Inactive (0): {jgm_pred_counts.get(0, 0)} ({jgm_pred_proportions.get(0, 0):.2%})")
    print(f"  Unsustainable (1): {jgm_pred_counts.get(1, 0)} ({jgm_pred_proportions.get(1, 0):.2%})")
    print(f"  Sustainable (2): {jgm_pred_counts.get(2, 0)} ({jgm_pred_proportions.get(2, 0):.2%})")
    # --- END ADDED ---

    # --- 7. Print Results Table ---
    table = PrettyTable()
    # ...(rest of the table creation code remains the same)...

    # --- 7. Print Results Table ---
    table = PrettyTable()
    table.field_names = ["Metric", "Value"]
    # Removed training loss and epoch
    table.add_row(["-" * 25, "-" * 15])
    # Removed test loss rows
    # table.add_row(["Avg Test Class Loss", f"{avg_test_class_loss:.4f}"])
    # table.add_row(["Avg Test Reg Loss", f"{avg_test_reg_loss:.4f}"])
    # table.add_row(["Avg Test Xeff Reg Loss", f"{avg_test_xeff_reg_loss:.4f}"])
    table.add_row(["-" * 25, "-" * 15])
    table.add_row(["Node Class Accuracy", f"{node_class_acc_test:.4f}"])
    table.add_row(["Node F1 (macro)", f"{node_f1_test:.4f}"])
    table.add_row(["Node F1 (Class 0)", f"{f_per_class_t[0]:.4f}"])
    table.add_row(["Node F1 (Class 1)", f"{f_per_class_t[1]:.4f}"])
    table.add_row(["-" * 25, "-" * 15])
    table.add_row(["Node Threshold Reg RMSE", f"{node_rmse_value_test:.4f}"])
    table.add_row(["Node Threshold Reg MAE", f"{node_mae_value_test:.4f}"])
    table.add_row(["-" * 25, "-" * 15])
    table.add_row(["Node Xeff Reg RMSE", f"{node_xeff_rmse_value_test:.4f}"])
    table.add_row(["Node Xeff Reg MAE", f"{node_xeff_mae_value_test:.4f}"])
    table.add_row(["=" * 25, "=" * 15])
    table.add_row(["Graph Accuracy (Model)", f"{graph_acc_my_model_test:.4f}"])
    table.add_row(["Graph F1 (Model)", f"{my_f1_test:.4f}"])
    table.add_row(["Graph MCC (Model)", f"{my_mcc_test:.4f}"])
    table.add_row(["-" * 25, "-" * 15])
    table.add_row(["Graph Accuracy (GBB)", f"{graph_acc_gbb_test:.4f}"])
    table.add_row(["Graph F1 (GBB)", f"{base_gbb_f1_test:.4f}"])
    table.add_row(["Graph MCC (GBB)", f"{base_gbb_mcc_test:.4f}"])

    # _JGM_ Add JGM metrics to table
    table.add_row(["-" * 25, "-" * 15])
    table.add_row(["Graph Accuracy (JGM)", f"{graph_acc_jgm_test:.4f}"])
    table.add_row(["Graph F1 (JGM)", f"{jgm_f1_test:.4f}"])
    table.add_row(["Graph MCC (JGM)", f"{jgm_mcc_test:.4f}"])

    # ... (after calculating graph MCC GBB) ...

    table.add_row(["=" * 25, "=" * 15])
    table.add_row(["Truth Label Count (0/1/2)",
                   f"{truth_counts.get(0, 0)} / {truth_counts.get(1, 0)} / {truth_counts.get(2, 0)}"])
    table.add_row(["Truth Label Prop (0/1/2)",
                   f"{truth_proportions.get(0, 0):.2%} / {truth_proportions.get(1, 0):.2%} / {truth_proportions.get(2, 0):.2%}"])
    table.add_row(
        ["Model Label Count (0/1/2)", f"{pred_counts.get(0, 0)} / {pred_counts.get(1, 0)} / {pred_counts.get(2, 0)}"])
    table.add_row(["Model Label Prop (0/1/2)",
                   f"{pred_proportions.get(0, 0):.2%} / {pred_proportions.get(1, 0):.2%} / {pred_proportions.get(2, 0):.2%}"])

    # _JGM_ Add JGM counts to table
    table.add_row(["JGM Label Count (0/1/2)",
                   f"{jgm_pred_counts.get(0, 0)} / {jgm_pred_counts.get(1, 0)} / {jgm_pred_counts.get(2, 0)}"])
    table.add_row(["JGM Label Prop (0/1/2)",
                   f"{jgm_pred_proportions.get(0, 0):.2%} / {jgm_pred_proportions.get(1, 0):.2%} / {jgm_pred_proportions.get(2, 0):.2%}"])

    print("\n" + "=" * 20 + " Evaluation Results " + "=" * 20)

    print(table)

    # --- 8. Save Predictions (Optional) ---
    if args.save_predictions:
        os.makedirs(args.output_dir, exist_ok=True)
        # Generate a filename based on the model name
        model_basename = os.path.splitext(os.path.basename(args.model_path))[0]
        output_filename = os.path.join(args.output_dir, f"{model_basename}_predictions.pkl")
        print(f"Saving raw predictions to: {output_filename}")
        try:
            # Add final metrics to the saved data
            results_to_save = {
                'evaluation_args': vars(args),
                'metrics_summary': table.get_string(),
                'raw_predictions': raw_predictions,
                'aggregated_node_metrics': {
                    'accuracy': node_class_acc_test,
                    'f1_macro': node_f1_test,
                    'f1_class0': f_per_class_t[0],
                    'f1_class1': f_per_class_t[1],
                    'threshold_rmse': node_rmse_value_test,
                    'threshold_mae': node_mae_value_test,
                    'xeff_rmse': node_xeff_rmse_value_test,
                    'xeff_mae': node_xeff_mae_value_test
                },
                'aggregated_graph_metrics': {
                    'accuracy_model': graph_acc_my_model_test,
                    'f1_model': my_f1_test,
                    'mcc_model': my_mcc_test,
                    'accuracy_gbb': graph_acc_gbb_test,
                    'f1_gbb': base_gbb_f1_test,
                    'mcc_gbb': base_gbb_mcc_test,
                    'accuracy_jgm': graph_acc_jgm_test,  # _JGM_
                    'f1_jgm': jgm_f1_test,  # _JGM_
                    'mcc_jgm': jgm_mcc_test  # _JGM_
                }
            }
            with open(output_filename, 'wb') as f:
                pickle.dump(results_to_save, f)
            print("Predictions saved successfully.")
        except Exception as e:
            print(f"Error saving predictions: {e}")

    print("Evaluation script finished.")


if __name__ == '__main__':
    main()