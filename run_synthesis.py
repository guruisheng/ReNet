import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from torch.utils.data import DataLoader
import os
import datetime
import pickle


from model.ReNet import ReNet
from engine import train_valid, test
from dataloaders.data_loader_hyper import (
    load_raw_data,
    NetDatasetNodeCentric,
    NetDatasetNetworkCentric
)


EPSILON = 1e-8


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


def main():
    
    parser = argparse.ArgumentParser(
        description="Train and test with a corrected data splitting and imbalance handling pipeline.")
    
    
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay (L2 loss).')
    parser.add_argument('--epoch', type=int, default=100, help='Number of training epochs.')
    parser.add_argument('--train_size', type=int, default=64, help='Node batch size for training.')
    parser.add_argument('--valid_size', type=int, default=128, help='Node batch size for validation.')
    parser.add_argument('--test_size', type=int, default=1, help='Network batch size for testing (should be 1).')
    parser.add_argument('--valid_every', type=int, default=5, help='Frequency of validation (epochs).')

    
    parser.add_argument('--w_class', type=float, default=0.5, help='Weight for classification loss.')
    parser.add_argument('--w_threshold_reg', type=float, default=0.25, help='Weight for threshold regression loss.')
    parser.add_argument('--w_xeff_reg', type=float, default=0.25, help='Weight for x_eff regression loss.')

    
    parser.add_argument('--gpu', type=int, default=1, help='GPU ID to use. -1 for CPU.')
    parser.add_argument('--seed', type=int, default=2024, help='Random Seed for reproducibility.')
    parser.add_argument('--use_swanlab', action='store_true', help='Enable SwanLab logging.')
    parser.add_argument('--save_every', action='store_true', help='Save checkpoint every validation epoch.')

    
    parser.add_argument('--hidden', type=int, default=9, help='Number of time steps used (seq_len for Transformer).')
    parser.add_argument('--K', type=int, default=14, help='Number of trajectories sampled for input.')
    parser.add_argument('--mech', type=int, default=1, help='Mechanism type for data loading.')
    parser.add_argument('--type', type=str, default='all', help='Dataset type flag for NetDataset.')

    
    parser.add_argument('--enable_imbalance_handling', action='store_true',
                        help='Enable downsampling of majority class and upweighting the loss.')
    parser.add_argument('--downsample_ratio', type=float, default=15.0,
                        help='Ratio of majority to minority samples after downsampling (e.g., 1.0 for 1:1).')


    parser.add_argument('--trans_layers', type=int, default=10, help='Number of Transformer encoder layers.')
    parser.add_argument('--trans_emb_size', type=int, default=128,
                        help='Embedding size (dim_val) for Transformer.这个除以n_heads必须得是整数。相当于《Attention is all you need》里的d_model')
    parser.add_argument('--trans_hidden_dim', type=int, default=256,
                        help='Feedforward hidden dimension in Transformer.这个可以随便设。相当于《Attention is all you need》里的d_ffn。在LLM中一般设置为d_model的4~5倍')
    parser.add_argument('--n_heads', type=int, default=8, help='Number of attention heads in Transformer.')
    parser.add_argument('--dropout', type=float, default=0.1, help='General dropout rate.')
    parser.add_argument('--transformer_activation_str', type=str, default='gelu',
                        help='Activation function for Transformer FFN.')

    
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

    
    parser.add_argument('--head_cls_mlp_head_layers', type=int, default=5,
                        help='Number of layers in the final MLP heads.')
    parser.add_argument('--head_thr_mlp_head_layers', type=int, default=5,
                        help='Number of layers in the final MLP heads.')
    parser.add_argument('--head_xeff_mlp_head_layers', type=int, default=5,
                        help='Number of layers in the final MLP heads.')
    parser.add_argument('--class_mlp_activation_str', type=str, default='mish', help='Activation function for MLPs.')
    parser.add_argument('--node_threshold_reg_mlp_activation_str', type=str, default='elu', help='Activation function for MLPs.')
    parser.add_argument('--node_xeff_reg_mlp_activation_str', type=str, default='relu', help='Activation function for MLPs.')

    args = parser.parse_args()

    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.gpu >= 0 and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    
    now = datetime.datetime.now()
    date_str = now.strftime("%Y.%m.%d")  
    time_str = now.strftime("%H.%M.%S")  
    
    timestamp_subdir = os.path.join(date_str, time_str)
    print(f"Timestamp for this run: {timestamp_subdir}")
    
    all_data = load_raw_data(args)
    As, numes, rs, basers, node_class, node_thresh, node_xeff = all_data

    
    num_networks = len(As)
    network_indices = list(range(num_networks))
    random.shuffle(network_indices)

    train_split_idx = int(num_networks * 0.8)
    valid_split_idx = int(num_networks * 0.9)

    train_indices = network_indices[:train_split_idx]
    valid_indices = network_indices[train_split_idx:valid_split_idx]
    test_indices = network_indices[valid_split_idx:]

    print(f"Network-level split: Train={len(train_indices)}, Valid={len(valid_indices)}, Test={len(test_indices)}")

    
    print("Saving the extracted datasets (Train, Valid, Test) splits...")
    
    base_save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "saved_models",
                                 'checkpoints',
                                 f'mech_{args.mech}',
                                 timestamp_subdir)

    
    def save_dataset_split(indices, split_name):
        split_save_dir = os.path.join(base_save_dir, f'{split_name}_dataset')
        os.makedirs(split_save_dir, exist_ok=True)

        data_to_save = {
            'As.pkl': [As[i] for i in indices],
            'numes.pkl': [numes[i] for i in indices],
            'rs.pkl': [rs[i] for i in indices],
            'basers.pkl': [basers[i] for i in indices],
            'node_classification_label.pkl': [node_class[i] for i in indices],
            'node_regression_label.pkl': [node_thresh[i] for i in indices],
            'target_xeff_labels.pkl': [node_xeff[i] for i in indices]
        }

        print(f"  Saving {split_name} dataset to {split_save_dir}...")
        for filename, data_list in data_to_save.items():
            save_path = os.path.join(split_save_dir, filename)
            with open(save_path, 'wb') as f:
                pickle.dump(data_list, f)
        print(f"  {split_name.capitalize()} dataset saved successfully.")

    
    save_dataset_split(train_indices, 'train')
    save_dataset_split(valid_indices, 'valid')
    save_dataset_split(test_indices, 'test')
    print("All dataset splits saved successfully.")
    

    
    train_dataset = NetDatasetNodeCentric(
        mode='train', args=args,
        As_list=[As[i] for i in train_indices],
        numes_list=[numes[i] for i in train_indices],
        node_class_labels_list=[node_class[i] for i in train_indices],
        node_threshold_labels_list=[node_thresh[i] for i in train_indices],
        node_xeff_labels_list=[node_xeff[i] for i in train_indices]
    )

    
    valid_dataset = NetDatasetNodeCentric(
        mode='valid', args=args,
        As_list=[As[i] for i in valid_indices],
        numes_list=[numes[i] for i in valid_indices],
        node_class_labels_list=[node_class[i] for i in valid_indices],
        node_threshold_labels_list=[node_thresh[i] for i in valid_indices],
        node_xeff_labels_list=[node_xeff[i] for i in valid_indices]
    )

    
    test_dataset = NetDatasetNetworkCentric(
        args=args,
        As_list=[As[i] for i in test_indices],
        numes_list=[numes[i] for i in test_indices],
        rs_list=[rs[i] for i in test_indices],
        basers_list=[basers[i] for i in test_indices],
        node_class_labels_list=[node_class[i] for i in test_indices],
        node_threshold_labels_list=[node_thresh[i] for i in test_indices],
        node_xeff_labels_list=[node_xeff[i] for i in test_indices]
    )

    
    train_loader = DataLoader(train_dataset, batch_size=args.train_size, shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.valid_size, shuffle=False, num_workers=4, pin_memory=True)
    
    test_loader = DataLoader(test_dataset, batch_size=args.test_size, shuffle=False, num_workers=4, pin_memory=True)

    
    model = ReNet(
        input_plane=args.K, seq_len=args.hidden,
        trans_layers=args.trans_layers, trans_emb_size=args.trans_emb_size,
        trans_hidden_dim=args.trans_hidden_dim, n_heads=args.n_heads,

        global_moe_intermediate_size=args.global_moe_intermediate_size, global_moe_n_routed_experts=args.global_moe_n_routed_experts,
        global_moe_n_shared_experts=args.global_moe_n_shared_experts,global_moe_num_experts_per_tok=args.global_moe_num_experts_per_tok,

        task_moe_cls_intermediate_size=args.task_moe_cls_intermediate_size, task_moe_cls_n_routed_experts=args.task_moe_cls_n_routed_experts,
        task_moe_cls_n_shared_experts=args.task_moe_cls_n_shared_experts,task_moe_cls_num_experts_per_tok=args.task_moe_cls_num_experts_per_tok,

        task_moe_thr_intermediate_size=args.task_moe_thr_intermediate_size, task_moe_thr_n_routed_experts=args.task_moe_thr_n_routed_experts,
        task_moe_thr_n_shared_experts=args.task_moe_thr_n_shared_experts,task_moe_thr_num_experts_per_tok=args.task_moe_thr_num_experts_per_tok,

        task_moe_xeff_intermediate_size=args.task_moe_xeff_intermediate_size, task_moe_xeff_n_routed_experts=args.task_moe_xeff_n_routed_experts,
        task_moe_xeff_n_shared_experts=args.task_moe_xeff_n_shared_experts,task_moe_xeff_num_experts_per_tok=args.task_moe_xeff_num_experts_per_tok,

        aux_loss_alpha=args.aux_loss_alpha,
        head_cls_mlp_head_layers=args.head_cls_mlp_head_layers, head_thr_mlp_head_layers=args.head_thr_mlp_head_layers,
        head_xeff_mlp_head_layers=args.head_xeff_mlp_head_layers,
        args=args,
        transformer_activation_fn_class=get_activation_class(args.transformer_activation_str),
        mlp_activation_fn_class=get_activation_class(args.class_mlp_activation_str),
        mlp_activation_fn_node_threshold_reg=get_activation_class(args.node_threshold_reg_mlp_activation_str),
        mlp_activation_fn_node_xeff_reg=get_activation_class(args.node_xeff_reg_mlp_activation_str)
    ).to(device)
    print(f"Model {model.__class__.__name__} created.")
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params / 1e6:.2f}M")

    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    
    if args.enable_imbalance_handling:
        print("Calculating class weights for the (downsampled) training set...")
        
        train_labels = train_dataset.node_class_labels

        counts = np.bincount(train_labels)
        if len(counts) < 2:  
            print("Warning: Only one class present in the training set after processing. Using unweighted loss.")
            classification_criterion = nn.CrossEntropyLoss()
        else:
            n_class0, n_class1 = counts[0], counts[1]
            weight_for_0 = (n_class0 + n_class1) / (2.0 * n_class0)
            weight_for_1 = (n_class0 + n_class1) / (2.0 * n_class1)
            class_weights = torch.tensor([weight_for_0, weight_for_1], dtype=torch.float32).to(device)

            print(f"Final training class counts: Class 0={n_class0}, Class 1={n_class1}")
            print(f"Calculated loss weights: Class 0={weight_for_0:.2f}, Class 1={weight_for_1:.2f}")

            classification_criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        print("Using standard (unweighted) CrossEntropyLoss.")
        classification_criterion = nn.CrossEntropyLoss()

    threshold_regression_criterion = nn.HuberLoss()
    xeff_regression_criterion = nn.HuberLoss()

    
    trained_model, final_train_loss_norm = train_valid(
        model=model, train_dataset=train_dataset, valid_dataset=valid_dataset,
        train_dataloader=train_loader, valid_dataloader=valid_loader,
        optimizer=optimizer, classification_criterion=classification_criterion,
        threshold_regression_criterion=threshold_regression_criterion,
        xeff_regression_criterion=xeff_regression_criterion,
        args=args, epsilon=EPSILON,
        w_class=args.w_class, w_reg=args.w_threshold_reg, w_xeff_reg=args.w_xeff_reg,
        timestamp_subdir=timestamp_subdir
    )

    
    print("Starting final testing (network-by-network)...")
    test(
        model=trained_model, test_dataloader=test_loader,
        classification_criterion=classification_criterion,
        threshold_regression_criterion=threshold_regression_criterion,
        xeff_regression_criterion=xeff_regression_criterion,
        args=args, epoch=args.epoch - 1,
        final_train_loss_norm=final_train_loss_norm,
        w_class=args.w_class, w_reg=args.w_threshold_reg, w_xeff_reg=args.w_xeff_reg,
        timestamp_subdir=timestamp_subdir
    )

    print("Script finished successfully.")


if __name__ == '__main__':
    main()