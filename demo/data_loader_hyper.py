import warnings
import random
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

warnings.filterwarnings('ignore')


def load_raw_data(args):
    """
    Loads all raw, network-centric datasets from the specified pickle files.

    Args:
        args (object): Configuration object with data paths (e.g., args.mech).

    Returns:
        tuple: A tuple containing lists of all loaded data, where each list
               element corresponds to a single network.
    """
    print("Loading raw network-centric data from disk...")
    # This path might need to be adjusted based on your project structure
    base_path = f'./dataloaders/data/mech_{args.mech}/synthetic/'

    As = pickle.load(open(base_path + 'As.pkl', 'rb'))
    numes = pickle.load(open(base_path + 'numes.pkl', 'rb'))
    rs = pickle.load(open(base_path + 'rs.pkl', 'rb'))
    basers = pickle.load(open(base_path + 'basers.pkl', 'rb'))
    node_class_labels = pickle.load(open(base_path + 'node_classification_label.pkl', 'rb'))
    node_threshold_labels = pickle.load(open(base_path + 'node_regression_label.pkl', 'rb'))
    node_xeff_labels = pickle.load(open(base_path + 'target_xeff_labels.pkl', 'rb'))

    # Basic validation
    assert len(As) == len(numes) == len(rs), "Mismatch in dataset lengths."
    print(f"Successfully loaded {len(As)} network instances.")

    return As, numes, rs, basers, node_class_labels, node_threshold_labels, node_xeff_labels


class NetDatasetNodeCentric(Dataset):
    """
    A PyTorch Dataset for node-centric training and validation.

    This class takes pre-split lists of network data, flattens them into a
    node-centric format, and optionally downsamples the majority class for
    the training set to handle class imbalance.
    """

    def __init__(self, mode, args, As_list, numes_list, node_class_labels_list,
                 node_threshold_labels_list, node_xeff_labels_list):
        super(NetDatasetNodeCentric, self).__init__()
        self.mode = mode
        self.args = args

        print(f"Initializing Node-Centric dataset for '{self.mode}' mode...")

        # --- 1. Flatten network data into node-centric lists ---
        all_node_numes, all_node_class_labels, all_node_threshold_labels, all_node_xeff_labels = [], [], [], []
        for i in tqdm(range(len(As_list)), desc=f"Un-nesting nodes for {self.mode} set"):
            # ... (omitted network data) ...
            nume_net = numes_list[i]
            class_labels_net = node_class_labels_list[i]
            threshold_labels_net = node_threshold_labels_list[i]
            xeff_labels_net = node_xeff_labels_list[i]
            num_nodes = nume_net.shape[2]

            for node_idx in range(num_nodes):
                all_node_numes.append(nume_net[:, :, node_idx])
                all_node_class_labels.append(class_labels_net[node_idx])
                all_node_threshold_labels.append(threshold_labels_net[node_idx])
                all_node_xeff_labels.append(xeff_labels_net[node_idx])

        # --- 2. Optional Downsampling for Training Set ---
        if self.mode == 'train' and getattr(self.args, 'enable_imbalance_handling', False):
            print("Class imbalance handling enabled. Downsampling the majority class...")
            labels_array = np.array(all_node_class_labels)
            minority_indices = np.where(labels_array == 1)[0].tolist()
            majority_indices = np.where(labels_array == 0)[0].tolist()

            n_minority = len(minority_indices)
            n_majority_original = len(majority_indices)

            downsample_ratio = getattr(self.args, 'downsample_ratio', 1.0)
            n_majority_downsampled = int(n_minority * downsample_ratio)
            n_majority_downsampled = min(n_majority_original, n_majority_downsampled)

            print(f"Original train distribution: Class 0={n_majority_original}, Class 1={n_minority}")
            print(f"Downsampling Class 0 to {n_majority_downsampled} samples.")

            majority_indices_sampled = random.sample(majority_indices, n_majority_downsampled)
            final_indices = minority_indices + majority_indices_sampled
            random.shuffle(final_indices)

            self.numes = [all_node_numes[i] for i in final_indices]
            self.node_class_labels = [all_node_class_labels[i] for i in final_indices]
            self.node_threshold_labels = [all_node_threshold_labels[i] for i in final_indices]
            self.node_xeff_labels = [all_node_xeff_labels[i] for i in final_indices]

            print(f"Downsampling complete. New training set size: {len(self.numes)}")
        else:
            self.numes = all_node_numes
            self.node_class_labels = all_node_class_labels
            self.node_threshold_labels = all_node_threshold_labels
            self.node_xeff_labels = all_node_xeff_labels

        print(f"Node-Centric '{self.mode}' dataset created with {len(self.numes)} samples.")

    def __getitem__(self, index):
        return (
            np.array(self.numes[index]),
            self.node_class_labels[index],
            np.float32(self.node_threshold_labels[index]),
            np.float32(self.node_xeff_labels[index])
        )

    def __len__(self):
        return len(self.numes)


class NetDatasetNetworkCentric(Dataset):
    """
    A PyTorch Dataset for network-centric testing.

    This class takes pre-split lists of network data and serves them one
    entire network at a time. This is ideal for final testing to simulate
    real-world evaluation on complete, unseen networks.
    """

    def __init__(self, args, As_list, numes_list, rs_list, basers_list,
                 node_class_labels_list, node_threshold_labels_list, node_xeff_labels_list):
        super(NetDatasetNetworkCentric, self).__init__()
        self.args = args

        # Store the provided lists of network data directly
        self.As = As_list
        self.numes = numes_list
        self.rs = rs_list
        self.basers = basers_list
        self.node_class_labels = node_class_labels_list
        self.node_threshold_labels = node_threshold_labels_list
        self.node_xeff_labels = node_xeff_labels_list

        print(f"Network-Centric 'test' dataset created with {len(self.As)} network samples.")

    def __getitem__(self, index):
        # Returns all data associated with a single network
        return (
            np.array(self.As[index]),
            np.array(self.numes[index]),
            self.rs[index],
            self.basers[index],
            np.array(self.node_class_labels[index]),
            np.array(self.node_threshold_labels[index]),
            np.array(self.node_xeff_labels[index])
        )

    def __len__(self):
        return len(self.As)