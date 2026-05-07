import torch
import torch.nn.functional as F
from prettytable import PrettyTable
import numpy as np
import random
from sklearn import metrics
import wandb
from tqdm import tqdm
from utils import *
import os
import torch
import torch.nn.functional as F
from torch import nn
import swanlab


def process_instance(
        
        numericals,
        node_class_labels,
        node_threshold_label,
        node_xeff_label,
        args
):

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device('cuda:' + str(args.gpu))
    else:
        device = torch.device('cpu')

    numericals_on_device = numericals.to(torch.float32).to(device)

    
    node_class_labels_on_device = node_class_labels.long().to(device)
    node_threshold_label_on_device = node_threshold_label.float().to(device)
    node_xeff_label_on_device = node_xeff_label.float().to(device)

    
    return (
        numericals_on_device,
        node_class_labels_on_device,
        node_threshold_label_on_device,
        node_xeff_label_on_device
    )

def train_valid(
        model,
        train_dataset,
        valid_dataset,
        train_dataloader,
        valid_dataloader,
        optimizer,
        classification_criterion,
        threshold_regression_criterion,
        xeff_regression_criterion,
        args,
        timestamp_subdir,
        epsilon=1e-8,
        w_class=1.0,
        w_reg=1.0,  
        w_xeff_reg=1.0  
):

    if getattr(args, 'use_swanlab', False):
        try:
            import swanlab
            
            if not swanlab.is_active():
                swanlab.init(config=args)
        except ImportError:
            print("Warning: 'use_swanlab' is True, but swanlab is not installed. Disabling SwanLab logging.")
            args.use_swanlab = False

    
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    model.to(device)

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")
    os.makedirs(save_dir, exist_ok=True)

    
    
    full_checkpoint_dir = os.path.join(
        save_dir,
        'checkpoints',
        f'mech_{args.mech}',
        timestamp_subdir  
    )
    
    checkpoint_saver = CheckpointSaver(
        dirpath=full_checkpoint_dir,  
        decreasing=True,
        
        top_n=10000,
        save_every=args.save_every
    )

    
    initial_loss_class = None
    initial_loss_reg = None
    initial_loss_xeff_reg = None

    
    for epoch in range(args.epoch):
        model.train()
        train_total_loss_normed_accum = 0.0
        train_class_loss_accum, train_reg_loss_accum, train_xeff_reg_loss_accum = 0.0, 0.0, 0.0

        if epoch == 0:
            temp_class_losses, temp_reg_losses, temp_xeff_reg_losses = [], [], []

        pbar_train = tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f"Epoch {epoch} [Train]")

        
        for i, (
                numericals_np, node_class_labels_np,
                node_reg_label_np, node_xeff_label_np
        ) in pbar_train:

            
            if numericals_np.shape[0] == 0:
                continue

            
            numericals, node_class_labels, node_reg_label, node_xeff_label = process_instance(
                numericals_np, node_class_labels_np,
                node_reg_label_np, node_xeff_label_np, args
            )

            if numericals.shape[1] < args.K:
                print(f"Warning: Not enough trajectories ({numericals.shape[1]}) to sample {args.K}. Skipping batch.")
                continue

            
            indices_for_seq = torch.tensor(random.sample(range(numericals.shape[1]), k=args.K)).to(device)

            
            if numericals.shape[2] < args.hidden + 1:
                print(
                    f"Warning: Not enough time steps ({numericals.shape[2]}) to sample {args.hidden}. Skipping batch.")
                continue

            
            
            numericals_use = numericals.index_select(1, indices_for_seq)[:, :, 1:1 + args.hidden]

            node_classification_logits, node_regression_values, node_xeff_values = model(numericals_use)

            
            class_loss = classification_criterion(node_classification_logits, node_class_labels)

            non_inf_mask = (node_class_labels == 0)

            reg_loss = torch.tensor(0., device=device)
            if non_inf_mask.any():
                reg_preds = node_regression_values[non_inf_mask]
                reg_targets = node_reg_label[non_inf_mask].unsqueeze(-1)
                reg_loss = threshold_regression_criterion(reg_preds, reg_targets)

            if args.mech == 1:
                
                xeff_targets = node_xeff_label.unsqueeze(-1)
                xeff_reg_loss = xeff_regression_criterion(node_xeff_values, xeff_targets)
            else:
                xeff_reg_loss = torch.tensor(0., device=device)
                if non_inf_mask.any():
                    xeff_preds = node_xeff_values[non_inf_mask]
                    xeff_targets = node_xeff_label[non_inf_mask].unsqueeze(-1)
                    xeff_reg_loss = xeff_regression_criterion(xeff_preds, xeff_targets)

            
            if epoch == 0:
                temp_class_losses.append(class_loss.item())
                if reg_loss.item() > 0: temp_reg_losses.append(reg_loss.item())
                if xeff_reg_loss.item() > 0: temp_xeff_reg_losses.append(xeff_reg_loss.item())
                
                loss = (w_class * class_loss) + (w_reg * reg_loss) + (w_xeff_reg * xeff_reg_loss)
                pbar_postfix = {"cls_l": f"{class_loss.item():.4f}", "reg_l": f"{reg_loss.item():.4f}",
                                "xeff_l": f"{xeff_reg_loss.item():.4f}"}
            else:
                norm_class_loss = class_loss / (initial_loss_class + epsilon)
                norm_reg_loss = reg_loss / (initial_loss_reg + epsilon)
                norm_xeff_reg_loss = xeff_reg_loss / (initial_loss_xeff_reg + epsilon)
                loss = (w_class * norm_class_loss) + (w_reg * norm_reg_loss) + (w_xeff_reg * norm_xeff_reg_loss)

                train_class_loss_accum += class_loss.item()
                train_reg_loss_accum += reg_loss.item()
                train_xeff_reg_loss_accum += xeff_reg_loss.item()
                train_total_loss_normed_accum += loss.item()
                pbar_postfix = {"norm_l": f"{loss.item():.4f}", "cls_l": f"{class_loss.item():.4f}",
                                "reg_l": f"{reg_loss.item():.4f}"}

            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar_train.set_postfix(pbar_postfix)

        
        if epoch == 0:
            initial_loss_class = np.mean(temp_class_losses) if temp_class_losses else epsilon
            initial_loss_reg = np.mean(temp_reg_losses) if temp_reg_losses else epsilon
            initial_loss_xeff_reg = np.mean(temp_xeff_reg_losses) if temp_xeff_reg_losses else epsilon
            print(
                f"\nInitial Losses (for normalization): Class={initial_loss_class:.4f}, Reg={initial_loss_reg:.4f}, Xeff_Reg={initial_loss_xeff_reg:.4f}")
            continue

        
        avg_train_total_loss_normed = train_total_loss_normed_accum / len(train_dataloader)
        avg_train_class_loss = train_class_loss_accum / len(train_dataloader)
        avg_train_reg_loss = train_reg_loss_accum / len(train_dataloader)
        avg_train_xeff_reg_loss = train_xeff_reg_loss_accum / len(train_dataloader)
        print(
            f"\nEpoch {epoch}, Avg Train Loss (Normed): {avg_train_total_loss_normed:.4f}, Avg Class Loss: {avg_train_class_loss:.4f}, Avg Reg Loss: {avg_train_reg_loss:.4f}, Avg Xeff Reg Loss: {avg_train_xeff_reg_loss:.4f}")

        if getattr(args, 'use_swanlab', False) and swanlab.is_active():
            swanlab.log({
                'train/avg_epoch_total_loss_normed': avg_train_total_loss_normed,
                'train/avg_epoch_class_loss_raw': avg_train_class_loss,
                'train/avg_epoch_reg_loss_raw': avg_train_reg_loss,
                'train/avg_epoch_xeff_reg_loss_raw': avg_train_xeff_reg_loss,
                "epoch": epoch
            })

        
        if epoch % args.valid_every == 0 and epoch > 0:
            with torch.no_grad():
                model.eval()
                valid_total_loss_normed_accum, valid_class_loss_accum, valid_reg_loss_accum, valid_xeff_reg_loss_accum = 0.0, 0.0, 0.0, 0.0
                all_node_preds, all_node_truths = [], []
                preds_list, truths_list = [], []
                xeff_preds_list, xeff_truths_list = [], []

                pbar_valid = tqdm(enumerate(valid_dataloader), total=len(valid_dataloader),
                                  desc=f"Epoch {epoch} [Valid]")

                
                for i, (
                        numericals_np, node_class_labels_np,
                        node_reg_label_np, node_xeff_label_np
                ) in pbar_valid:

                    if numericals_np.shape[0] == 0:
                        continue

                    
                    numericals, node_class_labels, node_reg_label, node_xeff_label = process_instance(
                        numericals_np, node_class_labels_np, node_reg_label_np,
                        node_xeff_label_np, args
                    )

                    
                    if numericals.shape[1] < args.K or numericals.shape[2] < args.hidden + 1:
                        continue
                    indices_for_seq = torch.tensor(random.sample(range(numericals.shape[1]), k=args.K)).to(device)
                    numericals_use = numericals.index_select(1, indices_for_seq)[:, :, 1:1 + args.hidden]

                    node_classification_logits, node_regression_values, node_xeff_values = model(numericals_use)

                    class_loss = classification_criterion(node_classification_logits, node_class_labels)

                    non_inf_mask = (node_class_labels == 0)

                    reg_loss = torch.tensor(0., device=device)
                    if non_inf_mask.any():
                        reg_loss = threshold_regression_criterion(node_regression_values[non_inf_mask],
                                                        node_reg_label[non_inf_mask].unsqueeze(-1))

                    if args.mech == 1:
                        
                        xeff_targets = node_xeff_label.unsqueeze(-1)
                        xeff_reg_loss = xeff_regression_criterion(node_xeff_values, xeff_targets)
                    else:
                        xeff_reg_loss = torch.tensor(0., device=device)
                        if non_inf_mask.any():
                            xeff_reg_loss = xeff_regression_criterion(node_xeff_values[non_inf_mask],
                                                                 node_xeff_label[non_inf_mask].unsqueeze(-1))

                    norm_loss = (w_class * (class_loss / (initial_loss_class + epsilon))) + \
                                (w_reg * (reg_loss / (initial_loss_reg + epsilon))) + \
                                (w_xeff_reg * (xeff_reg_loss / (initial_loss_xeff_reg + epsilon)))

                    valid_total_loss_normed_accum += norm_loss.item()
                    valid_class_loss_accum += class_loss.item()
                    valid_reg_loss_accum += reg_loss.item()
                    valid_xeff_reg_loss_accum += xeff_reg_loss.item()

                    
                    node_predicted_class = node_classification_logits.argmax(dim=-1)
                    all_node_preds.extend(node_predicted_class.cpu().numpy())
                    all_node_truths.extend(node_class_labels.cpu().numpy())

                    if non_inf_mask.any():
                        preds_list.extend(node_regression_values[non_inf_mask].view(-1).cpu().numpy())
                        truths_list.extend(node_reg_label[non_inf_mask].view(-1).cpu().numpy())

                    if args.mech == 1:
                        xeff_preds_list.extend(node_xeff_values.view(-1).cpu().numpy())
                        xeff_truths_list.extend(node_xeff_label.view(-1).cpu().numpy())
                    else:
                        if non_inf_mask.any():
                            xeff_preds_list.extend(node_xeff_values[non_inf_mask].view(-1).cpu().numpy())
                            xeff_truths_list.extend(node_xeff_label[non_inf_mask].view(-1).cpu().numpy())

                
                avg_valid_total_loss_normed = valid_total_loss_normed_accum / len(valid_dataloader)
                avg_valid_class_loss = valid_class_loss_accum / len(valid_dataloader)
                avg_valid_reg_loss = valid_reg_loss_accum / len(valid_dataloader)
                avg_valid_xeff_reg_loss = valid_xeff_reg_loss_accum / len(valid_dataloader)

                
                node_class_acc = metrics.accuracy_score(all_node_truths, all_node_preds)
                node_f1 = metrics.f1_score(all_node_truths, all_node_preds, average='macro', zero_division=0)
                node_rmse_value = np.sqrt(metrics.mean_squared_error(truths_list, preds_list)) if truths_list else 0.0
                node_mae_value = metrics.mean_absolute_error(truths_list, preds_list) if truths_list else 0.0
                node_xeff_rmse_value = np.sqrt(
                    metrics.mean_squared_error(xeff_truths_list, xeff_preds_list)) if xeff_truths_list else 0.0
                node_xeff_mae_value = metrics.mean_absolute_error(xeff_truths_list,
                                                                  xeff_preds_list) if xeff_truths_list else 0.0

                
                table = PrettyTable()
                table.field_names = ["Metric", "Value"]
                table.add_row(["Avg Valid Loss (Normed)", f"{avg_valid_total_loss_normed:.4f}"])
                table.add_row(["Avg Valid Class Loss (Raw)", f"{avg_valid_class_loss:.4f}"])
                table.add_row(["Avg Valid Reg Loss (Raw)", f"{avg_valid_reg_loss:.4f}"])
                table.add_row(["Avg Valid Xeff Reg Loss (Raw)", f"{avg_valid_xeff_reg_loss:.4f}"])
                table.add_row(["-" * 25, "-" * 15])
                table.add_row(["Node Class Accuracy", f"{node_class_acc:.4f}"])
                table.add_row(["Node F1 (macro)", f"{node_f1:.4f}"])
                table.add_row(["-" * 25, "-" * 15])
                table.add_row(["Node Threshold Reg RMSE", f"{node_rmse_value:.4f}"])
                table.add_row(["Node Threshold Reg MAE", f"{node_mae_value:.4f}"])
                table.add_row(["-" * 25, "-" * 15])
                table.add_row(["Node Xeff Reg RMSE", f"{node_xeff_rmse_value:.4f}"])
                table.add_row(["Node Xeff Reg MAE", f"{node_xeff_mae_value:.4f}"])

                print("\n" + "=" * 20 + f" Validation Epoch {epoch} " + "=" * 20)
                print(table)

                
                if getattr(args, 'use_swanlab', False) and swanlab.is_active():
                    log_dict = {
                        'valid/avg_loss_normed': avg_valid_total_loss_normed,
                        'valid/avg_class_loss_raw': avg_valid_class_loss,
                        'valid/avg_reg_loss_raw': avg_valid_reg_loss,
                        'valid/avg_xeff_reg_loss_raw': avg_valid_xeff_reg_loss,
                        'valid/node_class_acc': node_class_acc,
                        'valid/node_f1_macro': node_f1,
                        'valid/node_threshold_rmse': node_rmse_value,
                        'valid/node_threshold_mae': node_mae_value,
                        'valid/node_xeff_rmse': node_xeff_rmse_value,
                        'valid/node_xeff_mae': node_xeff_mae_value,
                        'epoch': epoch
                    }
                    swanlab.log(log_dict)

                
                checkpoint_saver(model, epoch, metric_val=avg_valid_total_loss_normed)

    
    return model, avg_train_total_loss_normed


@torch.no_grad()
def test(
        model,
        test_dataloader,
        classification_criterion,
        threshold_regression_criterion,
        xeff_regression_criterion,
        args,
        epoch,
        final_train_loss_norm,
        timestamp_subdir,
        w_class=1.0,
        w_reg=1.0,
        w_xeff_reg=1.0
):
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    print("Testing with the model state from the end of training (network-by-network).")

    
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")
    test_model_save_dir = os.path.join(
        save_dir,
        'checkpoints',
        f'mech_{args.mech}',
        timestamp_subdir,  
        'test'  
    )
    os.makedirs(test_model_save_dir, exist_ok=True)  
    
    test_model_filename = f"tested_model_epoch_{epoch}.pt"  
    test_model_save_path = os.path.join(test_model_save_dir, test_model_filename)
    

    
    test_class_loss_accum, test_reg_loss_accum, test_xeff_reg_loss_accum = 0.0, 0.0, 0.0
    all_node_preds_test, all_node_truths_test = [], []
    preds_list_test, truths_list_test = [], []
    xeff_preds_list_test, xeff_truths_list_test = [], []

    
    all_count_test, correct_graph_my_model_count_test, correct_graph_gbb_count_test = 0, 0, 0
    graph_truths_test, gbb_preds_test, pred_labels_my_model_test = [], [], []

    pbar_test = tqdm(
        enumerate(test_dataloader),
        total=len(test_dataloader),
        desc="Testing Network-by-Network"
    )

    
    for batch_i, (
            A_np, numericals_np, r_truth_np, r_base_np,
            node_class_labels_np, node_reg_label_np, node_xeff_label_np
    ) in pbar_test:
        
        
        A_np = A_np.squeeze(0).numpy()
        numericals_np = numericals_np.squeeze(0).numpy()
        node_class_labels_np = node_class_labels_np.squeeze(0).numpy()
        node_reg_label_np = node_reg_label_np.squeeze(0).numpy()
        node_xeff_label_np = node_xeff_label_np.squeeze(0).numpy()
        
        r_truth_np = r_truth_np.squeeze(0)
        r_base_np = r_base_np.squeeze(0)

        if not np.any(A_np): continue
        all_count_test += 1

        
        numericals = torch.from_numpy(numericals_np).to(torch.float32).to(device)
        node_class_labels = torch.from_numpy(node_class_labels_np).long().to(device)
        node_reg_label = torch.from_numpy(node_reg_label_np).float().to(device)
        node_xeff_label = torch.from_numpy(node_xeff_label_np).float().to(device)
        r_truth = r_truth_np.to(torch.float32).to(device)
        r_base = r_base_np.to(torch.float32).to(device)

        numericals = numericals.permute(2, 0, 1)  

        if numericals.shape[1] < args.K or numericals.shape[2] < args.hidden + 1:
            print(f"Warning: Not enough trajectories/timesteps in test network {batch_i}. Skipping.")
            continue

        indices_for_seq = torch.tensor(random.sample(range(numericals.shape[1]), k=args.K)).to(device)
        
        
        numericals_use = numericals.index_select(1, indices_for_seq)[:, :, 1:1 + args.hidden]

        
        node_classification_logits, node_regression_values, node_xeff_values = model(numericals_use)

        
        
        num_nodes_total = node_classification_logits.shape[0]
        
        num_to_sample = max(1, int(num_nodes_total * 0.5))

        
        shuffled_indices = torch.randperm(num_nodes_total, device=device)
        
        sampled_indices = shuffled_indices[:num_to_sample]

        
        sampled_classification_logits = node_classification_logits[sampled_indices]
        sampled_regression_values = node_regression_values[sampled_indices]

        node_predicted_class_for_graph = sampled_classification_logits.argmax(dim=-1)
        if (node_predicted_class_for_graph == 1).all():
            graph_label = 0  
        else:
            temp_preds = nn.ReLU()(sampled_regression_values)
            all_zero_reg = (temp_preds < 1e-1).all()
            if (node_predicted_class_for_graph == 0).all() and all_zero_reg:
                graph_label = 2  
            else:
                graph_label = 1  

        
        class_loss = classification_criterion(node_classification_logits, node_class_labels)
        non_inf_mask = (node_class_labels == 0)

        reg_loss = torch.tensor(0., device=device)
        if non_inf_mask.any():
            reg_loss = threshold_regression_criterion(node_regression_values[non_inf_mask],
                                            node_reg_label[non_inf_mask].unsqueeze(-1))

        if args.mech == 1:
            
            xeff_targets = node_xeff_label.unsqueeze(-1)
            xeff_reg_loss = xeff_regression_criterion(node_xeff_values, xeff_targets)
        else:
            xeff_reg_loss = torch.tensor(0., device=device)
            if non_inf_mask.any():
                xeff_reg_loss = xeff_regression_criterion(node_xeff_values[non_inf_mask],
                                                     node_xeff_label[non_inf_mask].unsqueeze(-1))

        test_class_loss_accum += class_loss.item()
        test_reg_loss_accum += reg_loss.item()
        test_xeff_reg_loss_accum += xeff_reg_loss.item()

        node_predicted_class = node_classification_logits.argmax(dim=-1)  
        all_node_preds_test.extend(node_predicted_class.cpu().numpy())
        all_node_truths_test.extend(node_class_labels.cpu().numpy())

        if non_inf_mask.any():
            preds_list_test.extend(node_regression_values[non_inf_mask].view(-1).cpu().numpy())
            truths_list_test.extend(node_reg_label[non_inf_mask].view(-1).cpu().numpy())

        if args.mech == 1:
            xeff_preds_list_test.extend(node_xeff_values.view(-1).cpu().numpy())
            xeff_truths_list_test.extend(node_xeff_label.view(-1).cpu().numpy())
        else:
            if non_inf_mask.any():
                xeff_preds_list_test.extend(node_xeff_values[non_inf_mask].view(-1).cpu().numpy())
                xeff_truths_list_test.extend(node_xeff_label[non_inf_mask].view(-1).cpu().numpy())

        
        graph_truths_test.append(r_truth.item())
        gbb_preds_test.append(r_base.item())
        pred_labels_my_model_test.append(graph_label)
        if graph_label == r_truth.item(): correct_graph_my_model_count_test += 1
        if r_base.item() == r_truth.item(): correct_graph_gbb_count_test += 1

    
    print(f"Saving the tested model state to: {test_model_save_path}")
    torch.save(model.state_dict(), test_model_save_path)  

    avg_test_class_loss = test_class_loss_accum / len(test_dataloader)
    avg_test_reg_loss = test_reg_loss_accum / len(test_dataloader)
    avg_test_xeff_reg_loss = test_xeff_reg_loss_accum / len(test_dataloader)

    
    node_class_acc_test = metrics.accuracy_score(all_node_truths_test, all_node_preds_test)
    node_f1_test = metrics.f1_score(all_node_truths_test, all_node_preds_test, average='macro', zero_division=0)
    p_per_class_t, r_per_class_t, f_per_class_t, _ = metrics.precision_recall_fscore_support(
        all_node_truths_test, all_node_preds_test, labels=[0, 1], average=None, zero_division=0)

    
    node_rmse_value_test = np.sqrt(
        metrics.mean_squared_error(truths_list_test, preds_list_test)) if truths_list_test else 0.0
    node_mae_value_test = metrics.mean_absolute_error(truths_list_test, preds_list_test) if truths_list_test else 0.0

    node_xeff_rmse_value_test = np.sqrt(
        metrics.mean_squared_error(xeff_truths_list_test, xeff_preds_list_test)) if xeff_truths_list_test else 0.0
    node_xeff_mae_value_test = metrics.mean_absolute_error(xeff_truths_list_test,
                                                           xeff_preds_list_test) if xeff_truths_list_test else 0.0

    
    graph_acc_my_model_test = correct_graph_my_model_count_test / all_count_test if all_count_test > 0 else 0.0
    graph_acc_gbb_test = correct_graph_gbb_count_test / all_count_test if all_count_test > 0 else 0.0
    my_f1_test = metrics.f1_score(graph_truths_test, pred_labels_my_model_test, average='macro', zero_division=0)
    base_gbb_f1_test = metrics.f1_score(graph_truths_test, gbb_preds_test, average='macro', zero_division=0)
    my_mcc_test = metrics.matthews_corrcoef(graph_truths_test, pred_labels_my_model_test)
    base_gbb_mcc_test = metrics.matthews_corrcoef(graph_truths_test, gbb_preds_test)

    
    table = PrettyTable()
    table.field_names = ["Metric", "Value"]
    table.add_row(["Final Epoch Trained", epoch])
    table.add_row(["Final Train Loss (Normed)", f"{final_train_loss_norm:.4f}"])
    table.add_row(["-" * 25, "-" * 15])
    table.add_row(["Avg Test Class Loss", f"{avg_test_class_loss:.4f}"])
    table.add_row(["Avg Test Reg Loss", f"{avg_test_reg_loss:.4f}"])
    table.add_row(["Avg Test Xeff Reg Loss", f"{avg_test_xeff_reg_loss:.4f}"])
    table.add_row(["-" * 25, "-" * 15])
    table.add_row(["Node Class Accuracy", f"{node_class_acc_test:.4f}"])
    table.add_row(["Node F1 (macro)", f"{node_f1_test:.4f}"])
    table.add_row(["Node F1 (NonInf)", f"{f_per_class_t[0]:.4f}"])
    table.add_row(["Node F1 (Inf)", f"{f_per_class_t[1]:.4f}"])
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
    print("\n" + "=" * 20 + " Final Test Results " + "=" * 20)
    print(table)

    
    if getattr(args, 'use_swanlab', False):
        try:
            import swanlab
            
            if swanlab.is_active():
                swanlab.log({
                    'test/avg_class_loss_raw': avg_test_class_loss,
                    'test/avg_reg_loss_raw': avg_test_reg_loss,
                    'test/avg_xeff_reg_loss_raw': avg_test_xeff_reg_loss,
                    'test/node_class_acc': node_class_acc_test,
                    'test/node_f1_macro': node_f1_test,
                    'test/node_f1_noninf': f_per_class_t[0],
                    'test/node_f1_inf': f_per_class_t[1],
                    'test/node_threshold_rmse': node_rmse_value_test,
                    'test/node_threshold_mae': node_mae_value_test,
                    'test/node_xeff_rmse': node_xeff_rmse_value_test,
                    'test/node_xeff_mae': node_xeff_mae_value_test,
                    'test/graph_acc_model': graph_acc_my_model_test,
                    'test/graph_f1_model': my_f1_test,
                    'test/graph_mcc_model': my_mcc_test,
                    'test/graph_acc_gbb': graph_acc_gbb_test,
                    'test/graph_f1_gbb': base_gbb_f1_test,
                    'test/graph_mcc_gbb': base_gbb_mcc_test,
                })
        except ImportError:
            
            pass




@torch.no_grad()
def test_forplot(
        model,
        test_dataset,
        test_dataloader,
        classification_criterion,
        threshold_regression_criterion,
        xeff_regression_criterion,
        args,
        epoch,
        final_train_loss_norm,
        w_class=1.0,
        w_reg=1.0,
        w_xeff_reg=1.0
):
    pass



