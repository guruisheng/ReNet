import pickle
import numpy as np

def generate_labels():
    print("Starting generation of target x_eff labels...")

    paths = {
        "As": './As.pkl',
        "rs": './rs.pkl',
        "delta_c": './node_regression_label.pkl', 
        "plot_data": 'simulation_plot_data.pkl'    
    }

    loaded_data = {}
    try:
        for key, path in paths.items():
            with open(path, 'rb') as f:
                loaded_data[key] = pickle.load(f)
        print("All required data files loaded successfully.")
    except FileNotFoundError as e:
        print(f"Error loading file: {e}. Please ensure all files are present.")
        return
    except Exception as e:
        print(f"An error occurred loading pickle files: {e}")
        return

    As = loaded_data['As']
    rs = loaded_data['rs']
    delta_c_all = loaded_data['delta_c'] 
    plot_data = loaded_data['plot_data'] 

    pd_markers = plot_data.get('plot2_markers', [])
    pd_x_effs  = plot_data.get('plot2_x_effs', [])
    

    num_networks = len(As)
    if not (len(rs) == num_networks and len(delta_c_all) == num_networks):
        print("Error: Length mismatch between As, rs, and delta_c lists. Cannot proceed.")
        return

    target_xeff_labels = []
    plot_data_cursor = 0 

    print(f"Processing {num_networks} networks...")

    for i in range(num_networks):
        As[i] = np.array(As[i])
        
        num_nodes = As[i].shape[0]
        current_network_label = np.zeros(num_nodes, dtype=np.float32)
        current_rs_value = rs[i]
        current_delta_c_list = delta_c_all[i]

        if not isinstance(current_delta_c_list, np.ndarray) or current_delta_c_list.shape[0] != num_nodes:
            print(f"Warning: Invalid delta_c data for Network {i+1}. Assigning default label (zeros).")
            target_xeff_labels.append(current_network_label)
            continue

        if current_rs_value == 0:
            current_network_label[:] = 0.0
            
        elif current_rs_value == 2:
            current_network_label[:] = 1.0
            
        elif current_rs_value == 1:
            
            for k in range(num_nodes): 
                dc_val = current_delta_c_list[k]
                node_label_value = 0.0 

                generated_inf_entry = False
                generated_finite_pair_entry = False

                if not np.isnan(dc_val):
                    if np.isinf(dc_val):
                        generated_inf_entry = True
                    elif dc_val > 0.01: 
                        generated_finite_pair_entry = True

                if np.isinf(dc_val) or np.isnan(dc_val):
                    node_label_value = 0.0 
                    
                    if generated_inf_entry: 
                        if plot_data_cursor < len(pd_markers) and \
                           pd_markers[plot_data_cursor] == 'x':

                            plot_data_cursor += 1
                        else:
                            raise NotImplementedError(
                                "数据不匹配!! The 'x' point for this (i,k) inf simulation was not found (e.g. sim failed, or data mismatch")
                        

                elif dc_val <= 0.01:
                    node_label_value = 0.0
                    raise NotImplementedError(
                        "存在delta_c_i值小于0.01的点")

                else: 
                    
                    if generated_finite_pair_entry:
                        if plot_data_cursor + 1 < len(pd_markers) and \
                           pd_markers[plot_data_cursor] == '*' and \
                           pd_markers[plot_data_cursor+1] == 'o':
                            node_label_value = pd_x_effs[plot_data_cursor]
                            
                            plot_data_cursor += 2
                        else:
                            raise NotImplementedError(
                                "仿真出错!！")

                current_network_label[k] = node_label_value
        else:
            print(f"Warning: Unknown rs value '{current_rs_value}' for Network {i+1}. Assigning default label (zeros).")

        target_xeff_labels.append(current_network_label)

    if plot_data_cursor != len(pd_markers):
        print(f"Warning: Plot data cursor ({plot_data_cursor}) does not match total plot data points for rs=1 ({len(pd_markers)}).")
        print("This might indicate a mismatch in logic between data generation and label generation.")

    output_label_file = 'target_xeff_labels_v2.pkl'
    try:
        with open(output_label_file, 'wb') as f:
            pickle.dump(target_xeff_labels, f)
        print(f"Target x_eff labels saved successfully to {output_label_file}")
    except Exception as e:
        print(f"Error saving target x_eff labels: {e}")

if __name__ == "__main__":
    generate_labels()


