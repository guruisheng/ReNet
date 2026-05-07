import pickle
import numpy as np


delta_c_path = './node_regression_label.pkl'

classification_path = './node_classification_label.pkl'

with open(delta_c_path, 'rb') as f:
    delta_c_list = pickle.load(f)


classification_list = []
for arr in delta_c_list:
    class_arr = np.zeros_like(arr, dtype=int)
    class_arr[np.isinf(arr)] = 1
    classification_list.append(class_arr)


with open(classification_path, 'wb') as f_out:
    pickle.dump(classification_list, f_out)

