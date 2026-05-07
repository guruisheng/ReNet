import numpy as np
# 假设你的 utils.py 文件在同一目录下或 Python 路径中
from utils import (solve_ivp, neuronal_dynamics_equations, neuronal_dynamics_equations_of_reviving, x_eff_i,
                   gene_regulatory_dynamics_equations, gene_regulatory_dynamics_equations_of_reviving,
                   mutual_dynamics_equations, mutual_dynamics_equations_of_reviving)

# ---------------------------------------------------------------------------
# ASSUMPTION:
# The following functions are defined elsewhere and imported here:
#
# - mutual_dynamics_equations(t, x, A, b, k, c, d, e, h)
# - gene_regulatory_dynamics_equations(t, x, A, B, f, h)
# - neuronal_dynamics_equations(t, x, A, mu, d)
#
# - mutual_dynamics_equations_of_reviving(t, x, A, b, k, c, d, e, h, node_index, delta_mid)
# - gene_regulatory_dynamics_equations_of_reviving(t, x, A, B, f, h, node_index, delta_mid)
# - neuronal_dynamics_equations_of_reviving(t, x, A, mu, d, node_index, delta_mid)
#
# - x_eff_i(A, X)
# ---------------------------------------------------------------------------


def solve_ode(mech_id, x0, A, *dyn_params, T=200.):
    """
    给定初值x0，网络 A，动力学参数。根据 mech_id 求解ode。

    Parameters:
    - mech_id (int): 1 (Mutualistic), 2 (Gene Regulatory), 3 (Neuronal)
    - x0 (np.array): Initial state vector
    - A (np.array): Adjacency matrix
    - *dyn_params (tuple): Dynamic parameters. Order matters!
        - if mech_id == 1: (b, k, c, d, e, h)
        - if mech_id == 2: (B, f, h)
        - if mech_id == 3: (mu, d)
    - T (float): Total simulation time
    """
    n = A.shape[0]
    if len(x0) != n:
        raise ValueError(f"Initial condition x0 length {len(x0)} does not match A dimension {n}")

    # 1) ode求解
    try:
        if mech_id == 1:
            # (b, k, c, d, e, h)
            if len(dyn_params) != 6:
                raise ValueError(f"Mech 1 requires 6 dyn_params, got {len(dyn_params)}")
            ode_func = mutual_dynamics_equations
            ode_args = (A, *dyn_params)  # (A, b, k, c, d, e, h)

        elif mech_id == 2:
            # (B, f, h)
            if len(dyn_params) != 3:
                raise ValueError(f"Mech 2 requires 3 dyn_params, got {len(dyn_params)}")
            ode_func = gene_regulatory_dynamics_equations
            ode_args = (A, *dyn_params)  # (A, B, f, h)

        elif mech_id == 3:
            # (mu, d)
            if len(dyn_params) != 2:
                raise ValueError(f"Mech 3 requires 2 dyn_params, got {len(dyn_params)}")
            ode_func = neuronal_dynamics_equations
            ode_args = (A, *dyn_params)  # (A, mu, d)

        else:
            raise ValueError(f"Invalid mech_id: {mech_id}")

        sol_unforced = solve_ivp(
            fun=ode_func,
            t_span=(0, T),
            y0=x0,
            args=ode_args,
            method='RK45',
            rtol=1e-2,
            atol=1e-3
        )
        X_final = sol_unforced.y[:, -1]  # 最后一个时间步的向量（终值解）

    except Exception as e:
        print(f"  Error in solve_ode (mech {mech_id}): {e}")
        X_final = np.zeros_like(x0)

    # 2) 计算 x_eff
    # Assuming x_eff_i is defined elsewhere
    x_eff_val = x_eff_i(A, X_final)

    return x_eff_val, X_final


def test_reignite_success(mech_id, A, node_index, delta_mid, *dyn_params, T_force=200., T_release=200.):
    """
    给定网络 A、节点 node_index、对应的 delta_mid（重燃强度），
    根据 mech_id 模拟重燃过程并返回最终状态。

    Parameters:
    - mech_id (int): 1 (Mutualistic), 2 (Gene Regulatory), 3 (Neuronal)
    - A (np.array): Adjacency matrix
    - node_index (int): Index of the node to intervene on
    - delta_mid (float): Intervention strength
    - *dyn_params (tuple): Dynamic parameters. Order matters!
        - if mech_id == 1: (b, k, c, d, e, h)
        - if mech_id == 2: (B, f, h)
        - if mech_id == 3: (mu, d)
    - T_force (float): Duration of the forced intervention
    - T_release (float): Duration of simulation after releasing the force
    """
    n = A.shape[0]

    # 1) 初始化状态
    x0_forced = np.zeros(n, dtype=np.float32)
    x0_forced[node_index] = np.clip(delta_mid, 0, 1000)

    # 2) 第一次求解(有forcing)
    try:
        if mech_id == 1:
            # (b, k, c, d, e, h)
            if len(dyn_params) != 6:
                raise ValueError(f"Mech 1 requires 6 dyn_params, got {len(dyn_params)}")
            forced_func = mutual_dynamics_equations_of_reviving
            forced_args = (A, *dyn_params, node_index, delta_mid)
            unforced_func = mutual_dynamics_equations
            unforced_args = (A, *dyn_params)

        elif mech_id == 2:
            # (B, f, h)
            if len(dyn_params) != 3:
                raise ValueError(f"Mech 2 requires 3 dyn_params, got {len(dyn_params)}")
            forced_func = gene_regulatory_dynamics_equations_of_reviving
            forced_args = (A, *dyn_params, node_index, delta_mid)
            unforced_func = gene_regulatory_dynamics_equations
            unforced_args = (A, *dyn_params)

        elif mech_id == 3:
            # (mu, d)
            if len(dyn_params) != 2:
                raise ValueError(f"Mech 3 requires 2 dyn_params, got {len(dyn_params)}")
            forced_func = neuronal_dynamics_equations_of_reviving
            forced_args = (A, *dyn_params, node_index, delta_mid)
            unforced_func = neuronal_dynamics_equations
            unforced_args = (A, *dyn_params)

        else:
            raise ValueError(f"Invalid mech_id: {mech_id}")

        sol_forced = solve_ivp(
            fun=forced_func,
            t_span=(0, T_force),
            y0=x0_forced,
            args=forced_args,
            method='RK45',
            rtol=1e-2,
            atol=1e-3
        )
        X_forced = sol_forced.y[:, -1]

    except Exception as e:
        print(f"  Error during forced simulation (mech {mech_id}): {e}")
        X_forced = np.zeros_like(x0_forced)

    # 3) 第二次求解(无forcing)，从 X_forced 出发
    try:
        # unforced_func and unforced_args were set in the block above
        sol_unforced = solve_ivp(
            fun=unforced_func,
            t_span=(0, T_release),
            y0=X_forced,
            args=unforced_args,
            method='RK45',
            rtol=1e-2,
            atol=1e-3
        )
        X_unforced = sol_unforced.y[:, -1]

    except Exception as e:
        print(f"  Error during unforced simulation (mech {mech_id}): {e}")
        X_unforced = np.zeros_like(x0_forced)

    # 4) 计算 x_eff
    # Assuming x_eff_i is defined elsewhere
    x_eff_val = x_eff_i(A, X_unforced)

    return x_eff_val, X_unforced