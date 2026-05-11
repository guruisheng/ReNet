import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from .pics_of_activity import pics_of_activity
from .movie_of_activity import movie_of_activity

# 检查完毕，没问题。除了movie_of_activity、pics_of_activity没检查


def equations_IC(t, x, A, M0, M1, M2, x_free):
    return M0(x) + M1(x) * (A @ M2(x))  # @:只做矩阵乘法运算


def equations_BC(t, x, A, M0, M1, M2, x_free, name_of_model):
    if name_of_model == 'Glauber':
        return (M0(x) + M1(x) * (M2(A @ x))) * x_free
    elif name_of_model == 'Ising-Sch':
        return (M0(x) + A @ M2(x) - x * np.sum(A, axis=1)) * x_free
    else:
        return (M0(x) + M1(x) * (A @ M2(x))) * x_free


def solve_odes(x0, M, all_or_eff, toplot, conditions, release, A, name_of_model, Anw, Factor_Xeff):
    M0, M1, M2 = M[0], M[1], M[2]

    if conditions['type'] == 'IC':
        x_free = ~np.array(x0, dtype=bool)
        x0[x_free] = conditions['free_value']
        equations = lambda t, x: equations_IC(t, x, A, M0, M1, M2, x_free)
    elif conditions['type'] == 'BC':
        x_free = ~np.array(x0, dtype=bool)
        x0[x_free] = conditions['free_value']
        equations = lambda t, x: equations_BC(t, x, A, M0, M1, M2, x_free, name_of_model)  # 使用 lambda 创建匿名函数：通过 lambda 绑定了额外的参数A, M0, M1, M2, x_free, name_of_model，因此每次调用 equations 只需要传递 t 和 x，使得调用更简洁。

    Tmax = 500
    T = 0
    dT = 5
    delta = 1  # in order to run first iteration
    t = []
    x = None  # 初始化 x 为 None

    # 初始化时间步
    while T < Tmax and delta > 1e-3:
        # 定义时间间隔
        t_span = [T, T + dT]
        t_eval = np.linspace(T, T + dT, 100)

        # 求解 ODE
        sol = solve_ivp(equations, t_span, x0, t_eval=t_eval, method='RK45')

        # Update time and state variables
        t = np.concatenate((t, sol.t))
        # 检查 x 是否为空，并处理
        if x is None:
            x = sol.y.T  # 第一次直接赋值
        else:
            x = np.concatenate((x, sol.y.T))  # 后续使用concatenate进行拼接

        # 计算 delta 以检查收敛
        delta = np.max(np.abs(np.mean(x[-5:], axis=0) - np.mean(x[-10:-5], axis=0)) / (t[-2] - t[-7]))

        # 更新 T 和 x0
        T += dT
        x0 = x[-1]

    # 结束时 t 和 x 中包含解

    Tmax = Tmax + T - dT
    if conditions['type'] == 'BC' and release:
        def equations(t, x):
            return M0(x) + M1(x) * (A @ M2(x))

        delta = 1  # in order to run first iteration
        while T <= Tmax and delta > 1e-2:
            # Solve ODE
            sol = solve_ivp(equations, [T, T + dT], x0, method='RK45', rtol=1e-5, atol=1e-8)

            # Update time and state variables
            t = np.concatenate((t, sol.t))
            x = np.concatenate((x, sol.y.T))

            # Compute delta
            mean_last_5 = np.mean(x[-5:], axis=0)
            mean_prev_5 = np.mean(x[-10:-5], axis=0)
            time_diff = t[-2] - t[-7]
            delta = np.max(np.abs((mean_last_5 - mean_prev_5) / time_diff))

            # Update T and x0
            T += dT
            x0 = x[-1]

    # Output based on all_or_eff
    if all_or_eff == 'all':
        Xss = x0
    elif all_or_eff == 'eff':
        Xss = np.dot(Factor_Xeff, x0)
    elif all_or_eff == 'eff_F':
        Factor_Xeff_F = np.sum(A[np.ix_(x_free, x_free)], axis=0) / np.sum(A[np.ix_(x_free, x_free)])
        Xss = np.dot(Factor_Xeff_F, x0[x_free])
    elif all_or_eff == 'average':
        Xss = np.mean(x0)
    else:
        raise ValueError("Invalid all_or_eff value")

    if toplot == 'all' or toplot == 'time':
        # 创建新图
        plt.figure()

        # 第一个子图
        plt.subplot(2, 1, 1)
        plt.plot(t, x)
        plt.xlabel('t')
        plt.ylabel('x')

        # 第二个子图
        plt.subplot(2, 1, 2)
        plt.plot(t, np.dot(x, Factor_Xeff.T))  # Factor_Xeff.T 矩阵转置
        plt.xlabel('t')
        plt.ylabel('x_eff')

        # 计算 w, k, kappa 和 beta
        w = np.sum(A) / np.count_nonzero(A)  # A 中非零元素的和除以非零元素数量
        k = np.sum(Anw, axis=0)
        kappa = np.mean(k ** 2) / np.mean(k)
        beta = w * kappa

        # 设置标题
        plt.title(f'w={w}, κ={kappa}, β={beta}')

        # 显示图像
        plt.tight_layout()
        plt.show(block=True)

    # 如果选择生成动画
    if toplot == 'all' or toplot == 'movie':
        movie_of_activity(t, x, ~x_free, Anw)  # 确保 movie_of_activity 函数在 Python 中实现

    # 如果选择生成图片
    if toplot == 'all' or toplot == 'pics':
        pics_of_activity(t, x, ~x_free, Anw)  # 确保 pics_of_activity 函数在 Python 中实现

    return Xss
