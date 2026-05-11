import numpy as np

# 检查完毕，没问题。
# 除了name_of_model == 'Neural'里的参数mu没有。到时候可以在本文件最前面写上：
# mu = ...
# 然后函数里最开始写上： global mu
# 参见谷歌搜索“python中global的用法”

def kind_of_dynamics(name_of_model):
    """
    Return the appropriate dynamic model based on the provided name_of_model.
    """

    # global mu

    if name_of_model == 'MAK':
        # Biochemical
        M0 = lambda xi: 1 - xi
        M1 = lambda xi: -xi
        M2 = lambda xj: xj
        M = [M0, M1, M2]

    elif name_of_model == 'PD':
        # Birth-Death Processes
        M0 = lambda xi: -xi ** 2
        M1 = lambda xi: 1
        M2 = lambda xj: xj ** 3
        M = [M0, M1, M2]

    elif name_of_model == 'MM':
        # Gene Regulatory
        a = 1
        b = 2
        M0 = lambda xi: -xi ** a
        M1 = lambda xi: 1
        M2 = lambda xj: xj ** b / (1 + xj ** b)
        Ginv = lambda x: (x / (1 - np.minimum(x, 1))) ** (1 / b)
        Rinv = lambda x: x ** (1 / a)
        M = [M0, M1, M2, Ginv, Rinv]

    elif name_of_model == 'SIS':
        # Epidemics
        beta = 1
        M0 = lambda xi: -beta * xi
        M1 = lambda xi: 1 - xi
        M2 = lambda xj: xj
        M = [M0, M1, M2]

    elif name_of_model == 'Eco':
        # Ecology
        C = 3
        K = 10
        M0 = lambda xi: F + B * xi * (1 - xi / C) * (xi - K)
        M1 = lambda xi: xi
        M2 = lambda xj: xj
        Ginv = lambda x: x
        M = [M0, M1, M2, Ginv]

    elif name_of_model == 'Simple':
        # Simple invented example
        M0 = lambda xi: -xi ** 3
        M1 = lambda xi: 1
        M2 = lambda xj: xj
        Ginv = lambda x: x
        M = [M0, M1, M2, Ginv]

    elif name_of_model == 'Glauber':
        M0 = lambda xi: -xi
        M1 = lambda xi: 1
        M2 = lambda xj: np.tanh(xj)
        Ginv = lambda x: np.arctanh(x)
        M = [M0, M1, M2, Ginv]

    elif name_of_model == 'Ising-Sch':
        a = 1
        b = 5
        M0 = lambda xi: xi * (xi + a) * (b - xi)
        M1 = lambda xi: 1
        M2 = lambda xij: xij
        M = [M0, M1, M2]

    elif name_of_model == 'Neural':
        delta = 1
        M0 = lambda xi: -xi
        M1 = lambda xi: 1
        M2 = lambda xj: 1 / (1 + np.exp(-delta * xj + mu))
        Ginv = lambda x: np.arctanh(2 * x - 1) + 0.5
        M = [M0, M1, M2, Ginv]

    elif name_of_model == 'Theta':
        M0 = lambda xi: -xi
        M1 = lambda xi: 1
        M2 = lambda xj: np.where(xj > 1, 1, 0)
        M = [M0, M1, M2]

    else:
        raise ValueError('Unknown model')

    return M
