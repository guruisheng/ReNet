import numpy as np
from src.functions import SolveOdes

# 检查完毕，没问题。

def find_x_via_omega(omega, M, all_or_eff, toplot, conditions, release, Anw, x0, name_of_model):
    """
    通过平均权重 omega 计算稳态状态 Xss。

    参数：
    - omega: 平均权重
    - M: 动力学模型
    - all_or_eff: 求解的模式（'all' 或 'eff'）
    - toplot: 是否绘图
    - conditions: 条件（IC 或 BC）
    - release: 是否释放固定节点
    - Anw: 未加权的邻接矩阵
    - x0: 初始条件

    返回：
    - Xss: 稳态解
    """

    # A = omega * Anw
    A = omega * Anw

    # Factor_Xeff 计算
    Factor_Xeff = np.sum(A, axis=0) / np.sum(A)

    # 使用 SolveOdes 求解
    Xss = SolveOdes.solve_odes(x0, M, all_or_eff, toplot, conditions, release, A, name_of_model, Anw, Factor_Xeff)

    return Xss
