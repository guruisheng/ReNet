from os import remove
import numpy as np
import pandas as pd
import torchdiffeq as ode
import torch
import torch.nn as nn
import scipy.io as scio
import networkx as nx
import random
from scipy.integrate import solve_ivp
from src.functions.SolveOdes import *
from src.functions.Initial_or_fixed_Conditions import *
from src.functions.KindOfDynamics import kind_of_dynamics

def list_to_array (x):
    dff = pd.concat([pd.DataFrame({'{}'.format(index):labels}) for index,labels in enumerate(x)],axis=1)
    return dff.fillna(0).values.T.astype(int)

def bfs(A, c):
    '''
    A: ndarray adjacent matrix
    c: node

    return vis set 
    '''
    vis = set([c])
    new = set([c])
    while True:
        if len(new) == 0:
            break
        else:
            tem = set()
            new = list(new)
            for i in range(len(new)):
                tem0 = set(np.where(A[new[i], :] != 0)[0].tolist())
                tem = tem.union(tem0)
            new = tem - vis
            vis = vis.union(vis, tem)
    return vis

def find_gaint_component(A):
    '''
    A: ndarray adjacent matrix

    return ndarray cluster 
    '''
    n = len(A)
    all = np.arange(n)
    unvis = all.copy()
    num = 0
    cluster = []
    while len(unvis) != 0:
        num = num + 1
        c = unvis[0]
        vis = list(bfs(A, c))
        cluster.append([len(vis)] + vis)
        vis = set(vis)
        unvis = np.array(list(set(unvis) - set(vis)))
    cluster = list_to_array(cluster)
    mm, nn = cluster.shape
    if mm == 1:
        cluster = list(cluster[0][1:])
    else:
        for i in range(mm):
            if cluster[i, nn-1] != 0:
                row = i
                break
        cluster = cluster[row, 1:]
    return cluster

def iteration_real_M(odefunc, A, vt, x0):
    '''
    :param A: ndarray
    '''
    n = len(A)
    out = ode.odeint(odefunc, x0, vt)
    return out

class MutualDynamics(nn.Module):
    
    def __init__(self, A, b=0.1, k=5., c=1., d=5., e=0.9, h=0.1):
        super(MutualDynamics, self).__init__()
        self.A = A   
        self.b = b
        self.k = k
        self.c = c
        self.d = d
        self.e = e
        self.h = h

    def forward(self, t, x):
        """
        :param t:  time tick
        :param x:  initial value:  is 2d row vector feature, n * dim
        :return: dxi(t)/dt = bi + xi(1-xi/ki)(xi/ci-1) + \sum_{j=1}^{N}Aij *xi *xj/(di +ei*xi + hi*xj)
        If t is not used, then it is autonomous system, only the time difference matters in numerical computing
        """
        n, d = x.shape
        f = self.b + x * (1 - x/self.k) * (x/self.c - 1)
        if d == 1:
            
            if hasattr(self.A, 'is_sparse') and self.A.is_sparse:
                outer = torch.sparse.mm(self.A,
                                        torch.mm(x, x.t()) / (self.d + (self.e * x).repeat(1, n) + (self.h * x.t()).repeat(n, 1)))
            else:
                outer = torch.mm(self.A,
                                    torch.mm(x, x.t()) / (
                                                self.d + (self.e * x).repeat(1, n) + (self.h * x.t()).repeat(n, 1)))
            f += torch.diag(outer).view(-1, 1)
        else:
            
            if hasattr(self.A, 'is_sparse') and self.A.is_sparse:
                vindex = self.A._indices().t()
                for k in range(self.A._values().__len__()):
                    i = vindex[k, 0]
                    j = vindex[k, 1]
                    aij = self.A._values()[k]
                    f[i] += aij * (x[i] * x[j]) / (self.d + self.e * x[i] + self.h * x[j])
            else:
                vindex = self.A.nonzero()
                for index in vindex:
                    i = index[0]
                    j = index[1]
                    f[i] += self.A[i, j]*(x[i] * x[j]) / (self.d + self.e * x[i] + self.h * x[j])
        return f

class NeuronalDynamics(nn.Module):
    def __init__(self, A, u=3.5, d=2):
        super(NeuronalDynamics, self).__init__()
        self.A = A
        self.u = u
        self.d = d
    
    def forward(self, t, x):
        if hasattr(self.A, 'is_sparse') and self.A.is_sparse:
            f = -x + torch.sparse.mm(self.A, 1 / (1 + torch.exp(self.u - self.d*x)))
        else:
            f = -x + torch.mm(self.A, 1/(1 + torch.exp(self.u - self.d*x)))
        return f
        

class GeneDynamics(nn.Module):
    def __init__(self,  A,  b, f=1, h=2):
        super(GeneDynamics, self).__init__()
        self.A = A   
        self.b = b
        self.f = f
        self.h = h

    def forward(self, t, x):
        """
        :param t:  time tick
        :param x:  initial value:  is 2d row vector feature, n * dim
        :return: dxi(t)/dt = -b*xi^f + \sum_{j=1}^{N}Aij xj^h / (1 + xj^h)
        If t is not used, then it is autonomous system, only the time difference matters in numerical computing
        """
        if hasattr(self.A, 'is_sparse') and self.A.is_sparse:
            f = -self.b * (x ** self.f) + torch.sparse.mm(self.A, x**self.h / (x**self.h + 1))
        else:
            f = -self.b * (x ** self.f) + torch.mm(self.A, x ** self.h / (x ** self.h + 1))
        return f


class SISDynamics(nn.Module):
    def __init__(self, A, d=6):
        super(SISDynamics, self).__init__()
        self.A = A
        self.d = d
        
        
    def forward(self, t, x):
        
        f = -self.d * x
        if hasattr(self.A, 'is_sparse') and self.A.is_sparse:
            
            
            f += torch.mul(1-x, torch.sparse.mm(self.A, x))
        else:
            f += torch.mul(1-x, torch.mm(self.A, x))
            
            
        
        return f


def weight_change_2(rate, A):
    
    A = A.numpy()

    
    G = nx.from_numpy_array(A, create_using=nx.DiGraph())

    
    components = nx.strongly_connected_components(G)

    
    lii = [c for c in components]

    
    cluster = []
    for sample in lii:
        if len(sample) > 1:
            for com in sample:
                cluster.append(com)

    
    A = A[cluster][:, cluster]

    
    n = len(A)

    
    A = A * 2

    
    if rate > 1:
        raise NotImplementedError("rate 不能 > 1！！！权重是要减小的")  

    
    A = torch.from_numpy(A).to(torch.float32)

    
    A0 = torch.rand(n, n)

    
    A0 = A0 * A

    
    A0 = A0 * (torch.sum(torch.sum(A)) / torch.sum(torch.sum(A0)))

    
    A = rate * A0

    
    return A



def weight_change(rate, A):
    
    A = A.numpy()

    
    G = nx.from_numpy_array(A)

    
    cluster = max(nx.connected_components(G), key=len)

    
    cluster = list(cluster)

    
    A = A[cluster][:, cluster]

    
    n = len(A)

    
    A = A * 2

    
    if rate > 1:
        raise NotImplementedError("rate 不能 > 1！！！权重是要减小的")  

    
    A = torch.from_numpy(A).to(torch.float32)

    
    '''torch.rand(n, n) 是 PyTorch 中的一个函数，用于生成一个大小为 n×n 的张量，元素是从均匀分布 
    U[0,1) 中随机抽取的（包括 0 但 不包括 1）。也就是说，返回的张量的每个元素都是一个介于 0 和 1 之间的随机数。'''
    
    A0 = torch.rand(n, n)

    
    A0 = A0 * A

    
    A0 = A0 * (torch.sum(torch.sum(A)) / torch.sum(torch.sum(A0)))

    
    
    
    A = rate * A0

    
    return A



def node_removal(remove_num, A):
    n = len(A)  
    check = False
    while not check:
        
        if remove_num >= n-1:
            
            raise NotImplementedError("若remove_num=n-1，则会陷入死循环；若remove_num=n，则会陷入死循环；若remove_num>n，则不可能")
        reserve = random.sample(list(range(n)), n-remove_num)
        A1 = A[reserve][:, reserve].clone()  
        
        
        
        A1 = A1.numpy()


        
        
        
        
        G = nx.from_numpy_array(A1)

        cluster = max(nx.connected_components(G), key=len)  
        cluster = list(cluster)  
        

        A1 = A1[cluster][:, cluster]  
        
        
        check = np.any(np.array(A1)) and (len(A1) > 1)  
    A = torch.from_numpy(A1).to(torch.float32)
    return A


def node_removal_2(remove_num, A):
    
    A = A.numpy()

    
    G = nx.from_numpy_array(A, create_using=nx.DiGraph())

    
    
    components = nx.strongly_connected_components(G)

    
    lii = [c for c in components]
    cluster = []

    
    
    for sample in lii:
        if len(sample) > 1:
            for com in sample:
                cluster.append(com)

    
    A = A[cluster][:, cluster]

    
    n = len(A)

    
    
    if remove_num >= n - 1:
        raise NotImplementedError(
            "若remove_num=n-1，则会陷入死循环；若remove_num=n，则会陷入死循环；若remove_num>n，则不可能")

    
    reserve = random.sample(list(range(n)), k = (n - remove_num))
    A = A[reserve][:, reserve]

    
    A = torch.from_numpy(A).to(torch.float32)
    return A


def link_remove_highk(remove_num, A):
    A = A.numpy()  

    check = False  

    
    G = nx.from_numpy_array(A, create_using=nx.Graph())

    
    total_edges = G.number_of_edges()

    
    if remove_num >= total_edges - 1:
        
        raise NotImplementedError("若remove_num=n-1，其实不会陷入死循环，但是边太少了（刚刚好达到不陷入死循环的下限，即1条边），不好；若remove_num=n，则会陷入死循环；若remove_num>n，则不可能")

    while not check:  
        
        edges = list(G.edges)

        
        chosen_edges = random.sample(edges, k=remove_num)
        for chosen_edge in chosen_edges:
            G.remove_edge(chosen_edge[0], chosen_edge[1])

        
        cluster = max(nx.connected_components(G), key=len)  
        cluster = list(cluster)  

        
        A1 = nx.to_numpy_array(G)
        A1 = A1[cluster][:, cluster]  

        
        check = np.any(np.array(A1)) and (len(A1) > 1)

    
    A = torch.from_numpy(A1).to(torch.float32)
    return A



def link_remove_highk_2(remove_num, A):
    
    A = A.numpy()

    
    G = nx.from_numpy_array(A, create_using=nx.DiGraph())

    
    total_edges = G.number_of_edges()

    
    if remove_num >= total_edges - 1:
        raise NotImplementedError("若remove_num=n-1，其实不会陷入死循环，但是边太少了（刚刚好达到不陷入死循环的下限，即1条边），不好；若remove_num=n，则会陷入死循环；若remove_num>n，则不可能")

    
    components = nx.strongly_connected_components(G)

    
    lii = [c for c in components]

    
    
    cluster = []
    for sample in lii:
        if len(sample) > 1:  
            for com in sample:
                cluster.append(com)

    
    
    
    A = A[cluster][:, cluster]

    
    check = False
    while not check:
        
        G = nx.from_numpy_array(A, create_using=nx.DiGraph())

        
        edges = list(G.edges)

        
        chosen_edges = random.sample(edges, k=remove_num)
        for chosen_edge in chosen_edges:
            
            G.remove_edge(chosen_edge[0], chosen_edge[1])

        
        components = nx.strongly_connected_components(G)
        lii = [c for c in components]
        cluster = []
        for sample in lii:
            if len(sample) > 1:  
                for com in sample:
                    cluster.append(com)

        
        A1 = nx.to_numpy_array(G)
        A1 = A1[cluster][:, cluster]

        
        
        check = np.any(np.array(A1)) and (len(A1) > 1)  

    
    A = torch.from_numpy(A1).to(torch.float32)
    return A



def loadmat(file_path, mat_name):
    try:
        data = scio.loadmat(file_path)
        return data[mat_name]
    except KeyError:
        raise KeyError(f"Variable '{mat_name}' not found in {file_path}")
    except FileNotFoundError:
        raise FileNotFoundError(f"File '{file_path}' not found")



def link_removal(remove_num, type_net, M):
    m, n = M.shape
    if type_net == 1 and remove_num >= m:
        raise NotImplementedError
    if type_net == 2 and remove_num >= n:
        raise NotImplementedError
    num_remove = remove_num
    A = remove_one_effect_the_other(M, type_net, num_remove)
    return A



def remove_one_effect_the_other(M, type_net, num_remove):
    '''
    Input:
    M：原始矩阵

    type_net: This determines whether you remove rows or columns from M.
    If type_net == 1: Remove rows (nodes/rows) from M.
    Otherwise, remove columns (nodes/columns) from M.

    num_remove: The number of rows (if type_net == 1) or columns (otherwise) to remove from M.
    '''
    m, n = M.shape

    
    if type_net == 1:  
        reserve = random.sample(list(range(m)), m-num_remove)  
        M = M[reserve]
        m,n = M.shape
        A = np.zeros((n,n))
        kn = np.sum(M, axis=1)  
        for i in range(m):
            for j in range(n-1):
                for k in range(j+1, n):
                    if M[i,j] != 0 and M[i, k] != 0:  
                        
                        
                        
                        A[j,k] = A[j,k] + M[i, k]/kn[i] + M[i, j]/kn[i]
                        A[k,j] = A[k,j] + M[i, j]/kn[i] + M[i, k]/kn[i]
    else:  
        reserve = random.sample(list(range(n)), n-num_remove)
        M = M[:, reserve]
        m,n = M.shape
        A = np.zeros((m,m))
        km = np.sum(M, axis=0)  
        for i in range(n):
            for j in range(m-1):
                for k in range(j+1, m):
                    if M[j, i] != 0 and M[k, i] != 0:
                        A[j,k] = A[j,k]+M[k,i]/km[i] + M[j, i]/km[i]
                        A[k,j] = A[k,j]+M[j,i]/km[i] + M[k, i]/km[i]

    
    
    G = nx.from_numpy_array(A)  
    cluster = max(nx.connected_components(G), key=len)
    cluster = list(cluster)
    A = A[cluster][:, cluster]
    return A


def microbial_dynamics_equations_of_reviving(t, x, A, f, b, c, k, node_index, delta_mid):
    """
    参数：
    - t: 时间变量（未使用，因为是自治系统）
    - x: 当前状态向量（numpy.ndarray，形状为 [n,]。即n行1列）
    - f, b, c, k: 动力学参数
    - node_index: 需要保持为常数的节点索引（0-based）
    - delta_mid: 指定节点的常数值

    返回：
    - dxdt: 状态向量的导数（numpy.ndarray，形状为 [n,]）
    """
    dxdt = np.zeros_like(x)

    
    dxdt[node_index] = 0.0

    n = len(x)

    
    for j in range(n):
        if j == node_index:
            continue  

        
        fj = f + b * x[j] * (1 - x[j]/c) * (x[j] - k)

        
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] * x[j] * x[i]

        
        dxdt[j] = fj + interaction

    return dxdt


def microbial_dynamics_equations(t, x, A, f, b, c, k):
    
    dxdt = np.zeros_like(x)
    n = len(x)
    for j in range(n):
        fj = f + b * x[j] * (1 - x[j]/c) * (x[j] - k)
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] * x[j]*x[i]
        dxdt[j] = fj + interaction
    return dxdt



def mutual_dynamics_equations_of_reviving(t, x, A, b, k, c, d, e, h, node_index, delta_mid):
    """
    定义用于重燃的MutualDynamics 动力学方程，其中指定节点node_index的导数保持为0（其值保持为常数 delta_mid）。

    参数：
    - t: 时间变量（未使用，因为是自治系统）
    - x: 当前状态向量（numpy.ndarray，形状为 [n,]。即n行1列）
    - b, k, c, d, e, h: 动力学参数
    - node_index: 需要保持为常数的节点索引（0-based）
    - delta_mid: 指定节点的常数值

    返回：
    - dxdt: 状态向量的导数（numpy.ndarray，形状为 [n,]）
    """
    dxdt = np.zeros_like(x)

    
    dxdt[node_index] = 0.0

    n = len(x)

    
    for j in range(n):
        if j == node_index:
            continue  

        
        f = b + x[j] * (1 - x[j] / k) * (x[j] / c - 1)

        
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] * x[j] * x[i] / (d + e * x[j] + h * x[i])

        
        dxdt[j] = f + interaction

    return dxdt


def mutual_dynamics_equations(t, x, A, b, k, c, d, e, h):
    
    dxdt = np.zeros_like(x)
    n = len(x)
    for j in range(n):
        fj = b + x[j] * (1 - x[j]/k) * (x[j]/c - 1)
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] * x[j]*x[i] / (d + e * x[j] + h * x[i])
        dxdt[j] = fj + interaction
    return dxdt


def gene_regulatory_dynamics_equations_of_reviving(t, x, A, b, f, h, node_index, delta_mid):
    """
    定义用于重燃的Gene regulatory dynamics 动力学方程，其中指定节点node_index的导数保持为0（其值保持为常数 delta_mid）。
    ...
    """
    dxdt = np.zeros_like(x)

    
    dxdt[node_index] = 0.0

    n = len(x)

    

    
    for j in range(n):
        if j == node_index:
            continue  

        
        
        fj = - b * x[j] ** f

        
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] * x[i] ** h / (1 + x[i] ** h)

        
        
        dxdt[j] = fj + interaction

    

    return dxdt

def gene_regulatory_dynamics_equations(t, x, A, b, f, h):
    
    dxdt = np.zeros_like(x)
    n = len(x)
    for j in range(n):
        fj = - b * x[j] ** f
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] * x[i] ** h / (1 + x[i] ** h)
        dxdt[j] = fj + interaction
    return dxdt


def neuronal_dynamics_equations_of_reviving(t, x, A, mu, d, node_index, delta_mid):
    """
    定义用于重燃的 Neuronal dynamics 动力学方程，其中指定节点node_index的导数保持为0（其值保持为常数 delta_mid）。

    参数：
    - t: 时间变量（未使用，因为是自治系统）
    - x: 当前状态向量（numpy.ndarray，形状为 [n,]。即n行1列）
    - mu, d: 动力学参数
    - node_index: 需要保持为常数的节点索引（0-based）
    - delta_mid: 指定节点的常数值

    返回：
    - dxdt: 状态向量的导数（numpy.ndarray，形状为 [n,]）
    """
    dxdt = np.zeros_like(x)

    
    dxdt[node_index] = 0.0

    n = len(x)

    
    for j in range(n):
        if j == node_index:
            continue  

        
        f = - x[j]

        
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] / (1 + np.exp(mu - d * x[i]))

        
        dxdt[j] = f + interaction

    return dxdt


def neuronal_dynamics_equations(t, x, A, mu, d):
    
    dxdt = np.zeros_like(x)
    n = len(x)
    for j in range(n):
        fj = - x[j]
        interaction = 0.0
        for i in range(n):
            if A[j, i] != 0:
                interaction += A[j, i] / (1 + np.exp(mu - d * x[i]))
        dxdt[j] = fj + interaction
    return dxdt


def find_delta_c_i(node_index, A, args, conditions, factor_x_eff, release, name_of_model, threshold_zero, threshold_ten,
                   tolerance=1e-1,
                   max_iterations=50):
    if name_of_model == 'Mutualistic dynamics':
        """
        计算单个节点的 delta_c,i
    
        参数：
        - node_index: 节点索引（0-based）
        - A: 网络邻接矩阵（numpy.ndarray，形状为 [n, n]）
        - args: 命令行参数，需要包含动力学模型实例的参数 b, k, c, d, e, h
        - conditions: 条件参数的字典。实际上屁用都没有
        - factor_x_eff: 效率因子（未使用，可根据需要）
        - release: 是否释放固定节点（bool）
        - name_of_model：选择的模型名称
        - tolerance: 二分查找的容许误差
        - max_iterations: 最大迭代次数
        - threshold: 成功判定阈值
    
        返回：
        - delta_c: 计算得到的 delta_c,i
        """
        delta_mid = 20.0

        
        current_conditions = conditions.copy()  
        current_conditions['specific_nodes'] = [node_index]

        
        x0 = initial_or_fixed_conditions(
            n=A.shape[0],
            NumExcited=1,
            ChooseExcNodes='specific',
            conditions=current_conditions,
            value=delta_mid,
            Anw=A.astype(bool)  
        )

        
        sol_forced = solve_ivp(
            mutual_dynamics_equations_of_reviving,
            [0, conditions['T']],
            x0,
            args=(A, args.B, args.K, args.C, args.D, args.E, args.H, node_index, delta_mid),
            method='RK45',
            rtol=1e-2,
            atol=1e-3
        )

        
        '''
        y:
        ndarray, shape (n, n_points)
        Values of the solution at t.
        '''
        X_forced = sol_forced.y[:, -1]  

        if release:
            
            sol_unforced = solve_ivp(
                mutual_dynamics_equations,
                [0, conditions['T']],
                X_forced,
                args=(A, args.B, args.K, args.C, args.D, args.E, args.H),
                method='RK45',
                rtol=1e-2,
                atol=1e-3
            )
            X_unforced = sol_unforced.y[:, -1]
        else:
            
            X_unforced = X_forced

        
        xeff_final = x_eff_i(A, X_unforced)
        success = (xeff_final > threshold_zero) or (xeff_final > threshold_ten)

        if success:
            delta_low = 0.0
            delta_high = 20.0  
            delta_c = float('inf')  

            for iteration in range(max_iterations):
                delta_mid = (delta_low + delta_high) / 2.0

                
                current_conditions = conditions.copy()  
                current_conditions['specific_nodes'] = [node_index]

                
                x0 = initial_or_fixed_conditions(
                    n=A.shape[0],
                    NumExcited=1,
                    ChooseExcNodes='specific',
                    conditions=current_conditions,
                    value=delta_mid,
                    Anw=A.astype(bool)  
                )

                
                sol_forced = solve_ivp(
                    mutual_dynamics_equations_of_reviving,
                    [0, conditions['T']],
                    x0,
                    args=(A, args.B, args.K, args.C, args.D, args.E, args.H, node_index, delta_mid),
                    method='RK45',
                    rtol=1e-2,
                    atol=1e-3
                )

                
                '''
                y:
                ndarray, shape (n, n_points)
                Values of the solution at t.
                '''
                X_forced = sol_forced.y[:, -1]  

                if release:
                    
                    sol_unforced = solve_ivp(
                        mutual_dynamics_equations,
                        [0, conditions['T']],
                        X_forced,
                        args=(A, args.B, args.K, args.C, args.D, args.E, args.H),
                        method='RK45',
                        rtol=1e-2,
                        atol=1e-3
                    )
                    X_unforced = sol_unforced.y[:, -1]
                else:
                    
                    X_unforced = X_forced

                
                xeff_final = x_eff_i(A, X_unforced)
                success = (xeff_final > threshold_zero) or (xeff_final > threshold_ten)

                if success:
                    delta_c = delta_mid
                    delta_high = delta_mid
                else:
                    delta_low = delta_mid

                print(
                    f"[Node {node_index + 1}] Iteration {iteration + 1}/{max_iterations}, delta_mid={delta_mid}, success={success}")

                
                if (delta_high - delta_low) < tolerance:
                    break

            print(f"Node {node_index + 1} finished with delta_c={delta_c}")

            
            if delta_c == float('inf') and (delta_high - delta_low) < tolerance:
                
                print(
                    f"Node {node_index + 1} did not meet the threshold within the tolerance. Setting Delta_c to infinity.")
            elif delta_c == float('inf'):
                
                print(
                    f"Node {node_index + 1} did not converge within {max_iterations} iterations. Setting Delta_c to infinity.建议增大迭代次数")
        else:
            
            delta_c = float('inf')  
            print(f"Node {node_index + 1} 用20的重燃值去重燃，失败了，因此直接把delta_c设置为{delta_c}")



    elif name_of_model == 'Gene regulatory dynamics':
        """
        计算单个节点的 delta_c,i

        参数：
        - node_index: 节点索引（0-based）
        - A: 网络邻接矩阵（numpy.ndarray，形状为 [n, n]）
        - args: 命令行参数，需要包含动力学模型实例的参数 b, k, c, d, e, h
        - conditions: 条件参数的字典
        - factor_x_eff: 效率因子（未使用，可根据需要）
        - release: 是否释放固定节点（bool）
        - name_of_model：选择的模型名称
        - tolerance: 二分查找的容许误差
        - max_iterations: 最大迭代次数
        - threshold: 成功判定阈值

        返回：
        - delta_c: 计算得到的 delta_c,i
        """

        delta_mid = 20.0

        
        current_conditions = conditions.copy()
        current_conditions['specific_nodes'] = [node_index]

        
        x0 = initial_or_fixed_conditions(
            n=A.shape[0],
            NumExcited=1,
            ChooseExcNodes='specific',
            conditions=current_conditions,
            value=delta_mid,
            Anw=A.astype(bool)  
        )

        
        sol_forced = solve_ivp(
            gene_regulatory_dynamics_equations_of_reviving,
            [0, conditions['T']],
            x0,
            args=(A, args.B, args.f, args.h, node_index, delta_mid),
            method='RK45',
            rtol=1e-2,
            atol=1e-3
        )

        
        '''
        y:
        ndarray, shape (n, n_points)
        Values of the solution at t.
        '''
        X_forced = sol_forced.y[:, -1]  

        if release:
            
            sol_unforced = solve_ivp(
                gene_regulatory_dynamics_equations,
                [0, conditions['T']],
                X_forced,
                args=(A, args.B, args.f, args.h),
                method='RK45',
                rtol=1e-2,
                atol=1e-3
            )
            X_unforced = sol_unforced.y[:, -1]
        else:
            
            X_unforced = X_forced

        
        xeff_final = x_eff_i(A, X_unforced)
        success = (xeff_final > threshold_zero) or (xeff_final > threshold_ten)

        if success:
            delta_low = 0.0
            delta_high = 20.0  
            delta_c = float('inf')  

            for iteration in range(max_iterations):
                delta_mid = (delta_low + delta_high) / 2.0

                
                current_conditions = conditions.copy()
                current_conditions['specific_nodes'] = [node_index]

                
                x0 = initial_or_fixed_conditions(
                    n=A.shape[0],
                    NumExcited=1,
                    ChooseExcNodes='specific',
                    conditions=current_conditions,
                    value=delta_mid,
                    Anw=A.astype(bool)  
                )

                
                sol_forced = solve_ivp(
                    gene_regulatory_dynamics_equations_of_reviving,
                    [0, conditions['T']],
                    x0,
                    args=(A, args.B, args.f, args.h, node_index, delta_mid),
                    method='RK45',
                    rtol=1e-2,
                    atol=1e-3
                )

                
                '''
                y:
                ndarray, shape (n, n_points)
                Values of the solution at t.
                '''
                X_forced = sol_forced.y[:, -1]  

                if release:
                    
                    sol_unforced = solve_ivp(
                        gene_regulatory_dynamics_equations,
                        [0, conditions['T']],
                        X_forced,
                        args=(A, args.B, args.f, args.h),
                        method='RK45',
                        rtol=1e-2,
                        atol=1e-3
                    )
                    X_unforced = sol_unforced.y[:, -1]
                else:
                    
                    X_unforced = X_forced

                
                xeff_final = x_eff_i(A, X_unforced)
                success = (xeff_final > threshold_zero) or (xeff_final > threshold_ten)

                if success:
                    delta_c = delta_mid
                    delta_high = delta_mid
                else:
                    delta_low = delta_mid

                print(
                    f"[Node {node_index + 1}] Iteration {iteration + 1}/{max_iterations}, delta_mid={delta_mid}, success={success}")

                
                if (delta_high - delta_low) < tolerance:
                    break

            print(f"Node {node_index + 1} finished with delta_c={delta_c}")

            
            if delta_c == float('inf') and (delta_high - delta_low) < tolerance:
                
                print(
                    f"Node {node_index + 1} did not meet the threshold within the tolerance. Setting Delta_c to infinity.")
            elif delta_c == float('inf'):
                
                print(
                    f"Node {node_index + 1} did not converge within {max_iterations} iterations. Setting Delta_c to infinity.建议增大迭代次数")
        else:
            
            delta_c = float('inf')  
            print(f"Node {node_index + 1} 用20的重燃值去重燃，失败了，因此直接把delta_c设置为{delta_c}")












    else:
        

        delta_mid = 20.0

        
        current_conditions = conditions.copy()
        current_conditions['specific_nodes'] = [node_index]

        
        x0 = initial_or_fixed_conditions(
            n=A.shape[0],
            NumExcited=1,
            ChooseExcNodes='specific',
            conditions=current_conditions,
            value=delta_mid,
            Anw=A.astype(bool)  
        )

        
        sol_forced = solve_ivp(
            neuronal_dynamics_equations_of_reviving,
            [0, conditions['T']],
            x0,
            args=(A, args.mu, args.delta, node_index, delta_mid),
            method='RK45',
            rtol=1e-2,
            atol=1e-3
        )

        
        '''
        y:
        ndarray, shape (n, n_points)
        Values of the solution at t.
        '''
        X_forced = sol_forced.y[:, -1]  

        if release:
            
            sol_unforced = solve_ivp(
                neuronal_dynamics_equations,
                [0, conditions['T']],
                X_forced,
                args=(A, args.mu, args.delta),
                method='RK45',
                rtol=1e-2,
                atol=1e-3
            )
            X_unforced = sol_unforced.y[:, -1]
        else:
            
            X_unforced = X_forced

        
        xeff_final = x_eff_i(A, X_unforced)
        success = (xeff_final > threshold_zero) or (xeff_final > threshold_ten)

        if success:
            delta_low = 0.0
            delta_high = 20.0  
            delta_c = float('inf')  

            for iteration in range(max_iterations):
                delta_mid = (delta_low + delta_high) / 2.0

                
                current_conditions = conditions.copy()
                current_conditions['specific_nodes'] = [node_index]

                
                x0 = initial_or_fixed_conditions(
                    n=A.shape[0],
                    NumExcited=1,
                    ChooseExcNodes='specific',
                    conditions=current_conditions,
                    value=delta_mid,
                    Anw=A.astype(bool)  
                )

                
                sol_forced = solve_ivp(
                    neuronal_dynamics_equations_of_reviving,
                    [0, conditions['T']],
                    x0,
                    args=(A, args.mu, args.delta, node_index, delta_mid),
                    method='RK45',
                    rtol=1e-2,
                    atol=1e-3
                )

                
                '''
                y:
                ndarray, shape (n, n_points)
                Values of the solution at t.
                '''
                X_forced = sol_forced.y[:, -1]  

                if release:
                    
                    sol_unforced = solve_ivp(
                        neuronal_dynamics_equations,
                        [0, conditions['T']],
                        X_forced,
                        args=(A, args.mu, args.delta),
                        method='RK45',
                        rtol=1e-2,
                        atol=1e-3
                    )
                    X_unforced = sol_unforced.y[:, -1]
                else:
                    
                    X_unforced = X_forced

                
                xeff_final = x_eff_i(A, X_unforced)
                success = (xeff_final > threshold_zero) or (xeff_final > threshold_ten)

                if success:
                    delta_c = delta_mid
                    delta_high = delta_mid
                else:
                    delta_low = delta_mid

                print(
                    f"[Node {node_index + 1}] Iteration {iteration + 1}/{max_iterations}, delta_mid={delta_mid}, success={success}")

                
                if (delta_high - delta_low) < tolerance:
                    break

            print(f"Node {node_index + 1} finished with delta_c={delta_c}")

            
            if delta_c == float('inf') and (delta_high - delta_low) < tolerance:
                
                print(
                    f"Node {node_index + 1} did not meet the threshold within the tolerance. Setting Delta_c to infinity.")
            elif delta_c == float('inf'):
                
                print(
                    f"Node {node_index + 1} did not converge within {max_iterations} iterations. Setting Delta_c to infinity.建议增大迭代次数")

        else:
            
            delta_c = float('inf')  
            print(f"Node {node_index + 1} 用20的重燃值去重燃，失败了，因此直接把delta_c设置为{delta_c}")



    return delta_c


def betaspace(A: np.ndarray, x: np.ndarray) -> (float, float):
    """
    Calculates beta_eff and x_eff based on the adjacency matrix A and the steady state vector x.

    Parameters:
    ----------
    A : numpy.ndarray
        Adjacency matrix of the network.
    x : numpy.ndarray
        Steady state vector of all nodes.

    Returns:
    -------
    x_eff : float
        Effective x value of all nodes.
    beta_eff : float
        Effective beta of the network.

    Notes:
    -----
    If the network has no connectivity (i.e., the sum of all elements in A is zero),
    both beta_eff and x_eff are set to 0.

    References:
    ----------
    NuRsEv1.0
    Created by Jianxi Gao, Northeastern University, Boston
    Center for Complex Network Research (CCNR), 2012-2015

    Usage Example：
    
A = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0]
])

x = np.array([1, 2, 3])


x_eff, beta_eff = betaspace(A, x)

print(f"x_eff: {x_eff}")
print(f"beta_eff: {beta_eff}")

    """

    
    sAout = np.sum(A, axis=0)

    
    x_nss = A @ x

    
    total_A = np.sum(A)

    if total_A == 0:
        
        beta_eff = 0.0
        x_eff = 0.0
    else:
        
        
        A_squared = A @ A
        sum_A_squared = np.sum(A_squared)
        beta_eff = sum_A_squared / total_A

        
        sum_x_nss = np.sum(x_nss)
        sum_sAout = np.sum(sAout)
        x_eff = sum_x_nss / sum_sAout

    return x_eff, beta_eff


def beta_eff_i(A: np.ndarray) -> float:
    """
    Calculates beta_eff and x_eff based on the adjacency matrix A and the steady state vector x.

    Parameters:
    ----------
    A : numpy.ndarray
        Adjacency matrix of the network.
    x : numpy.ndarray
        Steady state vector of all nodes.

    Returns:
    -------
    x_eff : float
        Effective x value of all nodes.
    beta_eff : float
        Effective beta of the network.

    Notes:
    -----
    If the network has no connectivity (i.e., the sum of all elements in A is zero),
    both beta_eff and x_eff are set to 0.

    References:
    ----------
    NuRsEv1.0
    Created by Jianxi Gao, Northeastern University, Boston
    Center for Complex Network Research (CCNR), 2012-2015

    Usage Example：
    
A = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0]
])

x = np.array([1, 2, 3])


x_eff, beta_eff = betaspace(A, x)

print(f"x_eff: {x_eff}")
print(f"beta_eff: {beta_eff}")

    """

    
    total_A = np.sum(A)

    if total_A == 0:
        
        beta_eff = 0.0
    else:
        
        
        A_squared = A @ A
        sum_A_squared = np.sum(A_squared)
        beta_eff = sum_A_squared / total_A

    return beta_eff


def x_eff_i(A: np.ndarray, x: np.ndarray) -> float:
    """
    Calculates x_eff based on the adjacency matrix A and the steady state vector x.

    Parameters:
    ----------
    A : np.ndarray
        Adjacency matrix of the network.
    x : np.ndarray
        Steady state vector of all nodes. Shape should match the dimension of A.

    Returns:
    -------
    x_eff : float
        Effective x value of all nodes.

    Notes:
    -----
    If the network has no connectivity (i.e., the sum of all elements in A is zero),
    x_eff is set to 0.

    The computation of x_eff follows the logic in the 'betaspace' function:
    x_eff = (sum of A@x) / (sum of out-degrees)

    If sum of out-degrees is zero (which could occur in a disconnected network), x_eff defaults to 0.

    References:
    ----------
    NuRsEv1.0
    Created by Jianxi Gao, Northeastern University, Boston
    Center for Complex Network Research (CCNR), 2012-2015

    Usage Example:
    --------------
    A = np.array([
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0]
    ])
    x = np.array([1, 2, 3])

    
    x_eff = x_eff_i(A, x)
    print(f"x_eff: {x_eff}")
    """

    total_A = np.sum(A)
    if total_A == 0:
        
        return 0.0

    
    sAout = np.sum(A, axis=0)  
    x_nss = A @ x              

    sum_x_nss = np.sum(x_nss)
    sum_sAout = np.sum(sAout)

    if sum_sAout == 0:
        
        return 0.0
    else:
        x_eff = sum_x_nss / sum_sAout
        return x_eff



def find_delta_c_i_wrapper(args_tuple):
    return find_delta_c_i(*args_tuple)


def xbs_rewire(A, target_r, max_iterations=1e4, tol=1e-4):
    """
    使用Xavier-Brunet-Sokolov重连算法将网络的同配系数调整为给定值target_r。
    A: numpy 2D array，邻接矩阵 (无向图)。
    target_r: 希望达到的同配系数（例如0.0为零同配系数，正值增加同配性，负值降低同配性）
    max_iterations: 最大迭代次数
    tol: 收敛精度阈值，当当前同配系数与目标值相差小于tol时停止

    返回：调整后的邻接矩阵 numpy 数组
    """
    G = nx.from_numpy_array(A)
    
    current_r = nx.degree_pearson_correlation_coefficient(G)

    n = len(G.nodes)
    edges = list(G.edges())

    
    degrees = dict(G.degree())

    iteration = 0
    while iteration < max_iterations:
        if abs(current_r - target_r) < tol:
            break

        
        e1, e2 = random.sample(edges, 2)
        (a, b), (c, d) = e1, e2

        
        if a > b:
            a, b = b, a
        if c > d:
            c, d = d, c

        
        if len({a, b, c, d}) < 4:
            iteration += 1
            continue

        
        
        def try_rewire(e1, e2, new_edges):
            
            G.remove_edges_from([e1, e2])
            G.add_edges_from(new_edges)
            
            
            if any(G[u][v].get('weight',1)!=1 for (u,v) in new_edges) or any(u == v for (u,v) in new_edges):
                
                G.remove_edges_from(new_edges)
                G.add_edges_from([e1, e2])
                return None

            
            new_r = nx.degree_pearson_correlation_coefficient(G)
            
            G.remove_edges_from(new_edges)
            G.add_edges_from([e1, e2])
            return new_r

        r1 = try_rewire((a,b), (c,d), [(a,c), (b,d)])
        r2 = try_rewire((a,b), (c,d), [(a,d), (b,c)])

        
        improved = False
        if r1 is not None:
            diff1 = abs(r1 - target_r)
            diff_current = abs(current_r - target_r)
            if diff1 < diff_current:
                
                G.remove_edges_from([(a,b), (c,d)])
                G.add_edges_from([(a,c), (b,d)])
                current_r = r1
                improved = True
                
                edges.remove((a,b))
                edges.remove((c,d))
                edges.append((min(a,c),max(a,c)))
                edges.append((min(b,d),max(b,d)))

        if (not improved) and (r2 is not None):
            diff2 = abs(r2 - target_r)
            diff_current = abs(current_r - target_r)
            if diff2 < diff_current:
                
                G.remove_edges_from([(a,b), (c,d)])
                G.add_edges_from([(a,d), (b,c)])
                current_r = r2
                improved = True
                
                edges.remove((a,b))
                edges.remove((c,d))
                edges.append((min(a,d),max(a,d)))
                edges.append((min(b,c),max(b,c)))

        iteration += 1

    
    return nx.to_numpy_array(G)



