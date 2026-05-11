import numpy as np
import networkx as nx

# 检查完毕，没问题。

def initial_or_fixed_conditions(n, NumExcited, ChooseExcNodes, conditions, value, Anw):
    """
    Initialize or set fixed conditions for a network's nodes.

    Parameters:
    - n: Number of nodes
    - NumExcited: Number of excited nodes
    - ChooseExcNodes: Method to choose excited nodes ('rand', 'low degree', 'high degree', 'local', '1', 'specific')
    - conditions: Conditions dict with optional specific nodes list
    - value: Value to assign to excited nodes
    - Anw: Adjacency matrix (numpy array or scipy sparse matrix)

    Returns:
    - x0: Initialized vector with excited nodes set
    """

    x0 = np.zeros(n)

    if NumExcited > n:
        print("Warning! Number of excited nodes larger than the system size.")
        NumExcited = n

    # if ChooseExcNodes == 'rand':
    #     IdxsNotZero = np.random.permutation(n)[:NumExcited]
    #
    # elif ChooseExcNodes == 'low degree':
    #     degrees = np.sum(Anw, axis=0)
    #     Kidxsort = np.argsort(degrees)  # np.argsort是升序排序，返回索引
    #     IdxsNotZero = Kidxsort[:NumExcited]
    #
    # elif ChooseExcNodes == 'high degree':
    #     degrees = np.sum(Anw, axis=0)
    #     Kidxsort = np.argsort(degrees)[::-1]  # Descending order
    #     IdxsNotZero = Kidxsort[:NumExcited]
    #
    # elif ChooseExcNodes == 'local':
    #     # BFS for localized excitation
    #     CenterNode = np.random.randint(n)
    #     G = nx.from_numpy_array(Anw)
    #     GenerationsArray = list(nx.bfs_edges(G, CenterNode))  # Get edges in BFS order
    #     bfs_nodes = [CenterNode] + [v for u, v in GenerationsArray]  # Include the center node
    #
    #     if len(bfs_nodes) < NumExcited:
    #         CenterNode = np.random.randint(n)
    #         GenerationsArray = list(nx.bfs_edges(G, CenterNode))
    #         bfs_nodes = [CenterNode] + [v for u, v in GenerationsArray]
    #
    #     IdxsNotZero = bfs_nodes[:min(NumExcited, len(bfs_nodes))]
    #
    # elif ChooseExcNodes == '1':
    #     IdxsNotZero = [0]  # Excite the first node (index 0)

    if ChooseExcNodes == 'specific':
        IdxsNotZero = conditions['specific_nodes'][:NumExcited]

    # Set excited nodes to the specified value
    x0[IdxsNotZero] = value  # Python中的变量不需要事先声明就可以直接使用。因此不用在函数的最前面加上global IdxsNotZero

    return x0
