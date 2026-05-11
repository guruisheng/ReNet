import numpy as np
import networkx as nx
from scipy.sparse import identity, kron, csr_matrix
# 用上述方法导入原有的 sys.path 中的库没有问题。但是，最好不要用上述方法导入同目录下的文件！
from .BuildSF import build_sf
from .onlyGCC import only_gcc_function

# 检查完毕，没问题。

def build_network(n, net_struct, parameters, only_gcc=None):
    """
    Build a network based on the input parameters.

    Options for net_struct:
    - 'ER': Erdos-Renyi
    - 'SF': Scale-Free
    - 'Lattice': Lattice
    - 'RR': Random-Regular
    - 'RT': Regular-Tree
    - 'complete': Complete Graph
    - 'CM': Configuration Model

    Parameters:
    - n: Number of nodes
    - net_struct: Type of network structure
    - parameters: Parameters for the specific network structure
    - only_gcc: If 'gcc', retain only the giant connected component

    Returns:
    - A: Adjacency matrix as a sparse matrix
    """

    if net_struct == 'ER':
        # Erdos-Renyi Graph
        k = parameters
        p = k / (n - 1)
        G = nx.erdos_renyi_graph(n, p)
        A = nx.adjacency_matrix(G).astype(bool)

    elif net_struct == 'SF':
        # Scale-Free Network
        gamma, k0 = parameters
        A = build_sf(n, gamma, k0)  # Use the function build_sf to create scale-free network

    # --- 新增代码块 开始 ---
    elif net_struct == 'SW':
        # Watts-Strogatz 小世界网络
        # parameters: [k, p]
        # k: 每个节点连接到其最近的k个邻居（必须是偶数）
        # p: 每条边的重连概率 (p=0是规则网络, p=1是随机网络)
        # 要获得高集聚系数，请选择一个较小的 p 值 (例如 0.01 到 0.2)
        k, p = parameters
        G = nx.newman_watts_strogatz_graph(n, k, p)
        A = nx.adjacency_matrix(G).astype(bool)

    elif net_struct == 'SF_High_Clustering':
        # 使用Holme-Kim模型生成具有高集聚系数的无标度网络
        # parameters: [m, p]
        # m: 每个新节点连接的边数
        # p: 在添加一条随机边后，执行“三角形闭合”步骤的概率
        # p 值越高，集聚系数越大
        m, p = parameters
        G = nx.powerlaw_cluster_graph(n, m, p)
        A = nx.adjacency_matrix(G).astype(bool)
    # --- 新增代码块 结束 ---

    elif net_struct in ['PPI_Human', 'PPI_Yeast', 'Brain']:
        # Load a network from external data
        folder = '../../data/'
        data = np.load(f'{folder}{net_struct}.npy')  # Assuming .npy files
        A = csr_matrix(data)

    else:
        raise ValueError('Unknown network structure')

    # If only the giant connected component (GCC) is needed
    if only_gcc == 'gcc':
        A = only_gcc_function(A)[0]
    elif only_gcc is not None:
        print("Warning: unknown input, should be 'gcc' to remove isolated nodes")

    return A

