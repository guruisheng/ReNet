import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix

# 检查完毕，没问题。

def only_gcc_function(A):
    """
    Extract the giant connected component (GCC) from an adjacency matrix A.

    Parameters:
    - A: Adjacency matrix (scipy.sparse.csr_matrix or numpy array)

    Returns:
    - A_gcc: Adjacency matrix of the GCC
    - gcc_inds: Indices of nodes in the GCC (optional)
    """
    # Convert adjacency matrix to a NetworkX graph
    G = nx.from_scipy_sparse_array(A) if isinstance(A, csr_matrix) else nx.from_numpy_array(A)

    # Find connected components and sizes
    connected_components = list(nx.connected_components(G))
    sizes = [len(component) for component in connected_components]

    # Find the index of the largest connected component
    ind_gcc = np.argmax(sizes)

    # Get the nodes in the largest connected component (GCC)
    gcc = list(connected_components[ind_gcc])

    # Extract the subgraph corresponding to the GCC
    G_gcc = G.subgraph(gcc)

    # Convert back to adjacency matrix (CSR format)
    A_gcc = nx.adjacency_matrix(G_gcc)

    return A_gcc, gcc  # Return the GCC adjacency matrix and node indices

