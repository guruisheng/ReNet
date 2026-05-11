import numpy as np
import networkx as nx

# 检查完毕，没问题。

def build_sf(N, lambda_, k0, kf=None):
    """
    Generate a scale-free network using the configuration model in NetworkX.

    Parameters:
    - N: Number of nodes
    - lambda_: Degree distribution exponent
    - k0: Minimum degree
    - kf: Maximum degree (optional)

    Returns:
    - A: Adjacency matrix as a sparse matrix
    """
    if kf is not None:
        # If kf is provided, generate degrees with the given bounds
        ki = np.round(k0 * (1 + ((kf / k0) ** (1 - lambda_) - 1) * np.random.rand(N)) ** (1 / (1 - lambda_))).astype(
            int)
    else:
        # Generate degrees using only k0 and lambda
        ki = np.round(k0 * np.random.rand(N) ** (1 / (1 - lambda_))).astype(int)

    # Create stubs (repeats node indices based on their degrees)
    stubs = np.repeat(np.arange(N), ki)
    np.random.shuffle(stubs)

    # If the number of stubs is odd, drop the last one
    if len(stubs) % 2 != 0:
        stubs = stubs[:-1]

    # Create edges by pairing the shuffled stubs
    I = stubs[0::2]
    J = stubs[1::2]

    # Use NetworkX's configuration model for creating the graph
    G = nx.Graph()
    G.add_edges_from(zip(I, J))

    # Remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))

    # Convert the graph to a sparse adjacency matrix
    A = nx.adjacency_matrix(G).astype(bool)

    return A


