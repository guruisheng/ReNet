import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from .plot_Graph_Shells import plot_graph_shells

# 懒得看。画出来有问题再回来仔细看

def pics_of_activity(t, x, x0, Anw):
    """
    Visualize node activities over time for each snapshot.

    Parameters:
    t - Time array
    x - Activity array (time x nodes)
    x0 - Initial condition (nodes that are excited at t=0)
    Anw - Adjacency matrix of the network
    """

    # Create a directed graph from adjacency matrix (equivalent to MATLAB's digraph)
    G = nx.from_numpy_array(Anw, create_using=nx.DiGraph)

    # Find source nodes (where x0 is non-zero)
    s = np.where(x0)[0]  # Get indices of the excited nodes at t=0

    # Initialize node 'Activity' attribute for the graph
    for i, node in enumerate(G.nodes()):
        G.nodes[node]['Activity'] = x[0, i]  # Initial activity

    # Set color limits based on the maximum activity
    clim = [0, np.max(x)]

    # Plot the first snapshot of the graph
    fig = plt.figure()
    plot_graph_shells(G, s, fig, clim)  # Plot the initial state

    m = len(t)  # Number of time steps
    dm = max(1, m // 10)  # Step size for snapshots

    # Loop through snapshots in time
    for i in range(0, m, dm):
        # Update node activities for current time step
        for j, node in enumerate(G.nodes()):
            G.nodes[node]['Activity'] = x[i, j]  # Set activity for each node at time t[i]

        # Plot the graph for current time step
        fig = plt.figure()
        plot_graph_shells(G, s, fig, clim)  # Re-plot with updated activities

