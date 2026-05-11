import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from .plot_Graph_Shells import plot_graph_shells

# 懒得看。画出来有问题再回来仔细看

def movie_of_activity(t, x, x0, Anw):
    """Creates a movie of node activities over time."""

    G = nx.from_numpy_array(Anw)  # Create a graph from adjacency matrix
    s = np.where(x0)[0]  # Find source node indices

    # Initialize node 'Activity' attribute
    nx.set_node_attributes(G, {i: x[0, i] for i in range(len(G.nodes))}, 'Activity')

    fig = plt.figure()
    clim = [0, np.max(x)]  # Color limits for node activity

    # Video writer setup
    writer = FFMpegWriter(fps=10, metadata=dict(artist='Me'), bitrate=1800)
    filename = f'illustrate{np.random.randint(1000)}.mp4'

    with writer.saving(fig, filename, 100):
        m = len(t)
        dm = max(1, m // 400)  # Step size for frames

        for i in range(0, m, dm):
            # Update node activities
            nx.set_node_attributes(G, {j: x[i, j] for j in range(len(G.nodes))}, 'Activity')

            # Plot graph
            plt.clf()  # Clear the current figure
            plot_graph_shells(G, s, fig, clim)  # Re-plot graph with updated activities

            # Save frame
            writer.grab_frame()


