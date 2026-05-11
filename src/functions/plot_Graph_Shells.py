import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import ListedColormap

def plot_graph_shells(G, s=None, h=None, clim=None):
    """
    Plots a 3D graph using NetworkX with nodes positioned in shells based on distances from a source node.

    Parameters:
    G : NetworkX graph
        The input graph with a node attribute 'Activity' representing node activity levels.
    s : int, optional
        The source node for BFS distance calculation. If None, defaults to the first node.
    h : int or plt.Figure, optional
        The figure handle. If None, a new figure is created.
    clim : tuple, optional
        The color limits for node activity values.
    """
    # Use the first node as the source if s is not provided
    if s is None:
        to_emph = False
        s = list(G.nodes)[0]  # Default to the first node if no source is given
    else:
        to_emph = True

    # Calculate distances from the source node using BFS
    distances = dict(nx.single_source_shortest_path_length(G, s))

    # Handle disconnected nodes (inf distance)
    max_dist = max(distances.values())
    distances = {k: (v if v != float('inf') else max_dist + 1) for k, v in distances.items()}

    # Generate positions based on distances (polar coordinates)
    r = np.array(list(distances.values()))
    theta = 1.5 * np.arange(len(distances))
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    # Get node activities (assumed to be stored in the 'Activity' node attribute)
    z = np.array([G.nodes[n]['Activity'] for n in G.nodes])

    # Plotting in 3D
    if h is None:
        fig = plt.figure()
    else:
        fig = plt.figure(h)

    ax = fig.add_subplot(111, projection='3d')

    # Plot nodes
    node_colors = z
    ax.scatter(x, y, z, c=node_colors, cmap='jet_r', s=50, edgecolor='k', alpha=0.9)  # Use reversed jet colormap

    # Highlight the source node if specified
    if to_emph:
        ax.scatter(x[s], y[s], z[s], color='k', s=100, label='Source Node')

    # Draw edges
    for edge in G.edges():
        x_vals = [x[edge[0]], x[edge[1]]]
        y_vals = [y[edge[0]], y[edge[1]]]
        z_vals = [z[edge[0]], z[edge[1]]]
        ax.plot(x_vals, y_vals, z_vals, color='gray', alpha=0.5)

    # Set axis limits and labels
    ax.set_xlim([min(x), max(x)])
    ax.set_ylim([min(y), max(y)])
    if clim:
        ax.set_zlim(clim)

    ax.set_xticks([])  # Hide x-axis ticks
    ax.set_yticks([])  # Hide y-axis ticks

    # Colormap and color limits
    cmap = ListedColormap(plt.cm.jet(np.linspace(0, 1, 256))[::-1])  # Create reversed jet colormap
    if clim:
        norm = plt.Normalize(vmin=clim[0], vmax=clim[1])
        mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        mappable.set_array(z)
        plt.colorbar(mappable, ax=ax)  # Add colorbar to the 3D plot

    # Final plot settings
    ax.set_facecolor('white')  # Set background to white
    ax.grid(False)  # Remove grid lines
    ax.zaxis.set_tick_params(labelsize=10)  # Set z-axis tick size
    ax.view_init(elev=45, azim=55)
    ax.set_title('Graph Shells with Node Activity', fontsize=15)
    plt.show(block=True)

# Example of usage:
# G = nx.Graph()
# Add nodes, edges and 'Activity' attributes before using the function.
