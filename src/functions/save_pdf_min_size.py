import matplotlib.pyplot as plt


def save_pdf_min_size(filename):
    """
    Save the current figure as a PDF with minimum size.

    Args:
    filename: str - Path to save the PDF file.
    """
    # Get the current figure
    fig = plt.gcf()

    # Set figure size and parameters
    fig.set_size_inches(fig.get_size_inches())  # Ensures the size of the figure is maintained
    fig.tight_layout()  # Adjusts layout to minimize unnecessary white space

    # Save figure as PDF
    fig.savefig(filename, format='pdf', bbox_inches='tight')
