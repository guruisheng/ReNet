import numpy as np
from scipy.interpolate import interp1d


def find_upbnd_func_for_nnmono(f, x):
    """
    Consider a non-monotonic function and find the upper monotonic increasing bound.

    Args:
    f: input function.
    x: array of x values in the region where the monotonic bound should be calculated.

    Returns:
    fmon: function representing the upper monotonic bound.
    x: input x array.
    y: array of monotonic increasing y values.
    """

    # Initialize y array with the same size as x
    y = np.zeros_like(x)

    # Set the first value of y to be f(x[0])
    y[0] = f(x[0])

    # Calculate the upper monotonic bound
    for i in range(1, len(x)):
        y[i] = max(y[i - 1], f(x[i]))

    # Create an interpolation function for the monotonic bound
    fmon = interp1d(x, y, kind='linear', fill_value="extrapolate")

    return fmon, x, y
