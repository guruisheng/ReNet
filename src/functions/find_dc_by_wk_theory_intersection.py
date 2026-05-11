import numpy as np
from scipy.optimize import fsolve, minimize
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from .KindOfDynamics import kind_of_dynamics
from .find_upbnd_func_for_nnmono import find_upbnd_func_for_nnmono


def find_dc_by_wk_theory_intersection(w, kappa, x_range, toplot=False):
    """
    Find dc by wk theory intersection in Python.

    Args:
    w : float - weight
    kappa : float - kappa value
    x_range : tuple - range of x values (min, max)
    toplot : bool - whether to plot the result

    Returns:
    dc : float - calculated value of dc
    """

    # Dynamical model definition
    M = kind_of_dynamics(NameOfModel)

    A, B = x_range
    x = A + np.logspace(-5, np.log10(B), int(1e3))

    # Find the states of the free system
    f_MF = lambda x: M[0](x) + w * (kappa + 1) * M[1](x) * M[2](x)

    # Handle edge cases where f_MF(A) might be zero
    if not f_MF(A):
        x = np.concatenate(([A], x))

    # Solve the equation using fsolve (equivalent of fzero in MATLAB)
    options = {'disp': False}
    fpMF = np.unique(np.round([fsolve(f_MF, x0, xtol=1e-10)[0] for x0 in x], 3))

    # Find peaks to locate xmax
    _, xmax = find_peaks(f_MF(x), x)

    # Handle cases where the number of fixed points is less than 2
    if len(fpMF) < 2:
        if NameOfModel == 'Eco':
            return 0
        elif NameOfModel == 'Neural':
            if fpMF[0] > 2:
                return 0
            else:
                return np.inf
        elif fpMF[0] > xmax:
            return 0
        else:
            return np.inf

    x_low = fpMF[0]

    # Define R(x), M2(x) and inverse functions
    R = lambda x: -M[0](x) / M[1](x)
    M2 = M[2]
    Rinv = M[4] if len(M) > 4 else find_inv_func_for_nnmono(lambda x: R(x), x)

    # Choose bound order
    bnd_ord = 1
    if bnd_ord == 0:
        F = lambda x: R(x) / w - kappa * M2(x_low)
    elif bnd_ord == 1:
        F = lambda x: R(x) / w - kappa * M2(Rinv(w * M2(x) + w * kappa * M2(x_low)))
    elif bnd_ord == 2:
        xl2 = lambda xl, xl2: w * M2(Rinv(w * M2(xl) + w * kappa * M2(xl2)))
        F = lambda x: R(x) / w - (kappa / w) * xl2(x, xl2(x, xl2(x, xl2(x, xl2(x, xl2(x, x_low))))))
    elif bnd_ord == 3:
        g1 = lambda x: Rinv(w * M2(x))
        g2 = lambda x: Rinv(w * kappa * M2(x))
        rhs = lambda x: g2(g1(g1(x)))
        F = lambda x: x

    # Find the upper bound function
    F_mon = find_upbnd_func_for_nnmono(F, x)

    # Solve for zero of the difference function
    f_s = lambda x: F_mon(x) - M2(x)
    fp = np.unique(np.round([fsolve(f_s, x0, xtol=1e-10)[0] for x0 in x], 3))

    # Calculate dc
    if len(fp) > 1:
        dc = fp[1]
    else:
        dc = np.inf

    # Plot the figures if required
    if toplot:
        plt.figure()
        plt.plot(x, [F_mon(xi) for xi in x], '--k', linewidth=1.5, label='F_mon')
        plt.plot(x, [F(xi) for xi in x], color=(153 / 255, 0, 204 / 255), linewidth=2, label='F')
        plt.plot(x, M2(x), color=(255 / 255, 153 / 255, 0), linewidth=2, label='M2')
        plt.legend()
        plt.xlabel('$x$', fontsize=15)
        plt.title(f'$\omega={w}$, $\kappa={kappa}$', fontsize=12)
        plt.xlim(0, 20)
        plt.ylim(0, 3)
        plt.grid(True)

        if len(fp) > 2:
            plt.plot([fp[1], fp[1]], [min(M2(x)), max(M2(x))], '--k', linewidth=1)
            plt.scatter([fp[0], fp[2]], [M2(fp[0]), M2(fp[2])], color='k', s=50)
            plt.scatter(fp[1], M2(fp[1]), color='w', edgecolors='k', s=50)
        elif len(fp) == 1:
            plt.scatter(fp, M2(fp), color='k', s=50)

        plt.show()

    return dc
