"""Thomas (tridiagonal matrix) algorithm solvers.

``TDMAsolver`` is reproduced from GPGN436/536 Module 05 (Parabolic PDEs) and is
kept as the reference implementation.

``TDMAsolver_batch`` is the *same* algorithm (forward elimination followed by
back substitution), but it solves many independent tridiagonal systems at once.
Each ADI half-step needs one tridiagonal solve per grid line (ny-2 solves along x,
then nx-2 solves along y). Calling the pure-Python ``TDMAsolver`` that many times
per time step is too slow inside Pyodide, so the batched version loops over the
*system length* and vectorises across the *batch* of systems with NumPy.
"""
import numpy as np


def TDMAsolver(a, b, c, d):
    '''
    TDMA solver, a b c d can be NumPy array type or Python list type.
    refer to http://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm
    input:
        a : left   (i-1) coefficients
        b : center ( i ) coefficients
        c : right  (i+1) coefficients
        d : right hand vector of, e.g., heat distribution values at time t
    output:
        xc: Solution of, e.g., heat distribution vector at time t+dt

        Note: a,b,c all have the same size. The first element of a and last
        element of c are not used.

    (Module 05, GPGN436/536)
    '''
    nf = len(d)  # number of equations
    ac, bc, cc, dc = map(lambda v: np.array(v, dtype=float), (a, b, c, d))  # copy arrays

    ## . . Forward sweep
    for it in range(1, nf):
        mc = ac[it] / bc[it - 1]
        bc[it] = bc[it] - mc * cc[it - 1]  # . . Overwriting b
        dc[it] = dc[it] - mc * dc[it - 1]  # . . Overwriting d

    ## . . Backsubstitution sweep
    xc = bc
    xc[-1] = dc[-1] / bc[-1]

    for il in range(nf - 2, -1, -1):
        xc[il] = (dc[il] - cc[il] * xc[il + 1]) / bc[il]

    return xc


def TDMAsolver_batch(a, b, c, d):
    '''
    Batched TDMA solver: solves M independent tridiagonal systems of length N.
    input:
        a : left   (i-1) coefficients, shape (N, M)
        b : center ( i ) coefficients, shape (N, M)
        c : right  (i+1) coefficients, shape (N, M)
        d : right hand side,            shape (N, M)
    output:
        x : solution, shape (N, M)

        Axis 0 runs along each tridiagonal system (the implicit direction) and
        axis 1 indexes the independent systems (grid lines). Storing the arrays
        this way keeps every row access contiguous in memory.
        As in TDMAsolver, a[0] and c[-1] are not used.
    '''
    nf = d.shape[0]
    bc = np.array(b, dtype=float)  # copies: inputs are not overwritten
    dc = np.array(d, dtype=float)

    ## . . Forward sweep (vectorised over all systems)
    for it in range(1, nf):
        mc = a[it] / bc[it - 1]
        bc[it] -= mc * c[it - 1]
        dc[it] -= mc * dc[it - 1]

    ## . . Backsubstitution sweep
    xc = np.empty_like(dc)
    xc[-1] = dc[-1] / bc[-1]
    for il in range(nf - 2, -1, -1):
        xc[il] = (dc[il] - c[il] * xc[il + 1]) / bc[il]

    return xc
