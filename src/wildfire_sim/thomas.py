"""Thomas algorithm (TDMA): direct solver for tridiagonal linear systems.

WHY WE NEED IT
--------------
Every ADI half-step (see adi.py) turns the 2-D PDE into many independent 1-D
implicit problems, one per grid line. Each one is a tridiagonal system

    a[i] * x[i-1] + b[i] * x[i] + c[i] * x[i+1] = d[i],     i = 0 .. N-1

i.e. the matrix has non-zeros only on the main diagonal (b), the sub-diagonal
(a) and the super-diagonal (c):

    | b0 c0             |   | x0 |   | d0 |
    | a1 b1 c1          |   | x1 |   | d1 |
    |    a2 b2 c2       | * | x2 | = | d2 |
    |       .  .  .     |   | .. |   | .. |
    |          aN bN    |   | xN |   | dN |

Gaussian elimination on this structure needs only O(N) operations instead of
O(N^3) for a dense matrix: that is the Thomas algorithm.

THE ALGORITHM (two sweeps)
--------------------------
1. Forward elimination: walk down the rows and use row i-1 to eliminate the
   sub-diagonal entry a[i] of row i. With multiplier m = a[i] / b[i-1]:
        b[i] <- b[i] - m * c[i-1]
        d[i] <- d[i] - m * d[i-1]
   The matrix is now upper bidiagonal (only b and c remain).
2. Back substitution: the last row is now  b[N-1] x[N-1] = d[N-1], so
        x[N-1] = d[N-1] / b[N-1]
   and walking back up,
        x[i]   = (d[i] - c[i] * x[i+1]) / b[i]

The algorithm needs no pivoting and is stable when the matrix is diagonally
dominant (|b| >= |a| + |c|). For our ADI matrices this holds whenever the cell
Peclet number |v| dx / kappa <= 2 (see adi.py), and it always holds for pure
diffusion.

TWO VERSIONS
------------
``TDMAsolver``        Reproduced from GPGN436/536 Module 05: one system per call.
``TDMAsolver_batch``  The same two sweeps, but applied to M systems at once.
                      The Python loop runs over the N rows, and each row
                      operation updates all M systems in one NumPy call. One ADI
                      half-step needs ~100+ solves, so this is ~14x faster,
                      which matters inside Pyodide (Python compiled to WebAssembly).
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

    (Module 05, GPGN436/536; kept as the reference implementation and used by
    the tests to check TDMAsolver_batch.)
    '''
    nf = len(d)  # number of equations
    ac, bc, cc, dc = map(lambda v: np.array(v, dtype=float), (a, b, c, d))  # copy arrays

    ## . . Forward sweep: eliminate the sub-diagonal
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

        Axis 0 runs ALONG each tridiagonal system (the implicit direction) and
        axis 1 indexes the independent systems (the grid lines). With this
        layout b[it] is one contiguous row holding entry `it` of every system,
        so each line of the loop below is a single fast vector operation.
        As in TDMAsolver, a[0] and c[-1] are not used.
    '''
    nf = d.shape[0]
    bc = np.array(b, dtype=float)   # copies, so the caller's arrays are untouched
    dc = np.array(d, dtype=float)   # (the ADI coefficients are reused every step)

    ## . . Forward sweep: same update as TDMAsolver, for all M systems at once
    for it in range(1, nf):
        mc = a[it] / bc[it - 1]          # multiplier for every system (length M)
        bc[it] -= mc * c[it - 1]
        dc[it] -= mc * dc[it - 1]

    ## . . Backsubstitution sweep
    xc = np.empty_like(dc)
    xc[-1] = dc[-1] / bc[-1]
    for il in range(nf - 2, -1, -1):
        xc[il] = (dc[il] - c[il] * xc[il + 1]) / bc[il]

    return xc
