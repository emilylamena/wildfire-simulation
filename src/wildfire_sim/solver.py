"""ADI + Thomas solver for the 2-D convection-diffusion equation (from GPGN436 Module 05).

    dphi/dt + vx dphi/dx + vy dphi/dy = d/dx(K dphi/dx) + d/dy(K dphi/dy)

K, vx and vy can be different in every cell. Arrays are stored as phi[iy, ix],
so a row is a line of constant y and a column is a line of constant x.

Functions, in the order they are used:
    TDMAsolver              Thomas algorithm for one system (Module 05)
    TDMAsolver_batch        the same algorithm for many systems at once
    build_adi_coefficients  the tridiagonal coefficients (A and C numbers)
    adi_step                one Peaceman-Rachford time step
"""
import numpy as np


def TDMAsolver(a, b, c, d):
    """Solve a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = d[i] (Module 05 version).

    a is the sub-diagonal, b the diagonal, c the super-diagonal, d the right-hand side.
    a[0] and c[-1] are never used.
    """
    nf = len(d)                                                      # number of equations
    ac, bc, cc, dc = map(lambda v: np.array(v, dtype=float), (a, b, c, d))  # work on copies

    ## . . Forward sweep: remove the sub-diagonal one row at a time
    for it in range(1, nf):                                          # rows 1 .. N-1
        mc = ac[it] / bc[it - 1]                                     # multiplier for row it
        bc[it] = bc[it] - mc * cc[it - 1]                            # new diagonal
        dc[it] = dc[it] - mc * dc[it - 1]                            # new right-hand side

    ## . . Back substitution: last unknown first, then work upward
    xc = bc                                                          # reuse the array for x
    xc[-1] = dc[-1] / bc[-1]                                         # last row has one unknown
    for il in range(nf - 2, -1, -1):                                 # rows N-2 .. 0
        xc[il] = (dc[il] - cc[il] * xc[il + 1]) / bc[il]             # uses the x just found
    return xc                                                        # the solution


def TDMAsolver_batch(a, b, c, d):
    """Same two sweeps as TDMAsolver, but for M systems side by side.

    Every input has shape (N, M): axis 0 runs along one system and axis 1 picks the
    system (one grid row or column). Each line in the loops updates all M systems
    with one NumPy operation, which is much faster than a Python loop over rows.
    """
    b = np.array(b, dtype=float)                                     # copy (b is overwritten)
    d = np.array(d, dtype=float)                                     # copy (d is overwritten)
    n = d.shape[0]                                                   # equations per system

    # forward sweep
    for i in range(1, n):                                            # rows 1 .. N-1
        m = a[i] / b[i - 1]                                          # multipliers, all systems
        b[i] -= m * c[i - 1]                                         # new diagonal
        d[i] -= m * d[i - 1]                                         # new right-hand side

    # back substitution
    x = np.empty_like(d)                                             # space for the answer
    x[-1] = d[-1] / b[-1]                                            # last row
    for i in range(n - 2, -1, -1):                                   # rows N-2 .. 0
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]                       # work upward
    return x                                                         # shape (N, M)


def build_adi_coefficients(K, vx, vy, dx, dy, dt, scheme="centered"):
    """Tridiagonal coefficients for every interior node, in both directions.

    With A = K dt/dx^2 (diffusion number) and C = v dt/dx (Courant number), the
    implicit x-equation at node i is (Module 05, multiplied through by 4):

        -(C + 2Aw) phi[i-1] + (4 + 2Aw + 2Ae) phi[i] + (C - 2Ae) phi[i+1] = RHS

    Aw and Ae use K averaged onto the west and east faces of the cell. When K is
    constant they are equal and this is exactly Module 05's -(C+2A), 4(1+A), (C-2A).
    The y-equation is the same with dy, the south and north faces, and vy.

    scheme="upwind" swaps the centered convection difference for a one-sided one
    taken from the upwind side (first order, but it never oscillates).

    Returns a dict with the six coefficient arrays (shape (ny-2, nx-2)) and the
    largest Courant number |v| dt/dx and cell Peclet number |v| dx/K.
    """
    K = np.asarray(K, dtype=float)                                   # diffusivity, (ny, nx)
    vx = np.broadcast_to(np.asarray(vx, dtype=float), K.shape)       # a scalar becomes a grid
    vy = np.broadcast_to(np.asarray(vy, dtype=float), K.shape)       # same for vy

    # K on the four faces of every interior cell (average of the two cells it touches)
    Kc = K[1:-1, 1:-1]                                               # the cell itself
    Kw = 0.5 * (Kc + K[1:-1, :-2])                                   # west face
    Ke = 0.5 * (Kc + K[1:-1, 2:])                                    # east face
    Ks = 0.5 * (Kc + K[:-2, 1:-1])                                   # south face
    Kn = 0.5 * (Kc + K[2:, 1:-1])                                    # north face

    # diffusion numbers A and Courant numbers C, as in Module 05
    Aw, Ae = Kw * dt / dx**2, Ke * dt / dx**2                        # x-direction
    As, An = Ks * dt / dy**2, Kn * dt / dy**2                        # y-direction
    Cx = vx[1:-1, 1:-1] * dt / dx                                    # Courant number in x
    Cy = vy[1:-1, 1:-1] * dt / dy                                    # Courant number in y

    def convection(C):
        """(left, centre, right) coefficients of the convection term."""
        if scheme == "upwind":                                       # one-sided difference
            Cp, Cm = np.maximum(C, 0), np.minimum(C, 0)              # flow to +x / to -x
            return -2 * Cp, 2 * Cp - 2 * Cm, 2 * Cm                  # take the upwind neighbour
        return -C, 0.0 * C, C                                        # centered (Module 05)

    lx, cx, rx = convection(Cx)                                      # x convection
    ly, cy, ry = convection(Cy)                                      # y convection

    speed = np.hypot(vx, vy)                                         # |v| in every cell
    with np.errstate(divide="ignore", invalid="ignore"):             # cells with K = 0 are fine
        peclet = np.where(K > 0, speed * min(dx, dy) / K, 0.0)       # cell Peclet number

    return {
        "subX": lx - 2 * Aw,                                         # -(C + 2Aw)
        "diagX": 4 + cx + 2 * (Aw + Ae),                             # 4 + 2Aw + 2Ae
        "supX": rx - 2 * Ae,                                         # (C - 2Ae)
        "subY": ly - 2 * As,                                         # same three in y
        "diagY": 4 + cy + 2 * (As + An),
        "supY": ry - 2 * An,
        "courant_max": float(speed.max() * dt / min(dx, dy)),        # accuracy check
        "peclet_max": float(peclet.max()),                           # wiggle check (keep < 2)
    }


def adi_step(U, co, LB, RB, BB, TB):
    """Advance U one time step with Peaceman-Rachford ADI. U is changed in place.

    Half-step 1 is implicit in x and explicit in y, so it is one tridiagonal
    system per grid row. Half-step 2 is implicit in y and explicit in x, so it is
    one system per column.

    co comes from build_adi_coefficients. LB, RB, BB, TB are the fixed (Dirichlet)
    values on the left, right, bottom and top edges.
    """
    # boundary conditions
    U[:, 0], U[:, -1] = LB, RB                                       # left and right edges
    U[0, :], U[-1, :] = BB, TB                                       # bottom and top edges
    U1 = U.copy()                                                    # holds the half-step result

    # half-step 1: right-hand side is the explicit y part (the "8 - diag" is 4 - 2As - 2An)
    rhs = (-co["subY"] * U[:-2, 1:-1]                                # south neighbour
           + (8 - co["diagY"]) * U[1:-1, 1:-1]                       # the node itself
           - co["supY"] * U[2:, 1:-1])                               # north neighbour
    rhs[:, 0] -= co["subX"][:, 0] * U[1:-1, 0]                       # known left edge -> RHS
    rhs[:, -1] -= co["supX"][:, -1] * U[1:-1, -1]                    # known right edge -> RHS
    # solve along x for every row (transposed so x is axis 0, as the solver expects)
    U1[1:-1, 1:-1] = TDMAsolver_batch(co["subX"].T, co["diagX"].T, co["supX"].T, rhs.T).T

    # half-step 2: right-hand side is the explicit x part, using the half-step result
    rhs = (-co["subX"] * U1[1:-1, :-2]                               # west neighbour
           + (8 - co["diagX"]) * U1[1:-1, 1:-1]                      # the node itself
           - co["supX"] * U1[1:-1, 2:])                              # east neighbour
    rhs[0, :] -= co["subY"][0, :] * U1[0, 1:-1]                      # known bottom edge -> RHS
    rhs[-1, :] -= co["supY"][-1, :] * U1[-1, 1:-1]                   # known top edge -> RHS
    # solve along y for every column (y is already axis 0)
    U[1:-1, 1:-1] = TDMAsolver_batch(co["subY"], co["diagY"], co["supY"], rhs)
    return U                                                         # also returned for convenience
