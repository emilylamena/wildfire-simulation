r"""2-D convection-diffusion solver: Alternating Direction Implicit (ADI) + Thomas.

This module solves the TRANSPORT part of the wildfire model,

    dphi/dt + vx dphi/dx + vy dphi/dy = d/dx(K dphi/dx) + d/dy(K dphi/dy)      (1)

for temperature phi(x, y, t) [degC], where K(x, y) [m^2/s] is the thermal
diffusivity and (vx, vy)(x, y) [m/s] is the convection (advection) velocity.
It generalises ``Solve_2D_Convection_Diffusion_homogeneous_Thomas`` from
GPGN436/536 Module 05, which assumed constant K, vx and vy, to coefficients
that change from cell to cell (fuel type, terrain slope).

This is a PARABOLIC PDE: information diffuses in all directions, and the
convection term only shifts and tilts the solution.

==============================================================================
STEP 1: Split the right-hand side into an x part and a y part
==============================================================================
Write (1) as  dphi/dt = Lx(phi) + Ly(phi)  with

    Lx(phi) = d/dx(K dphi/dx) - vx dphi/dx       (everything with x-derivatives)
    Ly(phi) = d/dy(K dphi/dy) - vy dphi/dy       (everything with y-derivatives)

==============================================================================
STEP 2: Peaceman-Rachford ADI time stepping (as in Module 05)
==============================================================================
A fully implicit 2-D step would need one big (nx*ny) x (nx*ny) sparse solve.
ADI avoids that by splitting the step dt into two half-steps, each implicit in
ONE direction only:

  half-step 1 (n -> *):    (phi* - phi^n) / (dt/2) = Lx(phi*)  + Ly(phi^n)
  half-step 2 (* -> n+1):  (phi^{n+1} - phi*) / (dt/2) = Lx(phi*) + Ly(phi^{n+1})

In half-step 1 only the x-neighbours are unknown, so each grid ROW is an
independent tridiagonal system. In half-step 2 each grid COLUMN is one. The
scheme is unconditionally stable for diffusion and second-order accurate in
time and space (for smooth, constant-coefficient problems).

==============================================================================
STEP 3: Finite differences (node i, spacing dx)
==============================================================================
  Diffusion, conservative form with face diffusivities K_{i+-1/2}:
      d/dx(K dphi/dx) ~ [K_e (phi_{i+1} - phi_i) - K_w (phi_i - phi_{i-1})] / dx^2
      K_e = (K_i + K_{i+1})/2 ,   K_w = (K_i + K_{i-1})/2
  Convection, centered (Module 05):
      vx dphi/dx ~ vx (phi_{i+1} - phi_{i-1}) / (2 dx)

Multiply half-step 1 by 4 (as in Module 05, to clear the fractions), and
define the dimensionless numbers

      Aw = K_w dt / dx^2 , Ae = K_e dt / dx^2      (diffusion numbers, "alpha")
      C  = vx dt / dx                              (Courant number)

The implicit (left-hand) side of half-step 1 becomes, for every node i,

   -(C + 2 Aw) phi*_{i-1} + (4 + 2 Aw + 2 Ae) phi*_i + (C - 2 Ae) phi*_{i+1}
        \___ sub ___/        \_____ diag _____/        \___ sup ___/

which is Module 05's  -(C+2A), 4(1+A), (C-2A)  when Aw = Ae = A.
The explicit (right-hand) side uses the same numbers in the y direction with
the opposite sign:   -subY phi_{j-1} + (8 - diagY) phi_j - supY phi_{j+1}.

Optional upwind convection (toggle in the app): replace the centered stencil
(l, c, r) = (-C, 0, C) by (-2C+, 2C+ - 2C-, 2C-), with C+ = max(C, 0) and
C- = min(C, 0). It is first-order accurate but never oscillates.

==============================================================================
STEP 4: Boundary conditions
==============================================================================
Dirichlet on all four edges: phi = LB (x=xmin), RB (x=xmax), BB (y=ymin),
TB (y=ymax). Only interior nodes are unknowns. The known boundary value in
the first and last equation of each line is moved to the right-hand side:
    d[0]  -= sub[0]  * phi_boundary_left
    d[-1] -= sup[-1] * phi_boundary_right

==============================================================================
Numerical diagnostics
==============================================================================
  Courant number  C  = |v| dt / dx   -> accuracy of the convection term
  cell Peclet     Pe = |v| dx / K    -> with the centered scheme, Pe > 2 makes
     an off-diagonal coefficient change sign. The matrix loses diagonal
     dominance and the solution can develop small wiggles (over/undershoots).

Index convention: arrays are U[iy, ix] (rows = y, columns = x), so that
``imshow(U, origin='lower')`` puts x on the horizontal axis. (Module 05 stores
U[ix, iy], which is why its 2-D plots show x on the vertical axis.)
"""
from dataclasses import dataclass

import numpy as np

from .thomas import TDMAsolver_batch


@dataclass
class ADICoefficients:
    """Tridiagonal coefficients at the interior nodes, each of shape (ny-2, nx-2).

    They depend only on K, v, dx, dy and dt, so they are computed once and
    reused every time step (and rebuilt only when a slider changes).
    The x-direction arrays are also stored transposed (contiguous) because the
    batched Thomas solver wants the implicit direction on axis 0.
    """
    subX: np.ndarray     # coefficient of phi[i-1] in the x-implicit equations
    diagX: np.ndarray    # coefficient of phi[i]
    supX: np.ndarray     # coefficient of phi[i+1]
    subY: np.ndarray     # same three for the y-implicit equations
    diagY: np.ndarray
    supY: np.ndarray
    subX_T: np.ndarray
    diagX_T: np.ndarray
    supX_T: np.ndarray
    courant_max: float   # max |v| dt / dx           [-]
    peclet_max: float    # max |v| dx / K (cell)     [-]


def _convection_stencil(C, scheme):
    """Return the convection stencil (l, c, r): coefficients of phi[i-1],
    phi[i] and phi[i+1] for the term 4*(dt/2)*v*dphi/dx = 2 dt v dphi/dx."""
    if scheme == "upwind":
        # one-sided difference taken from the side the flow comes FROM
        Cp = np.maximum(C, 0.0)          # flow in +x: use phi_i - phi_{i-1}
        Cm = np.minimum(C, 0.0)          # flow in -x: use phi_{i+1} - phi_i
        return -2.0 * Cp, 2.0 * Cp - 2.0 * Cm, 2.0 * Cm
    # centered (Module 05):  C * (phi_{i+1} - phi_{i-1})
    return -C, np.zeros_like(C), C


def build_adi_coefficients(K, vx, vy, dx, dy, dt, scheme="centered"):
    '''Set up the ADI tridiagonal coefficients for variable K, vx, vy.
    input:
        K  : thermal diffusivity [m^2/s], scalar or array (ny, nx)
        vx : convection velocity in x-direction [m/s], scalar or array (ny, nx)
        vy : convection velocity in y-direction [m/s], scalar or array (ny, nx)
        dx, dy : spatial sampling [m]
        dt : temporal sampling [s]
        scheme : 'centered' (Module 05) or 'upwind'
    output:
        ADICoefficients
    '''
    shape = np.broadcast(np.asarray(K), np.asarray(vx), np.asarray(vy)).shape
    if len(shape) != 2:
        raise ValueError("At least one of K, vx, vy must be a 2-D (ny, nx) array")
    K = np.broadcast_to(np.asarray(K, dtype=float), shape)
    vx = np.broadcast_to(np.asarray(vx, dtype=float), shape)
    vy = np.broadcast_to(np.asarray(vy, dtype=float), shape)

    ## . . Face-averaged diffusivities at interior nodes (conservative form):
    ## . . Kw = K at the west face (i-1/2), Ke east (i+1/2), Ks south, Kn north
    Kc = K[1:-1, 1:-1]
    Kw = 0.5 * (Kc + K[1:-1, :-2])
    Ke = 0.5 * (Kc + K[1:-1, 2:])
    Ks = 0.5 * (Kc + K[:-2, 1:-1])
    Kn = 0.5 * (Kc + K[2:, 1:-1])

    ## . . Diffusivity numbers (alpha) and Courant numbers (C), as in Module 05
    AXw, AXe = Kw * dt / (dx * dx), Ke * dt / (dx * dx)
    AYs, AYn = Ks * dt / (dy * dy), Kn * dt / (dy * dy)
    CX = vx[1:-1, 1:-1] * dt / dx
    CY = vy[1:-1, 1:-1] * dt / dy

    ## . . Set up coefficients in X   (sub = l - 2Aw, diag = 4 + c + 2(Aw+Ae), sup = r - 2Ae)
    lx, cxc, rx = _convection_stencil(CX, scheme)
    subX = lx - 2 * AXw
    diagX = 4 + cxc + 2 * (AXw + AXe)
    supX = rx - 2 * AXe

    ## . . Set up coefficients in Y
    ly, cyc, ry = _convection_stencil(CY, scheme)
    subY = ly - 2 * AYs
    diagY = 4 + cyc + 2 * (AYs + AYn)
    supY = ry - 2 * AYn

    ## . . Diagnostics shown in the app
    speed = np.hypot(vx, vy)
    h = min(dx, dy)
    courant = float(speed.max() * dt / h)
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = np.where(K > 0, speed * h / K, 0.0)
    peclet = float(np.nanmax(pe)) if pe.size else 0.0

    return ADICoefficients(
        subX=subX, diagX=diagX, supX=supX,
        subY=np.ascontiguousarray(subY), diagY=np.ascontiguousarray(diagY),
        supY=np.ascontiguousarray(supY),
        subX_T=np.ascontiguousarray(subX.T), diagX_T=np.ascontiguousarray(diagX.T),
        supX_T=np.ascontiguousarray(supX.T),
        courant_max=courant, peclet_max=peclet,
    )


def adi_step(U, co, LB, RB, BB, TB):
    '''Advance U one full time step dt with Peaceman-Rachford ADI.
    input:
        U  : solution at step n, array (ny, nx); updated in place
        co : ADICoefficients from build_adi_coefficients
        LB, RB, BB, TB : Dirichlet values on the left (x=xmin), right (x=xmax),
                         bottom (y=ymin) and top (y=ymax) boundaries
    output:
        U  : solution at step n+1
    '''
    ## . . Enforce boundary condition (Dirichlet: fixed values on the edges)
    U[:, 0] = LB
    U[:, -1] = RB
    U[0, :] = BB
    U[-1, :] = TB
    U1 = U.copy()                     # will hold the half-step solution phi*

    ## . . HALF-STEP 1: implicit in x, explicit in y.
    ## . . Right-hand side for every interior node at once (vectorised over
    ## . . rows):  -subY*U[j-1] + (8-diagY)*U[j] - supY*U[j+1]
    rhs = (-co.subY * U[:-2, 1:-1]
           + (8 - co.diagY) * U[1:-1, 1:-1]
           - co.supY * U[2:, 1:-1])
    rhs[:, 0] -= co.subX[:, 0] * U[1:-1, 0]      # move known left  boundary value to RHS
    rhs[:, -1] -= co.supX[:, -1] * U[1:-1, -1]   # move known right boundary value to RHS
    ## . . One tridiagonal system per row (along x), all solved together
    U1[1:-1, 1:-1] = TDMAsolver_batch(co.subX_T, co.diagX_T, co.supX_T,
                                      np.ascontiguousarray(rhs.T)).T

    ## . . HALF-STEP 2: implicit in y, explicit in x (using phi* = U1)
    rhs = (-co.subX * U1[1:-1, :-2]
           + (8 - co.diagX) * U1[1:-1, 1:-1]
           - co.supX * U1[1:-1, 2:])
    rhs[0, :] -= co.subY[0, :] * U1[0, 1:-1]     # bottom boundary term
    rhs[-1, :] -= co.supY[-1, :] * U1[-1, 1:-1]  # top    boundary term
    ## . . One tridiagonal system per column (along y)
    U[1:-1, 1:-1] = TDMAsolver_batch(co.subY, co.diagY, co.supY, rhs)

    return U


def Solve_2D_Convection_Diffusion_variable_Thomas(U, K, vx, vy, dx, dy, dt,
                                                  LB, RB, BB, TB, scheme="centered"):
    '''Module 05-style one-call interface (rebuilds the coefficients every call).
    usage: U = Solve_2D_Convection_Diffusion_variable_Thomas(U,K,vx,vy,dx,dy,dt,LB,RB,BB,TB)
    input:
        U : heat solution at time step n, array (ny, nx)  -- note U[iy, ix]
        K : thermal diffusivity [m^2/s] (scalar or (ny, nx))
        vx, vy : convection velocities [m/s] (scalar or (ny, nx))
        dx, dy : spatial sampling [m];  dt : temporal sampling [s]
        LB, RB, BB, TB : Dirichlet boundary values
    output:
        U : heat solution at time step n+1
    depends on:
        build_adi_coefficients, adi_step, TDMAsolver_batch
    '''
    if np.ndim(K) == 0 and np.ndim(vx) == 0 and np.ndim(vy) == 0:
        K = np.full(U.shape, float(K))
    co = build_adi_coefficients(K, vx, vy, dx, dy, dt, scheme)
    return adi_step(U, co, LB, RB, BB, TB)
