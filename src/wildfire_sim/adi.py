"""2-D convection-diffusion solver: Alternating Direction Implicit (ADI) + Thomas.

This generalises ``Solve_2D_Convection_Diffusion_homogeneous_Thomas`` from
GPGN436/536 Module 05 to coefficients that vary from cell to cell:

    dphi/dt + vx dphi/dx + vy dphi/dy = d/dx(K dphi/dx) + d/dy(K dphi/dy)

with K = K(x, y), vx = vx(x, y), vy = vy(x, y).

Discretisation (same as Module 05, Peaceman-Rachford ADI, scaled by 4):

    half-step 1 : implicit in x, explicit in y   (U  -> U1)
    half-step 2 : implicit in y, explicit in x   (U1 -> U )

With A = K dt/dx^2 and C = v dt/dx, the Module 05 x-implicit operator is

    -(C+2A) U*[i-1] + 4(1+A) U*[i] + (C-2A) U*[i+1]

For a variable diffusivity we use the conservative face-averaged form,
K[i+1/2] = (K[i]+K[i+1])/2, so the west/east diffusion numbers Aw, Ae differ:

    sub  = l - 2 Aw          (coefficient of U[i-1])
    diag = 4 + c + 2(Aw+Ae)  (coefficient of U[i]  )
    sup  = r - 2 Ae          (coefficient of U[i+1])

where (l, c, r) is the convection stencil:

    centered (Module 05 default) : l = -C,     c = 0,          r = C
    upwind   (optional toggle)   : l = -2C+,   c = 2C+ - 2C-,  r = 2C-
                                   with C+ = max(C,0), C- = min(C,0)

The explicit side of the other direction is (-sub, 8-diag, -sup), which
reproduces Module 05 exactly when K and v are constant.

Index convention: arrays are U[iy, ix] (rows = y, columns = x), so that
``imshow(U, origin='lower')`` puts x on the horizontal axis. (Module 05 stores
U[ix, iy], which is why its 2-D plots show x on the vertical axis.)
"""
from dataclasses import dataclass

import numpy as np

from .thomas import TDMAsolver_batch


@dataclass
class ADICoefficients:
    """Tridiagonal coefficients at interior nodes, shape (ny-2, nx-2).

    The x-direction arrays are also stored transposed (contiguous) because the
    batched Thomas solver expects the implicit direction on axis 0.
    """
    subX: np.ndarray
    diagX: np.ndarray
    supX: np.ndarray
    subY: np.ndarray
    diagY: np.ndarray
    supY: np.ndarray
    subX_T: np.ndarray
    diagX_T: np.ndarray
    supX_T: np.ndarray
    courant_max: float   # max |v| dt / dx           [-]
    peclet_max: float    # max |v| dx / K (cell)     [-]


def _convection_stencil(C, scheme):
    if scheme == "upwind":
        Cp = np.maximum(C, 0.0)
        Cm = np.minimum(C, 0.0)
        return -2.0 * Cp, 2.0 * Cp - 2.0 * Cm, 2.0 * Cm
    # centered (Module 05)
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

    ## . . Face-averaged diffusivities at interior nodes
    Kc = K[1:-1, 1:-1]
    Kw = 0.5 * (Kc + K[1:-1, :-2])
    Ke = 0.5 * (Kc + K[1:-1, 2:])
    Ks = 0.5 * (Kc + K[:-2, 1:-1])
    Kn = 0.5 * (Kc + K[2:, 1:-1])

    ## . . Diffusivity numbers (alpha) and Courant numbers (C)
    AXw, AXe = Kw * dt / (dx * dx), Ke * dt / (dx * dx)
    AYs, AYn = Ks * dt / (dy * dy), Kn * dt / (dy * dy)
    CX = vx[1:-1, 1:-1] * dt / dx
    CY = vy[1:-1, 1:-1] * dt / dy

    ## . . Set up coefficients in X
    lx, cxc, rx = _convection_stencil(CX, scheme)
    subX = lx - 2 * AXw
    diagX = 4 + cxc + 2 * (AXw + AXe)
    supX = rx - 2 * AXe

    ## . . Set up coefficients in Y
    ly, cyc, ry = _convection_stencil(CY, scheme)
    subY = ly - 2 * AYs
    diagY = 4 + cyc + 2 * (AYs + AYn)
    supY = ry - 2 * AYn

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
    '''Advance U one full time step with Peaceman-Rachford ADI.
    input:
        U  : solution at step n, array (ny, nx); updated in place
        co : ADICoefficients from build_adi_coefficients
        LB, RB, BB, TB : Dirichlet values on the left (x=xmin), right (x=xmax),
                         bottom (y=ymin) and top (y=ymax) boundaries
    output:
        U  : solution at step n+1
    '''
    ## . . Enforce boundary condition
    U[:, 0] = LB
    U[:, -1] = RB
    U[0, :] = BB
    U[-1, :] = TB
    U1 = U.copy()

    ## . . Solve first for update in x direction (explicit in y)
    rhs = (-co.subY * U[:-2, 1:-1]
           + (8 - co.diagY) * U[1:-1, 1:-1]
           - co.supY * U[2:, 1:-1])
    rhs[:, 0] -= co.subX[:, 0] * U[1:-1, 0]      # left  boundary term
    rhs[:, -1] -= co.supX[:, -1] * U[1:-1, -1]   # right boundary term
    U1[1:-1, 1:-1] = TDMAsolver_batch(co.subX_T, co.diagX_T, co.supX_T,
                                      np.ascontiguousarray(rhs.T)).T

    ## . . Solve second for update in y direction (explicit in x)
    rhs = (-co.subX * U1[1:-1, :-2]
           + (8 - co.diagX) * U1[1:-1, 1:-1]
           - co.supX * U1[1:-1, 2:])
    rhs[0, :] -= co.subY[0, :] * U1[0, 1:-1]     # bottom boundary term
    rhs[-1, :] -= co.supY[-1, :] * U1[-1, 1:-1]  # top    boundary term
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
        TDMAsolver_batch
    '''
    if np.ndim(K) == 0 and np.ndim(vx) == 0 and np.ndim(vy) == 0:
        K = np.full(U.shape, float(K))
    co = build_adi_coefficients(K, vx, vy, dx, dy, dt, scheme)
    return adi_step(U, co, LB, RB, BB, TB)
