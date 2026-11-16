"""Verbatim copy of the Module 05 2-D solver (index convention U[ix, iy]),
used only as a reference in the tests."""
import numpy as np

from wildfire_sim.thomas import TDMAsolver


def Solve_2D_Convection_Diffusion_homogeneous_Thomas(U, K, vx, vy, dx, dy, dt, LB, RB, BB, TB):
    nx, ny = np.size(U, 0), np.size(U, 1)
    U1 = np.zeros((nx, ny))
    U[0, :] = TB
    U[-1, :] = BB
    U[:, 0] = LB
    U[:, -1] = RB
    U1[0, :] = TB
    U1[-1, :] = BB
    U1[:, 0] = LB
    U1[:, -1] = RB
    AX = K * dt / (dx * dx)
    AY = K * dt / (dy * dy)
    CX = vx * dt / dx
    CY = vy * dt / dy
    ax = -(CX + 2 * AX) * np.ones(nx - 2)
    bx = 4 * (1 + AX) * np.ones(nx - 2)
    cx = (CX - 2 * AX) * np.ones(nx - 2)
    ay = -(CY + 2 * AY) * np.ones(ny - 2)
    by = 4 * (1 + AY) * np.ones(ny - 2)
    cy = (CY - 2 * AY) * np.ones(ny - 2)
    dxv = np.zeros((nx - 2))
    dyv = np.zeros((ny - 2))
    for iy in range(1, ny - 1):
        dxv[:] = (-(CY - 2 * AY) * U[1:nx - 1, iy + 1]
                  + 4 * (1 - AY) * U[1:nx - 1, iy]
                  + (CY + 2 * AY) * U[1:nx - 1, iy - 1])
        dxv[0] += +(CY + 2 * AY) * U[0, iy]
        dxv[nx - 3] += -(CY - 2 * AY) * U[nx - 1, iy]
        U1[1:nx - 1, iy] = TDMAsolver(ax, bx, cx, dxv)
    for ix in range(1, nx - 1):
        dyv[:] = (-(CX - 2 * AX) * U1[ix + 1, 1:ny - 1]
                  + 4 * (1 - AX) * U1[ix, 1:ny - 1]
                  + (CX + 2 * AX) * U1[ix - 1, 1:ny - 1])
        dyv[0] += +(CX + 2 * AX) * U[ix, 0]
        dyv[ny - 3] += -(CX - 2 * AX) * U[ix, ny - 1]
        U[ix, 1:ny - 1] = TDMAsolver(ay, by, cy, dyv)
    return U
