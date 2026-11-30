"""Module 05's 2-D solver, copied so the tests can compare against it.

The algorithm is unchanged from the course notebook (it stores U[ix, iy]); only the
comments are added.
"""
import numpy as np

from wildfire_sim.solver import TDMAsolver


def Solve_2D_Convection_Diffusion_homogeneous_Thomas(U, K, vx, vy, dx, dy, dt, LB, RB, BB, TB):
    nx, ny = np.size(U, 0), np.size(U, 1)              # grid size
    U1 = np.zeros((nx, ny))                            # half-step solution
    U[0, :] = TB                                       # boundary values on U
    U[-1, :] = BB
    U[:, 0] = LB
    U[:, -1] = RB
    U1[0, :] = TB                                      # and on U1
    U1[-1, :] = BB
    U1[:, 0] = LB
    U1[:, -1] = RB
    AX = K * dt / (dx * dx)                            # diffusion numbers
    AY = K * dt / (dy * dy)
    CX = vx * dt / dx                                  # Courant numbers
    CY = vy * dt / dy
    ax = -(CX + 2 * AX) * np.ones(nx - 2)              # x-system: sub-diagonal
    bx = 4 * (1 + AX) * np.ones(nx - 2)                # diagonal
    cx = (CX - 2 * AX) * np.ones(nx - 2)               # super-diagonal
    ay = -(CY + 2 * AY) * np.ones(ny - 2)              # y-system, same pattern
    by = 4 * (1 + AY) * np.ones(ny - 2)
    cy = (CY - 2 * AY) * np.ones(ny - 2)
    dxv = np.zeros((nx - 2))                           # right-hand sides
    dyv = np.zeros((ny - 2))
    for iy in range(1, ny - 1):                        # half-step 1: one solve per iy
        dxv[:] = (-(CY - 2 * AY) * U[1:nx - 1, iy + 1]
                  + 4 * (1 - AY) * U[1:nx - 1, iy]
                  + (CY + 2 * AY) * U[1:nx - 1, iy - 1])
        dxv[0] += +(CY + 2 * AY) * U[0, iy]            # boundary terms
        dxv[nx - 3] += -(CY - 2 * AY) * U[nx - 1, iy]
        U1[1:nx - 1, iy] = TDMAsolver(ax, bx, cx, dxv)
    for ix in range(1, nx - 1):                        # half-step 2: one solve per ix
        dyv[:] = (-(CX - 2 * AX) * U1[ix + 1, 1:ny - 1]
                  + 4 * (1 - AX) * U1[ix, 1:ny - 1]
                  + (CX + 2 * AX) * U1[ix - 1, 1:ny - 1])
        dyv[0] += +(CX + 2 * AX) * U[ix, 0]            # boundary terms
        dyv[ny - 3] += -(CX - 2 * AX) * U[ix, ny - 1]
        U[ix, 1:ny - 1] = TDMAsolver(ay, by, cy, dyv)
    return U
