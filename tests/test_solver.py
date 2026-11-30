"""Tests of the numerical method in src/wildfire_sim/solver.py."""
import numpy as np

from wildfire_sim.solver import TDMAsolver, TDMAsolver_batch, adi_step, build_adi_coefficients
from module05_reference import Solve_2D_Convection_Diffusion_homogeneous_Thomas


def test_thomas_solves_a_tridiagonal_system():
    rng = np.random.default_rng(0)                                # same random numbers every run
    N, M = 40, 7                                                  # 7 systems of 40 equations
    a, c = rng.uniform(-1, 0, (N, M)), rng.uniform(-1, 0, (N, M))   # off-diagonals
    b, d = 3 + rng.uniform(0, 1, (N, M)), rng.standard_normal((N, M))   # diagonal (dominant), RHS
    x = TDMAsolver_batch(a, b, c, d)                              # solve all 7 at once
    for j in range(M):
        A = np.diag(b[:, j]) + np.diag(a[1:, j], -1) + np.diag(c[:-1, j], 1)   # full matrix
        np.testing.assert_allclose(A @ x[:, j], d[:, j], atol=1e-10)          # A x = d
        np.testing.assert_allclose(x[:, j], TDMAsolver(a[:, j], b[:, j], c[:, j], d[:, j]))  # = Module 05


def test_same_as_module05_for_constant_coefficients():
    n = 41
    xx = np.linspace(0, 1, n)                                     # unit square
    X, Y = np.meshgrid(xx, xx, indexing="ij")                     # Module 05 stores U[ix, iy]
    U_mod = np.exp(-(X - 0.5)**2 / 0.01 - (Y - 0.5)**2 / 0.01)    # Gaussian start
    U_new = U_mod.T.copy()                                        # we store U[iy, ix]
    co = build_adi_coefficients(np.full(U_new.shape, 0.01), 0.3, -0.05, xx[1], xx[1], 0.0125)
    for _ in range(40):
        U_mod = Solve_2D_Convection_Diffusion_homogeneous_Thomas(U_mod, 0.01, 0.3, -0.05,
                                                                 xx[1], xx[1], 0.0125, 0, 0, 0, 0)
        adi_step(U_new, co, 0, 0, 0, 0)
    np.testing.assert_allclose(U_new, U_mod.T, atol=1e-12)        # identical to round-off


def test_diffusion_matches_exact_gaussian():
    x = np.linspace(-300, 300, 121)                               # 5 m grid
    X, Y = np.meshgrid(x, x)
    K, s0 = 5.0, 25.0                                             # diffusivity, starting width
    U = np.exp(-(X**2 + Y**2) / (2 * s0**2))                      # Gaussian start
    co = build_adi_coefficients(np.full(U.shape, K), 0.0, 0.0, x[1] - x[0], x[1] - x[0], 1.0)
    for _ in range(200):                                          # 200 s
        adi_step(U, co, 0, 0, 0, 0)
    s2 = s0**2 + 2 * K * 200                                      # exact width^2 at 200 s
    exact = s0**2 / s2 * np.exp(-(X**2 + Y**2) / (2 * s2))
    assert np.abs(U - exact).max() < 2e-3


def test_upwind_has_no_wiggles():
    U = np.zeros((81, 81))
    U[35:45, 35:45] = 1.0                                         # sharp square, hard for convection
    co = build_adi_coefficients(np.full(U.shape, 0.01), 1.0, 0.5, 1.0, 1.0, 0.5, "upwind")  # Peclet = 100
    for _ in range(30):
        adi_step(U, co, 0, 0, 0, 0)
    assert U.min() > -1e-12 and U.max() <= 1.0 + 1e-12            # no under- or overshoot
