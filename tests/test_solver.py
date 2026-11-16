import numpy as np
import pytest

from wildfire_sim.adi import Solve_2D_Convection_Diffusion_variable_Thomas, build_adi_coefficients, adi_step
from wildfire_sim.combustion import combustion_step
from wildfire_sim.thomas import TDMAsolver, TDMAsolver_batch

from module05_reference import Solve_2D_Convection_Diffusion_homogeneous_Thomas


def test_batched_thomas_matches_module05():
    rng = np.random.default_rng(0)
    N, M = 40, 7
    a = rng.uniform(-1, 0, (N, M))
    c = rng.uniform(-1, 0, (N, M))
    b = 3 + rng.uniform(0, 1, (N, M))          # diagonally dominant
    d = rng.standard_normal((N, M))
    xb = TDMAsolver_batch(a, b, c, d)
    for j in range(M):
        np.testing.assert_allclose(xb[:, j], TDMAsolver(a[:, j], b[:, j], c[:, j], d[:, j]),
                                   rtol=1e-12, atol=1e-12)
        A = np.diag(b[:, j]) + np.diag(a[1:, j], -1) + np.diag(c[:-1, j], 1)
        np.testing.assert_allclose(A @ xb[:, j], d[:, j], atol=1e-10)


@pytest.mark.parametrize("vx,vy", [(0.0, 0.0), (-0.1, -0.1), (0.3, -0.05)])
def test_variable_adi_reproduces_module05_for_constant_coefficients(vx, vy):
    """Module 05's own test case (Gaussian, K = 0.01, dt = 0.0125)."""
    nx = ny = 41
    xx = np.linspace(0, 1, nx)
    yy = np.linspace(0, 1, ny)
    dx, dy = xx[1] - xx[0], yy[1] - yy[0]
    X, Y = np.meshgrid(xx, yy, indexing="ij")              # module convention U[ix, iy]
    U_mod = np.exp(-(X - 0.5) ** 2 / 0.01 - (Y - 0.5) ** 2 / 0.01)
    U_new = U_mod.T.copy()                                 # our convention U[iy, ix]
    K, dt = 0.01, 0.0125
    for _ in range(40):
        U_mod = Solve_2D_Convection_Diffusion_homogeneous_Thomas(U_mod, K, vx, vy, dx, dy, dt,
                                                                 0, 0, 0, 0)
        U_new = Solve_2D_Convection_Diffusion_variable_Thomas(U_new, K, vx, vy, dx, dy, dt,
                                                              0, 0, 0, 0)
    np.testing.assert_allclose(U_new, U_mod.T, atol=1e-12)


def test_pure_diffusion_matches_analytic_gaussian():
    n, L = 121, 600.0
    x = np.linspace(-L / 2, L / 2, n)
    d = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    K, s0, dt, nt = 5.0, 25.0, 1.0, 200
    U = np.exp(-(X ** 2 + Y ** 2) / (2 * s0 ** 2))
    co = build_adi_coefficients(np.full(U.shape, K), 0.0, 0.0, d, d, dt)
    for _ in range(nt):
        adi_step(U, co, 0, 0, 0, 0)
    s2 = s0 ** 2 + 2 * K * nt * dt
    exact = s0 ** 2 / s2 * np.exp(-(X ** 2 + Y ** 2) / (2 * s2))
    assert np.max(np.abs(U - exact)) < 2e-3


def test_upwind_is_monotone_for_high_peclet():
    n = 81
    U = np.zeros((n, n))
    U[35:45, 35:45] = 1.0
    co = build_adi_coefficients(np.full(U.shape, 0.01), 1.0, 0.5, 1.0, 1.0, 0.5, "upwind")
    assert co.peclet_max > 2
    for _ in range(30):
        adi_step(U, co, 0, 0, 0, 0)
    assert U.min() > -1e-12 and U.max() <= 1.0 + 1e-12


def test_combustion_consumes_fuel_to_zero_and_releases_heat():
    phi = np.array([[400.0, 100.0]])
    F = np.array([[0.5, 0.5]])
    H, r, dt = 1000.0, 0.01, 10.0
    total = 0.0
    for _ in range(20):
        Q = combustion_step(phi, F, r, H, 300.0, 20.0, 0.0, dt)
        total += Q.sum() * dt
    assert F[0, 0] == 0.0                     # burned out exactly
    assert F[0, 1] == 0.5                     # below ignition: untouched
    assert total == pytest.approx(H * 0.5)    # heat released = H * F0
    assert phi[0, 0] == pytest.approx(400.0 + H * 0.5)
