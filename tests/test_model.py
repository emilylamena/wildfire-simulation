"""Tests of the fire model (fire_model.py) and its inputs (landscape.py)."""
import numpy as np
import pytest

from wildfire_sim import FireModel, FireParams, PRESETS, VEG_PRESETS, make_preset, make_vegetation
from wildfire_sim.fire_model import combustion_step
from wildfire_sim.landscape import parse_dem_text, parse_veg_text, sample_dem_text, terrain_gradient


def run(terrain, veg, steps=600, **params):
    """Light a fire in the middle of a 1.5 km map and run it for `steps` seconds."""
    L = make_preset(terrain, 1500.0, 96)
    m = FireModel(L, make_vegetation(veg, L)[0], FireParams(**params))
    m.ignite_preset("Center point")
    m.step(steps)
    return m


def test_combustion_burns_fuel_to_zero_and_releases_H_times_F0():
    phi, F = np.array([[400.0, 100.0]]), np.array([[0.5, 0.5]])   # one hot cell, one cold cell
    for _ in range(20):
        combustion_step(phi, F, 0.01, 1000.0, 300.0, 20.0, 0.0, 10.0)   # no cooling (lam = 0)
    assert F[0, 0] == 0.0 and F[0, 1] == 0.5                      # only the hot cell burned
    assert phi[0, 0] == pytest.approx(400.0 + 1000.0 * 0.5)       # it gained H * F0


def test_centered_slope_is_exact_for_a_plane():
    x, y = np.arange(20) * 10.0, np.arange(15) * 5.0
    X, Y = np.meshgrid(x, y)
    dzdx, dzdy = terrain_gradient(0.3 * X - 0.2 * Y + 7, 10.0, 5.0)  # tilted plane
    np.testing.assert_allclose(dzdx, 0.3)                         # exact slope everywhere
    np.testing.assert_allclose(dzdy, -0.2)


@pytest.mark.parametrize("name", PRESETS)
def test_every_terrain_and_vegetation_preset_builds(name):
    L = make_preset(name, 1200.0, 64)
    for vp in VEG_PRESETS:
        assert make_vegetation(vp, L)[0].shape == L.shape


def test_fire_spreads_and_leaves_charred_cells():
    m = run("Flat plain", "Uniform shrub / brush", wind_speed=0.0)
    assert m.burned_area > 5e4 and (m.F >= 0).all()               # > 5 ha burned, no negative fuel


def test_wind_pushes_fire_downwind():
    m = run("Flat plain", "Uniform shrub / brush", wind_speed=12.0, wind_dir=270.0)   # from the west
    xs, xc = np.nonzero(m.burned_mask)[1] * m.dx, 0.5 * m.x[-1]  # burned x positions, centre
    assert xs.max() - xc > 1.5 * (xc - xs.min())                  # went further east than west


def test_fire_runs_faster_uphill():
    L = make_preset("Steep mountain ridge", 1500.0, 96)           # ridge crest to the east
    m = FireModel(L, np.full(L.shape, 4, np.int16), FireParams(wind_speed=0.0))
    x0 = 0.45 * m.x[-1]                                           # light it on the west slope
    m.ignite(x0, 0.5 * m.y[-1])
    m.step(500)
    bx = np.nonzero(m.burned_mask[m.phi.shape[0] // 2])[0] * m.dx   # burned x on the middle row
    assert bx.max() - x0 > 1.3 * (x0 - bx.min())                  # uphill run beats downhill


def test_wide_firebreak_holds_without_wind():
    L = make_preset("Flat plain", 1500.0, 96)
    veg = np.full(L.shape, 4, np.int16)
    veg[:, 58:66] = 2                                             # ~126 m strip with no fuel
    m = FireModel(L, veg, FireParams(wind_speed=0.0))
    m.ignite_preset("Center point")
    m.step(1500)
    assert not m.burned_mask[:, 58:].any()                        # nothing burned past the strip


def test_file_uploads():
    L = parse_dem_text(sample_dem_text(n=50, cellsize=20.0), n_max=64)
    assert L.z.shape == (64, 64) and L.z[:16].mean() > L.z[-16:].mean()   # first file row = north
    text = "\n".join(" ".join(str((i + j) % 10) for j in range(10)) for i in range(10))
    g = parse_veg_text(text, (20, 20))
    assert g.shape == (20, 20) and g.max() <= 9
