import numpy as np
import pytest

from wildfire_sim import (FireModel, FireParams, PRESETS, VEG_PRESETS, make_preset,
                          make_vegetation, parse_dem_text, parse_veg_text, terrain_gradient)
from wildfire_sim.terrain import sample_dem_text


def _run(landscape, veg_preset, steps=600, **kw):
    L = make_preset(landscape, 1500.0, 96)
    veg, _ = make_vegetation(veg_preset, L)
    m = FireModel(L, veg, FireParams(**kw))
    m.ignite_preset("Center point")
    m.step(steps)
    return m


def test_centered_gradient_is_exact_for_plane():
    x = np.arange(20) * 10.0
    y = np.arange(15) * 5.0
    X, Y = np.meshgrid(x, y)
    dzdx, dzdy = terrain_gradient(0.3 * X - 0.2 * Y + 7, 10.0, 5.0)
    np.testing.assert_allclose(dzdx, 0.3)
    np.testing.assert_allclose(dzdy, -0.2)


@pytest.mark.parametrize("name", PRESETS)
def test_presets_build(name):
    L = make_preset(name, 1200.0, 64)
    assert L.z.shape == (64, 64) and np.isfinite(L.z).all()
    for vp in VEG_PRESETS:
        veg, _ = make_vegetation(vp, L)
        assert veg.shape == L.z.shape


def test_fire_spreads_and_burns_out():
    m = _run("Flat plain", "Uniform shrub / brush", wind_speed=0.0)
    assert m.burned_area > 5e4                 # > 5 ha after 10 min
    assert m.burned_mask.sum() > 0
    assert (m.F >= 0).all()


def test_wind_pushes_fire_downwind():
    m = _run("Flat plain", "Uniform shrub / brush", wind_speed=12.0, wind_dir=270.0)  # from W
    xs = np.nonzero(m.burned_mask)[1] * m.dx
    xc = 0.5 * m.x[-1]
    assert (xs.max() - xc) > 1.5 * (xc - xs.min())


def test_fire_runs_faster_uphill():
    L = make_preset("Steep mountain ridge", 1500.0, 96)
    veg = np.full(L.shape, 4, np.int16)
    m = FireModel(L, veg, FireParams(wind_speed=0.0))
    m.ignite(0.45 * m.x[-1], 0.5 * m.y[-1])     # on the western slope, ridge to the east
    m.step(500)
    iy = m.phi.shape[0] // 2
    burned_x = np.nonzero(m.burned_mask[iy])[0] * m.dx
    x0 = 0.45 * m.x[-1]
    assert (burned_x.max() - x0) > 1.3 * (x0 - burned_x.min())


def test_barren_cells_never_burn():
    L = make_preset("Flat plain", 1500.0, 96)
    veg = np.full(L.shape, 4, np.int16)
    veg[:, 60:64] = 2                           # 4-cell road (~63 m) firebreak
    m = FireModel(L, veg, FireParams(wind_speed=0.0))
    m.ignite_preset("Center point")
    m.step(1500)
    assert not m.burned_mask[:, 60:64].any()
    assert m.burned_mask[:, 64:].sum() == 0     # wide break holds without wind


def test_dem_upload_roundtrip():
    L = parse_dem_text(sample_dem_text(n=50, cellsize=20.0), n_max=64)
    assert L.z.shape == (64, 64)
    assert L.dx == pytest.approx(49 * 20.0 / 63)
    # first data row is north: the sample's E-W ridge sits in the south quarter
    assert L.z[: 16].mean() > L.z[-16:].mean()


def test_plain_text_dem_and_veg_grid():
    txt = "\n".join(",".join(str(100 + i + j) for j in range(10)) for i in range(8))
    L = parse_dem_text(txt, default_cellsize=30.0, n_max=40)
    assert L.z.shape[1] == 40
    vt = "\n".join(" ".join(str((i + j) % 10) for j in range(10)) for i in range(10))
    g = parse_veg_text(vt, (20, 20))
    assert g.shape == (20, 20) and g.max() <= 9


def test_large_dt_still_stable():
    m = _run("Rolling hills", "Mixed (terrain-derived)", steps=150, dt=4.0, wind_speed=15.0)
    assert np.isfinite(m.phi).all() and m.phi.max() < 1e4
