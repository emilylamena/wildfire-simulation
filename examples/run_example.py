"""Working example: run the fire model without the app.

    python examples/run_example.py     # prints results and saves examples/example_result.png

Two cases on a 1.5 km x 1.5 km, 128 x 128 grid (dx = 11.8 m, dt = 1 s), using the
same code as the app. The expected output is in examples/expected_output.txt and
tests/test_example.py checks it.

  A. wind-driven grass fire: flat, uniform grass, 10 m/s wind from the west,
     north-south ignition line near the west edge, 10 minutes
  B. uphill run: steep north-south ridge, uniform shrub, no wind, lit on the
     western slope, 20 minutes
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                 # the examples/ folder
sys.path.insert(0, os.path.join(HERE, "..", "src"))               # works without pip install -e .

from wildfire_sim import FireModel, FireParams, hillshade, make_preset, make_vegetation  # noqa: E402


def case_A():
    L = make_preset("Flat plain", width_m=1500.0, n=128)          # flat ground
    veg, _ = make_vegetation("Uniform grass", L)                  # grass everywhere
    m = FireModel(L, veg, FireParams(wind_speed=10.0, wind_dir=270.0))   # 10 m/s from the west
    m.ignite_preset("West line (N-S)")                            # line fire at x = 225 m
    return m.run(600.0)                                           # 10 minutes


def case_B():
    L = make_preset("Steep mountain ridge", width_m=1500.0, n=128)   # crest at x ~ 930 m
    veg, _ = make_vegetation("Uniform shrub / brush", L)          # shrub everywhere
    m = FireModel(L, veg, FireParams(wind_speed=0.0))             # no wind, slope only
    m.ignite_preset("Center point")                               # x = 750 m, on the west slope
    return m.run(1200.0)                                          # 20 minutes


def front_extent(m):
    """West-most and east-most burned (or burning) x along the middle row [m]."""
    row = m.phi.shape[0] // 2                                     # middle row
    b = np.nonzero((m.burned_mask | m.burning_mask)[row])[0] * m.dx   # x of affected cells
    return float(b.min()), float(b.max())


def main(make_plot=True):
    results = {}
    for name, case, x_ign in (("A: wind-driven grass fire", case_A, 0.15 * 1500),
                              ("B: uphill run on a ridge", case_B, 0.5 * 1500)):
        m = case()                                                # run the simulation
        west, east = front_extent(m)                              # where the fire got to
        s = m.summary()                                           # burned area etc.
        results[name] = dict(burned_ha=s["burned area [ha]"],
                             east_run_m=east - x_ign, west_run_m=x_ign - west,
                             max_T=s["max temperature [degC]"], model=m)
        print(name)
        print(f"  simulated time          {s['t [s]']:.0f} s")
        print(f"  burned area             {s['burned area [m^2]']:,.0f} m^2 = "
              f"{s['burned area [ha]']:.1f} ha = {s['burned area [acres]']:.0f} acres")
        print(f"  actively burning        {s['actively burning [m^2]']:,.0f} m^2")
        print(f"  front run east / west   {east - x_ign:.0f} m / {x_ign - west:.0f} m "
              f"(from the ignition point, middle row)")
        print(f"  max temperature         {s['max temperature [degC]']:.0f} degC")
        print(f"  max Courant / Peclet    {s['max Courant [-]']:.3f} / {s['max cell Peclet [-]']:.2f}")

    if make_plot:
        import matplotlib
        matplotlib.use("Agg")                                     # save to file, no window
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
        fig.subplots_adjust(wspace=0.3)
        for ax, (name, r) in zip(axs, results.items()):
            m = r["model"]
            ext = [0, m.x[-1], 0, m.y[-1]]                        # map extent [m]
            ax.imshow(hillshade(m.landscape.z, m.dx, m.dy), origin="lower", extent=ext,
                      cmap="gray", vmin=-0.3, vmax=1)             # terrain shading
            ax.imshow(np.where(m.burned_mask, 1.0, np.nan), origin="lower", extent=ext,
                      cmap="Greys", vmin=0, vmax=1.2, alpha=0.85)  # charred cells in black
            im = ax.imshow(np.ma.masked_less(m.phi, 60), origin="lower", extent=ext,
                           cmap="inferno", vmin=60, vmax=1200)    # hot cells
            ax.set_title(f"{name}\nt = {m.t:.0f} s, burned {r['burned_ha']:.1f} ha", fontsize=10)
            ax.set_xlabel("Easting x [m]")
            ax.set_ylabel("Northing y [m]")
        fig.colorbar(im, ax=axs, label="Temperature φ [°C]", shrink=0.85)
        out = os.path.join(HERE, "example_result.png")
        fig.savefig(out, dpi=110, bbox_inches="tight")
        print("figure written to examples/example_result.png")
    return results


if __name__ == "__main__":
    main()
