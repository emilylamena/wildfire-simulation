"""Working example: run the wildfire simulation without the user interface.

    python examples/run_example.py            # prints results, writes examples/example_result.png

It runs two standard cases on a 1.5 km x 1.5 km, 128 x 128 grid
(dx = 11.8 m, dt = 1 s), using the same
`wildfire_sim` code as the web app. The expected output is in
examples/expected_output.txt, and tests/test_example.py checks it automatically.

  Case A - wind-driven grass fire: flat plain, uniform grass, 10 m/s westerly
           wind, N-S line ignition near the west edge; 10 min.
  Case B - uphill run: steep N-S ridge, uniform shrub, no wind, ignition on the
           western flank; 20 min.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))       # works without `pip install -e .`

from wildfire_sim import FireModel, FireParams, make_preset, make_vegetation, hillshade  # noqa: E402


def case_A():
    L = make_preset("Flat plain", width_m=1500.0, n=128)
    veg, _ = make_vegetation("Uniform grass", L)
    m = FireModel(L, veg, FireParams(wind_speed=10.0, wind_dir=270.0))
    m.ignite_preset("West line (N-S)")
    return m.run(600.0)


def case_B():
    L = make_preset("Steep mountain ridge", width_m=1500.0, n=128)
    veg, _ = make_vegetation("Uniform shrub / brush", L)
    m = FireModel(L, veg, FireParams(wind_speed=0.0))
    m.ignite_preset("Center point")
    return m.run(1200.0)


def front_extent(m, row=None):
    """East-most and west-most burned/burning x [m] along the middle row."""
    row = m.phi.shape[0] // 2 if row is None else row
    b = np.nonzero((m.burned_mask | m.burning_mask)[row])[0] * m.dx
    return float(b.min()), float(b.max())


def main(make_plot=True):
    results = {}
    for name, fn, x_ign in (("A: wind-driven grass fire", case_A, 0.15 * 1500),
                            ("B: uphill run on a ridge", case_B, 0.5 * 1500)):
        m = fn()
        w, e = front_extent(m)
        s = m.summary()
        results[name] = dict(burned_ha=s["burned area [ha]"],
                             east_run_m=e - x_ign, west_run_m=x_ign - w,
                             max_T=s["max temperature [degC]"], model=m)
        print(f"{name}")
        print(f"  simulated time          {s['t [s]']:.0f} s")
        print(f"  burned area             {s['burned area [m^2]']:,.0f} m^2 = "
              f"{s['burned area [ha]']:.1f} ha = {s['burned area [acres]']:.0f} acres")
        print(f"  actively burning        {s['actively burning [m^2]']:,.0f} m^2")
        print(f"  front run east / west   {e - x_ign:.0f} m / {x_ign - w:.0f} m "
              f"(from the ignition point, middle row)")
        print(f"  max temperature         {s['max temperature [degC]']:.0f} degC")
        print(f"  max Courant / Peclet    {s['max Courant [-]']:.3f} / {s['max cell Peclet [-]']:.2f}")

    if make_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("(matplotlib not installed: skipping the figure)")
            return results
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
        fig.subplots_adjust(wspace=0.3)
        for ax, (name, r) in zip(axs, results.items()):
            m = r["model"]
            ext = [0, m.x[-1], 0, m.y[-1]]
            ax.imshow(hillshade(m.landscape.z, m.dx, m.dy), origin="lower", extent=ext,
                      cmap="gray", vmin=-0.3, vmax=1)
            ax.imshow(np.where(m.burned_mask, 1.0, np.nan), origin="lower", extent=ext,
                      cmap="Greys", vmin=0, vmax=1.2, alpha=0.85)
            im = ax.imshow(np.ma.masked_less(m.phi, 60), origin="lower", extent=ext,
                           cmap="inferno", vmin=60, vmax=1200)
            ax.set_title(f"{name}\nt = {m.t:.0f} s, burned {r['burned_ha']:.1f} ha", fontsize=10)
            ax.set_xlabel("Easting x [m]")
            ax.set_ylabel("Northing y [m]")
        fig.colorbar(im, ax=axs, label="Temperature φ [°C]", shrink=0.85)
        out = os.path.join(HERE, "example_result.png")
        fig.savefig(out, dpi=110, bbox_inches="tight")
        print(f"figure written to {out}")
    return results


if __name__ == "__main__":
    main()
