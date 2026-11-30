"""User interface for the wildfire simulation (Panel + Bokeh).

This file only handles the interface. All of the physics and numerics are in
src/wildfire_sim (solver.py, fire_model.py, landscape.py), which this file imports.

Run locally:    panel serve app.py --show
Browser build:  python scripts/build_site.py   (runs `panel convert --to pyodide-worker`,
                so this Python runs inside Pyodide in a Web Worker and the page stays responsive)
"""
import io
import time

import numpy as np
import panel as pn
from bokeh.models import (Arrow, ColorBar, ColumnDataSource, CustomJS, HoverTool,
                          Label, LabelSet, LinearColorMapper, NumeralTickFormatter, Range1d,
                          VeeHead)
from numpy.lib.stride_tricks import sliding_window_view
from bokeh.palettes import Greys256, Inferno256
from bokeh.plotting import figure
from bokeh.plotting.contour import contour_data

from wildfire_sim.fire_model import M2_PER_ACRE, M2_PER_HECTARE, FireModel, FireParams
from wildfire_sim.geodata import ATTRIBUTION, load_location, lonlat_to_merc, merc_to_lonlat
from wildfire_sim.landscape import (N_CLASSES, PRESETS, VEG_CLASSES, VEG_COLORS, VEG_PRESETS,
                                    hillshade, make_preset, make_vegetation, parse_dem_text,
                                    parse_veg_text, regrid_landscape, sample_dem_text,
                                    slope_degrees)

# ---- settings -------------------------------------------------------------
IGNITION_PRESETS = ["Center point", "Upwind edge point", "West line (N-S)",
                    "West edge line (full height)", "Three spot fires", "Lowest valley point"]

FIRE_SITES = {                                     # quick picks for the Location tab
    "Golden, CO (Front Range foothills)": (39.745, -105.245),
    "Boulder, CO (Marshall Fire, 2021)": (39.955, -105.165),
    "Paradise, CA (Camp Fire, 2018)": (39.760, -121.615),
    "Pacific Palisades, CA (2025)": (34.065, -118.540),
    "Lahaina, HI (2023)": (20.880, -156.670),
    "Yosemite Valley, CA": (37.735, -119.600),
}

# Guided scenarios. "Step" ones follow notebooks/how_the_fire_model_works.ipynb one idea
# at a time; the others are applications. Loading one first puts every physics slider back
# to its default, then applies the values below (and anything in "params").
SCENARIOS = {
    "Step 1 · Heat source OFF (H = 0)": dict(
        terrain="Flat plain", veg="Uniform shrub / brush", wind_speed=0, wind_dir=270,
        ignition="Center point", params=dict(heat_yield=0.0),
        notes="""**Step 1: only convection–diffusion (plus cooling).**
The heat yield is **H = 0**, so burning fuel gives off no heat (the source Q = H·r is off).
The ignition disc starts at 900 °C. Watch for:
* the hot spot **spreading out and fading**, which is plain diffusion (the ADI solver);
* **nothing burning**: the burned area stays at 0 and the status soon says "Fire is out".

**Try:** Advanced → Heat yield H = 3000, then **Ignite** and **Play**. Now the same hot spot
turns into a fire, which is Step 2.""",
    ),
    "Step 2 · Heat source ON: a spreading front": dict(
        terrain="Flat plain", veg="Uniform shrub / brush", wind_speed=0, wind_dir=270,
        ignition="Center point",
        notes="""**Step 2: add the heat source Q = H·r.** Flat ground, no wind, shrub everywhere.
Watch for:
* a **ring of fire** moving outward at a steady speed (about 0.4 m/s). Each burning cell heats
  its neighbours by diffusion until they pass T_ign = 300 °C and start burning too;
* **black (charred) cells** behind the ring: their fuel is gone (F = 0), so they only cool;
* the burned-area curve bending **upward**, because a bigger circle burns more area each second.""",
    ),
    "Step 3 · Wind (convection term)": dict(
        terrain="Flat plain", veg="Uniform shrub / brush", wind_speed=10, wind_dir=270,
        ignition="Center point",
        notes="""**Step 3: wind is the first part of the velocity v.** Same as Step 2 plus a 10 m/s wind
from the west (270°). The convection velocity is c_w·U = 0.04 × 10 = **0.4 m/s toward the east**
(see "Wind push" in the readouts). Watch for:
* a lopsided ring with a fast **head fire** running east, downwind;
* a **backing fire** on the west side that hardly moves, because convection works against it.

**Try:** change **Wind from** while it runs. The head fire turns with the wind.""",
    ),
    "Step 4 · Slope (uphill push)": dict(
        terrain="Steep mountain ridge", veg="Uniform shrub / brush", wind_speed=0, wind_dir=270,
        ignition="Center point",
        notes="""**Step 4: slope is the second part of v.** No wind. The fire starts on the west side of a
north–south ridge (the crest is at x ≈ 930 m, marked ▲ high; follow the contour lines). The
slope push is
c_s·tan²θ, pointing uphill. Watch for:
* the fire running **east, uphill**, much faster than it creeps west (downhill);
* it **slowing down** after the crest, where uphill points back to the west.

**Try:** Advanced → Slope advection c_s = 0 and Slope preheating b_s = 0, then Reset and Play.
The fire becomes nearly a circle again.""",
    ),
    "Step 5 · Fuel types side by side": dict(
        terrain="Flat plain", veg="Fuel strips: grass / shrub / timber", wind_speed=0,
        wind_dir=270, ignition="West edge line (full height)",
        notes="""**Step 5: fuel types.** Three east–west strips: **grass** (north), **shrub** (middle) and
**timber** (south), with no wind or slope. A line fire on the west edge lights all three at once.
Watch for:
* the **grass** front running ahead (grass passes heat easily and burns fast) and **timber**
  falling behind;
* how **deep the burning zone** is: thin in grass (each cell burns about 28 s), wide in timber
  (about 250 s), because timber has more fuel.

After 15 minutes the fronts are at roughly 930 m (grass), 555 m (shrub) and 440 m (timber).""",
    ),
    "Step 6 · Everything together": dict(
        terrain="Rolling hills", veg="Mixed (terrain-derived)", wind_speed=6, wind_dir=225,
        ignition="Three spot fires",
        notes="""**Step 6: everything at once.** Rolling hills, patchy grass/shrub/timber, a 6 m/s
south-west wind and three spot fires. Every term in the PDE is on: diffusion, wind and slope
convection, the burning source and cooling. Watch for:
* fast runs through grass and slow progress in timber;
* fronts bending around the hills (▲ hilltops, ▼ valley bottoms) and speeding up on the way up;
* fires **merging**: where two fronts meet, the fuel between them is gone (F = 0), so they stop.""",
    ),
    "Wind-driven grass fire": dict(
        terrain="Flat plain", veg="Uniform grass", wind_speed=10, wind_dir=270,
        ignition="West line (N-S)",
        notes="""**Wind-driven grass fire on flat ground.** A 10 m/s west wind over a grass field.
Watch for:
* the **head fire** running east while the **backing fire** on the west side barely moves;
* the burned-area curve getting steeper as the front widens;
* the black charred area right behind the front, because grass burns out in about 30 s.""",
    ),
    "Firebreak test": dict(
        terrain="Flat plain", veg="Mixed + 100 m firebreak", wind_speed=6, wind_dir=180,
        ignition="Center point",
        notes="""**Will a 100 m firebreak stop the fire?** A 6 m/s south wind pushes the fire north toward
a cleared east–west strip with no fuel (F₀ = 0). Watch for:
* the front **stopping at the break**: heat still diffuses and blows into the strip, but cells
  without fuel can't give off heat, so the strip just cools;
* then **reset and raise the wind to 12 m/s or more**: now enough heat is carried across the
  100 m gap to push the far side above T_ign, and the fire **jumps the break**.""",
    ),
    "Canyon with a creek": dict(
        terrain="Canyon", veg="Mixed (terrain-derived)", wind_speed=5, wind_dir=270,
        ignition="Lowest valley point",
        notes="""**Canyon fire.** The fire starts on the canyon floor next to a creek that can't burn.
Watch for:
* the fire **climbing both walls**, because uphill points away from the floor on each side;
* the creek acting as a partial barrier.""",
    ),
    "Real terrain: Marshall Fire area": dict(
        location=(39.955, -105.165), width=2000, veg="Land cover (real, from location)",
        wind_speed=20, wind_dir=270, ignition="Upwind edge point",
        notes="""**Real elevation and land cover** near Superior/Louisville, CO, where the December 2021
Marshall Fire was driven by very strong west winds. Data: AWS Terrain Tiles and Esri/Impact
Observatory 10 m land cover. Watch for:
* fast spread east through **rangeland** (grass);
* **built-up** cells (red tint) burning slowly but still burning;
* **water** and roads acting as barriers.

This is only an illustration, **not** a reconstruction of the real fire.""",
    ),
}
SCENARIO_GROUPS = {                                # how the scenario menu is grouped
    "": ["(custom)"],
    "Tutorial steps": [k for k in SCENARIOS if k.startswith("Step")],
    "Applications": [k for k in SCENARIOS if not k.startswith("Step")],
}

TRANSPARENT = (0, 0, 0, 0)                         # RGBA for "draw nothing"
FIRE_PALETTE = list(Inferno256[70:])               # skip the darkest colours
FRAME = 510                                        # width of the fire map [px]

CSS = """
.section-title { font-weight: 600; font-size: 13px; margin: 10px 0 2px 0; color: #5b1a12;
                 border-bottom: 1px solid #e3d6d3; padding-bottom: 2px; }
.stat-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
.stat { background: #faf6f5; border: 1px solid #ecdedb; border-radius: 8px; padding: 6px 10px; }
.stat .lbl { font-size: 11px; color: #777; }
.stat .val { font-size: 19px; font-weight: 600; color: #5b1a12; line-height: 1.25; }
.stat .sub { font-size: 11px; color: #555; }
.diag td { padding: 1px 8px 1px 0; font-size: 12px; }
.diag td:first-child { color: #666; }
.warn { color: #9a4b00; font-size: 12px; margin-top: 4px; }
details summary { cursor: pointer; font-size: 12.5px; color: #5b1a12; }
"""

MODEL_MD = r"""
#### Equations

Temperature φ(x, y, t) [°C] follows a 2-D **convection–diffusion** equation with a burning
source and a cooling term:

$$\frac{\partial \phi}{\partial t} + \mathbf{v}\cdot\nabla\phi
 = \nabla\cdot\left(\kappa\nabla\phi\right) + Q - \lambda(\phi - T_{\mathrm{amb}})$$

Fuel F(x, y, t) [–] is used up while a cell burns:

$$\frac{\partial F}{\partial t} = -r \quad\text{if } \phi > T_{\mathrm{ign}} \text{ and } F > 0,
\qquad Q = H\,r$$

Burning fuel releases heat, the heat spreads to the neighbours, and they ignite once they pass
T_ign. When F = 0 a cell can't burn again (black on the map).

| term | meaning | depends on |
|---|---|---|
| **v** = c_w U ŵ + c_s tan²θ n̂ | wind + slope push [m/s] | wind, slope, fuel |
| κ = κ₀ κ_veg (1 + b_s tan²θ) | diffusivity [m²/s] | fuel, slope |
| r = r₀ r_veg | burn rate [1/s] | fuel |

#### Numerical method (GPGN436 Module 05)

* **Transport:** Peaceman–Rachford **ADI**. Each step is an x-implicit half-step and a
  y-implicit half-step, so every row or column is a **tridiagonal** system solved with the
  **Thomas algorithm**. Convection is centered by default (as in Module 05); upwind is optional.
* **Burning:** solved cell by cell with **Strang splitting**: burn Δt/2, ADI Δt, burn Δt/2.
* **Initial conditions:** φ = T_amb everywhere, ignition discs at T_ignite, F = F₀(vegetation).
* **Boundary conditions:** φ = T_amb on all four edges.
* **Slope:** centered differences, ∂z/∂x ≈ (z_{i+1} − z_{i−1}) / 2Δx.

The Courant number |v|Δt/Δx is an accuracy check, and the cell Péclet number |v|Δx/κ should stay
below 2 with the centered scheme to avoid wiggles. κ and **v** are effective values for the
whole flame front, not molecular values.
"""


# ---- small helpers ----------------------------------------------------------
def nice_step(span, n=10):
    """A round contour interval (1, 2, 2.5 or 5 times a power of ten) giving about n levels."""
    if span <= 0:
        return 1.0
    raw = span / n                                 # interval if we didn't round
    mag = 10 ** np.floor(np.log10(raw))            # its power of ten
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag                         # first round number that is big enough
    return 10 * mag


def mmss(t):
    """Seconds -> '3 min 05 s' (or '1 h 02 min')."""
    m, s = divmod(int(round(t)), 60)
    h, m = divmod(m, 60)
    return f"{h:d} h {m:02d} min" if h else f"{m:d} min {s:02d} s"


def compass(deg):
    """Degrees -> N, NE, E, ..."""
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def veg_legend_html():
    """Collapsible table of the fuel classes and their numbers."""
    rows = "".join(
        f"<tr><td><span style='display:inline-block;width:11px;height:11px;"
        f"background:{c.color};border:1px solid #777'></span></td>"
        f"<td>{c.code}</td><td>{c.name}</td><td>{c.F0:.2f}</td><td>{c.kappa_mult:.1f}</td>"
        f"<td>{c.rate_mult:.1f}</td><td>{c.wind_mult:.1f}</td></tr>" for c in VEG_CLASSES)
    return ("<details><summary>Fuel classes (codes for uploaded grids)</summary>"
            "<table style='font-size:11px;border-collapse:collapse' cellpadding='2'>"
            "<tr><th></th><th>code</th><th>class</th><th>F₀</th><th>κ×</th><th>r×</th>"
            f"<th>wind×</th></tr>{rows}</table></details>")


def local_extremes(z, kind="max", n_max=2):
    """Grid indices (i, j) of up to n_max hilltops (kind="max") or valley bottoms ("min").

    A cell counts if it is the highest (or lowest) point within a window about a sixth of
    the map across, sits in the top (or bottom) half of the elevation range, and the ground
    really drops (rises) on both sides of it in x or in y, so the edge of a plain slope
    doesn't count. A second point only counts if there is a dip between it and the first."""
    s = z if kind == "max" else -z                 # a valley bottom is a hilltop of -z
    ny, nx = s.shape
    relief = s.max() - s.min()
    w = max(3, (min(z.shape) // 6) | 1)            # odd window width [cells]
    h = w // 2                                     # half window [cells]
    pad = np.pad(s, h, mode="edge")
    near = sliding_window_view(pad, w, axis=1).max(axis=-1)    # max along each row...
    near = sliding_window_view(near, w, axis=0).max(axis=-1)   # ...then along each column
    cand = np.argwhere((s >= near) & (s >= s.max() - 0.5 * relief))
    cand = sorted(cand, key=lambda ij: -s[ij[0], ij[1]])       # highest first
    drop = 0.05 * relief                           # how much lower the sides must be

    def stands_out(i, j):                          # lower on both sides along x or along y?
        along_x = h <= j < nx - h and max(s[i, j - h], s[i, j + h]) < s[i, j] - drop
        along_y = h <= i < ny - h and max(s[i - h, j], s[i + h, j]) < s[i, j] - drop
        return along_x or along_y

    def same_top(a, b):                            # no real dip on the straight line a -> b?
        t = np.linspace(0, 1, 25)
        ii = np.round(a[0] + t * (b[0] - a[0])).astype(int)
        jj = np.round(a[1] + t * (b[1] - a[1])).astype(int)
        return s[ii, jj].min() > min(s[tuple(a)], s[tuple(b)]) - 0.15 * relief

    keep = []
    for ij in cand:
        if stands_out(*ij) and not any(same_top(ij, k) for k in keep):
            keep.append(ij)
        if len(keep) == n_max:
            break
    return keep


def veg_label_spots(veg, n_side=4):
    """Where to write each fuel class name: (class code, i, j) for the map labels.

    The map is cut into n_side x n_side blocks; a block that is mostly (60 %+) one class
    gets a label, at most two per class. Classes too thin for any block (roads, rivers)
    get one label at their cell nearest their centre."""
    v = veg.astype(int)
    ny, nx = v.shape
    found = {}                                     # class -> [(purity, i, j), ...]
    for bi in range(n_side):
        for bj in range(n_side):
            i0, i1 = bi * ny // n_side, (bi + 1) * ny // n_side   # block rows
            j0, j1 = bj * nx // n_side, (bj + 1) * nx // n_side   # block columns
            counts = np.bincount(v[i0:i1, j0:j1].ravel(), minlength=N_CLASSES)
            c = int(counts.argmax())               # most common class in the block
            purity = counts[c] / counts.sum()
            if purity >= 0.6:
                found.setdefault(c, []).append((purity, (i0 + i1) // 2, (j0 + j1) // 2))
    per_class = 1 if len(found) == 1 else 2        # one label is enough for a uniform map
    spots = [(c, i, j) for c, lst in found.items()
             for _, i, j in sorted(lst, reverse=True)[:per_class]]
    for c in np.unique(v):                         # thin features no block picked up
        cells = np.argwhere(v == c)
        if c not in found and len(cells) >= 0.003 * v.size:
            k = np.argmin(((cells - cells.mean(axis=0)) ** 2).sum(axis=1))
            spots.append((int(c), *cells[k]))
    return spots


TIPS = {}                                          # help text for each widget (by id)


def slider(cls, tip=None, **kw):
    """Make a slider and remember its help text (shown by with_tip as an info icon)."""
    w = cls(**kw)
    if tip:
        TIPS[id(w)] = tip
    return w


def with_tip(w):
    """The widget with an info icon next to it, if it has help text."""
    if id(w) not in TIPS:
        return w
    return pn.Row(w, pn.widgets.TooltipIcon(value=TIPS[id(w)], margin=(18, 0, 0, -6)),
                  sizing_mode="stretch_width")


def section(title):
    """A small heading in the sidebar."""
    return pn.pane.HTML(f"<div class='section-title'>{title}</div>",
                        sizing_mode="stretch_width", margin=(0, 5))


# ---- the app -----------------------------------------------------------------
class WildfireApp:
    def __init__(self):
        self.periodic = None                       # the Play timer (made on first Play)
        self.loading = False                       # True while a scenario sets many widgets
        self.params = FireParams()                 # shared with the model
        self.n_grid = 128                          # cells along the longer side
        self.landscape_raw = make_preset("Steep mountain ridge", 1500.0, self.n_grid)
        self.uploaded_dem_text = None              # last uploaded DEM file
        self.uploaded_veg_text = None              # last uploaded class grid
        veg, _ = make_vegetation(VEG_PRESETS[0], self.landscape_raw)
        self.model = FireModel(self.landscape_raw, veg, self.params)
        self.last_tick = None                      # wall-clock time of the last frame
        self.sim_speed = 0.0                       # simulated seconds per real second
        self.out_frames = 0                        # frames in a row with no fire

        self.build_widgets()
        self.build_fire_map()
        self.build_area_plot()
        self.build_location_map()
        self.connect()
        self.refresh_static()
        self.model.ignite_preset(self.ignition_select.value)   # start with a fire ready to go
        self.refresh_dynamic()

    # ---- widgets ----
    def build_widgets(self):
        p = self.params
        sw = dict(sizing_mode="stretch_width", margin=(2, 8))   # common sidebar sizing

        # toolbar above the map
        self.play_btn = pn.widgets.Button(name="▶ Play", button_type="success", width=80)
        self.pause_btn = pn.widgets.Button(name="⏸ Pause", button_type="warning", width=80)
        self.step_btn = pn.widgets.Button(name="Step", width=60)
        self.reset_btn = pn.widgets.Button(name="⟲ Reset", button_type="danger",
                                           button_style="outline", width=80)
        self.spf_slider = slider(
            pn.widgets.IntSlider, name="Speed (steps per frame)", start=1, end=60, value=10,
            width=200, tip="Time steps computed between screen updates. Higher values "
                           "fast-forward without changing the physics.")
        self.status = pn.pane.HTML("", sizing_mode="stretch_width", margin=(6, 8))

        # scenario picker at the top of the sidebar
        self.scenario_select = pn.widgets.Select(name="Guided scenario", groups=SCENARIO_GROUPS,
                                                 value="(custom)", **sw)
        self.scenario_btn = pn.widgets.Button(name="Load scenario", button_type="primary", **sw)

        # Fire tab
        self.wind_speed = slider(
            pn.widgets.FloatSlider, name="Wind speed U [m/s]", start=0.0, end=25.0, step=0.5,
            value=p.wind_speed, tip="10 m wind speed. The fire is pushed at c_w·U "
                                    "(c_w is in the Advanced tab).", **sw)
        self.wind_dir = slider(
            pn.widgets.IntSlider, name="Wind from [° from N]", start=0, end=355, step=5,
            value=int(p.wind_dir), tip="Where the wind comes FROM, clockwise from north: "
                                       "270 = west wind blowing east.", **sw)
        self.kappa = slider(
            pn.widgets.FloatSlider, name="Diffusivity κ₀ [m²/s]", start=0.5, end=25.0, step=0.5,
            value=p.kappa, tip="Effective heat spreading ahead of the flames (radiation and "
                               "turbulence). Bigger values give faster, smoother fronts.", **sw)
        self.burn_rate = slider(
            pn.widgets.FloatSlider, name="Burn rate r₀ [1/s]", start=0.001, end=0.03,
            step=0.0005, value=p.burn_rate, format="0.0000",
            tip="Fraction of a full fuel load used per second. A cell with fuel F₀ burns for "
                "F₀/r seconds.", **sw)
        self.ignition_select = pn.widgets.Select(name="Ignition", options=IGNITION_PRESETS,
                                                 value="Center point", **sw)
        self.ignite_btn = pn.widgets.Button(name="Ignite", button_type="primary", **sw)
        self.click_ignite = pn.widgets.Checkbox(name="Click the map to ignite", value=True,
                                                margin=(4, 8))

        # Landscape tab
        self.terrain_source = pn.widgets.RadioButtonGroup(
            options=["Preset", "Upload DEM", "Location"], value="Preset",
            button_type="primary", button_style="outline", **sw)
        self.preset_select = pn.widgets.Select(name="Synthetic landscape", options=PRESETS,
                                               value="Steep mountain ridge", **sw)
        self.domain_width = pn.widgets.FloatSlider(name="Domain width [m]", start=500, end=6000,
                                                   step=100, value=1500, **sw)
        self.dem_file = pn.widgets.FileInput(accept=".asc,.txt,.csv,.dem,.xyz", **sw)
        self.dem_cellsize = pn.widgets.FloatInput(name="Cell size for plain-text grids [m]",
                                                  value=10.0, start=0.1, **sw)
        self.sample_dem_dl = pn.widgets.FileDownload(
            callback=lambda: io.StringIO(sample_dem_text()), filename="sample_dem.asc",
            label="⬇ Sample DEM (.asc)", button_type="light", **sw)
        self.site_select = pn.widgets.Select(name="Example locations",
                                             options=["(choose)"] + list(FIRE_SITES), **sw)
        self.lat_in = pn.widgets.FloatInput(name="Latitude [°N]", value=39.745, step=0.001,
                                            start=-84.9, end=84.9, width=140)
        self.lon_in = pn.widgets.FloatInput(name="Longitude [°E]", value=-105.245, step=0.001,
                                            start=-180, end=180, width=140)
        self.fetch_btn = pn.widgets.Button(name="Load terrain + land cover",
                                           button_type="primary", **sw)
        self.terrain_status = pn.pane.Markdown("", styles={"font-size": "11.5px"}, **sw)
        self.veg_select = pn.widgets.Select(name="Vegetation / fuel map", options=VEG_PRESETS,
                                            value=VEG_PRESETS[0], **sw)
        self.veg_file = pn.widgets.FileInput(accept=".txt,.csv,.asc", **sw)
        self.veg_status = pn.pane.Markdown("", styles={"font-size": "11.5px"}, **sw)
        self.show_veg = pn.widgets.Checkbox(name="Fuel tint", value=True, margin=(4, 8))
        self.show_contours = pn.widgets.Checkbox(name="Contours", value=True, margin=(4, 8))
        self.show_labels = pn.widgets.Checkbox(name="Labels", value=True, margin=(4, 8))

        # Advanced tab
        self.T_ign = pn.widgets.FloatSlider(name="Ignition temperature T_ign [°C]", start=150,
                                            end=600, step=10, value=p.T_ign, **sw)
        self.heat_yield = slider(
            pn.widgets.FloatSlider, name="Heat yield H [°C per unit fuel]", start=0, end=6000,
            step=100, value=p.heat_yield,
            tip="Temperature rise from burning one unit of fuel. Heat source Q = H·r.", **sw)
        self.cooling = pn.widgets.FloatSlider(name="Cooling rate λ [1/s]", start=0.0, end=0.05,
                                              step=0.001, value=p.cooling, format="0.000", **sw)
        self.wind_coupling = slider(
            pn.widgets.FloatSlider, name="Wind coupling c_w [–]", start=0.0, end=0.15,
            step=0.005, value=p.wind_coupling, format="0.000",
            tip="Push per unit of wind speed: v_wind = c_w·U.", **sw)
        self.slope_coeff = slider(
            pn.widgets.FloatSlider, name="Slope advection c_s [m/s]", start=0.0, end=3.0,
            step=0.1, value=p.slope_coeff,
            tip="Uphill push at tan θ = 1 (45°). The slope velocity is c_s·tan²θ.", **sw)
        self.slope_kappa = slider(
            pn.widgets.FloatSlider, name="Slope preheating b_s [–]", start=0.0, end=5.0,
            step=0.1, value=p.slope_kappa, tip="κ is multiplied by (1 + b_s·tan²θ).", **sw)
        self.ignite_radius = pn.widgets.FloatSlider(name="Ignition radius [m]", start=5, end=100,
                                                    step=5, value=p.ignite_radius, **sw)
        self.scheme = pn.widgets.RadioButtonGroup(options=["centered", "upwind"], value=p.scheme,
                                                  button_type="primary", button_style="outline",
                                                  **sw)
        self.dt_slider = slider(
            pn.widgets.FloatSlider, name="Time step Δt [s]", start=0.25, end=6.0, step=0.25,
            value=p.dt, tip="ADI is stable for any Δt, but above about 3 s the front gets "
                            "smeared and ignition is delayed. Watch the Courant number.", **sw)
        self.grid_select = pn.widgets.Select(name="Grid resolution [cells on longest side]",
                                             options=[64, 96, 128, 160, 200], value=self.n_grid,
                                             **sw)

        # outputs
        self.stats = pn.pane.HTML("", sizing_mode="stretch_width", margin=(4, 8))
        self.diag = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 8))
        self.notes = pn.pane.Markdown(
            "Pick a **guided scenario** in the sidebar, or click the map to start a fire and "
            "press **▶ Play**.", sizing_mode="stretch_width", styles={"font-size": "13px"})

    # ---- plots ----
    def build_fire_map(self):
        m = self.model
        W, H = m.x[-1], m.y[-1]                    # domain size [m]
        p = figure(title="Temperature φ over shaded relief  ·  black = charred (F = 0)",
                   x_range=Range1d(0, W), y_range=Range1d(0, H),
                   frame_width=FRAME, frame_height=int(FRAME * H / W),
                   x_axis_label="Easting x [m]", y_axis_label="Northing y [m]",
                   tools="tap,pan,wheel_zoom,box_zoom,reset,save", toolbar_location="above",
                   background_fill_color="#222")
        p.width = p.height = None                  # let frame_* set the size, not Panel's default
        p.title.text_font_size = "13px"
        img = dict(x=[0], y=[0], dw=[W], dh=[H])   # where each image layer sits
        self.src_shade = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))   # relief
        self.src_veg = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))     # fuel classes
        self.src_burn = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))    # charred cells
        self.src_T = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))       # temperature

        # layers, bottom to top: relief, fuel tint, contours, charred, temperature
        p.image("image", "x", "y", "dw", "dh", source=self.src_shade,
                color_mapper=LinearColorMapper(palette=Greys256, low=0.0, high=1.0))
        self.veg_renderer = p.image(
            "image", "x", "y", "dw", "dh", source=self.src_veg, global_alpha=0.38,
            color_mapper=LinearColorMapper(palette=VEG_COLORS, low=-0.5, high=N_CLASSES - 0.5))
        self.contour_renderer = None               # added in refresh_static
        p.image("image", "x", "y", "dw", "dh", source=self.src_burn, global_alpha=0.82,
                color_mapper=LinearColorMapper(palette=["#141414"], low=0, high=1,
                                               nan_color=TRANSPARENT))
        self.T_mapper = LinearColorMapper(palette=FIRE_PALETTE, low=self.params.T_amb + 40,
                                          high=1200.0, low_color=TRANSPARENT)   # cool cells invisible
        self.T_renderer = p.image("image", "x", "y", "dw", "dh", source=self.src_T,
                                  color_mapper=self.T_mapper, global_alpha=0.9)
        self.perimeter = p.contour(m.x, m.y, np.zeros(m.phi.shape), [0.5],
                                   line_color="#ffe08a", line_width=1.3, line_alpha=0.9)  # burn edge
        p.add_layout(ColorBar(color_mapper=self.T_mapper, title="Temperature φ [°C]", width=12,
                              title_text_font_size="11px", major_label_text_font_size="10px"),
                     "right")
        p.add_tools(HoverTool(renderers=[self.T_renderer],
                              tooltips=[("x [m]", "$x{0}"), ("y [m]", "$y{0}"),
                                        ("φ [°C]", "@image{0}")]))
        self.wind_arrow = Arrow(end=VeeHead(size=12, fill_color="#7fd3ff", line_color="#7fd3ff"),
                                line_color="#7fd3ff", line_width=3,
                                x_start=0, y_start=0, x_end=0, y_end=0)
        p.add_layout(self.wind_arrow)
        self.wind_label = Label(x=0, y=0, text="", text_color="#7fd3ff", text_font_size="11px",
                                background_fill_color="#000", background_fill_alpha=0.4)
        p.add_layout(self.wind_label)
        # Map labels: fuel class names, and ▲ hilltops / ▼ valley bottoms with their elevation
        self.src_veg_labels = ColumnDataSource(dict(x=[], y=[], text=[]))
        self.veg_labels = LabelSet(x="x", y="y", text="text", source=self.src_veg_labels,
                                   text_align="center", text_baseline="middle",
                                   text_font_size="10.5px", text_font_style="italic",
                                   text_color="#fff", background_fill_color="#000",
                                   background_fill_alpha=0.45)
        p.add_layout(self.veg_labels)
        self.src_terrain_marks = ColumnDataSource(dict(x=[], y=[], marker=[], color=[], text=[]))
        self.terrain_dots = p.scatter("x", "y", marker="marker", fill_color="color", size=12,
                                      line_color="#000", source=self.src_terrain_marks)
        self.terrain_labels = LabelSet(x="x", y="y", text="text", source=self.src_terrain_marks,
                                       x_offset=9, y_offset=-7, text_font_size="11px",
                                       text_font_style="bold", text_color="#fff",
                                       background_fill_color="#000",
                                       background_fill_alpha=0.55)
        p.add_layout(self.terrain_labels)
        # Clicks: JavaScript writes the click position into a data source that Python
        # listens to. This works with `panel serve` and in the Pyodide worker.
        self.src_tap = ColumnDataSource(dict(x=[], y=[]))
        p.js_on_event("tap", CustomJS(args=dict(s=self.src_tap),
                                      code="s.data = {x: [cb_obj.x], y: [cb_obj.y]};"))
        self.fire_fig = p

    def build_area_plot(self):
        p = figure(title="Burned area vs. time", height=230, sizing_mode="stretch_width",
                   x_axis_label="Simulation time t [s]", y_axis_label="Area [m²]",
                   tools="pan,wheel_zoom,box_zoom,reset,save", toolbar_location="above")
        p.title.text_font_size = "13px"
        self.src_hist = ColumnDataSource(dict(t=[0.0], area=[0.0], active=[0.0]))
        p.line("t", "area", source=self.src_hist, line_width=2.5, color="#c0392b",
               legend_label="Burned (F = 0)")
        p.line("t", "active", source=self.src_hist, line_width=1.8, color="#f39c12",
               line_dash="dashed", legend_label="Actively burning")
        p.yaxis.formatter = NumeralTickFormatter(format="0,0")   # 12,345 instead of 1.2e4
        p.legend.location = "top_left"
        p.legend.label_text_font_size = "11px"
        p.add_tools(HoverTool(tooltips=[("t [s]", "@t{0}"), ("burned [m²]", "@area{0,0}"),
                                        ("burning [m²]", "@active{0,0}")], mode="vline"))
        self.area_fig = p

    def build_location_map(self):
        import xyzservices.providers as xyz        # map tile provider list
        x0, y0 = lonlat_to_merc(self.lon_in.value, self.lat_in.value)
        span = 60_000                              # initial view, +/- 60 km
        p = figure(x_axis_type="mercator", y_axis_type="mercator", height=240,
                   sizing_mode="stretch_width",
                   x_range=Range1d(x0 - span, x0 + span), y_range=Range1d(y0 - span, y0 + span),
                   tools="tap,pan,wheel_zoom,reset", active_scroll="wheel_zoom",
                   title="Click to choose the domain centre")
        p.title.text_font_size = "12px"
        p.add_tile(xyz.Esri.WorldTopoMap)
        self.src_foot = ColumnDataSource(dict(x=[x0], y=[y0], w=[1.0], h=[1.0]))   # domain outline
        p.rect("x", "y", "w", "h", source=self.src_foot, fill_alpha=0.15, fill_color="red",
               line_color="red", line_width=2)
        self.src_loc_tap = ColumnDataSource(dict(x=[], y=[]))
        p.js_on_event("tap", CustomJS(args=dict(s=self.src_loc_tap),
                                      code="s.data = {x: [cb_obj.x], y: [cb_obj.y]};"))
        self.loc_fig = p
        self.update_footprint()

    # ---- callbacks ----
    def connect(self):
        self.play_btn.on_click(lambda e: self.play())
        self.pause_btn.on_click(lambda e: self.pause())
        self.reset_btn.on_click(lambda e: self.reset())
        self.step_btn.on_click(lambda e: self.advance())
        self.ignite_btn.on_click(self.on_ignite_preset)
        self.scenario_btn.on_click(self.on_scenario)
        self.src_tap.on_change("data", self.on_tap)
        self.src_loc_tap.on_change("data", self.on_loc_tap)

        # sliders that change the physics while it runs (widget -> FireParams field)
        self.live = {self.wind_speed: "wind_speed", self.wind_dir: "wind_dir",
                     self.kappa: "kappa", self.burn_rate: "burn_rate", self.T_ign: "T_ign",
                     self.heat_yield: "heat_yield", self.cooling: "cooling",
                     self.wind_coupling: "wind_coupling", self.slope_coeff: "slope_coeff",
                     self.slope_kappa: "slope_kappa", self.scheme: "scheme",
                     self.dt_slider: "dt", self.ignite_radius: "ignite_radius"}
        for w, name in self.live.items():
            w.param.watch(lambda e, n=name: self.on_param(n, e.new), "value")

        # widgets that rebuild the landscape (and restart the fire)
        self.grid_select.param.watch(lambda e: self.on_grid(e.new), "value")
        self.terrain_source.param.watch(lambda e: self.on_terrain_source(), "value")
        self.preset_select.param.watch(lambda e: self.load_preset(), "value")
        self.domain_width.param.watch(lambda e: self.on_width(), "value")
        self.dem_file.param.watch(lambda e: self.on_dem_upload(), "value")
        self.dem_cellsize.param.watch(lambda e: self.on_dem_upload(), "value")
        self.site_select.param.watch(self.on_site, "value")
        self.lat_in.param.watch(lambda e: self.update_footprint(), "value")
        self.lon_in.param.watch(lambda e: self.update_footprint(), "value")
        self.fetch_btn.on_click(self.on_fetch)
        self.veg_select.param.watch(lambda e: self.apply_vegetation(), "value")
        self.veg_file.param.watch(lambda e: self.on_veg_upload(), "value")
        self.show_veg.param.watch(lambda e: self.toggle_layers(), "value")
        self.show_contours.param.watch(lambda e: self.toggle_layers(), "value")
        self.show_labels.param.watch(lambda e: self.toggle_layers(), "value")

    def set_status(self, text, kind="info"):
        colors = {"info": "#e8f4fb", "run": "#e7f6ea", "pause": "#fff4e0", "done": "#f1eded",
                  "error": "#fde8e8"}              # background colour per message type
        self.status.object = (f"<div style='background:{colors[kind]};border-radius:6px;"
                              f"padding:6px 10px;font-size:13px'>{text}</div>")

    def play(self):
        if self.periodic is None:                  # first time: make the timer
            self.periodic = pn.state.add_periodic_callback(self.advance, period=60)
        elif not self.periodic.running:
            self.periodic.start()                  # resume
        self.last_tick = None
        self.set_status("▶ Running…", "run")

    def pause(self, quiet=False):
        if self.periodic is not None and self.periodic.running:
            self.periodic.stop()
        self.sim_speed = 0.0
        if not quiet:
            self.set_status("⏸ Paused.", "pause")
        self.refresh_dynamic()

    def reset(self, ignite=True):
        self.pause(quiet=True)
        self.model.reset()                         # initial conditions again
        self.src_hist.data = dict(t=[0.0], area=[0.0], active=[0.0])   # clear the area plot
        if ignite:
            self.model.ignite_preset(self.ignition_select.value)
        self.out_frames = 0
        self.set_status("Ready. Click the map or press Ignite, then ▶ Play.")
        self.refresh_dynamic()

    def advance(self):
        """One animation frame: a few time steps, then redraw."""
        m = self.model
        m.step(self.spf_slider.value)              # steps per frame
        now = time.perf_counter()
        if self.last_tick is not None and now > self.last_tick:
            inst = self.spf_slider.value * m.params.dt / (now - self.last_tick)   # sim s per real s
            self.sim_speed = inst if self.sim_speed == 0 else 0.8 * self.sim_speed + 0.2 * inst
        self.last_tick = now
        self.src_hist.stream(dict(t=[m.t], area=[m.history_area[-1]],
                                  active=[m.history_active[-1]]))   # add a point to the plot
        self.refresh_dynamic()
        if m.active_area == 0 and m.phi.max() < m.params.T_ign:     # nothing burning or hot
            self.out_frames += 1
            if self.out_frames > 3 and self.periodic is not None and self.periodic.running:
                self.pause(quiet=True)             # stop by itself when the fire is out
                self.set_status(f"Fire is out after {mmss(m.t)}. Burned "
                                f"{m.burned_area / M2_PER_HECTARE:,.1f} ha. Ignite again or "
                                "reset.", "done")
        else:
            self.out_frames = 0

    def on_param(self, name, value):
        self.model.update_params(**{name: value})  # rebuild K, v, r and the ADI coefficients
        self.update_wind_arrow()
        self.refresh_readout()

    def on_ignite_preset(self, event=None):
        n = self.model.ignite_preset(self.ignition_select.value)
        self.set_status(f"Ignited '{self.ignition_select.value}' ({n} cells). Press ▶ Play.")
        self.refresh_dynamic()

    def on_tap(self, attr, old, new):
        if not self.click_ignite.value or not new.get("x"):
            return
        x, y = float(new["x"][0]), float(new["y"][0])   # click position [m]
        m = self.model
        if 0 <= x <= m.x[-1] and 0 <= y <= m.y[-1]:     # inside the map
            m.ignite(x, y)
            iy = min(int(round(y / m.dy)), m.veg.shape[0] - 1)
            ix = min(int(round(x / m.dx)), m.veg.shape[1] - 1)
            veg = VEG_CLASSES[int(m.veg[iy, ix])]       # what was clicked on
            warn = ". There's no fuel here, so it will just cool" if veg.F0 == 0 else ""
            self.set_status(f"Ignited at x = {x:.0f} m, y = {y:.0f} m ({veg.name}){warn}.")
            self.refresh_dynamic()

    async def on_scenario(self, event=None):
        name = self.scenario_select.value
        if name not in SCENARIOS:
            return                                 # "(custom)"
        sc = SCENARIOS[name]
        self.pause(quiet=True)
        self.loading = True                        # don't rebuild after every single widget
        try:
            defaults, overrides = FireParams(), sc.get("params", {})
            for widget, pname in self.live.items():    # every physics slider back to default
                value = overrides.get(pname, getattr(defaults, pname))
                if isinstance(widget.value, int) and not isinstance(value, str):
                    value = int(value)             # IntSliders refuse floats
                widget.value = value
            self.wind_speed.value = sc["wind_speed"]
            self.wind_dir.value = sc["wind_dir"]
            self.ignition_select.value = sc["ignition"]
            self.veg_select.value = sc["veg"]
            if "location" in sc:                   # real terrain
                self.terrain_source.value = "Location"
                self.lat_in.value, self.lon_in.value = sc["location"]
                self.domain_width.value = sc.get("width", 2000)
            else:                                  # made-up terrain
                self.terrain_source.value = "Preset"
                self.preset_select.value = sc["terrain"]
        finally:
            self.loading = False
        self.show_terrain_boxes()
        self.notes.object = sc["notes"]            # "What am I seeing?" text
        if "location" in sc:
            await self.on_fetch()                  # download, then build
        else:
            self.load_preset()                     # build once with all the new settings
        self.set_status(f"Loaded <b>{name}</b>. Press ▶ Play.")

    def on_grid(self, n):
        self.n_grid = int(n)
        if self.terrain_source.value == "Preset":
            self.load_preset()                     # make the preset at the new size
        elif self.terrain_source.value == "Upload DEM" and self.uploaded_dem_text:
            self.on_dem_upload()                   # resample the uploaded file again
        else:
            self.set_landscape(regrid_landscape(self.landscape_raw, self.n_grid))

    def on_width(self):
        if self.loading:
            return
        if self.terrain_source.value == "Preset":
            self.load_preset()
        self.update_footprint()

    def show_terrain_boxes(self):
        src = self.terrain_source.value            # show only the controls for this source
        self.preset_box.visible = src == "Preset"
        self.upload_box.visible = src == "Upload DEM"
        self.location_box.visible = src == "Location"
        self.domain_width.visible = src in ("Preset", "Location")

    def on_terrain_source(self):
        self.show_terrain_boxes()
        if not self.loading and self.terrain_source.value == "Preset":
            self.load_preset()

    def load_preset(self):
        if self.loading:
            return
        L = make_preset(self.preset_select.value, self.domain_width.value, self.n_grid)
        self.set_landscape(L)

    def on_dem_upload(self):
        if self.dem_file.value:
            self.uploaded_dem_text = self.dem_file.value.decode("utf-8", errors="replace")
        if not self.uploaded_dem_text:
            return
        try:
            L = parse_dem_text(self.uploaded_dem_text, self.dem_cellsize.value, self.n_grid,
                               name=self.dem_file.filename or "Uploaded DEM")
        except Exception as exc:                   # show the problem instead of crashing
            self.terrain_status.object = f"⚠ Couldn't read the DEM: {exc}"
            return
        self.set_landscape(L)

    def on_site(self, event):
        if event.new in FIRE_SITES:
            lat, lon = FIRE_SITES[event.new]
            self.lat_in.value, self.lon_in.value = lat, lon
            x0, y0 = lonlat_to_merc(lon, lat)
            span = 25_000                          # zoom the map to +/- 25 km
            self.loc_fig.x_range.start, self.loc_fig.x_range.end = x0 - span, x0 + span
            self.loc_fig.y_range.start, self.loc_fig.y_range.end = y0 - span, y0 + span

    def on_loc_tap(self, attr, old, new):
        if not new.get("x"):
            return
        lon, lat = merc_to_lonlat(float(new["x"][0]), float(new["y"][0]))
        self.lat_in.value, self.lon_in.value = round(float(lat), 4), round(float(lon), 4)

    def update_footprint(self):
        """Red square on the location map showing the domain."""
        x0, y0 = lonlat_to_merc(self.lon_in.value, self.lat_in.value)
        w = self.domain_width.value / np.cos(np.radians(self.lat_in.value))   # ground m -> Mercator m
        self.src_foot.data = dict(x=[x0], y=[y0], w=[w], h=[w])

    async def on_fetch(self, event=None):
        lat, lon, W = self.lat_in.value, self.lon_in.value, self.domain_width.value
        self.pause(quiet=True)
        self.fetch_btn.disabled = True             # no double clicks while downloading
        self.set_status(f"⏳ Downloading elevation + land cover for {lat:.4f}°, {lon:.4f}°…")
        try:
            L = await load_location(lat, lon, W, self.n_grid)
        except Exception as exc:
            self.set_status(f"⚠ Download failed: {exc}", "error")
            return
        finally:
            self.fetch_btn.disabled = False
        if L.landcover is not None and self.veg_select.value != "Land cover (real, from location)":
            self.loading = True                    # switch the menu without rebuilding twice
            self.veg_select.value = "Land cover (real, from location)"
            self.loading = False
        self.set_landscape(L)

    def on_veg_upload(self):
        if not self.veg_file.value:
            return
        self.uploaded_veg_text = self.veg_file.value.decode("utf-8", errors="replace")
        if self.veg_select.value != "Uploaded class grid":
            self.veg_select.value = "Uploaded class grid"   # this calls apply_vegetation
        else:
            self.apply_vegetation()

    # ---- landscape and vegetation ----
    def set_landscape(self, L):
        self.landscape_raw = L
        self.terrain_status.object = f"**Terrain:** {L.source}"
        self.apply_vegetation(rebuild_static=False, force=True)
        self.refresh_static()
        self.reset()

    def apply_vegetation(self, rebuild_static=True, force=False):
        if self.loading and not force:
            return
        L = self.landscape_raw
        uploaded = None
        if self.veg_select.value == "Uploaded class grid" and self.uploaded_veg_text:
            try:
                uploaded = parse_veg_text(self.uploaded_veg_text, L.shape)
            except Exception as exc:
                self.veg_status.object = f"⚠ Couldn't read the class grid: {exc}"
        veg, note = make_vegetation(self.veg_select.value, L, uploaded)
        self.veg_status.object = note
        self.model.set_landscape(L, veg)           # new slope, fuel and coefficients
        if rebuild_static:
            self.refresh_static()
            self.reset()

    # ---- drawing ----
    def refresh_static(self):
        """Redraw what only changes with the landscape: relief, fuel tint, contours."""
        m = self.model
        L = m.landscape
        W, H = float(m.x[-1]), float(m.y[-1])
        fig = self.fire_fig
        fig.x_range.start, fig.x_range.end = 0, W
        fig.y_range.start, fig.y_range.end = 0, H
        fig.frame_height = int(np.clip(FRAME * H / W, 250, 800))   # keep the aspect ratio
        geo = dict(x=[0], y=[0], dw=[W], dh=[H])
        relief = float(L.z.max() - L.z.min())
        shade = hillshade(L.z, L.dx, L.dy, exaggeration=1.0 if relief > 50 else 3.0)
        self.src_shade.data = dict(image=[(0.25 + 0.75 * shade).astype(np.float32)], **geo)
        self.src_veg.data = dict(image=[m.veg.astype(np.float32)], **geo)
        # contours are rebuilt because the number of levels can change
        if self.contour_renderer is not None:
            fig.renderers = [r for r in fig.renderers if r is not self.contour_renderer]
            self.contour_renderer = None
        if relief > 1.0:                           # skip contours on flat ground
            step = nice_step(relief, 12)
            levels = np.arange(np.ceil(L.z.min() / step) * step, L.z.max(), step)
            if len(levels):
                self.contour_renderer = fig.contour(m.x, m.y, L.z, levels, line_color="#000",
                                                    line_alpha=0.35, line_width=0.8)
                rs = [r for r in fig.renderers if r is not self.contour_renderer]
                rs.insert(2, self.contour_renderer)    # just above the fuel tint
                fig.renderers = rs
        self.refresh_labels()
        self.toggle_layers()

    def refresh_labels(self):
        """Fuel class names, and ▲ high / ▼ low points with their elevation."""
        m = self.model
        z = m.landscape.z
        W, H = float(m.x[-1]), float(m.y[-1])

        def at(i, j):                              # cell (row i, column j) -> map position [m]
            return (float(np.clip(m.x[j], 0.07 * W, 0.93 * W)),     # keep labels on the map
                    float(np.clip(m.y[i], 0.05 * H, 0.95 * H)))
        xs, ys, texts = [], [], []
        for c, i, j in veg_label_spots(m.veg):
            x, y = at(i, j)
            xs.append(x); ys.append(y); texts.append(VEG_CLASSES[c].name)
        self.src_veg_labels.data = dict(x=xs, y=ys, text=texts)

        marks = dict(x=[], y=[], marker=[], color=[], text=[])
        if z.max() - z.min() > 5.0:                # no markers on (nearly) flat ground
            for kind, marker, color, word in (("max", "triangle", "#fff", "high"),
                                              ("min", "inverted_triangle", "#7fd3ff", "low")):
                for i, j in local_extremes(z, kind):
                    x, y = at(i, j)
                    marks["x"].append(x); marks["y"].append(y)
                    marks["marker"].append(marker); marks["color"].append(color)
                    marks["text"].append(f"{word} {z[i, j]:,.0f} m")
        self.src_terrain_marks.data = marks
        self.update_wind_arrow()

    def toggle_layers(self):
        self.veg_renderer.visible = self.show_veg.value
        if self.contour_renderer is not None:
            self.contour_renderer.visible = self.show_contours.value
        for r in (self.veg_labels, self.terrain_dots, self.terrain_labels):
            r.visible = self.show_labels.value

    def update_wind_arrow(self):
        m, p = self.model, self.params
        W, H = float(m.x[-1]), float(m.y[-1])
        th = np.radians(p.wind_dir)
        length = 0.06 * W + 0.006 * W * p.wind_speed   # longer arrow for stronger wind
        cx, cy = 0.12 * W, 0.86 * H                # arrow centre, top-left corner
        ux, uy = -np.sin(th), -np.cos(th)          # direction the wind blows toward
        a = self.wind_arrow
        a.x_start, a.y_start = cx - 0.5 * length * ux, cy - 0.5 * length * uy
        a.x_end, a.y_end = cx + 0.5 * length * ux, cy + 0.5 * length * uy
        a.visible = p.wind_speed > 0
        self.wind_label.x, self.wind_label.y = 0.02 * W, 0.955 * H
        self.wind_label.text = f"wind {p.wind_speed:.1f} m/s from {compass(p.wind_dir)}"

    def refresh_dynamic(self):
        """Redraw what changes every frame: temperature, charred area, readouts."""
        m = self.model
        W, H = float(m.x[-1]), float(m.y[-1])
        geo = dict(x=[0], y=[0], dw=[W], dh=[H])
        self.src_T.data = dict(image=[m.phi.astype(np.float32)], **geo)
        burned = m.burned_mask
        self.src_burn.data = dict(image=[np.where(burned, 1.0, np.nan).astype(np.float32)], **geo)
        try:
            self.perimeter.set_data(contour_data(m.x, m.y, burned.astype(float), [0.5]))
        except Exception:                          # some Bokeh versions fail on an empty contour
            pass
        self.refresh_readout()

    def refresh_readout(self):
        m, p = self.model, self.params
        A = m.burned_area
        co = m.coeffs
        slope = slope_degrees(m.dzdx, m.dzdy)

        def stat(label, val, sub=""):
            return (f"<div class='stat'><div class='lbl'>{label}</div><div class='val'>{val}</div>"
                    f"<div class='sub'>{sub}</div></div>")
        self.stats.object = "<div class='stat-grid'>" + "".join([
            stat("Simulation time t", mmss(m.t), f"{m.t:,.0f} s"),
            stat("Burned area (F = 0)", f"{A / M2_PER_HECTARE:,.2f} ha",
                 f"{A:,.0f} m² · {A / M2_PER_ACRE:,.1f} acres"),
            stat("Actively burning", f"{m.active_area:,.0f} m²", f"max φ = {m.phi.max():,.0f} °C"),
            stat("Burned-area growth", f"{m.spread_rate():,.1f} m²/s",
                 f"sim speed {self.sim_speed:,.0f}× real time" if self.sim_speed else "paused"),
        ]) + "</div>"

        warn = ""
        if p.scheme == "centered" and co["peclet_max"] > 2:
            warn += (f"<div class='warn'>⚠ The cell Péclet number is {co['peclet_max']:.1f}, above 2, "
                     "so centered convection may wiggle. Raise κ₀, refine the grid, or switch to "
                     "upwind (Advanced tab).</div>")
        if co["courant_max"] > 1:
            warn += (f"<div class='warn'>⚠ The Courant number is {co['courant_max']:.2f}, above 1. "
                     "ADI is still stable, but the front loses accuracy. Reduce Δt.</div>")
        ny, nx = m.phi.shape
        rows = [
            ("Wind push c_w·U", f"{p.wind_coupling * p.wind_speed:.2f} m/s toward "
                                f"{compass(p.wind_dir + 180)}"),
            ("Max |v| (wind + slope)", f"{np.hypot(m.vx, m.vy).max():.2f} m/s"),
            ("Terrain slope θ", f"mean {slope.mean():.1f}°, max {slope.max():.1f}°"),
            ("Grid", f"{nx} × {ny} cells · Δx = {m.dx:.1f} m · Δt = {p.dt:g} s"),
            ("Courant / cell Péclet", f"{co['courant_max']:.3f} / {co['peclet_max']:.2f}"),
        ]
        body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
        self.diag.object = f"<table class='diag'>{body}</table>{warn}"

    # ---- page layout ----
    def layout(self):
        sw = dict(sizing_mode="stretch_width")
        self.preset_box = pn.Column(self.preset_select, **sw)
        self.upload_box = pn.Column(
            pn.pane.Markdown("ESRI ASCII grid (`.asc`), or a text or CSV matrix of elevations "
                             "in metres. The **first row is north**.",
                             styles={"font-size": "11.5px"}, margin=(0, 8)),
            self.dem_file, self.dem_cellsize, self.sample_dem_dl, visible=False, **sw)
        self.location_box = pn.Column(
            self.site_select, pn.Row(self.lat_in, self.lon_in), self.loc_fig, self.fetch_btn,
            pn.pane.HTML(f"<small style='color:#777'>{ATTRIBUTION} Map tiles © Esri.</small>",
                         margin=(0, 8)),
            visible=False, **sw)

        fire_tab = pn.Column(
            section("Wind"), with_tip(self.wind_speed), with_tip(self.wind_dir),
            section("Heat transfer & fuel"), with_tip(self.kappa), with_tip(self.burn_rate),
            section("Ignition"), self.ignition_select, self.ignite_btn, self.click_ignite,
            name="Fire", **sw)
        land_tab = pn.Column(
            section("Terrain (DEM)"), self.terrain_source, self.domain_width, self.preset_box,
            self.upload_box, self.location_box, self.terrain_status,
            section("Vegetation / fuel"), self.veg_select,
            pn.pane.HTML("<small>Or upload a class grid (codes 0–9, first row = north):</small>",
                         margin=(0, 8)),
            self.veg_file, self.veg_status, pn.pane.HTML(veg_legend_html(), margin=(0, 8)),
            section("Map layers"), pn.Row(self.show_veg, self.show_contours, self.show_labels),
            name="Landscape", **sw)
        adv_tab = pn.Column(
            section("Combustion"), self.T_ign, with_tip(self.heat_yield), self.cooling,
            self.ignite_radius,
            section("Wind & slope coupling"), with_tip(self.wind_coupling),
            with_tip(self.slope_coeff), with_tip(self.slope_kappa),
            section("Numerics"),
            pn.pane.HTML("<small>Convection scheme</small>", margin=(0, 8)), self.scheme,
            with_tip(self.dt_slider), self.grid_select,
            pn.pane.Markdown(
                "The defaults were tuned by hand so fronts move about 0.25–1 m/s (the pace of a "
                "wind-driven fire; calm-air fires are slower), so a 1.5 km domain "
                "takes 15–45 simulated minutes. Use **Speed** above the map to fast-forward.",
                styles={"font-size": "11.5px"}, margin=(4, 8)),
            name="Advanced", **sw)
        sidebar = [pn.Column(self.scenario_select, self.scenario_btn, **sw),
                   pn.Tabs(fire_tab, land_tab, adv_tab, dynamic=False, **sw)]

        toolbar = pn.Row(self.play_btn, self.pause_btn, self.step_btn, self.reset_btn,
                         pn.Spacer(width=12), with_tip(self.spf_slider), align="center")
        left = pn.Column(toolbar, self.status, pn.pane.Bokeh(self.fire_fig), width=FRAME + 115)
        right = pn.Column(self.stats, self.area_fig, self.diag, width=360)
        info = pn.Tabs(("What am I seeing?", pn.Column(self.notes, sizing_mode="stretch_width")),
                       ("Model & method", pn.pane.Markdown(MODEL_MD, styles={"font-size": "12.5px"})),
                       sizing_mode="stretch_width")
        main = pn.Column(pn.FlexBox(left, right, flex_wrap="wrap", sizing_mode="stretch_width"),
                         info, sizing_mode="stretch_width")
        self.set_status("Ready. Click the map or press Ignite, then ▶ Play.")
        return pn.template.FastListTemplate(
            title="2-D Wildfire Propagation · ADI convection–diffusion + fuel feedback",
            sidebar=sidebar, main=[main], sidebar_width=330, accent="#c0392b",
            header_background="#5b1a12")


pn.extension("mathjax", raw_css=[CSS], notifications=False)     # load MathJax and our CSS
WildfireApp().layout().servable(title="2-D Wildfire Propagation")
