"""Browser user interface for the 2-D wildfire simulation (Panel + Bokeh).

This file is ONLY the user interface. All physics and numerics live in the
importable package ``src/wildfire_sim`` (solver, model, terrain, vegetation),
which this file imports and drives.

Run locally:        panel serve app.py --show
Browser build:      python scripts/build_site.py
                    (runs `panel convert app.py --to pyodide-worker`: the Python
                    below then runs inside Pyodide in a Web Worker, and the page
                    only renders the Bokeh/Panel widgets, so the UI stays responsive)
"""
import io
import time

import numpy as np
import panel as pn
from bokeh.models import (Arrow, ColorBar, ColumnDataSource, CustomJS, HoverTool,
                          Label, LinearColorMapper, NumeralTickFormatter, Range1d,
                          VeeHead)
from bokeh.palettes import Greys256, Inferno256
from bokeh.plotting import figure
from bokeh.plotting.contour import contour_data

from wildfire_sim.geodata import ATTRIBUTION, load_location, lonlat_to_merc, merc_to_lonlat
from wildfire_sim.model import M2_PER_ACRE, M2_PER_HECTARE, FireModel, FireParams
from wildfire_sim.terrain import (PRESETS, hillshade, make_preset, parse_dem_text,
                                  regrid_landscape, sample_dem_text, slope_degrees)
from wildfire_sim.vegetation import (N_CLASSES, VEG_CLASSES, VEG_COLORS, VEG_PRESETS,
                                     make_vegetation, parse_veg_text)

# ============================================================================ config
IGNITION_PRESETS = ["Center point", "Upwind edge point", "West line (N-S)",
                    "Three spot fires", "Lowest valley point"]
FIRE_SITES = {
    "Golden, CO (Front Range foothills)": (39.745, -105.245),
    "Boulder, CO (Marshall Fire, 2021)": (39.955, -105.165),
    "Paradise, CA (Camp Fire, 2018)": (39.760, -121.615),
    "Pacific Palisades, CA (2025)": (34.065, -118.540),
    "Lahaina, HI (2023)": (20.880, -156.670),
    "Yosemite Valley, CA": (37.735, -119.600),
}

# Guided experiments: each sets up the model and says what to look for.
SCENARIOS = {
    "1 · Wind-driven grass fire": dict(
        terrain="Flat plain", veg="Uniform grass", wind_speed=10, wind_dir=270,
        ignition="West line (N-S)",
        notes="""**Wind-driven grass fire on flat ground.** A 10 m/s westerly wind blows across
a uniform grass field. Watch for:
* the **head fire** racing east (downwind) while the **backing fire** on the west edge barely moves;
* a burned-area curve that steepens as the front widens;
* the hot zone being several cells deep: grass burns out in about 30 s, so the charred (black)
  area follows closely behind the front.

Try **wind 0 m/s**: the line spreads equally both ways.""",
    ),
    "2 · Uphill run on a ridge": dict(
        terrain="Steep mountain ridge", veg="Uniform shrub / brush", wind_speed=0, wind_dir=270,
        ignition="Center point",
        notes="""**Slope effect, with no wind.** A fire starts on the western flank of a north–south ridge
whose slopes reach about 35°. Watch for:
* the front running **east, uphill** toward the crest much faster than it spreads west
  (downhill). This comes from the c_s·tan²θ upslope term in **v**_eff and from slope
  preheating of κ;
* the front slowing again on the far (downhill) side of the crest.

Try **Advanced → Slope advection c_s = 0** to switch the slope effect off.""",
    ),
    "3 · Firebreak test": dict(
        terrain="Flat plain", veg="Mixed + 100 m firebreak", wind_speed=6, wind_dir=180,
        ignition="Center point",
        notes="""**Can a 100 m firebreak stop the fire?** A 6 m/s southerly wind pushes the fire north
toward a cleared east–west strip with no fuel (F₀ = 0). Watch for:
* the front **stalling at the break**: heat still diffuses and advects into the strip, but
  cells with no fuel can't release any heat, so the strip only cools;
* now **reset and raise the wind to 12 m/s or more**: advection carries enough heat across the
  100 m gap to push the far side above T_ign, and the fire **jumps the break**.

In this model a break must be wider than a few heat-transfer lengths (about κ/|v|) to hold.
That is a simple analogue of radiant heating and spotting across real firebreaks.""",
    ),
    "4 · Canyon with a creek": dict(
        terrain="Canyon", veg="Mixed (terrain-derived)", wind_speed=5, wind_dir=270,
        ignition="Lowest valley point",
        notes="""**Canyon fire.** The fire starts on the canyon floor next to a creek, which can't burn.
Watch for:
* the fire **climbing both walls** (the upslope term points away from the floor on each side);
* the creek acting as a partial barrier;
* north-facing walls carrying more timber, which burns slowly, than south-facing walls,
  which carry grass.""",
    ),
    "5 · Fuel mosaic & merging fires": dict(
        terrain="Rolling hills", veg="Mixed (terrain-derived)", wind_speed=6, wind_dir=225,
        ignition="Three spot fires",
        notes="""**Mixed fuels and merging fires.** Three spot fires start in patchy grass, shrub and timber.
Watch for:
* fast spread through **grass** (tan), slower through **shrub**, and much slower through
  **timber** (dark green);
* fronts **merging**. Once they meet, the area between them has already burned (F = 0),
  so they stop: fires cannot burn the same fuel twice.""",
    ),
    "6 · Real terrain: Marshall Fire area": dict(
        location=(39.955, -105.165), width=2000, veg="Land cover (real, from location)",
        wind_speed=20, wind_dir=270, ignition="Upwind edge point",
        notes="""**Real elevation and land cover** near Superior/Louisville, CO, the site of the
December 2021 Marshall Fire, driven by extreme westerly downslope winds. The data come from
AWS Terrain Tiles and Esri/Impact Observatory 10 m land cover. Watch for:
* rapid eastward spread through **rangeland** (grass);
* **built-up** cells (red tint) burning slowly but still burning;
* **water** and roads acting as barriers.

This is a qualitative illustration, **not** a reconstruction of the real event.""",
    ),
}

TRANSPARENT = (0, 0, 0, 0)
FIRE_PALETTE = list(Inferno256[70:])
FRAME = 510                      # fire-map frame width [px]

CSS = """
:host, .bk-root { --sidebar-gap: 4px; }
.compact .bk-input-group { margin-bottom: 0 !important; }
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
#### Governing equations

Temperature φ(x, y, t) [°C] obeys a 2-D **convection–diffusion (parabolic) PDE** with a
combustion source and a cooling sink:

$$\frac{\partial \phi}{\partial t} + \mathbf{v}_{\mathrm{eff}}\cdot\nabla\phi
 = \nabla\cdot\left(\kappa\nabla\phi\right) + Q - \lambda(\phi - T_{\mathrm{amb}})$$

Fuel F(x, y, t) [–] is consumed while a cell burns:

$$\frac{\partial F}{\partial t} = -r \quad\text{if } \phi > T_{\mathrm{ign}} \text{ and } F > 0,
\qquad Q = H\,r$$

This is the feedback loop: burning fuel releases heat (Q), the heat spreads to neighbouring
cells, and those cells ignite once they pass T_ign. When F = 0 the cell can never burn
again (charred, black on the map).

| term | meaning | depends on |
|---|---|---|
| **v**_eff = c_w U ŵ + c_s tan²θ n̂ | wind + slope advection [m/s] | wind, terrain slope, fuel |
| κ = κ₀ κ_veg (1 + b_s tan²θ) | effective diffusivity [m²/s] | fuel, slope |
| r = r₀ r_veg | burn rate [1/s] | fuel |

#### Numerical method (GPGN436 Module 05)

* **Transport:** Peaceman–Rachford **ADI**. Each time step is split into an x-implicit
  half-step and a y-implicit half-step, so every grid row or column becomes a
  **tridiagonal** system, solved with the **Thomas algorithm** in O(N) operations. The
  convection term is centered by default (as in Module 05); upwind is an option.
* **Combustion:** solved cell by cell with **Strang splitting**: reaction for Δt/2, then
  ADI for Δt, then reaction for Δt/2.
* **Initial conditions:** φ = T_amb everywhere, ignition discs at T_ignite, and F = F₀(veg).
* **Boundary conditions:** Dirichlet, φ = T_amb on all four edges.
* **Slope:** centered finite differences, ∂z/∂x ≈ (z_{i+1} − z_{i−1}) / 2Δx.

Diagnostics: the Courant number |v|Δt/Δx (accuracy) and the cell Péclet number |v|Δx/κ.
With the centered scheme, Pe > 2 can produce wiggles.
κ and **v** are *effective front-scale* parameters representing radiation and turbulence,
not molecular values.
"""


def _nice_step(span, n=10):
    if span <= 0:
        return 1.0
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _mmss(t):
    m, s = divmod(int(round(t)), 60)
    h, m = divmod(m, 60)
    return f"{h:d} h {m:02d} min" if h else f"{m:d} min {s:02d} s"


def _compass(deg):
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def _veg_legend_html():
    rows = "".join(
        f"<tr><td><span style='display:inline-block;width:11px;height:11px;"
        f"background:{c.color};border:1px solid #777'></span></td>"
        f"<td>{c.code}</td><td>{c.name}</td><td>{c.F0:.2f}</td><td>{c.kappa_mult:.1f}</td>"
        f"<td>{c.rate_mult:.1f}</td><td>{c.wind_mult:.1f}</td></tr>" for c in VEG_CLASSES)
    return ("<details><summary>Fuel classes (codes for uploaded grids)</summary>"
            "<table style='font-size:11px;border-collapse:collapse' cellpadding='2'>"
            "<tr><th></th><th>code</th><th>class</th><th>F₀</th><th>κ×</th><th>r×</th>"
            f"<th>wind×</th></tr>{rows}</table></details>")

_TIPS = {}


def _slider(cls, description=None, **kw):
    """Create a slider; remember an optional help text (sliders have no
    built-in tooltip, so _t() adds an info icon next to them)."""
    w = cls(**kw)
    if description:
        _TIPS[id(w)] = description
    return w


def _t(w):
    """Widget with its info-icon tooltip, if it has one."""
    if id(w) not in _TIPS:
        return w
    return pn.Row(w, pn.widgets.TooltipIcon(value=_TIPS[id(w)], margin=(18, 0, 0, -6)),
                  sizing_mode="stretch_width")


def _section(title):
    return pn.pane.HTML(f"<div class='section-title'>{title}</div>",
                        sizing_mode="stretch_width", margin=(0, 5))


class WildfireApp:
    def __init__(self):
        self._periodic = None
        self._loading = False            # True while a scenario sets many widgets at once
        self.params = FireParams()
        self.n_grid = 128
        self.landscape_raw = make_preset("Steep mountain ridge", 1500.0, self.n_grid)
        self.uploaded_dem_text = None
        self.uploaded_veg_text = None
        veg, _ = make_vegetation(VEG_PRESETS[0], self.landscape_raw)
        self.model = FireModel(self.landscape_raw, veg, self.params)
        self._last_tick = None
        self._sim_speed = 0.0
        self._out_frames = 0

        self._build_widgets()
        self._build_fire_map()
        self._build_area_plot()
        self._build_location_map()
        self._wire()
        self._refresh_static()
        self.model.ignite_preset(self.ignition_select.value)
        self._refresh_dynamic()

    # =============================================================== widgets
    def _build_widgets(self):
        p = self.params
        sw = dict(sizing_mode="stretch_width", margin=(2, 8))
        # --- toolbar (above the map)
        self.play_btn = pn.widgets.Button(name="▶ Play", button_type="success", width=80)
        self.pause_btn = pn.widgets.Button(name="⏸ Pause", button_type="warning", width=80)
        self.step_btn = pn.widgets.Button(name="Step", width=60)
        self.reset_btn = pn.widgets.Button(name="⟲ Reset", button_type="danger",
                                           button_style="outline", width=80)
        self.spf_slider = _slider(pn.widgets.IntSlider, 
            name="Speed (steps per frame)", start=1, end=60, value=10, width=200,
            description="Simulated time steps computed between screen updates. Higher values "
                        "fast-forward without changing the physics.")
        self.status = pn.pane.HTML("", sizing_mode="stretch_width", margin=(6, 8))

        # --- scenario picker (top of sidebar)
        self.scenario_select = pn.widgets.Select(
            name="Guided scenario", options=["(custom)"] + list(SCENARIOS), value="(custom)",
            **sw)
        self.scenario_btn = pn.widgets.Button(name="Load scenario", button_type="primary",
                                              **sw)

        # --- Fire tab
        self.wind_speed = _slider(pn.widgets.FloatSlider, 
            name="Wind speed U [m/s]", start=0.0, end=25.0, step=0.5, value=p.wind_speed,
            description="10-m wind speed. The front advection speed is c_w·U (c_w is in the "
                        "Advanced tab).", **sw)
        self.wind_dir = _slider(pn.widgets.IntSlider, 
            name="Wind from [° from N]", start=0, end=355, step=5, value=int(p.wind_dir),
            description="Direction the wind blows FROM, clockwise from north: 270 = westerly "
                        "wind blowing toward the east.", **sw)
        self.kappa = _slider(pn.widgets.FloatSlider, 
            name="Diffusivity κ₀ [m²/s]", start=0.5, end=25.0, step=0.5, value=p.kappa,
            description="Effective thermal diffusivity (radiative + turbulent heat transfer "
                        "ahead of the flames). Larger values give faster, smoother fronts.", **sw)
        self.burn_rate = _slider(pn.widgets.FloatSlider, 
            name="Burn rate r₀ [1/s]", start=0.001, end=0.03, step=0.0005, value=p.burn_rate,
            format="0.0000",
            description="Fraction of a full fuel load consumed per second. A cell with load F₀ "
                        "burns for F₀/r seconds.", **sw)
        self.ignition_select = pn.widgets.Select(name="Ignition", options=IGNITION_PRESETS,
                                                 value="Center point", **sw)
        self.ignite_btn = pn.widgets.Button(name="Ignite", button_type="primary", **sw)
        self.click_ignite = pn.widgets.Checkbox(name="Click the map to ignite", value=True,
                                                margin=(4, 8))

        # --- Landscape tab
        self.terrain_source = pn.widgets.RadioButtonGroup(
            options=["Preset", "Upload DEM", "Location"], value="Preset",
            button_type="primary", button_style="outline", **sw)
        self.preset_select = pn.widgets.Select(name="Synthetic landscape", options=PRESETS,
                                               value="Steep mountain ridge", **sw)
        self.domain_width = _slider(pn.widgets.FloatSlider, name="Domain width [m]", start=500,
                                                   end=6000, step=100, value=1500, **sw)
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

        # --- Advanced tab
        self.T_ign = _slider(pn.widgets.FloatSlider, name="Ignition temperature T_ign [°C]", start=150,
                                            end=600, step=10, value=p.T_ign, **sw)
        self.heat_yield = _slider(pn.widgets.FloatSlider, 
            name="Heat yield H [°C per unit fuel]", start=500, end=6000, step=100,
            value=p.heat_yield, description="Temperature rise from burning one unit of fuel. "
                                            "Heat source Q = H·r.", **sw)
        self.cooling = _slider(pn.widgets.FloatSlider, name="Cooling rate λ [1/s]", start=0.0, end=0.05,
                                              step=0.001, value=p.cooling, format="0.000", **sw)
        self.wind_coupling = _slider(pn.widgets.FloatSlider, 
            name="Wind coupling c_w [–]", start=0.0, end=0.15, step=0.005,
            value=p.wind_coupling, format="0.000",
            description="Front advection speed per unit wind speed: v_w = c_w·U.", **sw)
        self.slope_coeff = _slider(pn.widgets.FloatSlider, 
            name="Slope advection c_s [m/s]", start=0.0, end=3.0, step=0.1, value=p.slope_coeff,
            description="Upslope advection speed at tan θ = 1 (45°). The slope velocity is "
                        "c_s·tan²θ (Rothermel-type).", **sw)
        self.slope_kappa = _slider(pn.widgets.FloatSlider, 
            name="Slope preheating b_s [–]", start=0.0, end=5.0, step=0.1, value=p.slope_kappa,
            description="κ is multiplied by (1 + b_s·tan²θ).", **sw)
        self.ignite_radius = _slider(pn.widgets.FloatSlider, name="Ignition radius [m]", start=5,
                                                    end=100, step=5, value=p.ignite_radius, **sw)
        self.scheme = pn.widgets.RadioButtonGroup(
            options=["centered", "upwind"], value=p.scheme, button_type="primary",
            button_style="outline", **sw)
        self.dt_slider = _slider(pn.widgets.FloatSlider, 
            name="Time step Δt [s]", start=0.25, end=6.0, step=0.25, value=p.dt,
            description="ADI is unconditionally stable, but Δt above about 3 s smears the front "
                        "and delays ignition. Watch the Courant number.", **sw)
        self.grid_select = pn.widgets.Select(name="Grid resolution [cells on longest side]",
                                             options=[64, 96, 128, 160, 200],
                                             value=self.n_grid, **sw)

        # --- outputs
        self.stats = pn.pane.HTML("", sizing_mode="stretch_width", margin=(4, 8))
        self.diag = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 8))
        self.notes = pn.pane.Markdown(
            "Pick a **guided scenario** in the sidebar, or click the map to light a fire and "
            "press **▶ Play**.", sizing_mode="stretch_width", styles={"font-size": "13px"})

    # ============================================================== fire map
    def _build_fire_map(self):
        m = self.model
        W, H = m.x[-1], m.y[-1]
        p = figure(title="Temperature φ over shaded relief  ·  black = charred (F = 0)",
                   x_range=Range1d(0, W), y_range=Range1d(0, H),
                   frame_width=FRAME, frame_height=int(FRAME * H / W),
                   x_axis_label="Easting x [m]", y_axis_label="Northing y [m]",
                   tools="tap,pan,wheel_zoom,box_zoom,reset,save", toolbar_location="above",
                   background_fill_color="#222")
        p.width = p.height = None                     # size from frame_* (not Panel's 600 px)
        p.title.text_font_size = "13px"
        img = dict(x=[0], y=[0], dw=[W], dh=[H])
        self.src_shade = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))
        self.src_veg = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))
        self.src_burn = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))
        self.src_T = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))

        # layer order: hillshade -> fuel tint -> contours -> charred -> temperature
        p.image("image", "x", "y", "dw", "dh", source=self.src_shade,
                color_mapper=LinearColorMapper(palette=Greys256, low=0.0, high=1.0))
        self.veg_renderer = p.image(
            "image", "x", "y", "dw", "dh", source=self.src_veg, global_alpha=0.38,
            color_mapper=LinearColorMapper(palette=VEG_COLORS, low=-0.5, high=N_CLASSES - 0.5))
        self.contour_renderer = None
        p.image("image", "x", "y", "dw", "dh", source=self.src_burn, global_alpha=0.82,
                color_mapper=LinearColorMapper(palette=["#141414"], low=0, high=1,
                                               nan_color=TRANSPARENT))
        self.T_mapper = LinearColorMapper(palette=FIRE_PALETTE, low=self.params.T_amb + 40,
                                          high=1200.0, low_color=TRANSPARENT)
        self.T_renderer = p.image("image", "x", "y", "dw", "dh", source=self.src_T,
                                  color_mapper=self.T_mapper, global_alpha=0.9)
        self.perimeter = p.contour(m.x, m.y, np.zeros(m.phi.shape), [0.5],
                                   line_color="#ffe08a", line_width=1.3, line_alpha=0.9)
        cb = ColorBar(color_mapper=self.T_mapper, title="Temperature φ [°C]", width=12,
                      title_text_font_size="11px", major_label_text_font_size="10px")
        p.add_layout(cb, "right")
        p.add_tools(HoverTool(renderers=[self.T_renderer],
                              tooltips=[("x [m]", "$x{0}"), ("y [m]", "$y{0}"),
                                        ("φ [°C]", "@image{0}")]))
        self.wind_arrow = Arrow(end=VeeHead(size=12, fill_color="#7fd3ff", line_color="#7fd3ff"),
                                line_color="#7fd3ff", line_width=3, x_start=0, y_start=0,
                                x_end=0, y_end=0)
        p.add_layout(self.wind_arrow)
        self.wind_label = Label(x=0, y=0, text="", text_color="#7fd3ff", text_font_size="11px",
                                background_fill_color="#000", background_fill_alpha=0.4)
        p.add_layout(self.wind_label)
        # Map clicks: JS writes the tap position into a data source that is synced
        # to Python (this works both under `panel serve` and in the Pyodide worker).
        self.src_tap = ColumnDataSource(dict(x=[], y=[]))
        p.js_on_event("tap", CustomJS(args=dict(s=self.src_tap),
                                      code="s.data = {x: [cb_obj.x], y: [cb_obj.y]};"))
        self.fire_fig = p

    def _build_area_plot(self):
        p = figure(title="Burned area vs. time", height=230, sizing_mode="stretch_width",
                   x_axis_label="Simulation time t [s]", y_axis_label="Area [m²]",
                   tools="pan,wheel_zoom,box_zoom,reset,save", toolbar_location="above")
        p.title.text_font_size = "13px"
        self.src_hist = ColumnDataSource(dict(t=[0.0], area=[0.0], active=[0.0]))
        p.line("t", "area", source=self.src_hist, line_width=2.5, color="#c0392b",
               legend_label="Burned (F = 0)")
        p.line("t", "active", source=self.src_hist, line_width=1.8, color="#f39c12",
               line_dash="dashed", legend_label="Actively burning")
        p.yaxis.formatter = NumeralTickFormatter(format="0,0")
        p.legend.location = "top_left"
        p.legend.label_text_font_size = "11px"
        p.add_tools(HoverTool(tooltips=[("t [s]", "@t{0}"), ("burned [m²]", "@area{0,0}"),
                                        ("burning [m²]", "@active{0,0}")], mode="vline"))
        self.area_fig = p

    def _build_location_map(self):
        import xyzservices.providers as xyz
        x0, y0 = lonlat_to_merc(self.lon_in.value, self.lat_in.value)
        span = 60_000
        p = figure(x_axis_type="mercator", y_axis_type="mercator", height=240,
                   sizing_mode="stretch_width",
                   x_range=Range1d(x0 - span, x0 + span), y_range=Range1d(y0 - span, y0 + span),
                   tools="tap,pan,wheel_zoom,reset", active_scroll="wheel_zoom",
                   title="Click to choose the domain centre")
        p.title.text_font_size = "12px"
        p.add_tile(xyz.Esri.WorldTopoMap)
        self.src_foot = ColumnDataSource(dict(x=[x0], y=[y0], w=[1.0], h=[1.0]))
        p.rect("x", "y", "w", "h", source=self.src_foot, fill_alpha=0.15, fill_color="red",
               line_color="red", line_width=2)
        self.src_loc_tap = ColumnDataSource(dict(x=[], y=[]))
        p.js_on_event("tap", CustomJS(args=dict(s=self.src_loc_tap),
                                      code="s.data = {x: [cb_obj.x], y: [cb_obj.y]};"))
        self.loc_fig = p
        self._update_footprint()

    # ================================================================ wiring
    def _wire(self):
        self.play_btn.on_click(lambda e: self.play())
        self.pause_btn.on_click(lambda e: self.pause())
        self.reset_btn.on_click(lambda e: self.reset())
        self.step_btn.on_click(lambda e: self._advance())
        self.ignite_btn.on_click(self._on_ignite_preset)
        self.scenario_btn.on_click(self._on_scenario)
        self.src_tap.on_change("data", self._on_tap)
        self.src_loc_tap.on_change("data", self._on_loc_tap)

        # sliders that change the physics live (no reset)
        live = {self.wind_speed: "wind_speed", self.wind_dir: "wind_dir", self.kappa: "kappa",
                self.burn_rate: "burn_rate", self.T_ign: "T_ign", self.heat_yield: "heat_yield",
                self.cooling: "cooling", self.wind_coupling: "wind_coupling",
                self.slope_coeff: "slope_coeff", self.slope_kappa: "slope_kappa",
                self.scheme: "scheme", self.dt_slider: "dt", self.ignite_radius: "ignite_radius"}
        for w, name in live.items():
            w.param.watch(lambda e, n=name: self._on_param(n, e.new), "value")

        # widgets that rebuild the landscape (and reset the fire)
        self.grid_select.param.watch(lambda e: self._on_grid(e.new), "value")
        self.terrain_source.param.watch(lambda e: self._on_terrain_source(), "value")
        self.preset_select.param.watch(lambda e: self._load_preset(), "value")
        self.domain_width.param.watch(lambda e: self._on_width(), "value")
        self.dem_file.param.watch(lambda e: self._on_dem_upload(), "value")
        self.dem_cellsize.param.watch(lambda e: self._on_dem_upload(), "value")
        self.site_select.param.watch(self._on_site, "value")
        self.lat_in.param.watch(lambda e: self._update_footprint(), "value")
        self.lon_in.param.watch(lambda e: self._update_footprint(), "value")
        self.fetch_btn.on_click(self._on_fetch)
        self.veg_select.param.watch(lambda e: self._apply_vegetation(), "value")
        self.veg_file.param.watch(lambda e: self._on_veg_upload(), "value")
        self.show_veg.param.watch(lambda e: self._toggle_layers(), "value")
        self.show_contours.param.watch(lambda e: self._toggle_layers(), "value")

    def _set_status(self, text, kind="info"):
        colors = {"info": "#e8f4fb", "run": "#e7f6ea", "pause": "#fff4e0", "done": "#f1eded",
                  "error": "#fde8e8"}
        self.status.object = (f"<div style='background:{colors[kind]};border-radius:6px;"
                              f"padding:6px 10px;font-size:13px'>{text}</div>")

    # ============================================================ run control
    def play(self):
        if self._periodic is None:
            self._periodic = pn.state.add_periodic_callback(self._advance, period=60)
        elif not self._periodic.running:
            self._periodic.start()
        self._last_tick = None
        self._set_status("▶ Running…", "run")

    def pause(self, quiet=False):
        if self._periodic is not None and self._periodic.running:
            self._periodic.stop()
        self._sim_speed = 0.0
        if not quiet:
            self._set_status("⏸ Paused.", "pause")
        self._refresh_dynamic()

    def reset(self, ignite=True):
        self.pause(quiet=True)
        self.model.reset()
        self.src_hist.data = dict(t=[0.0], area=[0.0], active=[0.0])
        if ignite:
            self.model.ignite_preset(self.ignition_select.value)
        self._out_frames = 0
        self._set_status("Ready. Click the map or press Ignite, then ▶ Play.")
        self._refresh_dynamic()

    def _advance(self):
        m = self.model
        m.step(self.spf_slider.value)
        now = time.perf_counter()
        if self._last_tick is not None and now > self._last_tick:
            inst = self.spf_slider.value * m.params.dt / (now - self._last_tick)
            self._sim_speed = inst if self._sim_speed == 0 else 0.8 * self._sim_speed + 0.2 * inst
        self._last_tick = now
        self.src_hist.stream(dict(t=[m.t], area=[m.history_area[-1]],
                                  active=[m.history_active[-1]]))
        self._refresh_dynamic()
        # auto-pause when the fire is out
        if m.active_area == 0 and m.phi.max() < m.params.T_ign:
            self._out_frames += 1
            if self._out_frames > 3 and self._periodic is not None and self._periodic.running:
                self.pause(quiet=True)
                self._set_status(f"Fire is out after {_mmss(m.t)}. Burned "
                                 f"{m.burned_area / M2_PER_HECTARE:,.1f} ha. Ignite again or "
                                 "reset.", "done")
        else:
            self._out_frames = 0

    # =============================================================== events
    def _on_param(self, name, value):
        self.model.update_params(**{name: value})
        if name == "T_ign":
            self.T_mapper.low = self.params.T_amb + 40
        self._update_wind_arrow()
        self._refresh_readout()

    def _on_ignite_preset(self, event=None):
        n = self.model.ignite_preset(self.ignition_select.value)
        self._set_status(f"Ignited '{self.ignition_select.value}' ({n} cells). Press ▶ Play.")
        self._refresh_dynamic()

    def _on_tap(self, attr, old, new):
        if not self.click_ignite.value or not new.get("x"):
            return
        x, y = float(new["x"][0]), float(new["y"][0])
        m = self.model
        if 0 <= x <= m.x[-1] and 0 <= y <= m.y[-1]:
            m.ignite(x, y)
            iy = min(int(round(y / m.dy)), m.veg.shape[0] - 1)
            ix = min(int(round(x / m.dx)), m.veg.shape[1] - 1)
            veg = VEG_CLASSES[int(m.veg[iy, ix])]
            warn = ". There's no fuel here, so it will just cool" if veg.F0 == 0 else ""
            self._set_status(f"Ignited at x = {x:.0f} m, y = {y:.0f} m ({veg.name}){warn}.")
            self._refresh_dynamic()

    async def _on_scenario(self, event=None):
        name = self.scenario_select.value
        if name not in SCENARIOS:
            return
        sc = SCENARIOS[name]
        self.pause(quiet=True)
        self._loading = True              # suppress per-widget rebuilds
        try:
            self.wind_speed.value = sc["wind_speed"]
            self.wind_dir.value = sc["wind_dir"]
            self.ignition_select.value = sc["ignition"]
            self.veg_select.value = sc["veg"]
            if "location" in sc:
                self.terrain_source.value = "Location"
                self.lat_in.value, self.lon_in.value = sc["location"]
                self.domain_width.value = sc.get("width", 2000)
            else:
                self.terrain_source.value = "Preset"
                self.preset_select.value = sc["terrain"]
        finally:
            self._loading = False
        self._show_terrain_boxes()
        self.notes.object = sc["notes"]
        if "location" in sc:
            await self._on_fetch()
        else:
            self._load_preset()
        self._set_status(f"Loaded <b>{name}</b>. Press ▶ Play.")

    def _on_grid(self, n):
        self.n_grid = int(n)
        if self.terrain_source.value == "Preset":
            self._load_preset()
        elif self.terrain_source.value == "Upload DEM" and self.uploaded_dem_text:
            self._on_dem_upload()
        else:
            self._set_landscape(regrid_landscape(self.landscape_raw, self.n_grid))

    def _on_width(self):
        if self._loading:
            return
        if self.terrain_source.value == "Preset":
            self._load_preset()
        self._update_footprint()

    def _show_terrain_boxes(self):
        src = self.terrain_source.value
        self.preset_box.visible = src == "Preset"
        self.upload_box.visible = src == "Upload DEM"
        self.location_box.visible = src == "Location"
        self.domain_width.visible = src in ("Preset", "Location")

    def _on_terrain_source(self):
        self._show_terrain_boxes()
        if not self._loading and self.terrain_source.value == "Preset":
            self._load_preset()

    def _load_preset(self):
        if self._loading:
            return
        L = make_preset(self.preset_select.value, self.domain_width.value, self.n_grid)
        self._set_landscape(L)

    def _on_dem_upload(self):
        if self.dem_file.value:
            self.uploaded_dem_text = self.dem_file.value.decode("utf-8", errors="replace")
        if not self.uploaded_dem_text:
            return
        try:
            L = parse_dem_text(self.uploaded_dem_text, self.dem_cellsize.value, self.n_grid,
                               name=self.dem_file.filename or "Uploaded DEM")
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.terrain_status.object = f"⚠ Couldn't read the DEM: {exc}"
            return
        self._set_landscape(L)

    def _on_site(self, event):
        if event.new in FIRE_SITES:
            lat, lon = FIRE_SITES[event.new]
            self.lat_in.value, self.lon_in.value = lat, lon
            x0, y0 = lonlat_to_merc(lon, lat)
            span = 25_000
            self.loc_fig.x_range.start, self.loc_fig.x_range.end = x0 - span, x0 + span
            self.loc_fig.y_range.start, self.loc_fig.y_range.end = y0 - span, y0 + span

    def _on_loc_tap(self, attr, old, new):
        if not new.get("x"):
            return
        lon, lat = merc_to_lonlat(float(new["x"][0]), float(new["y"][0]))
        self.lat_in.value, self.lon_in.value = round(float(lat), 4), round(float(lon), 4)

    def _update_footprint(self):
        x0, y0 = lonlat_to_merc(self.lon_in.value, self.lat_in.value)
        w = self.domain_width.value / np.cos(np.radians(self.lat_in.value))
        self.src_foot.data = dict(x=[x0], y=[y0], w=[w], h=[w])

    async def _on_fetch(self, event=None):
        lat, lon, W = self.lat_in.value, self.lon_in.value, self.domain_width.value
        self.pause(quiet=True)
        self.fetch_btn.disabled = True
        self._set_status(f"⏳ Downloading elevation + land cover for {lat:.4f}°, {lon:.4f}°…")
        try:
            L = await load_location(lat, lon, W, self.n_grid)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"⚠ Download failed: {exc}", "error")
            return
        finally:
            self.fetch_btn.disabled = False
        if L.landcover is not None and self.veg_select.value != "Land cover (real, from location)":
            self._loading = True
            self.veg_select.value = "Land cover (real, from location)"
            self._loading = False
        self._set_landscape(L)

    def _on_veg_upload(self):
        if not self.veg_file.value:
            return
        self.uploaded_veg_text = self.veg_file.value.decode("utf-8", errors="replace")
        if self.veg_select.value != "Uploaded class grid":
            self.veg_select.value = "Uploaded class grid"   # triggers _apply_vegetation
        else:
            self._apply_vegetation()

    # ======================================================= landscape/veg
    def _set_landscape(self, L):
        self.landscape_raw = L
        self.terrain_status.object = f"**Terrain:** {L.source}"
        self._apply_vegetation(rebuild_static=False, force=True)
        self._refresh_static()
        self.reset()

    def _apply_vegetation(self, rebuild_static=True, force=False):
        if self._loading and not force:
            return
        L = self.landscape_raw
        uploaded = None
        if self.veg_select.value == "Uploaded class grid" and self.uploaded_veg_text:
            try:
                uploaded = parse_veg_text(self.uploaded_veg_text, L.shape)
            except Exception as exc:  # noqa: BLE001
                self.veg_status.object = f"⚠ Couldn't read the class grid: {exc}"
        veg, note = make_vegetation(self.veg_select.value, L, uploaded)
        self.veg_status.object = note
        self.model.set_landscape(L, veg)
        if rebuild_static:
            self._refresh_static()
            self.reset()

    # ============================================================ rendering
    def _refresh_static(self):
        """Redraw everything that only changes with the landscape."""
        m = self.model
        L = m.landscape
        W, H = float(m.x[-1]), float(m.y[-1])
        fig = self.fire_fig
        fig.x_range.start, fig.x_range.end = 0, W
        fig.y_range.start, fig.y_range.end = 0, H
        fig.frame_height = int(np.clip(FRAME * H / W, 250, 800))
        geo = dict(x=[0], y=[0], dw=[W], dh=[H])
        zr = float(L.z.max() - L.z.min())
        shade = hillshade(L.z, L.dx, L.dy, exaggeration=1.0 if zr > 50 else 3.0)
        self.src_shade.data = dict(image=[(0.25 + 0.75 * shade).astype(np.float32)], **geo)
        self.src_veg.data = dict(image=[m.veg.astype(np.float32)], **geo)
        # elevation contours (rebuilt because the number of levels can change)
        if self.contour_renderer is not None:
            fig.renderers = [r for r in fig.renderers if r is not self.contour_renderer]
            self.contour_renderer = None
        if zr > 1.0:
            step = _nice_step(zr, 12)
            levels = np.arange(np.ceil(L.z.min() / step) * step, L.z.max(), step)
            if len(levels):
                self.contour_renderer = fig.contour(m.x, m.y, L.z, levels, line_color="#000",
                                                    line_alpha=0.35, line_width=0.8)
                rs = [r for r in fig.renderers if r is not self.contour_renderer]
                rs.insert(2, self.contour_renderer)      # above the fuel tint
                fig.renderers = rs
        self._toggle_layers()
        self._update_wind_arrow()

    def _toggle_layers(self):
        self.veg_renderer.visible = self.show_veg.value
        if self.contour_renderer is not None:
            self.contour_renderer.visible = self.show_contours.value

    def _update_wind_arrow(self):
        m = self.model
        W, H = float(m.x[-1]), float(m.y[-1])
        th = np.radians(self.params.wind_dir)
        L = 0.06 * W + 0.006 * W * self.params.wind_speed
        cx, cy = 0.12 * W, 0.86 * H
        ux, uy = -np.sin(th), -np.cos(th)
        a = self.wind_arrow
        a.x_start, a.y_start = cx - 0.5 * L * ux, cy - 0.5 * L * uy
        a.x_end, a.y_end = cx + 0.5 * L * ux, cy + 0.5 * L * uy
        a.visible = self.params.wind_speed > 0
        self.wind_label.x, self.wind_label.y = 0.02 * W, 0.955 * H
        self.wind_label.text = (f"wind {self.params.wind_speed:.1f} m/s from "
                                f"{_compass(self.params.wind_dir)}")

    def _refresh_dynamic(self):
        """Redraw everything that changes every frame."""
        m = self.model
        W, H = float(m.x[-1]), float(m.y[-1])
        geo = dict(x=[0], y=[0], dw=[W], dh=[H])
        self.src_T.data = dict(image=[m.phi.astype(np.float32)], **geo)
        burned = m.burned_mask
        self.src_burn.data = dict(image=[np.where(burned, 1.0, np.nan).astype(np.float32)], **geo)
        try:
            self.perimeter.set_data(contour_data(m.x, m.y, burned.astype(float), [0.5]))
        except Exception:  # noqa: BLE001 - empty contour on some bokeh versions
            pass
        self._refresh_readout()

    def _refresh_readout(self):
        m = self.model
        p = self.params
        A = m.burned_area
        co = m.coeffs
        ex, ey = m.effective_wind
        slope = slope_degrees(m.dzdx, m.dzdy)

        def stat(label, val, sub=""):
            return (f"<div class='stat'><div class='lbl'>{label}</div><div class='val'>{val}</div>"
                    f"<div class='sub'>{sub}</div></div>")
        self.stats.object = "<div class='stat-grid'>" + "".join([
            stat("Simulation time t", _mmss(m.t), f"{m.t:,.0f} s"),
            stat("Burned area (F = 0)", f"{A / M2_PER_HECTARE:,.2f} ha",
                 f"{A:,.0f} m² · {A / M2_PER_ACRE:,.1f} acres"),
            stat("Actively burning", f"{m.active_area:,.0f} m²",
                 f"max φ = {m.phi.max():,.0f} °C"),
            stat("Burned-area growth", f"{m.spread_rate():,.1f} m²/s",
                 f"sim speed {self._sim_speed:,.0f}× real time" if self._sim_speed else "paused"),
        ]) + "</div>"

        warn = ""
        if p.scheme == "centered" and co.peclet_max > 2:
            warn += (f"<div class='warn'>⚠ The cell Péclet number is {co.peclet_max:.1f}, above 2. "
                     "The centered convection term may oscillate. Raise κ₀, refine the grid, or "
                     "switch to upwind (Advanced tab).</div>")
        if co.courant_max > 1:
            warn += (f"<div class='warn'>⚠ The Courant number is {co.courant_max:.2f}, above 1. "
                     "The solver is still stable (ADI), but the front loses accuracy. "
                     "Reduce Δt.</div>")
        ny, nx = m.phi.shape
        rows = [
            ("Wind advection |v_w|", f"{np.hypot(ex, ey):.2f} m/s toward "
                                     f"{_compass(p.wind_dir + 180)}"),
            ("Max |v_eff| (wind + slope)", f"{np.hypot(m.vx, m.vy).max():.2f} m/s"),
            ("Terrain slope θ", f"mean {slope.mean():.1f}°, max {slope.max():.1f}°"),
            ("Grid", f"{nx} × {ny} cells · Δx = {m.dx:.1f} m · Δt = {p.dt:g} s"),
            ("Courant / cell Péclet", f"{co.courant_max:.3f} / {co.peclet_max:.2f}"),
        ]
        body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
        self.diag.object = f"<table class='diag'>{body}</table>{warn}"

    # =============================================================== layout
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
            _section("Wind"), _t(self.wind_speed), _t(self.wind_dir),
            _section("Heat transfer & fuel"), _t(self.kappa), _t(self.burn_rate),
            _section("Ignition"), self.ignition_select, self.ignite_btn, self.click_ignite,
            name="Fire", **sw)
        land_tab = pn.Column(
            _section("Terrain (DEM)"), self.terrain_source, self.domain_width, self.preset_box,
            self.upload_box, self.location_box, self.terrain_status,
            _section("Vegetation / fuel"), self.veg_select,
            pn.pane.HTML("<small>Or upload a class grid (codes 0–9, first row = north):</small>",
                         margin=(0, 8)),
            self.veg_file, self.veg_status, pn.pane.HTML(_veg_legend_html(), margin=(0, 8)),
            _section("Map layers"), pn.Row(self.show_veg, self.show_contours),
            name="Landscape", **sw)
        adv_tab = pn.Column(
            _section("Combustion"), self.T_ign, _t(self.heat_yield), self.cooling,
            self.ignite_radius,
            _section("Wind & slope coupling"), _t(self.wind_coupling), _t(self.slope_coeff),
            _t(self.slope_kappa),
            _section("Numerics"),
            pn.pane.HTML("<small>Convection scheme</small>", margin=(0, 8)), self.scheme,
            _t(self.dt_slider), self.grid_select,
            pn.pane.Markdown(
                "Defaults are realistic: fronts move about 0.25–1 m/s, so a 1.5 km domain "
                "takes 15–45 simulated minutes. Use **Speed** above the map to fast-forward.",
                styles={"font-size": "11.5px"}, margin=(4, 8)),
            name="Advanced", **sw)
        sidebar = [
            pn.Column(self.scenario_select, self.scenario_btn, **sw),
            pn.Tabs(fire_tab, land_tab, adv_tab, dynamic=False, **sw),
        ]

        toolbar = pn.Row(self.play_btn, self.pause_btn, self.step_btn, self.reset_btn,
                         pn.Spacer(width=12), _t(self.spf_slider), align="center")
        left = pn.Column(toolbar, self.status, pn.pane.Bokeh(self.fire_fig), width=FRAME + 115)
        right = pn.Column(self.stats, self.area_fig, self.diag,
                          width=360)
        info = pn.Tabs(("What am I seeing?", pn.Column(self.notes, sizing_mode="stretch_width")),
                       ("Model & method", pn.pane.Markdown(MODEL_MD,
                                                           styles={"font-size": "12.5px"})),
                       sizing_mode="stretch_width")
        main = pn.Column(pn.FlexBox(left, right, flex_wrap="wrap", sizing_mode="stretch_width"),
                         info, sizing_mode="stretch_width")
        self._set_status("Ready. Click the map or press Ignite, then ▶ Play.")
        return pn.template.FastListTemplate(
            title="2-D Wildfire Propagation · ADI convection–diffusion + fuel feedback",
            sidebar=sidebar, main=[main], sidebar_width=330, accent="#c0392b",
            header_background="#5b1a12")


def create_app():
    pn.extension("mathjax", raw_css=[CSS], notifications=False)
    return WildfireApp().layout()


create_app().servable(title="2-D Wildfire Propagation")
