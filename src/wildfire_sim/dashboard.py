"""Panel + Bokeh dashboard for the wildfire simulation.

Runs unchanged under `panel serve app.py` (local Python) and in the browser
via `panel convert --to pyodide-worker` (Python in a Web Worker, no server).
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

from .geodata import ATTRIBUTION, lonlat_to_merc, load_location, merc_to_lonlat
from .model import M2_PER_ACRE, M2_PER_HECTARE, FireModel, FireParams
from .terrain import (PRESETS, hillshade, make_preset, parse_dem_text, regrid_landscape,
                      sample_dem_text, slope_degrees)
from .vegetation import (N_CLASSES, VEG_CLASSES, VEG_COLORS, VEG_PRESETS,
                         make_vegetation, parse_veg_text)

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
TRANSPARENT = (0, 0, 0, 0)
FRAME = 540                      # fire-map frame width [px]
FIRE_PALETTE = list(Inferno256[70:])

SPEED_NOTE = """
**About simulation speed.** The defaults are realistic: fire fronts move about
**0.25–1 m/s** (timber is slowest, grass is fastest), so crossing a 1.5 km domain takes
**15–45 minutes of simulated time**. To fast-forward:

* Raise **Steps per frame**. This runs more simulated seconds per screen update and
  doesn't change the physics.
* Raise **Time step Δt**. ADI is unconditionally stable, but Δt above about 3 s smears
  the front and delays ignition slightly.
* Lower the **Grid resolution**. Fewer cells means faster steps but a coarser front.

The *Sim speed* readout shows simulated seconds per real second.
"""

PHYSICS_MD = r"""
### Model

Temperature φ(x, y, t) [°C] and relative fuel load F(x, y, t) [–] obey

$$\frac{\partial \phi}{\partial t} + \mathbf{v}_{\mathrm{eff}}\cdot\nabla\phi
 = \nabla\cdot\left(\kappa\nabla\phi\right) + Q - \lambda(\phi - T_{\mathrm{amb}}),\qquad
 \frac{\partial F}{\partial t} = -r \;\text{ while } \phi > T_{\mathrm{ign}},\ F>0$$

with heat source Q = H·r [°C/s]. When F reaches 0 the cell can't burn again: it joins
the charred perimeter and cools.

* **Transport:** 2-D Peaceman–Rachford **ADI**. Each half-step is solved with the
  **Thomas algorithm**, in GPGN436 Module 05 style, generalized to cell-varying
  κ(x,y) and **v**(x,y). The convection scheme is centered (Module 05) by default,
  with upwind as an option.
* **Coupling:** Strang splitting. Each step runs reaction(Δt/2), then ADI(Δt), then
  reaction(Δt/2).
* **Wind:** **v**_w = c_w·U·(wind multiplier for the vegetation)·ŵ. The direction is
  where the wind blows **from**, in degrees clockwise from north.
* **Slope:** centered differences give ∂z/∂x and ∂z/∂y. The slope term
  **v**_s = c_s·tan²θ·n̂_upslope follows Rothermel's tan²θ slope factor, and
  preheating uses κ = κ₀·κ_veg·(1 + b_s tan²θ). Fires therefore run fast uphill and
  back slowly downhill.
* **Fuel:** F₀, κ multiplier, burn-rate multiplier and wind multiplier are set per
  vegetation class (see the legend).

κ and **v** are *effective front-scale* parameters representing radiation, convection
and turbulence. They are not molecular values.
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
    return f"{h:d} h {m:02d} min {s:02d} s" if h else f"{m:d} min {s:02d} s"


def _veg_legend_html():
    rows = "".join(
        f"<tr><td><span style='display:inline-block;width:12px;height:12px;"
        f"background:{c.color};border:1px solid #777;vertical-align:middle'></span></td>"
        f"<td>{c.code}</td><td>{c.name}</td><td>{c.F0:.2f}</td><td>{c.kappa_mult:.1f}</td>"
        f"<td>{c.rate_mult:.1f}</td><td>{c.wind_mult:.1f}</td></tr>" for c in VEG_CLASSES)
    return ("<table style='font-size:11px;border-collapse:collapse' cellpadding='2'>"
            "<tr><th></th><th>code</th><th>class</th><th>F₀ [–]</th><th>κ×</th><th>r×</th>"
            f"<th>wind×</th></tr>{rows}</table>")


class WildfireApp:
    def __init__(self):
        self._periodic = None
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
        # --- run controls
        self.play_btn = pn.widgets.Button(name="▶ Play", button_type="success", width=85)
        self.pause_btn = pn.widgets.Button(name="⏸ Pause", button_type="warning", width=85)
        self.reset_btn = pn.widgets.Button(name="⟲ Reset", button_type="danger", width=85)
        self.step_btn = pn.widgets.Button(name="Step ⏭", width=85)
        self.dt_slider = pn.widgets.FloatSlider(name="Time step Δt [s]", start=0.25, end=6.0,
                                                step=0.25, value=p.dt)
        self.spf_slider = pn.widgets.IntSlider(name="Steps per frame [–]", start=1, end=60,
                                               value=10)
        self.grid_select = pn.widgets.Select(name="Grid resolution (cells along longest side)",
                                             options=[64, 96, 128, 160, 200], value=self.n_grid)
        # --- main physics sliders
        self.wind_speed = pn.widgets.FloatSlider(name="Wind speed U [m/s]", start=0.0, end=25.0,
                                                 step=0.5, value=p.wind_speed)
        self.wind_dir = pn.widgets.IntSlider(name="Wind direction, blowing FROM [° from N]",
                                             start=0, end=355, step=5, value=int(p.wind_dir))
        self.kappa = pn.widgets.FloatSlider(name="Thermal diffusivity κ₀ [m²/s]", start=0.5,
                                            end=25.0, step=0.5, value=p.kappa)
        self.burn_rate = pn.widgets.FloatSlider(name="Fuel burn rate r₀ [1/s]", start=0.001,
                                                end=0.03, step=0.0005, value=p.burn_rate,
                                                format="0.0000")
        # --- ignition
        self.ignition_select = pn.widgets.Select(name="Ignition preset", options=IGNITION_PRESETS,
                                                 value="Center point")
        self.ignite_btn = pn.widgets.Button(name="🔥 Ignite preset", button_type="primary")
        self.click_ignite = pn.widgets.Checkbox(name="Click on the map to ignite", value=True)
        self.ignite_radius = pn.widgets.FloatSlider(name="Ignition radius [m]", start=5, end=100,
                                                    step=5, value=p.ignite_radius)
        # --- terrain
        self.terrain_source = pn.widgets.RadioButtonGroup(
            name="Terrain source", options=["Preset", "Upload DEM", "Location"], value="Preset",
            button_type="default")
        self.preset_select = pn.widgets.Select(name="Synthetic landscape", options=PRESETS,
                                               value="Steep mountain ridge")
        self.domain_width = pn.widgets.FloatSlider(name="Domain width [m]", start=500, end=6000,
                                                   step=100, value=1500)
        self.dem_file = pn.widgets.FileInput(accept=".asc,.txt,.csv,.dem,.xyz", multiple=False)
        self.dem_cellsize = pn.widgets.FloatInput(name="Cell size for plain-text grids [m]",
                                                  value=10.0, start=0.1)
        self.sample_dem_dl = pn.widgets.FileDownload(
            callback=lambda: io.StringIO(sample_dem_text()),
            filename="sample_dem.asc", label="⬇ Sample DEM (.asc)", button_type="light")
        self.site_select = pn.widgets.Select(name="Example locations",
                                             options=["(choose)"] + list(FIRE_SITES))
        self.lat_in = pn.widgets.FloatInput(name="Latitude [°N]", value=39.745, step=0.001,
                                            start=-84.9, end=84.9, width=130)
        self.lon_in = pn.widgets.FloatInput(name="Longitude [°E]", value=-105.245, step=0.001,
                                            start=-180, end=180, width=130)
        self.fetch_btn = pn.widgets.Button(name="🌐 Load terrain + land cover",
                                           button_type="primary")
        self.terrain_status = pn.pane.Markdown("", styles={"font-size": "12px"})
        # --- vegetation
        self.veg_select = pn.widgets.Select(name="Vegetation / fuel map", options=VEG_PRESETS,
                                            value=VEG_PRESETS[0])
        self.veg_file = pn.widgets.FileInput(accept=".txt,.csv,.asc", multiple=False)
        self.show_veg = pn.widgets.Checkbox(name="Show fuel map tint", value=True)
        self.show_contours = pn.widgets.Checkbox(name="Show elevation contours", value=True)
        self.veg_status = pn.pane.Markdown("", styles={"font-size": "12px"})
        # --- advanced
        self.T_ign = pn.widgets.FloatSlider(name="Ignition temperature T_ign [°C]", start=150,
                                            end=600, step=10, value=p.T_ign)
        self.heat_yield = pn.widgets.FloatSlider(name="Heat yield H [°C per unit fuel]",
                                                 start=500, end=6000, step=100,
                                                 value=p.heat_yield)
        self.cooling = pn.widgets.FloatSlider(name="Cooling rate λ [1/s]", start=0.0, end=0.05,
                                              step=0.001, value=p.cooling, format="0.000")
        self.wind_coupling = pn.widgets.FloatSlider(name="Wind coupling c_w [–]", start=0.0,
                                                    end=0.15, step=0.005, value=p.wind_coupling,
                                                    format="0.000")
        self.slope_coeff = pn.widgets.FloatSlider(name="Slope advection c_s [m/s]", start=0.0,
                                                  end=3.0, step=0.1, value=p.slope_coeff)
        self.slope_kappa = pn.widgets.FloatSlider(name="Slope preheating b_s [–]", start=0.0,
                                                  end=5.0, step=0.1, value=p.slope_kappa)
        self.scheme = pn.widgets.RadioButtonGroup(name="Convection scheme",
                                                  options=["centered", "upwind"],
                                                  value=p.scheme)
        self.readout = pn.pane.HTML("", sizing_mode="stretch_width")
        self.status = pn.pane.Alert("Ready. Press ▶ Play.", alert_type="info",
                                    sizing_mode="stretch_width")

    # ============================================================== fire map
    def _build_fire_map(self):
        m = self.model
        W, H = m.x[-1], m.y[-1]
        p = figure(title="Temperature φ over shaded relief (black = charred, F = 0)",
                   x_range=Range1d(0, W), y_range=Range1d(0, H),
                   frame_width=FRAME, frame_height=int(FRAME * H / W),
                   x_axis_label="Easting x [m]", y_axis_label="Northing y [m]",
                   tools="tap,pan,wheel_zoom,box_zoom,reset,save", toolbar_location="above",
                   background_fill_color="#222")
        p.width = p.height = None           # size from frame_* (Panel would default to 600)
        p.title.text_font_size = "13px"
        img = dict(x=[0], y=[0], dw=[W], dh=[H])
        self.src_shade = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))
        self.src_veg = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))
        self.src_burn = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))
        self.src_T = ColumnDataSource(dict(image=[np.zeros((2, 2))], **img))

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
        # wind arrow (axes-fraction placement, updated on change)
        self.wind_arrow = Arrow(end=VeeHead(size=12, fill_color="#7fd3ff", line_color="#7fd3ff"),
                                line_color="#7fd3ff", line_width=3, x_start=0, y_start=0,
                                x_end=0, y_end=0)
        p.add_layout(self.wind_arrow)
        self.wind_label = Label(x=0, y=0, text="", text_color="#7fd3ff", text_font_size="11px",
                                background_fill_color="#000", background_fill_alpha=0.4)
        p.add_layout(self.wind_label)
        # tap -> python (via a synced data source; works in server + pyodide)
        self.src_tap = ColumnDataSource(dict(x=[], y=[]))
        p.js_on_event("tap", CustomJS(args=dict(s=self.src_tap),
                                      code="s.data = {x: [cb_obj.x], y: [cb_obj.y]};"))
        self.fire_fig = p

    def _build_area_plot(self):
        p = figure(title="Burned area vs. time", height=260, sizing_mode="stretch_width",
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
        p = figure(x_axis_type="mercator", y_axis_type="mercator", height=260,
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
        self.src_tap.on_change("data", self._on_tap)
        self.src_loc_tap.on_change("data", self._on_loc_tap)

        live = {self.wind_speed: "wind_speed", self.wind_dir: "wind_dir", self.kappa: "kappa",
                self.burn_rate: "burn_rate", self.T_ign: "T_ign", self.heat_yield: "heat_yield",
                self.cooling: "cooling", self.wind_coupling: "wind_coupling",
                self.slope_coeff: "slope_coeff", self.slope_kappa: "slope_kappa",
                self.scheme: "scheme", self.dt_slider: "dt", self.ignite_radius: "ignite_radius"}
        for w, name in live.items():
            w.param.watch(lambda e, n=name: self._on_param(n, e.new), "value")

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

    # ============================================================ run control
    def play(self):
        if self._periodic is None:
            self._periodic = pn.state.add_periodic_callback(self._advance, period=60)
        elif not self._periodic.running:
            self._periodic.start()
        self._last_tick = None
        self.status.object, self.status.alert_type = "Running…", "success"

    def pause(self):
        if self._periodic is not None and self._periodic.running:
            self._periodic.stop()
        self._sim_speed = 0.0
        self.status.object, self.status.alert_type = "Paused.", "warning"
        self._refresh_dynamic()

    def reset(self, ignite=True):
        self.pause()
        self.model.reset()
        self.src_hist.data = dict(t=[0.0], area=[0.0], active=[0.0])
        if ignite:
            self.model.ignite_preset(self.ignition_select.value)
        self._out_frames = 0
        self.status.object, self.status.alert_type = (
            "Reset. Click the map or use 🔥 Ignite, then press ▶ Play.", "info")
        self._refresh_dynamic()

    def _advance(self):
        t0 = time.perf_counter()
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
        self._step_ms = 1000 * (time.perf_counter() - t0)
        # auto-pause when the fire is out
        if m.active_area == 0 and m.phi.max() < m.params.T_ign:
            self._out_frames += 1
            if self._out_frames > 3 and self._periodic is not None and self._periodic.running:
                self.pause()
                self.status.object = (f"🔥 Fire is out after {_mmss(m.t)}. Burned area "
                                      f"{m.burned_area:,.0f} m². Ignite again or Reset.")
                self.status.alert_type = "secondary"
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
        self.status.object = f"Ignited '{self.ignition_select.value}' ({n} cells)."
        self._refresh_dynamic()

    def _on_tap(self, attr, old, new):
        if not self.click_ignite.value or not new.get("x"):
            return
        x, y = float(new["x"][0]), float(new["y"][0])
        m = self.model
        if 0 <= x <= m.x[-1] and 0 <= y <= m.y[-1]:
            m.ignite(x, y)
            iy = int(round(y / m.dy)); ix = int(round(x / m.dx))
            veg = VEG_CLASSES[int(m.veg[min(iy, m.veg.shape[0] - 1), min(ix, m.veg.shape[1] - 1)])]
            warn = " – no fuel here, so it will just cool." if veg.F0 == 0 else ""
            self.status.object = f"Ignited at x = {x:.0f} m, y = {y:.0f} m ({veg.name}){warn}"
            self._refresh_dynamic()

    def _on_grid(self, n):
        self.n_grid = int(n)
        if self.terrain_source.value == "Preset":
            self._load_preset()
        elif self.terrain_source.value == "Upload DEM" and self.uploaded_dem_text:
            self._on_dem_upload()
        else:
            self._set_landscape(regrid_landscape(self.landscape_raw, self.n_grid))

    def _on_width(self):
        if self.terrain_source.value == "Preset":
            self._load_preset()
        self._update_footprint()

    def _on_terrain_source(self):
        src = self.terrain_source.value
        self.preset_box.visible = src == "Preset"
        self.upload_box.visible = src == "Upload DEM"
        self.location_box.visible = src == "Location"
        self.domain_width.visible = src in ("Preset", "Location")
        if src == "Preset":
            self._load_preset()

    def _load_preset(self):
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
            self.terrain_status.object = f"⚠ Could not read DEM: {exc}"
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
        self.pause()
        self.fetch_btn.disabled = True
        self.terrain_status.object = f"⏳ Fetching elevation + land cover for {lat:.4f}, {lon:.4f}…"
        try:
            L = await load_location(lat, lon, W, self.n_grid)
        except Exception as exc:  # noqa: BLE001
            self.terrain_status.object = f"⚠ Download failed: {exc}"
            return
        finally:
            self.fetch_btn.disabled = False
        if L.landcover is not None:
            self.veg_select.value = "Land cover (real, from location)"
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
        self._apply_vegetation(rebuild_static=False)
        self._refresh_static()
        self.reset()

    def _apply_vegetation(self, rebuild_static=True):
        L = self.landscape_raw
        uploaded = None
        if self.veg_select.value == "Uploaded class grid" and self.uploaded_veg_text:
            try:
                uploaded = parse_veg_text(self.uploaded_veg_text, L.shape)
            except Exception as exc:  # noqa: BLE001
                self.veg_status.object = f"⚠ Could not read class grid: {exc}"
        veg, note = make_vegetation(self.veg_select.value, L, uploaded)
        self.veg_status.object = note
        self.model.set_landscape(L, veg)
        if rebuild_static:
            self._refresh_static()
            self.reset()

    # ============================================================ rendering
    def _refresh_static(self):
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
        # elevation contours
        if self.contour_renderer is not None:
            fig.renderers = [r for r in fig.renderers if r is not self.contour_renderer]
            self.contour_renderer = None
        if zr > 1.0:
            step = _nice_step(zr, 12)
            levels = np.arange(np.ceil(L.z.min() / step) * step, L.z.max(), step)
            if len(levels):
                self.contour_renderer = fig.contour(m.x, m.y, L.z, levels, line_color="#000",
                                                    line_alpha=0.35, line_width=0.8)
                # keep fire layers on top of the contours
                rs = [r for r in fig.renderers if r is not self.contour_renderer]
                rs.insert(2, self.contour_renderer)
                fig.renderers = rs
        self._contour_step = _nice_step(zr, 12) if zr > 1.0 else None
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
                                f"{self.params.wind_dir:.0f}°")

    def _refresh_dynamic(self):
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
        act = m.active_area
        co = m.coeffs
        ex, ey = m.effective_wind
        slope = slope_degrees(m.dzdx, m.dzdy)
        warn = ""
        if p.scheme == "centered" and co.peclet_max > 2:
            warn = (f"<div style='color:#b35c00'>⚠ Max cell Péclet number {co.peclet_max:.1f} "
                    "&gt; 2: the centered (Module 05) convection term may oscillate. Increase κ₀, "
                    "refine the grid, or switch to the upwind scheme.</div>")
        if co.courant_max > 1:
            warn += (f"<div style='color:#b35c00'>⚠ Courant number {co.courant_max:.2f} &gt; 1: "
                     "still stable (ADI), but the front loses accuracy. Reduce Δt.</div>")
        ny, nx = m.phi.shape
        rows = [
            ("Simulation time t", f"{m.t:,.0f} s  ({_mmss(m.t)})"),
            ("Burned area (F = 0)", f"<b>{A:,.0f} m²</b> = {A / M2_PER_HECTARE:,.2f} ha "
                                    f"= {A / M2_PER_ACRE:,.2f} acres"),
            ("Actively burning", f"{act:,.0f} m²"),
            ("Burned-area growth", f"{m.spread_rate():,.1f} m²/s"),
            ("Max temperature φ", f"{m.phi.max():,.0f} °C"),
            ("Wind advection |v_w|", f"{np.hypot(ex, ey):.2f} m/s (before fuel multiplier)"),
            ("Max |v_eff| (wind + slope)", f"{np.hypot(m.vx, m.vy).max():.2f} m/s"),
            ("Terrain slope θ", f"mean {slope.mean():.1f}°, max {slope.max():.1f}°"),
            ("Grid", f"{nx} × {ny} cells, Δx = {m.dx:.1f} m, Δy = {m.dy:.1f} m"),
            ("Courant |v|Δt/Δx, cell Péclet |v|Δx/κ",
             f"{co.courant_max:.3f}, {co.peclet_max:.2f}"),
            ("Sim speed", f"{self._sim_speed:,.0f} simulated s per real s"
                          if self._sim_speed else "–"),
        ]
        body = "".join(f"<tr><td style='color:#555;padding-right:10px'>{k}</td><td>{v}</td></tr>"
                       for k, v in rows)
        self.readout.object = (f"<table style='font-size:12.5px;line-height:1.45'>{body}</table>"
                               f"{warn}")

    # =============================================================== layout
    def layout(self):
        self.preset_box = pn.Column(self.preset_select)
        self.upload_box = pn.Column(
            pn.pane.Markdown("Upload an ESRI ASCII grid (`.asc`), or a plain text or CSV "
                             "matrix of elevations in metres. The **first row is north**.",
                             styles={"font-size": "12px"}),
            self.dem_file, self.dem_cellsize, self.sample_dem_dl, visible=False)
        self.location_box = pn.Column(
            self.site_select, pn.Row(self.lat_in, self.lon_in), self.loc_fig, self.fetch_btn,
            pn.pane.Markdown(f"<small>{ATTRIBUTION} Map tiles © Esri.</small>"),
            visible=False)

        run_card = pn.Card(
            pn.Row(self.play_btn, self.pause_btn), pn.Row(self.reset_btn, self.step_btn),
            self.spf_slider, self.dt_slider, self.grid_select,
            pn.pane.Markdown(SPEED_NOTE, styles={"font-size": "12px"}),
            title="▶ Simulation", collapsed=False)
        fire_card = pn.Card(self.wind_speed, self.wind_dir, self.kappa, self.burn_rate,
                            title="🌬 Wind & fire", collapsed=False)
        ign_card = pn.Card(self.ignition_select, self.ignite_btn, self.click_ignite,
                           self.ignite_radius, title="🔥 Ignition", collapsed=False)
        terrain_card = pn.Card(self.terrain_source, self.domain_width, self.preset_box,
                               self.upload_box, self.location_box, self.terrain_status,
                               title="⛰ Terrain (DEM)", collapsed=False)
        veg_card = pn.Card(
            self.veg_select,
            pn.pane.Markdown("Upload a class grid with integer codes 0–9 (first row = north):",
                             styles={"font-size": "12px"}),
            self.veg_file, self.veg_status, self.show_veg, self.show_contours,
            pn.pane.HTML(_veg_legend_html()), title="🌲 Vegetation & fuel", collapsed=True)
        adv_card = pn.Card(self.T_ign, self.heat_yield, self.cooling, self.wind_coupling,
                           self.slope_coeff, self.slope_kappa,
                           pn.pane.Markdown("Convection scheme", margin=(0, 10)), self.scheme,
                           title="⚙ Advanced physics", collapsed=True)

        main = pn.FlexBox(
            pn.Column(self.status, pn.pane.Bokeh(self.fire_fig), width=FRAME + 140),
            pn.Column(pn.pane.Markdown("### Readouts"), self.readout, self.area_fig,
                      pn.pane.Markdown(PHYSICS_MD, styles={"font-size": "12.5px"}),
                      sizing_mode="stretch_width", min_width=320, max_width=620),
            flex_wrap="wrap", sizing_mode="stretch_width")
        tmpl = pn.template.FastListTemplate(
            title="2-D Wildfire Propagation: ADI Convection–Diffusion + Fuel Feedback",
            sidebar=[run_card, fire_card, ign_card, terrain_card, veg_card, adv_card],
            main=[main], sidebar_width=340, accent="#c0392b", header_background="#5b1a12")
        return tmpl


def create_app():
    pn.extension("mathjax", notifications=False)
    app = WildfireApp()
    return app.layout()
