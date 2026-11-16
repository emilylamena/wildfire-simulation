# 2-D Wildfire Propagation: ADI Convection–Diffusion with Fuel Feedback

GPGN436/536 final project. This is an interactive wildfire simulation that runs **entirely in the
browser**: Python (NumPy + Panel) runs in a Web Worker through **Pyodide**, so there is no
backend server. It deploys to GitHub Pages through GitHub Actions.

The transport solver is the **Alternating Direction Implicit (ADI) + Thomas algorithm** scheme
from Module 05 (*Parabolic PDEs*). Here it is generalized to cell-varying coefficients and
coupled to a fuel-depletion combustion model, real or synthetic terrain, and vegetation maps.

## Physics

Temperature φ(x, y, t) [°C] and relative fuel load F(x, y, t) [–]:

$$\frac{\partial \phi}{\partial t} + \mathbf{v}_{\mathrm{eff}}\cdot\nabla\phi = \nabla\cdot(\kappa\nabla\phi) + Q - \lambda(\phi - T_{\mathrm{amb}})$$

$$\frac{\partial F}{\partial t} = -r(x,y)\quad\text{where }\phi > T_{\mathrm{ign}}\text{ and }F>0,\qquad Q = H\,r$$

| Symbol | Meaning | Default | Units |
|---|---|---|---|
| κ₀ | effective thermal diffusivity (front-scale: radiation + turbulence) | 5 | m²/s |
| r₀ | fuel burn rate (fraction of a full load per second) | 0.005 | 1/s |
| H | heat yield (temperature rise per unit fuel burned) | 3000 | °C |
| T_ign | ignition temperature | 300 | °C |
| λ | Newtonian cooling rate | 0.004 | 1/s |
| c_w | wind coupling: front advection per unit wind speed | 0.04 | – |
| c_s | slope advection at tan θ = 1 | 0.6 | m/s |
| b_s | slope preheating factor on κ | 1.0 | – |
| Δx, Δt | grid spacing, time step | 11.8, 1 | m, s |

**Effective transport fields**

* Wind: **v**_w = c_w · U · wind×(veg) · ŵ, where the direction is the one the wind blows **from**,
  in degrees clockwise from north.
* Slope: ∂z/∂x and ∂z/∂y come from **centered finite differences** (one-sided on the edges).
  The slope advection is **v**_s = c_s · tan²θ · n̂_upslope, following Rothermel's (1972) tan²θ
  slope factor, so fires run uphill and back slowly downhill. Preheating gives
  κ = κ₀ · κ×(veg) · (1 + b_s tan²θ).
* Vegetation: each class sets F₀, κ×, r× and wind×.

| code | class | F₀ | κ× | r× | wind× |
|---|---|---|---|---|---|
| 0 | barren rock / bare ground | 0 | 1 | 0 | 1 |
| 1 | water | 0 | 1 | 0 | 1 |
| 2 | road / firebreak | 0 | 1 | 0 | 1 |
| 3 | grass / rangeland | 0.35 | 1.6 | 2.5 | 1.3 |
| 4 | shrub / brush | 0.70 | 1.0 | 1.0 | 1.0 |
| 5 | timber (dense forest) | 1.00 | 0.7 | 0.8 | 0.6 |
| 6 | cropland | 0.45 | 1.3 | 2.0 | 1.2 |
| 7 | wetland / flooded veg. | 0.20 | 0.5 | 0.5 | 0.8 |
| 8 | built-up / urban | 0.15 | 0.7 | 0.5 | 0.8 |
| 9 | snow / ice | 0 | 1 | 0 | 1 |

With the defaults, fronts spread at about **0.25 m/s in timber, 0.4 m/s in shrub and 0.75 m/s in
grass** with no wind or slope. These are realistic values, so a fire takes tens of minutes of
*simulated* time to cross the 1.5 km domain. **Steps per frame**, **Δt** and **Grid resolution**
let you fast-forward; the dashboard explains the trade-offs.

## Numerical method (adapted from Module 05)

Module 05 uses Peaceman–Rachford ADI with centered convection, scaled by 4. With
A = κΔt/Δx² and C = vΔt/Δx, its x-implicit operator is
`-(C+2A) U[i-1] + 4(1+A) U[i] + (C-2A) U[i+1]`. This project changes four things:

1. **Variable coefficients.** A and C become arrays, and κ uses conservative face averages
   κ₍ᵢ±½₎ = ½(κᵢ + κᵢ±₁). For constant coefficients the solver reproduces Module 05 to about
   1e-17 (`tests/test_solver.py`, `notebooks/verification.ipynb`).
2. **Batched Thomas algorithm.** `TDMAsolver_batch` is the same forward sweep and back
   substitution, vectorized across all grid lines. It is about 14× faster than calling the
   Module 05 `TDMAsolver` once per line, which matters inside Pyodide.
3. **Strang operator splitting** for combustion: reaction(Δt/2), then ADI(Δt), then
   reaction(Δt/2). Fuel is consumed linearly, so F reaches exactly 0 and the charred mask is
   permanent. Cooling is integrated exactly.
4. **Index convention `U[iy, ix]`** (rows = y). Module 05's `U[ix, iy]` displays with the axes
   swapped in `imshow`.

The convection term is centered (Module 05) by default. An upwind option is available in the
Advanced panel, and the dashboard warns when the cell Péclet number |v|Δx/κ exceeds 2 (where
centered schemes can oscillate) or when the Courant number exceeds 1.

## Terrain and land cover sources

* **Synthetic presets:** flat plain, steep mountain ridge, canyon (with a non-burnable creek),
  rolling hills, isolated peak.
* **Upload a DEM:** ESRI ASCII grid (`.asc`, with the header giving the cell size; geographic
  cell sizes in degrees are converted) or a plain whitespace/CSV matrix in metres. The
  **first row is north**. `data/sample_dem.asc` is an example.
* **Location on the globe:** click the map, or pick an example site such as the Marshall Fire,
  Camp Fire or Lahaina. The app then fetches:
  * elevation from **AWS Terrain Tiles** (Terrarium PNG; SRTM, USGS 3DEP, GMTED, ETOPO1;
    public, CORS-enabled), and
  * land cover from **Esri / Impact Observatory / Microsoft Sentinel-2 10 m Land Use/Land
    Cover** (2023, CC BY 4.0), mapped to the vegetation classes above.

  Both are fetched directly by the browser; the chosen coordinates are sent to those services.
* **Vegetation:** terrain-derived mix (timber on north-facing slopes, grass on south-facing
  slopes, rock on cliffs and high summits), a mix with a road firebreak, uniform fuels, real
  land cover, or an uploaded class grid (`data/sample_vegetation.txt`).

## Project layout

```
app.py                        Panel entry point (thin)
src/wildfire_sim/
  thomas.py                   TDMAsolver (Module 05, verbatim) + TDMAsolver_batch
  adi.py                      variable-coefficient ADI (build_adi_coefficients, adi_step)
  combustion.py               fuel depletion + heat source + cooling
  terrain.py                  presets, centered-difference slope, hillshade, DEM parsing
  vegetation.py               fuel classes, vegetation maps, land-cover mapping
  geodata.py                  Terrarium elevation + Esri land cover (pyfetch in browser)
  model.py                    FireModel: coupling, ignition, diagnostics
  dashboard.py                Panel/Bokeh dashboard
tests/                        pytest: Module 05 equivalence, analytic diffusion, physics checks
notebooks/verification.ipynb  figures comparing against Module 05 and fire scenarios
scripts/build_site.py         builds the static Pyodide site into ./site
.github/workflows/deploy.yml  test → build → deploy to GitHub Pages
data/                         sample DEM and vegetation grid for the upload widgets
```

## Running

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
pip install -e .
pytest -q                         # tests
panel serve app.py --show         # local Python server version
python scripts/build_site.py      # static browser build -> ./site
python -m http.server -d site 8000   # preview the Pyodide build at http://localhost:8000
```

## Deploying to GitHub Pages

1. Push this repository to GitHub.
2. In **Settings → Pages**, set **Source** to **GitHub Actions**.
3. Each push to `main` runs the tests, builds the site with
   `panel convert app.py --to pyodide-worker`, and publishes it. The `wildfire_sim` wheel is
   bundled into `app.resources.zip`, and micropip installs it in the worker together with the
   Pyodide packages numpy, pillow, contourpy and xyzservices.

The first page load downloads Pyodide and its packages (about 30 MB, cached afterwards), so
startup takes 10–30 s.
