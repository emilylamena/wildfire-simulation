# 2-D Wildfire Propagation: ADI Convection–Diffusion with Fuel Feedback

GPGN 436/536 Final Project, Fall 2026

**Live app:** <https://emilylamena.github.io/wildfire-simulation/>

A wildfire spread simulator that runs entirely in the browser. The Python code runs in Pyodide
inside a Web Worker, so there's no server, and GitHub Actions publishes it to GitHub Pages.

## The Geophysical Problem

How do wind, slope and fuel type control how fast a wildfire spreads and what shape it takes?

- Fires run downwind as a fast head fire and back slowly into the wind (wind leans the flames
  forward to preheat new fuel, feeds the fire fresh oxygen, and carries burning embers ahead of
  the main fire).
- Fires run uphill much faster than downhill (rising heat preheats the unburned fuel above the
  flames, and on a slope the flames sit closer to the vegetation uphill).
- Grass burns fast and briefly; timber burns slowly and for a long time.
- Gaps in fuel (roads, rock, water) stop a fire unless enough heat gets across them.

In the app you can change the wind, diffusivity, burn rate, terrain, vegetation and ignition, and
watch the temperature, the charred area and the burned area over time, all in physical units.

## Where the Course Material Is

| Course topic | File | Function |
|---|---|---|
| Parabolic PDE (convection–diffusion) with a source term | `src/wildfire_sim/fire_model.py` | docstring at the top, `update_fields` |
| Initial and boundary conditions | `src/wildfire_sim/fire_model.py` | `reset`, `ignite`, `step` |
| Finite differences (A and C numbers) | `src/wildfire_sim/solver.py` | `build_adi_coefficients` |
| ADI time stepping (Module 05) | `src/wildfire_sim/solver.py` | `adi_step` |
| Thomas algorithm (Module 05) | `src/wildfire_sim/solver.py` | `TDMAsolver`, `TDMAsolver_batch` |
| Centered differences for slope | `src/wildfire_sim/landscape.py` | `terrain_gradient` |
| Verification against exact solutions | `notebooks/verification.ipynb` | |
| The fire terms (fuel, heat source, cooling, wind, slope), one at a time | `notebooks/how_the_fire_model_works.ipynb` | |

[docs/solver_walkthrough.md](docs/solver_walkthrough.md) goes through the PDE and the solver step by step.

## Governing Equations

$$\frac{\partial \phi}{\partial t} + \mathbf{v}\cdot\nabla\phi = \nabla\cdot(\kappa\nabla\phi) + Q - \lambda(\phi - T_{\mathrm{amb}}), \qquad \frac{\partial F}{\partial t} = -r \ \text{ while } \phi > T_{\mathrm{ign}},\ F>0, \qquad Q = H\,r$$

φ is temperature [°C] and F is the fuel left [–]. Burning fuel releases heat Q, the heat spreads
by diffusion and is pushed by wind and slope, and the neighbouring cells ignite. Once F = 0 a cell
is charred.

| Symbol | Meaning | Default | Units |
|---|---|---|---|
| κ₀ | base diffusivity | 5 | m²/s |
| r₀ | burn rate | 0.005 | 1/s |
| H | heat yield (temperature rise per unit of fuel) | 3000 | °C |
| T_ign | ignition temperature | 300 | °C |
| λ | cooling rate | 0.004 | 1/s |
| c_w | wind coupling, v_wind = c_w·U | 0.04 | – |
| c_s | slope coupling, v_slope = c_s·tan²θ uphill | 0.6 | m/s |
| Δx, Δt | grid spacing, time step | 11.8, 1 | m, s |

- **Initial conditions:** φ = 20 °C everywhere, ignition discs at 900 °C, F = F₀ from the vegetation.
- **Boundary conditions:** φ = 20 °C on all four edges (Dirichlet).
- With no wind or slope, fronts move about 0.25 m/s in timber, 0.4 m/s in shrub and 0.75 m/s in grass.
  These values were tuned by hand, not fitted to fire data: with wind they are the right order for
  a wind-driven fire, but real fires in calm air spread much more slowly.

## Numerical Method (Module 05)

- **ADI (Peaceman–Rachford):** each time step is an x-implicit half-step and a y-implicit
  half-step, so every row and then every column is a tridiagonal system. With constant
  coefficients it is exactly Module 05's `Solve_2D_Convection_Diffusion_homogeneous_Thomas`
  (checked in `tests/test_solver.py`); here κ and **v** can change from cell to cell.
- **Thomas algorithm:** solves each tridiagonal system in O(N). The batched version solves all
  rows (or columns) at once with NumPy, which is about 15× faster.
- **Splitting:** burn for Δt/2, ADI for Δt, burn for Δt/2. The burning step uses the exact
  solution of its ODE.

## Verification ([notebooks/verification.ipynb](notebooks/verification.ipynb))

- **Test problem:** a Gaussian hot spot carried by a uniform wind while it diffuses
  (κ = 5 m²/s, **v** = (0.5, 0.25) m/s). The exact solution is a Gaussian that drifts and spreads;
  the notebook derives it (heat-kernel solution plus a moving frame; Carslaw & Jaeger, Crank).
- **Result:** the maximum error is 4·10⁻³ against a peak of 0.29 at Δx = 10 m, and the solver is
  second order in both Δx and Δt (measured p ≈ 2.0).
- **Burning cell:** `combustion_step` matches the exact solution to about 10⁻¹² °C.

## Working Example with Expected Results

```bash
python examples/run_example.py
```

The expected output is in [examples/expected_output.txt](examples/expected_output.txt), and
`tests/test_example.py` checks it.

| Case | Expected result |
|---|---|
| A. Grass, 10 m/s west wind, 600 s | 109.7 ha burned; head fire 873 m east, backing fire 24 m west |
| B. Shrub on a 35° ridge, no wind, 1200 s | 26.9 ha burned; 372 m uphill, 18 m downhill |

In the app, the **Guided scenario** menu has two groups: **Tutorial steps** 1–6, which follow
`notebooks/how_the_fire_model_works.ipynb` (heat source off and on, wind, slope, fuel types,
everything together), and **Applications** (wind-driven grass fire, firebreak test, canyon, real
terrain). Each comes with notes on what to look for.

## Files

```
src/wildfire_sim/            the simulation (no interface code)
  solver.py                  Thomas algorithm + ADI          <- the course method
  fire_model.py              PDE, initial/boundary conditions, time loop, burning step
  landscape.py               slope, made-up terrains, vegetation, file reading
  geodata.py                 optional download of real elevation and land cover
app.py                       the interface (Panel/Bokeh); runs in the Pyodide Web Worker
notebooks/verification.ipynb             verification against exact solutions
notebooks/how_the_fire_model_works.ipynb the fire terms, one demo at a time
examples/                    working example and its expected output
tests/                       pytest checks (includes a copy of the Module 05 solver)
docs/solver_walkthrough.md   the PDE and solver explained step by step
data/                        sample DEM and vegetation grid for the upload buttons
scripts/build_site.py        builds the browser version
.github/workflows/deploy.yml test -> build -> publish to GitHub Pages
```

## Running It

```bash
python -m venv .venv
.venv/Scripts/activate              # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
pytest -q                           # tests
python examples/run_example.py      # working example
jupyter notebook notebooks/verification.ipynb
panel serve app.py --show           # the app, served by local Python
python scripts/build_site.py        # browser version -> ./site
python -m http.server -d site 8000  # open http://localhost:8000
```

To deploy, push to GitHub and set **Settings → Pages → Source** to **GitHub Actions**. Every push
to `main` then runs the tests, builds the site and publishes it.

## Browser Versions

| Component | Version / source |
|---|---|
| Pyodide | v0.29.3, from `cdn.jsdelivr.net/pyodide/v0.29.3` |
| Panel / Bokeh | 1.9.4 / 3.9.2, from `cdn.holoviz.org` |
| numpy, pillow, contourpy | the builds that come with Pyodide 0.29.3 |
| xyzservices, pyodide-http | installed by micropip |
| wildfire_sim 0.1.0 | this repository, packed into `app.resources.zip` |

The first visit downloads about 30 MB (cached afterwards), so it takes 10–30 s to start.

## Data Sources

- **Elevation:** AWS Terrain Tiles (Mapzen; SRTM, USGS 3DEP, GMTED, ETOPO1).
  <https://registry.opendata.aws/terrain-tiles/>
- **Land cover:** Esri / Impact Observatory / Microsoft Sentinel-2 10 m Land Use/Land Cover
  (2023), CC BY 4.0. <https://livingatlas.arcgis.com/landcover/>
- **Map tiles:** Esri World Topographic Map.

The browser downloads these directly, so the chosen coordinates are sent to those services.

## References

- Jin, G., & Shragge, J. GPGN436/536 Geophysical Computing, Module 05: *Parabolic PDEs*
  (course notebook, Colorado School of Mines; accessed Nov. 2026).
  <https://github.com/jinwar/GeophysicsComputing_GPGN436536>
- Peaceman, D. W., & Rachford, H. H. (1955). The numerical solution of parabolic and elliptic
  differential equations. *J. SIAM*, 3(1), 28–41.
- Thomas, L. H. (1949). Elliptic problems in linear difference equations over a network.
  Watson Sci. Comput. Lab. Report, Columbia University.
- Carslaw, H. S., & Jaeger, J. C. (1959). *Conduction of Heat in Solids* (2nd ed.). Oxford
  University Press.
- Crank, J. (1975). *The Mathematics of Diffusion* (2nd ed.). Oxford: Clarendon Press.
- Fischer, H. B., List, E. J., Koh, R. C. Y., Imberger, J., & Brooks, N. H. (1979). *Mixing in
  Inland and Coastal Waters*. Academic Press.
- Strang, G. (1968). On the construction and comparison of difference schemes.
  *SIAM J. Numer. Anal.*, 5(3), 506–517.
- Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland fuels.*
  USDA Forest Service Research Paper INT-115.
- Weber, R. O. (1991). Modelling fire spread through fuel beds. *Prog. Energy Combust. Sci.*,
  17, 67–82.
- Software: NumPy, Panel, Bokeh, Pyodide, contourpy, Pillow, xyzservices, Matplotlib, Jupyter.

## AI-Use Statement

I built this project with Claude Code (Anthropic, Claude Opus 5.5 model) as an AI coding
assistant. I chose the problem (2-D wildfire spread with fuel feedback), the numerical method
(Module 05 ADI + Thomas) and the features (wind, slope, vegetation, DEM upload, real-location
data), and made the main design decisions: default spread rates fast enough to watch, Module 05's centered
convection scheme as the default, real land-cover data, and a short verification notebook.

The AI assistant helped with:

- writing and organizing the simulation package, the Panel/Pyodide interface, the GitHub Actions
  workflow and the build script;
- extending the Module 05 ADI solver to variable coefficients and vectorizing the Thomas algorithm
  for faster computation;
- finding elevation and land-cover sources that work from the browser;
- writing the tests, the notebooks, the code comments and the documentation, and cleaning up the
  code for readability;
- debugging the browser build and tuning the default parameters by hand to give plausible spread rates.

I reviewed the code, ran the tests and notebooks, checked the results against the exact solutions
and the Module 05 code, and I understand that I am responsible for the scientific correctness of the submission.
