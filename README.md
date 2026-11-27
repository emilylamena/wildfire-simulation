# 2-D Wildfire Propagation: ADI Convection–Diffusion with Fuel Feedback

**GPGN 436/536 Final Project, Fall 2026**

**Live app:** `https://<your-username>.github.io/<repo-name>/` *(replace after the first deploy)*

An interactive wildfire spread simulator that runs **entirely in the browser**. The Python
simulation runs in **Pyodide inside a Web Worker** (no backend server, no local Python), and
the site is deployed to **GitHub Pages** by **GitHub Actions**.

## The Geophysical Problem

How does a wildfire spread across real terrain? Wind, topographic slope and the fuel type each control the speed and shape of the fire front:

- fires run **downwind** as a fast "head fire" and back slowly into the wind;
- fires run **uphill** much faster than downhill;
- fuel type matters: grass burns fast and briefly, timber slowly and long;
- breaks in the fuel, such as roads, rock, water or cleared firebreaks, can stop the front,
  unless enough heat crosses them.

The app lets a user change these controls (wind speed and direction, diffusivity, burn rate,
terrain, vegetation, ignition) and see the advancing thermal front, the permanently charred
burned area, and the burned area through time, all with physical units.

## Governing equations

Temperature φ(x, y, t) [°C] obeys a **parabolic convection–diffusion PDE**, and fuel
F(x, y, t) [–] an ODE in every cell:

$$\frac{\partial \phi}{\partial t} + \mathbf{v}_{\mathrm{eff}}\cdot\nabla\phi = \nabla\cdot(\kappa\nabla\phi) + Q - \lambda(\phi - T_{\mathrm{amb}})$$

$$\frac{\partial F}{\partial t} = -r\quad\text{while }\phi > T_{\mathrm{ign}}\text{ and }F>0,\qquad Q = H\,r$$

- **Convection** v_eff = c_w U ŵ + c_s tan²θ n̂_up: wind plus a Rothermel-type slope term.
  The slope θ comes from **centered finite differences** of the DEM.
- **Diffusion** κ = κ₀ κ_veg (1 + b_s tan²θ): effective radiative and turbulent heat transfer
  ahead of the flames.
- **Source** Q = H r: heat released while fuel burns. This is the feedback loop: heat
  spreads, neighbouring cells ignite, and the fuel runs out (F = 0, charred).
- **Initial conditions:** φ = T_amb, F = F₀(vegetation), and ignition discs at 900 °C.
- **Boundary conditions:** Dirichlet φ = T_amb on all four edges.

| Symbol | Meaning | Default | Units |
|---|---|---|---|
| κ₀ | effective thermal diffusivity | 5 | m²/s |
| r₀ | fuel burn rate (fraction of a full load per second) | 0.005 | 1/s |
| H | heat yield (temperature rise per unit fuel) | 3000 | °C |
| T_ign | ignition temperature | 300 | °C |
| λ | Newtonian cooling rate | 0.004 | 1/s |
| c_w | wind coupling (front advection per unit wind speed) | 0.04 | – |
| c_s | slope advection at tan θ = 1 | 0.6 | m/s |
| b_s | slope preheating factor on κ | 1.0 | – |
| Δx, Δt | grid spacing, time step | 11.8, 1 | m, s |

With these defaults, fronts spread at about **0.25 m/s in timber, 0.4 m/s in shrub and
0.75 m/s in grass** with no wind or slope.

## Numerical method (adapted from GPGN436 Module 05)

- **Peaceman–Rachford ADI.** Each Δt is split into an x-implicit and a y-implicit half-step,
  so every grid row or column becomes a **tridiagonal** system, solved with the **Thomas
  algorithm**. This is Module 05's `Solve_2D_Convection_Diffusion_homogeneous_Thomas`,
  generalized to cell-varying κ(x,y) and **v**(x,y) with conservative face-averaged κ.
  Convection is centered (Module 05) by default, with upwind as an option.
- **Batched Thomas solver.** The same algorithm, vectorized across all grid lines at once.
  It's about 15× faster, which keeps the app interactive in Pyodide.
- **Strang splitting:** reaction(Δt/2), then ADI(Δt), then reaction(Δt/2). The reaction step
  integrates the burning and cooling ODE **exactly**.

See **[docs/solver_walkthrough.md](docs/solver_walkthrough.md)** for a step-by-step
explanation that follows the code.

## Verification (notebook: [notebooks/verification.ipynb](notebooks/verification.ipynb))

The notebook imports the same `wildfire_sim` code the app uses and runs in about 30 s.

- **Test problem.** A Gaussian hot spot carried by a uniform wind on flat ground with no
  fuel. It uses the app's default κ = 5 m²/s and a wind advection of (0.5, 0.25) m/s, and
  exercises diffusion, convection, ADI, the Thomas algorithm and the boundary conditions.
  Its exact solution is a Gaussian that drifts with the wind and spreads by diffusion.
- **Results.** The maximum error is 4·10⁻³ at Δx = 10 m, against a peak value of 0.29.
  The solver is **2nd order in Δx** (p = 1.87 → 2.01) and **2nd order in Δt** (p = 2.00).
- **Fire step.** A single burning cell is compared with the exact solution of its ODE;
  `combustion_step` matches it to about 10⁻¹² °C for every Δt.

The notebook ends with the agreement, the discrepancies (a small phase lag in the centered
convection term) and the limitations.

Consistency with the course's Module 05 solver (agreement to machine precision) and the
accuracy of the slope calculation are checked in the pytest suite (`tests/`).

## Working example with expected results

```bash
python examples/run_example.py
```

Runs two cases without the UI and writes `examples/example_result.png`. The expected output
is in [examples/expected_output.txt](examples/expected_output.txt), and `tests/test_example.py`
checks it automatically:

| Case | Expected result |
|---|---|
| A. Grass, 10 m/s westerly wind, line ignition, 600 s | **109.7 ha** burned; head fire ran **873 m** east, backing fire only **24 m** west |
| B. Shrub on a 35° ridge, no wind, 1200 s | **26.9 ha** burned; front ran **372 m** uphill (east) and only **18 m** downhill |

In the app, the **Guided scenario** menu loads six ready-made experiments, each with notes
on what to look for.

## Repository layout

```
src/wildfire_sim/              SIMULATION (standalone, importable, no UI code)
  thomas.py                    Thomas algorithm: Module 05 TDMAsolver + batched version
  adi.py                       variable-coefficient ADI solver (the PDE discretization)
  combustion.py                fuel depletion, heat release, cooling (exact ODE update)
  model.py                     FireModel: parameters, initial/boundary conditions, time loop
  terrain.py                   synthetic landscapes, DEM parsing, centered-difference slope
  vegetation.py                fuel classes and vegetation maps
  geodata.py                   real elevation + land cover download (browser-compatible)
app.py                         USER INTERFACE (Panel/Bokeh); runs in the Pyodide Web Worker
scripts/build_site.py          builds the static site (panel convert --to pyodide-worker)
.github/workflows/deploy.yml   GitHub Actions: tests -> build -> deploy to GitHub Pages
notebooks/verification.ipynb   verification notebook (executed, outputs saved)
examples/                      working example + expected output
tests/                         pytest suite (incl. a verbatim copy of the Module 05 solver)
data/                          sample DEM and vegetation grid for the upload widgets
docs/solver_walkthrough.md     the PDE and solver, explained step by step
```

## Running from a fresh download

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv
.venv/Scripts/activate              # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
pytest -q                           # 21 tests
python examples/run_example.py      # working example
jupyter notebook notebooks/verification.ipynb
panel serve app.py --show           # the app with a local Python server
python scripts/build_site.py        # the browser (Pyodide) build -> ./site
python -m http.server -d site 8000  # preview it at http://localhost:8000
```

## Browser application: dependencies and versions

The site is generated by `panel convert app.py --to pyodide-worker`
(see [scripts/build_site.py](scripts/build_site.py)):

| Component | Version / source |
|---|---|
| Pyodide (CPython compiled to WebAssembly) | **v0.29.3**, from `cdn.jsdelivr.net/pyodide/v0.29.3` |
| Panel | **1.9.4** (wheel from `cdn.holoviz.org`) |
| Bokeh | **3.9.2** (wheel from `cdn.holoviz.org`) |
| numpy, pillow, contourpy | the builds bundled with Pyodide 0.29.3 |
| xyzservices, pyodide-http | pure-Python wheels installed by micropip |
| wildfire_sim 0.1.0 | this repository, built as a wheel and packed into `app.resources.zip` |

`app.html` is the page and `app.js` is the Web Worker that boots Pyodide, installs the
packages above and runs `app.py`. The Pyodide version is set by the Panel version pinned in
`requirements.txt`. The first visit downloads about 30 MB (cached afterwards), so start-up
takes 10–30 s.

**Deploying:** push to GitHub, then go to **Settings → Pages → Source** and choose
**GitHub Actions**. Each push to `main` then runs the tests, builds the site and publishes it.

## Data sources

- **Elevation:** AWS Terrain Tiles (Terrarium encoding; Mapzen; SRTM, USGS 3DEP, GMTED,
  ETOPO1). <https://registry.opendata.aws/terrain-tiles/>
- **Land cover:** Esri / Impact Observatory / Microsoft, Sentinel-2 10 m Land Use/Land Cover
  (2023), CC BY 4.0. <https://livingatlas.arcgis.com/landcover/>
- **Map tiles in the location picker:** Esri World Topographic Map.

Both datasets are fetched directly by the browser. The chosen coordinates are sent to
those services.

## References

- Shragge, J. (2019). GPGN436/536 Geophysical Computing, Module 05: *Parabolic PDEs*
  (Thomas algorithm and 2-D ADI convection–diffusion code).
  <https://github.com/jinwar/GeophysicsComputing_GPGN436536>
- Peaceman, D. W., & Rachford, H. H. (1955). The numerical solution of parabolic and elliptic
  differential equations. *J. SIAM*, 3(1), 28–41.
- Thomas, L. H. (1949). Elliptic problems in linear difference equations over a network.
  Watson Sci. Comput. Lab. Report, Columbia University.
- Strang, G. (1968). On the construction and comparison of difference schemes.
  *SIAM J. Numer. Anal.*, 5(3), 506–517.
- Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland fuels.*
  USDA Forest Service Research Paper INT-115. (tan²θ slope factor)
- Weber, R. O. (1991). Modelling fire spread through fuel beds. *Prog. Energy Combust. Sci.*,
  17, 67–82. (reaction–diffusion fire-spread models)
- Software: NumPy, Panel, Bokeh, Pyodide, contourpy, Pillow, xyzservices, Matplotlib, Jupyter.

## AI-use statement

> *Draft: edit it so it accurately describes your own process before you submit.*

This project was developed with **Claude Code** (Anthropic; Claude Opus 5.5 model) as an AI
coding agent. I chose the geophysical problem (2-D wildfire spread with fuel feedback), the
numerical method (Module 05 ADI + Thomas), and the features (wind, slope, vegetation, DEM
upload and real-location data). I also made the design decisions: realistic default spread
rates with fast-forward controls, keeping Module 05's centered convection scheme as the
default, and using real land-cover data.

The AI agent helped by:

- generating and organizing the Python simulation package, the Panel/Pyodide interface,
  the GitHub Actions workflow and the build script;
- generalizing the Module 05 ADI solver to variable coefficients and vectorizing the
  Thomas algorithm;
- finding browser-accessible elevation and land-cover sources;
- writing the tests, the verification notebook and the documentation, including the
  code comments and the solver walkthrough;
- debugging the browser build and calibrating default parameters against typical
  wildfire spread rates.

I reviewed the code, ran the tests and the verification notebook, checked the results
against the analytical solutions and the Module 05 code, and I'm responsible for the
scientific correctness of the submission.
