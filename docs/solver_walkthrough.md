# How the Wildfire Solver Works: A Step-by-Step Walkthrough

This document goes through the simulation code in the order you'd present it. For runnable,
plotted demos of the fire terms (fuel, heat source, cooling, wind, slope, fuel types), see
`notebooks/how_the_fire_model_works.ipynb`. There are three
files to know:

| File | What it contains | Course connection |
|---|---|---|
| `src/wildfire_sim/fire_model.py` | PDE, coefficients, initial / boundary conditions, time loop | the geophysical model |
| `src/wildfire_sim/solver.py` | Thomas algorithm + ADI | **Module 05** (parabolic PDEs) |
| `src/wildfire_sim/landscape.py` | terrain slope (centered differences) and vegetation | finite differences |

---

## 1. The Physical Picture

Each grid cell holds two numbers: the temperature φ (`phi`, °C) and the fuel left F (`F`, from
1 = dense timber down to 0 = nothing). A fire front is a traveling wave made by a feedback loop:

```
 burning cell ──► releases heat Q ──► temperature rises
      ▲                                        │
      │                     heat spreads (diffusion + wind/slope convection)
      │                                        ▼
 neighbour ignites ◄── neighbour's φ > T_ign ──┘
      │
      └── fuel runs out (F = 0) ──► cell stops burning, cools, stays charred
```

---

## 2. The Governing Equations (`fire_model.py`, top of the file)

$$\underbrace{\frac{\partial \phi}{\partial t}}_{\text{change}} + \underbrace{\mathbf{v}\cdot\nabla\phi}_{\text{convection}} = \underbrace{\nabla\cdot(\kappa\nabla\phi)}_{\text{diffusion}} + \underbrace{Q}_{\text{burning}} - \underbrace{\lambda(\phi - T_{amb})}_{\text{cooling}}$$

$$\frac{\partial F}{\partial t} = -r \ \ \text{while } \phi > T_{ign} \text{ and } F > 0, \qquad Q = H r$$

It is a parabolic (convection–diffusion) PDE, the type covered in Module 05.

The coefficients vary in space, and are built in `FireModel.update_fields()`:

| Coefficient | Formula | Physical meaning |
|---|---|---|
| **v** [m/s] | c_w · U · wind_mult · (wind direction) + c_s · tan²θ · (uphill direction) | wind pushes heat downwind; slope pushes it uphill |
| κ [m²/s] | κ₀ · κ_mult · (1 + b_s tan²θ) | radiation and turbulence preheat fuel ahead of the flames |
| r [1/s] | r₀ · rate_mult | how fast the fuel is consumed |

The `_mult` factors come from the vegetation class of each cell (table in `landscape.py`).

- **Initial conditions** (`reset`, `ignite`): φ = T_amb = 20 °C everywhere, ignition discs at
  900 °C, and F = F₀ from the vegetation.
- **Boundary conditions** (`step` → `adi_step`): φ = T_amb on all four edges (Dirichlet).

---

## 3. One Time Step (`FireModel.step`)

The equation has two different parts, so each step solves them one after another (**Strang
splitting**):

```python
combustion_step(..., dt/2)        # 1. burning + cooling, cell by cell
adi_step(phi, coeffs, ...)        # 2. convection + diffusion (ADI + Thomas)
combustion_step(..., dt/2)        # 3. burning + cooling again
```

Splitting the step symmetrically (half, full, half) keeps it second-order accurate in time.

---

## 4. Finite Differences (`solver.py`, `build_adi_coefficients`)

The grid has spacing Δx, Δy, and arrays are stored as `U[iy, ix]`.

- **Diffusion:** $\dfrac{\kappa_e(\phi_{i+1}-\phi_i) - \kappa_w(\phi_i-\phi_{i-1})}{\Delta x^2}$,
  where κ_e and κ_w are κ averaged onto the east and west cell faces. With constant κ this is
  the usual $\kappa(\phi_{i+1} - 2\phi_i + \phi_{i-1})/\Delta x^2$.
- **Convection:** $v\,\dfrac{\phi_{i+1}-\phi_{i-1}}{2\Delta x}$, centered as in Module 05.

Two dimensionless numbers appear, exactly as in Module 05:

$$A = \frac{\kappa\,\Delta t}{\Delta x^2} \ \ \text{(diffusion number)}, \qquad C = \frac{v\,\Delta t}{\Delta x} \ \ \text{(Courant number)}$$

---

## 5. ADI: Turning 2-D Into Many 1-D Problems (`solver.py`, `adi_step`)

A fully implicit 2-D step would need one huge matrix solve. **Peaceman–Rachford ADI** splits each
step into two half-steps, each implicit in only one direction:

| Half-step | Implicit in | Explicit in | Result |
|---|---|---|---|
| 1 | x | y | one tridiagonal system per grid **row** |
| 2 | y | x | one tridiagonal system per grid **column** |

Multiplying half-step 1 by 4 (Module 05's convention), each row gives, for every interior node i,

$$\underbrace{-(C + 2A_w)}_{\texttt{subX}}\,\phi_{i-1} + \underbrace{(4 + 2A_w + 2A_e)}_{\texttt{diagX}}\,\phi_i + \underbrace{(C - 2A_e)}_{\texttt{supX}}\,\phi_{i+1} = \text{RHS}_i$$

With constant κ this is Module 05's `-(CX+2AX)`, `4(1+AX)`, `(CX-2AX)`. The right-hand side
holds the y-terms of the current solution, `-subY·φ[j-1] + (8 − diagY)·φ[j] − supY·φ[j+1]`.

**What `adi_step` does, line by line:**

1. Set the edge values (Dirichlet boundary condition).
2. Build the right-hand side for all interior nodes at once.
3. Move the known edge values to the right-hand side of the first and last equation of each row.
4. Solve every row with `TDMAsolver_batch`.
5. Repeat steps 2–4 with x and y swapped, solving every column.

**Why ADI:**

- It's **unconditionally stable** for diffusion. Explicit FTCS would need κΔt/Δx² ≤ ¼, which
  is Δt ≤ 7 s at the app's defaults.
- It's **second order** in space and time; the notebook measures 2.0 for both.
- Each system is tridiagonal, so it costs O(N) to solve.

The coefficients depend only on κ, **v**, Δx and Δt, so they're built once and reused every
step. They're rebuilt only when a slider changes.

---

## 6. The Thomas Algorithm (`solver.py`, `TDMAsolver`)

This solves $a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i$ in two sweeps:

1. **Forward sweep:** for i = 1 … N−1, with m = a_i / b_{i−1}, update b_i ← b_i − m c_{i−1} and
   d_i ← d_i − m d_{i−1}. This removes the lower diagonal.
2. **Back substitution:** x_{N−1} = d_{N−1}/b_{N−1}, then x_i = (d_i − c_i x_{i+1}) / b_i going up.

`TDMAsolver` is copied from Module 05. `TDMAsolver_batch` runs the same two sweeps on all rows
(or all columns) at once with NumPy, which is about 15× faster.

**When it can go wrong:** Thomas needs the diagonal to dominate, |b| ≥ |a| + |c|. For these
coefficients that holds when |C| ≤ 2A, which is the same as a **cell Péclet number**
|v|Δx/κ ≤ 2. Above 2 the centered scheme produces small wiggles. That's why the app warns
and offers an upwind option.

---

## 7. Burning and Cooling (`fire_model.py`, `combustion_step`)

For each cell, independently:

1. A cell burns if `phi > T_ign` and `F > 0`.
2. It burns `dF = min(F, r·dt)` of fuel, lasting `tau = dF/r` seconds.
3. Temperature uses the **exact** solution of dφ/dt = Hr − λ(φ − T_amb) for 0 < t < τ, followed
   by cooling only:

$$\phi(\Delta t) = T_{amb} + (\phi - T_{amb})e^{-\lambda\Delta t} + \frac{H r}{\lambda}\left(1-e^{-\lambda\tau}\right)e^{-\lambda(\Delta t-\tau)}$$

Because the formula is exact, the step is stable and accurate for any Δt (verification notebook, section 5).
Fuel decreases linearly, so it reaches **exactly zero** after F₀/r seconds. That produces the
permanent charred area.

---

## 8. Terrain Slope (`landscape.py`, `terrain_gradient`)

$$\frac{\partial z}{\partial x}\Big|_i \approx \frac{z_{i+1}-z_{i-1}}{2\Delta x}\ \text{(centered, interior)}, \qquad \frac{z_1 - z_0}{\Delta x}\ \text{(one-sided, edges)}$$

tan θ = |∇z| gives the slope angle, and ∇z/|∇z| gives the uphill direction used in **v**.

---

## 9. Verification (`notebooks/verification.ipynb`)

- **Main test:** a Gaussian hot spot carried by a uniform wind while it diffuses. The exact
  answer is a Gaussian that drifts and spreads, and the error falls as Δx² and Δt² (order 2.0).
- **Fire test:** one burning cell against the exact solution of its ODE, matching to 10⁻¹² °C.
- **Tests folder:** `tests/` also checks that the solver matches Module 05 exactly for
  constant coefficients.

---

## 10. Likely Questions, and Short Answers

- **Why ADI instead of explicit FTCS?** It's stable for any Δt, and each 2-D step becomes cheap
  tridiagonal solves. FTCS would need Δt ≤ 7 s here, and less wherever slope raises κ.
- **What's the order of accuracy?** Second order in space and time (measured 2.0). The burning
  step is exact. The full fire front is less accurate, because ignition is a sharp on/off switch
  only a few cells wide.
- **What happens if Pe > 2?** The centered convection term oscillates. Upwind removes the
  oscillations but smears the front with numerical diffusion of about |v|Δx/2.
- **How are the boundaries handled?** φ = T_amb is fixed on the edges, and those known values
  are moved to the right-hand side of each tridiagonal system.
- **Why is κ so large (5 m²/s)?** It's an *effective* diffusivity for radiation and turbulence at
  the scale of the fire front, tuned by hand so fronts move 0.25–0.75 m/s with no wind (the
  order of a wind-driven fire; real fires in calm air are slower). It isn't the molecular value.
- **What's left out?** Ember spotting, fuel moisture, the fire changing the wind, 3-D flame
  shape, and terrain-steered wind. The results are qualitative, not operational forecasts.
- **What changed from Module 05?** κ and **v** vary per cell (with face-averaged κ), Thomas is
  batched, arrays are indexed `U[iy, ix]`, there's an upwind option, and combustion is added by
  splitting.
