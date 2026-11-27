# How the Wildfire Solver Works: A Step-by-Step Walkthrough

This document follows the simulation code in `src/wildfire_sim/` from the physics down to the
lines of the solver. Read it with the source files open. Section numbers follow the order in
which you might present the code.

---

## 1. The Physical Picture

Each grid cell holds two numbers:

| variable | meaning | units |
|---|---|---|
| φ (`phi`) | temperature | °C |
| F (`F`) | fuel left in the cell (1 = dense timber, 0 = nothing) | – |

A fire front is a **traveling wave** produced by a feedback loop:

```
 burning cell ──► releases heat Q ──► temperature rises
      ▲                                  │
      │                     heat spreads (diffusion + wind/slope convection)
      │                                  │
      │                                  ▼
 neighbour ignites ◄── neighbour's φ > T_ign ──┘
      │
      └── fuel runs out (F = 0) ──► cell stops burning, cools, stays charred
```

The front's speed depends on how fast heat moves ahead of it (κ, **v**) compared with how much
heat the fuel releases and how fast it releases it (H, r, F₀).

---

## 2. The Governing Equations (`model.py`, module docstring)

$$\underbrace{\frac{\partial \phi}{\partial t}}_{\text{storage}} + \underbrace{\mathbf{v}_{\text{eff}}\cdot\nabla\phi}_{\text{convection}} = \underbrace{\nabla\cdot(\kappa\nabla\phi)}_{\text{diffusion}} + \underbrace{Q}_{\text{combustion}} - \underbrace{\lambda(\phi - T_{amb})}_{\text{cooling}}$$

$$\frac{\partial F}{\partial t} = -r \ \ \text{if } \phi > T_{ign} \text{ and } F > 0, \qquad Q = H r$$

- **Type of PDE:** parabolic (convection–diffusion). This is the class covered in Module 05.
- **Convection** (units m/s · °C/m = °C/s) carries heat downwind and uphill. Its coefficient is
  built in `FireModel.update_fields()`:
  - wind: `uw * (wx, wy)` with `uw = c_w * U * wind_mult(veg)`. The direction slider gives
    where the wind comes **from**, so the vector points toward dir + 180°: (−sin θ, −cos θ).
  - slope: `vs * (nx_up, ny_up)` with `vs = c_s * tan²θ`. The unit vector n̂ points uphill
    and equals ∇z/|∇z|.
- **Diffusion** (m²/s · °C/m² = °C/s): `K = kappa_0 * kappa_mult(veg) * (1 + b_s tan²θ)`.
  It represents radiation and turbulent mixing that preheat fuel ahead of the flames, so it is
  an *effective* value of several m²/s, far larger than the molecular diffusivity of air
  (~2·10⁻⁵ m²/s).
- **Source** Q = H r (°C/s) acts only while the cell is burning.
- **Cooling** λ(φ − T_amb): heat loss to the air above the fuel bed.

**Initial conditions** (`FireModel.reset`, `FireModel.ignite`): φ = T_amb = 20 °C everywhere,
then ignition discs at 900 °C. F = F₀ from the vegetation class table.

**Boundary conditions** (`FireModel.step` → `adi_step(..., Tb, Tb, Tb, Tb)`): Dirichlet φ = T_amb
on all four edges. Heat that reaches the edge is removed, like an open far field.

---

## 3. Splitting the problem (`FireModel.step`)

The equation mixes two very different processes:

1. **transport** (convection + diffusion): a PDE coupling neighbouring cells, smooth;
2. **reaction** (fuel burning, heat release, cooling): an ODE in each cell, with an on/off switch.

**Strang operator splitting** solves them one after another inside each time step:

```python
combustion_step(..., 0.5 * dt)       # reaction, half step
adi_step(phi, coeffs, Tb, Tb, Tb, Tb) # transport, full step  (ADI + Thomas)
combustion_step(..., 0.5 * dt)       # reaction, half step
```

The symmetric half / full / half ordering is second-order accurate for smooth problems.
Each sub-problem then gets the best method: an implicit, unconditionally stable solver for
transport, and an exact per-cell formula for the reaction.

---

## 4. Discretizing space (`adi.py`)

The grid has nodes x_i = i Δx and y_j = j Δy. Arrays are stored as `U[j, i]` (row = y), so
`imshow(..., origin='lower')` draws x horizontally.

**Diffusion** in conservative form, with κ evaluated on the cell faces:

$$\frac{\partial}{\partial x}\left(\kappa\frac{\partial\phi}{\partial x}\right) \approx \frac{\kappa_e(\phi_{i+1}-\phi_i) - \kappa_w(\phi_i-\phi_{i-1})}{\Delta x^2},\qquad \kappa_e = \tfrac{\kappa_i+\kappa_{i+1}}{2},\ \kappa_w = \tfrac{\kappa_i+\kappa_{i-1}}{2}$$

(code: `Kw`, `Ke`, `Ks`, `Kn` in `build_adi_coefficients`). With constant κ this reduces to the
usual (φ_{i+1} − 2φ_i + φ_{i−1})/Δx².

**Convection**, centered (Module 05): $v\,\partial\phi/\partial x \approx v(\phi_{i+1}-\phi_{i-1})/(2\Delta x)$.

Both are second-order accurate in Δx; the verification notebook (section 2) confirms this.

---

## 5. Discretizing time: Peaceman–Rachford ADI (`adi.py`)

Write the right-hand side as $L_x\phi + L_y\phi$, where $L_x$ contains all x-derivatives and
$L_y$ all y-derivatives. A fully implicit 2-D step would need one huge sparse solve. ADI
instead splits Δt into two half-steps, each implicit in **one** direction:

$$\frac{\phi^* - \phi^n}{\Delta t/2} = L_x\phi^* + L_y\phi^n \qquad\text{(x implicit, y explicit)}$$

$$\frac{\phi^{n+1} - \phi^*}{\Delta t/2} = L_x\phi^* + L_y\phi^{n+1} \qquad\text{(y implicit, x explicit)}$$

**From the equation to a tridiagonal system.** Multiply the first half-step by 4 (Module 05's
convention) and insert the finite differences. Using the dimensionless numbers

$$A = \frac{\kappa\Delta t}{\Delta x^2}\ \text{(diffusion number)},\qquad C = \frac{v\Delta t}{\Delta x}\ \text{(Courant number)}$$

the unknowns φ\* in row j satisfy

$$\underbrace{-(C + 2A_w)}_{\texttt{subX}}\,\phi^*_{i-1} + \underbrace{(4 + 2A_w + 2A_e)}_{\texttt{diagX}}\,\phi^*_i + \underbrace{(C - 2A_e)}_{\texttt{supX}}\,\phi^*_{i+1} = \text{RHS}_i$$

$$\text{RHS}_i = -\texttt{subY}\,\phi^n_{j-1} + (8 - \texttt{diagY})\,\phi^n_j - \texttt{supY}\,\phi^n_{j+1}$$

With constant coefficients this is exactly Module 05's `ax = -(CX+2AX)`, `bx = 4(1+AX)`,
`cx = (CX-2AX)`. `tests/test_solver.py` checks that the two codes agree to machine precision.

**What the code does** (`adi_step`):

1. Set the boundary values (Dirichlet).
2. **Half-step 1:** build the RHS for every interior node at once from the y-neighbours. Move
   the known left and right boundary values to the RHS
   (`rhs[:, 0] -= subX[:, 0] * U[1:-1, 0]`). Then solve **one tridiagonal system per row**,
   all rows together, with `TDMAsolver_batch`.
3. **Half-step 2:** the same, with the roles of x and y swapped: the RHS comes from the
   x-neighbours of φ\*, and there is one system per column.

**Why it is efficient and stable**

- Each system is tridiagonal, so it costs O(N) to solve instead of O(N³) for a general matrix.
- PR-ADI is unconditionally stable for diffusion. The notebook runs it at κΔt/Δx² = 2 with no
  problem; explicit FTCS would need κΔt/Δx² ≤ 0.25 in 2-D.
- It is second-order in time; the notebook (section 3) measures order 2.00.

The coefficients depend only on κ, **v**, Δx, Δt, so `build_adi_coefficients` computes them
**once** and they are reused every step. They are rebuilt only when a slider changes.

---

## 6. The Thomas algorithm (`thomas.py`)

The system a_i x_{i−1} + b_i x_i + c_i x_{i+1} = d_i is solved by Gaussian elimination
specialised to three diagonals:

1. **Forward sweep:** for i = 1 … N−1, with m = a_i / b_{i−1}, update
   b_i ← b_i − m c_{i−1} and d_i ← d_i − m d_{i−1}. The sub-diagonal is now eliminated.
2. **Back substitution:** x_{N−1} = d_{N−1}/b_{N−1}, then x_i = (d_i − c_i x_{i+1}) / b_i going
   back up.

`TDMAsolver` is the Module 05 version (one system). `TDMAsolver_batch` performs exactly the
same steps, but each line operates on a whole row of M systems at once, the grid lines of one
half-step. That makes it about 15× faster in Python and much faster in Pyodide.

**Stability of Thomas:** it needs no pivoting if the matrix is diagonally dominant,
|b| ≥ |a| + |c|. For our coefficients, |a| + |c| = |C + 2A| + |C − 2A| = 4A when |C| ≤ 2A, which
is less than b = 4 + 4A. **|C| ≤ 2A is the same as the cell Péclet number Pe = |v|Δx/κ ≤ 2.** If
Pe > 2, an off-diagonal changes sign and the centered scheme produces wiggles (see the
limitations in the notebook). That is why the app warns about Pe and offers an upwind option.

---

## 7. The combustion step (`combustion.py`)

For each cell, independently:

1. `burning = (phi > T_ign) & (F > 0)` is the ignition test.
2. The fuel burned is `dF = min(F, r*dt)`, and the burn lasts `tau = dF / r` inside this sub-step.
3. The exact solution of dφ/dt = H r − λ(φ − T_amb) for 0 < t < τ, followed by pure cooling
   until Δt, is

$$\phi(\Delta t) = T_{amb} + (\phi - T_{amb})e^{-\lambda\Delta t} + \frac{H r}{\lambda}\left(1-e^{-\lambda\tau}\right)e^{-\lambda(\Delta t-\tau)}$$

Because this is the exact solution, the step is stable for any Δt and matches the analytical
solution to round-off (notebook section 4). Linear consumption (dF/dt = −r rather than −rF)
makes F reach **exactly zero** after F₀/r seconds. That produces the permanent charred mask,
and the heat released per cell is exactly H·F₀.

---

## 8. Terrain slope (`terrain.py: terrain_gradient`)

$$\frac{\partial z}{\partial x}\Big|_i \approx \frac{z_{i+1}-z_{i-1}}{2\Delta x}\ \text{(interior, 2nd order)},\qquad \frac{z_1 - z_0}{\Delta x}\ \text{(edges, 1st order)}$$

Then tan θ = |∇z| and n̂_up = ∇z/|∇z|. tan²θ is capped at 1.5 (about 51°) so that cliffs in
real DEMs can't produce extreme velocities. `tests/test_model.py` checks it
is exact for a planar surface.

---

## 9. One time step, end to end

```
FireModel.step()
 ├─ combustion_step(dt/2)     cells above T_ign burn fuel, gain heat, everything cools
 ├─ adi_step(dt)
 │    ├─ boundaries ← T_amb
 │    ├─ half-step 1: RHS from y-neighbours → TDMAsolver_batch along x (one system per row)
 │    └─ half-step 2: RHS from x-neighbours → TDMAsolver_batch along y (one system per column)
 ├─ combustion_step(dt/2)
 └─ t += dt; record burned area = (# cells with F0 > 0 and F = 0) × Δx Δy   [m²]
```

---

## 10. Likely questions, and short answers

- **Why ADI instead of explicit FTCS?** ADI is stable for any Δt (diffusion), and the 2-D
  implicit solve reduces to cheap tridiagonal solves. FTCS would need κΔt/Δx² ≤ 1/4, which is
  Δt ≤ 7 s at Δx = 11.8 m, κ = 5 m²/s, and it gets worse wherever slope raises κ.
- **What's the order of accuracy?** It's 2nd order in space and time for the transport
  (measured about 2.00 in both). The reaction step is exact. The full fire front is less
  accurate than that, because the ignition threshold is a sharp on/off switch only a few cells wide.
- **What happens if Pe > 2?** The centered scheme oscillates (over- and undershoots). The app
  warns, and upwind removes the oscillations but adds numerical diffusion ≈ |v|Δx/2.
- **How are the boundaries handled?** Dirichlet φ = T_amb. The known boundary values are moved
  to the right-hand side of the first and last equation of each tridiagonal system.
- **What is the analytical verification?** A Gaussian hot spot drifting with a uniform wind
  while diffusing; the exact solution is a translating, spreading Gaussian. It tests every term
  of the transport solver. A second check compares one burning cell with the exact solution of
  its ODE. Errors and convergence orders are in the notebook.
- **Why is κ so large?** It is an effective diffusivity for radiative and turbulent heat
  transfer at the scale of the front, not the molecular value. It was calibrated so spread
  rates match typical observations (0.25–0.75 m/s with no wind).
- **What does the model leave out?** Spotting by embers, fuel moisture, fire–atmosphere
  coupling (the fire changing the wind), 3-D flame geometry, and terrain-steered winds. Wind
  is pure advection of heat. Results are qualitative, not operational fire-behaviour
  predictions.
- **What changed from Module 05?** Coefficients vary per cell (κ and **v** are arrays, with
  face-averaged κ), the Thomas solver is batched, the index convention is U[iy, ix], an upwind
  option was added, and a combustion source is coupled in by Strang splitting.
