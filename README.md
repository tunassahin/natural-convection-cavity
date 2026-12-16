# natural-convection-cavity

[![tests](https://github.com/tunassahin/natural-convection-cavity/actions/workflows/tests.yml/badge.svg)](https://github.com/tunassahin/natural-convection-cavity/actions/workflows/tests.yml)
[![figures](https://github.com/tunassahin/natural-convection-cavity/actions/workflows/figures.yml/badge.svg)](https://github.com/tunassahin/natural-convection-cavity/actions/workflows/figures.yml)

Buoyancy-driven flow of air in a square cavity with one hot and one cold wall, solved from scratch and validated against the classic **de Vahl Davis (1983)** benchmark for Ra = 10³–10⁶. It is also checked against the high-accuracy pseudo-spectral results of **Le Quéré (1991)** at Ra = 10⁶ and 10⁷.

![Isotherms and streamlines for four Rayleigh numbers](docs/fields.png)

This is the textbook model behind the passive cooling of sealed electronics enclosures, double-glazed windows and solar collectors. Only the temperature difference moves the air: there is no fan. As the Rayleigh number grows, the flow turns into thin boundary layers on the hot and cold walls around a stably stratified core, and heat transfer rises roughly as Ra^0.3.

## Results

Mean Nusselt number on the hot wall and peak velocities on the mid-planes (velocity scaled by α/L), finest grid N = 256:

| Ra | Nu, this solver | Nu, de Vahl Davis | error | u<sub>max</sub> (y) | ref | v<sub>max</sub> (x) | ref |
|---|---|---|---|---|---|---|---|
| 10³ | 1.1178 | 1.118 | −0.02 % | 3.650 (0.813) | 3.649 (0.813) | 3.698 (0.178) | 3.697 (0.178) |
| 10⁴ | 2.2452 | 2.243 | +0.10 % | 16.183 (0.823) | 16.178 (0.823) | 19.629 (0.119) | 19.617 (0.119) |
| 10⁵ | 4.5243 | 4.519 | +0.12 % | 34.745 (0.855) | 34.73 (0.855) | 68.646 (0.066) | 68.59 (0.066) |
| 10⁶ | 8.8425 | 8.800 | +0.48 % | 64.878 (0.850) | 64.63 (0.850) | 220.71 (0.038) | 219.36 (0.038) |

The heat entering through the hot wall matches the heat crossing the vertical mid-plane (`nu_mid` in `results.json`) to within 0.03 % on the finest grid for Ra = 10³–10⁶, which is the global energy balance a steady solution must satisfy.

### Grid convergence

![Nusselt number vs Rayleigh number, and error vs grid spacing](docs/study.png)

Every Rayleigh number is run on 32², 64², 128² and 256² grids. Each finer grid starts from the converged coarser solution (grid sequencing). The Nusselt number converges at the scheme's design order, and Richardson extrapolation removes most of the remaining discretisation error:

| Ra | observed order p | Nu, extrapolated | Nu, reference |
|---|---|---|---|
| 10³ | 2.03 | 1.1178 | 1.118 (de Vahl Davis) |
| 10⁴ | 2.08 | 2.2448 | 2.243 (de Vahl Davis) |
| 10⁵ | 2.14 | 4.5218 | 4.519 (de Vahl Davis) |
| 10⁶ | 2.26 | 8.8270 | 8.800 (de Vahl Davis) · **8.8252 (Le Quéré)** |
| 10⁷ | 2.19 | 16.517 | **16.523 (Le Quéré)** |

At Ra = 10⁶ the extrapolated value lands closer to Le Quéré's pseudo-spectral 8.8252 (0.02 % off) than to the 1983 benchmark's 8.800, which carries its own discretisation error. Ra = 10⁷ is outside the original benchmark. There the 64/128/256 sequence (19.06, 17.07, 16.64) extrapolates to within 0.04 % of Le Quéré's value.

## Method

Non-dimensional Boussinesq equations, with length scaled by the side L, velocity by α/L and time by L²/α:

```
∂u/∂t + (u·∇)u = −∇p + Pr ∇²u + Ra Pr T ŷ
∇·u = 0
∂T/∂t + u·∇T  = ∇²T
```

with T = 1 on the left wall, T = 0 on the right, adiabatic top and bottom, no slip everywhere, and Pr = 0.71 (air).

- **Staggered (MAC) grid**: pressure and temperature at cell centres, velocities on faces. This keeps pressure and velocity coupled without checkerboard modes.
- **Second-order central differences** in conservative form for advection and diffusion. Ghost cells enforce no slip, the wall temperatures and zero heat flux.
- **Chorin projection** with explicit time marching. The time step is limited by diffusion, the CFL condition and the forward-Euler limit for central advection.
- **Exact pressure Poisson solve with a discrete cosine transform.** The Neumann-boundary Laplacian on the MAC grid is diagonal in the DCT-II basis, so each projection costs O(N² log N), with no iterative solver and no convergence tolerance.
- **Wall heat flux** from a second-order one-sided stencil; **peak velocities** located with a parabolic fit through the three samples around the maximum.
- Runs to steady state (max |∂T/∂t| < 10⁻⁴). A 256² run takes about two minutes on two CPU cores.

## Run it

```bash
pip install -r requirements.txt
python convection.py --ra 1e5 --n 128     # one case, prints Nu, u_max, v_max …
python convection.py --study --grids 32,64,128,256   # writes results.json
python figures.py                         # docs/fields.png, docs/study.png
pytest                                    # 7 tests, under a second
```

The tests check the physics, not just the code:

- no buoyancy gives pure conduction (Nu = 1 to machine precision);
- the projection leaves the velocity divergence-free;
- Ra = 10³ on a 32² grid matches the benchmark within 0.5 %;
- heat in equals heat through the mid-plane;
- the solution has the problem's centro-symmetry, T(x, y) + T(1 − x, 1 − y) = 1;
- grid sequencing preserves the solution;
- the Richardson routine recovers a known order.

## Files

| file | what it does |
|---|---|
| `convection.py` | solver, diagnostics, benchmark values, grid study |
| `figures.py` | README figures |
| `results.json` | grid study for Ra = 10³–10⁶ (N = 32–256) |
| `results_1e7.json` | grid study at Ra = 10⁷ |
| `tests/` | pytest suite |

## References

- G. de Vahl Davis, *Natural convection of air in a square cavity: a bench mark numerical solution*, Int. J. Numer. Methods Fluids 3 (1983) 249–264.
- P. Le Quéré, *Accurate solutions to the square thermally driven cavity at high Rayleigh number*, Computers & Fluids 20 (1991) 29–41.
- A. J. Chorin, *Numerical solution of the Navier–Stokes equations*, Math. Comp. 22 (1968) 745–762.

MIT licence.
