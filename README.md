# Faza-1 — Photonic Analog Coprocessor

*Faza* (фаза) — phase. An analog light-phase coprocessor design study:
classical interference and phase settling do the arithmetic, in the lineage
of the great Soviet analog machines, where continuous physical quantities
were wired to the equation and the answer was read off the settled state.

**Honest framing.** This is classical optics. There are no qubits, no
entanglement, and no quantum speedup claim. "Quantum without qubits" means
only this: superposition-like interference of classical light waves, and
phase dynamics that settle to solutions — at room temperature, with no
cryogenics. It does not replace quantum computers for factoring or quantum
chemistry. Simulation and layout study only; nothing here is fabricated.

## Three engines

1. **MZI mesh matrix multiplier** — a Clements-style mesh of Mach-Zehnder
   interferometers implements a unitary transform; light through the mesh
   computes `y = Ux` in one propagation pass.
2. **Coupled-resonator settling solver** — a dissipative network obeying
   `dx/dt = -(Ax - b)` relaxes to `x = A⁻¹b`. The network *is* the equation,
   exactly as an analog computer was wired.
3. **Phase-settling optimiser** — coupled oscillator phases minimise an
   Ising/XY energy; `sign(cos φ)` reads out a MaxCut solution.

## Simulated results (measured in this repo, `results/benchmarks.json`)

| Engine | Result |
|---|---|
| MZI mesh 32×32 (496 MZIs, depth 32) | unitarity error 4.9e-15; 0.01 rad phase error → 5.7% matvec error |
| Propagation latency model, 32 layers | 0.045 ns propagation only (excludes DAC/ADC/programming, which dominate any real system) |
| Digital reference, same 32×32 matvec | 1.12 µs (numpy, this CPU) |
| Settling solver 32×32 | residual 3.6e-15, error vs digital solve 1.0e-16 |
| Phase-settling MaxCut n=10 / n=14 | ratio 1.000 vs brute-force optimum, both graphs |

The phase-error row is the honest bottleneck: analog precision, not speed,
is what limits photonic computation, and calibration is the real product.

## Group-delay (κt) pre-compensation

A phase section with effective unbalanced (differential) delay length `L`
and excess group delay `τ = κt·L/c` acquires a systematic phase error
`Δφ = 2π·Δf·κt·L/c` when the carrier is detuned `Δf` from the design
frequency. `κt = 0.796 ± 0.021` is the dimensionless transmission
group-delay coefficient from the phi24 Si/SiO₂ stack sweep (stable across
generations S7–S12); a real platform must calibrate its own. The sign of
`Δφ` is the same for every shifter, so it accumulates coherently with mesh
depth — unlike random fabrication phase error. Programming
`φ_prog = φ_target − 2π·Δf·κ̂t·L/c` (lengths known from layout extraction)
cancels it up to the κ estimation error. This is wavelength-retune/drift
compensation: at `Δf = 0` there is nothing to compensate.

Simulated before/after (80 trials/scenario, seed 20261230, 100±15 µm
sections, per-shifter κ scatter ±0.021 unknown individually, random phase
error σ = 0.01 rad; full table in `results/benchmarks.json`):

| Mesh | Detuning | Matvec error before | After pre-compensation |
|---|---|---|---|
| 8×8 | 10 GHz (~0.08 nm) | 12.6% | 2.6% (random floor) |
| 16×16 | 10 GHz | 25.7% | 3.8% (random floor) |
| 32×32 | 5 GHz | 26.5% | 5.5% (random floor) |
| 32×32 | 10 GHz | 51.8% | 5.5% (random floor) |
| 32×32 | 25 GHz (~0.2 nm) | 120.9% | 5.6% (random floor) |
| 32×32, no random error | 10 GHz | 51.7% | 0.25% |
| 32×32, balanced 10 µm sections | 10 GHz | 7.5% | 5.5% |
| 32×32, 5 GHz signal bandwidth | 10 GHz centre | 57.1% | 26.5% |

Honest limits: pre-compensation removes only the systematic group-delay
term. It does **not** remove random fabrication phase error (the floor
above), and across a finite signal bandwidth it can only centre the
compensation — in-band dispersion remains (last row). A balanced mesh has
smaller effective `L` and proportionally smaller systematic error. A 10%
global κ mis-estimate still leaves 7.5% at 32×32/10 GHz (vs 51.8%
uncompensated), so κ calibration accuracy matters but is not fragile.

## Layout

`layout/faza1.gds` — gdsfactory, generic PDK, micrometre units: 8×8 MZI
mesh (28 MZIs) plus an 8-ring resonator bank, labels and alignment marks.
562 polygons, 0 zero-area, bounding box ≈ 2.40 × 0.68 mm. A design-study
layout, not tape-out ready: no foundry PDK, no DRC against a real process,
no grating couplers, heaters or routing optimisation.

## Run

```bash
pip install numpy gdsfactory pytest
python src/faza.py     # benchmarks + layout -> results/benchmarks.json
pytest -q              # 7 tests
```

## Limits

Simulation only. No fabrication, no measured silicon, no commercial
benchmark. Settling solver requires a dissipative (positive-real-eigenvalue)
system matrix. MaxCut results are small graphs where brute force is feasible.
Next steps: arbitrary-matrix programming of the mesh (SVD decomposition),
measured-κ calibration loop, heater power model, foundry PDK port.

## Licence

Source-Available Licence 1.0 — see `LICENSE`. Copyright © 2026
Americo Simoes (OLYSSIPO).
