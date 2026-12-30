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
pytest -q              # 4 tests
```

## Limits

Simulation only. No fabrication, no measured silicon, no commercial
benchmark. Settling solver requires a dissipative (positive-real-eigenvalue)
system matrix. MaxCut results are small graphs where brute force is feasible.
Next steps: arbitrary-matrix programming of the mesh (SVD decomposition),
phase-error calibration loop, heater power model, foundry PDK port.

## Licence

Source-Available Licence 1.0 — see `LICENSE`. Copyright © 2026
Americo Simoes (OLYSSIPO).
