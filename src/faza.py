"""Faza-1: analog photonic coprocessor simulation.

Classical light-phase computation in the lineage of Soviet analog machines:
continuous physical quantities settle to the answer. Interference and phase
do the arithmetic. This is classical optics -- no qubits, no entanglement,
no quantum speedup claim. Simulation only; nothing here is fabricated.

Three engines:
1. MZI mesh (Clements-style) unitary matrix-vector multiplication.
2. Coupled-resonator settling: da/dt = -(A + iH)a + b settles to A^-1 b,
   i.e. the network solves a linear system by relaxing, like an analog
   computer wired to the equation.
3. Phase-settling (XY/Ising) optimisation: coupled oscillator phases
   minimise an Ising energy; read out as a MaxCut solution.
"""
import json, math, os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- 1. MZI mesh ----------
def mzi(theta, phi):
    """2x2 transfer matrix of a Mach-Zehnder interferometer with phase
    shifters theta (internal) and phi (external). Unitary."""
    e = np.exp(1j * phi)
    return 0.5 * np.array([
        [np.exp(1j * theta) - 1, 1j * (np.exp(1j * theta) + 1)],
        [1j * e * (np.exp(1j * theta) + 1), -e * (np.exp(1j * theta) - 1)],
    ], dtype=complex)

def mesh_unitary(n, thetas, phis):
    """Clements rectangular mesh: alternating layers of MZIs on adjacent
    mode pairs. thetas/phis are dicts keyed by (layer, pair_index)."""
    U = np.eye(n, dtype=complex)
    for layer in range(n):
        offset = layer % 2
        L = np.eye(n, dtype=complex)
        for k, i in enumerate(range(offset, n - 1, 2)):
            L[i:i+2, i:i+2] = mzi(thetas[(layer, k)], phis[(layer, k)])
        U = L @ U
    return U

def mesh_keys(n):
    """(layer, pair_index) keys for every MZI in the Clements mesh."""
    return [(layer, k) for layer in range(n)
            for k in range((n - layer % 2) // 2)]

def mesh_apply(n, thetas, phis, x):
    """Propagate vector x through the mesh (equivalent to mesh_unitary @ x,
    but O(n^2) instead of building the dense unitary)."""
    y = np.array(x, dtype=complex, copy=True)
    for layer in range(n):
        idx = np.arange(layer % 2, n - 1, 2)
        theta = np.array([thetas[(layer, k)] for k in range(len(idx))])
        phi = np.array([phis[(layer, k)] for k in range(len(idx))])
        et, ep = np.exp(1j * theta), np.exp(1j * phi)
        a, b = y[idx].copy(), y[idx + 1].copy()
        y[idx] = 0.5 * ((et - 1) * a + 1j * (et + 1) * b)
        y[idx + 1] = 0.5 * (1j * ep * (et + 1) * a - ep * (et - 1) * b)
    return y

# ---------- 1b. Group-delay (kappa_t) pre-compensation ----------
# A phase section with effective unbalanced (differential) delay length L
# whose excess group delay over the design model is
# tau_excess = kappa_t * L / c acquires, at a carrier detuning
# df from the design frequency, a systematic phase error
#     dphi = 2*pi*df*kappa_t*L/c.
# kappa_t = 0.796 +- 0.021 is the dimensionless transmission group-delay
# coefficient measured for Si/SiO2 Fibonacci stacks in the phi24 study
# (resid_t = kappa_t * L/c, stable across generations S7-S12). It is used
# here as a calibrated excess-delay coefficient for the phase sections;
# a real platform must calibrate its own kappa. Because the sign of dphi
# is the same for every shifter, the error accumulates coherently with
# mesh depth -- unlike random fabrication phase error, which random-walks
# and which pre-compensation cannot remove. If df and the section lengths
# are known (layout extraction), programming
#     phi_prog = phi_target - 2*pi*df*kappa_hat*L/c
# cancels the systematic term up to the kappa estimation error. This is
# wavelength-retune / drift compensation: at df = 0 there is nothing to
# compensate, and across a finite signal bandwidth it can only centre the
# compensation, not remove in-band dispersion.
C_LIGHT = 299792458.0
KAPPA_T = 0.796
KAPPA_T_SD = 0.021

def group_delay_phase(length_m, detuning_hz, kappa=KAPPA_T):
    """Systematic phase error (rad) from excess group delay at detuning."""
    return 2 * math.pi * detuning_hz * kappa * length_m / C_LIGHT

def precompensate_phases(thetas, phis, lengths_theta, lengths_phi,
                         detuning_hz, kappa_hat=KAPPA_T):
    """Programmed phases that cancel the modelled group-delay phase error
    at the given detuning. lengths_* are per-shifter section lengths (m),
    keyed like thetas/phis."""
    t_prog = {k: v - group_delay_phase(lengths_theta[k], detuning_hz, kappa_hat)
              for k, v in thetas.items()}
    p_prog = {k: v - group_delay_phase(lengths_phi[k], detuning_hz, kappa_hat)
              for k, v in phis.items()}
    return t_prog, p_prog

def _precomp_trial(n, rng, detuning_hz, sigma_phase, sigma_f_hz=0.0,
                   kappa_hat=KAPPA_T, kappa_true_mean=KAPPA_T,
                   kappa_sd=KAPPA_T_SD, length_mean_m=100e-6,
                   length_sd_m=15e-6):
    """One Monte Carlo trial. Section lengths are known to the compensator
    (layout extraction); true per-shifter kappa scatters around
    kappa_true_mean with sd kappa_sd and is NOT known individually;
    random fabrication phase error sigma_phase is unknown and therefore
    uncompensable. Returns (err_before, err_after, sys_rms, resid_rms)
    with errors as relative matvec error, power-averaged over the signal
    spectrum (Gaussian, sd sigma_f_hz, centred at detuning_hz)."""
    keys = mesh_keys(n)
    thetas = {k: rng.uniform(0, 2 * math.pi) for k in keys}
    phis = {k: rng.uniform(0, 2 * math.pi) for k in keys}
    len_t = {k: max(0.2 * length_mean_m, rng.normal(length_mean_m, length_sd_m)) for k in keys}
    len_p = {k: max(0.2 * length_mean_m, rng.normal(length_mean_m, length_sd_m)) for k in keys}
    kap_t = {k: rng.normal(kappa_true_mean, kappa_sd) for k in keys}
    kap_p = {k: rng.normal(kappa_true_mean, kappa_sd) for k in keys}
    rand_t = {k: rng.normal(0, sigma_phase) for k in keys}
    rand_p = {k: rng.normal(0, sigma_phase) for k in keys}
    t_prog, p_prog = precompensate_phases(thetas, phis, len_t, len_p,
                                          detuning_hz, kappa_hat)
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    y = mesh_apply(n, thetas, phis, x)
    yn = np.linalg.norm(y)
    if sigma_f_hz > 0:
        nodes, weights = np.polynomial.hermite_e.hermegauss(7)
        freqs = detuning_hz + sigma_f_hz * nodes
        weights = weights / weights.sum()
    else:
        freqs, weights = [detuning_hz], [1.0]
    err2_before = err2_after = 0.0
    for df, w in zip(freqs, weights):
        t_act = {k: thetas[k] + rand_t[k]
                 + group_delay_phase(len_t[k], df, kap_t[k]) for k in keys}
        p_act = {k: phis[k] + rand_p[k]
                 + group_delay_phase(len_p[k], df, kap_p[k]) for k in keys}
        t_act_c = {k: t_prog[k] + rand_t[k]
                   + group_delay_phase(len_t[k], df, kap_t[k]) for k in keys}
        p_act_c = {k: p_prog[k] + rand_p[k]
                   + group_delay_phase(len_p[k], df, kap_p[k]) for k in keys}
        err2_before += w * (np.linalg.norm(mesh_apply(n, t_act, p_act, x) - y) / yn) ** 2
        err2_after += w * (np.linalg.norm(mesh_apply(n, t_act_c, p_act_c, x) - y) / yn) ** 2
    sys_rms = math.sqrt(np.mean(
        [group_delay_phase(len_t[k], detuning_hz, kap_t[k]) ** 2 for k in keys]
        + [group_delay_phase(len_p[k], detuning_hz, kap_p[k]) ** 2 for k in keys]))
    resid_rms = math.sqrt(np.mean(
        [(group_delay_phase(len_t[k], detuning_hz, kap_t[k])
          - group_delay_phase(len_t[k], detuning_hz, kappa_hat)) ** 2 for k in keys]
        + [(group_delay_phase(len_p[k], detuning_hz, kap_p[k])
            - group_delay_phase(len_p[k], detuning_hz, kappa_hat)) ** 2 for k in keys]))
    return math.sqrt(err2_before), math.sqrt(err2_after), sys_rms, resid_rms

def run_group_delay_benchmarks(trials=80, seed=20261230):
    """Before/after matvec precision with kappa_t pre-compensation.
    Model assumptions (stated, not measured silicon): 100+-15 um phase
    sections (lengths known), kappa_t = 0.796+-0.021 per shifter
    (compensator uses the mean), random phase error sigma = 0.01 rad
    unless stated. Detuning is carrier offset from design frequency
    (5 GHz ~ 0.04 nm at 1550 nm; 50 GHz ~ 0.4 nm, a WDM channel)."""
    scenarios = []
    for n in (8, 16, 32):
        for df_ghz in (0, 5, 10, 25):
            scenarios.append((f"mesh{n}_df{df_ghz}ghz", n, df_ghz * 1e9, 0.01, 0.0, {}))
    # isolate the systematic term (no random floor)
    scenarios.append(("mesh32_df10ghz_no_random", 32, 10e9, 0.0, 0.0, {}))
    # finite signal bandwidth: compensation centres, dispersion remains
    scenarios.append(("mesh16_df10ghz_bw5ghz", 16, 10e9, 0.01, 5e9, {}))
    scenarios.append(("mesh32_df10ghz_bw5ghz", 32, 10e9, 0.01, 5e9, {}))
    # balanced-mesh sensitivity: effective differential length 10 um
    # instead of 100 um unbalanced sections -> systematic term scales down
    scenarios.append(("mesh32_df10ghz_balanced10um", 32, 10e9, 0.01, 0.0,
                      {"length_mean_m": 10e-6, "length_sd_m": 1.5e-6}))
    scenarios.append(("mesh32_df25ghz_balanced10um", 32, 25e9, 0.01, 0.0,
                      {"length_mean_m": 10e-6, "length_sd_m": 1.5e-6}))
    # global kappa mis-estimation (true mean shifted, hat fixed)
    for eps in (0.026, 0.10):
        scenarios.append((f"mesh32_df10ghz_kappa_off_{eps:.3f}", 32, 10e9, 0.01, 0.0,
                          {"kappa_true_mean": KAPPA_T * (1 + eps)}))
    out = {"model": {
        "kappa_t": KAPPA_T, "kappa_t_sd_per_shifter": KAPPA_T_SD,
        "section_length_um_mean": 100, "section_length_um_sd": 15,
        "lengths_known_to_compensator": True,
        "trials_per_scenario": trials, "seed": seed,
        "note": "simulation only; kappa_t from phi24 Si/SiO2 stack sweep, "
                "platform must calibrate its own; section length L is the "
                "effective unbalanced (differential) delay length -- a "
                "balanced mesh has smaller effective L and proportionally "
                "smaller systematic error (see balanced10um scenarios); "
                "random phase error and in-band dispersion are not "
                "removed by pre-compensation",
    }}
    for name, n, df, sigma, sigma_f, kw in scenarios:
        rng = np.random.default_rng(seed)
        r = np.array([_precomp_trial(n, rng, df, sigma, sigma_f, **kw)
                      for _ in range(trials)])
        out[name] = {
            "n": n, "detuning_ghz": df / 1e9, "sigma_phase_rad": sigma,
            "signal_bandwidth_sd_ghz": sigma_f / 1e9,
            "systematic_phase_rms_rad": float(r[:, 2].mean()),
            "residual_systematic_rms_rad": float(r[:, 3].mean()),
            "matvec_rel_err_before_mean": float(r[:, 0].mean()),
            "matvec_rel_err_before_median": float(np.median(r[:, 0])),
            "matvec_rel_err_before_p95": float(np.percentile(r[:, 0], 95)),
            "matvec_rel_err_after_mean": float(r[:, 1].mean()),
            "matvec_rel_err_after_median": float(np.median(r[:, 1])),
            "matvec_rel_err_after_p95": float(np.percentile(r[:, 1], 95)),
            "improvement_factor_mean": float(r[:, 0].mean() / r[:, 1].mean())
            if r[:, 1].mean() > 0 else None,
        }
    return out

def random_mesh(n, rng, phase_error=0.0):
    thetas, phis = {}, {}
    for layer in range(n):
        for k in range((n - layer % 2) // 2):
            thetas[(layer, k)] = rng.uniform(0, 2 * math.pi)
            phis[(layer, k)] = rng.uniform(0, 2 * math.pi)
    U_ideal = mesh_unitary(n, thetas, phis)
    if phase_error:
        t2 = {k: v + rng.normal(0, phase_error) for k, v in thetas.items()}
        p2 = {k: v + rng.normal(0, phase_error) for k, v in phis.items()}
        return U_ideal, mesh_unitary(n, t2, p2)
    return U_ideal, U_ideal

# ---------- 2. Resonator settling linear solver ----------
def settle_linear(A, b, dt=0.002, steps=20000, tol=1e-12):
    """Analog relaxation: dx/dt = -(A x - b). The physical network settles
    to x = A^-1 b. RK4 integration of the settling dynamics.
    A must have eigenvalues with positive real part (dissipative network)."""
    x = np.zeros_like(b, dtype=float)
    hist = []
    for s in range(steps):
        def f(v): return -(A @ v - b)
        k1, k2 = f(x), f(x + dt/2 * f(x))
        k3, k4 = f(x + dt/2 * k2), f(x + dt * k2)
        x = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        if s % 200 == 0:
            r = np.linalg.norm(A @ x - b)
            hist.append(r)
            if r < tol:
                break
    return x, hist

# ---------- 3. Phase-settling Ising / MaxCut ----------
def phase_settle_maxcut(W, rng, restarts=40, steps=3000, dt=0.05):
    """Coupled-oscillator (XY) relaxation: dphi_i/dt = -sum_j W_ij sin(phi_i-phi_j)
    with antiferromagnetic coupling settles phases near 0/pi; sign(cos phi)
    is the cut. Analog dynamics, digital readout."""
    n = len(W)
    best, best_cut = None, -1
    for _ in range(restarts):
        phi = rng.uniform(0, 2 * math.pi, n)
        for s in range(steps):
            d = phi[:, None] - phi[None, :]
            phi = phi + dt * (W * np.sin(d)).sum(axis=1)  # maximise separation
            # anneal: binarising field grows over time
            phi = phi - dt * (s / steps) * 0.5 * np.sin(2 * phi)
        sgn = np.sign(np.cos(phi)); sgn[sgn == 0] = 1
        cut = 0.25 * float(np.sum(W * (1 - np.outer(sgn, sgn))))
        if cut > best_cut:
            best, best_cut = sgn.copy(), cut
    return best, best_cut

def brute_maxcut(W):
    n = len(W); best = 0
    for mask in range(1 << n):
        s = np.array([1 if (mask >> i) & 1 else -1 for i in range(n)], float)
        best = max(best, 0.25 * float(np.sum(W * (1 - np.outer(s, s)))))
    return best

# ---------- benchmarks ----------
def run_benchmarks():
    rng = np.random.default_rng(42)
    out = {}

    # MZI mesh: unitarity + matvec accuracy + phase-error sensitivity
    for n in (8, 16, 32):
        U, Uerr = random_mesh(n, rng, phase_error=0.01)
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        out[f"mzi_mesh_{n}"] = {
            "unitarity_err": float(np.linalg.norm(U.conj().T @ U - np.eye(n))),
            "matvec_rel_err_phase_err_0.01rad": float(
                np.linalg.norm(Uerr @ x - U @ x) / np.linalg.norm(U @ x)),
            "mzi_count": int(sum((n - l % 2) // 2 for l in range(n))),
            "optical_depth_layers": n,
        }
    # group-delay (kappa_t) pre-compensation: precision before/after
    out["group_delay_precompensation"] = run_group_delay_benchmarks()

    # digital timing reference for the same matvec (this CPU, numpy)
    n = 32; U, _ = random_mesh(n, rng); x = rng.normal(size=n) + 1j*rng.normal(size=n)
    t0 = time.perf_counter()
    for _ in range(2000): U @ x
    out["digital_matvec_32_us"] = (time.perf_counter() - t0) / 2000 * 1e6
    # photonic latency model: n layers x ~100 um MZI path at c/n_g (n_g~4.2 Si)
    out["photonic_propagation_32_ns_model"] = 32 * 100e-6 / (3e8 / 4.2) * 1e9

    # Resonator settling vs digital solve
    for n in (8, 16, 32):
        M = rng.normal(size=(n, n))
        A = M @ M.T + n * np.eye(n)          # dissipative (SPD) network
        b = rng.normal(size=n)
        x, hist = settle_linear(A, b)
        xd = np.linalg.solve(A, b)
        t0 = time.perf_counter()
        for _ in range(200): np.linalg.solve(A, b)
        out[f"settle_solve_{n}"] = {
            "residual": float(np.linalg.norm(A @ x - b)),
            "err_vs_digital": float(np.linalg.norm(x - xd)),
            "settle_steps_recorded": len(hist),
            "digital_solve_us": (time.perf_counter() - t0) / 200 * 1e6,
        }

    # Phase settling MaxCut vs brute force
    for n in (10, 14):
        W = (rng.random((n, n)) < 0.4) * rng.random((n, n))
        W = np.triu(W, 1); W = W + W.T
        _, cut = phase_settle_maxcut(W, rng)
        opt = brute_maxcut(W)
        out[f"maxcut_{n}"] = {"phase_settle_cut": cut, "brute_optimum": opt,
                              "ratio": cut / opt}
    return out

def build_layout():
    import gdsfactory as gf
    gf.gpdk.PDK.activate()
    c = gf.Component("faza1")
    # 8x8 MZI mesh: rows of MZIs, Clements layout sketch on generic PDK
    n = 8
    for layer in range(n):
        for k, i in enumerate(range(layer % 2, n - 1, 2)):
            m = c << gf.components.mzi2x2_2x2()
            m.move((layer * 220, i * 60))
    # coupled resonator bank
    for i in range(8):
        r = c << gf.components.ring_single(radius=10)
        r.move((n * 220 + 200, i * 60))
    # labels + alignment marks
    for txt, pos in [("FAZA-1 PHOTONIC ANALOG COPROCESSOR", (0, n * 60 + 80)),
                     ("MZI MESH 8x8", (0, n * 60 + 40)),
                     ("RESONATOR BANK", (n * 220 + 200, n * 60 + 40))]:
        t = c << gf.components.text(text=txt, size=30)
        t.move(pos)
    for pos in [(0, 0), (n * 220 + 600, 0), (0, n * 60 + 150), (n * 220 + 600, n * 60 + 150)]:
        a = c << gf.components.cross(length=40, width=4)
        a.move(pos)
    os.makedirs(os.path.join(ROOT, "layout"), exist_ok=True)
    path = os.path.join(ROOT, "layout", "faza1.gds")
    c.write_gds(path)
    polys = c.get_polygons_points()
    areas = []
    for layer_polys in polys.values():
        for p in layer_polys:
            p = np.asarray(p, float)
            areas.append(abs(np.sum(p[:,0]*np.roll(p[:,1],-1) - np.roll(p[:,0],-1)*p[:,1]))/2)
    return {"gds": "layout/faza1.gds", "polygons": len(areas),
            "zero_area_polygons": int(sum(1 for a in areas if a == 0)),
            "bbox_um": [float(v) for v in c.bbox_np().ravel()]}

if __name__ == "__main__":
    results = run_benchmarks()
    try:
        results["layout"] = build_layout()
    except Exception as e:  # layout optional if gdsfactory absent
        results["layout"] = {"error": str(e)}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "benchmarks.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
