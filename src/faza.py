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
