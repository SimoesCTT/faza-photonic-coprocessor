import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from faza import (random_mesh, settle_linear, phase_settle_maxcut, brute_maxcut,
                  mzi, mesh_unitary, mesh_apply, mesh_keys,
                  group_delay_phase, precompensate_phases,
                  run_group_delay_benchmarks, KAPPA_T)

def test_mzi_unitary():
    U = mzi(0.7, 1.3)
    assert np.linalg.norm(U.conj().T @ U - np.eye(2)) < 1e-12

def test_mesh_unitary_and_energy():
    rng = np.random.default_rng(1)
    U, _ = random_mesh(16, rng)
    assert np.linalg.norm(U.conj().T @ U - np.eye(16)) < 1e-10
    x = rng.normal(size=16) + 1j * rng.normal(size=16)
    assert abs(np.linalg.norm(U @ x) - np.linalg.norm(x)) < 1e-10

def test_settle_solves_linear_system():
    rng = np.random.default_rng(2)
    n = 12
    M = rng.normal(size=(n, n)); A = M @ M.T + n * np.eye(n); b = rng.normal(size=n)
    x, _ = settle_linear(A, b)
    assert np.linalg.norm(A @ x - b) < 1e-8
    assert np.linalg.norm(x - np.linalg.solve(A, b)) < 1e-8

def test_phase_settle_maxcut_near_optimal():
    rng = np.random.default_rng(3)
    n = 10
    W = (rng.random((n, n)) < 0.4) * rng.random((n, n))
    W = np.triu(W, 1); W = W + W.T
    _, cut = phase_settle_maxcut(W, rng)
    assert cut >= 0.9 * brute_maxcut(W)

def test_mesh_apply_matches_unitary():
    rng = np.random.default_rng(4)
    n = 16
    thetas = {k: rng.uniform(0, 6.283) for k in mesh_keys(n)}
    phis = {k: rng.uniform(0, 6.283) for k in mesh_keys(n)}
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    assert np.linalg.norm(mesh_apply(n, thetas, phis, x)
                          - mesh_unitary(n, thetas, phis) @ x) < 1e-10

def test_precompensation_cancels_known_group_delay():
    # exact kappa knowledge + no random error -> exact cancellation
    rng = np.random.default_rng(5)
    n = 8
    thetas = {k: rng.uniform(0, 6.283) for k in mesh_keys(n)}
    phis = {k: rng.uniform(0, 6.283) for k in mesh_keys(n)}
    len_t = {k: 100e-6 for k in mesh_keys(n)}
    len_p = {k: 120e-6 for k in mesh_keys(n)}
    df = 10e9
    t_prog, p_prog = precompensate_phases(thetas, phis, len_t, len_p, df)
    t_act = {k: t_prog[k] + group_delay_phase(len_t[k], df, KAPPA_T) for k in thetas}
    p_act = {k: p_prog[k] + group_delay_phase(len_p[k], df, KAPPA_T) for k in phis}
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    assert np.linalg.norm(mesh_apply(n, t_act, p_act, x)
                          - mesh_apply(n, thetas, phis, x)) < 1e-10
    # zero detuning -> nothing to compensate
    t0, p0 = precompensate_phases(thetas, phis, len_t, len_p, 0.0)
    assert t0 == thetas and p0 == phis

def test_group_delay_benchmark_improves_and_floor_remains():
    out = run_group_delay_benchmarks(trials=30)
    s = out["mesh32_df10ghz"]
    assert s["matvec_rel_err_after_mean"] < 0.25 * s["matvec_rel_err_before_mean"]
    # after compensation the error sits at the random-phase floor, not zero
    floor = out["mesh32_df0ghz"]["matvec_rel_err_after_mean"]
    assert 0.5 * floor < s["matvec_rel_err_after_mean"] < 2.0 * floor
    # no detuning -> no improvement claimed
    z = out["mesh32_df0ghz"]
    assert abs(z["improvement_factor_mean"] - 1.0) < 0.05
