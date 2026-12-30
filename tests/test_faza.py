import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from faza import random_mesh, settle_linear, phase_settle_maxcut, brute_maxcut, mzi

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
