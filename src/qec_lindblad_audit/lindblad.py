# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Rydberg-chain Lindblad master equation integrator and precision positivity audit."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LindbladAuditRow:
    name: str
    method: str
    precision: str
    dt: float
    steps: int
    trace_err: float
    hermiticity_err: float
    min_eigenvalue: float
    negative_eig_mass: float
    frob_err_vs_ref: float
    positivity_broken: bool


def round_bf16(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact IEEE-754 round-to-nearest-even bfloat16 rounding in NumPy."""
    f32 = np.asarray(arr, dtype=np.float32)
    u = f32.view(np.uint32).copy()
    finite = np.isfinite(f32)
    u_fin = u[finite]
    lsb = (u_fin >> np.uint32(16)) & np.uint32(1)
    u[finite] = (u_fin + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.asarray(u.view(np.float32), dtype=np.float64)


def _cast(arr: NDArray[np.float64], precision: str) -> NDArray[np.float64]:
    if precision == "fp64":
        return arr.astype(np.float64, copy=False)
    if precision == "fp32":
        return arr.astype(np.float32).astype(np.float64)
    if precision == "fp16":
        return arr.astype(np.float16).astype(np.float64)
    if precision == "bf16":
        return round_bf16(arr)
    raise ValueError(f"Unsupported precision: {precision}")


def build_rydberg_chain_operators(
    n_qubits: int = 4,
    omega: float = 2.0,
    delta: float = 1.5,
    c6: float = 8.0,
    gamma_decay: float = 0.08,
    gamma_deph: float = 0.12,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]], NDArray[np.float64]]:
    """Construct Hamiltonian H, jump operators L_k, and sum_k L_k^T L_k."""
    dim = 1 << n_qubits
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    n_op = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)

    def _embed(op: NDArray[np.float64], site: int) -> NDArray[np.float64]:
        out = np.array([[1.0]], dtype=np.float64)
        for i in range(n_qubits):
            out = np.asarray(
                np.kron(out, op if i == site else np.eye(2, dtype=np.float64)),
                dtype=np.float64,
            )
        return out

    h = np.zeros((dim, dim), dtype=np.float64)
    n_sites = [_embed(n_op, i) for i in range(n_qubits)]
    for i in range(n_qubits):
        h += 0.5 * omega * _embed(sx, i) - delta * n_sites[i]
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            v_ij = c6 / float((j - i) ** 6)
            if v_ij > 1e-4:
                h += v_ij * (n_sites[i] @ n_sites[j])

    jumps: list[NDArray[np.float64]] = []
    for i in range(n_qubits):
        jumps.append(math.sqrt(gamma_decay) * _embed(sm, i))
        jumps.append(math.sqrt(gamma_deph) * _embed(sz, i))
    ldl = np.zeros((dim, dim), dtype=np.float64)
    for op in jumps:
        ldl += op.T @ op
    return h, jumps, ldl


def _rhs(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    h: NDArray[np.float64],
    l_stack: NDArray[np.float64],
    ldl: NDArray[np.float64],
    prec: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ha = _cast(h @ a, prec)
    ah = _cast(a @ h, prec)
    hb = _cast(h @ b, prec)
    bh = _cast(b @ h, prec)
    lt = np.swapaxes(l_stack, -1, -2)
    la = _cast(l_stack @ a, prec)
    lb = _cast(l_stack @ b, prec)
    jump_a = _cast(np.sum(_cast(la @ lt, prec), axis=0), prec)
    jump_b = _cast(np.sum(_cast(lb @ lt, prec), axis=0), prec)
    anti_a = _cast(0.5 * (_cast(ldl @ a, prec) + _cast(a @ ldl, prec)), prec)
    anti_b = _cast(0.5 * (_cast(ldl @ b, prec) + _cast(b @ ldl, prec)), prec)
    da = _cast((hb - bh) + (jump_a - anti_a), prec)
    db = _cast((ah - ha) + (jump_b - anti_b), prec)
    return da, db


def _kraus_step(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    h: NDArray[np.float64],
    l_stack: NDArray[np.float64],
    ldl: NDArray[np.float64],
    dt: float,
    prec: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    dim = a.shape[0]
    eye = np.eye(dim, dtype=np.float64)
    m0 = _cast(eye - 0.5 * dt * ldl - 0.5 * dt * dt * _cast(h @ h, prec), prec)
    n0 = _cast(-dt * h, prec)
    u_re = _cast(_cast(m0 @ a, prec) - _cast(n0 @ b, prec), prec)
    u_im = _cast(_cast(m0 @ b, prec) + _cast(n0 @ a, prec), prec)
    a_out = _cast(_cast(u_re @ m0.T, prec) + _cast(u_im @ n0.T, prec), prec)
    b_out = _cast(_cast(u_im @ m0.T, prec) - _cast(u_re @ n0.T, prec), prec)
    lt = np.swapaxes(l_stack, -1, -2)
    la = _cast(l_stack @ a, prec)
    lb = _cast(l_stack @ b, prec)
    a_out = _cast(a_out + dt * np.sum(_cast(la @ lt, prec), axis=0), prec)
    b_out = _cast(b_out + dt * np.sum(_cast(lb @ lt, prec), axis=0), prec)
    tr = float(np.trace(a_out))
    return _cast(a_out / tr, prec), _cast(b_out / tr, prec)


def run_lindblad_cpu_audit(n_qubits: int = 4, t_final: float = 1.5) -> list[LindbladAuditRow]:
    """Run deterministic 4-qubit Rydberg Lindblad audit across integrators and precisions."""
    h0, jumps0, ldl0 = build_rydberg_chain_operators(n_qubits=n_qubits)
    l_stack0 = np.stack(jumps0, axis=0)
    dim = h0.shape[0]
    rho0 = np.zeros((dim, dim), dtype=np.float64)
    rho0[0, 0] = 1.0

    configs: list[tuple[str, str, str, float]] = [
        ("RK4 fp64 (ref)", "rk4", "fp64", 0.005),
        ("RK4 fp32", "rk4", "fp32", 0.005),
        ("RK4 fp16", "rk4", "fp16", 0.005),
        ("RK4 bf16", "rk4", "bf16", 0.005),
        ("Euler fp64 (dt=0.005)", "euler", "fp64", 0.005),
        ("Euler fp64 (dt=0.030)", "euler", "fp64", 0.030),
        ("Kraus CPTP fp32", "kraus", "fp32", 0.005),
        ("Kraus CPTP bf16", "kraus", "bf16", 0.005),
    ]

    rows: list[LindbladAuditRow] = []
    rho_ref: NDArray[np.complex128] | None = None
    for name, method, prec, dt in configs:
        steps = int(round(t_final / dt))
        h = _cast(h0, prec)
        l_stack = _cast(l_stack0, prec)
        ldl = _cast(ldl0, prec)
        a = _cast(rho0.copy(), prec)
        b = np.zeros_like(a)
        for _ in range(steps):
            if method == "rk4":
                k1a, k1b = _rhs(a, b, h, l_stack, ldl, prec)
                k2a, k2b = _rhs(
                    _cast(a + 0.5 * dt * k1a, prec),
                    _cast(b + 0.5 * dt * k1b, prec),
                    h,
                    l_stack,
                    ldl,
                    prec,
                )
                k3a, k3b = _rhs(
                    _cast(a + 0.5 * dt * k2a, prec),
                    _cast(b + 0.5 * dt * k2b, prec),
                    h,
                    l_stack,
                    ldl,
                    prec,
                )
                k4a, k4b = _rhs(
                    _cast(a + dt * k3a, prec),
                    _cast(b + dt * k3b, prec),
                    h,
                    l_stack,
                    ldl,
                    prec,
                )
                a = _cast(a + (dt / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a), prec)
                b = _cast(b + (dt / 6.0) * (k1b + 2.0 * k2b + 2.0 * k3b + k4b), prec)
            elif method == "euler":
                da, db = _rhs(a, b, h, l_stack, ldl, prec)
                a = _cast(a + dt * da, prec)
                b = _cast(b + dt * db, prec)
            elif method == "kraus":
                a, b = _kraus_step(a, b, h, l_stack, ldl, dt, prec)
            else:
                raise ValueError(f"Unsupported method: {method}")

        rho = a + 1j * b
        if rho_ref is None:
            rho_ref = rho.copy()
        tr_err = float(abs(np.trace(rho).real - 1.0))
        herm_err = float(np.linalg.norm(rho - rho.conj().T))
        eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
        min_eig = float(np.min(eigs))
        neg_mass = float(np.sum(-np.minimum(eigs, 0.0)))
        frob = float(np.linalg.norm(rho - rho_ref))
        rows.append(
            LindbladAuditRow(
                name=name,
                method=method,
                precision=prec,
                dt=dt,
                steps=steps,
                trace_err=tr_err,
                hermiticity_err=herm_err,
                min_eigenvalue=min_eig,
                negative_eig_mass=neg_mass,
                frob_err_vs_ref=frob,
                positivity_broken=min_eig < -1e-9,
            )
        )
    return rows
