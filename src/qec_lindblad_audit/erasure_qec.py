# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Neutral-atom erasure-aware QEC and Z-biased cat-qubit repetition-code benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ErasureQecRow:
    distance: int
    p_erasure: float
    p_pauli: float
    blind_logical_err: float
    erasure_aware_logical_err: float
    suppression_x: float


@dataclass(frozen=True)
class BiasedCatRow:
    distance: int
    eta_bias: float
    p_total: float
    unbiased_2d_patch_err: float
    z_biased_rep_err: float
    suppression_x: float


def run_erasure_qec_audit(
    shots: int = 50_000,
    p_erasure: float = 0.18,
    p_pauli: float = 0.008,
    seed: int = 2026,
) -> list[ErasureQecRow]:
    """Compare erasure-blind vs erasure-aware MAP decoding across code distances."""
    rng = np.random.default_rng(seed)
    rows: list[ErasureQecRow] = []
    for d in (3, 5, 7, 9):
        u = rng.random((shots, d))
        erased = u < p_erasure
        e_flip = erased & (rng.random((shots, d)) < 0.5)
        p_flip = (~erased) & (u >= p_erasure) & (u < p_erasure + p_pauli)
        total_flips = e_flip | p_flip

        blind_err = float(np.mean((total_flips.sum(axis=1) * 2) > d))
        n_surv = (~erased).sum(axis=1)
        n_surv_flip = p_flip.sum(axis=1)
        strict_fail = (n_surv > 0) & (2 * n_surv_flip > n_surv)
        tie_or_empty = (n_surv == 0) | (2 * n_surv_flip == n_surv)
        aware_err = float(np.mean(strict_fail.astype(np.float64) + 0.5 * tie_or_empty))
        supp = blind_err / max(aware_err, 1e-12)
        rows.append(
            ErasureQecRow(
                distance=d,
                p_erasure=p_erasure,
                p_pauli=p_pauli,
                blind_logical_err=blind_err,
                erasure_aware_logical_err=aware_err,
                suppression_x=supp,
            )
        )
    return rows


def run_biased_cat_qec_audit(
    shots: int = 50_000,
    p_total: float = 0.04,
    eta_bias: float = 100.0,
    seed: int = 2027,
) -> list[BiasedCatRow]:
    """Compare isotropic distance-d_x=d_z square budget vs Z-biased repetition budget.

    Under strong Z-bias (p_z = eta/(eta+1) * p_total, p_x = 1/(eta+1) * p_total) at fixed
    data-qubit budget N = d_sq^2:
    - An isotropic d_sq x d_sq patch corrects floor((d_sq-1)/2) Z errors and X errors.
    - A Z-biased 1D repetition code on the same N = d_sq^2 qubits corrects floor((N-1)/2)
      Z errors while exposing N qubits to rare X flips (p_x).
    """
    rng = np.random.default_rng(seed)
    p_z = p_total * (eta_bias / (eta_bias + 1.0))
    p_x = p_total * (1.0 / (eta_bias + 1.0))
    rows: list[BiasedCatRow] = []
    for d_sq in (3, 5):
        n_qubits = d_sq * d_sq
        # Isotropic patch logical Z failure on a weight-d_sq logical representative (lower bound)
        iso_z = rng.random((shots, d_sq)) < p_z
        iso_x = rng.random((shots, d_sq)) < p_x
        iso_fail = float(
            np.mean(((iso_z.sum(axis=1) * 2) > d_sq) | ((iso_x.sum(axis=1) * 2) > d_sq))
        )

        # Z-biased repetition code on all n_qubits: Z protected by majority, any odd X flips logical
        rep_z = rng.random((shots, n_qubits)) < p_z
        rep_x = rng.random((shots, n_qubits)) < p_x
        rep_z_fail = (rep_z.sum(axis=1) * 2) > n_qubits
        rep_x_fail = (rep_x.sum(axis=1) % 2) == 1
        rep_fail = float(np.mean(rep_z_fail | rep_x_fail))

        rows.append(
            BiasedCatRow(
                distance=d_sq,
                eta_bias=eta_bias,
                p_total=p_total,
                unbiased_2d_patch_err=iso_fail,
                z_biased_rep_err=rep_fail,
                suppression_x=iso_fail / max(rep_fail, 1e-12),
            )
        )
    return rows
