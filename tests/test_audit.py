# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Rydberg Lindblad positivity, erasure/cat QEC, and SVG determinism."""

from __future__ import annotations

import json
from pathlib import Path

from qec_lindblad_audit.erasure_qec import run_biased_cat_qec_audit, run_erasure_qec_audit
from qec_lindblad_audit.lindblad import run_lindblad_cpu_audit
from qec_lindblad_audit.plotting import render_summary_svg

ROOT = Path(__file__).resolve().parents[1]


def test_lindblad_positivity_and_euler_trace_trap() -> None:
    rows = {r.name: r for r in run_lindblad_cpu_audit(n_qubits=4, t_final=1.5)}
    assert not rows["RK4 fp64 (ref)"].positivity_broken
    assert not rows["RK4 fp32"].positivity_broken
    assert not rows["Kraus CPTP fp32"].positivity_broken
    assert rows["RK4 bf16"].frob_err_vs_ref > 1e-2
    assert rows["Kraus CPTP bf16"].positivity_broken
    # Euler keeps trace near 1 while violating positivity
    euler_coarse = rows["Euler fp64 (dt=0.030)"]
    assert euler_coarse.trace_err < 1e-12
    assert euler_coarse.positivity_broken


def test_erasure_and_biased_cat_qec_suppression() -> None:
    er = {r.distance: r for r in run_erasure_qec_audit(shots=20_000, seed=11)}
    assert er[7].suppression_x > 10.0
    assert er[9].erasure_aware_logical_err < er[9].blind_logical_err
    cat = {r.distance: r for r in run_biased_cat_qec_audit(shots=20_000, seed=12)}
    assert cat[3].suppression_x > 1.0


def test_saved_summary_and_svg_are_deterministic() -> None:
    summary_path = ROOT / "results" / "audit_summary.json"
    svg_path = ROOT / "docs" / "qec_lindblad_summary.svg"
    assert summary_path.exists()
    assert svg_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert svg_path.read_text(encoding="utf-8") == render_summary_svg(summary)
