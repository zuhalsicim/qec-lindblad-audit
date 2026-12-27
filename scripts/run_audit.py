# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Run deterministic CPU audit, combine with Blackwell sm_120 JSON, and render SVG."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from qec_lindblad_audit.erasure_qec import run_biased_cat_qec_audit, run_erasure_qec_audit
from qec_lindblad_audit.lindblad import run_lindblad_cpu_audit
from qec_lindblad_audit.plotting import render_summary_svg

ROOT = Path(__file__).resolve().parents[1]
BW_JSON = ROOT / "results" / "blackwell_sm120_6q_lindblad_and_erasure_qec.json"
OUT_JSON = ROOT / "results" / "audit_summary.json"
OUT_SVG = ROOT / "docs" / "qec_lindblad_summary.svg"


def main() -> None:
    cpu_lindblad = run_lindblad_cpu_audit(n_qubits=4, t_final=1.5)
    cpu_erasure = run_erasure_qec_audit(shots=50_000, p_erasure=0.18, p_pauli=0.008, seed=2026)
    cat_rows = run_biased_cat_qec_audit(shots=50_000, p_total=0.04, eta_bias=100.0, seed=2027)
    bw = json.loads(BW_JSON.read_text(encoding="utf-8"))

    summary = {
        "cpu_4q_lindblad": [dataclasses.asdict(r) for r in cpu_lindblad],
        "cpu_erasure_qec": [dataclasses.asdict(r) for r in cpu_erasure],
        "biased_cat_qec": [dataclasses.asdict(r) for r in cat_rows],
        "blackwell_6q_lindblad": bw["rydberg_6q_lindblad"],
        "blackwell_erasure_qec_pe18": bw["erasure_qec_200k_shots"]["pe_0.18_pp_0.008"],
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(render_summary_svg(summary), encoding="utf-8")

    print("=== 1. CPU 4-Qubit Rydberg Lindblad Audit ===")
    for r in cpu_lindblad:
        print(
            f"  {r.name:24s} | tr_err={r.trace_err:.2e} | min_eig={r.min_eigenvalue:+.2e} "
            f"| frob={r.frob_err_vs_ref:.2e} | broken={r.positivity_broken}"
        )
    print("\n=== 2. CPU Neutral-Atom Erasure QEC (50k shots) ===")
    for r in cpu_erasure:
        print(
            f"  d={r.distance:2d} | blind={r.blind_logical_err:.4e} "
            f"| aware={r.erasure_aware_logical_err:.4e} | supp={r.suppression_x:.2f}x"
        )
    print("\n=== 3. Z-Biased Cat-Qubit QEC (eta=100, 50k shots) ===")
    for r in cat_rows:
        print(
            f"  d_sq={r.distance} (N={r.distance**2:2d}) | iso={r.unbiased_2d_patch_err:.4e} "
            f"| Z-rep={r.z_biased_rep_err:.4e} | supp={r.suppression_x:.2f}x"
        )


if __name__ == "__main__":
    main()
