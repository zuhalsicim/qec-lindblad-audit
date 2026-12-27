# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Deterministic zero-dependency 3-panel SVG summary for qec-lindblad-audit."""

from __future__ import annotations

import math
from typing import Any


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_summary_svg(summary: dict[str, Any]) -> str:
    """Render 3-panel SVG: Lindblad positivity, Blackwell 6q trace vs min_eig, Erasure QEC."""
    w, h = 1140, 405
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Rydberg Lindblad positivity and neutral-atom erasure QEC audit">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        "    .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "    .sub { font-size: 11px; fill: #475569; }",
        "    .ptitle { font-size: 13px; font-weight: 700; fill: #0f172a; }",
        "    .lbl { font-size: 10.5px; fill: #1e293b; }",
        "    .val { font-size: 10px; font-weight: 600; fill: #0f172a; }",
        "    .axis { stroke: #94a3b8; stroke-width: 1; }",
        "  </style>",
        f'  <rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        '  <text x="24" y="30" class="title">'
        "Rydberg Lindblad Positivity Breakdown and Neutral-Atom Erasure QEC</text>",
        '  <text x="24" y="48" class="sub">'
        "Deterministic CPU + live NVIDIA RTX PRO 6000 Blackwell sm_120 measurements: "
        "trace vs positivity, Kraus CPTP speed, and 200k-shot erasure decoding</text>",
    ]

    # Panel A: 6-qubit Blackwell Lindblad log10 Frobenius error & positivity status
    px0, py0, pw, ph = 24, 68, 360, 312
    lines.append(
        f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{px0 + 12}" y="{py0 + 22}" class="ptitle">'
        "A. 6-Qubit Rydberg Lindblad (Blackwell sm_120)</text>"
    )
    bw_rows = summary["blackwell_6q_lindblad"]
    order = [
        ("rk4_fp32_ieee", "RK4 fp32 IEEE"),
        ("rk4_tf32", "RK4 TF32"),
        ("rk4_fp16", "RK4 fp16"),
        ("rk4_bf16", "RK4 bf16"),
        ("euler_fp64_dt005", "Euler fp64 dt=5e-3"),
        ("euler_fp64_dt020", "Euler fp64 dt=2e-2"),
        ("kraus_cptp_fp32", "Kraus CPTP fp32"),
        ("kraus_cptp_bf16", "Kraus CPTP bf16"),
    ]
    bx = px0 + 132
    max_bw = 152.0
    for i, (key, label) in enumerate(order):
        row = bw_rows[key]
        y = py0 + 40 + i * 31
        frob = max(float(row["frob_err_vs_fp64_rk4"]), 1e-8)
        min_e = float(row["min_eigenvalue"])
        log_val = max(0.0, math.log10(frob) + 7.5)  # maps 1e-7..1e4 -> ~0.5..11.5
        bar_w = min(max_bw, max(4.0, (log_val / 11.5) * max_bw))
        neg = min_e < 0.0
        fill = "#dc2626" if neg else "#0d9488"
        lines.append(f'  <text x="{px0 + 10}" y="{y + 13}" class="lbl">{_esc(label)}</text>')
        lines.append(
            f'  <rect x="{bx}" y="{y + 1}" width="{bar_w:.1f}" height="16" '
            f'fill="{fill}" rx="3"/>'
        )
        tag = f"{frob:.1e}" + (" (neg eig)" if neg else " (PSD)")
        lines.append(
            f'  <text x="{bx + bar_w + 4:.1f}" y="{y + 13}" class="val">{_esc(tag)}</text>'
        )
    lines.append(
        f'  <text x="{px0 + 12}" y="{py0 + 299}" class="sub">'
        "Red: negative eigenvalues (unphysical); Euler dt=2e-2 keeps Tr=1</text>"
    )

    # Panel B: Blackwell 200k-shot Erasure-Aware vs Erasure-Blind QEC (p_e=0.18, p_p=0.008)
    qx0, qw = 404, 356
    lines.append(
        f'  <rect x="{qx0}" y="{py0}" width="{qw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{qx0 + 12}" y="{py0 + 22}" class="ptitle">'
        "B. Neutral-Atom Erasure QEC (200k Shots, sm_120)</text>"
    )
    qec = summary["blackwell_erasure_qec_pe18"]
    pl, pr, pt, pb = qx0 + 54, qx0 + qw - 22, py0 + 46, py0 + 266
    lines.append(f'  <line x1="{pl}" y1="{pb}" x2="{pr}" y2="{pb}" class="axis"/>')
    lines.append(f'  <line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pb}" class="axis"/>')
    dists = [3, 5, 7, 9, 11]

    def _qxy(d_val: int, p_val: float) -> tuple[float, float]:
        xx = pl + ((d_val - 3) / 8.0) * (pr - pl)
        # log10 scale from 1e-6 to 1e-1
        clamped = max(p_val, 2e-6)
        lv = (math.log10(clamped) - (-6.0)) / 5.0
        yy = pb - max(0.0, min(1.0, lv)) * (pb - pt)
        return xx, yy

    blind_pts: list[str] = []
    aware_pts: list[str] = []
    for d in dists:
        rec = qec[f"d{d}"]
        xb, yb = _qxy(d, float(rec["blind_p_L"]))
        xa, ya = _qxy(d, float(rec["erasure_aware_p_L"]))
        blind_pts.append(f"{xb:.1f},{yb:.1f}")
        aware_pts.append(f"{xa:.1f},{ya:.1f}")
        lines.append(f'  <text x="{xb - 6:.1f}" y="{pb + 15}" class="sub">d={d}</text>')
    lines.append(
        f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.4" '
        f'points="{" ".join(blind_pts)}"/>'
    )
    lines.append(
        f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.4" '
        f'points="{" ".join(aware_pts)}"/>'
    )
    for d in dists:
        rec = qec[f"d{d}"]
        xb, yb = _qxy(d, float(rec["blind_p_L"]))
        xa, ya = _qxy(d, float(rec["erasure_aware_p_L"]))
        lines.append(f'  <circle cx="{xb:.1f}" cy="{yb:.1f}" r="3.6" fill="#b91c1c"/>')
        lines.append(f'  <circle cx="{xa:.1f}" cy="{ya:.1f}" r="3.6" fill="#0f766e"/>')
        if d == 9:
            lines.append(
                f'  <text x="{xa - 46:.1f}" y="{ya - 8:.1f}" class="val" fill="#0f766e">'
                f"{rec['suppression_x']:.0f}x lower</text>"
            )
    lines.append(
        f'  <text x="{pl + 6}" y="{pt + 10}" class="val" fill="#b91c1c">Erasure-blind</text>'
    )
    lines.append(
        f'  <text x="{pl + 6}" y="{pt + 26}" class="val" fill="#0f766e">Erasure-aware MAP</text>'
    )
    lines.append(
        f'  <text x="{qx0 + 12}" y="{py0 + 299}" class="sub">'
        "Log10 P_L (d=11 aware: 0/200,000 errors vs 52/200,000 blind)</text>"
    )

    # Panel C: Z-Biased Cat-Qubit Noise vs Isotropic Patch + CPU Lindblad Wall-Clock Summary
    cx0, cw = 780, 336
    lines.append(
        f'  <rect x="{cx0}" y="{py0}" width="{cw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{cx0 + 12}" y="{py0 + 22}" class="ptitle">'
        "C. Z-Biased Cat QEC (eta=100, p=0.04)</text>"
    )
    cat_rows = summary["biased_cat_qec"]
    for i, row in enumerate(cat_rows):
        y = py0 + 54 + i * 86
        d = int(row["distance"])
        n_q = d * d
        p_iso = float(row["unbiased_2d_patch_err"])
        p_rep = float(row["z_biased_rep_err"])
        supp = float(row["suppression_x"])
        verdict = f"{supp:.2f}x lower P_L" if supp >= 1.0 else "X-floor overtakes rep"
        lines.append(
            f'  <text x="{cx0 + 14}" y="{y}" class="val">'
            f"N = {n_q} qubits (d_sq = {d}): {verdict}</text>"
        )
        scale = 210.0 / max(p_iso, p_rep, 1e-4)
        w_iso = min(210.0, max(4.0, p_iso * scale))
        w_rep = min(210.0, max(4.0, p_rep * scale))
        lines.append(
            f'  <rect x="{cx0 + 14}" y="{y + 10}" width="{w_iso:.1f}" height="15" '
            f'fill="#d97706" rx="3"/>'
        )
        lines.append(
            f'  <text x="{cx0 + 18 + w_iso:.1f}" y="{y + 22}" class="sub">'
            f"iso {p_iso:.4f}</text>"
        )
        lines.append(
            f'  <rect x="{cx0 + 14}" y="{y + 30}" width="{w_rep:.1f}" height="15" '
            f'fill="#2563eb" rx="3"/>'
        )
        lines.append(
            f'  <text x="{cx0 + 18 + w_rep:.1f}" y="{y + 42}" class="sub">'
            f"Z-rep {p_rep:.4f}</text>"
        )
    lines.append(
        f'  <text x="{cx0 + 14}" y="{py0 + 245}" class="lbl">'
        "Kraus CPTP fp32 vs RK4 fp32 (6q Blackwell):</text>"
    )
    lines.append(
        f'  <text x="{cx0 + 14}" y="{py0 + 263}" class="val" fill="#0f766e">'
        "162 ms vs 764 ms (4.7x faster, 0.0 neg eig)</text>"
    )
    lines.append(
        f'  <text x="{cx0 + 14}" y="{py0 + 299}" class="sub">'
        "Same qubit budget favors Z-biased code when eta = 100</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"
