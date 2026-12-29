# qec-lindblad-audit

<p>
  <a href="https://github.com/zuhalsicim/qec-lindblad-audit/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/qec-lindblad-audit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/zuhalsicim/qec-lindblad-audit"><img src="https://codecov.io/gh/zuhalsicim/qec-lindblad-audit/graph/badge.svg" alt="Codecov"></a>
  <a href="https://codespaces.new/zuhalsicim/qec-lindblad-audit"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

Numerical positivity, Hermiticity, and trace audit for open-system Rydberg-chain Lindblad master equations paired with neutral-atom erasure-aware and Z-biased cat-qubit QEC decoding benchmarks on CPU and `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`).

Interactive explorer: [Blackwell sm_120 Precision Atlas](https://zuhalsicimkaradavut.com/blackwell-atlas/) · Raw GPU dataset: [ZuhalSicim/blackwell-sciml-precision-bench](https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench)

![Rydberg Lindblad positivity breakdown and neutral-atom erasure QEC](docs/qec_lindblad_summary.svg)

## 1. Open-System 6-Qubit Rydberg Lindblad Master Equation (`Blackwell sm_120`)

Evolving a 6-qubit (`64 x 64` density matrix) Rydberg chain (`Omega = 2.0`, `Delta = 1.5`, `C_6 = 8.0`, amplitude decay `0.08`, dephasing `0.12`) to `T = 2.0` from `|000000>` on `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `PyTorch 2.13.0+cu130`, raw artifact [results/blackwell_sm120_6q_lindblad_and_erasure_qec.json](results/blackwell_sm120_6q_lindblad_and_erasure_qec.json)):

| Integrator & Precision | Wall Time | Trace Err `|Tr(rho) - 1|` | Hermiticity Err | Min Eigenvalue `lambda_min` | Neg Eig Mass | Frobenius Err vs `RK4 fp64` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `RK4 fp64` (reference, `dt=0.005`) | `730 ms` | `0.0` | `0.0` | `+1.31e-7` | `0.0` | `0.0` |
| `RK4 fp32 IEEE` (`dt=0.005`) | `764 ms` | `2.52e-7` | `0.0` | `+1.31e-7` | `0.0` | `1.84e-7` |
| `RK4 TF32` (`dt=0.005`) | `565 ms` | `4.34e-4` | `0.0` | `+1.31e-7` | `0.0` | `2.95e-4` (`1,600x`) |
| `RK4 fp16` (`dt=0.005`) | `680 ms` | `8.86e-4` | `0.0` | **`-5.85e-8`** | `5.85e-8` | `1.58e-3` |
| `RK4 bf16` (`dt=0.005`) | `671 ms` | `6.38e-3` | `0.0` | **`-7.74e-4`** | `8.66e-4` | `2.63e-2` (`142,368x`) |
| `Euler fp64` (`dt=0.005`) | `121 ms` | `2.22e-16` | `0.0` | **`-5.64e-5`** | `5.64e-5` | `3.39e-2` |
| `Euler fp64` (`dt=0.020`) | `30 ms` | **`4.44e-16` (passes)** | `0.0` | **`-2,620.6`** | **`2,664.1`** | **`3,706.2`** |
| `Kraus CPTP fp32` (`dt=0.005`) | **`162 ms` (`4.7x` faster)** | `3.37e-8` | `1.49e-6` | **`+1.33e-7`** | **`0.0`** | `2.24e-3` |
| `Kraus CPTP bf16` (`dt=0.005`) | `135 ms` | `2.32e-3` | **`4.97e-2`** | **`-6.61e-3`** | `1.65e-2` | `2.87e-1` |

Two mechanisms stand out:

1. **Trace checks alone miss catastrophic non-positivity:** Forward Euler at `dt = 0.020` preserves `Tr(rho) = 1` to `4.44e-16` while eigenvalues blow up to `-2,620.6` (`Frobenius error = 3,706.2`).
2. **Algebraic CPTP structure fails under `bf16` rounding:** In `fp32`, the Kraus operator-sum form `M rho M^H + dt sum L_k rho L_k^H` runs `4.7x` faster than `RK4 fp32` (`162 ms` vs `764 ms`) with zero negative eigenvalues. In `bf16`, non-symmetric rounded matmuls break both Hermiticity (`0.050`) and positivity (`lambda_min = -6.61e-3`).

A smaller deterministic 4-qubit CPU suite (`scripts/run_audit.py`) reproduces the same Euler trace-vs-positivity trap (`trace_err = 0.0`, `min_eig = -1.14`) and `bf16` Kraus breakdown (`min_eig = -2.40e-2`) in ~1 second without a GPU.

## 2. Neutral-Atom Erasure-Aware QEC Decoding (`200,000` Shots, `Blackwell sm_120`)

Comparing erasure-blind majority decoding against erasure-aware MAP decoding when `p_erasure = 0.18` and unheralded `p_pauli = 0.008`:

| Distance `d` | Erasure-Blind `P_L` | Erasure-Aware `P_L` | Suppression Factor |
| :---: | ---: | ---: | ---: |
| `3` | `2.71e-2` | `7.56e-3` | `3.59x` |
| `5` | `8.07e-3` | `6.95e-4` | `11.60x` |
| `7` | `2.68e-3` | `6.00e-5` | `44.58x` |
| `9` | `7.90e-4` | `7.50e-6` | **`105.33x`** |
| `11` | `2.60e-4` (`52/200k`) | **`0.0` (`0/200k`)** | **`> 52x` (zero observed errors)** |

## 3. Z-Biased Cat-Qubit Noise Crossover (`eta = 100`, `p_total = 0.04`, `50,000` Shots)

At fixed qubit budget `N = d_sq^2`, a 1D Z-biased repetition code lowers logical error relative to an isotropic patch at `N = 9` (`3.88e-3` vs `5.30e-3`, `1.37x` lower), but crosses over by `N = 25` (`9.66e-3` vs `6.00e-4`) as uncorrected `X` errors accumulate linearly with `N`, illustrating why scaling cat qubits past small repetition lengths requires either much higher noise bias `eta` or an asymmetric 2D code (`d_x >= 3`).

## Running Locally

```bash
pip install -e ".[dev]"
python scripts/run_audit.py
ruff check .
mypy --strict src
pytest -v
```

## Scope and Limits

The erasure and biased-noise benchmarks model independent i.i.d. data-qubit faults with perfect syndrome extraction rather than full circuit-level Stim/PyMatching detector graphs; the Lindblad study uses dense `2^n x 2^n` density matrices (`n = 4` CPU, `n = 6` GPU) rather than tensor-network MPO approximations.
