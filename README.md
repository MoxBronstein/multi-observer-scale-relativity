# Multi-Observer Scale Relativity
### 多观察者尺度相对性：守恒律共识、有限资源维格纳的朋友与局域友好性相变

**Author:** Mox Bronstein

[![DOI](https://zenodo.org/badge/github/1511328678.svg)](https://doi.org/10.5281/zenodo.25628930)
[![Paper 1 Sister DOI](https://img.shields.io/badge/Paper%201%20DOI-10.5281%2Fzenodo.25604910-1b4f72.svg)](https://doi.org/10.5281/zenodo.25604910)
[![Preprint EN](https://img.shields.io/badge/Preprint-English%20PDF-1b4f72.svg)](papers/multi_observer/manuscript_en.pdf)
[![Preprint ZH](https://img.shields.io/badge/Preprint-中文版%20PDF-a93226.svg)](papers/multi_observer/manuscript_zh.pdf)
[![Reproducibility](https://img.shields.io/badge/Audit-REPRODUCIBILITY.md-1e8449.svg)](REPRODUCIBILITY.md)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-b7950b.svg)](LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper%20License-CC%20BY%204.0-5b2c6f.svg)](papers/LICENSE-CC-BY-4.0.txt)
[![Python](https://img.shields.io/badge/Python-3.10%2B-4d5656.svg)](requirements.txt)

---

## 30-Second Overview

This standalone sister repository accompanies **Paper 2** of the finite-observer scale-relativity program, extending the single-observer framework of **Paper 1** (*Scale Relativity of Finite Quantum Observers*, Zenodo concept DOI [`10.5281/zenodo.25604910`](https://doi.org/10.5281/zenodo.25604910)) to multi-observer consensus, closed and open Wigner's friend laboratories, and loophole-free Extended Wigner's Friend Scenarios (EWFS). Every theorem is derived within standard linear quantum mechanics and local CPTP dynamics—with **no absolute length, mass, or collapse-rate constants** and **exact local no-signaling** ($D_{\mathrm{FTL}} \equiv 0$)—and verified across **35/35 pre-registered machine Kill Criteria**.

### Preprints (Ready to Read)
- **English Preprint (LaTeX / PDF, 54 verified refs)**: [`papers/multi_observer/manuscript_en.pdf`](papers/multi_observer/manuscript_en.pdf) ([source `.tex`](papers/multi_observer/manuscript_en.tex))
- **中文学术预印本 (XeLaTeX / `ctexart`, 54 篇核验文献)**: [`papers/multi_observer/manuscript_zh.pdf`](papers/multi_observer/manuscript_zh.pdf) ([source `.tex`](papers/multi_observer/manuscript_zh.tex))
- **Full Audit & Traceability Matrix**: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)
- **Trilogy Single-Source-of-Truth Ledgers**: [`NOTATION.md`](https://github.com/MoxBronstein/quantum-observer-scale-relativity/blob/main/docs/NOTATION.md) (unified symbols, measurement conventions & qubit budget) | [`THEOREM_LEDGER.md`](https://github.com/MoxBronstein/quantum-observer-scale-relativity/blob/main/docs/THEOREM_LEDGER.md) (Tier A/B/C formal results across Papers 1–3)

---

## Key Results at a Glance

| Physical Setting | Core Theoretical Result | Key Quantitative Verification | Figure |
| :--- | :--- | :--- | :---: |
| **Conservation-Law Consensus** | Independent QRFs obey a state-independent weakest-observer bottleneck $\eta_{\mathrm{eff}} = (\eta_1^{-2}+\eta_2^{-2})^{-1/2}$, whereas a shared QRF gives zero non-kernel disagreement down to $\eta_{\mathrm{QRF}}=1$ (**Theorem 1**). | Finite-$J$ identity err $4.15\times 10^{-16}$; Gaussian err $3.86\times 10^{-3}$; shared QRF $=0.0$; $|\Delta\langle H_0\rangle|=5.72\times 10^{-17}$; Form II slopes $-2.17 / -2.03$. | [`Fig. 1`](papers/multi_observer/figures/fig1_consensus.png) |
| **Closed Autonomous-Clock Wigner's Friend** | Strict-$Z_2$ branch-swap protection (**Lemma 1**), exact upward unlocking transmission $T_{\mathrm{unlatch}}(\Pi_{\mathrm{unlatch}})$, linear bandwidth threshold $\Omega_{C,W}>2\kappa_1 N_{R_1}^2$, and three-regime phase diagram (**Theorem 2**). | Step err $1.22\times 10^{-15}$; coexistence peak $I_3^{(F)}=+0.915$, $V_W^{(\mathrm{loc})}=0.855$; $N_R=2\text{--}7$ Haar slopes $\alpha_{4..7}=0.550$; $|\Delta E_W|\le 8.33\times 10^{-12}$. | [`Fig. 2`](papers/multi_observer/figures/fig2_clock_wigner.png) |
| **Thermodynamic Zeno–Wigner Complementarity** | Exact doublet identity $\Gamma_+\Gamma_-\equiv\Delta E_{\mathrm{tun}}^2$ (yielding $\Gamma_W\Gamma_{\mathrm{Zeno}}^{(F)}=\Delta E_{\mathrm{tun}}^2[1+\mathcal{O}(\Delta E_{\mathrm{tun}}^2/\Gamma_W^2)]$ in the overdamped regime), exact full-time visibility & Zeno tail, parity-even Arrhenius decoupling (**Theorem 3**), and Zeno exceptional-point peak (**Corollary 1**). | Polar err $1.35\times 10^{-16}$; doublet comp. err $0.45\%$; 16D coll/loc $=3.997$; $N_R=4\to 5$ tail drop $171.9\times$; parity-even $V_W=0.989$ with $\Sigma_F=+0.157\text{ nat}$. | [`Fig. 3`](papers/multi_observer/figures/fig3_thermo_wigner.png) |
| **Conservation-Law QRF Local Friendliness** | Exact bi-lab channel factorization (**Lemma 2**) and exact 2/3-setting LF QRF thresholds ($1.1425, 0.7532, 1.3048, 0.9003$), binomial $N_F=2$ split, and Form II crossing (**Theorem 4**). | 64D factorization err $4.44\times 10^{-16}$; $N_S=2$ threshold err $\le 0.123\%$; $N_F=2$: $S_{\mathrm{LF}}^{(2)}=2.061>2$, $S_{\mathrm{LF}}^{(3)}=3.841<4$; Form II $N_F=64$: $2.806 / 5.156$. | [`Fig. 4`](papers/multi_observer/figures/fig4_qrf_lf.png) |
| **Closed Autonomous-Clock EWFS** | Four-regime phase diagram proving LF violation is a proper subset (core sub-island) inside coexistence, strict-$Z_2$ Bell-vs-LF separation, and reverse-filtered post-selected bound (**Theorem 5**). | Core IIa: $S_2=2.366, S_3=4.312$; Ring IIb: $I_3=+0.969, V=0.540$ yet $S_2=1.660<2$; Strict-$Z_2$ ($\kappa_1=0$): $S_{\mathrm{Bell}}^{(23)}=2.656>2$ vs $S_{\mathrm{LF}}^{(2)}=0.660<1$. | [`Fig. 5`](papers/multi_observer/figures/fig5_clock_lf.png) |
| **Local Thermodynamic EWFS** | LF survival $t_{\mathrm{LF}}^{(2)}\approx 0.383\,\Gamma_W^{-1}$, exponential collapse of $t_{\mathrm{LF}}/\tau_F$ at twice the tunneling rate, parity-even LF–$\Sigma_F$ coexistence, exact local no-signaling (**Theorem 6**), and geometric-mean law $t_{\mathrm{LF}}^{(X)}\approx 1.3259\sqrt{t_{\mathrm{LF}}^{(Z,X)}\tau_F^{(Z,X)}}$ (**Corollary 2**). | Doublet $t_{\mathrm{LF}}$ err $0.080\%$; 16D loc/coll $=3.994$; $N_R=4\to 5$ drop $3.22\times 10^4\times$; geom. mean err $0.182\%$ ($50.6\times$ extension); $\max D_{\mathrm{FTL}}=2.04\times 10^{-16}$. | [`Fig. 6`](papers/multi_observer/figures/fig6_thermo_lf.png) |

### Preview Figures

<p align="center">
  <img src="papers/multi_observer/figures/fig2_clock_wigner.png" width="88%" alt="Figure 2: Closed autonomous-clock Wigner's friend unlocking barrier and three-regime phase diagram" />
</p>
<p align="center">
  <img src="papers/multi_observer/figures/fig5_clock_lf.png" width="88%" alt="Figure 5: Closed autonomous-clock EWFS four-regime phase diagram and strict-Z2 Bell vs LF separation" />
</p>
<p align="center">
  <img src="papers/multi_observer/figures/fig6_thermo_lf.png" width="88%" alt="Figure 6: Local thermodynamic EWFS survival collapse and three-timescale geometric-mean law" />
</p>

---

## Quickstart & One-Click Reproduction

Install minimal dependencies (`numpy`, `scipy`, `matplotlib`):
```bash
pip install -r requirements.txt
```

**Tier 1 — Fast read-only verification (0.02 s)** — checks all 6 verified JSON datasets (35/35 Kill Criteria `ALL_PASS == True`), 17 numerical cross-checks against `REPRODUCIBILITY.md` and `manuscript_en.tex`, all 4 preserved failure audit trails (`*_failed.json`), all 12 figure files (PDF + PNG), and both compiled PDFs (plus 0 `VERIFY-BEFORE-TAG` markers):
```bash
python reproduce.py --verify-only
```

**Tier 2 — Live symbolic & small-size self-check (0.20 s, no writes to locked JSONs)** — runs live checks covering `lem:bilab` (SymPy three-step proof & closed forms), `thm:consensus` ($N_F=1$ non-kernel zero disagreement vs. `0.0625` tail), `thm:qrf_lf` (Gaussian thresholds vs. $N_S=1$ discrete crossings & $N_F=2$ split), and `thm:thermo_wigner` ($N_R=4$ doublet matrix elements):
```bash
python reproduce.py --fast
```

**Tier 3 — Full end-to-end regeneration (~2 min)** — re-runs all six simulation scripts (`20A -> 20B -> 20C -> 21A -> 21B -> 21C`) and `plot_paper2_figures.py` from scratch, then executes the verification suite:
```bash
python reproduce.py --full
```

---

## Repository Structure

```text
multi-observer-scale-relativity/
├── README.md                                        # Repository overview (this file)
├── REPRODUCIBILITY.md                               # Theorem <-> Script <-> JSON <-> Figure traceability & failure audit log
├── reproduce.py                                     # One-click --verify-only / --full reproduction driver
├── requirements.txt                                 # Minimal Python dependencies (numpy, scipy, matplotlib)
├── CITATION.cff                                     # CFF 1.2.0 citation metadata (linking Paper 1 DOI)
├── LICENSE                                          # MIT License (code)
├── LICENSE-SCOPE.md                                 # Dual-license scope split
├── .gitignore                                       # Excludes LaTeX/Python temporary artifacts
│
├── papers/
│   ├── LICENSE-CC-BY-4.0.txt                        # CC BY 4.0 License (preprints & figures)
│   └── multi_observer/
│       ├── manuscript_en.tex / .pdf                 # English preprint (pdflatex, 54 refs)
│       ├── manuscript_zh.tex / .pdf                 # Chinese preprint (xelatex / ctexart, 54 refs)
│       └── figures/                                 # Six PRA/PRX-style vector PDFs + 300-dpi PNGs (fig1..fig6)
│
├── sim_stage20a_two_observer_consensus.py           # Simulation script: Theorem 1
├── sim_stage20b_wigner_clock_reversal.py            # Simulation script: Lemma 1, Theorem 2
├── sim_stage20c_wigner_thermo_complementarity.py    # Simulation script: Theorem 3, Corollary 1
├── sim_stage21a_qrf_lf_transition.py                # Simulation script: Lemma 2, Theorem 4
├── sim_stage21b_clock_ewfs_lf.py                    # Simulation script: Theorem 5
├── sim_stage21c_thermo_ewfs_lf.py                   # Simulation script: Theorem 6, Corollary 2
├── plot_paper2_figures.py                           # Generates papers/multi_observer/figures/fig1..6.{pdf,png}
│
├── results_stage20/                                 # Verified Stage 20 JSONs + 3 preserved *_failed.json audit logs
└── results_stage21/                                 # Verified Stage 21 JSONs + 1 preserved *_v1_failed.json audit log
```

---

## Scientific Integrity & Open Failure Logging

All six modules enforce pre-registered machine-checked **Kill Criteria** (35 boolean assertions in total) that halt execution immediately upon any breach. Four intermediate failure records encountered during development (`stage20b_v1_failed`, `stage20b_v2_failed`, `stage20c_v1_failed`, and `stage21c_v1_failed`) are preserved untouched inside `results_stage20/` and `results_stage21/` and documented in full in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Notably, two of those halts directly uncovered new physical results integrated into the paper: **Corollary 1** (the Zeno exceptional-point peak) and **Corollary 2** (the three-timescale geometric-mean law).

## Human–AI Collaboration Note / 人机协作声明

This repository documents an open human–AI collaborative study in quantum foundations. Mox Bronstein formulated the physical questions, established the five physical consistency requirements, locked the non-relaxable Kill Criteria, audited every failure halt, and directed the theoretical and numerical verification workflow, collaborating with AI assistants on analytical derivations, high-precision numerical implementations, and bilingual LaTeX typesetting. All reproduction scripts, raw verified datasets, and all four historical failure records are released untouched for independent inspection.

本项目是一次公开的人机协作量子基础研究探索。Mox Bronstein 提出了核心物理问题，制定了五项物理自洽要求与不可事后放宽的停机判据（Kill Criteria），主持了全部失败停机的物理诊断与审校放行，并借助 AI 协作完成了部分解析推导、数值仿真实现与中英双语排版。全部一键复现脚本、验通原始数据与 4 份历史失败停机档案均原样公开，欢迎独立复核。

---

## License, Citation & Sister Project

All simulation, plotting, and reproduction code is licensed under the [MIT License](LICENSE) (Copyright © 2026 Mox Bronstein). All preprints and figures under `papers/` are licensed under [CC BY 4.0](papers/LICENSE-CC-BY-4.0.txt) (see [`LICENSE-SCOPE.md`](LICENSE-SCOPE.md)).

To cite Paper 2 as a whole (always resolving to the latest release), use the Zenodo concept DOI [`10.5281/zenodo.25628930`](https://doi.org/10.5281/zenodo.25628930); to cite the immutable `v1.0.0` archival snapshot, use [`10.5281/zenodo.25628931`](https://doi.org/10.5281/zenodo.25628931) (see [`CITATION.cff`](CITATION.cff) and Zenodo's **Versions** panel).

- **Paper 1 (Single-Observer Framework)**: *Scale Relativity of Finite Quantum Observers: Conservation-Law Amplification, Autonomous Clock Backaction, and Local Thermodynamic Causality*, Zenodo concept DOI [`10.5281/zenodo.25604910`](https://doi.org/10.5281/zenodo.25604910).
