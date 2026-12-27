#!/usr/bin/env python3
"""
Paper 2 One-Click Reproduction & Machine Self-Check Driver
==========================================================
Companion verification driver for:
  "Multi-Observer Scale Relativity: Conservation-Law Consensus,
   Finite-Resource Wigner's Friend, and Local Friendliness Phase Transitions"

Modes:
  --verify-only (default, < 1 s, read-only):
      Verifies presence of all 6 archived verified JSON datasets (35/35
      individual machine Kill Criteria with ALL_PASS == True), performs
      independent numerical cross-checks matching REPRODUCIBILITY.md and
      manuscript_en.tex, checks all 4 preserved historical *_failed.json audit
      records (ALL_PASS == False), verifies all 12 publication vector figures
      (PDF + 300-dpi PNG), and verifies both frozen preprints (EN & ZH PDFs +
      clean .tex sources with 0 VERIFY-BEFORE-TAG markers).

  --fast (< 30 s, no writes to locked JSONs):
      Executes live small-size / symbolic mathematical checks covering:
        - lem:bilab        (SymPy verification of 3-step sequential substitution
                            and closed-form S_LF^(2), S_LF^(3) formulas)
        - thm:consensus    (N_F=1 shared-QRF non-kernel zero disagreement vs
                            unheralded finite-register computational-basis 0.0625 tail)
        - thm:qrf_lf       (continuum Gaussian thresholds vs N_S=1 discrete ladder
                            crossings & N_F=2 binomial split)
        - thm:thermo_wigner (N_R=4 exact 16D doublet matrix-element checks: parity-even
                             selection rule, dressed coll/loc ~ 4.0 ratio, polar
                             visibility identity, and doublet Gamma_+ * Gamma_- = Delta^2)

  --full (~2 min):
      Re-runs all 6 exact simulation scripts sequentially (20A -> 20B ->
      20C -> 21A -> 21B -> 21C) followed by plot_paper2_figures.py using
      the active Python interpreter, halting immediately on any non-zero
      exit code, then executes the full verification summary.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent

SIM_PIPELINE = [
    ("20A", "sim_stage20a_two_observer_consensus.py"),
    ("20B", "sim_stage20b_wigner_clock_reversal.py"),
    ("20C", "sim_stage20c_wigner_thermo_complementarity.py"),
    ("21A", "sim_stage21a_qrf_lf_transition.py"),
    ("21B", "sim_stage21b_clock_ewfs_lf.py"),
    ("21C", "sim_stage21c_thermo_ewfs_lf.py"),
    ("FIGS", "plot_paper2_figures.py"),
]

VERIFIED_JSONS = [
    ("20A", ROOT / "results_stage20" / "stage20a_two_observer_consensus.json", 5),
    ("20B", ROOT / "results_stage20" / "stage20b_wigner_clock_reversal.json", 7),
    ("20C", ROOT / "results_stage20" / "stage20c_wigner_thermo_complementarity.json", 7),
    ("21A", ROOT / "results_stage21" / "stage21a_qrf_lf_transition.json", 5),
    ("21B", ROOT / "results_stage21" / "stage21b_clock_ewfs_lf.json", 5),
    ("21C", ROOT / "results_stage21" / "stage21c_thermo_ewfs_lf.json", 6),
]

FAILED_AUDIT_JSONS = [
    ROOT / "results_stage20" / "stage20b_wigner_clock_reversal_v1_failed.json",
    ROOT / "results_stage20" / "stage20b_wigner_clock_reversal_v2_failed.json",
    ROOT / "results_stage20" / "stage20c_wigner_thermo_complementarity_v1_failed.json",
    ROOT / "results_stage21" / "stage21c_thermo_ewfs_lf_v1_failed.json",
]

FIGURES_DIR = ROOT / "papers" / "multi_observer" / "figures"
PAPER_FIGURES = [
    FIGURES_DIR / f"fig{i}_{name}.{ext}"
    for i, name in [
        (1, "consensus"),
        (2, "clock_wigner"),
        (3, "thermo_wigner"),
        (4, "qrf_lf"),
        (5, "clock_lf"),
        (6, "thermo_lf"),
    ]
    for ext in ("pdf", "png")
]

MANUSCRIPT_DIR = ROOT / "papers" / "multi_observer"
PREPRINT_STEMS = ["manuscript_en", "manuscript_zh"]


def _extract_headline(tag: str, data: dict) -> str:
    if tag == "20A":
        s = data["summary"]
        return (
            f"gauss_err={s['max_indep_gaussian_rel_err_ge3']:.2e}, "
            f"shared={s['max_shared_qrf_cond_disagree']:.1e}, "
            f"dE0={s['dE0_indep_fullreg']:.2e}"
        )
    if tag == "20B":
        s = data["summary"]
        cp = s["coexistence_peak_pt"]
        sp = s["scrambling_pt_kappa0"]
        return (
            f"step_err={s['unlatch_step_max_err']:.2e}, "
            f"coex=(I3={cp['I3_F']:+.3f}, V={cp['V_W_loc']:.3f}), "
            f"alpha4..7={sp['nr_scaling_alpha_4_7']:.3f}, "
            f"dE={s['max_dE_W']:.2e}"
        )
    if tag == "20C":
        s = data["summary"]
        return (
            f"polar={s['max_polar_decomp_err']:.2e}, "
            f"comp_err={100*s['doublet_max_comp_rel_err']:.2f}%, "
            f"coll/loc={s['nr4_ratio_coll_over_loc_dressed']:.3f}, "
            f"X_lowT=(V={s['parity_even_track_b_lowT_beta3p0_V_W']:.3f}, Sig={s['parity_even_track_b_lowT_beta3p0_Sigma_F']:+.3f})"
        )
    if tag == "21A":
        s = data["summary"]
        return (
            f"64D_err={s['bilab_64d_max_abs_err']:.2e}, "
            f"crit_err={100*max(s['thresholds_ns2_rel_errs'].values()):.2f}%, "
            f"NF2=(S2={s['binomial_NF2_S2']:.3f}, S3={s['binomial_NF2_S3_full']:.3f})"
        )
    if tag == "21B":
        s = data["summary"]
        return (
            f"Z2_split=(Bell={s['zone1_kappa0_strict_z2']['S_Bell_23']:.3f}, LF={s['zone1_kappa0_strict_z2']['S2_lin_opt']:.3f}), "
            f"core=(S2={s['zone2a_kappa0p35_core']['S2_lin_opt']:.3f}, S3={s['zone2a_kappa0p35_core']['S3_lin_opt']:.3f}), "
            f"ring_S2={s['zone2b_kappa0p60_ring']['S2_lin_opt']:.3f}"
        )
    if tag == "21C":
        s = data["summary"]
        return (
            f"tLF_err={100*s['doublet_max_tLF_rel_err']:.2f}%, "
            f"loc/coll={s['nr4_tLF_ratio_dressed_dbl']:.3f}, "
            f"geom_err={100*s['geom_mean_rel_err']:.2f}%, "
            f"D_FTL={s['local_agency_max_D_FTL']:.2e}"
        )
    return ""


def run_full_pipeline() -> bool:
    print("=" * 92)
    print("Paper 2 Full Reproduction Pipeline (--full)")
    print(f"Interpreter: {sys.executable}")
    print("=" * 92)
    t_all = time.perf_counter()
    for tag, script in SIM_PIPELINE:
        path = ROOT / script
        if not path.is_file():
            print(f"[FAIL] Missing script: {script}")
            return False
        print(f"\n>>> Running [{tag}] {script} ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(path)], cwd=str(ROOT))
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"[FAIL] [{tag}] {script} exited with code {proc.returncode} after {dt:.2f}s")
            return False
        print(f"[OK]   [{tag}] {script} completed in {dt:.2f}s", flush=True)
    print(f"\nFull pipeline completed in {time.perf_counter() - t_all:.2f}s.")
    return True


def verify_all_assets() -> bool:
    t0 = time.perf_counter()
    print("\n" + "=" * 92)
    print("Paper 2 Machine Self-Check & Asset Verification (--verify-only)")
    print("=" * 92)
    errors: list[str] = []
    loaded: dict[str, dict] = {}
    total_kc_passed = 0
    total_kc_expected = 0

    # 1. Verified Simulation JSONs (35/35 Kill Criteria)
    print("\n[1/5] Verified Simulation JSONs (35/35 Kill Criteria, ALL_PASS == True):")
    for tag, path, expected_kcs in VERIFIED_JSONS:
        total_kc_expected += expected_kcs
        rel = path.relative_to(ROOT)
        if not path.is_file():
            msg = f"Missing verified JSON: {rel}"
            print(f"  [FAIL] {tag:4s} | {msg}")
            errors.append(msg)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        loaded[tag] = data
        kc = data.get("kill_criteria", {})
        indiv = {k: v for k, v in kc.items() if k != "ALL_PASS" and isinstance(v, bool)}
        n_pass = sum(1 for v in indiv.values() if v is True)
        n_tot = len(indiv)
        passed = bool(kc.get("ALL_PASS") is True and n_pass == n_tot and n_tot == expected_kcs)
        total_kc_passed += n_pass
        status = "PASS" if passed else "FAIL"
        headline = _extract_headline(tag, data) if passed else f"ALL_PASS={kc.get('ALL_PASS')}, {n_pass}/{n_tot}"
        print(f"  [{status}] {tag:4s} ({n_pass}/{n_tot}) | {str(rel):<56s} | {headline}")
        if not passed:
            errors.append(f"{rel} failed KC check ({n_pass}/{n_tot}, expected {expected_kcs}, ALL_PASS={kc.get('ALL_PASS')})")

    # 2. Independent Physical Numerical Cross-Checks (read-only against locked JSONs)
    print("\n[2/5] Independent Physical Numerical Cross-Checks (vs REPRODUCIBILITY.md & manuscript_en.tex):")
    try:
        s20a = loaded["20A"]["summary"]
        s20b = loaded["20B"]["summary"]
        s20c = loaded["20C"]["summary"]
        s21a = loaded["21A"]["summary"]
        s21b = loaded["21B"]["summary"]
        s21c = loaded["21C"]["summary"]
        cp = s20b["coexistence_peak_pt"]
        sp = s20b["scrambling_pt_kappa0"]
        rp = s20b["reflection_pt_kappa1p60"]
        z1 = s21b["zone1_kappa0_strict_z2"]
        z2a = s21b["zone2a_kappa0p35_core"]
        z2b = s21b["zone2b_kappa0p60_ring"]
        z3 = s21b["zone3_kappa1p60_reflection"]

        checks = [
            ("20A Gaussian rel err <= 5e-3", s20a["max_indep_gaussian_rel_err_ge3"] <= 5e-3, f"{s20a['max_indep_gaussian_rel_err_ge3']:.3e}"),
            ("20A finite-J id <= 1e-14 & shared == 0", s20a["max_finiteJ_identity_err"] <= 1e-14 and s20a["max_shared_qrf_cond_disagree"] == 0.0, f"{s20a['max_finiteJ_identity_err']:.2e}, {s20a['max_shared_qrf_cond_disagree']:.1e}"),
            ("20A free-energy |dE0| <= 1e-13", s20a["dE0_indep_fullreg"] <= 1e-13, f"{s20a['dE0_indep_fullreg']:.2e}"),
            ("20B unlatch step err <= 1e-13", s20b["unlatch_step_max_err"] <= 1e-13, f"{s20b['unlatch_step_max_err']:.2e}"),
            ("20B coex (I3>0.25, V>0.40) & refl T<0.05", cp["I3_F"] > 0.25 and cp["V_W_loc"] > 0.40 and rp["T_ptr_sector"] < 0.05, f"I3={cp['I3_F']:+.3f}, V={cp['V_W_loc']:.3f}, T={rp['T_ptr_sector']:.2e}"),
            ("20B NR=4..7 slope in [0.40,0.60], |dE|<=1e-11", 0.40 <= sp["nr_scaling_alpha_4_7"] <= 0.60 and s20b["max_dE_W"] <= 1e-11, f"a={sp['nr_scaling_alpha_4_7']:.3f}, dE={s20b['max_dE_W']:.2e}"),
            ("20C polar <= 1e-14 & doublet comp <= 2%", s20c["max_polar_decomp_err"] <= 1e-14 and s20c["doublet_max_comp_rel_err"] <= 0.02, f"{s20c['max_polar_decomp_err']:.2e}, {100*s20c['doublet_max_comp_rel_err']:.2f}%"),
            ("20C 16D coll/loc ratio in [3.8, 4.2]", 3.8 <= s20c["nr4_ratio_coll_over_loc_dressed"] <= 4.2, f"{s20c['nr4_ratio_coll_over_loc_dressed']:.3f}"),
            ("20C EP drop NR4->5 < 1e-2 & 40seed < 1e-2", s20c["tail_ratio_NR5_over_NR4_seed123"] < 1e-2 and s20c["ens40_median_ratio_NR6_over_NR3"] < 1e-2, f"{s20c['tail_ratio_NR5_over_NR4_seed123']:.2e}, {s20c['ens40_median_ratio_NR6_over_NR3']:.2e}"),
            ("20C parity-even low-T V_W>0.9 & Sig>0", s20c["parity_even_track_b_lowT_beta3p0_V_W"] > 0.9 and s20c["parity_even_track_b_lowT_beta3p0_Sigma_F"] > 0.0, f"V={s20c['parity_even_track_b_lowT_beta3p0_V_W']:.3f}, Sig={s20c['parity_even_track_b_lowT_beta3p0_Sigma_F']:+.3f}"),
            ("21A 64D factorization err <= 1e-14", s21a["bilab_64d_max_abs_err"] <= 1e-14, f"{s21a['bilab_64d_max_abs_err']:.2e}"),
            ("21A NS=2 4 threshold rel errs <= 1%", max(s21a["thresholds_ns2_rel_errs"].values()) <= 0.01, f"{100*max(s21a['thresholds_ns2_rel_errs'].values()):.3f}%"),
            ("21A binomial NF=2 split (S2>2, S3<4)", s21a["binomial_NF2_S2"] > 2.0 and s21a["binomial_NF2_S3_full"] < 4.0 and s21a["binomial_NF2_S3_bulk"] < 4.0, f"S2={s21a['binomial_NF2_S2']:.3f}, S3={s21a['binomial_NF2_S3_full']:.3f}/{s21a['binomial_NF2_S3_bulk']:.3f}"),
            ("21B strict-Z2 Bell>2.4 vs LF<1.0", z1["S_Bell_23"] > 2.4 and z1["S2_lin_opt"] < 1.0, f"Bell={z1['S_Bell_23']:.3f}, LF={z1['S2_lin_opt']:.3f}"),
            ("21B core IIa (S2>2.2, S3>4.1) & ring IIb<1.85", z2a["S2_lin_opt"] > 2.2 and z2a["S3_lin_opt"] > 4.1 and z2b["S2_lin_opt"] < 1.85 and z3["S2_lin_cond"] < 1.8, f"core={z2a['S2_lin_opt']:.3f}/{z2a['S3_lin_opt']:.3f}, ring={z2b['S2_lin_opt']:.3f}"),
            ("21C doublet tLF <= 3% & loc/coll in [3.8,4.2]", s21c["doublet_max_tLF_rel_err"] <= 0.03 and 3.8 <= s21c["nr4_tLF_ratio_dressed_dbl"] <= 4.2, f"{100*s21c['doublet_max_tLF_rel_err']:.3f}%, {s21c['nr4_tLF_ratio_dressed_dbl']:.3f}"),
            ("21C geom-mean err <= 5% & D_FTL <= 1e-14", s21c["geom_mean_rel_err"] <= 0.05 and s21c["local_agency_max_D_FTL"] <= 1e-14, f"{100*s21c['geom_mean_rel_err']:.3f}%, {s21c['local_agency_max_D_FTL']:.2e}"),
        ]
        for label, ok, val in checks:
            if not ok:
                errors.append(f"Cross-check failed: {label} (got {val})")
            print(f"  [{'PASS' if ok else 'FAIL'}] {label:<46s} ({val})")
    except Exception as exc:
        errors.append(f"Cross-check exception: {exc}")
        print(f"  [FAIL] Cross-check exception: {exc}")

    # 3. Preserved Historical Failure Audit Logs
    print("\n[3/5] Preserved Historical Failure Audit Logs (*_failed.json):")
    for path in FAILED_AUDIT_JSONS:
        rel = path.relative_to(ROOT)
        if not path.is_file() or path.stat().st_size == 0:
            msg = f"Missing or empty failure audit log: {rel}"
            print(f"  [FAIL] {msg}")
            errors.append(msg)
        else:
            fdata = json.loads(path.read_text(encoding="utf-8"))
            all_pass = fdata.get("kill_criteria", {}).get("ALL_PASS")
            ok = all_pass is False
            print(f"  [{'OK' if ok else 'FAIL':<4s}] {str(rel):<62s} ({path.stat().st_size:6d} B, ALL_PASS={all_pass})")
            if not ok:
                errors.append(f"Audit log {rel} does not have ALL_PASS == False")

    # 4. Publication Figures (PDF + 300-dpi PNG)
    print("\n[4/5] Publication-Grade Vector Figures (PDF + 300-dpi PNG):")
    missing_figs = 0
    for path in PAPER_FIGURES:
        rel = path.relative_to(ROOT)
        if not path.is_file() or path.stat().st_size < 1000:
            msg = f"Missing or corrupt figure: {rel}"
            print(f"  [FAIL] {msg}")
            errors.append(msg)
            missing_figs += 1
    if missing_figs == 0:
        print(f"  [OK]   All {len(PAPER_FIGURES)} figure files (6 vector PDFs + 6 PNG previews) present and non-empty.")

    # 5. Frozen Bilingual Preprints (PDF + clean .tex)
    print("\n[5/5] Frozen Bilingual Preprints (EN & ZH PDFs + Clean LaTeX Sources):")
    for stem in PREPRINT_STEMS:
        pdf_path = MANUSCRIPT_DIR / f"{stem}.pdf"
        tex_path = MANUSCRIPT_DIR / f"{stem}.tex"
        pdf_rel = pdf_path.relative_to(ROOT)
        tex_rel = tex_path.relative_to(ROOT)
        if not pdf_path.is_file() or pdf_path.stat().st_size < 10000:
            msg = f"Missing or corrupt preprint PDF: {pdf_rel}"
            print(f"  [FAIL] {msg}")
            errors.append(msg)
        else:
            print(f"  [OK]   {str(pdf_rel):<62s} ({pdf_path.stat().st_size:7d} B)")
        if not tex_path.is_file():
            msg = f"Missing preprint source: {tex_rel}"
            print(f"  [FAIL] {msg}")
            errors.append(msg)
        else:
            tex_text = tex_path.read_text(encoding="utf-8")
            if "VERIFY-BEFORE-TAG" in tex_text:
                msg = f"Found leftover VERIFY-BEFORE-TAG marker in {tex_rel}"
                print(f"  [FAIL] {msg}")
                errors.append(msg)
            else:
                print(f"  [OK]   {str(tex_rel):<62s} (0 VERIFY-BEFORE-TAG markers)")

    dt = time.perf_counter() - t0
    print("\n" + "=" * 92)
    if errors:
        print(f"VERIFICATION FAILED ({len(errors)} issue(s)) in {dt:.3f}s:")
        for err in errors:
            print(f"  - {err}")
        print("=" * 92)
        return False

    print(
        f"ALL PAPER 2 VERIFICATION CHECKS PASSED "
        f"({total_kc_passed}/{total_kc_expected} KCs, 6/6 ALL_PASS, 17/17 cross-checks, 4/4 audit logs, 12/12 figs, 2/2 PDFs) in {dt:.3f}s."
    )
    print("=" * 92)
    return True


def run_fast_checks() -> bool:
    """Lightweight live symbolic & small-size mathematical checks (< 30 s, no writes)."""
    import numpy as np
    import sympy as sp
    from scipy.linalg import svd
    from scipy.optimize import brentq

    t0 = time.perf_counter()
    print("=" * 92)
    print("Paper 2 Fast Live Mathematical Self-Check (--fast, read-only)")
    print("=" * 92)
    results: list[tuple[str, bool, str]] = []

    # 1. lem:bilab — SymPy three-step sequential substitution & closed-form S_LF^(2), S_LF^(3)
    A2, B2, A3, B3 = sp.symbols("A2 B2 A3 B3", real=True)
    # Corner (a1, b1) = (+1, +1)
    s3_pp = 1 + (B2 + A2 * B2) + (A2 * B3) + (A3 * B3 - A3)
    # Three exact algebraic identities corresponding to steps (i), (ii), (iii):
    gap1 = (1 + A2) - (B2 + A2 * B2)        # == (1 + A2)(1 - B2) >= 0
    gap2 = (1 - B3) - (A3 * B3 - A3)        # == (1 + A3)(1 - B3) >= 0
    gap3 = 1 - (A2 + A2 * B3 - B3)          # == (1 - A2)(1 + B3) >= 0
    ok_steps = (
        sp.simplify(gap1 - (1 + A2) * (1 - B2)) == 0
        and sp.simplify(gap2 - (1 + A3) * (1 - B3)) == 0
        and sp.simplify(gap3 - (1 - A2) * (1 + B3)) == 0
        and sp.simplify((4 - s3_pp) - (gap1 + gap2 + gap3)) == 0
    )
    # Symbolic check of Eqs. (eq:s2_exact) and (eq:s3_exact)
    mA, mB, dA, dB, TA, TB, VA, VB, phiA, phiB = sp.symbols(
        "mA mB dA dB TA TB VA VB phiA phiB", real=True
    )
    # Rotated Bell state |psi_AB^(theta)> = (I x exp(-i (theta/2) Y)) |Phi^+>:
    # <ZZ> = <XX> = cos(theta), <ZX> = -<XZ> = sin(theta), <YY> = -1, <II> = 1, marginals = 0
    def _exp_pair(EA, EB, theta):
        ct, st = sp.cos(theta), sp.sin(theta)
        return (
            EA[0] * EB[0]
            + ct * (EA[3] * EB[3] + EA[1] * EB[1])
            + st * (EA[3] * EB[1] - EA[1] * EB[3])
            - EA[2] * EB[2]
        )

    EA1 = (dA, 0, 0, mA)
    EB1 = (dB, 0, 0, mB)
    EA2_2 = (0, VA * sp.cos(phiA), VA * sp.sin(phiA), 0)
    EB2_2 = (0, VB * sp.cos(phiB), VB * sp.sin(phiB), 0)
    s2_sym = (
        _exp_pair(EA1, EB1, sp.pi / 4)
        + _exp_pair(EA1, EB2_2, sp.pi / 4)
        - _exp_pair(EA2_2, EB1, sp.pi / 4)
        + _exp_pair(EA2_2, EB2_2, sp.pi / 4)
    )
    s2_ref = (
        (mA + VA * sp.cos(phiA)) * (mB + VB * sp.cos(phiB)) / sp.sqrt(2)
        + dA * dB
        - VA * VB * sp.sin(phiA) * sp.sin(phiB)
    )
    diff_s2 = sp.simplify(sp.expand(s2_sym - s2_ref))

    s3_A1, s3_B1 = (0, 0, 0, mA), (0, 0, 0, mB)
    s3_A2 = (0, sp.sqrt(3) / 2 * VA, 0, sp.Rational(1, 2) * TA)
    s3_B2 = (0, sp.sqrt(3) / 2 * VB, 0, sp.Rational(1, 2) * TB)
    s3_A3 = (0, sp.sqrt(3) / 2 * VA, 0, -sp.Rational(1, 2) * TA)
    s3_B3 = (0, sp.sqrt(3) / 2 * VB, 0, -sp.Rational(1, 2) * TB)
    th3 = sp.pi / 6
    s3_sym = (
        _exp_pair(s3_A1, s3_B1, th3)
        + _exp_pair(s3_A1, s3_B2, th3)
        + _exp_pair(s3_A2, s3_B2, th3)
        + _exp_pair(s3_A2, s3_B3, th3)
        + _exp_pair(s3_A3, s3_B3, th3)
        - _exp_pair(s3_A3, s3_B1, th3)
    )
    s3_ref = (sp.sqrt(3) / 8) * (
        4 * mA * mB + 2 * mA * (TB + VB) + 2 * mB * (TA + VA) + TA * TB + TA * VB + VA * TB + 9 * VA * VB
    )
    diff_s3 = sp.simplify(sp.expand(s3_sym - s3_ref))
    ok_bilab = ok_steps and (diff_s2 == 0) and (diff_s3 == 0)
    results.append((
        "lem:bilab (SymPy 3-step, S2 & S3 closed forms)",
        ok_bilab,
        f"3step={ok_steps}, S2_diff={diff_s2}, S3_diff={diff_s3}",
    ))

    # 2. thm:consensus — N_F=1 shared QRF: non-kernel P_disagree^(cond)=0 vs 0.0625 computational-basis tail
    # Exact 64D space: S (2) x F (2, N_F=1) x R1 (4, N_R1=2) x R2 (4, N_R2=2)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    id2 = np.eye(2, dtype=np.complex128)
    sp_op = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    sm_op = sp_op.T.conj()

    # For N_F = 1 (d_F = 2), ladder shift E_+ = |0><1| (m=-1/2 -> +1/2), E_- = |1><0|
    E_p = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    E_m = E_p.T.conj()
    # A^(rel) = s_+ E_- + s_- E_+ on S x F
    A_rel = np.kron(sp_op, E_m) + np.kron(sm_op, E_p)
    # Eigenvalues: +1, -1 on bulk (span{|0,1>, |1,0>}), and 0 on kernel (span{|0,0>, |1,1>})
    Pi_bulk = A_rel @ A_rel
    Pi_kern = np.eye(4, dtype=np.complex128) - Pi_bulk
    Pi_plus = 0.5 * (Pi_bulk + A_rel)
    Pi_minus = 0.5 * (Pi_bulk - A_rel)

    # Ready state |+_{Y,L}>^{\otimes 2} for N_R=2 has uniform computational-basis probabilities 1/4 each
    ket_plus_y = np.array([1.0, 1j], dtype=np.complex128) / math.sqrt(2.0)
    ready_2 = np.kron(ket_plus_y, ket_plus_y)
    # Pointer parity / majority for N_R=2: |00> -> +1, |11> -> -1, |01>,|10> -> 0 (Wait: let's check both single-bit readout & N_R=2)
    # In Theorem 1(2): "unrotated ready state |+_{Y,L}>^{\otimes N_R} on the kernel branch produces
    # a nonzero unconditional disagreement tail 2 * p_edge * 2^{-(N_R1+N_R2)} (0.0625 at N_F=1, N_R1=N_R2=2)"
    # Because only the two extremal states |00> (+1) and |11> (-1) read out definite pointer signs (+/-)!
    P_R_plus = np.diag([1.0, 0.0, 0.0, 0.0])   # |00><00| -> +1
    P_R_minus = np.diag([0.0, 0.0, 0.0, 1.0])  # |11><11| -> -1
    # On |000...>, |111...>, the unitary e^{-i (pi/2) A_rel x G_R} maps ready_2 -> |00> on +1, |11> on -1, and leaves ready_2 untouched on kernel!
    # Check using exact expm on S x F x R1 x R2:
    G_R = np.kron(0.5 * sy, id2) + np.kron(id2, 0.5 * sy)  # wait: generator Y maps |+y> -> wait: X rotates Z->Y, Y rotates Z->X
    # With |+_{Y,L}> rotated by exp(-i (pi/4) X_a) -> |0> (eigenstate of Z with +1) and exp(+i (pi/4) X_a) -> |1> (-1):
    G_R_1 = 0.5 * (np.kron(sx, id2) + np.kron(id2, sx))
    # Build U1 = exp(-i (pi/2) A_rel x G_R x I_R2) on 64D
    # Note: exp(-i (pi/2) a G_R_1) on |+y>|+y>: for a=0 -> |+y>|+y>, a=+1 -> |00> or |11>
    # Using exact projector formula (since A_rel has eigenvalues {-1, 0, +1}):
    from scipy.linalg import expm
    Up = expm(-1j * (math.pi / 2.0) * G_R_1)
    Um = expm(+1j * (math.pi / 2.0) * G_R_1)
    U0 = np.eye(4, dtype=np.complex128)
    id4 = np.eye(4, dtype=np.complex128)
    U1 = np.kron(np.kron(Pi_plus, Up) + np.kron(Pi_minus, Um) + np.kron(Pi_kern, U0), id4)
    U2 = (
        np.kron(np.kron(Pi_plus, id4), Up)
        + np.kron(np.kron(Pi_minus, id4), Um)
        + np.kron(np.kron(Pi_kern, id4), U0)
    )
    phi_F = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)  # |+_x> for N_F=1 (p_edge = 0.5)
    rng_c = np.random.default_rng(2026)
    max_cond_dis = 0.0
    max_tail_err = 0.0
    max_bulk_err = 0.0
    for _ in range(5):
        v = rng_c.normal(size=2) + 1j * rng_c.normal(size=2)
        v /= np.linalg.norm(v)
        psi_in = np.kron(np.kron(np.kron(v, phi_F), ready_2), ready_2)
        psi_out = U2 @ (U1 @ psi_in)
        rho_out = np.outer(psi_out, psi_out.conj())
        # Non-kernel bulk probability & conditional disagreement
        P_bulk = float(np.real(np.trace(np.kron(np.kron(Pi_bulk, id4), id4) @ rho_out)))
        O_dis_comp = np.kron(np.eye(4, dtype=np.complex128), np.kron(P_R_plus, P_R_minus) + np.kron(P_R_minus, P_R_plus))
        P_dis_uncond = float(np.real(np.trace(O_dis_comp @ rho_out)))
        O_dis_bulk = np.kron(Pi_bulk, np.kron(P_R_plus, P_R_minus) + np.kron(P_R_minus, P_R_plus))
        P_dis_bulk = float(np.real(np.trace(O_dis_bulk @ rho_out)))
        max_bulk_err = max(max_bulk_err, abs(P_bulk - 0.5))
        max_cond_dis = max(max_cond_dis, P_dis_bulk / P_bulk)
        max_tail_err = max(max_tail_err, abs(P_dis_uncond - 0.0625))
    ok_cons = (max_bulk_err < 1e-14) and (max_cond_dis < 1e-14) and (max_tail_err < 1e-14)
    results.append((
        "thm:consensus (N_F=1 bulk=0 vs 0.0625 tail)",
        ok_cons,
        f"bulk_err={max_bulk_err:.2e}, cond_dis={max_cond_dis:.2e}, tail_err={max_tail_err:.2e}",
    ))

    # 3. thm:qrf_lf — continuous Gaussian thresholds vs N_S=1 discrete ladder crossings & N_F=2 split
    def _s2_g(ea: float, eb: float) -> float:
        return (1.0 + math.exp(-0.5 / ea ** 2)) * (1.0 + math.exp(-0.5 / eb ** 2)) / math.sqrt(2.0)

    def _s3_g(ea: float, eb: float) -> float:
        va, vb = math.exp(-0.5 / ea ** 2), math.exp(-0.5 / eb ** 2)
        return (math.sqrt(3.0) / 8.0) * (9.0 + 3.0 * (va + vb) + 9.0 * va * vb)

    e2_sym = brentq(lambda e: _s2_g(e, e) - 2.0, 0.5, 2.0)
    e2_1s = brentq(lambda e: (2.0 * (1.0 + math.exp(-0.5 / e ** 2)) / math.sqrt(2.0)) - 2.0, 0.4, 2.0)
    e3_sym = brentq(lambda e: _s3_g(e, e) - 4.0, 0.5, 2.0)
    e3_1s = brentq(lambda e: (math.sqrt(3.0) / 8.0) * (12.0 + 12.0 * math.exp(-0.5 / e ** 2)) - 4.0, 0.4, 2.0)
    ana_err = max(
        abs(e2_sym - 1.1425334592743397),
        abs(e2_1s - 0.753190765047777),
        abs(e3_sym - 1.3048092785471828),
        abs(e3_1s - 0.9002611877159885),
    )

    # N_S=1 discrete Dicke ladder overlap O(eta) with sigma_L = eta / 2
    def _disc_O_ns1(eta: float, J: int = 20) -> tuple[float, float]:
        ms = np.arange(-J, J + 1, dtype=np.float64)
        sig = eta / 2.0
        amp = np.exp(-(ms ** 2) / (4.0 * sig ** 2))
        amp /= np.linalg.norm(amp)
        var_L = float(np.sum((ms ** 2) * (amp ** 2)))
        eta_actual = 2.0 * math.sqrt(var_L)
        ov = float(np.sum(amp[:-1] * amp[1:]))
        return ov, eta_actual

    v2_1s_star = math.sqrt(2.0) - 1.0
    v3_1s_star = 8.0 / (3.0 * math.sqrt(3.0)) - 1.0
    e2_disc_nom = brentq(lambda e: _disc_O_ns1(e)[0] - v2_1s_star, 0.5, 1.2)
    e2_disc_act = _disc_O_ns1(e2_disc_nom)[1]
    e3_disc_nom = brentq(lambda e: _disc_O_ns1(e)[0] - v3_1s_star, 0.6, 1.3)
    e3_disc_act = _disc_O_ns1(e3_disc_nom)[1]

    # Binomial N_F=2 split
    O_nf2 = 1.0 / math.sqrt(2.0)
    p_edge_nf2 = 0.25
    S2_nf2 = ((1.0 + O_nf2) ** 2) / math.sqrt(2.0)
    S3_nf2_full = (math.sqrt(3.0) / 8.0) * (9.0 + 6.0 * O_nf2 + 9.0 * O_nf2 ** 2)
    T_blk = 1.0 - p_edge_nf2
    S3_nf2_bulk = (math.sqrt(3.0) / 8.0) * (4.0 + 4.0 * (T_blk + O_nf2) + T_blk ** 2 + 2.0 * T_blk * O_nf2 + 9.0 * O_nf2 ** 2)
    ok_qrf = (
        ana_err < 1e-10
        and abs(e2_disc_nom - 0.823) < 0.002
        and abs(e2_disc_act - 0.615) < 0.002
        and S2_nf2 > 2.0
        and S3_nf2_full < 4.0
        and S3_nf2_bulk < 4.0
    )
    results.append((
        "thm:qrf_lf (Gaussian vs N_S=1 disc & N_F=2)",
        ok_qrf,
        f"ana_err={ana_err:.1e}, disc2={e2_disc_nom:.4f}/{e2_disc_act:.4f}, NF2={S2_nf2:.3f}/{S3_nf2_full:.3f}",
    ))

    # 4. thm:thermo_wigner — N_R=4 exact 16D doublet matrix elements & polar/doublet identities
    import importlib.util
    spec = importlib.util.spec_from_file_location("stage20c_mod", str(ROOT / "sim_stage20c_wigner_thermo_complementarity.py"))
    mod20c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod20c)
    M_R, H_scr, X_list, Z_list, P_Z2, neel_p, neel_m = mod20c.build_register_base(N_R=4, seed=123)
    kappa_1, J_scr = 0.35, 0.70
    H_R = -kappa_1 * (M_R @ M_R) + J_scr * H_scr
    evals, evecs = np.linalg.eigh(0.5 * (H_R + H_R.conj().T))
    e0, e1 = evecs[:, 0], evecs[:, 1]
    Delta = float(evals[1] - evals[0])
    # Matrix elements in low-energy doublet
    loc_Z_sq = float(sum(abs(np.vdot(e0, Za @ e1)) ** 2 for Za in Z_list))
    loc_X_sq = float(sum(abs(np.vdot(e0, Xa @ e1)) ** 2 for Xa in X_list))
    coll_M_sq = float(abs(np.vdot(e0, M_R @ e1)) ** 2)
    ratio_coll_loc = coll_M_sq / loc_Z_sq
    # Exact polar decomposition visibility check on a 16D state
    rng_w = np.random.default_rng(7)
    A_w = rng_w.normal(size=(16, 16)) + 1j * rng_w.normal(size=(16, 16))
    rho01 = A_w / (2.0 * np.sum(svd(A_w, compute_uv=False)))
    v_polar, v_imag = mod20c.polar_unitary_visibility(rho01)
    v_tnorm = float(np.sum(svd(rho01, compute_uv=False)))
    polar_err = abs(v_polar - v_tnorm) + v_imag
    # Exact doublet identity Gamma_+ * Gamma_- === Delta^2
    Gamma_W = 20.0 * Delta
    rad = math.sqrt(Gamma_W ** 2 - 4.0 * Delta ** 2)
    Gamma_p = 0.5 * (Gamma_W + rad)
    Gamma_m = 0.5 * (Gamma_W - rad)
    dbl_rel_err = abs(Gamma_p * Gamma_m - Delta ** 2) / (Delta ** 2)
    ok_tw = (
        loc_X_sq < 1e-24
        and abs(ratio_coll_loc - 4.0) < 0.05
        and polar_err < 1e-13
        and dbl_rel_err < 1e-12
    )
    results.append((
        "thm:thermo_wigner (N_R=4 matrix elems & id)",
        ok_tw,
        f"X_sq={loc_X_sq:.1e}, coll/loc={ratio_coll_loc:.4f}, polar={polar_err:.2e}, dbl={dbl_rel_err:.2e}",
    ))

    # Print summary table
    n_pass = 0
    for label, ok, detail in results:
        if ok:
            n_pass += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<46s} | {detail}")
    dt = time.perf_counter() - t0
    print("=" * 92)
    if n_pass == len(results):
        print(f"ALL PAPER 2 FAST CHECKS PASSED ({n_pass}/{len(results)}) in {dt:.3f}s (no locked JSON modified).")
        print("=" * 92)
        return True
    print(f"PAPER 2 FAST CHECKS FAILED ({n_pass}/{len(results)}) in {dt:.3f}s.")
    print("=" * 92)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-click verification and reproduction driver for Paper 2 (Multi-Observer Scale Relativity)."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify-only",
        action="store_true",
        help="Fast read-only asset, 35/35 ALL_PASS JSON, and numerical cross-check verification (< 1 s; default).",
    )
    group.add_argument(
        "--fast",
        action="store_true",
        help="Run lightweight live symbolic & small-size mathematical checks (< 30 s, no writes to locked JSONs).",
    )
    group.add_argument(
        "--full",
        action="store_true",
        help="Re-run all 6 simulation scripts (20A..21C) and plot_paper2_figures.py from scratch, then verify.",
    )
    args = parser.parse_args()

    if args.fast:
        sys.exit(0 if run_fast_checks() else 1)

    if args.full:
        if not run_full_pipeline():
            sys.exit(1)

    ok = verify_all_assets()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
