"""
Paper 2 One-Click Reproduction & Machine Self-Check Driver
==========================================================
Companion verification driver for:
  "Multi-Observer Scale Relativity: Conservation-Law Consensus,
   Finite-Resource Wigner's Friend, and Local Friendliness Phase Transitions"

Modes:
  --verify-only (default, < 1 s):
      Verifies presence of all 6 archived verified JSON datasets (35/35
      individual machine Kill Criteria with ALL_PASS == True), all 4
      preserved historical *_failed.json audit records, all 6 publication
      vector figures (PDF + 300-dpi PNG), and both frozen preprints
      (EN & ZH PDFs), printing a concise verification table.

  --full (~2 min):
      Re-runs all 6 exact simulation scripts sequentially (20A -> 20B ->
      20C -> 21A -> 21B -> 21C) followed by plot_paper2_figures.py using
      the active Python interpreter, halting immediately on any non-zero
      exit code, then executes the full verification summary.
"""

import argparse
import json
import os
import subprocess
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.abspath(__file__))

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
    ("20A", os.path.join("results_stage20", "stage20a_two_observer_consensus.json"), 5),
    ("20B", os.path.join("results_stage20", "stage20b_wigner_clock_reversal.json"), 7),
    ("20C", os.path.join("results_stage20", "stage20c_wigner_thermo_complementarity.json"), 7),
    ("21A", os.path.join("results_stage21", "stage21a_qrf_lf_transition.json"), 5),
    ("21B", os.path.join("results_stage21", "stage21b_clock_ewfs_lf.json"), 5),
    ("21C", os.path.join("results_stage21", "stage21c_thermo_ewfs_lf.json"), 6),
]

FAILED_AUDIT_JSONS = [
    os.path.join("results_stage20", "stage20b_wigner_clock_reversal_v1_failed.json"),
    os.path.join("results_stage20", "stage20b_wigner_clock_reversal_v2_failed.json"),
    os.path.join("results_stage20", "stage20c_wigner_thermo_complementarity_v1_failed.json"),
    os.path.join("results_stage21", "stage21c_thermo_ewfs_lf_v1_failed.json"),
]

PAPER_FIGURES = [
    os.path.join("papers", "multi_observer", "figures", f"fig{i}_{name}.{ext}")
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

PREPRINT_PDFS = [
    os.path.join("papers", "multi_observer", "manuscript_en.pdf"),
    os.path.join("papers", "multi_observer", "manuscript_zh.pdf"),
]


def _extract_headline(tag, data):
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


def run_full_pipeline():
    print("=" * 92)
    print("Paper 2 Full Reproduction Pipeline (--full)")
    print(f"Interpreter: {sys.executable}")
    print("=" * 92)
    t_all = time.time()
    for tag, script in SIM_PIPELINE:
        path = os.path.join(ROOT, script)
        if not os.path.isfile(path):
            print(f"[FAIL] Missing script: {script}")
            return False
        print(f"\n>>> Running [{tag}] {script} ...", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, path], cwd=ROOT)
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"[FAIL] [{tag}] {script} exited with code {proc.returncode} after {dt:.2f}s")
            return False
        print(f"[OK]   [{tag}] {script} completed in {dt:.2f}s", flush=True)
    print(f"\nFull pipeline completed in {time.time() - t_all:.2f}s.")
    return True


def verify_all_assets():
    t0 = time.time()
    print("\n" + "=" * 92)
    print("Paper 2 Machine Self-Check & Asset Verification (--verify-only)")
    print("=" * 92)
    errors = []
    total_kc_passed = 0
    total_kc_expected = 0

    print("\n[1/4] Verified Simulation JSONs (35/35 Kill Criteria, ALL_PASS == True):")
    for tag, rel, expected_kcs in VERIFIED_JSONS:
        total_kc_expected += expected_kcs
        full = os.path.join(ROOT, rel)
        if not os.path.isfile(full):
            msg = f"Missing verified JSON: {rel}"
            print(f"  [FAIL] {tag:4s} | {msg}")
            errors.append(msg)
            continue
        with open(full, "r", encoding="utf-8") as f:
            data = json.load(f)
        kc = data.get("kill_criteria", {})
        indiv = {k: v for k, v in kc.items() if k != "ALL_PASS" and isinstance(v, bool)}
        n_pass = sum(1 for v in indiv.values() if v is True)
        n_tot = len(indiv)
        passed = bool(kc.get("ALL_PASS") is True and n_pass == n_tot and n_tot == expected_kcs)
        total_kc_passed += n_pass
        status = "PASS" if passed else "FAIL"
        headline = _extract_headline(tag, data) if passed else f"ALL_PASS={kc.get('ALL_PASS')}, {n_pass}/{n_tot}"
        print(f"  [{status}] {tag:4s} ({n_pass}/{n_tot}) | {rel:<56s} | {headline}")
        if not passed:
            errors.append(f"{rel} failed KC check ({n_pass}/{n_tot}, expected {expected_kcs}, ALL_PASS={kc.get('ALL_PASS')})")

    print("\n[2/4] Preserved Historical Failure Audit Logs (*_failed.json):")
    for rel in FAILED_AUDIT_JSONS:
        full = os.path.join(ROOT, rel)
        if not os.path.isfile(full) or os.path.getsize(full) == 0:
            msg = f"Missing or empty failure audit log: {rel}"
            print(f"  [FAIL] {msg}")
            errors.append(msg)
        else:
            with open(full, "r", encoding="utf-8") as f:
                fdata = json.load(f)
            was_failed = fdata.get("kill_criteria", {}).get("ALL_PASS") is False
            print(f"  [OK]   {rel:<62s} ({os.path.getsize(full):6d} B, ALL_PASS={not was_failed})")
            if not was_failed:
                errors.append(f"Audit log {rel} does not have ALL_PASS == False")

    print("\n[3/4] Publication-Grade Vector Figures (PDF + 300-dpi PNG):")
    missing_figs = 0
    for rel in PAPER_FIGURES:
        full = os.path.join(ROOT, rel)
        if not os.path.isfile(full) or os.path.getsize(full) < 1000:
            msg = f"Missing or corrupt figure: {rel}"
            print(f"  [FAIL] {msg}")
            errors.append(msg)
            missing_figs += 1
    if missing_figs == 0:
        print(f"  [OK]   All {len(PAPER_FIGURES)} figure files (6 vector PDFs + 6 PNG previews) present and non-empty.")

    print("\n[4/4] Frozen Bilingual Preprints (EN & ZH PDFs):")
    for rel in PREPRINT_PDFS:
        full = os.path.join(ROOT, rel)
        if not os.path.isfile(full) or os.path.getsize(full) < 10000:
            msg = f"Missing or corrupt preprint PDF: {rel}"
            print(f"  [FAIL] {msg}")
            errors.append(msg)
        else:
            print(f"  [OK]   {rel:<62s} ({os.path.getsize(full):7d} B)")

    dt = time.time() - t0
    print("\n" + "=" * 92)
    if errors:
        print(f"VERIFICATION FAILED ({len(errors)} issue(s)) in {dt:.3f}s:")
        for err in errors:
            print(f"  - {err}")
        print("=" * 92)
        return False

    print(
        f"ALL PAPER 2 VERIFICATION CHECKS PASSED "
        f"({total_kc_passed}/{total_kc_expected} KCs, 6/6 ALL_PASS, 4/4 audit logs, 12/12 figs, 2/2 PDFs) in {dt:.3f}s."
    )
    print("=" * 92)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="One-click verification and reproduction driver for Paper 2 (Multi-Observer Scale Relativity)."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify-only",
        action="store_true",
        help="Fast asset & 35/35 ALL_PASS JSON verification without rerunning simulations (default).",
    )
    group.add_argument(
        "--full",
        action="store_true",
        help="Re-run all 6 simulation scripts (20A..21C) and plot_paper2_figures.py from scratch, then verify.",
    )
    args = parser.parse_args()

    if args.full:
        if not run_full_pipeline():
            sys.exit(1)

    ok = verify_all_assets()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
