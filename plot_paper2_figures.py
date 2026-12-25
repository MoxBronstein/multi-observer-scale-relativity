"""
Paper 2 Publication-Grade Figure Generator (PRA / PRX Quantum Style)
====================================================================
Generates all six formal manuscript figures for:
  "Multi-Observer Scale Relativity: Conservation-Law Consensus,
   Finite-Resource Wigner's Friend, and Local Friendliness Phase Transitions"

Reads strictly from verified ALL_PASS JSON outputs in:
  - results_stage20/stage20{a,b,c}_*.json
  - results_stage21/stage21{a,b,c}_*.json

Writes vector PDFs and 300-dpi PNG previews to:
  papers/multi_observer/figures/
    fig1_consensus.{pdf,png}
    fig2_clock_wigner.{pdf,png}
    fig3_thermo_wigner.{pdf,png}
    fig4_qrf_lf.{pdf,png}
    fig5_clock_lf.{pdf,png}
    fig6_thermo_lf.{pdf,png}
"""

import json
import math
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.85,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.minor.size": 2.2,
        "ytick.minor.size": 2.2,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth": 1.65,
        "lines.markersize": 4.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 180,
    }
)

C_BLUE = "#1b4f72"
C_RED = "#a93226"
C_GREEN = "#1e8449"
C_GRAY = "#4d5656"
C_AMBER = "#b7950b"

ROOT = os.path.dirname(os.path.abspath(__file__))
R20_DIR = os.path.join(ROOT, "results_stage20")
R21_DIR = os.path.join(ROOT, "results_stage21")
FIG_DIR = os.path.join(ROOT, "papers", "multi_observer", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_verified(folder, filename):
    path = os.path.join(folder, filename)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["kill_criteria"]["ALL_PASS"] is True, f"Unverified dataset: {path}"
    return data


def style_ax(ax, panel_label, loc=(0.04, 0.94), ha="left", color="black"):
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.text(
        loc[0], loc[1], panel_label,
        transform=ax.transAxes, fontsize=10.5, fontweight="bold",
        va="top", ha=ha, color=color,
    )


def save_fig(fig, stem):
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path}")


# ---------------------------------------------------------------------------
# Fig. 1: Two-Observer Consensus under Global U(1) Conservation (Theorem 1)
# ---------------------------------------------------------------------------
def make_fig1(d20a):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.7))

    ax = axes[0, 0]
    g = d20a["exp1_indep_grid"]
    eta_eff = np.array([r["eta_eff"] for r in g])
    p_num = np.array([r["P_disagree_cond"] for r in g])
    eta_smooth = np.geomspace(1.0, 10.0, 200)
    p_smooth = 0.5 * (1.0 - np.exp(-0.5 / (eta_smooth ** 2)))

    ax.loglog(eta_smooth, p_smooth, "-", color=C_BLUE, lw=1.6, label=r"$\frac{1}{2}[1-e^{-1/(2\eta_{\mathrm{eff}}^2)}]$")
    ax.loglog(eta_eff, p_num, "o", color=C_RED, ms=3.8, alpha=0.85, label=r"All $(\eta_1,\eta_2)$ grid (49 pts)")
    ax.loglog(eta_smooth, 0.25 / (eta_smooth ** 2), "--", color=C_GRAY, lw=1.1, label=r"Asymptotic $(4\eta_{\mathrm{eff}}^2)^{-1}$")
    ax.set_xlabel(r"Effective bottleneck $\eta_{\mathrm{eff}} = (\eta_1^{-2}+\eta_2^{-2})^{-1/2}$")
    ax.set_ylabel(r"Conditional disagreement $P_{\mathrm{disagree}}^{(\mathrm{cond})}$")
    ax.legend(frameon=False, loc="lower left")
    style_ax(ax, "(a)", loc=(0.88, 0.94))

    ax = axes[0, 1]
    bn = d20a["exp1_bottleneck_slice"]
    e2 = np.array([r["eta_2"] for r in bn])
    p_bn = np.array([r["P_disagree_cond"] for r in bn])
    p_floor = bn[0]["weakest_floor_P_err_eta1"]

    sh = d20a["exp3_shared_qrf"]
    e_sh = np.array([r["eta_QRF"] for r in sh])
    p_sh = np.array([r["P_disagree_cond_max_over_states"] for r in sh])

    ax.plot(e2, p_bn, "-o", color=C_RED, label=r"Indep. QRFs ($\eta_1=3$ fixed)")
    ax.axhline(p_floor, ls="--", color=C_GRAY, lw=1.2, label=r"Weakest floor $P_{\mathrm{err}}(\eta_1=3)$")
    ax.plot(e_sh, p_sh, "-s", color=C_GREEN, ms=4.5, label=r"Shared QRF ($F_1 \equiv F_2$, non-kernel)")
    ax.set_xlabel(r"Second-observer / shared resource $\eta_2$ or $\eta_{\mathrm{QRF}}$")
    ax.set_ylabel(r"$P_{\mathrm{disagree}}^{(\mathrm{cond})}$")
    ax.set_ylim(-0.008, 0.145)
    ax.set_xlim(0.5, 25.0)
    ax.legend(frameon=False, loc="upper right")
    style_ax(ax, "(b)")

    ax = axes[1, 0]
    th = d20a["exp2_theta12_modulation"]
    x_th = np.array([r["theta_12_over_pi"] for r in th])
    y_num = np.array([r["P_disagree_cond"] for r in th])
    x_s = np.linspace(0.0, 1.0, 200)
    y_an = 0.5 * (1.0 - np.cos(x_s * math.pi) * math.exp(-0.5 * (4.0 ** -2 + 6.0 ** -2)))
    y_born = np.sin(0.5 * x_s * math.pi) ** 2

    ax.plot(x_s, y_an, "-", color=C_BLUE, label=r"Theorem 1 ($\eta_1=4,\eta_2=6$)")
    ax.plot(x_th, y_num, "o", color=C_RED, ms=4.3, label="Exact numerics")
    ax.plot(x_s, y_born, "--", color=C_GRAY, lw=1.1, label=r"Ideal Born $\sin^2(\theta_{12}/2)$")
    ax.set_xlabel(r"Relative frame angle $\theta_{12} / \pi$")
    ax.set_ylabel(r"$P_{\mathrm{disagree}}^{(\mathrm{cond})}(\theta_{12})$")
    ax.set_ylim(-0.04, 1.04)
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax, "(c)", loc=(0.86, 0.14))

    ax = axes[1, 1]
    f2d = d20a["exp4_form2_diagonal"]
    f2b = d20a["exp4_form2_bottleneck"]
    eta_d = np.array([r["eta_eff"] for r in f2d])
    pmag_d = np.array([r["P_disagree_mag"] for r in f2d])
    psgn_d = np.array([r["P_disagree_sgn_cond"] for r in f2d])
    eta_b = np.array([r["eta_eff"] for r in f2b])
    pmag_b = np.array([r["P_disagree_mag"] for r in f2b])

    ax.loglog(eta_d, pmag_d, "-o", color=C_BLUE, label=r"Diag. $P_{\mathrm{dis,mag}}$ (slope $-2.17$)")
    ax.loglog(eta_d, psgn_d, "-^", color=C_GREEN, label=r"Diag. $P_{\mathrm{dis,sgn}}$ (slope $-2.03$)")
    ax.loglog(eta_b, pmag_b, "-s", color=C_RED, label="Bottleneck $N_{F_1}=8$, $N_{F_2}=4$–$64$")
    guide_x = np.geomspace(1.4, 6.0, 50)
    ax.loglog(guide_x, 0.30 / (guide_x ** 2), ":", color=C_GRAY, lw=1.2, label=r"$\propto \eta_{\mathrm{eff}}^{-2}$ guide")
    ax.set_xlabel(r"Effective bottleneck $\eta_{\mathrm{eff}} = (N_{F_1}^{-1}+N_{F_2}^{-1})^{-1/2}$")
    ax.set_ylabel(r"Form II disagreement ($N_R=4$)")
    ax.legend(frameon=False, loc="lower left")
    style_ax(ax, "(d)", loc=(0.88, 0.94))

    fig.tight_layout(pad=1.15)
    save_fig(fig, "fig1_consensus")


# ---------------------------------------------------------------------------
# Fig. 2: Closed-Lab Finite-Resource Wigner's Friend (Lemma 1 & Theorem 2)
# ---------------------------------------------------------------------------
def make_fig2(d20b):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.7))

    ax = axes[0, 0]
    st = d20b["exp1_unlatch_step"]
    pi_u = np.array([r["Pi_unlatch"] for r in st])
    t_an = np.array([r["T_analytic"] for r in st])
    t_num = np.array([r["T_numeric"] for r in st])

    s1d = d20b["exp2_1d_slice_generic"]
    pi_1d = np.array([r["Pi_unlatch"] for r in s1d])
    t_ptr = np.array([r["T_ptr_sector"] for r in s1d])
    t_err_rate = np.array([r["T_err_cond_rate"] for r in s1d])

    ax.plot(pi_u, t_an, "-", color=C_BLUE, label=r"Exact $T_{\mathrm{unlatch}}(\Pi_{\mathrm{unlatch}})$")
    ax.plot(pi_u[::2], t_num[::2], "o", color=C_BLUE, ms=3.5, mfc="white", label="Single-freq. numerics")
    ax.plot(pi_1d, t_ptr, "-s", color=C_RED, ms=4.0, label=r"Full dyn. $T_{|M|=N_R}^{(W)}$")
    ax.plot(pi_1d, t_err_rate, "--^", color=C_GREEN, ms=3.8, label=r"Error sector rate $T_{|M|<N_R}/P_{\mathrm{err}}$")
    ax.axvline(1.0, ls=":", color=C_GRAY, lw=1.1)
    ax.set_xlabel(r"Unlocking barrier ratio $\Pi_{\mathrm{unlatch}} = 2\kappa_1 N_{R_1}^2 / \Omega_{C,W}$")
    ax.set_ylabel("Transmission probability")
    ax.set_xlim(-0.04, 1.82)
    ax.set_ylim(-0.04, 1.15)
    ax.legend(frameon=False, loc=(0.54, 0.44), fontsize=6.9)
    style_ax(ax, "(a)", loc=(0.88, 0.94))

    ax = axes[0, 1]
    kap = np.array([r["kappa_1"] for r in s1d])
    i3_f = np.array([r["I3_F"] for r in s1d])
    vw_gen = np.array([r["V_W_loc"] for r in s1d])
    vw_z2 = np.array([r["V_W_loc"] for r in d20b["exp2_1d_slice_strict_z2"]])
    k_min = d20b["params"]["kappa_min"]
    k_max = d20b["params"]["kappa_max_Omega32"]

    ax.axvspan(k_min, k_max, color="#d4efdf", alpha=0.45, zorder=0)
    ax.axvline(k_min, ls="--", color=C_GRAY, lw=1.0)
    ax.axvline(k_max, ls="--", color=C_GRAY, lw=1.0)
    ax.axhline(0.0, ls=":", color=C_GRAY, lw=0.9)
    ax.plot(kap, i3_f, "-o", color=C_BLUE, ms=4.0, label=r"Friend $I_3^{(F)}$ (bits)")
    ax.plot(kap, vw_gen, "-s", color=C_RED, ms=4.0, label=r"Wigner $V_W^{(\mathrm{loc})}$ (generic DFS)")
    ax.plot(kap, vw_z2, "--^", color=C_AMBER, ms=3.8, alpha=0.9, label=r"Strict $Z_2$ ($\epsilon_z=0$, Lemma 1)")
    ax.set_xlabel(r"Friend stabilization strength $\kappa_1$")
    ax.set_ylabel(r"$I_3^{(F)}$ (bits),  $V_W^{(\mathrm{loc})}$")
    ax.set_xlim(-0.05, 1.85)
    ax.set_ylim(-0.78, 1.24)
    ax.legend(frameon=False, loc="lower right")
    style_ax(ax, "(b)", loc=(0.04, 0.96))

    ax = axes[1, 0]
    p2d = d20b["exp4_phase_diagram_2d"]
    kaps_u = sorted(set(r["kappa_1"] for r in p2d))
    oms_u = sorted(set(r["Omega_CW"] for r in p2d))
    Z = np.zeros((len(oms_u), len(kaps_u)))
    for r in p2d:
        ix = kaps_u.index(r["kappa_1"])
        iy = oms_u.index(r["Omega_CW"])
        Z[iy, ix] = r["V_W_loc"] * max(r["I3_F"], 0.0)

    im = ax.pcolormesh(kaps_u, oms_u, Z, shading="gouraud", cmap="YlGnBu", vmin=0.0, vmax=0.85)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.048)
    cbar.ax.tick_params(labelsize=8.0, direction="in")
    cbar.set_label(r"$V_W^{(\mathrm{loc})}\max(I_3^{(F)}, 0)$", fontsize=8.5)

    k_line = np.linspace(0.0, 1.6, 100)
    ax.plot(k_line, 2.0 * 16.0 * k_line, "--", color="white", lw=1.4)
    ax.axvline(k_min, ls=":", color="white", lw=1.2)
    ax.set_xlim(0.0, 1.6)
    ax.set_ylim(12.0, 48.0)
    ax.set_xlabel(r"Friend stabilization $\kappa_1$")
    ax.set_ylabel(r"Wigner clock bandwidth $\Omega_{C,W}$")
    ax.text(0.45, 42.0, "Coexistence", color="white", fontsize=8.0, fontweight="bold")
    ax.text(1.06, 16.0, "Unlock\nrefl.", color="#1b2631", fontsize=7.8, fontweight="bold")
    style_ax(ax, "(c)", loc=(0.09, 0.94), color="white")

    ax = axes[1, 1]
    sc = d20b["exp3b_scrambling_NR_scaling"]
    nrs = np.array([r["N_R"] for r in sc], dtype=float)
    v_mean = np.array([r["V_LE_mean"] for r in sc])
    v_std = np.array([r["V_LE_std_across_seeds"] for r in sc])
    e_haar = np.array([r["E_Haar_exact"] for r in sc])

    ax.errorbar(nrs, v_mean, yerr=v_std, fmt="o-", color=C_RED, capsize=3.0, lw=1.5, label="15-seed Loschmidt echo")
    ax.plot(nrs, e_haar, "--s", color=C_BLUE, ms=4.0, label=r"Exact Haar $\mathbb{E}_{\mathrm{Haar}}(2^{N_R})$")
    ax.plot(nrs[0], v_mean[0], "o", color=C_AMBER, ms=6.2, zorder=5, label=r"$N_R=2$ ($50\%$ kernel offset)")
    ax.set_yscale("log")
    ax.set_xlabel(r"Register size $N_{R_1}$")
    ax.set_ylabel(r"Scrambled overlap $V_{\mathrm{LE}}$ ($\kappa_1=0$)")
    ax.set_xticks([2, 3, 4, 5, 6, 7])
    ax.set_ylim(0.045, 1.15)
    ax.text(4.05, 0.42, r"$\alpha_{4..7}=0.550$" + "\n" + r"$\alpha_{3..7}=0.578$", fontsize=8.0, color=C_GRAY)
    ax.legend(frameon=False, loc="lower left")
    style_ax(ax, "(d)", loc=(0.88, 0.94))

    fig.tight_layout(pad=1.15)
    save_fig(fig, "fig2_clock_wigner")


# ---------------------------------------------------------------------------
# Fig. 3: Thermodynamic Wigner's Friend (Theorem 3 & Corollary 1)
# ---------------------------------------------------------------------------
def make_fig3(d20c):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.7))

    ax = axes[0, 0]
    tr = d20c["exp1_doublet_trace_ratio20"]
    gt = np.array([r["Gamma_W_t"] for r in tr])
    v_num = np.array([r["V_W_num"] for r in tr])
    v_ex = np.array([r["V_W_exact"] for r in tr])
    v_tail = np.array([r["V_W_tail_asymp"] for r in tr])
    v_fast = np.array([r["exp_minus_GammaW_t"] for r in tr])

    ax.semilogy(gt, v_ex, "-", color=C_BLUE, lw=1.7, label="Exact Theorem 3")
    ax.semilogy(gt[::3], v_num[::3], "o", color=C_RED, ms=3.8, label="ULE numerics")
    ax.semilogy(gt, v_tail, "--", color=C_GREEN, lw=1.3, label=r"Zeno tail $(\Delta/\Gamma_W)e^{-\Gamma_{\mathrm{Zeno}}t}$")
    ax.semilogy(gt, np.maximum(v_fast, 1e-6), ":", color=C_GRAY, lw=1.3, label=r"Fast decay $e^{-\Gamma_W t}$")
    ax.set_xlabel(r"Dimensionless holding time $\Gamma_W t$")
    ax.set_ylabel(r"Max visibility $V_W^{\max}(t)$")
    ax.set_xlim(0.0, 120.0)
    ax.set_ylim(2e-4, 1.5)
    ax.legend(frameon=False, loc="lower left")
    style_ax(ax, "(a)")

    ax = axes[0, 1]
    e2 = d20c["exp2_nr4_loc_vs_coll"]
    tr2 = e2["traces"]
    ts = np.array([r["t"] for r in tr2])
    v_loc_dr = np.array([r["V_loc_dressed"] for r in tr2])
    v_coll_dr = np.array([r["V_coll_dressed"] for r in tr2])
    v_loc_ba = np.array([r["V_loc_bare"] for r in tr2])
    v_coll_ba = np.array([r["V_coll_bare"] for r in tr2])

    ax.semilogy(ts, v_loc_dr, "-", color=C_BLUE, label=r"Local $\{Z_\alpha^L, X_\alpha^L\}$ (dressed)")
    ax.semilogy(ts, v_loc_ba, "--", color=C_BLUE, alpha=0.65, lw=1.2, label="Local (bare Néel)")
    ax.semilogy(ts, v_coll_dr, "-", color=C_RED, label=r"Collective $\hat{M}_{R_1}$ (dressed)")
    ax.semilogy(ts, v_coll_ba, "--", color=C_RED, alpha=0.65, lw=1.2, label="Collective (bare)")
    ax.set_xlabel(r"Holding time $t$")
    ax.set_ylabel(r"$V_W^{\max}(t)$ ($N_{R_1}=4$, 16D ULE)")
    ax.set_xlim(0.0, 45.0)
    ax.set_ylim(5e-3, 1.6)
    ax.text(17.0, 7.0e-3, r"$\Gamma_W^{(\mathrm{coll})}/\Gamma_W^{(\mathrm{loc})} = 3.997$", fontsize=8.0, color=C_GRAY)
    ax.legend(frameon=False, loc="upper right")
    style_ax(ax, "(b)", loc=(0.09, 0.94))

    ax = axes[1, 0]
    e3 = d20c["exp3_tail_nr_scaling"]
    e3b = d20c["exp3b_tail_40seed_ensemble"]
    nrs_b = np.array([r["N_R"] for r in e3b], dtype=float)
    med_b = np.array([r["median_tail_amp_Delta_over_GammaW"] for r in e3b])
    q25_b = np.array([r["q25_tail_amp"] for r in e3b])
    q75_b = np.array([r["q75_tail_amp"] for r in e3b])

    ax.fill_between(nrs_b[1:], q25_b[1:], q75_b[1:], color="#d6eaf8", alpha=0.75, label="40-seed IQR ($N_R=3$–$6$)")
    ax.semilogy(nrs_b[1:], med_b[1:], "-o", color=C_BLUE, label=r"40-seed med. $\Delta E_{\mathrm{tun}}/\Gamma_W$")

    nr_und = [r["N_R"] for r in e3 if r["regime"] == "underdamped_no_zeno"]
    v_und = [r["V_tail_num"] for r in e3 if r["regime"] == "underdamped_no_zeno"]
    nr_ov = [r["N_R"] for r in e3 if r["regime"] == "overdamped_zeno"]
    v_ov = [r["V_tail_num"] for r in e3 if r["regime"] == "overdamped_zeno"]

    ax.semilogy([r["N_R"] for r in e3], [r["V_tail_num"] for r in e3], ":", color=C_RED, lw=1.1)
    ax.semilogy(nr_und, v_und, "s", color=C_RED, mfc="white", ms=5.5, label="seed 123 underdamped")
    ax.semilogy(nr_ov, v_ov, "s", color=C_RED, ms=5.5, label="seed 123 overdamped Zeno")
    ax.axvline(3.5, ls="--", color=C_GRAY, lw=1.0)
    ax.text(3.58, 2.2e-3, "EP (Cor. 1)\n" + r"($\Gamma_W=2\Delta$)", fontsize=7.3, color=C_GRAY)
    ax.set_xlabel(r"Register size $N_{R_1}$")
    ax.set_ylabel(r"Residual visibility / $\Delta E_{\mathrm{tun}}/\Gamma_W$")
    ax.set_xticks([2, 3, 4, 5, 6])
    ax.set_ylim(1e-4, 1.5)
    ax.legend(frameon=False, loc="upper right", fontsize=7.1)
    style_ax(ax, "(c)", loc=(0.04, 0.94))

    ax = axes[1, 1]
    e4 = d20c["exp4_parity_even_dual_track"]
    ta = e4["track_a_strict_z2"]
    tb = e4["track_b_generic_z2_broken"]

    ba = np.array([r["beta_1"] for r in ta])
    va = np.array([r["V_W_max"] for r in ta])
    bb = np.array([r["beta_1"] for r in tb])
    vb = np.array([r["V_W_max"] for r in tb])
    sb = np.array([r["Sigma_F_nats"] for r in tb])

    l1, = ax.semilogx(ba, va, "--s", color=C_AMBER, ms=5.0, label=r"Track (a) strict $Z_2$: $V_W^{\max}\equiv 1$")
    l2, = ax.semilogx(bb, vb, "-o", color=C_BLUE, ms=4.5, label=r"Track (b) $H_{\mathrm{scr,gen}}$: $V_W^{\max}$")
    l3 = ax.scatter([3.0], [e4["complete_local_on_Hgen_beta3_V_W"]], marker="*", s=75, color=C_RED, zorder=6,
                    label=r"Complete local $\{Z,X\}$ ($\beta_1=3$)")
    ax.set_xlabel(r"Local bath inverse temperature $\beta_1$")
    ax.set_ylabel(r"$V_W^{\max}(t_{\mathrm{hold}}=40)$", color=C_BLUE)
    ax.set_ylim(-0.06, 1.24)
    ax.set_xlim(0.008, 6.5)

    ax2 = ax.twinx()
    l4, = ax2.semilogx(bb, sb, ":^", color=C_GREEN, ms=4.0, lw=1.4, label=r"Track (b) $\Sigma_F$ (nat)")
    ax2.set_ylabel(r"Entropy production $\Sigma_F$ (nat)", color=C_GREEN)
    ax2.tick_params(direction="in", which="both", colors=C_GREEN)
    ax2.set_ylim(-0.1, 2.55)

    lines = [l1, l2, l3, l4]
    labels = [h.get_label() for h in lines]
    ax.legend(lines, labels, frameon=False, loc=(0.02, 0.14), fontsize=7.0)
    style_ax(ax, "(d)", loc=(0.04, 0.96))

    fig.tight_layout(pad=1.15)
    save_fig(fig, "fig3_thermo_wigner")


# ---------------------------------------------------------------------------
# Fig. 4: Conservation-Law QRF Phase Transition of Local Friendliness (Theorem 4)
# ---------------------------------------------------------------------------
def make_fig4(d21a):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.7))

    ax = axes[0, 0]
    ns2 = d21a["exp1_ns2_sym"]
    ns1 = d21a["exp1_ns1_sym"]
    eta_s = np.linspace(0.55, 6.2, 240)
    v_s = np.exp(-0.5 / (eta_s ** 2))
    s2_an = (1.0 / math.sqrt(2.0)) * ((1.0 + v_s) ** 2)
    s3_an = (math.sqrt(3.0) / 8.0) * (9.0 + 6.0 * v_s + 9.0 * v_s ** 2)

    ax.axhline(1.0, ls="--", color=C_GRAY, lw=1.1)
    ax.plot(eta_s, s2_an / 2.0, "-", color=C_BLUE, label=r"$S_{\mathrm{LF}}^{(2)}/2$ (Theorem 4)")
    ax.plot(eta_s, s3_an / 4.0, "-", color=C_RED, label=r"$S_{\mathrm{LF}}^{(3)}/4$ (3-set LF)")

    e2 = np.array([r["eta_A"] for r in ns2 if r["eta_A"] <= 6.0])
    y2_2 = np.array([r["S2_num"] / 2.0 for r in ns2 if r["eta_A"] <= 6.0])
    y3_2 = np.array([r["S3_num"] / 4.0 for r in ns2 if r["eta_A"] <= 6.0])
    e1 = np.array([r["eta_A"] for r in ns1 if r["eta_A"] <= 1.5])
    y2_1 = np.array([r["S2_num"] / 2.0 for r in ns1 if r["eta_A"] <= 1.5])

    ax.plot(e2, y2_2, "o", color=C_BLUE, ms=3.8, label=r"$N_S=2$ exact")
    ax.plot(e2, y3_2, "s", color=C_RED, ms=3.6)
    ax.plot(e1, y2_1, "^", color=C_AMBER, mfc="white", ms=4.8, label=r"$N_S=1$ ($\vartheta_3$ drift)")
    ax.axvline(1.1425, ls=":", color=C_BLUE, lw=1.0)
    ax.axvline(1.3048, ls=":", color=C_RED, lw=1.0)
    ax.set_xlabel(r"Symmetric QRF resource $\eta_A = \eta_B$")
    ax.set_ylabel(r"Normalized LF value $S_{\mathrm{LF}}^{(n)} / B_n$")
    ax.set_xlim(0.55, 6.2)
    ax.set_ylim(0.55, 1.48)
    ax.legend(frameon=False, loc="lower right")
    style_ax(ax, "(a)")

    ax = axes[0, 1]
    p2d = d21a["exp1_phase2d_ns2"]
    ea_u = sorted(set(r["eta_A"] for r in p2d))
    eb_u = sorted(set(r["eta_B"] for r in p2d))
    Z2 = np.zeros((len(eb_u), len(ea_u)))
    Z3 = np.zeros((len(eb_u), len(ea_u)))
    for r in p2d:
        ix = ea_u.index(r["eta_A"])
        iy = eb_u.index(r["eta_B"])
        Z2[iy, ix] = r["S2_num"]
        Z3[iy, ix] = r["S3_num"]

    im = ax.pcolormesh(ea_u, eb_u, Z2, shading="gouraud", cmap="YlGnBu", vmin=1.0, vmax=2.75)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.048)
    cbar.ax.tick_params(labelsize=8.0, direction="in")
    cbar.set_label(r"$S_{\mathrm{LF}}^{(2)}(\eta_A,\eta_B)$", fontsize=8.5)
    ax.contour(ea_u, eb_u, Z2, levels=[2.0], colors=["white"], linewidths=[1.6], linestyles=["-"])
    ax.contour(ea_u, eb_u, Z3, levels=[4.0], colors=["#f9e79f"], linewidths=[1.5], linestyles=["--"])
    ax.axhline(0.7532, ls=":", color="white", lw=0.9)
    ax.axvline(0.7532, ls=":", color="white", lw=0.9)
    ax.text(1.75, 2.55, r"$S_{\mathrm{LF}}^{(3)}>4$", color="white", fontsize=8.2, fontweight="bold")
    ax.text(0.82, 0.86, "LF\nvalid", color="#1b2631", fontsize=7.6, fontweight="bold")
    ax.set_xlabel(r"Lab A resource $\eta_A$")
    ax.set_ylabel(r"Lab B resource $\eta_B$")
    style_ax(ax, "(b)", loc=(0.86, 0.94), color="white")

    ax = axes[1, 0]
    b = [r for r in d21a["exp2_binomial_spin_coherent"] if r["N_F"] <= 16]
    nf = np.array([r["N_F"] for r in b], dtype=float)
    s2_lf = np.array([r["S2_loophole_free"] for r in b]) / 2.0
    s3_full = np.array([r["S3_loophole_free_full"] for r in b]) / 4.0
    s3_bulk = np.array([r["S3_loophole_free_bulk"] for r in b]) / 4.0
    s2_post = np.array([r["S2_postselected_loophole"] for r in b]) / 2.0

    ax.axvspan(1.65, 2.35, color="#fcf3cf", alpha=0.8, zorder=0)
    ax.axhline(1.0, ls="--", color=C_GRAY, lw=1.1)
    ax.plot(nf, s2_lf, "-o", color=C_BLUE, label=r"Loophole-free $S_{\mathrm{LF}}^{(2)}/2$")
    ax.plot(nf, s3_full, "-s", color=C_RED, label=r"Loophole-free $S_{\mathrm{LF}}^{(3)}/4$ (full)")
    ax.plot(nf, s3_bulk, ":^", color=C_RED, mfc="white", ms=4.2, label=r"$S_{\mathrm{LF}}^{(3)}/4$ (bulk)")
    ax.plot(nf, s2_post, "--d", color=C_AMBER, ms=3.8, label=r"Post-selected $S_{\mathrm{LF}}^{(2)}/2$ (loophole)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Spin-coherent frame size $N_F$ ($|+_x\rangle^{\otimes N_F}$)")
    ax.set_ylabel(r"Normalized LF value $S_{\mathrm{LF}}^{(n)}/B_n$")
    ax.set_ylim(0.55, 1.48)
    ax.text(2.15, 0.62, r"$N_F=2$" + "\nsplit", fontsize=7.6, color=C_GRAY)
    ax.legend(frameon=False, loc="lower right", fontsize=6.9)
    style_ax(ax, "(c)", loc=(0.04, 0.16))

    ax = axes[1, 1]
    f2 = d21a["exp3_form2_local_additive"]
    nf2 = np.array([r["N_F"] for r in f2], dtype=float)
    ax.axhline(1.0, ls="--", color=C_GRAY, lw=1.1)
    ax.plot(nf2, np.array([r["S2_maj"] for r in f2]) / 2.0, "-o", color=C_BLUE, label=r"Form II $S_{\mathrm{LF}}^{(2)}/2$ (maj.)")
    ax.plot(nf2, np.array([r["S3_maj"] for r in f2]) / 4.0, "-s", color=C_RED, label=r"Form II $S_{\mathrm{LF}}^{(3)}/4$ (maj.)")
    ax.plot(nf2, np.array([r["S2_lin"] for r in f2]) / 2.0, "--^", color=C_GREEN, ms=3.8, label=r"Form II $S_{\mathrm{LF}}^{(2)}/2$ (lin.)")
    ax.axhline(math.sqrt(2.0), ls=":", color=C_BLUE, lw=0.9)
    ax.axhline(0.75 * math.sqrt(3.0), ls=":", color=C_RED, lw=0.9)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Form II frame spins $N_F$ ($N_R=4$)")
    ax.set_ylabel(r"Normalized LF value $S_{\mathrm{LF}}^{(n)}/B_n$")
    ax.set_ylim(0.88, 1.54)
    ax.legend(frameon=False, loc="lower right")
    style_ax(ax, "(d)", loc=(0.04, 0.96))

    fig.tight_layout(pad=1.15)
    save_fig(fig, "fig4_qrf_lf")


# ---------------------------------------------------------------------------
# Fig. 5: Closed Autonomous-Clock EWFS & LF Sub-Island (Theorem 5 & Lemma 1)
# ---------------------------------------------------------------------------
def make_fig5(d21b):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.7))
    s1 = d21b["exp1_1d_slice_generic"]
    s1_z2 = d21b["exp1_1d_slice_strict_z2"]
    kap = np.array([r["kappa_1"] for r in s1])

    ax = axes[0, 0]
    ax.axvspan(0.16, 0.49, color="#d4efdf", alpha=0.6, zorder=0)
    ax.axvspan(0.49, 1.00, color="#fcf3cf", alpha=0.55, zorder=0)
    ax.axhline(2.0, ls="--", color=C_GRAY, lw=1.1)
    ax.axvline(1.0, ls=":", color=C_GRAY, lw=1.0)
    ax.plot(kap, [r["S2_lin_opt"] for r in s1], "-o", color=C_BLUE, ms=4.0, label=r"$S_{\mathrm{LF}}^{(2)}$ (lin., opt. $\phi$)")
    ax.plot(kap, [r["S2_maj_opt"] for r in s1], "--s", color=C_GREEN, ms=3.5, label=r"$S_{\mathrm{LF}}^{(2)}$ (maj., opt. $\phi$)")
    ax.plot(kap, [r["S2_lin_fix"] for r in s1], ":^", color=C_AMBER, ms=3.6, label=r"$S_{\mathrm{LF}}^{(2)}$ (fixed $\sigma^x$)")
    ax.plot(kap, [r["S2_lin_cond"] for r in s1], "-.", color=C_RED, lw=1.3, label=r"Post-selected $S_{\mathrm{LF}}^{(\mathrm{cond})}$")
    ax.set_xlabel(r"Friend stabilization $\kappa_1$ ($\Omega_{C,W}=32$)")
    ax.set_ylabel(r"2-setting CHSH-LF $S_{\mathrm{LF}}^{(2)}$")
    ax.set_xlim(-0.05, 1.85)
    ax.set_ylim(-0.12, 2.82)
    ax.text(0.20, 2.58, "LF core", fontsize=7.4, color=C_GREEN, fontweight="bold")
    ax.text(0.55, 2.58, "Ring", fontsize=7.4, color=C_AMBER, fontweight="bold")
    ax.legend(frameon=False, loc=(0.565, 0.015), fontsize=6.3, labelspacing=0.24, handlelength=1.8)
    style_ax(ax, "(a)", loc=(0.88, 0.94))

    ax = axes[0, 1]
    ax.axvspan(0.20, 0.45, color="#d4efdf", alpha=0.6, zorder=0)
    ax.axvspan(0.45, 1.00, color="#fcf3cf", alpha=0.55, zorder=0)
    ax.axhline(4.0, ls="--", color=C_GRAY, lw=1.1)
    ax.axvline(1.0, ls=":", color=C_GRAY, lw=1.0)
    ax.plot(kap, [r["S3_lin_opt"] for r in s1], "-o", color=C_BLUE, ms=4.0, label=r"$S_{\mathrm{LF}}^{(3)}$ (lin., opt. $\phi$)")
    ax.plot(kap, [r["S3_maj_opt"] for r in s1], "--s", color=C_GREEN, ms=3.5, label=r"$S_{\mathrm{LF}}^{(3)}$ (maj., opt. $\phi$)")
    ax.plot(kap, [r["S3_lin_cond"] for r in s1], "-.", color=C_RED, lw=1.3, label=r"Post-selected $S_{\mathrm{LF}}^{(3,\mathrm{cond})}$")
    ax.set_xlabel(r"Friend stabilization $\kappa_1$ ($\Omega_{C,W}=32$)")
    ax.set_ylabel(r"3-setting Genuine LF $S_{\mathrm{LF}}^{(3)}$")
    ax.set_xlim(-0.05, 1.85)
    ax.set_ylim(0.1, 5.75)
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)
    style_ax(ax, "(b)", loc=(0.04, 0.94))

    ax = axes[1, 0]
    p2d = d21b["exp2_phase_diagram_2d"]
    ku = sorted(set(r["kappa_1"] for r in p2d))
    ou = sorted(set(r["Omega_CW"] for r in p2d))
    Z2 = np.zeros((len(ou), len(ku)))
    Z3 = np.zeros((len(ou), len(ku)))
    for r in p2d:
        ix = ku.index(r["kappa_1"])
        iy = ou.index(r["Omega_CW"])
        Z2[iy, ix] = r["S2_lin_opt"]
        Z3[iy, ix] = r["S3_lin_opt"]

    im = ax.pcolormesh(ku, ou, Z2, shading="gouraud", cmap="YlGnBu", vmin=0.0, vmax=2.6)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.048)
    cbar.ax.tick_params(labelsize=8.0, direction="in")
    cbar.set_label(r"Loophole-free $S_{\mathrm{LF}}^{(2)}$", fontsize=8.5)
    ax.contour(ku, ou, Z2, levels=[2.0], colors=["white"], linewidths=[1.6], linestyles=["-"])
    ax.contour(ku, ou, Z3, levels=[4.0], colors=["#f9e79f"], linewidths=[1.4], linestyles=["--"])
    kl = np.linspace(0.0, 1.6, 100)
    ax.plot(kl, 32.0 * kl, ":", color="white", lw=1.1)
    ax.set_xlim(0.0, 1.6)
    ax.set_ylim(12.0, 48.0)
    ax.set_xlabel(r"Friend stabilization $\kappa_1$")
    ax.set_ylabel(r"Wigner clock bandwidth $\Omega_{C,W}$")
    ax.text(0.32, 41.5, "IIa: LF\nviol.", color="white", fontsize=7.6, fontweight="bold")
    ax.text(0.75, 40.5, "IIb", color="white", fontsize=8.0, fontweight="bold")
    ax.text(1.08, 16.0, "III:\nRefl.", color="#1b2631", fontsize=7.6, fontweight="bold")
    style_ax(ax, "(c)", loc=(0.86, 0.14), color="#1b2631")

    ax = axes[1, 1]
    ax.axhline(2.0, ls="--", color=C_GRAY, lw=1.1)
    ax.plot(kap, [r["S_Bell_23"] for r in s1_z2], "-o", color=C_RED, ms=4.2, label=r"$S_{\mathrm{Bell}}^{(23)}$ (strict $Z_2$, Lemma 1)")
    ax.plot(kap, [r["S2_lin_opt"] for r in s1_z2], "-s", color=C_BLUE, ms=4.0, label=r"$S_{\mathrm{LF}}^{(2)}$ (strict $Z_2$, Lemma 1)")
    ax.plot(kap, [r["S2_lin_opt"] for r in s1], "--^", color=C_GREEN, ms=3.5, label=r"$S_{\mathrm{LF}}^{(2)}$ (generic DFS)")
    ax.annotate("Bell > 2,\nLF < 1", xy=(0.0, 2.656), xytext=(0.20, 2.70),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0), fontsize=7.5, color=C_RED)
    ax.set_xlabel(r"Friend stabilization $\kappa_1$ ($\Omega_{C,W}=32$)")
    ax.set_ylabel(r"$S_{\mathrm{Bell}}^{(23)}$,  $S_{\mathrm{LF}}^{(2)}$")
    ax.set_xlim(-0.06, 1.85)
    ax.set_ylim(-0.08, 3.22)
    ax.legend(frameon=False, loc="upper right", fontsize=6.7)
    style_ax(ax, "(d)", loc=(0.88, 0.14))

    fig.tight_layout(pad=1.15)
    save_fig(fig, "fig5_clock_lf")


# ---------------------------------------------------------------------------
# Fig. 6: Local Thermodynamic EWFS (Theorem 6 & Corollary 2)
# ---------------------------------------------------------------------------
def make_fig6(d21c):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.7))

    ax = axes[0, 0]
    tr = d21c["exp2_nr4_tLF_ratio"]["traces"]
    ts = np.array([r["t"] for r in tr])
    ax.axhline(2.0, ls="--", color=C_GRAY, lw=1.1)
    ax.plot(ts, [r["S2_loc_dressed"] for r in tr], "-", color=C_BLUE, label=r"Local $\{Z_\alpha^L, X_\alpha^L\}$ (dressed)")
    ax.plot(ts, [r["S2_loc_bare_maj"] for r in tr], "--", color=C_BLUE, alpha=0.65, lw=1.2, label="Local (bare maj.)")
    ax.plot(ts, [r["S2_coll_dressed"] for r in tr], "-", color=C_RED, label=r"Collective $\hat{M}_{R_1}$ (dressed)")
    ax.plot(ts, [r["S2_coll_bare_maj"] for r in tr], "--", color=C_RED, alpha=0.65, lw=1.2, label="Collective (bare maj.)")
    ax.set_xlabel(r"Holding time $t$")
    ax.set_ylabel(r"Loophole-free $S_{\mathrm{LF}}^{(2)}(t)$ ($N_R=4$)")
    ax.set_xlim(0.0, 4.5)
    ax.set_ylim(0.65, 2.95)
    ax.text(1.85, 1.65, r"$t_{\mathrm{LF}}^{(\mathrm{loc})}/t_{\mathrm{LF}}^{(\mathrm{coll})} = 3.994$", fontsize=8.0, color=C_GRAY)
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)
    style_ax(ax, "(a)", loc=(0.04, 0.16))

    ax = axes[0, 1]
    e3 = d21c["exp3_lifetime_collapse"]
    ens = e3["ens40_tLF_over_tauF"]
    nrs = np.array([r["N_R"] for r in ens], dtype=float)
    med = np.array([r["median_tLF_over_tauF"] for r in ens])
    q25 = np.array([r["q25"] for r in ens])
    q75 = np.array([r["q75"] for r in ens])

    ax.fill_between(nrs[1:], q25[1:], q75[1:], color="#d6eaf8", alpha=0.75, label="40-seed IQR ($N_R=3$–$6$)")
    ax.semilogy(nrs[1:], med[1:], "-o", color=C_BLUE, label=r"40-seed med. $t_{\mathrm{LF}}^{(2)}/\tau_F$")
    ax.semilogy([4, 5], [e3["seed123_nr4_tLF_over_tauF"], e3["seed123_nr5_tLF_over_tauF"]],
                "--s", color=C_RED, ms=5.2, label=r"seed 123 full ULE ($3.2\times 10^4\times$)")
    ax.set_xlabel(r"Register size $N_{R_1}$")
    ax.set_ylabel(r"Relative LF window $t_{\mathrm{LF}}^{(2)} / \tau_F$")
    ax.set_xticks([3, 4, 5, 6])
    ax.set_ylim(1e-8, 0.2)
    ax.legend(frameon=False, loc="lower left", fontsize=7.0)
    style_ax(ax, "(b)", loc=(0.88, 0.94))

    ax = axes[1, 0]
    e4 = d21c["exp4_parity_even_lf_transition"]
    tb = e4["track_b_generic_Hgen"]
    bb = np.array([r["beta_1"] for r in tb])
    s2b = np.array([r["S2_lin"] for r in tb])
    s3b = np.array([r["S3_lin"] for r in tb]) / 2.0
    sigb = np.array([r["Sigma_F_nats"] for r in tb])

    ax.axhline(2.0, ls="--", color=C_GRAY, lw=1.1)
    l1, = ax.semilogx(bb, s2b, "-o", color=C_BLUE, ms=4.3, label=r"Track (b) $S_{\mathrm{LF}}^{(2)}$")
    l2, = ax.semilogx(bb, s3b, "-s", color=C_RED, ms=4.0, label=r"Track (b) $S_{\mathrm{LF}}^{(3)}/2$")
    l3 = ax.scatter([3.0], [e4["complete_local_beta3_Hgen"]["S2_lin"]], marker="*", s=75, color=C_AMBER, zorder=6,
                    label=r"Complete $\{Z,X\}$ ($\beta_1=3$)")
    ax.set_xlabel(r"Local bath inverse temperature $\beta_1$ ($t_{\mathrm{hold}}=20$)")
    ax.set_ylabel(r"$S_{\mathrm{LF}}^{(2)}$,  $S_{\mathrm{LF}}^{(3)}/2$", color=C_BLUE)
    ax.set_xlim(0.008, 6.5)
    ax.set_ylim(-0.12, 2.98)

    ax2 = ax.twinx()
    l4, = ax2.semilogx(bb, sigb, ":^", color=C_GREEN, ms=3.8, lw=1.35, label=r"$\Sigma_F$ (nat)")
    ax2.set_ylabel(r"Entropy production $\Sigma_F$ (nat)", color=C_GREEN)
    ax2.tick_params(direction="in", which="both", colors=C_GREEN)
    ax2.set_ylim(-0.1, 2.45)

    lines = [l1, l2, l3, l4]
    ax.legend(lines, [h.get_label() for h in lines], frameon=False, loc=(0.02, 0.22), fontsize=6.9)
    style_ax(ax, "(c)", loc=(0.04, 0.95))

    ax = axes[1, 1]
    e4b = d21c["exp4b_parity_even_tunneling_timescale"]
    tj = e4b["trajectories_t0_80"]
    t_arr = np.array([r["t"] for r in tj])
    tr_zx = d21c["exp2_nr4_tLF_ratio"]["traces"]
    t_zx = np.array([r["t"] for r in tr_zx if r["t"] > 0])
    s2_zx = np.array([r["S2_loc_dressed"] for r in tr_zx if r["t"] > 0])
    m_pos = t_arr > 0

    ax.axhline(2.0, ls="--", color=C_GRAY, lw=1.1)
    ax.semilogx(t_zx, s2_zx, "-", color=C_RED, label=r"Complete $\{Z,X\}$ ($t_{\mathrm{LF}}=0.98$)")
    ax.semilogx(t_arr[m_pos], [r["S2_X_Hscr_dressed"] for r in tj if r["t"] > 0], "-o", color=C_BLUE, ms=3.2,
                label=r"Parity-even $H_{\mathrm{scr}}$ ($t_{\mathrm{LF}}^{(X)}=38.3$)")
    ax.semilogx(t_arr[m_pos], [r["S2_X_Hgen_dressed"] for r in tj if r["t"] > 0], "-s", color=C_GREEN, ms=3.0,
                label=r"Parity-even $H_{\mathrm{gen}}$ ($t_{\mathrm{LF}}^{(X)}=49.7$)")
    ax.axvline(e4b["tLF_X_geom_pred"], ls=":", color=C_BLUE, lw=1.2)
    ax.axvline(e4b["tau_F_Hscr"], ls=":", color=C_GRAY, lw=1.1)
    ax.text(175.0, 2.48, r"$\tau_F=859$", fontsize=7.6, color=C_GRAY)
    ax.text(1.10, 2.13, "Corollary 2 (err 0.18%):\n" + r"$t_{\mathrm{LF}}^{(X)} \approx 1.326\sqrt{t_{\mathrm{LF}}^{(Z,X)}\tau_F}$",
            fontsize=6.8, color=C_BLUE)
    ax.set_xlabel(r"Holding time $t$ ($\beta_1=3.0$, log scale)")
    ax.set_ylabel(r"Loophole-free $S_{\mathrm{LF}}^{(2)}(t)$")
    ax.set_xlim(0.08, 1500.0)
    ax.set_ylim(0.55, 2.98)
    ax.legend(frameon=False, loc="lower left", fontsize=6.7)
    style_ax(ax, "(d)", loc=(0.88, 0.94))

    fig.tight_layout(pad=1.15)
    save_fig(fig, "fig6_thermo_lf")


def main():
    d20a = load_verified(R20_DIR, "stage20a_two_observer_consensus.json")
    d20b = load_verified(R20_DIR, "stage20b_wigner_clock_reversal.json")
    d20c = load_verified(R20_DIR, "stage20c_wigner_thermo_complementarity.json")
    d21a = load_verified(R21_DIR, "stage21a_qrf_lf_transition.json")
    d21b = load_verified(R21_DIR, "stage21b_clock_ewfs_lf.json")
    d21c = load_verified(R21_DIR, "stage21c_thermo_ewfs_lf.json")

    make_fig1(d20a)
    make_fig2(d20b)
    make_fig3(d20c)
    make_fig4(d21a)
    make_fig5(d21b)
    make_fig6(d21c)
    print("All 6 Paper 2 publication-grade figures generated successfully.")


if __name__ == "__main__":
    main()
