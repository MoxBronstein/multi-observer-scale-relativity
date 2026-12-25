"""
Stage 21A: Conservation-Law QRF Phase Transition of Local Friendliness
======================================================================
Exact numerical verification of Lemma 21.0 (full 64-dim bi-lab tensor-product
cross-check at N_R=2) and Theorem 21A (N_S in {1,2} dual-track Form I Gaussian
QRFs, all four exact 2/3-setting LF critical thresholds, binomial spin-coherent
loophole-free zero-assignment with N_F=2 separation step, and Form II local
additive collective exchange) from:
    papers/multi_observer/stage21_local_friendliness_draft.md

Kill Criteria (KC-21A, strictly enforced; failed JSON preserved as *_v1_failed.json):
  - kc_21a_bilab_factorization_err : N_R=2 full 64-dim cross-check max err <= 1e-14
  - kc_21a_gaussian_closed_form    : N_S=1 exact discrete err <= 1e-14, and N_S in {1,2}
                                     continuum Gaussian closed form err <= 5e-3 (eta >= 1.5)
  - kc_21a_critical_thresholds     : N_S=2 numerical thresholds within 1% of exact
                                     (1.1425, 0.7532, 1.3049, 0.9002)
  - kc_21a_form2_violation         : Form II monotonic rise across N_F=2..64 crossing
                                     both S_LF^(2) > 2 and S_LF^(3) > 4
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.linalg import expm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results_stage21")
os.makedirs(OUT_DIR, exist_ok=True)

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
SP = np.array([[0, 1], [0, 0]], dtype=complex)
SM = np.array([[0, 0], [1, 0]], dtype=complex)


def make_psi_AB(theta):
    """|psi_AB^(theta)> = (I_A x exp(-i theta/2 sigma_B^y)) |Phi^+>."""
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / math.sqrt(2.0)
    Ry = expm(-0.5j * theta * SY)
    return np.kron(I2, Ry) @ phi_plus


def eval_correlator_from_E(EA, EB, theta):
    psi = make_psi_AB(theta)
    return float(np.real(np.vdot(psi, np.kron(EA, EB) @ psi)))


def compute_lf2_from_E(EA1, EA2, EB1, EB2):
    th = 0.25 * math.pi
    c11 = eval_correlator_from_E(EA1, EB1, th)
    c12 = eval_correlator_from_E(EA1, EB2, th)
    c21 = eval_correlator_from_E(EA2, EB1, th)
    c22 = eval_correlator_from_E(EA2, EB2, th)
    return c11 + c12 - c21 + c22


def compute_lf3_from_E(EA1, EA2, EA3, EB1, EB2, EB3):
    th = math.pi / 6.0
    return (
        eval_correlator_from_E(EA1, EB1, th)
        + eval_correlator_from_E(EA1, EB2, th)
        + eval_correlator_from_E(EA2, EB2, th)
        + eval_correlator_from_E(EA2, EB3, th)
        + eval_correlator_from_E(EA3, EB3, th)
        - eval_correlator_from_E(EA3, EB1, th)
    )


# ---------------------------------------------------------------------------
# Exp 0: Full 64-dim Bi-Lab Tensor-Product Cross-Check of Lemma 21.0 (N_R=2)
# ---------------------------------------------------------------------------
def run_exp0_bilab_crosscheck():
    """
    Construct full 64-dim bi-lab Hilbert space S_A(2) x R_A(4) x S_B(2) x R_B(4)
    with intentionally ASYMMETRIC non-Z2 holding dynamics & non-zero phases phi_A, phi_B
    and pointer biases delta_A, delta_B != 0. Verify:
      (1) Direct 64-dim expectation vs Lemma 21.0 single-qubit E_A x E_B factorization,
      (2) Exact analytical closed form INCLUDING +delta_A*delta_B and -V_A*V_B*sin(phi_A)*sin(phi_B).
    """
    N_R = 2
    d_R = 4
    G_R = 0.5 * (np.kron(SX, I2) + np.kron(I2, SX))
    M_R = np.kron(SZ, I2) + np.kron(I2, SZ)
    O_ptr = M_R / float(N_R)
    plus_y = np.array([1.0, 1j], dtype=complex) / math.sqrt(2.0)
    ready = np.kron(plus_y, plus_y)

    # Asymmetric non-Z2 local Hamiltonians on R_A and R_B to induce delta != 0 and phi != 0
    rng = np.random.default_rng(777)

    def make_lab_protocol(seed_offset, t_h, g_err):
        r = np.random.default_rng(777 + seed_offset)
        A = r.normal(0, 0.5, (d_R, d_R)) + 1j * r.normal(0, 0.5, (d_R, d_R))
        H_loc = 0.5 * (A + A.conj().T) - 0.4 * (M_R @ M_R)
        # Friend writes sigma^z onto R, then holds under H_loc
        U_write = np.kron(np.diag([1.0, 0.0]), expm(-1j * 0.5 * math.pi * G_R)) + \
                  np.kron(np.diag([0.0, 1.0]), expm(+1j * 0.5 * math.pi * G_R))
        U_hold = np.kron(I2, expm(-1j * H_loc * t_h))
        U_F = U_hold @ U_write  # 8 x 8 on S x R

        # Wigner imperfect reversal (with angle error g_err and local phase shift)
        U_rev = np.kron(np.diag([1.0, 0.0]), expm(+1j * (0.5 * math.pi + g_err) * G_R)) + \
                np.kron(np.diag([0.0, 1.0]), expm(-1j * (0.5 * math.pi + g_err) * G_R))
        U_W = U_rev @ U_F  # 8 x 8 on S x R

        # Extract effective 2x2 single-qubit operators via Lemma 21.0
        def eff_op(U_lab, O_lab):
            # V_iso: C^2 -> C^8 mapping |s> -> U_lab (|s> x |ready>)
            V_iso = np.zeros((2 * d_R, 2), dtype=complex)
            for s in range(2):
                ket_s = np.zeros(2, dtype=complex)
                ket_s[s] = 1.0
                V_iso[:, s] = U_lab @ np.kron(ket_s, ready)
            return V_iso.conj().T @ O_lab @ V_iso

        # Setting 1: Friend pointer readout
        O1_lab = np.kron(I2, O_ptr)
        E1 = eff_op(U_F, O1_lab)
        m_p = float(np.real(E1[0, 0]))
        m_m = float(np.real(E1[1, 1]))
        m = 0.5 * (m_p - m_m)
        delta = 0.5 * (m_p + m_m)

        # Setting 2 (fixed sigma^x) and Setting 2 (optimal phase-compensated)
        O2_fix_lab = np.kron(SX, np.eye(d_R))
        E2_fix = eff_op(U_W, O2_fix_lab)
        c_val = complex(E2_fix[1, 0])  # <1|E2_fix|0> = V * e^{i phi}
        V = abs(c_val)
        phi = float(np.angle(c_val))
        sigma_opt = math.cos(-phi) * SX + math.sin(-phi) * SY
        O2_opt_lab = np.kron(sigma_opt, np.eye(d_R))
        E2_opt = eff_op(U_W, O2_opt_lab)

        # 3-setting operators (optimal phase)
        O3_2_lab = np.kron(0.5 * SZ + 0.5 * math.sqrt(3.0) * sigma_opt, np.eye(d_R))
        O3_3_lab = np.kron(-0.5 * SZ + 0.5 * math.sqrt(3.0) * sigma_opt, np.eye(d_R))
        E3_2 = eff_op(U_W, O3_2_lab)
        E3_3 = eff_op(U_W, O3_3_lab)

        return {
            "U_F": U_F, "U_W": U_W,
            "O1": O1_lab, "O2_fix": O2_fix_lab, "O2_opt": O2_opt_lab,
            "O3_2": O3_2_lab, "O3_3": O3_3_lab,
            "E1": E1, "E2_fix": E2_fix, "E2_opt": E2_opt, "E3_2": E3_2, "E3_3": E3_3,
            "m": m, "delta": delta, "V": V, "phi": phi,
        }

    labA = make_lab_protocol(0, t_h=0.65, g_err=0.12)
    labB = make_lab_protocol(10, t_h=0.52, g_err=-0.08)

    # Helper to compute direct 64-dim expectation <Psi_AB^(theta), ready_A, ready_B | U_A^d O_A U_A x U_B^d O_B U_B | ...>
    def direct_64d_expect(theta, UA, OA, UB, OB):
        psi_AB = make_psi_AB(theta)  # (4,) -> (sA, sB)
        # Build 64-dim initial state in order (sA, rA, sB, rB)
        psi64_0 = np.einsum("ab,i,j->aibj", psi_AB.reshape(2, 2), ready, ready).reshape(64)
        U_tot = np.kron(UA, UB)
        O_tot = np.kron(OA, OB)
        psi64_f = U_tot @ psi64_0
        return float(np.real(np.vdot(psi64_f, O_tot @ psi64_f)))

    # 2-setting fixed-sigma^x (with nonzero delta and phi!)
    th2 = 0.25 * math.pi
    S2_fix_64d = (
        direct_64d_expect(th2, labA["U_F"], labA["O1"], labB["U_F"], labB["O1"])
        + direct_64d_expect(th2, labA["U_F"], labA["O1"], labB["U_W"], labB["O2_fix"])
        - direct_64d_expect(th2, labA["U_W"], labA["O2_fix"], labB["U_F"], labB["O1"])
        + direct_64d_expect(th2, labA["U_W"], labA["O2_fix"], labB["U_W"], labB["O2_fix"])
    )
    S2_fix_fac = compute_lf2_from_E(labA["E1"], labA["E2_fix"], labB["E1"], labB["E2_fix"])
    S2_fix_closed = (
        (1.0 / math.sqrt(2.0))
        * (labA["m"] + labA["V"] * math.cos(labA["phi"]))
        * (labB["m"] + labB["V"] * math.cos(labB["phi"]))
        + labA["delta"] * labB["delta"]
        - labA["V"] * labB["V"] * math.sin(labA["phi"]) * math.sin(labB["phi"])
    )

    # 2-setting optimal phase-compensated
    S2_opt_64d = (
        direct_64d_expect(th2, labA["U_F"], labA["O1"], labB["U_F"], labB["O1"])
        + direct_64d_expect(th2, labA["U_F"], labA["O1"], labB["U_W"], labB["O2_opt"])
        - direct_64d_expect(th2, labA["U_W"], labA["O2_opt"], labB["U_F"], labB["O1"])
        + direct_64d_expect(th2, labA["U_W"], labA["O2_opt"], labB["U_W"], labB["O2_opt"])
    )
    S2_opt_fac = compute_lf2_from_E(labA["E1"], labA["E2_opt"], labB["E1"], labB["E2_opt"])
    S2_opt_closed = (1.0 / math.sqrt(2.0)) * (labA["m"] + labA["V"]) * (labB["m"] + labB["V"]) + labA["delta"] * labB["delta"]

    # 3-setting optimal phase-compensated
    th3 = math.pi / 6.0
    S3_opt_64d = (
        direct_64d_expect(th3, labA["U_F"], labA["O1"], labB["U_F"], labB["O1"])
        + direct_64d_expect(th3, labA["U_F"], labA["O1"], labB["U_W"], labB["O3_2"])
        + direct_64d_expect(th3, labA["U_W"], labA["O3_2"], labB["U_W"], labB["O3_2"])
        + direct_64d_expect(th3, labA["U_W"], labA["O3_2"], labB["U_W"], labB["O3_3"])
        + direct_64d_expect(th3, labA["U_W"], labA["O3_3"], labB["U_W"], labB["O3_3"])
        - direct_64d_expect(th3, labA["U_W"], labA["O3_3"], labB["U_F"], labB["O1"])
    )
    S3_opt_fac = compute_lf3_from_E(labA["E1"], labA["E3_2"], labA["E3_3"], labB["E1"], labB["E3_2"], labB["E3_3"])
    # Closed form with delta_A * delta_B included (only <A1 B1> carries delta_A*delta_B, since <Z>=<X>=0)
    S3_opt_closed = (
        (math.sqrt(3.0) / 8.0)
        * (
            4.0 * labA["m"] * labB["m"]
            + 2.0 * labA["m"] * (1.0 + labB["V"])
            + 2.0 * labB["m"] * (1.0 + labA["V"])
            + 1.0 + labB["V"] + labA["V"] + 9.0 * labA["V"] * labB["V"]
        )
        + labA["delta"] * labB["delta"]
    )

    errs = {
        "S2_fix_64d_vs_fac": abs(S2_fix_64d - S2_fix_fac),
        "S2_fix_64d_vs_closed": abs(S2_fix_64d - S2_fix_closed),
        "S2_opt_64d_vs_fac": abs(S2_opt_64d - S2_opt_fac),
        "S2_opt_64d_vs_closed": abs(S2_opt_64d - S2_opt_closed),
        "S3_opt_64d_vs_fac": abs(S3_opt_64d - S3_opt_fac),
        "S3_opt_64d_vs_closed": abs(S3_opt_64d - S3_opt_closed),
    }
    return {
        "labA_params": {"m": labA["m"], "delta": labA["delta"], "V": labA["V"], "phi": labA["phi"]},
        "labB_params": {"m": labB["m"], "delta": labB["delta"], "V": labB["V"], "phi": labB["phi"]},
        "S2_fix_64d": S2_fix_64d,
        "S2_opt_64d": S2_opt_64d,
        "S3_opt_64d": S3_opt_64d,
        "errors": errs,
        "max_abs_err": max(errs.values()),
    }


# ---------------------------------------------------------------------------
# Exp 1: Form I Gaussian QRF (Dual-Track N_S = 1 and N_S = 2)
# ---------------------------------------------------------------------------
def make_gaussian_qrf(eta, N_S=1, j_mult=5.0, j_min=16):
    """Gaussian packet on m in {-J..+J} with Delta L_F = N_S * eta / 2."""
    delta_L = 0.5 * N_S * eta
    J = max(int(j_min), int(math.ceil(j_mult * delta_L)))
    m_vals = np.arange(-J, J + 1, dtype=float)
    c = np.exp(-(m_vals ** 2) / (4.0 * delta_L ** 2)).astype(complex)
    c /= np.linalg.norm(c)
    var_L = float(np.sum((m_vals ** 2) * (np.abs(c) ** 2)))
    eta_actual = 2.0 * math.sqrt(max(var_L, 0.0)) / float(N_S)
    return J, c, eta_actual


def form1_eff_operators(c, N_S=1, bulk_project_3set=False):
    """
    Construct exact Form I effective single-qubit operators E^(1), E^(2), E^(3_2), E^(3_3)
    directly from operator action on S_cat(2) x F(d_F) with loophole-free zero assignment on kernel.
    """
    d_F = len(c)
    # Ladder shift (E^+)^{N_S}: maps idx -> idx + N_S
    Ep_ns = np.zeros((d_F, d_F), dtype=complex)
    for idx in range(d_F - N_S):
        Ep_ns[idx + N_S, idx] = 1.0
    Em_ns = Ep_ns.conj().T

    # Bulk projector on S_cat x F:
    # |0> has kernel at idx >= d_F - N_S; |1> has kernel at idx < N_S
    P0_bulk = np.eye(d_F, dtype=complex)
    P0_bulk[d_F - N_S :, d_F - N_S :] = 0.0
    P1_bulk = np.eye(d_F, dtype=complex)
    P1_bulk[:N_S, :N_S] = 0.0
    Pi_bulk = np.kron(np.diag([1.0, 0.0]), P0_bulk) + np.kron(np.diag([0.0, 1.0]), P1_bulk)

    A_rel = np.kron(SP, Em_ns) + np.kron(SM, Ep_ns)

    def trace_F(O_SF):
        # E_{ab} = <a, c | O_SF | b, c>
        E = np.zeros((2, 2), dtype=complex)
        for a in range(2):
            ka = np.zeros(2, dtype=complex); ka[a] = 1.0
            va = np.kron(ka, c)
            for b in range(2):
                kb = np.zeros(2, dtype=complex); kb[b] = 1.0
                vb = np.kron(kb, c)
                E[a, b] = np.vdot(va, O_SF @ vb)
        assert float(np.linalg.norm(E, 2)) <= 1.0 + 1e-13
        return E

    E1 = SZ.copy()
    E2 = trace_F(A_rel)  # identically 0 on kernel => loophole-free!

    def build_3set(gamma):
        O_full = math.cos(gamma) * np.kron(SZ, np.eye(d_F)) + math.sin(gamma) * A_rel
        O_use = Pi_bulk @ O_full @ Pi_bulk if bulk_project_3set else O_full
        return trace_F(O_use)

    E3_2 = build_3set(math.pi / 3.0)
    E3_3 = build_3set(2.0 * math.pi / 3.0)

    # Exact discrete overlap & edge weight
    O_ns = float(np.real(np.vdot(c[N_S:], c[:-N_S])))
    p_edge = float(0.5 * (np.sum(np.abs(c[d_F - N_S :]) ** 2) + np.sum(np.abs(c[:N_S]) ** 2)))
    return E1, E2, E3_2, E3_3, O_ns, p_edge


def eval_form1_pair(etaA, etaB, N_S=2):
    _, cA, etaA_act = make_gaussian_qrf(etaA, N_S=N_S)
    _, cB, etaB_act = make_gaussian_qrf(etaB, N_S=N_S)
    EA1, EA2, EA3_2, EA3_3, OA, pA = form1_eff_operators(cA, N_S=N_S, bulk_project_3set=False)
    EB1, EB2, EB3_2, EB3_3, OB, pB = form1_eff_operators(cB, N_S=N_S, bulk_project_3set=False)

    S2_num = compute_lf2_from_E(EA1, EA2, EB1, EB2)
    S3_num = compute_lf3_from_E(EA1, EA3_2, EA3_3, EB1, EB3_2, EB3_3)

    # Exact discrete overlap formula
    S2_disc = (1.0 / math.sqrt(2.0)) * (1.0 + OA) * (1.0 + OB)
    S3_disc = (math.sqrt(3.0) / 8.0) * (9.0 + 3.0 * (OA + OB) + 9.0 * OA * OB)

    # Continuum Gaussian closed form
    vA = math.exp(-0.5 / (etaA ** 2))
    vB = math.exp(-0.5 / (etaB ** 2))
    S2_an = (1.0 / math.sqrt(2.0)) * (1.0 + vA) * (1.0 + vB)
    S3_an = (math.sqrt(3.0) / 8.0) * (9.0 + 3.0 * (vA + vB) + 9.0 * vA * vB)

    return {
        "N_S": N_S,
        "eta_A": etaA, "eta_B": etaB,
        "eta_A_actual": etaA_act, "eta_B_actual": etaB_act,
        "S2_num": S2_num, "S2_disc": S2_disc, "S2_an": S2_an,
        "S3_num": S3_num, "S3_disc": S3_disc, "S3_an": S3_an,
        "disc_err_max": max(abs(S2_num - S2_disc), abs(S3_num - S3_disc)),
        "an_err_S2": abs(S2_num - S2_an),
        "an_err_S3": abs(S3_num - S3_an),
    }


def bisect_threshold(fn, lo, hi, target, tol=1e-7):
    f_lo = fn(lo) - target
    f_hi = fn(hi) - target
    assert f_lo < 0.0 < f_hi, f"Bisection bracket failed: f({lo})={f_lo}, f({hi})={f_hi}"
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if fn(mid) - target < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Exp 2: Physical Binomial Spin-Coherent States (N_F = 1..32)
# ---------------------------------------------------------------------------
def make_binomial_packet(N_F):
    k_vals = np.arange(0, N_F + 1, dtype=int)
    log_fact = np.array([math.lgamma(n + 1) for n in range(N_F + 1)])
    log_p = log_fact[N_F] - log_fact[k_vals] - log_fact[N_F - k_vals] - N_F * math.log(2.0)
    c = np.exp(0.5 * log_p).astype(complex)
    c /= np.linalg.norm(c)
    return c


def run_exp2_binomial():
    nf_list = [1, 2, 3, 4, 6, 8, 12, 16, 32]
    records = []
    for nf in nf_list:
        c = make_binomial_packet(nf)
        # Loophole-free full-spectrum 3-setting & bulk-projected 3-setting
        E1, E2, E3_2_full, E3_3_full, O_val, p_edge = form1_eff_operators(c, N_S=1, bulk_project_3set=False)
        _, _, E3_2_bulk, E3_3_bulk, _, _ = form1_eff_operators(c, N_S=1, bulk_project_3set=True)

        S2_lf = compute_lf2_from_E(E1, E2, E1, E2)
        S3_lf_full = compute_lf3_from_E(E1, E3_2_full, E3_3_full, E1, E3_2_full, E3_3_full)
        S3_lf_bulk = compute_lf3_from_E(E1, E3_2_bulk, E3_3_bulk, E1, E3_2_bulk, E3_3_bulk)

        # Post-selected (detection-loophole!) conditional value dividing X by (1 - p_edge)
        V_cond = O_val / (1.0 - p_edge)
        S2_post = (1.0 / math.sqrt(2.0)) * ((1.0 + V_cond) ** 2)

        eta = math.sqrt(float(nf))
        v_g = math.exp(-0.5 / (eta ** 2))
        S2_gauss = (1.0 / math.sqrt(2.0)) * ((1.0 + v_g) ** 2)
        S3_gauss = (math.sqrt(3.0) / 8.0) * (9.0 + 6.0 * v_g + 9.0 * v_g ** 2)

        records.append({
            "N_F": nf,
            "eta_QRF": eta,
            "p_edge": p_edge,
            "O_overlap": O_val,
            "S2_loophole_free": S2_lf,
            "S3_loophole_free_full": S3_lf_full,
            "S3_loophole_free_bulk": S3_lf_bulk,
            "S2_postselected_loophole": S2_post,
            "S2_gaussian_ref": S2_gauss,
            "S3_gaussian_ref": S3_gauss,
        })
    return records


# ---------------------------------------------------------------------------
# Exp 3: Unnormalized Form II Local Additive Collective Exchange (N_R = 4)
# ---------------------------------------------------------------------------
def build_dicke_J(N_F):
    J = 0.5 * N_F
    d = N_F + 1
    m_vals = np.arange(-J, J + 1, 1.0, dtype=float)
    Jp = np.zeros((d, d), dtype=complex)
    for idx in range(d - 1):
        m = m_vals[idx]
        Jp[idx + 1, idx] = math.sqrt(J * (J + 1.0) - m * (m + 1.0))
    return Jp, Jp.conj().T, np.diag(m_vals)


def run_exp3_form2():
    N_R = 4
    d_R = 16
    G_R = np.zeros((d_R, d_R), dtype=complex)
    M_R = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        ox = [I2] * N_R; ox[a] = SX
        oz = [I2] * N_R; oz[a] = SZ
        op_x = ox[0]; op_z = oz[0]
        for k in range(1, N_R):
            op_x = np.kron(op_x, ox[k])
            op_z = np.kron(op_z, oz[k])
        G_R += 0.5 * op_x
        M_R += op_z

    plus_y = np.array([1.0, 1j], dtype=complex) / math.sqrt(2.0)
    ready = plus_y
    for _ in range(N_R - 1):
        ready = np.kron(ready, plus_y)

    g_vals, g_vecs = np.linalg.eigh(G_R)
    w_ready = g_vecs.conj().T @ ready
    # Linear magnetization & majority-vote readout on R (both bounded in [-1, +1])
    O_lin_eig = g_vecs.conj().T @ (M_R / float(N_R)) @ g_vecs
    O_maj_eig = g_vecs.conj().T @ np.diag(np.sign(np.real(np.diag(M_R))).astype(complex)) @ g_vecs

    nf_list = [2, 4, 8, 16, 32, 64]
    records = []
    max_comm_H0 = 0.0

    for nf in nf_list:
        Jp, Jm, Jz = build_dicke_J(nf)
        d_F = nf + 1
        c_F = make_binomial_packet(nf)
        # U(1)-conserving Form II transverse coupling (sigma^+ J^- + sigma^- J^+) / (N_F/2) at impulse pi/2
        # Note: in the Hamiltonian H_int^II = g(sigma^+ J^- + sigma^- J^+) x G_R, fixing g*tau*(N_F/2) = pi/2
        # gives dimensionless generator A_II = (2/N_F) * (sigma^+ J^- + sigma^- J^+)
        H_SF_x = np.kron(SP, Jm) + np.kron(SM, Jp)
        H0_SF = np.kron(0.5 * SZ, np.eye(d_F)) + np.kron(I2, Jz)
        max_comm_H0 = max(max_comm_H0, float(np.linalg.norm(H_SF_x @ H0_SF - H0_SF @ H_SF_x)))

        def eff_op_form2(gamma, O_R_eig):
            # Generator for angle gamma: cos(gamma)*Z_S + sin(gamma)*(2/N_F)*H_SF_x (strictly U(1)-conserving!)
            H_gen = math.cos(gamma) * np.kron(SZ, np.eye(d_F)) + math.sin(gamma) * (2.0 / float(nf)) * H_SF_x
            unique_g = np.unique(np.round(g_vals, 10))
            K_map = {}
            for ug in unique_g:
                U_sf = expm(-1j * 0.5 * math.pi * ug * H_gen).reshape(2, d_F, 2, d_F)
                K_map[ug] = np.tensordot(U_sf, c_F, axes=([3], [0])).reshape(2 * d_F, 2)  # (2*d_F, 2)
            # Effective 2x2 operator: E_{ab} = sum_{k, l} w_k^* w_l O_R_eig[k, l] <K_k(:,a) | K_l(:,b)>
            # Compute Gram matrix G_kl[a,b] = K_k^dagger K_l (2x2)
            K_arr = np.array([w_ready[k] * K_map[round(float(g_vals[k]), 10)] for k in range(d_R)])  # (d_R, 2*d_F, 2)
            # First contract O_R_eig with K_arr: Y[k, q, b] = sum_l O_R_eig[k, l] K_arr[l, q, b]
            Y = np.einsum("kl,lqb->kqb", O_R_eig, K_arr)
            E = np.einsum("kqa,kqb->ab", K_arr.conj(), Y)
            assert float(np.linalg.norm(E, 2)) <= 1.0 + 1e-13
            return E

        E1 = SZ.copy()
        E2_maj = eff_op_form2(0.5 * math.pi, O_maj_eig)
        E3_2_maj = eff_op_form2(math.pi / 3.0, O_maj_eig)
        E3_3_maj = eff_op_form2(2.0 * math.pi / 3.0, O_maj_eig)

        E2_lin = eff_op_form2(0.5 * math.pi, O_lin_eig)
        E3_2_lin = eff_op_form2(math.pi / 3.0, O_lin_eig)
        E3_3_lin = eff_op_form2(2.0 * math.pi / 3.0, O_lin_eig)

        records.append({
            "N_F": nf,
            "eta_QRF": math.sqrt(float(nf)),
            "S2_maj": compute_lf2_from_E(E1, E2_maj, E1, E2_maj),
            "S3_maj": compute_lf3_from_E(E1, E3_2_maj, E3_3_maj, E1, E3_2_maj, E3_3_maj),
            "S2_lin": compute_lf2_from_E(E1, E2_lin, E1, E2_lin),
            "S3_lin": compute_lf3_from_E(E1, E3_2_lin, E3_3_lin, E1, E3_2_lin, E3_3_lin),
            "V_eff_maj": float(np.real(E2_maj[0, 1])),
            "V_eff_lin": float(np.real(E2_lin[0, 1])),
        })

    return records, max_comm_H0


def main():
    t0 = time.time()
    print("=" * 78)
    print("Stage 21A: Conservation-Law QRF Phase Transition of Local Friendliness")
    print("=" * 78)

    # Exp 0: Full 64-dim bi-lab cross-check
    exp0 = run_exp0_bilab_crosscheck()
    print(f"[Exp 0] N_R=2 full 64-dim cross-check: max_abs_err = {exp0['max_abs_err']:.3e} "
          f"(S2_fix={exp0['S2_fix_64d']:.4f}, S2_opt={exp0['S2_opt_64d']:.4f}, S3_opt={exp0['S3_opt_64d']:.4f})")

    # Exp 1: Dual-track N_S in {1, 2} Form I Gaussian QRFs
    eta_sym_grid = [0.6, 0.75, 0.9, 1.0, 1.1425, 1.3049, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    exp1_ns1_sym = [eval_form1_pair(e, e, N_S=1) for e in eta_sym_grid]
    exp1_ns2_sym = [eval_form1_pair(e, e, N_S=2) for e in eta_sym_grid]

    eta_1s_grid = [0.5, 0.65, 0.7532, 0.9002, 1.0, 1.2, 1.5, 2.0, 3.0, 6.0]
    exp1_ns1_1s = [eval_form1_pair(20.0, e, N_S=1) for e in eta_1s_grid]
    exp1_ns2_1s = [eval_form1_pair(20.0, e, N_S=2) for e in eta_1s_grid]

    max_disc_err_ns1 = max(r["disc_err_max"] for r in exp1_ns1_sym + exp1_ns1_1s)
    max_an_err_ge1p5_ns1 = max(max(r["an_err_S2"], r["an_err_S3"]) for r in exp1_ns1_sym if r["eta_A"] >= 1.5)
    max_an_err_ge1p5_ns2 = max(max(r["an_err_S2"], r["an_err_S3"]) for r in exp1_ns2_sym if r["eta_A"] >= 1.5)

    # Exact analytical critical thresholds
    v2_sym = 2.0 ** 0.75 - 1.0
    v2_1s = math.sqrt(2.0) - 1.0
    v3_sym = (math.sqrt(32.0 / math.sqrt(3.0) - 8.0) - 1.0) / 3.0
    v3_1s = 8.0 / (3.0 * math.sqrt(3.0)) - 1.0
    th_an = {
        "eta_LF_2_sym": (-2.0 * math.log(v2_sym)) ** -0.5,
        "eta_B_2_1sided": (-2.0 * math.log(v2_1s)) ** -0.5,
        "eta_LF_3_sym": (-2.0 * math.log(v3_sym)) ** -0.5,
        "eta_B_3_1sided": (-2.0 * math.log(v3_1s)) ** -0.5,
    }

    # Bisection on N_S = 2 (no sub-step Jacobi theta_3 discretization!)
    th_ns2 = {
        "eta_LF_2_sym": bisect_threshold(lambda e: eval_form1_pair(e, e, N_S=2)["S2_num"], 0.8, 2.0, 2.0),
        "eta_B_2_1sided": bisect_threshold(lambda e: eval_form1_pair(20.0, e, N_S=2)["S2_num"], 0.5, 1.5, 2.0),
        "eta_LF_3_sym": bisect_threshold(lambda e: eval_form1_pair(e, e, N_S=2)["S3_num"], 0.8, 2.0, 4.0),
        "eta_B_3_1sided": bisect_threshold(lambda e: eval_form1_pair(20.0, e, N_S=2)["S3_num"], 0.5, 1.5, 4.0),
    }
    th_ns2_rel_errs = {k: abs(th_ns2[k] - th_an[k]) / th_an[k] for k in th_an}
    max_th_rel_err_ns2 = max(th_ns2_rel_errs.values())

    # Document Jacobi theta_3 discrete drift on N_S = 1 explicitly
    th_ns1_nom = {
        "eta_LF_2_sym": bisect_threshold(lambda e: eval_form1_pair(e, e, N_S=1)["S2_num"], 0.8, 2.0, 2.0),
        "eta_B_2_1sided": bisect_threshold(lambda e: eval_form1_pair(20.0, e, N_S=1)["S2_num"], 0.5, 1.5, 2.0),
        "eta_LF_3_sym": bisect_threshold(lambda e: eval_form1_pair(e, e, N_S=1)["S3_num"], 0.8, 2.0, 4.0),
        "eta_B_3_1sided": bisect_threshold(lambda e: eval_form1_pair(20.0, e, N_S=1)["S3_num"], 0.5, 1.5, 4.0),
    }
    th_ns1_actual = {
        "eta_LF_2_sym": make_gaussian_qrf(th_ns1_nom["eta_LF_2_sym"], N_S=1)[2],
        "eta_B_2_1sided": make_gaussian_qrf(th_ns1_nom["eta_B_2_1sided"], N_S=1)[2],
        "eta_LF_3_sym": make_gaussian_qrf(th_ns1_nom["eta_LF_3_sym"], N_S=1)[2],
        "eta_B_3_1sided": make_gaussian_qrf(th_ns1_nom["eta_B_3_1sided"], N_S=1)[2],
    }

    # 2D (eta_A, eta_B) phase diagram grid on N_S = 2
    eta_2d = np.linspace(0.6, 3.0, 17)
    exp1_phase2d = []
    for ea in eta_2d:
        for eb in eta_2d:
            r2d = eval_form1_pair(float(ea), float(eb), N_S=2)
            exp1_phase2d.append({
                "eta_A": float(ea), "eta_B": float(eb),
                "S2_num": r2d["S2_num"], "S3_num": r2d["S3_num"],
            })

    print(f"[Exp 1] Gaussian QRF dual-track: N_S=1 disc_err={max_disc_err_ns1:.2e}, "
          f"an_err(eta>=1.5): NS1={max_an_err_ge1p5_ns1:.3e}, NS2={max_an_err_ge1p5_ns2:.3e}")
    print(f"        N_S=2 thresholds: { {k: round(v, 4) for k, v in th_ns2.items()} } "
          f"(max rel err vs exact = {max_th_rel_err_ns2:.3%})")
    print(f"        N_S=1 Jacobi theta_3 drift at eta_B^(2)*: nom={th_ns1_nom['eta_B_2_1sided']:.4f}, "
          f"actual={th_ns1_actual['eta_B_2_1sided']:.4f} (continuum={th_an['eta_B_2_1sided']:.4f})")

    # Exp 2: Physical binomial spin-coherent states
    exp2 = run_exp2_binomial()
    print("[Exp 2] Binomial spin-coherent states (loophole-free vs post-selected):")
    for r in exp2[:5]:
        print(f"  N_F={r['N_F']:2d} (eta={r['eta_QRF']:.2f}, p_edge={r['p_edge']:.4f}): "
              f"S2_LF={r['S2_loophole_free']:.4f}, S3_LF(full/bulk)={r['S3_loophole_free_full']:.4f}/{r['S3_loophole_free_bulk']:.4f}, "
              f"S2_post={r['S2_postselected_loophole']:.4f}")

    # Exp 3: Form II local additive collective exchange
    exp3, max_comm_f2 = run_exp3_form2()
    s2_f2 = [r["S2_maj"] for r in exp3]
    s3_f2 = [r["S3_maj"] for r in exp3]
    f2_monotone = all(s2_f2[i + 1] > s2_f2[i] for i in range(len(s2_f2) - 1)) and \
                  all(s3_f2[i + 1] > s3_f2[i] for i in range(len(s3_f2) - 1))
    print(f"[Exp 3] Form II (N_R=4, ||[H_II,H_0]||={max_comm_f2:.1e}): "
          f"S2_maj={[round(x, 3) for x in s2_f2]}, S3_maj={[round(x, 3) for x in s3_f2]}")

    # ------------------------------------------------------------------
    # Kill Criteria (KC-21A)
    # ------------------------------------------------------------------
    r_nf2 = next(r for r in exp2 if r["N_F"] == 2)
    kc = {
        "kc_21a_bilab_factorization_err": bool(exp0["max_abs_err"] <= 1e-14),
        "kc_21a_gaussian_closed_form": bool(
            max_disc_err_ns1 <= 1e-14
            and max_an_err_ge1p5_ns1 <= 5e-3
            and max_an_err_ge1p5_ns2 <= 5e-3
        ),
        "kc_21a_critical_thresholds": bool(max_th_rel_err_ns2 <= 0.01),
        "kc_21a_binomial_nf2_separation": bool(
            r_nf2["S2_loophole_free"] > 2.0 and r_nf2["S3_loophole_free_full"] < 4.0
        ),
        "kc_21a_form2_violation": bool(
            f2_monotone and s2_f2[-1] > 2.0 and s3_f2[-1] > 4.0 and max_comm_f2 <= 1e-13
        ),
    }
    kc["ALL_PASS"] = all(kc.values())

    output = {
        "stage": "21A",
        "title": "Conservation-Law QRF Phase Transition of Local Friendliness",
        "elapsed_sec": round(time.time() - t0, 3),
        "summary": {
            "bilab_64d_max_abs_err": exp0["max_abs_err"],
            "ns1_max_disc_err": max_disc_err_ns1,
            "ns1_max_an_err_ge1p5": max_an_err_ge1p5_ns1,
            "ns2_max_an_err_ge1p5": max_an_err_ge1p5_ns2,
            "thresholds_analytic": th_an,
            "thresholds_ns2_numeric": th_ns2,
            "thresholds_ns2_rel_errs": th_ns2_rel_errs,
            "thresholds_ns1_jacobi_drift_nom": th_ns1_nom,
            "thresholds_ns1_jacobi_drift_actual": th_ns1_actual,
            "binomial_NF2_S2": r_nf2["S2_loophole_free"],
            "binomial_NF2_S3_full": r_nf2["S3_loophole_free_full"],
            "binomial_NF2_S3_bulk": r_nf2["S3_loophole_free_bulk"],
            "form2_NF64_S2_maj": exp3[-1]["S2_maj"],
            "form2_NF64_S3_maj": exp3[-1]["S3_maj"],
            "form2_comm_H0": max_comm_f2,
        },
        "kill_criteria": kc,
        "exp0_bilab_64d_crosscheck": exp0,
        "exp1_ns1_sym": exp1_ns1_sym,
        "exp1_ns2_sym": exp1_ns2_sym,
        "exp1_ns1_1sided": exp1_ns1_1s,
        "exp1_ns2_1sided": exp1_ns2_1s,
        "exp1_phase2d_ns2": exp1_phase2d,
        "exp2_binomial_spin_coherent": exp2,
        "exp3_form2_local_additive": exp3,
    }

    out_name = "stage21a_qrf_lf_transition.json" if kc["ALL_PASS"] else "stage21a_qrf_lf_transition_v1_failed.json"
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("-" * 78)
    print(f"KC-21A Results: {kc}")
    print(f"Saved: {out_path} ({output['elapsed_sec']}s)")
    print("=" * 78)
    if not kc["ALL_PASS"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
