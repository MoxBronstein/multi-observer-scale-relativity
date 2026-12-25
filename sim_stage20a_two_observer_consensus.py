"""
Stage 20A: Two-Observer Consensus under Global U(1) Conservation
================================================================
Exact numerical verification of Theorem 20A (Shared vs Independent Local QRFs,
weakest-observer bottleneck, relative phase theta_12 modulation, and Form II
local additive collective exchange) from:
    papers/multi_observer/stage20_multi_observer_scale_relativity_draft.md

Kill Criteria (KC-20A, strictly enforced; failed JSON preserved as *_v1_failed.json):
  - kc_indep_gaussian_rel_err   : max relative error vs closed form <= 5e-3 (eta_1, eta_2 >= 3)
  - kc_theta12_rel_err          : max absolute error of theta_12 modulation <= 5e-3
  - kc_shared_qrf_cond_disagree : max shared-QRF non-kernel P_disagree^(cond) <= 1e-14 (all N_F >= 1)
  - kc_form2_bottleneck_monotone: Form II monotonic decay in eta_eff + weakest-observer saturation
  - kc_free_energy_cons         : max |Delta <H_0>| <= 1e-13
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
OUT_DIR = os.path.join(BASE_DIR, "results_stage20")
os.makedirs(OUT_DIR, exist_ok=True)

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
SP = np.array([[0, 1], [0, 0]], dtype=complex)  # |0><1|
SM = np.array([[0, 0], [1, 0]], dtype=complex)  # |1><0|


def kron_list(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def make_gaussian_qrf_packet(eta, theta=0.0, j_mult=4.0, j_min=12):
    """Normalized Gaussian packet on m in {-J, ..., +J} with target eta = 2*Delta_L."""
    delta_L = 0.5 * eta
    J = max(int(j_min), int(math.ceil(j_mult * delta_L)))
    m_vals = np.arange(-J, J + 1, dtype=float)
    amp = np.exp(-(m_vals ** 2) / (4.0 * delta_L ** 2))
    c = amp * np.exp(-1j * m_vals * theta)
    c /= np.linalg.norm(c)
    var_L = float(np.sum((m_vals ** 2) * (np.abs(c) ** 2)) - (np.sum(m_vals * (np.abs(c) ** 2))) ** 2)
    eta_actual = 2.0 * math.sqrt(max(var_L, 0.0))
    return J, m_vals, c, eta_actual


def make_binomial_qrf_packet(N_F, theta=0.0):
    """Exact Dicke-sector representation of spin-coherent |+_x>^{otimes N_F} rotated by theta."""
    J = 0.5 * N_F
    m_vals = np.arange(-J, J + 1, 1.0, dtype=float)
    k_vals = np.arange(0, N_F + 1, dtype=int)
    # log binomial coeff / 2^N_F
    log_fact = np.array([math.lgamma(n + 1) for n in range(N_F + 1)])
    log_prob = log_fact[N_F] - log_fact[k_vals] - log_fact[N_F - k_vals] - N_F * math.log(2.0)
    amp = np.exp(0.5 * log_prob)
    c = amp * np.exp(-1j * m_vals * theta)
    c /= np.linalg.norm(c)
    eta_actual = math.sqrt(float(N_F))
    return J, m_vals, c, eta_actual


def apply_form1_projector(psi_tensor, axis, outcome):
    """
    Exact action of Form I eigenprojector Pi_a^(outcome) on psi_tensor of shape (2, ...).
    axis: which tensor axis corresponds to F_a (1 for F_1, 2 for F_2, or 1 for shared F).
    outcome: +1, -1, or 0.
    Recall:
      A_rel = |0><1|_S x E^- + |1><0|_S x E^+
      In index order idx=0..d-1 corresponding to m=-J..+J:
        (E^- v)[idx] = v[idx+1] for idx <= d-2, and 0 for idx = d-1 (m=+J)
        (E^+ v)[idx] = v[idx-1] for idx >= 1,   and 0 for idx = 0   (m=-J)
      Kernel Pi^(0): |0>_S |m=+J> (idx=d-1) and |1>_S |m=-J> (idx=0).
    """
    # Move target F axis to position 1 so shape is (2, d_F, rest...)
    arr = np.moveaxis(psi_tensor, axis, 1)
    d_F = arr.shape[1]
    out = np.zeros_like(arr)

    if outcome == 0:
        out[0, d_F - 1] = arr[0, d_F - 1]
        out[1, 0] = arr[1, 0]
    else:
        # Bulk projection:
        # |0> bulk is idx=0..d_F-2, |1> bulk is idx=1..d_F-1
        # A_rel |0, idx> = |1, idx+1> (for idx=0..d_F-2)
        # A_rel |1, idx> = |0, idx-1> (for idx=1..d_F-1)
        sgn = 1.0 if outcome > 0 else -1.0
        # For |0, idx> (idx=0..d_F-2): 0.5*(arr[0, idx] + sgn * arr[1, idx+1])
        out[0, : d_F - 1] = 0.5 * (arr[0, : d_F - 1] + sgn * arr[1, 1:])
        # For |1, idx> (idx=1..d_F-1): 0.5*(arr[1, idx] + sgn * arr[0, idx-1])
        out[1, 1:] = 0.5 * (arr[1, 1:] + sgn * arr[0, : d_F - 1])

    return np.moveaxis(out, 1, axis)


def eval_indep_form1(psi_S, c1, c2):
    """Exact sequential Form I branch probabilities for independent F_1, F_2."""
    psi0 = np.einsum("s,i,j->sij", psi_S, c1, c2)
    probs = {}
    for r1 in (+1, -1, 0):
        psi1 = apply_form1_projector(psi0, axis=1, outcome=r1)
        for r2 in (+1, -1, 0):
            psi2 = apply_form1_projector(psi1, axis=2, outcome=r2)
            probs[(r1, r2)] = float(np.vdot(psi2, psi2).real)

    p_bulk = probs[(+1, +1)] + probs[(-1, -1)] + probs[(+1, -1)] + probs[(-1, +1)]
    p_dis_raw = probs[(+1, -1)] + probs[(-1, +1)]
    p_dis_cond = p_dis_raw / p_bulk if p_bulk > 0 else 0.0

    # Exact finite-J analytical check from Theorem 20A(1)
    p_edge_1 = float(0.5 * (abs(c1[0]) ** 2 + abs(c1[-1]) ** 2))
    p_edge_2 = float(0.5 * (abs(c2[0]) ** 2 + abs(c2[-1]) ** 2))
    O1 = complex(np.vdot(c1[1:], c1[:-1]))
    O1_tilde = complex(np.vdot(c1[1:-1], c1[:-2]))
    O2 = complex(np.vdot(c2[1:], c2[:-1]))
    p_bulk_an = (1.0 - p_edge_1) * (1.0 - p_edge_2)
    p_dis_cond_finiteJ = 0.5 * (1.0 - float(np.real(O1_tilde * np.conj(O2))) / p_bulk_an)

    return {
        "P_bulk": p_bulk,
        "P_disagree_raw": p_dis_raw,
        "P_disagree_cond": p_dis_cond,
        "P_disagree_cond_finiteJ_exact": p_dis_cond_finiteJ,
        "finiteJ_identity_err": abs(p_dis_cond - p_dis_cond_finiteJ),
        "p_edge_1": p_edge_1,
        "p_edge_2": p_edge_2,
        "prob_sum": sum(probs.values()),
    }


def eval_shared_form1(psi_S, c):
    """Exact sequential Form I branch probabilities for shared F_1 === F_2 === F."""
    psi0 = np.einsum("s,i->si", psi_S, c)
    probs = {}
    for r1 in (+1, -1, 0):
        psi1 = apply_form1_projector(psi0, axis=1, outcome=r1)
        for r2 in (+1, -1, 0):
            psi2 = apply_form1_projector(psi1, axis=1, outcome=r2)
            probs[(r1, r2)] = float(np.vdot(psi2, psi2).real)

    p_bulk = probs[(+1, +1)] + probs[(-1, -1)] + probs[(+1, -1)] + probs[(-1, +1)]
    p_dis_raw = probs[(+1, -1)] + probs[(-1, +1)]
    p_dis_cond = p_dis_raw / p_bulk if p_bulk > 0 else 0.0
    p_edge = float(abs(psi_S[0]) ** 2 * abs(c[-1]) ** 2 + abs(psi_S[1]) ** 2 * abs(c[0]) ** 2)
    return {
        "P_bulk": p_bulk,
        "P_edge_exact": p_edge,
        "P_disagree_raw": p_dis_raw,
        "P_disagree_cond": p_dis_cond,
        "prob_sum": sum(probs.values()),
    }


def build_register_ops(N_R):
    d_R = 2 ** N_R
    G_R = np.zeros((d_R, d_R), dtype=complex)
    M_R = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        ox = [I2] * N_R
        ox[a] = SX
        G_R += 0.5 * kron_list(ox)
        oz = [I2] * N_R
        oz[a] = SZ
        M_R += kron_list(oz)
    plus_y = np.array([1.0, 1j], dtype=complex) / math.sqrt(2.0)
    ready = plus_y
    for _ in range(N_R - 1):
        ready = np.kron(ready, plus_y)
    neel_p = np.zeros(d_R, dtype=complex)
    neel_p[0] = 1.0
    neel_m = np.zeros(d_R, dtype=complex)
    neel_m[-1] = 1.0
    return G_R, M_R, ready, neel_p, neel_m


def full_register_crosscheck_and_energy():
    """
    Explicit full-Hilbert-space unitary evolution U_2 U_1 on S x F1 x F2 x R1 x R2
    at N_R1 = N_R2 = 2, verifying:
      (i)  free-energy conservation |Delta <H_0>| == 0 to machine precision,
      (ii) exact match with branch projector probability,
      (iii) Trap-4 shared-QRF N_F=1 computational-basis overlap tail p_edge * 2^{-(N_R1+N_R2)}.
    """
    # 1) Independent check at small J1=J2=3 (eta=1.5), N_R1=N_R2=2
    N_R = 2
    G_R, M_R, ready, neel_p, neel_m = build_register_ops(N_R)
    d_R = 2 ** N_R
    # Diagonalize G_R once: eigenvalues in {-1, 0, +1}
    g_vals, g_vecs = np.linalg.eigh(G_R)
    w_ready = g_vecs.conj().T @ ready  # coefficients in G_R eigenbasis

    # Build A_rel on S x F for small J=6 (d_F=13, eta=3.0 -> delta_L=1.5)
    J1, m1, c1, eta1 = make_gaussian_qrf_packet(3.0, j_mult=4.0, j_min=6)
    J2, m2, c2, eta2 = make_gaussian_qrf_packet(4.0, j_mult=4.0, j_min=8)
    d1, d2 = len(c1), len(c2)

    def build_A_rel_dense(d_F):
        Ep = np.zeros((d_F, d_F), dtype=complex)
        for idx in range(d_F - 1):
            Ep[idx + 1, idx] = 1.0
        Em = Ep.conj().T
        return np.kron(SP, Em) + np.kron(SM, Ep)

    A1 = build_A_rel_dense(d1)
    A2 = build_A_rel_dense(d2)
    L_S = 0.5 * SZ
    H0_1 = np.kron(L_S, np.eye(d1)) + np.kron(I2, np.diag(m1))
    H0_2 = np.kron(L_S, np.eye(d2)) + np.kron(I2, np.diag(m2))
    comm_H0_form1 = float(np.linalg.norm(A1 @ H0_1 - H0_1 @ A1))

    # Full sequential unitary via G_R eigenbasis (exact!)
    psi_S = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    # Initial energy <H_0> = <L_S> + <L_F1> + <L_F2> (L_R === 0 in DFS)
    E0_init = float(
        np.real(np.vdot(psi_S, L_S @ psi_S))
        + np.sum(m1 * np.abs(c1) ** 2)
        + np.sum(m2 * np.abs(c2) ** 2)
    )

    # Precompute U_a(mu) = exp(-i * (pi/2) * mu * A_a) on S x F_a
    U1_by_g = [expm(-1j * 0.5 * math.pi * gv * A1) for gv in g_vals]
    U2_by_g = [expm(-1j * 0.5 * math.pi * gv * A2) for gv in g_vals]

    # Step 1: evolve S x F1 x R1 (keep in G_R1 eigenbasis for speed)
    psi_SF1 = np.kron(psi_S, c1)
    # state1 shape: (2, d1, d_R)
    state1_eig = np.zeros((2, d1, d_R), dtype=complex)
    for k in range(d_R):
        state1_eig[:, :, k] = (w_ready[k] * (U1_by_g[k] @ psi_SF1)).reshape(2, d1)

    # Transform R1 back to comp basis
    state1 = np.tensordot(state1_eig, g_vecs, axes=([2], [1]))  # (2, d1, d_R_comp)

    # Step 2: evolve S x F2 x R2 for each (f1, r1) slice
    # Full final state shape: (2, d1, d_R, d2, d_R) -> 2*13*4*17*4 = 7072 elements!
    state2_eig = np.zeros((2, d1, d_R, d2, d_R), dtype=complex)
    for k2 in range(d_R):
        U2k = U2_by_g[k2].reshape(2, d2, 2, d2)
        # Contract U2k(s', j', s, j) * state1(s, i, r1) * c2(j) * w_ready[k2]
        # First contract over j: U2k_c2(s', j', s) = sum_j U2k(s', j', s, j) c2[j]
        U2k_c2 = np.tensordot(U2k, c2, axes=([3], [0]))  # (2, d2, 2)
        # Contract over s: (s', j', i, r1) -> transpose to (s', i, r1, j')
        tmp = np.tensordot(U2k_c2, state1, axes=([2], [0]))  # (2, d2, d1, d_R)
        state2_eig[:, :, :, :, k2] = w_ready[k2] * np.transpose(tmp, (0, 2, 3, 1))

    # Transform R2 back to comp basis: (2, d1, d_R1, d2, d_R2)
    state2 = np.tensordot(state2_eig, g_vecs, axes=([4], [1]))
    norm_final = float(np.vdot(state2, state2).real)

    # Compute final <H_0> = <L_S> + <L_F1> + <L_F2>
    prob_s = np.sum(np.abs(state2) ** 2, axis=(1, 2, 3, 4))
    prob_f1 = np.sum(np.abs(state2) ** 2, axis=(0, 2, 3, 4))
    prob_f2 = np.sum(np.abs(state2) ** 2, axis=(0, 1, 2, 4))
    E0_final = float(
        0.5 * (prob_s[0] - prob_s[1])
        + np.sum(m1 * prob_f1)
        + np.sum(m2 * prob_f2)
    )
    dE0_indep = abs(E0_final - E0_init)

    # Check Neel readout probabilities on R1, R2 (indices 0=Neel+, 3=Neel-)
    p_pp = float(np.sum(np.abs(state2[:, :, 0, :, 0]) ** 2))
    p_mm = float(np.sum(np.abs(state2[:, :, -1, :, -1]) ** 2))
    p_pm = float(np.sum(np.abs(state2[:, :, 0, :, -1]) ** 2))
    p_mp = float(np.sum(np.abs(state2[:, :, -1, :, 0]) ** 2))
    p_dis_fullreg = (p_pm + p_mp) / (p_pp + p_mm + p_pm + p_mp)
    branch_ref = eval_indep_form1(psi_S, c1, c2)

    # 2) Trap-4 audit: Shared QRF at N_F=1 (eta=1, p_edge=0.5), full register N_R=2 & N_R=4
    trap4_records = []
    J_sh, m_sh, c_sh, _ = make_binomial_qrf_packet(1)
    A_sh = build_A_rel_dense(2)
    for nr_test in (2, 4):
        Gr, _, rdy, _, _ = build_register_ops(nr_test)
        dr = 2 ** nr_test
        gv_r, gvec_r = np.linalg.eigh(Gr)
        wr = gvec_r.conj().T @ rdy
        U_sh_g = [expm(-1j * 0.5 * math.pi * gv * A_sh) for gv in gv_r]

        # Evolve S x F x R1 x R2
        psi_SF = np.kron(psi_S, c_sh)
        st1 = np.zeros((4, dr), dtype=complex)
        for k1 in range(dr):
            st1[:, k1] = wr[k1] * (U_sh_g[k1] @ psi_SF)
        st1_comp = st1 @ gvec_r.T  # (4, dr)

        st2 = np.zeros((4, dr, dr), dtype=complex)
        for k2 in range(dr):
            st2[:, :, k2] = wr[k2] * (U_sh_g[k2] @ st1_comp)
        st2_comp = np.tensordot(st2, gvec_r, axes=([2], [1]))  # (4, dr1, dr2)

        p_pm_raw = float(np.sum(np.abs(st2_comp[:, 0, -1]) ** 2) + np.sum(np.abs(st2_comp[:, -1, 0]) ** 2))
        p_pm_analytic_tail = 2.0 * 0.5 * (2.0 ** (-2 * nr_test))
        trap4_records.append({
            "N_R": nr_test,
            "raw_comp_basis_disagree": p_pm_raw,
            "analytic_edge_tail_2_pedge_2pow_minus2NR": p_pm_analytic_tail,
            "abs_err": abs(p_pm_raw - p_pm_analytic_tail),
        })

    return {
        "comm_H0_form1_norm": comm_H0_form1,
        "norm_final": norm_final,
        "E0_init": E0_init,
        "E0_final": E0_final,
        "dE0_indep": dE0_indep,
        "P_disagree_fullreg_NR2": p_dis_fullreg,
        "P_disagree_branch_ref": branch_ref["P_disagree_cond"],
        "fullreg_vs_branch_diff": abs(p_dis_fullreg - branch_ref["P_disagree_cond"]),
        "trap4_shared_NF1_comp_basis_tail": trap4_records,
    }


def build_dicke_J_ops(N_F):
    """Spin-J operators J_+, J_-, J_z on symmetric Dicke sector J = N_F/2 (dim N_F+1)."""
    J = 0.5 * N_F
    d = N_F + 1
    m_vals = np.arange(-J, J + 1, 1.0, dtype=float)
    Jp = np.zeros((d, d), dtype=complex)
    for idx in range(d - 1):
        m = m_vals[idx]
        Jp[idx + 1, idx] = math.sqrt(J * (J + 1.0) - m * (m + 1.0))
    Jm = Jp.conj().T
    Jz = np.diag(m_vals)
    return Jp, Jm, Jz


def eval_form2_pair(N_F1, N_F2, N_R=4, psi_S=None):
    """
    Exact two-observer Form II evolution using [G_Ra, H_int^II] == 0 block reduction.
    Zero approximation for any (N_F1, N_F2), N_R.
    """
    if psi_S is None:
        psi_S = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)

    G_R, M_R, ready, _, _ = build_register_ops(N_R)
    d_R = 2 ** N_R
    g_vals, g_vecs = np.linalg.eigh(G_R)
    w_ready = g_vecs.conj().T @ ready
    # M_R in G_R eigenbasis
    M_eig = g_vecs.conj().T @ M_R @ g_vecs
    # Majority sign operator: sign(M_R) in comp basis (+1 for M>0, -1 for M<0, 0 for M=0)
    m_diag = np.real(np.diag(M_R))
    sgn_M = np.diag(np.sign(m_diag)).astype(complex)
    sgn_M_eig = g_vecs.conj().T @ sgn_M @ g_vecs

    # Group unique eigenvalues of G_R so we only exponentiate N_R + 1 small matrices!
    def build_channel_blocks(N_F):
        Jp, Jm, Jz = build_dicke_J_ops(N_F)
        d_F = N_F + 1
        H_SF = np.kron(SP, Jm) + np.kron(SM, Jp)  # = S_x J_x + S_y J_y (using 2*SP = Sx+iSy -> SP Jm + SM Jp = 0.5*(Sx Jx + Sy Jy))
        # WAIT: Check exact Form II convention in manuscript_en.tex Eq. (8)!
        # sigma^+ = (sx + i sy)/2, J^- = Jx - i Jy
        # sigma^+ J^- + sigma^- J^+ = 0.5*(sx Jx + sy Jy) * 2? Let's check!
        # (sx+isy)(Jx-iJy)/2 + (sx-isy)(Jx+iJy)/2 = (sx Jx + sy Jy)!!
        # Wait: SP = [[0,1],[0,0]] = (SX + i*SY)/2.
        # Jp has <m+1|Jp|m> = sqrt(J(J+1)-m(m+1)), so Jp = Jx + i*Jy, Jm = Jx - i*Jy.
        # Compute SP x Jm + SM x Jp = [(SX+iSY)/2](Jx-iJy) + [(SX-iSY)/2](Jx+iJy) = SX x Jx + SY x Jy!
        # EXACT MATCH to Eq. (8) of manuscript_en.tex!
        # With theta_imp = g * <J_x> * tau = g * (N_F/2) * tau = pi/2 => g * tau = pi / N_F.
        _, _, c_F, _ = make_binomial_qrf_packet(N_F)
        # Verify <Jx> = N_F/2, Var(Jx) = 0, Var(Jy) = N_F/4
        Jx = 0.5 * (Jp + Jm)
        Jy = -0.5j * (Jp - Jm)
        mean_Jx = float(np.real(np.vdot(c_F, Jx @ c_F)))
        var_Jx = float(np.real(np.vdot(c_F, (Jx @ Jx) @ c_F)) - mean_Jx ** 2)
        var_Jy = float(np.real(np.vdot(c_F, (Jy @ Jy) @ c_F)))

        # Commutator with H0
        H0_SF = np.kron(0.5 * SZ, np.eye(d_F)) + np.kron(I2, Jz)
        comm_H0 = float(np.linalg.norm(H_SF @ H0_SF - H0_SF @ H_SF))

        # Unique rounded g_vals
        unique_g = np.unique(np.round(g_vals, 10))
        U_map = {}
        gt = math.pi / float(N_F)
        for ug in unique_g:
            U_full = expm(-1j * gt * ug * H_SF)  # (2*d_F, 2*d_F)
            # We only need action on |s>_S x |c_F>: shape (2, d_F, 2) -> (s_out, f_out, s_in)
            U_reshaped = U_full.reshape(2, d_F, 2, d_F)
            K = np.tensordot(U_reshaped, c_F, axes=([3], [0]))  # (2, d_F, 2)
            U_map[ug] = K
        K_list = [U_map[round(float(gv), 10)] for gv in g_vals]
        return K_list, comm_H0, mean_Jx, var_Jx, var_Jy

    K1_list, comm1, mean_Jx1, var_Jx1, var_Jy1 = build_channel_blocks(N_F1)
    K2_list, comm2, mean_Jx2, var_Jx2, var_Jy2 = build_channel_blocks(N_F2)

    # Step 1: exact reduced state rho_{S, R1} in (S, G_R1-eig) basis
    # For each k1 in 0..d_R-1, state1_k1(s, f1) = w_ready[k1] * sum_{s0} K1_list[k1][s, f1, s0] * psi_S[s0]
    d_F1 = N_F1 + 1
    psi1_k = np.zeros((d_R, 2, d_F1), dtype=complex)
    for k1 in range(d_R):
        psi1_k[k1] = w_ready[k1] * np.tensordot(K1_list[k1], psi_S, axes=([2], [0]))

    # Compute conditional 2x2 system matrices sigma_S(O_R1) = Tr_{R1, F1}[O_R1 |Psi1><Psi1|]
    # sigma_S[s, s'] = sum_{k, k'} O_eig[k', k] * sum_{f1} psi1_k[k, s, f1] * conj(psi1_k[k', s', f1])
    # First form Gram matrix G1[k, s, k', s'] = sum_{f1} psi1_k[k, s, f1] conj(psi1_k[k', s', f1])
    # Better: flatten (k, s) -> (d_R*2, d_F1)
    A_mat = psi1_k.reshape(d_R * 2, d_F1)
    rho_SR1 = (A_mat @ A_mat.conj().T).reshape(d_R, 2, d_R, 2)  # (k, s, k', s')

    sigma_S_I = np.einsum("ksms->sm", np.zeros((1, 1, 1, 1)))  # unused placeholder
    sigma_S_I = np.einsum("kskm->sm", rho_SR1)  # trace over k == k'
    sigma_S_M1 = np.einsum("lk,kslm->sm", M_eig, rho_SR1)
    sigma_S_sgn1 = np.einsum("lk,kslm->sm", sgn_M_eig, rho_SR1)

    # Step 2: apply O_2 channel to any 2x2 operator X_S and evaluate Tr_{S, F2, R2}[O_R2 * E_2(X_S)]
    # E_2(X_S) traced over S, F2 gives R2 operator (in G_R2-eig basis):
    # R2_op[k2, l2] = w_ready[k2] * conj(w_ready[l2]) * sum_{s, f2, a, b} K2[k2][s,f2,a] X_S[a,b] conj(K2[l2][s,f2,b])
    # Precompute transfer tensor T2[k2, l2, a, b] = w[k2] w[l2]* sum_{s, f2} K2[k2][s,f2,a] conj(K2[l2][s,f2,b])
    # Actually we only have N_R+1 distinct K2 matrices! Even directly, d_R=16 is tiny.
    # Better: flatten K2[k2] as (2*d_F2, 2) -> M_k2, then C_{k2,l2}[a,b] = (M_k2^T ... ) = (M_l2^\dagger M_k2)^T
    # Let's do it directly cleanly with einsum on unique g_vals!
    d_F2 = N_F2 + 1
    K2_arr = np.array([w_ready[k] * K2_list[k] for k in range(d_R)])  # (d_R, 2, d_F2, 2)
    # T2[k, l, a, b] = sum_{s, f} K2_arr[k, s, f, a] * conj(K2_arr[l, s, f, b])
    K2_flat = K2_arr.reshape(d_R, 2 * d_F2, 2)

    def eval_O2_expect(X_S, O2_eig):
        # Compute Tr(O2_eig * R2_op) = sum_{k, l} O2_eig[l, k] * R2_op[k, l]
        # R2_op[k, l] = sum_{s,f,a,b} K2_flat[k, sf, a] X_S[a, b] conj(K2_flat[l, sf, b])
        # Let Y[k, sf, b] = sum_a K2_flat[k, sf, a] X_S[a, b]
        Y = np.einsum("kqa,ab->kqb", K2_flat, X_S)  # (d_R, 2*d_F2, 2)
        # R2_op[k, l] = sum_{q, b} Y[k, q, b] * conj(K2_flat[l, q, b])
        R2_op = np.tensordot(Y, K2_flat.conj(), axes=([1, 2], [1, 2]))  # (d_R, d_R)
        return float(np.real(np.trace(O2_eig @ R2_op)))

    tr_check = eval_O2_expect(sigma_S_I, np.eye(d_R, dtype=complex))
    corr_M1M2 = eval_O2_expect(sigma_S_M1, M_eig) / (N_R * N_R)
    corr_sgn = eval_O2_expect(sigma_S_sgn1, sgn_M_eig)
    # Normalization for non-zero sgn sectors
    p_nz1 = float(np.real(np.trace(np.einsum("lk,kslm->sm", sgn_M_eig @ sgn_M_eig, rho_SR1))))
    p_nz12 = eval_O2_expect(np.einsum("lk,kslm->sm", sgn_M_eig @ sgn_M_eig, rho_SR1), sgn_M_eig @ sgn_M_eig)

    p_dis_mag = 0.5 * (1.0 - corr_M1M2)
    p_dis_sgn_cond = 0.5 * (1.0 - corr_sgn / p_nz12) if p_nz12 > 1e-12 else 0.5
    eta1, eta2 = math.sqrt(float(N_F1)), math.sqrt(float(N_F2))
    eta_eff = 1.0 / math.sqrt(eta1 ** -2 + eta2 ** -2)

    return {
        "N_F1": N_F1,
        "N_F2": N_F2,
        "eta_1": eta1,
        "eta_2": eta2,
        "eta_eff": eta_eff,
        "trace_check": tr_check,
        "comm_H0_max": max(comm1, comm2),
        "var_Jx_max": max(abs(var_Jx1), abs(var_Jx2)),
        "transverse_rel_var_sum": var_Jy1 / (mean_Jx1 ** 2) + var_Jy2 / (mean_Jx2 ** 2),
        "corr_M1M2_norm": corr_M1M2,
        "P_disagree_mag": p_dis_mag,
        "P_disagree_sgn_cond": p_dis_sgn_cond,
        "P_nz12": p_nz12,
    }


def main():
    t0 = time.time()
    print("=" * 78)
    print("Stage 20A: Two-Observer Consensus under Global U(1) Conservation")
    print("=" * 78)

    psi_plus_x = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    psi_zero = np.array([1.0, 0.0], dtype=complex)
    psi_plus_y = np.array([1.0, 1j], dtype=complex) / math.sqrt(2.0)
    psi_gen = np.array([math.sqrt(0.7), 1j * math.sqrt(0.3)], dtype=complex)

    # ------------------------------------------------------------------
    # Exp 1: Independent aligned Gaussian QRFs (2D grid + 1D bottleneck)
    # ------------------------------------------------------------------
    eta_grid = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
    exp1_grid = []
    max_rel_err_ge3 = 0.0
    max_finiteJ_err = 0.0
    max_state_indep_diff = 0.0

    # Precompute Gaussian packets
    packets = {eta: make_gaussian_qrf_packet(eta, theta=0.0, j_mult=4.0, j_min=12) for eta in eta_grid}

    for eta1 in eta_grid:
        _, _, c1, eta1_act = packets[eta1]
        for eta2 in eta_grid:
            _, _, c2, eta2_act = packets[eta2]
            res = eval_indep_form1(psi_plus_x, c1, c2)
            eta_eff = 1.0 / math.sqrt(eta1 ** -2 + eta2 ** -2)
            p_an = 0.5 * (1.0 - math.exp(-0.5 * (eta1 ** -2 + eta2 ** -2)))
            rel_err = abs(res["P_disagree_cond"] - p_an) / p_an
            if eta1 >= 3.0 and eta2 >= 3.0:
                max_rel_err_ge3 = max(max_rel_err_ge3, rel_err)
            max_finiteJ_err = max(max_finiteJ_err, res["finiteJ_identity_err"])
            exp1_grid.append({
                "eta_1": eta1,
                "eta_2": eta2,
                "eta_1_actual": eta1_act,
                "eta_2_actual": eta2_act,
                "eta_eff": eta_eff,
                "P_disagree_cond": res["P_disagree_cond"],
                "P_disagree_analytic": p_an,
                "rel_err": rel_err,
                "finiteJ_identity_err": res["finiteJ_identity_err"],
                "P_bulk": res["P_bulk"],
            })

    # State-independence & order-swap check at (eta1, eta2) = (3.0, 6.0)
    _, _, c3, _ = packets[3.0]
    _, _, c6, _ = packets[6.0]
    ref_val = eval_indep_form1(psi_plus_x, c3, c6)["P_disagree_cond"]
    for st in (psi_zero, psi_plus_y, psi_gen):
        v = eval_indep_form1(st, c3, c6)["P_disagree_cond"]
        max_state_indep_diff = max(max_state_indep_diff, abs(v - ref_val))
    order_swap_diff = abs(eval_indep_form1(psi_plus_x, c6, c3)["P_disagree_cond"] - ref_val)

    # Weakest-observer bottleneck 1D slice: fix eta_1 = 3.0, sweep eta_2
    eta2_slice = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
    exp1_bottleneck = []
    for eta2 in eta2_slice:
        _, _, c2s, _ = make_gaussian_qrf_packet(eta2, theta=0.0, j_mult=4.0, j_min=12)
        res = eval_indep_form1(psi_plus_x, c3, c2s)
        p_an = 0.5 * (1.0 - math.exp(-0.5 * (3.0 ** -2 + eta2 ** -2)))
        p_floor = 0.5 * (1.0 - math.exp(-0.5 * (3.0 ** -2)))
        exp1_bottleneck.append({
            "eta_1": 3.0,
            "eta_2": eta2,
            "eta_eff": 1.0 / math.sqrt(3.0 ** -2 + eta2 ** -2),
            "P_disagree_cond": res["P_disagree_cond"],
            "P_disagree_analytic": p_an,
            "weakest_floor_P_err_eta1": p_floor,
            "rel_err": abs(res["P_disagree_cond"] - p_an) / p_an,
        })

    print(f"[Exp 1] Indep Gaussian QRFs: max_rel_err (eta>=3) = {max_rel_err_ge3:.3e}, "
          f"finiteJ_id_err = {max_finiteJ_err:.3e}, state_indep_diff = {max_state_indep_diff:.3e}, "
          f"order_swap_diff = {order_swap_diff:.3e}")

    # ------------------------------------------------------------------
    # Exp 2: Relative phase misalignment theta_12 modulation
    # ------------------------------------------------------------------
    exp2_theta = []
    max_theta_abs_err = 0.0
    _, _, c_th1, _ = make_gaussian_qrf_packet(4.0, theta=0.0, j_mult=4.0, j_min=12)
    for k in range(13):
        theta12 = k * math.pi / 12.0
        _, _, c_th2, _ = make_gaussian_qrf_packet(6.0, theta=theta12, j_mult=4.0, j_min=12)
        res = eval_indep_form1(psi_plus_x, c_th1, c_th2)
        p_an = 0.5 * (1.0 - math.cos(theta12) * math.exp(-0.5 * (4.0 ** -2 + 6.0 ** -2)))
        abs_err = abs(res["P_disagree_cond"] - p_an)
        max_theta_abs_err = max(max_theta_abs_err, abs_err)
        exp2_theta.append({
            "theta_12_rad": theta12,
            "theta_12_over_pi": k / 12.0,
            "P_disagree_cond": res["P_disagree_cond"],
            "P_disagree_analytic": p_an,
            "abs_err": abs_err,
        })
    print(f"[Exp 2] Phase theta_12 modulation (eta1=4, eta2=6): max_abs_err = {max_theta_abs_err:.3e}")

    # ------------------------------------------------------------------
    # Exp 3: Shared QRF (F_1 === F_2 === F) across N_F = 1..32
    # ------------------------------------------------------------------
    exp3_shared = []
    max_shared_disagree = 0.0
    for N_F in (1, 2, 4, 8, 16, 32):
        _, _, c_sh, eta_sh = make_binomial_qrf_packet(N_F)
        row_max_dis = 0.0
        for st in (psi_plus_x, psi_zero, psi_plus_y, psi_gen):
            r_sh = eval_shared_form1(st, c_sh)
            row_max_dis = max(row_max_dis, r_sh["P_disagree_cond"])
        r_px = eval_shared_form1(psi_plus_x, c_sh)
        max_shared_disagree = max(max_shared_disagree, row_max_dis)
        exp3_shared.append({
            "N_F": N_F,
            "eta_QRF": eta_sh,
            "P_bulk": r_px["P_bulk"],
            "p_edge": r_px["P_edge_exact"],
            "P_disagree_cond_max_over_states": row_max_dis,
        })
    print(f"[Exp 3] Shared QRF (N_F=1..32): max P_disagree_cond = {max_shared_disagree:.3e} "
          f"(at N_F=1: eta=1, P_bulk={exp3_shared[0]['P_bulk']:.4f})")

    # ------------------------------------------------------------------
    # Full-register cross-check, energy conservation, and Trap-4 audit
    # ------------------------------------------------------------------
    full_chk = full_register_crosscheck_and_energy()
    print(f"[FullReg] |Delta <H_0>| = {full_chk['dE0_indep']:.3e}, "
          f"||[A1, H0]|| = {full_chk['comm_H0_form1_norm']:.3e}, "
          f"fullreg vs branch diff = {full_chk['fullreg_vs_branch_diff']:.3e}")
    for t4 in full_chk["trap4_shared_NF1_comp_basis_tail"]:
        print(f"  [Trap-4] Shared N_F=1, N_R={t4['N_R']}: comp-basis raw = {t4['raw_comp_basis_disagree']:.6f}, "
              f"analytic 2*p_edge*2^(-2N_R) = {t4['analytic_edge_tail_2_pedge_2pow_minus2NR']:.6f}, err = {t4['abs_err']:.2e}")

    # ------------------------------------------------------------------
    # Exp 4: Form II unnormalized local additive collective exchange
    # ------------------------------------------------------------------
    nf_list = [4, 8, 16, 32, 64]
    exp4_diag = []
    for nf in nf_list:
        exp4_diag.append(eval_form2_pair(nf, nf, N_R=4, psi_S=psi_plus_x))

    exp4_bottleneck = []
    for nf2 in nf_list:
        exp4_bottleneck.append(eval_form2_pair(8, nf2, N_R=4, psi_S=psi_plus_x))

    # Check monotonicity on diagonal and bottleneck saturation
    diag_mag = [r["P_disagree_mag"] for r in exp4_diag]
    diag_sgn = [r["P_disagree_sgn_cond"] for r in exp4_diag]
    diag_eta = [r["eta_eff"] for r in exp4_diag]
    diag_monotone = all(diag_mag[i + 1] < diag_mag[i] for i in range(len(diag_mag) - 1)) and \
                    all(diag_sgn[i + 1] < diag_sgn[i] for i in range(len(diag_sgn) - 1))

    # Log-log slope on diagonal (NF=8..64)
    slope_mag = float(np.polyfit(np.log(diag_eta[1:]), np.log(diag_mag[1:]), 1)[0])
    slope_sgn = float(np.polyfit(np.log(diag_eta[1:]), np.log(diag_sgn[1:]), 1)[0])

    # Weakest-observer saturation: fix N_F1 = 8, sweep N_F2 = 4 -> 64
    bn_mag = [r["P_disagree_mag"] for r in exp4_bottleneck]
    bn_monotone = all(bn_mag[i + 1] < bn_mag[i] for i in range(len(bn_mag) - 1))
    # Compare N_F2=64 (with N_F1=8) vs N_F1=N_F2=64: must remain stuck above 3x the (64,64) value!
    bn_sat_ratio = exp4_bottleneck[-1]["P_disagree_mag"] / exp4_diag[-1]["P_disagree_mag"]
    max_comm_form2 = max(r["comm_H0_max"] for r in exp4_diag + exp4_bottleneck)

    print(f"[Exp 4] Form II (N_R=4): diag P_dis_mag = {[round(x, 4) for x in diag_mag]}, "
          f"slope_mag = {slope_mag:.2f}, slope_sgn = {slope_sgn:.2f}")
    print(f"        Form II bottleneck (N_F1=8, N_F2=4..64): P_dis_mag = {[round(x, 4) for x in bn_mag]}, "
          f"(8,64)/(64,64) = {bn_sat_ratio:.2f}x, ||[H_II, H_0]|| = {max_comm_form2:.2e}")

    # ------------------------------------------------------------------
    # Kill Criteria (KC-20A)
    # ------------------------------------------------------------------
    kc = {
        "kc_indep_gaussian_rel_err": bool(max_rel_err_ge3 <= 5e-3),
        "kc_theta12_rel_err": bool(max_theta_abs_err <= 5e-3),
        "kc_shared_qrf_cond_disagree": bool(max_shared_disagree <= 1e-14),
        "kc_form2_bottleneck_monotone": bool(diag_monotone and bn_monotone and bn_sat_ratio > 3.0),
        "kc_free_energy_cons": bool(full_chk["dE0_indep"] <= 1e-13 and full_chk["comm_H0_form1_norm"] <= 1e-13 and max_comm_form2 <= 1e-13),
    }
    kc["ALL_PASS"] = all(kc.values())

    output = {
        "stage": "20A",
        "title": "Two-Observer Consensus under Global U(1) Conservation",
        "elapsed_sec": round(time.time() - t0, 3),
        "summary": {
            "max_indep_gaussian_rel_err_ge3": max_rel_err_ge3,
            "max_finiteJ_identity_err": max_finiteJ_err,
            "max_state_indep_diff": max_state_indep_diff,
            "order_swap_diff_3_6": order_swap_diff,
            "max_theta12_abs_err": max_theta_abs_err,
            "max_shared_qrf_cond_disagree": max_shared_disagree,
            "dE0_indep_fullreg": full_chk["dE0_indep"],
            "form2_diag_slope_mag": slope_mag,
            "form2_diag_slope_sgn": slope_sgn,
            "form2_bottleneck_ratio_8_64_vs_64_64": bn_sat_ratio,
        },
        "kill_criteria": kc,
        "exp1_indep_grid": exp1_grid,
        "exp1_bottleneck_slice": exp1_bottleneck,
        "exp2_theta12_modulation": exp2_theta,
        "exp3_shared_qrf": exp3_shared,
        "full_register_crosscheck": full_chk,
        "exp4_form2_diagonal": exp4_diag,
        "exp4_form2_bottleneck": exp4_bottleneck,
    }

    out_name = "stage20a_two_observer_consensus.json" if kc["ALL_PASS"] else "stage20a_two_observer_consensus_v1_failed.json"
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("-" * 78)
    print(f"KC-20A Results: {kc}")
    print(f"Saved: {out_path} ({output['elapsed_sec']}s)")
    print("=" * 78)
    if not kc["ALL_PASS"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
