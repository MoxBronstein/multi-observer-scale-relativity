"""
Stage 20B (v3): Closed-Lab Finite-Resource Wigner's Friend
==========================================================
Exact dual-2240-dim multistep sparse Krylov verification of Lemma 20B-1 and
Theorem 20B (upward unlocking step barrier T_unlatch, linear bandwidth threshold,
three-regime phase diagram on (kappa_1, Omega_{C,W}), strict-Z2 accidental
disentanglement contrast, finite-dim Haar floor audit, and N_R = 2..7 exponential
Loschmidt-echo scaling) from:
    papers/multi_observer/stage20_multi_observer_scale_relativity_draft.md

Note: Original failure archives `stage20b_wigner_clock_reversal_v1_failed.json`
and `stage20b_wigner_clock_reversal_v2_failed.json` are preserved untouched.

Kill Criteria (KC-20B, strictly enforced):
  - kc_unlatch_step_exact_err   : single-frequency upward step max abs err <= 1e-13
  - kc_three_regime_coexistence : coexistence window (Omega=32, kappa in [0.25,0.50])
                                  simultaneously has I_3^(F) > 0.25 and V_W^(loc) > 0.40
  - kc_scrambling_collapse      : (a) N_R=4 kappa_1=0: I_3^(F) < -0.40, multi-time mean
                                      and 5-seed mean <= 1.35 * E_Haar(16) (~0.3015),
                                      and suppression vs coexistence peak & strict-Z2 >= 3.5x;
                                  (b) exp3b N_R=2..7 (15-seed x 11-time Loschmidt echo):
                                      strictly monotonic decay across N_R=2..7,
                                      asymptotic exponents alpha on N_R=3..7 and N_R=4..7
                                      both in [0.40, 0.60], N_R=4..7 all within
                                      0.80 <= V_LE_mean/E_Haar <= 1.25, and N_R=7 mean < 0.10.
  - kc_reflection_collapse      : reflection zone (Pi_unlatch > 1, kappa=1.60)
                                  has T_{|M|=N_R}^(W) < 0.05, V_W^(loc) < 0.15, I_3^(F) > 0.40
  - kc_unitarity_energy         : norm err <= 1e-12 and |Delta E_W| <= 1e-11
"""

import json
import math
import os
import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results_stage20")
os.makedirs(OUT_DIR, exist_ok=True)

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


def haar_overlap_mean(d):
    """Exact expectation E_Haar[|<psi_-|psi_+>|] for independent Haar states in C^d."""
    return 0.5 * math.sqrt(math.pi) * math.exp(math.lgamma(d) - math.lgamma(d + 0.5))


def kron_list(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def von_neumann_entropy_bits(rho):
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log2(evals)))


def partial_trace(rho, dims, keep):
    n = len(dims)
    keep = sorted(keep)
    trace_out = [i for i in range(n) if i not in keep]
    arr = rho.reshape(dims + dims)
    cur_dims = list(dims)
    for idx in sorted(trace_out, reverse=True):
        n_cur = len(cur_dims)
        arr = np.trace(arr, axis1=idx, axis2=idx + n_cur)
        cur_dims.pop(idx)
    d_keep = int(np.prod(cur_dims)) if cur_dims else 1
    return arr.reshape((d_keep, d_keep))


def build_register_base(N_R=4, seed=123):
    """Exact Stage 18B/19A zero-uniform-bias all-to-all disordered Z2-symmetric H_scr (RMS=1)."""
    d_R = 2 ** N_R
    X_list, Y_list, Z_list = [], [], []
    M_R = np.zeros((d_R, d_R), dtype=complex)
    G_R = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        ox = [I2] * N_R
        ox[a] = SX
        Xa = kron_list(ox)
        X_list.append(Xa)
        G_R += 0.5 * Xa

        oy = [I2] * N_R
        oy[a] = SY
        Y_list.append(kron_list(oy))

        oz = [I2] * N_R
        oz[a] = SZ
        Za = kron_list(oz)
        Z_list.append(Za)
        M_R += Za

    rng = np.random.default_rng(seed)
    H_scr = np.zeros((d_R, d_R), dtype=complex)
    hx = rng.uniform(-0.75, 0.75, size=N_R)
    hx = hx - np.mean(hx)
    for a in range(N_R):
        H_scr += hx[a] * X_list[a]

    std_diag = 0.8 / math.sqrt(N_R)
    std_yz = 0.6 / math.sqrt(N_R)
    for a in range(N_R):
        for b in range(a + 1, N_R):
            H_scr += rng.normal(0.0, std_diag) * (X_list[a] @ X_list[b])
            H_scr += rng.normal(0.0, std_diag) * (Y_list[a] @ Y_list[b])
            H_scr += rng.normal(0.0, std_diag) * (Z_list[a] @ Z_list[b])
            H_scr += rng.normal(0.0, std_yz) * (Y_list[a] @ Z_list[b])
            H_scr += rng.normal(0.0, std_yz) * (Z_list[a] @ Y_list[b])

    P_Z2 = kron_list([SX] * N_R)
    assert np.linalg.norm(H_scr @ P_Z2 - P_Z2 @ H_scr) < 1e-12
    rms = float(np.linalg.norm(H_scr, "fro") / math.sqrt(d_R))
    H_scr /= rms

    neel_p = np.zeros(d_R, dtype=complex)
    neel_p[0] = 1.0
    neel_m = np.zeros(d_R, dtype=complex)
    neel_m[-1] = 1.0
    plus_y = np.array([1.0, 1j], dtype=complex) / math.sqrt(2.0)
    ready = plus_y
    for _ in range(N_R - 1):
        ready = np.kron(ready, plus_y)

    Pi_ptr = np.zeros((d_R, d_R), dtype=complex)
    Pi_ptr[0, 0] = 1.0
    Pi_ptr[-1, -1] = 1.0

    return M_R, G_R, H_scr, X_list, Z_list, P_Z2, neel_p, neel_m, ready, Pi_ptr


def build_generic_scrambler(H_scr_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=0.6, z_seed=2026):
    """
    Zero-sum longitudinal Z2-breaking disorder inside the L_R=0 DFS:
      1. Build H_odd = sum_a h_{z,a} Z_a^L with exact sum_a h_{z,a} = 0.
      2. Normalize H_odd to unit eigenvalue RMS (strictly uniform breaking strength across seeds).
      3. Combine H_gen = (H_scr_z2 + eps_z * H_odd_norm) and normalize overall to unit RMS.
    Strictly preserves U(1) DFS, anti-commutes with P_Z2, and annihilates |Neel_+>, |Neel_->.
    """
    N_R = len(Z_list)
    d_R = H_scr_z2.shape[0]
    if eps_z == 0.0:
        return H_scr_z2.copy(), np.zeros(N_R)

    rng_z = np.random.default_rng(z_seed)
    hz = rng_z.uniform(-1.0, 1.0, size=N_R)
    hz = hz - np.mean(hz)
    # Guard against degenerate near-zero vector at N_R=2
    if np.linalg.norm(hz) < 1e-6:
        hz = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(N_R)], dtype=float)
        hz -= np.mean(hz)

    H_odd = np.zeros((d_R, d_R), dtype=complex)
    for a in range(N_R):
        H_odd += hz[a] * Z_list[a]
    rms_odd = float(np.linalg.norm(H_odd, "fro") / math.sqrt(d_R))
    H_odd /= rms_odd
    hz /= rms_odd

    assert abs(np.linalg.norm(H_odd, "fro") / math.sqrt(d_R) - 1.0) < 1e-13
    assert np.linalg.norm(H_odd @ neel_p) < 1e-14
    assert np.linalg.norm(H_odd @ neel_m) < 1e-14
    assert np.linalg.norm(H_odd @ P_Z2 + P_Z2 @ H_odd) < 1e-14

    H_gen = H_scr_z2 + eps_z * H_odd
    rms_gen = float(np.linalg.norm(H_gen, "fro") / math.sqrt(d_R))
    H_gen /= rms_gen
    return H_gen, hz


def compute_I3_from_branches(phi_p, phi_m, N_R=4):
    """Exact tripartite mutual information I_3^(F) (mean over all C(N_R,2) single-qubit pairs)."""
    d_R = 2 ** N_R
    psi_SR = np.zeros(2 * d_R, dtype=complex)
    psi_SR[:d_R] = phi_p / math.sqrt(2.0)
    psi_SR[d_R:] = phi_m / math.sqrt(2.0)
    rho_SR = np.outer(psi_SR, psi_SR.conj())
    dims = [2] + [2] * N_R
    rho_S = partial_trace(rho_SR, dims, [0])
    H_S = von_neumann_entropy_bits(rho_S)

    I1_list = []
    for a in range(1, N_R + 1):
        rho_SRa = partial_trace(rho_SR, dims, [0, a])
        rho_Ra = partial_trace(rho_SRa, [2, 2], [1])
        I1_list.append(H_S + von_neumann_entropy_bits(rho_Ra) - von_neumann_entropy_bits(rho_SRa))

    I3_list = []
    for a in range(1, N_R + 1):
        for b in range(a + 1, N_R + 1):
            rho_SRab = partial_trace(rho_SR, dims, [0, a, b])
            rho_Rab = partial_trace(rho_SRab, [2, 2, 2], [1, 2])
            Iab = H_S + von_neumann_entropy_bits(rho_Rab) - von_neumann_entropy_bits(rho_SRab)
            I3_list.append(I1_list[a - 1] + I1_list[b - 1] - Iab)

    return float(np.mean(I1_list)), float(np.mean(I3_list))


# ---------------------------------------------------------------------------
# Exp 1: Exact Single-Frequency Upward Unlocking Step Transmission
# ---------------------------------------------------------------------------
def verify_upward_unlatch_step():
    Omega = 32.0
    J_C = Omega / 4.0
    L = 40
    m_s = 20
    k0 = 0.5 * math.pi

    pi_grid = np.linspace(0.0, 1.5, 31)
    records = []
    max_err = 0.0

    for pi_u in pi_grid:
        V_L = -0.5 * Omega * pi_u
        E = V_L
        H = np.zeros((L + 1, L + 1), dtype=complex)
        for m in range(L):
            H[m, m + 1] = -J_C
            H[m + 1, m] = -J_C
        for m in range(m_s):
            H[m, m] = V_L
        H[0, 0] += -J_C * np.exp(1j * k0)
        if pi_u <= 1.0:
            k_pp = math.acos(pi_u)
            lam_R = complex(math.cos(k_pp), math.sin(k_pp))
        else:
            lam_R = complex(pi_u - math.sqrt(pi_u ** 2 - 1.0), 0.0)
        H[L, L] += -J_C * lam_R

        rhs = np.zeros(L + 1, dtype=complex)
        rhs[0] = J_C * (np.exp(-1j * k0) - np.exp(1j * k0))

        psi = np.linalg.solve(H - E * np.eye(L + 1, dtype=complex), rhs)
        T_num = float((abs(psi[L]) ** 2) * (lam_R.imag / math.sin(k0)))
        if pi_u <= 1.0:
            s = math.sqrt(max(0.0, 1.0 - pi_u ** 2))
            T_an = (2.0 * s) / (1.0 + s) if s > 0 else 0.0
        else:
            T_an = 0.0
        err = abs(T_num - T_an)
        max_err = max(max_err, err)
        records.append({
            "Pi_unlatch": float(pi_u),
            "T_numeric": T_num,
            "T_analytic": T_an,
            "abs_err": err,
        })

    return records, max_err


# ---------------------------------------------------------------------------
# Dual-2240-dim Multistep Sparse Krylov Wigner Reversal Simulation
# ---------------------------------------------------------------------------
def build_clock_sparse(d_C, Omega_C, m1, W):
    J_C = Omega_C / 4.0
    off = -J_C * np.ones(d_C - 1, dtype=complex)
    H_C = sp.diags([off, off], [-1, 1], shape=(d_C, d_C), format="csc")
    pi_pre = np.zeros(d_C, dtype=float)
    pi_pre[:m1] = 1.0
    pi_win = np.zeros(d_C, dtype=float)
    pi_win[m1 : m1 + W] = 1.0
    pi_post = np.zeros(d_C, dtype=float)
    pi_post[m1 + W :] = 1.0
    return H_C, sp.diags(pi_pre, format="csc"), sp.diags(pi_win, format="csc"), pi_post, pi_win


def make_clock_packet(d_C, m0=35.0, sigma_C=4.0, k0=0.5 * math.pi):
    m = np.arange(d_C, dtype=float)
    psi = np.exp(-((m - m0) ** 2) / (4.0 * sigma_C ** 2)) * np.exp(1j * k0 * m)
    psi /= np.linalg.norm(psi)
    return psi


def evolve_multistep(H_sp, psi0, t_W, op_norm_est):
    """Sub-stepped expm_multiply guaranteeing norm_err < 1e-13 and |Delta E| < 1e-12."""
    n_steps = max(8, int(math.ceil(op_norm_est * t_W / 20.0)))
    dt = t_W / float(n_steps)
    psi = psi0.copy()
    for _ in range(n_steps):
        psi = expm_multiply(-1j * dt * H_sp, psi)
    return psi


def run_wigner_point(
    kappa_1,
    Omega_CW,
    H_scr_eff,
    M_R,
    G_R,
    neel_p,
    neel_m,
    ready,
    Pi_ptr,
    J_scr=0.70,
    t_hold=8.0,
    d_C=140,
    m0=35.0,
    sigma_C=4.0,
    m1=68,
    W=10,
    calibrate_gW=False,
    compute_sector_split=True,
):
    N_R = 4
    d_R = 16
    M2 = M_R @ M_R

    H_F = J_scr * H_scr_eff - kappa_1 * M2
    U_F = expm(-1j * H_F * t_hold)
    phi_p = U_F @ neel_p
    phi_m = U_F @ neel_m
    I1_F, I3_F = compute_I3_from_branches(phi_p, phi_m, N_R=N_R)
    ptr_weight_in = 0.5 * (
        float(np.real(np.vdot(phi_p, Pi_ptr @ phi_p)))
        + float(np.real(np.vdot(phi_m, Pi_ptr @ phi_m)))
    )

    H_C_sp, Pi_pre_sp, Pi_win_sp, post_mask, win_mask = build_clock_sparse(d_C, Omega_CW, m1, W)
    psi_C0 = make_clock_packet(d_C, m0=m0, sigma_C=sigma_C)

    Pi_unlatch = 2.0 * kappa_1 * (N_R ** 2) / Omega_CW
    g_W = (math.pi * Omega_CW) / (4.0 * W)
    if calibrate_gW and Pi_unlatch < 0.98:
        g_W *= math.sqrt(max(1.0 - Pi_unlatch ** 2, 0.04))

    I_R_sp = sp.eye(d_R, format="csc", dtype=complex)
    I_C_sp = sp.eye(d_C, format="csc", dtype=complex)
    H_scr_sp = sp.csc_matrix(J_scr * H_scr_eff)
    M2_sp = sp.csc_matrix(M2)
    G_R_sp = sp.csc_matrix(G_R)

    H_base = (
        sp.kron(H_scr_sp, I_C_sp, format="csc")
        - kappa_1 * sp.kron(M2_sp, Pi_pre_sp, format="csc")
        + sp.kron(I_R_sp, H_C_sp, format="csc")
    )
    H_rev_term = g_W * sp.kron(G_R_sp, Pi_win_sp, format="csc")

    H_W_p = H_base - H_rev_term
    H_W_m = H_base + H_rev_term

    t_W = 136.0 / Omega_CW
    t_eff = t_hold + 2.0 * (m1 - m0) / Omega_CW
    op_norm_est = 0.5 * Omega_CW + kappa_1 * (N_R ** 2) + g_W * (0.5 * N_R) + 3.0 * J_scr

    psi0_p = np.kron(phi_p, psi_C0)
    psi0_m = np.kron(phi_m, psi_C0)

    E0_p = float(np.real(np.vdot(psi0_p, H_W_p @ psi0_p)))
    E0_m = float(np.real(np.vdot(psi0_m, H_W_m @ psi0_m)))

    psit_p = evolve_multistep(H_W_p, psi0_p, t_W, op_norm_est)
    psit_m = evolve_multistep(H_W_m, psi0_m, t_W, op_norm_est)

    norm_err = max(abs(np.linalg.norm(psit_p) - 1.0), abs(np.linalg.norm(psit_m) - 1.0))
    Et_p = float(np.real(np.vdot(psit_p, H_W_p @ psit_p)))
    Et_m = float(np.real(np.vdot(psit_m, H_W_m @ psit_m)))
    dE_W = 0.5 * (abs(Et_p - E0_p) + abs(Et_m - E0_m))

    Ap = psit_p.reshape(d_R, d_C)
    Am = psit_m.reshape(d_R, d_C)

    post_idx = post_mask > 0.5
    win_idx = win_mask > 0.5

    Tp = float(np.sum(np.abs(Ap[:, post_idx]) ** 2))
    Tm = float(np.sum(np.abs(Am[:, post_idx]) ** 2))
    T_trans = 0.5 * (Tp + Tm)

    overlap_post = complex(np.vdot(Am[:, post_idx], Ap[:, post_idx]))
    V_W_loc = float(abs(overlap_post))
    V_W_cond = V_W_loc / T_trans if T_trans > 1e-12 else 0.0

    rp = ready.conj() @ Ap[:, post_idx]
    rm = ready.conj() @ Am[:, post_idx]
    F_ready_post = 0.5 * float(np.sum(np.abs(rp) ** 2) + np.sum(np.abs(rm) ** 2))
    F_ready_cond = F_ready_post / T_trans if T_trans > 1e-12 else 0.0

    P_win = 0.5 * float(np.sum(np.abs(Ap[:, win_idx]) ** 2) + np.sum(np.abs(Am[:, win_idx]) ** 2))
    edge_idx = np.zeros(d_C, dtype=bool)
    edge_idx[:4] = True
    edge_idx[-4:] = True
    P_wall = 0.5 * float(np.sum(np.abs(Ap[:, edge_idx]) ** 2) + np.sum(np.abs(Am[:, edge_idx]) ** 2))

    T_ptr = None
    T_err_sec = None
    T_err_cond_rate = None
    if compute_sector_split:
        phi_p_ptr = Pi_ptr @ phi_p
        phi_m_ptr = Pi_ptr @ phi_m
        phi_p_err = phi_p - phi_p_ptr
        phi_m_err = phi_m - phi_m_ptr

        Tp_ptr, Tm_ptr = 0.0, 0.0
        if np.linalg.norm(phi_p_ptr) > 1e-14:
            v = evolve_multistep(H_W_p, np.kron(phi_p_ptr, psi_C0), t_W, op_norm_est).reshape(d_R, d_C)
            Tp_ptr = float(np.sum(np.abs(v[:, post_idx]) ** 2))
        if np.linalg.norm(phi_m_ptr) > 1e-14:
            v = evolve_multistep(H_W_m, np.kron(phi_m_ptr, psi_C0), t_W, op_norm_est).reshape(d_R, d_C)
            Tm_ptr = float(np.sum(np.abs(v[:, post_idx]) ** 2))
        T_ptr = 0.5 * (Tp_ptr + Tm_ptr)

        Tp_err, Tm_err = 0.0, 0.0
        if np.linalg.norm(phi_p_err) > 1e-14:
            v = evolve_multistep(H_W_p, np.kron(phi_p_err, psi_C0), t_W, op_norm_est).reshape(d_R, d_C)
            Tp_err = float(np.sum(np.abs(v[:, post_idx]) ** 2))
        if np.linalg.norm(phi_m_err) > 1e-14:
            v = evolve_multistep(H_W_m, np.kron(phi_m_err, psi_C0), t_W, op_norm_est).reshape(d_R, d_C)
            Tm_err = float(np.sum(np.abs(v[:, post_idx]) ** 2))
        T_err_sec = 0.5 * (Tp_err + Tm_err)
        err_weight_in = max(1.0 - ptr_weight_in, 0.0)
        T_err_cond_rate = T_err_sec / err_weight_in if err_weight_in > 1e-10 else 0.0

    return {
        "kappa_1": float(kappa_1),
        "Omega_CW": float(Omega_CW),
        "Pi_unlatch": float(Pi_unlatch),
        "t_hold": float(t_hold),
        "t_W": float(t_W),
        "t_eff": float(t_eff),
        "I1_F": I1_F,
        "I3_F": I3_F,
        "ptr_weight_in": ptr_weight_in,
        "T_trans": T_trans,
        "V_W_loc": V_W_loc,
        "V_W_cond": V_W_cond,
        "F_ready_post": F_ready_post,
        "F_ready_cond": F_ready_cond,
        "T_ptr_sector": T_ptr,
        "T_err_sector": T_err_sec,
        "T_err_cond_rate": T_err_cond_rate,
        "P_win_trap": P_win,
        "P_wall_edge": P_wall,
        "norm_err": float(norm_err),
        "dE_W": float(dE_W),
    }


# ---------------------------------------------------------------------------
# Exp 3b: N_R = 2..7 (15-seed x 11-time) Loschmidt Echo Haar Scaling
# ---------------------------------------------------------------------------
def run_scrambling_nr_scaling(J_scr=0.70, eps_z=0.6):
    """
    15-seed x 11-time Loschmidt echo |<phi_-(t) | P_Z2 | phi_+(t)>|
    across N_R in {2, 3, 4, 5, 6, 7}, retaining N_R=2 as the 50%-kernel finite-size
    offset while verifying asymptotic exponential decay V ~ 2^{-alpha N_R} on
    N_R in {3..7} and {4..7} tracking exact E_Haar(2^N_R).
    """
    nr_list = [2, 3, 4, 5, 6, 7]
    t_list = np.linspace(15.0, 35.0, 11)
    n_seeds = 15
    records = []

    for N_R in nr_list:
        d_R = 2 ** N_R
        seed_means = []
        all_vals = []
        for s_idx in range(n_seeds):
            seed_scr = 100 + s_idx
            z_seed = 3000 + 100 * N_R + s_idx
            _, _, H_z2, _, Z_list, P_Z2, neel_p, neel_m, _, _ = build_register_base(N_R=N_R, seed=seed_scr)
            H_gen, _ = build_generic_scrambler(H_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=eps_z, z_seed=z_seed)
            evals, evecs = np.linalg.eigh(J_scr * H_gen)
            cp = evecs.conj().T @ neel_p
            cm = evecs.conj().T @ neel_m
            P_eig = evecs.conj().T @ P_Z2 @ evecs

            vals_t = []
            for th in t_list:
                ph = np.exp(-1j * evals * float(th))
                v_le = abs(complex(np.vdot(cm * ph, P_eig @ (cp * ph))))
                vals_t.append(v_le)
                all_vals.append(v_le)
            seed_means.append(float(np.mean(vals_t)))

        e_haar = haar_overlap_mean(d_R)
        records.append({
            "N_R": N_R,
            "d_R": d_R,
            "zero_kernel_frac_2_over_d": 2.0 / float(d_R),
            "E_Haar_exact": e_haar,
            "V_LE_mean": float(np.mean(all_vals)),
            "V_LE_std_across_seeds": float(np.std(seed_means)),
            "V_LE_std_all": float(np.std(all_vals)),
            "ratio_to_Haar": float(np.mean(all_vals) / e_haar),
        })

    nrs = np.array([r["N_R"] for r in records], dtype=float)
    means = np.array([r["V_LE_mean"] for r in records], dtype=float)
    alpha_2_7 = -float(np.polyfit(nrs, np.log2(means), 1)[0])
    alpha_3_7 = -float(np.polyfit(nrs[1:], np.log2(means[1:]), 1)[0])
    alpha_4_7 = -float(np.polyfit(nrs[2:], np.log2(means[2:]), 1)[0])
    return records, {"alpha_2_7": alpha_2_7, "alpha_3_7": alpha_3_7, "alpha_4_7": alpha_4_7}


def main():
    t0 = time.time()
    print("=" * 78)
    print("Stage 20B (v3): Closed-Lab Finite-Resource Wigner's Friend")
    print("=" * 78)

    # 1. Exact single-frequency upward unlocking step
    step_records, step_max_err = verify_upward_unlatch_step()
    print(f"[Exp 1] Single-frequency upward unlatch step: max_abs_err = {step_max_err:.3e}")

    # Build base register (N_R=4, seed=123) and dual-track scramblers
    N_R = 4
    J_scr = 0.70
    M_R, G_R, H_scr_z2, X_list, Z_list, P_Z2, neel_p, neel_m, ready, Pi_ptr = build_register_base(N_R=N_R, seed=123)
    H_scr_gen, hz_main = build_generic_scrambler(H_scr_z2, Z_list, P_Z2, neel_p, neel_m, eps_z=0.6, z_seed=2026)

    # 2. 1D kappa_1 slice at Omega_{C,W} = 32.0
    Omega_main = 32.0
    kappa_slice = [0.0, 0.05, 0.12, 0.20, 0.28, 0.35, 0.45, 0.60, 0.80, 1.00, 1.25, 1.60, 1.80]
    exp2_gen, exp2_z2, exp2_cal = [], [], []
    max_norm_err, max_dE, max_wall_edge = 0.0, 0.0, 0.0

    print(f"[Exp 2] 1D kappa_1 slice at Omega_CW={Omega_main} (multistep dual 2240-dim Krylov):")
    for kap in kappa_slice:
        r_gen = run_wigner_point(kap, Omega_main, H_scr_gen, M_R, G_R, neel_p, neel_m, ready, Pi_ptr, J_scr=J_scr, t_hold=8.0)
        r_z2 = run_wigner_point(kap, Omega_main, H_scr_z2, M_R, G_R, neel_p, neel_m, ready, Pi_ptr, J_scr=J_scr, t_hold=8.0, compute_sector_split=False)
        exp2_gen.append(r_gen)
        exp2_z2.append(r_z2)

        if 0.20 <= kap <= 0.85:
            r_cal = run_wigner_point(kap, Omega_main, H_scr_gen, M_R, G_R, neel_p, neel_m, ready, Pi_ptr, J_scr=J_scr, t_hold=8.0, calibrate_gW=True, compute_sector_split=False)
            exp2_cal.append(r_cal)

        max_norm_err = max(max_norm_err, r_gen["norm_err"], r_z2["norm_err"])
        max_dE = max(max_dE, r_gen["dE_W"], r_z2["dE_W"])
        max_wall_edge = max(max_wall_edge, r_gen["P_wall_edge"])

        if kap in (0.0, 0.35, 0.60, 1.00, 1.60):
            print(f"  kappa={kap:4.2f} (Pi_u={r_gen['Pi_unlatch']:4.2f}): "
                  f"I3_F={r_gen['I3_F']:+.3f}, V_W(gen)={r_gen['V_W_loc']:.3f}, V_W(Z2)={r_z2['V_W_loc']:.3f}, "
                  f"T_ptr={r_gen['T_ptr_sector']:.4f}, T_err_rate={r_gen['T_err_cond_rate']:.3f}, "
                  f"dE={r_gen['dE_W']:.2e}")

    # 3a. Finite-dim statistical robustness at kappa_1 = 0 (multi-time & 5 random zero-sum hz seeds)
    t_hold_grid = [6.0, 7.0, 8.0, 9.0, 10.0]
    exp3_multitime = []
    for th in t_hold_grid:
        rt = run_wigner_point(0.0, Omega_main, H_scr_gen, M_R, G_R, neel_p, neel_m, ready, Pi_ptr, J_scr=J_scr, t_hold=th, compute_sector_split=False)
        exp3_multitime.append({"t_hold": th, "I3_F": rt["I3_F"], "V_W_loc": rt["V_W_loc"], "F_ready_post": rt["F_ready_post"]})

    # 5 independent disorder + zero-sum hz realizations (seed 123+i, z_seed 2026+i) for unbiased 5-seed audit
    # Note: seed_idx=0 is the exact main benchmark (seed=123, z_seed=2026)
    exp3_5seeds = []
    for i in range(5):
        s_scr = 123 + i
        zs = 2026 + i
        M_i, G_i, Hz2_i, _, Zl_i, PZ2_i, np_i, nm_i, rdy_i, Pptr_i = build_register_base(N_R=4, seed=s_scr)
        Hgen_i, _ = build_generic_scrambler(Hz2_i, Zl_i, PZ2_i, np_i, nm_i, eps_z=0.6, z_seed=zs)
        vw_ts, i3_ts = [], []
        for th in t_hold_grid:
            rs = run_wigner_point(0.0, Omega_main, Hgen_i, M_i, G_i, np_i, nm_i, rdy_i, Pptr_i, J_scr=J_scr, t_hold=th, compute_sector_split=False)
            vw_ts.append(rs["V_W_loc"])
            i3_ts.append(rs["I3_F"])
            if th == 8.0:
                vw_8, i3_8 = rs["V_W_loc"], rs["I3_F"]
        exp3_5seeds.append({
            "seed_scr": s_scr,
            "z_seed": zs,
            "V_W_loc_th8": vw_8,
            "I3_F_th8": i3_8,
            "V_W_loc_mean_t6_10": float(np.mean(vw_ts)),
            "V_W_loc_std_t6_10": float(np.std(vw_ts)),
            "I3_F_mean_t6_10": float(np.mean(i3_ts)),
        })

    e_haar_16 = haar_overlap_mean(16)
    mt_vw_mean = float(np.mean([r["V_W_loc"] for r in exp3_multitime]))
    s5_vw_mean = float(np.mean([r["V_W_loc_mean_t6_10"] for r in exp3_5seeds]))
    s5_vw_std = float(np.std([r["V_W_loc_mean_t6_10"] for r in exp3_5seeds]))
    print(f"[Exp 3a] kappa_1=0 (d=16, E_Haar={e_haar_16:.4f}): main t6..10 mean V_W={mt_vw_mean:.4f}, "
          f"5-seed mean={s5_vw_mean:.4f} +/- {s5_vw_std:.4f}")

    # 3b. N_R = 2..7 exponential Loschmidt-echo Haar scaling
    exp3b_scaling, alphas = run_scrambling_nr_scaling(J_scr=J_scr, eps_z=0.6)
    print(f"[Exp 3b] N_R=2..7 Loschmidt scaling (alpha_3..7={alphas['alpha_3_7']:.3f}, "
          f"alpha_4..7={alphas['alpha_4_7']:.3f}, alpha_2..7={alphas['alpha_2_7']:.3f}, theory=0.500):")
    for row in exp3b_scaling:
        print(f"  N_R={row['N_R']} (d={row['d_R']:3d}, ker={row['zero_kernel_frac_2_over_d']*100:5.2f}%): "
              f"V_LE_mean={row['V_LE_mean']:.4f} +/- {row['V_LE_std_across_seeds']:.4f} "
              f"(E_Haar={row['E_Haar_exact']:.4f}, ratio={row['ratio_to_Haar']:.3f})")

    # 4. 2D (kappa_1, Omega_{C,W}) phase diagram with explicit t_eff
    kappa_2d = [0.0, 0.15, 0.30, 0.45, 0.65, 0.90, 1.20, 1.60]
    omega_2d = [12.0, 18.0, 24.0, 32.0, 40.0, 48.0]
    exp4_phase2d = []
    for om in omega_2d:
        for kap in kappa_2d:
            r2d = run_wigner_point(kap, om, H_scr_gen, M_R, G_R, neel_p, neel_m, ready, Pi_ptr, J_scr=J_scr, t_hold=8.0, compute_sector_split=False)
            max_norm_err = max(max_norm_err, r2d["norm_err"])
            max_dE = max(max_dE, r2d["dE_W"])
            exp4_phase2d.append({
                "kappa_1": kap,
                "Omega_CW": om,
                "Pi_unlatch": r2d["Pi_unlatch"],
                "t_hold": r2d["t_hold"],
                "t_flight": 2.0 * (68.0 - 35.0) / om,
                "t_eff": r2d["t_eff"],
                "I3_F": r2d["I3_F"],
                "V_W_loc": r2d["V_W_loc"],
                "T_trans": r2d["T_trans"],
                "P_wall_edge": r2d["P_wall_edge"],
                "dE_W": r2d["dE_W"],
            })
    print(f"[Exp 4] 2D phase diagram ({len(exp4_phase2d)} pts) completed. "
          f"max_norm_err={max_norm_err:.2e}, max_dE={max_dE:.2e}, max_wall_1D={max_wall_edge:.2e}")

    # ------------------------------------------------------------------
    # Kill Criteria (KC-20B, upgraded scientific Haar-floor + N_R scaling)
    # ------------------------------------------------------------------
    r_scr = next(r for r in exp2_gen if abs(r["kappa_1"] - 0.0) < 1e-9)
    coex_pts = [r for r in exp2_gen if 0.25 <= r["kappa_1"] <= 0.50]
    r_ref = next(r for r in exp2_gen if abs(r["kappa_1"] - 1.60) < 1e-9)
    r_z2_scr = next(r for r in exp2_z2 if abs(r["kappa_1"] - 0.0) < 1e-9)

    coex_pass = any((r["I3_F"] > 0.25 and r["V_W_loc"] > 0.40) for r in coex_pts)
    peak_coex = max(coex_pts, key=lambda r: min(r["I3_F"], r["V_W_loc"]))

    haar_cap = 1.35 * e_haar_16
    supp_coex_mt = peak_coex["V_W_loc"] / mt_vw_mean
    supp_z2_mt = r_z2_scr["V_W_loc"] / mt_vw_mean
    supp_coex_5s = peak_coex["V_W_loc"] / s5_vw_mean
    supp_z2_5s = r_z2_scr["V_W_loc"] / s5_vw_mean

    nr_means = [r["V_LE_mean"] for r in exp3b_scaling]
    nr_monotone = all(nr_means[i + 1] < nr_means[i] for i in range(len(nr_means) - 1))
    nr7_mean = exp3b_scaling[-1]["V_LE_mean"]
    haar_ratios_4_7 = [r["ratio_to_Haar"] for r in exp3b_scaling if r["N_R"] >= 4]
    haar_band_ok = all(0.80 <= r <= 1.25 for r in haar_ratios_4_7)

    kc_scr_a = (
        r_scr["I3_F"] < -0.40
        and mt_vw_mean <= haar_cap
        and s5_vw_mean <= haar_cap
        and supp_coex_mt >= 3.5
        and supp_z2_mt >= 3.5
        and supp_coex_5s >= 3.5
        and supp_z2_5s >= 3.5
    )
    kc_scr_b = (
        nr_monotone
        and (0.40 <= alphas["alpha_3_7"] <= 0.60)
        and (0.40 <= alphas["alpha_4_7"] <= 0.60)
        and haar_band_ok
        and (nr7_mean < 0.10)
    )

    kc = {
        "kc_unlatch_step_exact_err": bool(step_max_err <= 1e-13),
        "kc_three_regime_coexistence": bool(coex_pass),
        "kc_scrambling_collapse_a_haar_floor": bool(kc_scr_a),
        "kc_scrambling_collapse_b_nr_scaling": bool(kc_scr_b),
        "kc_scrambling_collapse": bool(kc_scr_a and kc_scr_b),
        "kc_reflection_collapse": bool(r_ref["T_ptr_sector"] < 0.05 and r_ref["V_W_loc"] < 0.15 and r_ref["I3_F"] > 0.40),
        "kc_unitarity_energy": bool(max_norm_err <= 1e-12 and max_dE <= 1e-11),
    }
    kc["ALL_PASS"] = all(kc.values())

    output = {
        "stage": "20B",
        "version": "v3",
        "title": "Closed-Lab Finite-Resource Wigner's Friend: Unlocking Barrier and Three-Regime Phase Diagram",
        "elapsed_sec": round(time.time() - t0, 3),
        "params": {
            "N_R1": N_R,
            "d_R1": 16,
            "d_CW": 140,
            "block_dim": 2240,
            "seed_scr": 123,
            "eps_z": 0.6,
            "z_seed_main": 2026,
            "hz_main": [float(x) for x in hz_main],
            "J_scr": J_scr,
            "t_hold": 8.0,
            "m0": 35.0,
            "sigma_CW": 4.0,
            "m1": 68,
            "W": 10,
            "Omega_CW_1D": Omega_main,
            "kappa_min": J_scr / (4.0 * (N_R - 1)),
            "kappa_max_Omega32": Omega_main / (2.0 * N_R ** 2),
            "E_Haar_16": e_haar_16,
        },
        "summary": {
            "unlatch_step_max_err": step_max_err,
            "scrambling_pt_kappa0": {
                "I3_F": r_scr["I3_F"],
                "V_W_loc_gen": r_scr["V_W_loc"],
                "V_W_loc_strict_Z2": r_z2_scr["V_W_loc"],
                "F_ready_strict_Z2": r_z2_scr["F_ready_post"],
                "E_Haar_16": e_haar_16,
                "multitime_t6_10_mean_V_W": mt_vw_mean,
                "five_seed_mean_V_W": s5_vw_mean,
                "five_seed_std_V_W": s5_vw_std,
                "suppression_vs_coex_multitime": supp_coex_mt,
                "suppression_vs_z2_multitime": supp_z2_mt,
                "suppression_vs_coex_5seed": supp_coex_5s,
                "suppression_vs_z2_5seed": supp_z2_5s,
                "nr7_V_LE_mean": nr7_mean,
                "nr_scaling_alpha_3_7": alphas["alpha_3_7"],
                "nr_scaling_alpha_4_7": alphas["alpha_4_7"],
                "nr_scaling_alpha_2_7": alphas["alpha_2_7"],
                "haar_ratios_NR4_to_7": haar_ratios_4_7,
            },
            "coexistence_peak_pt": {
                "kappa_1": peak_coex["kappa_1"],
                "I3_F": peak_coex["I3_F"],
                "V_W_loc": peak_coex["V_W_loc"],
                "T_ptr_sector": peak_coex["T_ptr_sector"],
            },
            "reflection_pt_kappa1p60": {
                "I3_F": r_ref["I3_F"],
                "V_W_loc": r_ref["V_W_loc"],
                "T_ptr_sector": r_ref["T_ptr_sector"],
                "T_err_cond_rate": r_ref["T_err_cond_rate"],
            },
            "max_norm_err": max_norm_err,
            "max_dE_W": max_dE,
            "max_wall_edge_1D": max_wall_edge,
        },
        "kill_criteria": kc,
        "exp1_unlatch_step": step_records,
        "exp2_1d_slice_generic": exp2_gen,
        "exp2_1d_slice_strict_z2": exp2_z2,
        "exp2_1d_slice_calibrated_gW": exp2_cal,
        "exp3_kappa0_multitime": exp3_multitime,
        "exp3_kappa0_5seeds": exp3_5seeds,
        "exp3b_scrambling_NR_scaling": exp3b_scaling,
        "exp4_phase_diagram_2d": exp4_phase2d,
    }

    # Never overwrite v1_failed or v2_failed archives!
    out_name = "stage20b_wigner_clock_reversal.json" if kc["ALL_PASS"] else "stage20b_wigner_clock_reversal_v3_failed.json"
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("-" * 78)
    print(f"Suppression ratios: mt(coex={supp_coex_mt:.2f}x, Z2={supp_z2_mt:.2f}x), "
          f"5seed(coex={supp_coex_5s:.2f}x, Z2={supp_z2_5s:.2f}x)")
    print(f"KC-20B Results: {kc}")
    print(f"Saved: {out_path} ({output['elapsed_sec']}s)")
    print("=" * 78)
    if not kc["ALL_PASS"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
